"""Numba kernels for the shared page pool. One cache unit per layer; ids are page ids.

Both kernels replay decode steps in order and, inside a step, layers in order. A layer sees only
its own selection of the current step, never those of later layers. Every layer owns `floors[l]`
private slots; the remaining `capacity - floors.sum()` slots are shared. The newest page is
counted as a request and is always a hit: it lives outside the pool.

Inputs are step-major: `offsets[t * n_layers + l]` delimits the pages layer `l` requests at
step `t` inside `pages`, in selection rank order.
"""

import numba
import numpy as np


@numba.njit(cache=True)
def _sift_down(key, off, n, i):
    """Min-heap on (key, off)."""
    while True:
        a = 2 * i + 1
        if a >= n:
            break
        b = a + 1
        c = a
        if b < n and (key[b] < key[a] or (key[b] == key[a] and off[b] < off[a])):
            c = b
        if key[i] < key[c] or (key[i] == key[c] and off[i] <= off[c]):
            break
        key[i], key[c] = key[c], key[i]
        off[i], off[c] = off[c], off[i]
        i = c


def free_stack_order(capacity, bucket_size):
    """Initial free stack (popped from the end) that fills all buckets evenly.

    Successive pops land in successive buckets, so every bucket ends up holding pages of all
    layers. With one bucket this is slot 0 first, then 1, 2, ...
    """
    bucket_size = min(bucket_size, capacity)
    n_buckets = -(-capacity // bucket_size)
    slots = (np.arange(bucket_size)[:, None] + np.arange(n_buckets)[None, :] * bucket_size).ravel()
    return slots[slots < capacity][::-1].astype(np.int32)


@numba.njit(cache=True)
def bucketed(
    pages, offsets, newest, n_steps, n_layers, n_pages, capacity, floors, free, bucket_size,
    max_request,
):  # fmt: skip
    """Layer-clock LRU pool with constant-size victim search.

    Slots are split into buckets of `bucket_size`. An over-full pool evicts the oldest eligible
    slots of one bucket, starting at bucket `(t + l) % n_buckets` and moving on only if that
    bucket runs out. The start advances by one bucket per layer and per step, so within a step
    consecutive layers scan different buckets and over steps every layer visits every bucket,
    whatever the number of layers and buckets.

    Age is measured on each layer's own clock: a page of a layer that has already run in the
    current step is one step older than its timestamp says, because that layer's next use of it
    is a full step away. Without this, layers that run late in a step always look younger.
    """
    req = np.zeros((n_steps, n_layers), np.int64)
    miss = np.zeros((n_steps, n_layers), np.int64)
    cold = np.zeros((n_steps, n_layers), np.int64)
    occ_hist = np.zeros((n_steps, n_layers), np.int32)

    b_sz = min(bucket_size, capacity)
    n_buckets = (capacity + b_sz - 1) // b_sz

    slot_layer = np.full(capacity, -1, np.int32)
    slot_page = np.full(capacity, -1, np.int32)
    slot_ts = np.zeros(capacity, np.int64)
    hit_stamp = np.zeros(capacity, np.int32)

    n_free = capacity  # `free` is `free_stack_order(capacity, b_sz)`, popped from the end

    occ = np.zeros(n_layers, np.int64)
    eff_occ = np.zeros(n_layers, np.int64)  # occ plus the current layer's pending misses
    slot_of = np.full((n_layers, n_pages), -1, np.int32)
    seen = np.zeros((n_layers, n_pages), np.bool_)
    req_stamp = np.zeros((n_layers, n_pages), np.int32)

    # Timestamp = step * stride + phase + rank. Within a (step, layer), misses are older than
    # hits, and inside each group a better selection rank is younger.
    quarter = np.int64(256)
    while quarter <= max_request:
        quarter <<= np.int64(1)
    miss_phase = quarter
    hit_phase = quarter * np.int64(2)
    stride = quarter * np.int64(4)

    missed = np.empty(max_request + 1, np.int32)
    heap_key = np.empty(b_sz, np.int64)
    heap_off = np.empty(b_sz, np.int32)

    shared = capacity - floors.sum()
    shared_used = np.int64(0)

    for t in range(n_steps):
        base_ts = np.int64(t) * stride
        nt = newest[t]
        for layer in range(n_layers):
            stamp = t * n_layers + layer + 1
            lo = offsets[t * n_layers + layer]
            hi = offsets[t * n_layers + layer + 1]

            n_hist = 0
            for i in range(lo, hi):
                if pages[i] != nt:
                    n_hist += 1

            k = 0
            m = 0
            for i in range(lo, hi):
                x = pages[i]
                if req_stamp[layer, x] == stamp:
                    raise ValueError("a page is requested twice by one layer in one step")
                req_stamp[layer, x] = stamp
                req[t, layer] += 1
                if x == nt:
                    continue
                s = slot_of[layer, x]
                if s >= 0:
                    hit_stamp[s] = stamp
                    slot_ts[s] = base_ts + hit_phase + np.int64(n_hist - 1 - k)
                else:
                    missed[m] = x
                    m += 1
                k += 1
            miss[t, layer] = m

            above_before = max(occ[layer] - floors[layer], 0)
            eff_occ[layer] = occ[layer] + m
            above_after = max(eff_occ[layer] - floors[layer], 0)
            excess = shared_used + above_after - above_before - shared

            b_try = 0
            start = (t + layer) % n_buckets
            while excess > 0 and b_try < n_buckets:
                b_lo = ((start + b_try) % n_buckets) * b_sz
                b_hi = min(b_lo + b_sz, capacity)

                hn = 0
                for s in range(b_lo, b_hi):
                    v = slot_layer[s]
                    if v < 0 or hit_stamp[s] == stamp or eff_occ[v] <= floors[v]:
                        continue
                    heap_key[hn] = slot_ts[s] - stride if v <= layer else slot_ts[s]
                    heap_off[hn] = s - b_lo
                    hn += 1
                for i in range((hn - 2) >> 1, -1, -1):
                    _sift_down(heap_key, heap_off, hn, i)

                while excess > 0 and hn > 0:
                    s = b_lo + heap_off[0]
                    hn -= 1
                    if hn > 0:
                        heap_key[0] = heap_key[hn]
                        heap_off[0] = heap_off[hn]
                        _sift_down(heap_key, heap_off, hn, 0)
                    v = slot_layer[s]
                    if eff_occ[v] <= floors[v]:
                        continue
                    slot_of[v, slot_page[s]] = -1
                    slot_layer[s] = -1
                    slot_page[s] = -1
                    free[n_free] = s
                    n_free += 1
                    if occ[v] > floors[v]:
                        shared_used -= 1
                    occ[v] -= 1
                    eff_occ[v] -= 1
                    excess -= 1
                b_try += 1
            if excess > 0:
                raise ValueError("pool too small: no evictable page left")

            for j in range(m):
                x = missed[m - 1 - j]
                n_free -= 1
                s = free[n_free]
                slot_layer[s] = layer
                slot_page[s] = x
                slot_of[layer, x] = s
                slot_ts[s] = base_ts + miss_phase + np.int64(j)
                if not seen[layer, x]:
                    seen[layer, x] = True
                    cold[t, layer] += 1
                if occ[layer] >= floors[layer]:
                    shared_used += 1
                occ[layer] += 1
            eff_occ[layer] = occ[layer]

        for layer in range(n_layers):
            occ_hist[t, layer] = occ[layer]

    return req, miss, cold, occ_hist


@numba.njit(cache=True)
def exact_state(n_layers, n_pages, capacity):
    """An empty pool for `exact_step`."""
    return (
        np.full(capacity, -1, np.int32),  # slot_page
        np.full(capacity, -1, np.int32),  # prev_s
        np.full(capacity, -1, np.int32),  # next_s
        np.zeros(capacity, np.float64),  # slot_ts
        np.zeros(capacity, np.int32),  # hit_stamp
        np.arange(capacity - 1, -1, -1).astype(np.int32),  # free
        np.full(n_layers, -1, np.int32),  # head: least recently used
        np.full(n_layers, -1, np.int32),  # tail
        np.zeros(n_layers, np.int64),  # occ
        np.zeros(n_layers, np.int64),  # eff_occ: occ plus the running layer's pending misses
        np.zeros(n_layers, np.int64),  # listed: pages not hit in this (step, layer)
        np.zeros(n_layers, np.int64),  # completed
        np.full((n_layers, n_pages), -1, np.int32),  # slot_of
        np.zeros((n_layers, n_pages), np.bool_),  # seen
        np.zeros((n_layers, n_pages), np.int32),  # req_stamp
        np.array([capacity, 0]),  # n_free, shared_used
        np.empty(n_layers, np.int32),  # best: a layer's victim under priorities, -1 = search
    )


@numba.njit(cache=True)
def exact_step(state, floors, prio, row, t, layer, request, nt):
    """Serve the pages layer `layer` requests at step `t`; returns `(missed pages, cold count)`.

    Each layer keeps its pages in a recency list. An over-full pool evicts, one page at a time,
    the least recently used page of the layer whose oldest page has the largest age in that
    layer's own completed steps (ties: the lower layer), among layers above their floor. A
    layer's steps are the ones it was served at, so a layer left out of a step does not age.
    Within a (step, layer), misses are inserted before hits are re-inserted, misses in selection
    order and hits in their previous recency order.

    A non-empty `prio` `[layers, rows, pages]` ranks victims first: the page with the lowest
    `prio[owner, row, page]` goes, and the rule above only breaks ties.

    A request the pool cannot hold raises before anything changes.
    """
    (slot_page, prev_s, next_s, slot_ts, hit_stamp, free, head, tail, occ, eff_occ, listed,
     completed, slot_of, seen, req_stamp, counters, best) = state  # fmt: skip
    n_layers = len(head)
    n_free = counters[0]
    shared_used = counters[1]
    shared = len(free) - floors.sum()
    stamp = t * n_layers + layer + 1
    missed = np.empty(len(request), np.int32)
    hits = np.empty(len(request), np.int32)

    m = 0
    h = 0
    for x in request:
        if x != nt:
            if slot_of[layer, x] < 0:
                m += 1
            else:
                h += 1
    above_before = max(occ[layer] - floors[layer], 0)
    above_after = max(occ[layer] + m - floors[layer], 0)
    excess = shared_used + above_after - above_before - shared
    if excess > 0:
        room = 0
        for u in range(n_layers):
            if u == layer:
                room += max(min(occ[u] + m - floors[u], occ[u] - h), 0)
            else:
                room += max(occ[u] - floors[u], 0)
        if excess > room:
            raise ValueError("pool too small: no evictable page left")

    m = 0
    for x in request:
        if req_stamp[layer, x] == stamp:
            raise ValueError("a page is requested twice by one layer in one step")
        req_stamp[layer, x] = stamp
        if x == nt:
            continue
        s = slot_of[layer, x]
        if s >= 0:
            hit_stamp[s] = stamp
        else:
            missed[m] = x
            m += 1

    # Unlink this layer's hits, keeping their previous recency order.
    cur = head[layer] if h else -1
    h = 0
    while cur >= 0:
        nx = next_s[cur]
        if hit_stamp[cur] == stamp:
            p = prev_s[cur]
            if p >= 0:
                next_s[p] = nx
            else:
                head[layer] = nx
            if nx >= 0:
                prev_s[nx] = p
            else:
                tail[layer] = p
            listed[layer] -= 1
            hits[h] = cur
            h += 1
        cur = nx
    own = completed[layer]
    completed[layer] = own + 1
    eff_occ[layer] = occ[layer] + m

    # With priorities, a layer's candidate is searched again only after that layer loses a page.
    if prio.size and excess > 0:
        best[:] = -1
    while excess > 0:
        v = -1
        s = -1
        lowest = 0.0
        oldest = -1.0
        for u in range(n_layers):
            if eff_occ[u] > floors[u] and listed[u] > 0:
                c = head[u]
                low = 0.0
                if prio.size and best[u] >= 0:
                    c = best[u]
                    low = prio[u, row, slot_page[c]]
                elif prio.size:
                    low = prio[u, row, slot_page[c]]
                    cur = next_s[c]
                    while cur >= 0:
                        if prio[u, row, slot_page[cur]] < low:
                            low = prio[u, row, slot_page[cur]]
                            c = cur
                        cur = next_s[cur]
                    best[u] = c
                age = completed[u] - slot_ts[c]
                if v < 0 or low < lowest or (low == lowest and age > oldest):
                    lowest = low
                    oldest = age
                    v = u
                    s = c
        p = prev_s[s]
        nx = next_s[s]
        if p >= 0:
            next_s[p] = nx
        else:
            head[v] = nx
        if nx >= 0:
            prev_s[nx] = p
        else:
            tail[v] = p
        if prio.size:
            best[v] = -1
        slot_of[v, slot_page[s]] = -1
        slot_page[s] = -1
        free[n_free] = s
        n_free += 1
        if occ[v] > floors[v]:
            shared_used -= 1
        occ[v] -= 1
        eff_occ[v] -= 1
        listed[v] -= 1
        excess -= 1

    cold = 0
    for j in range(m + h):
        if j < m:
            x = missed[j]
            n_free -= 1
            s = free[n_free]
            slot_page[s] = x
            slot_of[layer, x] = s
            slot_ts[s] = own + 0.5 * (j / m)
            if not seen[layer, x]:
                seen[layer, x] = True
                cold += 1
            occ[layer] += 1
            if occ[layer] > floors[layer]:
                shared_used += 1
        else:
            s = hits[j - m]
            slot_ts[s] = own + 0.5 + 0.5 * ((j - m) / h)
        tl = tail[layer]
        prev_s[s] = tl
        next_s[s] = -1
        if tl >= 0:
            next_s[tl] = s
        else:
            head[layer] = s
        tail[layer] = s
        listed[layer] += 1

    counters[0] = n_free
    counters[1] = shared_used
    return missed[:m], cold


@numba.njit(cache=True)
def exact(pages, offsets, newest, n_steps, n_layers, n_pages, capacity, floors, prio):
    """Layer-clock LRU pool with a global victim search (`exact_step` on every step and layer):
    the reference `bucketed` approximates."""
    req = np.zeros((n_steps, n_layers), np.int64)
    miss = np.zeros((n_steps, n_layers), np.int64)
    cold = np.zeros((n_steps, n_layers), np.int64)
    occ_hist = np.zeros((n_steps, n_layers), np.int32)
    state = exact_state(n_layers, n_pages, capacity)
    for t in range(n_steps):
        for layer in range(n_layers):
            lo = offsets[t * n_layers + layer]
            hi = offsets[t * n_layers + layer + 1]
            missed, cold[t, layer] = exact_step(
                state, floors, prio, t, t, layer, pages[lo:hi], newest[t]
            )
            req[t, layer] = hi - lo
            miss[t, layer] = len(missed)
        occ_hist[t] = state[8]
    return req, miss, cold, occ_hist
