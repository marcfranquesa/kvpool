"""Priority-driven eviction and the step-wise `Pool`."""

import numpy as np
import pytest
from conftest import make_streams
from test_golden import GOLDEN

from kvpool import Pool, simulate_pool
from kvpool.pool import simulate_pages


def requested(layers, newest):
    """Bool `[layers, steps, pages]`: the page is requested by the layer at the step."""
    out = np.zeros((len(layers), len(newest), newest.max() + 1), bool)
    for layer, (ids, offsets) in enumerate(layers):
        out[layer, np.repeat(np.arange(len(newest)), np.diff(offsets)), ids] = True
    return out


def last_use(layers, newest):
    """Step of each page's latest request so far, -1 before the first."""
    steps = np.arange(len(newest))[None, :, None]
    return np.maximum.accumulate(np.where(requested(layers, newest), steps, -1), axis=1)


def next_use(layers, newest):
    """Belady's priority: minus the step of the page's next request, the current one included."""
    steps = np.arange(len(newest))[None, :, None]
    soon = np.where(requested(layers, newest), steps, np.inf)
    return -np.minimum.accumulate(soon[:, ::-1], axis=1)[:, ::-1]


def reference(layers, newest, capacity, floor, priority, causal=False):
    """Misses `[steps, layers]` of the documented rule, for priorities without ties. `causal`:
    layers still to run in a step are ranked by the previous step's row."""
    held = [set() for _ in layers]
    misses = np.zeros((len(newest), len(layers)), np.int64)
    for t, new in enumerate(newest):
        for layer, (ids, offsets) in enumerate(layers):
            req = set(ids[offsets[t] : offsets[t + 1]].tolist()) - {int(new)}
            misses[t, layer] = len(req - held[layer])
            held[layer] |= req
            while sum(max(len(h) - floor, 0) for h in held) > capacity - floor * len(layers):
                _, u, x = min(
                    (priority[u][t - (causal and u > layer), x], u, x)
                    for u, h in enumerate(held)
                    if len(h) > floor
                    for x in h
                    if u != layer or x not in req
                )
                held[u].remove(x)
    return misses


@pytest.mark.parametrize("case", [case for case, _ in GOLDEN])
def test_equal_priorities_are_the_recency_pool(case):
    seed, steps, n_layers, select, capacity, floor, _ = case
    streams = make_streams(seed, steps=steps, layers=n_layers, select=select)
    flat = np.zeros((n_layers, steps, streams[1].max() + 1))
    lru = simulate_pages(streams, capacity, floor, variant="exact")
    out = simulate_pages(streams, capacity, floor, variant="exact", priority=flat)
    for a, b in zip(lru, out, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("seed", range(4))
def test_last_use_step_is_lru_in_one_layer(seed):
    streams = make_streams(seed, steps=200, layers=1)
    for capacity in (8, 12, 20):
        lru = simulate_pages(streams, capacity, 6, variant="exact")
        out = simulate_pages(streams, capacity, 6, variant="exact", priority=last_use(*streams))
        assert np.array_equal(lru[1], out[1]) and np.array_equal(lru[3], out[3])


@pytest.mark.parametrize("seed", range(8))
def test_next_use_never_loses_to_recency(seed):
    streams = make_streams(seed, steps=120, layers=4)
    for capacity in (26, 32, 48):
        lru = simulate_pages(streams, capacity, 6, variant="exact")[1].sum()
        best = simulate_pages(streams, capacity, 6, variant="exact", priority=next_use(*streams))
        assert best[1].sum() < lru


@pytest.mark.parametrize("kind", ["random", "newest_first", "infinite"])
@pytest.mark.parametrize(("capacity", "floor"), [(26, 6), (20, 2), (9, 0)])
def test_floors_and_pinning_under_adversarial_priorities(kind, capacity, floor):
    layers, newest = make_streams(3, steps=60, layers=3)
    priority = np.random.default_rng(0).random((3, 60, newest.max() + 1), np.float32)
    if kind == "newest_first":  # what was just requested is always the cheapest to drop
        priority -= last_use(layers, newest)
    if kind == "infinite":
        priority[0, :, ::2] = -np.inf
    _, misses, _, occ = simulate_pages(
        (layers, newest), capacity, floor, variant="exact", priority=priority
    )
    assert np.all(occ.sum(axis=1) <= capacity)
    assert np.all(np.maximum(occ - floor, 0).sum(axis=1) <= capacity - floor * 3)
    assert np.all(occ >= min(floor, 6))
    if kind != "infinite":  # the reference has no tie rule
        assert np.array_equal(misses, reference(layers, newest, capacity, floor, priority))


def test_priority_through_simulate_pool_and_bad_values():
    streams = make_streams(4)
    args = (streams, 224, 112, 2048, 16)
    good = next_use(*streams)
    lru = simulate_pool(*args, "exact").totals().misses
    assert simulate_pool(*args, "exact", priority=good).totals().misses < lru
    empty = good[:, :0]
    for bad in (
        good[:-1],
        good[:, :-1],
        good[:, :, :-1],
        good[0],
        empty,
        np.full_like(good, np.nan),
    ):
        with pytest.raises(ValueError):
            simulate_pool(*args, "exact", priority=bad)
    for bad in (good, empty):
        with pytest.raises(ValueError):
            simulate_pool(*args, "bucketed", priority=bad)
    with pytest.raises(ValueError):
        Pool(4, 40, 6, good.shape[2], empty)


@pytest.mark.parametrize("with_priority", [False, True])
@pytest.mark.parametrize("case", [case for case, _ in GOLDEN])
def test_pool_step_by_step_is_the_simulation(case, with_priority):
    seed, steps, n_layers, select, capacity, floor, _ = case
    layers, newest = make_streams(seed, steps=steps, layers=n_layers, select=select)
    n_pages = int(newest.max()) + 1
    priority = (
        np.random.default_rng(seed).random((n_layers, steps, n_pages)) if with_priority else None
    )
    expected = simulate_pages((layers, newest), capacity, floor, variant="exact", priority=priority)
    pool = Pool(n_layers, capacity, floor, n_pages, priority)
    misses = np.zeros_like(expected[1])
    for t in range(steps):
        for layer, (ids, offsets) in enumerate(layers):
            pages = ids[offsets[t] : offsets[t + 1]]
            absent = pages[~pool.resident(layer, pages) & (pages != newest[t])]
            missed = pool.serve(t, layer, pages, newest[t])
            assert np.array_equal(missed, absent) and pool.resident(layer, missed).all()
            misses[t, layer] = len(missed)
    assert np.array_equal(misses, expected[1])


def test_pool_from_budget_is_simulate_pool():
    layers, newest = make_streams(5, steps=80)
    budget = (224, 112, 2048, 16)
    expected = simulate_pool((layers, newest), *budget, "exact").misses
    pool = Pool.from_budget(len(layers), *budget, int(newest.max()) + 1)
    for t in range(len(newest)):
        for layer, (ids, offsets) in enumerate(layers):
            missed = pool.serve(t, layer, ids[offsets[t] : offsets[t + 1]], newest[t])
            assert len(missed) == expected[t, layer]
    assert expected.sum() > simulate_pool((layers, newest), 4096, 112, 2048, 16, "exact").cold.sum()


def test_pool_loads_only_what_is_requested():
    pool = Pool(2, 5, 1, 10)
    assert pool.serve(0, 0, [0, 1, 2], 9).tolist() == [0, 1, 2]
    assert pool.serve(0, 1, [], 9).tolist() == []
    assert pool.serve(1, 0, [0, 3], 9).tolist() == [3]  # 1 and 2 are left out, not loaded
    assert pool.resident(0, [0, 1, 2, 3, 9]).tolist() == [True, True, True, True, False]
    assert pool.serve(1, 1, [5, 6], 9).tolist() == [5, 6]  # full: layer 0 loses its oldest
    assert pool.resident(0, [0, 1, 2, 3]).tolist() == [True, False, True, True]
    for step, layer, pages in [(1, 1, [7]), (2, 2, [7]), (2, 0, [10]), (2, 0, [6, 6])]:
        with pytest.raises(ValueError):
            pool.serve(step, layer, pages, 9)


def test_tie_goes_to_the_older_of_the_lowest_priority_pages():
    # Layer 0 holds 0 then 1, layer 1 holds 2 then 3, loaded in the order 2, 0, 1, 3. Pages 1
    # and 3 share the lowest priority; 1 is the older, though layer 1 holds the oldest page.
    priority = np.zeros((2, 5, 10))
    priority[:, :, [0, 2]] = 1
    pool = Pool(2, 4, 0, 10, priority)
    for step, requests in enumerate([([], [2]), ([0], []), ([1], []), ([], [3]), ([], [4])]):
        for layer, pages in enumerate(requests):
            pool.serve(step, layer, pages, 9)
    assert pool.resident(0, [0, 1]).tolist() == [True, False]
    assert pool.resident(1, [2, 3, 4]).all()


def test_a_layer_left_out_of_a_step_does_not_age():
    pool = Pool(2, 2, 0, 10)
    pool.serve(0, 0, [0], 9)
    pool.serve(0, 1, [1], 9)
    pool.serve(1, 0, [], 9)
    pool.serve(2, 1, [2], 9)  # both layers have run twice: the tie goes to the lower layer
    assert not pool.resident(0, [0])[0] and pool.resident(1, [1, 2]).all()


def test_a_failed_serve_changes_nothing():
    pool = Pool(1, 2, 0, 10)
    pool.serve(0, 0, [0, 1], 9)
    for bad in ([0, 2, 3], [2, 2]):  # more than fits beside the pinned page 0; a repeat
        with pytest.raises(ValueError):
            pool.serve(1, 0, bad, 9)
        assert pool.resident(0, [0, 1, 2, 3]).tolist() == [True, True, False, False]
    assert pool.serve(1, 0, [0, 2], 9).tolist() == [2]
    assert pool.resident(0, [0, 1, 2]).tolist() == [True, False, True]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(("capacity", "floor"), [(26, 6), (20, 2), (9, 0)])
def test_set_priority_layer_by_layer(causal, capacity, floor):
    # Causal: a layer's row is replaced as it is served, so the layers still to run in the step
    # hold the previous step's. Otherwise all rows are replaced before the step, as a table reads.
    layers, newest = make_streams(3, steps=60, layers=3)
    n_pages = int(newest.max()) + 1
    table = np.random.default_rng(1).random((3, 60, n_pages), np.float32)
    pool = Pool(3, capacity, floor, n_pages)
    misses = np.zeros((60, 3), np.int64)
    for t in range(60):
        for layer, (ids, offsets) in enumerate(layers):
            for u in [layer] if causal else range(3 * (layer == 0)):
                pool.set_priority(u, table[u, t])
            missed = pool.serve(t, layer, ids[offsets[t] : offsets[t + 1]], newest[t])
            misses[t, layer] = len(missed)
    assert np.array_equal(misses, reference(layers, newest, capacity, floor, table, causal))
    as_table = simulate_pages((layers, newest), capacity, floor, variant="exact", priority=table)
    assert np.array_equal(misses, as_table[1]) != causal


def test_set_priority_rejects_bad_calls():
    pool = Pool(2, 4, 0, 10)
    bad = [(2, np.zeros(10)), (0, np.zeros(9)), (0, np.full(10, np.nan))]
    bad += [(True, np.ones(10)), (0.0, np.ones(10))]  # a mask and a float are not a layer
    for layer, values in bad:
        with pytest.raises(ValueError):
            pool.set_priority(layer, values)
    assert not pool._prio.size
    with pytest.raises(ValueError):
        Pool(2, 4, 0, 10, np.zeros((2, 3, 10))).set_priority(0, np.zeros(10))


def test_set_priority_victims_by_hand():
    def row(values):
        out = np.zeros(10, np.float32)
        out[list(values)] = list(values.values())
        return out

    pool = Pool(2, 3, 0, 10)
    pool.set_priority(0, row({0: 1}))
    pool.serve(0, 0, [0], 9)
    pool.set_priority(1, row({1: 2, 2: 20}))
    pool.serve(0, 1, [1, 2], 9)
    pool.set_priority(0, row({0: 10, 3: 9}))
    pool.serve(1, 0, [3], 9)  # layer 1 is still ranked by its step-0 values: page 1 goes
    assert pool.resident(0, [0, 3]).all() and pool.resident(1, [1, 2]).tolist() == [False, True]
    pool.set_priority(1, row({2: 0, 4: 5}))
    pool.serve(1, 1, [4], 9)  # by its new values page 2 is the lowest in the pool
    assert pool.resident(0, [0, 3]).all() and pool.resident(1, [2, 4]).tolist() == [False, True]
