"""Typed entry point: per-layer page streams in, per-step counts out."""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kvpool import _kernels

Variant = Literal["bucketed", "exact"]

# Bookkeeping charged against the byte budget: per cached token slot and per layer.
SLOT_STATE_BYTES = 4
LAYER_STATE_BYTES = 4


class PoolStreams(NamedTuple):
    """Page requests of one decode. A plain `(layers, newest)` tuple is accepted wherever this is.

    `layers[l] = (page_ids, offsets)`: `page_ids[offsets[t]:offsets[t + 1]]` are the pages layer
    `l` selects at step `t`, best rank first, without repeats. `newest[t]` is the page being
    written at step `t`; a layer may list it (it then counts as a request and a hit).
    """

    layers: Sequence[tuple[ArrayLike, ArrayLike]]
    newest: ArrayLike


class PoolTotals(NamedTuple):
    """Token counts summed over steps and layers."""

    requests: int
    misses: int
    cold: int


@dataclass(frozen=True)
class PoolResult:
    """Counts in pages, shape `[steps, layers]`.

    `cold` are first-ever requests of a page by a layer (misses under any policy). `occupancy`
    is the number of pages a layer holds at the end of a step, without the newest page.
    """

    requests: NDArray[np.int64]
    misses: NDArray[np.int64]
    cold: NDArray[np.int64]
    occupancy: NDArray[np.int32]
    page_size: int

    def totals(self, warmup: int = 0) -> PoolTotals:
        """Requests, misses and cold misses in tokens, skipping the first `warmup` steps."""
        return PoolTotals(
            *(
                int(a[warmup:].sum()) * self.page_size
                for a in (self.requests, self.misses, self.cold)
            )
        )

    def mean_occupancy(self, warmup: int = 128) -> NDArray[np.float64]:
        """Mean tokens held per layer, newest page included, after `warmup` steps.

        A run no longer than `warmup` is averaged whole.
        """
        occ = self.occupancy[warmup:] if len(self.occupancy) > warmup else self.occupancy
        return (occ.mean(axis=0) + 1.0) * self.page_size


def capacity_pages(
    n_layers: int,
    budget_tokens_per_layer: int,
    floor_tokens: int,
    record_bytes: int,
    page_size: int,
) -> tuple[int, int]:
    """`(total page slots, private page slots per layer)` that fit the byte budget.

    The budget is `n_layers * budget_tokens_per_layer * record_bytes` bytes and also pays for
    the pool's own bookkeeping, so the pool holds slightly fewer pages than an equal split of
    the same budget. Each layer's floor leaves one page aside for the newest page.
    """
    if min(n_layers, record_bytes, page_size) <= 0:
        raise ValueError("n_layers, record_bytes and page_size must be positive")
    if budget_tokens_per_layer % page_size or floor_tokens % page_size:
        raise ValueError(f"budget and floor must be multiples of page_size={page_size}")
    if floor_tokens < page_size:
        raise ValueError("floor_tokens must hold at least the newest page")
    budget_bytes = n_layers * budget_tokens_per_layer * record_bytes
    slots = (budget_bytes - n_layers * LAYER_STATE_BYTES) // (record_bytes + SLOT_STATE_BYTES)
    shared = (slots - n_layers * floor_tokens) // page_size
    if shared < 0:
        raise ValueError(
            f"budget of {budget_tokens_per_layer} tokens per layer cannot hold the floor of "
            f"{floor_tokens} plus bookkeeping"
        )
    floor = floor_tokens // page_size - 1
    return n_layers * floor + shared, floor


def _int_array(values: ArrayLike, dtype: type, what: str) -> np.ndarray:
    """Cast to `dtype`, refusing non-integers and values the cast would change."""
    arr = np.asarray(values)
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{what} must be integers")
    if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(dtype).max):
        raise ValueError(f"{what} must be in [0, {np.iinfo(dtype).max}]")
    return np.ascontiguousarray(arr, dtype=dtype)


def _pack(streams: PoolStreams) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Interleave per-layer streams step by step; returns `(pages, offsets, newest, n_pages)`."""
    layers, newest = streams
    newest = _int_array(newest, np.int32, "newest")
    if newest.ndim != 1 or not len(newest) or not layers:
        raise ValueError("need at least one layer, one step and a 1-D newest array")
    n_steps, n_layers = len(newest), len(layers)
    ids, starts = [], []
    for page_ids, offsets in layers:
        page_ids = _int_array(page_ids, np.int32, "page ids")
        offsets = _int_array(offsets, np.int64, "offsets")
        if (
            page_ids.ndim != 1
            or offsets.shape != (n_steps + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(page_ids)
            or np.any(np.diff(offsets) < 0)
        ):
            raise ValueError(
                "offsets must be non-decreasing int[steps + 1] from 0 to len(page_ids)"
            )
        ids.append(page_ids)
        starts.append(offsets)

    counts = np.stack([np.diff(o) for o in starts], axis=1)  # [steps, layers]
    out_offsets = np.zeros(n_steps * n_layers + 1, np.int64)
    np.cumsum(counts.ravel(), out=out_offsets[1:])
    pages = np.empty(out_offsets[-1], np.int32)
    for layer, (page_ids, offsets) in enumerate(zip(ids, starts, strict=True)):
        dst = out_offsets[layer:-1:n_layers]
        # Position of every id of this layer: its step's destination plus its rank in the step.
        step_of = np.repeat(np.arange(n_steps), counts[:, layer])
        pages[dst[step_of] + np.arange(len(page_ids)) - offsets[step_of]] = page_ids
    n_pages = max(int(pages.max(initial=-1)), int(newest.max(initial=-1))) + 1
    return pages, out_offsets, newest, n_pages


def _capacity_floors(capacity: int, floors: ArrayLike, n_layers: int) -> tuple[int, np.ndarray]:
    capacity = operator.index(capacity)
    floors = np.broadcast_to(_int_array(floors, np.int64, "floors"), (n_layers,)).copy()
    # Python integers: an int64 sum of huge floors could wrap around and pass the check.
    if not 0 < capacity < 2**31 - 1 or sum(int(f) for f in floors) > capacity:
        raise ValueError("need sum(floors) <= capacity and 0 < capacity < 2**31 - 1")
    return capacity, floors


def _validated_priority(priority: ArrayLike | None, n_layers: int, n_pages: int) -> np.ndarray:
    if priority is None:
        return np.empty((0, 0, 0), np.float32)
    prio = np.ascontiguousarray(priority, np.float32)
    if prio.ndim != 3 or len(prio) != n_layers or prio.shape[2] < n_pages or not prio.size:
        raise ValueError("priority must be [layers, steps, pages]")
    if np.isnan(prio).any():
        raise ValueError("priority must hold no NaN")
    return prio


class Pool:
    """The exact pool driven one layer of one step at a time, for callers that decide between
    steps what to request. `priority` is as in `simulate_pool`; without one, `set_priority`
    gives a layer its priorities as the decode goes.

    `serve` must be called in step order and, inside a step, layer order; a layer left out of
    a step keeps its pages but does not age.
    """

    def __init__(
        self,
        n_layers: int,
        capacity: int,
        floors: ArrayLike,
        n_pages: int,
        priority: ArrayLike | None = None,
    ):
        capacity, self._floors = _capacity_floors(capacity, floors, n_layers)
        self._prio = _validated_priority(priority, n_layers, n_pages)
        self._state = _kernels.exact_state(n_layers, n_pages, capacity)
        self._slot_of = self._state[12]
        self._last = -1
        self._live = False  # priorities come from `set_priority`, in the one row of `_prio`

    @classmethod
    def from_budget(
        cls,
        n_layers: int,
        budget_tokens_per_layer: int,
        floor_tokens: int,
        record_bytes: int,
        page_size: int,
        n_pages: int,
        priority: ArrayLike | None = None,
    ) -> "Pool":
        """The pool `simulate_pool` runs for the same byte budget."""
        capacity, floor = capacity_pages(
            n_layers, budget_tokens_per_layer, floor_tokens, record_bytes, page_size
        )
        return cls(n_layers, capacity, floor, n_pages, priority)

    def resident(self, layer: int, pages: ArrayLike) -> NDArray[np.bool_]:
        """Which of `pages` layer `layer` holds. The newest page lives outside the pool."""
        return self._slot_of[layer, _int_array(pages, np.int32, "page ids")] >= 0

    def set_priority(self, layer: int, values: ArrayLike) -> None:
        """Replace `layer`'s priorities, one float per page, higher = keep. They rank its pages
        in every later eviction until replaced; a layer never set has 0 everywhere. Only for
        a pool built without a `priority` table."""
        n_layers, n_pages = self._slot_of.shape
        values = np.asarray(values, np.float32)
        if self._prio.size and not self._live:
            raise ValueError("this pool reads its priorities from a table")
        if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
            raise ValueError("layer must be an integer")
        if not 0 <= layer < n_layers or values.shape != (n_pages,) or np.isnan(values).any():
            raise ValueError(f"need a valid layer and {n_pages} priorities, none NaN")
        if not self._live:
            self._prio = np.zeros((n_layers, 1, n_pages), np.float32)
            self._live = True
        self._prio[layer, 0] = values

    def serve(self, step: int, layer: int, pages: ArrayLike, newest: int) -> NDArray[np.int32]:
        """Request `pages` (no repeats) for `layer` at `step`; returns those that missed and
        were loaded. Pages left out are neither loaded nor protected from eviction. A call
        that raises changes nothing and can be repeated."""
        n_layers, n_pages = self._slot_of.shape
        pages = _int_array(pages, np.int32, "page ids")
        now = step * n_layers + layer
        if not (0 <= layer < n_layers and self._last < now < 2**31 - 2):
            raise ValueError("serve needs a valid layer and increasing (step, layer)")
        if pages.ndim != 1 or pages.max(initial=0) >= n_pages:
            raise ValueError(f"pages must be 1-D ids below n_pages={n_pages}")
        if len(np.unique(pages)) != len(pages):
            raise ValueError("a page is requested twice by one layer in one step")
        row = 0 if self._live else step
        if self._prio.size and row >= self._prio.shape[1]:
            raise ValueError("priority has no row for this step")
        missed, _ = _kernels.exact_step(
            self._state, self._floors, self._prio, row, step, layer, pages, newest
        )
        self._last = now
        return missed


def simulate_pages(
    streams: PoolStreams | tuple,
    capacity: int,
    floors: ArrayLike,
    *,
    variant: Variant = "bucketed",
    bucket_pages: int = 1024,
    priority: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run a pool of `capacity` page slots with `floors` private slots per layer (scalar or
    one per layer). Returns `(requests, misses, cold, occupancy)`, each `[steps, layers]`.

    `simulate_pool` is this plus the byte-budget arithmetic, and documents `priority`.
    """
    if variant not in ("bucketed", "exact"):
        raise ValueError(f"variant must be 'bucketed' or 'exact', got {variant!r}")
    pages, offsets, newest, n_pages = _pack(PoolStreams(*streams))
    n_steps, n_layers = len(newest), len(streams[0])
    capacity, floors = _capacity_floors(capacity, floors, n_layers)
    if n_steps * n_layers >= 2**31 - 1:
        raise ValueError("steps * layers must fit in int32")
    prio = _validated_priority(priority, n_layers, n_pages)
    if priority is not None and (variant != "exact" or prio.shape[1] != n_steps):
        raise ValueError("priority needs variant='exact' and one row per step")
    if variant == "exact":
        return _kernels.exact(
            pages, offsets, newest, n_steps, n_layers, n_pages, capacity, floors, prio
        )
    bucket_pages = operator.index(bucket_pages)
    if bucket_pages <= 0:
        raise ValueError("bucket_pages must be positive")
    max_request = int(np.diff(offsets).max(initial=0))
    # The kernel's int64 timestamps span four sub-step phases, each wider than a request.
    if n_steps * 4 * max(256, 2 * max_request) >= 2**62:
        raise ValueError("steps * request length too large for int64 timestamps")
    return _kernels.bucketed(
        pages, offsets, newest, n_steps, n_layers, n_pages, capacity, floors,
        _kernels.free_stack_order(capacity, bucket_pages), bucket_pages, max_request,
    )  # fmt: skip


def simulate_pool(
    streams: PoolStreams | tuple,
    budget_tokens_per_layer: int,
    floor_tokens: int,
    record_bytes: int,
    page_size: int = 16,
    variant: Variant = "bucketed",
    *,
    bucket_pages: int = 1024,
    priority: ArrayLike | None = None,
) -> PoolResult:
    """Replay one decode through a KV-cache pool shared by all layers.

    All layers together get the bytes of `budget_tokens_per_layer` tokens each, at
    `record_bytes` per cached token (keys and values of one layer). Every layer keeps
    `floor_tokens` to itself, enough for what it selects in one step; the rest is shared, and
    when it is full the pool evicts its least recently used page, whichever layer owns it.

    `variant="bucketed"` searches victims in one bucket of `bucket_pages` slots at a time, as a
    GPU implementation would; `variant="exact"` searches the whole pool.

    `priority` (`variant="exact"` only) replaces recency as the eviction order: floats
    `[layers, steps, pages]`, higher = keep, held as float32. When a layer needs room at step
    `t`, the pool evicts the page with the lowest `priority[owner layer][t, page]` among layers
    above their floor, never a page the running layer requested in this step; recency only
    breaks ties. Values of all layers are compared as they are, so they must share one scale
    (per-layer scores need normalising first).
    """
    layers = streams[0]
    capacity, floor = capacity_pages(
        len(layers), budget_tokens_per_layer, floor_tokens, record_bytes, page_size
    )
    requests, misses, cold, occupancy = simulate_pages(
        streams, capacity, floor, variant=variant, bucket_pages=bucket_pages, priority=priority
    )
    return PoolResult(requests, misses, cold, occupancy, page_size)
