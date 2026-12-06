import numpy as np
import pytest
from conftest import make_streams

from kvpool import PoolStreams, simulate_pool
from kvpool.pool import capacity_pages, simulate_pages

PAGE = 16
SELECT = 6
FLOOR = (SELECT + 1) * PAGE  # the selection plus the newest page
RECORD = 2048


@pytest.mark.parametrize("variant", ["bucketed", "exact"])
@pytest.mark.parametrize("budget", [FLOOR + PAGE, 2 * FLOOR, 4 * FLOOR])
def test_invariants(variant, budget):
    layers, newest = make_streams(0)
    res = simulate_pool((layers, newest), budget, FLOOR, RECORD, PAGE, variant, bucket_pages=8)
    capacity, floor = capacity_pages(len(layers), budget, FLOOR, RECORD, PAGE)

    assert res.requests.shape == (len(newest), len(layers))
    assert np.all(res.requests == SELECT + 1)
    assert np.all(res.cold <= res.misses) and np.all(res.misses <= SELECT)
    assert np.all(res.occupancy.sum(axis=1) <= capacity)
    assert np.all(
        np.maximum(res.occupancy - floor, 0).sum(axis=1) <= capacity - floor * len(layers)
    )
    # A layer never drops below what it just selected.
    assert np.all(res.occupancy >= SELECT)
    for layer, (ids, offsets) in enumerate(layers):
        first_seen = set()
        for t in range(len(newest)):
            first_seen.update(set(ids[offsets[t] : offsets[t + 1]].tolist()) - {int(newest[t])})
        assert res.cold[:, layer].sum() == len(first_seen)


@pytest.mark.parametrize("variant", ["bucketed", "exact"])
def test_unbounded_pool_only_misses_cold(variant):
    streams = make_streams(1)
    res = simulate_pool(streams, 4096, FLOOR, RECORD, PAGE, variant)
    assert np.array_equal(res.misses, res.cold)
    assert res.misses.sum() > 0


def test_more_budget_never_hurts_exact_single_layer():
    # One layer: the pool is plain LRU, which has the inclusion property.
    streams = make_streams(2, layers=1, steps=200)
    misses = [
        simulate_pages(streams, cap, SELECT, variant="exact")[1].sum() for cap in range(SELECT, 30)
    ]
    assert misses == sorted(misses, reverse=True) and misses[0] > misses[-1]


def test_single_layer_matches_lru_by_hand():
    # Capacity 2. Steps: {0,1} {2,0} {1,2}; page 9 is the newest and always a hit.
    # Step 1: 2 misses, evicts 1 (0 was hit). Step 2: 1 misses, evicts 0 (older than the
    # pages of step 1, which are both pinned by the current selection anyway).
    ids = np.array([0, 1, 9, 2, 0, 9, 1, 2, 9], np.int32)
    offsets = np.array([0, 3, 6, 9], np.int64)
    newest = np.array([9, 9, 9], np.int32)
    for variant in ("bucketed", "exact"):
        req, miss, cold, occ = simulate_pages(([(ids, offsets)], newest), 2, 2, variant=variant)
        assert req.ravel().tolist() == [3, 3, 3]
        assert miss.ravel().tolist() == [2, 1, 1]
        assert cold.ravel().tolist() == [2, 1, 0]
        assert occ.ravel().tolist() == [2, 2, 2]


def test_sharing_beats_isolation():
    # Layer 0 cycles through 8 pages, layer 1 re-reads the same 2: sharing moves slots to 0.
    steps = 64
    newest = np.full(steps, 99, np.int32)
    offsets = np.arange(steps + 1, dtype=np.int64) * 2
    busy = np.stack([np.arange(steps) % 8, (np.arange(steps) + 1) % 8], axis=1).ravel()
    idle = np.tile([20, 21], steps)
    streams = ([(busy.astype(np.int32), offsets), (idle.astype(np.int32), offsets)], newest)
    for variant in ("bucketed", "exact"):
        isolated = simulate_pages(streams, 10, 5, variant=variant)[1].sum()
        pooled = simulate_pages(streams, 10, 2, variant=variant)[1].sum()
        assert pooled == 8 + 2 < isolated


def test_totals_and_mean_occupancy():
    streams = make_streams(3, steps=160)
    res = simulate_pool(PoolStreams(*streams), 2 * FLOOR, FLOOR, RECORD)
    total = res.totals()
    assert total.requests == res.requests.sum() * PAGE == 160 * 4 * (SELECT + 1) * PAGE
    assert total.misses == res.misses.sum() * PAGE and total.cold == res.cold.sum() * PAGE
    assert res.totals(warmup=128).misses == res.misses[128:].sum() * PAGE
    np.testing.assert_allclose(res.mean_occupancy(), (res.occupancy[128:].mean(axis=0) + 1) * PAGE)
    np.testing.assert_allclose(
        res.mean_occupancy(warmup=1000), (res.occupancy.mean(axis=0) + 1) * PAGE
    )


def test_capacity_pays_for_bookkeeping():
    # 48 layers at 4,096 tokens and 2,048 bytes per token: an uncharged pool would share
    # 48 * 128 = 6,144 pages; bookkeeping costs 24 of them. Each layer keeps 127 private pages.
    capacity, floor = capacity_pages(48, 4096, 2048, 2048, 16)
    assert (capacity, floor) == (48 * 127 + 6120, 127)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget_tokens_per_layer": 100},
        {"floor_tokens": 0},
        {"budget_tokens_per_layer": FLOOR},
        {"variant": "other"},
        {"bucket_pages": 0},
    ],
)
def test_rejects_bad_arguments(kwargs):
    args = {"budget_tokens_per_layer": 2 * FLOOR, "floor_tokens": FLOOR, "record_bytes": RECORD}
    with pytest.raises(ValueError):
        simulate_pool(make_streams(4), **{**args, **kwargs})


def test_rejects_bad_streams():
    layers, newest = make_streams(5)
    ids, offsets = layers[0]
    bad = [
        ([(ids, offsets[:-1])], newest),
        ([(-ids - 1, offsets)], newest),
        ([(ids.astype(np.float64) + 0.5, offsets)], newest),
        ([(ids.astype(np.int64) + 2**32, offsets)], newest),
        ([(np.repeat(ids[:1], len(ids)), offsets)], newest),
        ([], newest),
        ([(ids[:0], offsets[:1])], newest[:0]),
    ]
    for streams in bad:
        with pytest.raises(ValueError):
            simulate_pool(streams, 2 * FLOOR, FLOOR, RECORD)


@pytest.mark.parametrize(
    ("capacity", "floors"),
    [(40, [2**62] * 4), (40, 1.5), (40, -1), (0, 0), (40, 11), (4, 0)],
)
def test_rejects_bad_capacity(capacity, floors):
    # The last case is a pool smaller than one step's selection.
    with pytest.raises(ValueError):
        simulate_pages(make_streams(6), capacity, floors)


def test_rejects_fractional_bucket():
    with pytest.raises(TypeError):
        simulate_pool(make_streams(7), 2 * FLOOR, FLOOR, RECORD, bucket_pages=0.5)


@pytest.mark.parametrize("variant", ["bucketed", "exact"])
def test_empty_selections(variant):
    # Layer 1 selects nothing; layer 0 selects one page at even steps only.
    newest = np.arange(10, 16, dtype=np.int32)
    busy = (np.array([0, 1, 2], np.int32), np.array([0, 1, 1, 2, 2, 3, 3]))
    idle = (np.zeros(0, np.int32), np.zeros(7, np.int64))
    req, miss, cold, occ = simulate_pages(([busy, idle], newest), 2, 0, variant=variant)
    assert req.sum() == miss.sum() == cold.sum() == 3
    assert occ[:, 1].sum() == 0 and occ[-1, 0] == 2
