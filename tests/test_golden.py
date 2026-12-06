"""Frozen outputs on seeded synthetic streams.

The counts and digests were recorded when both kernels agreed, per step and layer, with an
independent reference implementation. A change here is a change of behaviour.
"""

import hashlib

import numpy as np
import pytest
from conftest import make_streams

from kvpool.pool import simulate_pages

# (seed, steps, layers, select, capacity, floor, bucket) -> variant: (misses, cold, digest)
GOLDEN = [
    (
        (10, 200, 6, 8, 80, 8, 16),
        {"bucketed": (1193, 298, "ab010651ca58c755"), "exact": (1193, 298, "6efd7aec7a6cf86e")},
    ),
    (
        (11, 300, 12, 5, 96, 5, 8),
        {"bucketed": (2637, 652, "160b67e941cc198d"), "exact": (2474, 652, "b08410bdc3c53cc0")},
    ),
    (
        (12, 150, 48, 4, 300, 4, 32),
        {"bucketed": (4285, 1925, "d69617122e56037b"), "exact": (4080, 1925, "dc1040f1903ee948")},
    ),
    (
        (13, 400, 3, 16, 70, 16, 1024),
        {"bucketed": (2130, 188, "9b6cf932e7cf9625"), "exact": (2132, 188, "9fccfb4ae748d354")},
    ),
]


@pytest.mark.parametrize(("case", "expected"), GOLDEN)
def test_golden(case, expected):
    seed, steps, layers, select, capacity, floor, bucket = case
    streams = make_streams(seed, steps=steps, layers=layers, select=select)
    for variant, (misses, cold, digest) in expected.items():
        out = simulate_pages(streams, capacity, floor, variant=variant, bucket_pages=bucket)
        h = hashlib.sha256()
        for a in out:
            h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
        assert (int(out[1].sum()), int(out[2].sum()), h.hexdigest()[:16]) == (misses, cold, digest)
