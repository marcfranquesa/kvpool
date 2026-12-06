"""A KV-cache page pool shared across transformer layers, replayed on recorded page selections."""

from kvpool.pool import Pool, PoolResult, PoolStreams, PoolTotals, simulate_pool

__all__ = ["Pool", "PoolResult", "PoolStreams", "PoolTotals", "simulate_pool"]
