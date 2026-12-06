# kvpool

A KV-cache page pool shared across transformer layers: a simulator that replays recorded page
selections, and the GPU kernels that run the pool inside a decode loop.

With sparse attention, each layer reads only a few pages of the KV cache per decode step, so only
those need to sit in GPU memory. Giving every layer the same share wastes memory: some layers keep
returning to the same pages, others roam. `kvpool` gives all layers one pool. Each layer keeps a
small private floor, enough for what it selects in one step; the rest is shared, and when the pool
is full it evicts the least recently used page of any layer above its floor: of the whole pool in
the `exact` variant, of one bucket of slots (the search a GPU can afford) in the default `bucketed`.

The package has two halves. The simulator (NumPy + Numba, CPU) takes the pages each layer
selected at each decode step and returns requests, misses, cold misses and occupancy per step and
layer. `kvpool.serve` (optional, PyTorch + Triton, one CUDA GPU) serves a batch of requests with
the pool on the GPU and all keys and values in pinned host memory; see
[GPU benchmark](#gpu-benchmark).

`exact` also takes `priority=`, floats `[layers, steps, pages]`, higher = keep: at step `t` the pool
evicts the lowest `priority[owner layer][t, page]` and recency only breaks ties. All layers are
compared on one scale, so per-layer scores must be normalised by the caller. `kvpool.Pool` is the
same pool driven one `serve(step, layer, pages, newest)` at a time, with `resident(layer, pages)`.

When a layer's priorities are only known as that layer runs, build the `Pool` without a table and
call `set_priority(layer, values)`, one float per page, before serving the layer: the pool ranks
that layer's pages by them until the next call, and the layers still to run in the step keep the
values they had.

## Install

```sh
uv add "kvpool @ git+https://github.com/marcfranquesa/kvpool"
```

To work on it:

```sh
git clone https://github.com/marcfranquesa/kvpool && cd kvpool
uv sync --locked && uv run pytest  # GPU tests are skipped; run them with: uv run --extra gpu pytest
```

## Use

```python
import numpy as np
from kvpool import simulate_pool

# Two layers, three decode steps. Per layer: flat page ids in selection rank order, and the
# offsets that split them into steps. `newest` is the page being written at each step.
layers = [
    (np.array([0, 1, 9, 2, 0, 9, 1, 2, 9], np.int32), np.array([0, 3, 6, 9])),
    (np.array([4, 5, 9, 4, 5, 9, 4, 5, 9], np.int32), np.array([0, 3, 6, 9])),
]
newest = np.array([9, 9, 9], np.int32)

result = simulate_pool(
    (layers, newest),
    budget_tokens_per_layer=64,  # memory budget, in tokens of KV per layer
    floor_tokens=48,  # private share of each layer: its selection plus the newest page
    record_bytes=2048,  # bytes of keys and values per token in one layer
    page_size=16,
)
print(result.misses)  # pages, [steps, layers]
print(result.totals())  # PoolTotals(requests=288, misses=80, cold=80), in tokens
print(result.mean_occupancy(warmup=0))  # tokens held per layer, newest page included
```

The budget is in bytes: `layers * budget_tokens_per_layer * record_bytes`. The pool's own
bookkeeping (4 bytes per cached token and per layer) is paid from it, so a pool is compared with
an equal split of the same memory, not of the same number of slots.

## GPU benchmark

```sh
uv run --extra gpu python -m kvpool.serve.bench --prompt book.txt
```

`--prompt` is any long plain-text file. It is tokenised, and each request gets a window of it as
its prompt, the windows spread evenly over the text; it must hold at least one prompt's worth of
tokens. The benchmark then decodes 32 requests of 32,768 tokens with Qwen3-30B-A3B (FP8 experts),
4,096 tokens of KV cache per layer and Quest selecting 2,048, once with an equal split and
per-layer LRU and once with the shared pool, 10 alternated repetitions of 64 warm-up and 96 timed
steps. Needs one FP8 GPU (compute capability 8.9+) holding the whole bf16 model, 140 GB at these
sizes, and 240 GB of host memory; `--help` lists the sizes that can be reduced.

Both arms get the same number of KV page slots; the controllers' own bookkeeping is not charged
to either, unlike in the simulator.

## Licence

MIT, see [LICENSE](LICENSE).
