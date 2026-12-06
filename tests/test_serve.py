"""The GPU cache controllers against the simulator, and the decode loop against `transformers`.

`ReferencePool` restates the pool controller kernel in NumPy, statement by statement. Without a
GPU it is checked against the `bucketed` simulator: misses and occupancy of every layer at every
step, for several request indices. With one, the Triton kernels are checked against it page by
page and slot by slot, and against the simulator.
"""

import numpy as np
import pytest
from conftest import make_streams

from kvpool.pool import simulate_pages
from kvpool.serve.kernels import free_stack_order

EVICTED = np.int64(2**62)


class ReferencePool:
    """`_gpu_layer_clock_bucketed_controller_kernel` for one request, in NumPy."""

    def __init__(self, n_layers, capacity, floors, n_pages, bucket_size, request=0):
        self.n_layers, self.capacity, self.request = n_layers, capacity, request
        self.floors = np.broadcast_to(np.asarray(floors, np.int64), (n_layers,))
        self.shared = capacity - int(self.floors.sum())
        self.bucket_size = bucket_size
        self.n_buckets = -(-capacity // bucket_size)
        self.slot_layer = np.full(capacity, -1, np.int64)
        self.slot_page = np.full(capacity, -1, np.int64)
        self.slot_ts = np.zeros(capacity, np.int64)
        self.hit_stamp = np.zeros(capacity, np.int64)
        self.free = list(free_stack_order(capacity, bucket_size))
        self.occ = np.zeros(n_layers, np.int64)
        self.used = 0
        self.page2slot = np.full((n_layers, n_pages), -1, np.int64)

    def step(self, t, layer, pages):
        """Returns `(missed pages, slot of every page)` for one layer's selection at step `t`."""
        pages = np.asarray(pages, np.int64)
        fl, k = self.floors, len(pages)
        base_ts, stamp = t << 10, t * self.n_layers + layer + 1
        slots = self.page2slot[layer, pages]
        hit = slots >= 0
        self.slot_ts[slots[hit]] = base_ts + 512 + (k - 1 - np.flatnonzero(hit))
        self.hit_stamp[slots[hit]] = stamp
        missed = pages[~hit]

        target = self.occ[layer] + len(missed)
        excess = (
            self.used
            - max(self.occ[layer] - fl[layer], 0)
            + max(target - fl[layer], 0)
            - self.shared
        )
        start = (t + layer + self.request) % self.n_buckets
        for b_try in range(self.n_buckets):
            if excess <= 0:
                break
            lo = ((start + b_try) % self.n_buckets) * self.bucket_size
            s_idx = np.arange(lo, min(lo + self.bucket_size, self.capacity))
            owner = self.slot_layer[s_idx]
            safe = np.maximum(owner, 0)
            eff = np.where(owner == layer, target, self.occ[safe])
            eligible = (owner >= 0) & (self.hit_stamp[s_idx] != stamp) & (eff > fl[safe])
            key = self.slot_ts[s_idx] - np.where(owner <= layer, 1024, 0)
            key[~eligible] = EVICTED
            while excess > 0 and key.min() < EVICTED:
                i = int(np.argmin(key))
                s, v = s_idx[i], owner[i]
                self.page2slot[v, self.slot_page[s]] = -1
                self.slot_layer[s] = self.slot_page[s] = -1
                self.free.append(s)
                key[i] = EVICTED
                if v == layer:
                    self.used -= self.occ[layer] > fl[layer]
                    target -= 1
                self.used -= v != layer
                self.occ[v] -= 1
                if (target if v == layer else self.occ[v]) <= fl[v]:
                    key[owner == v] = EVICTED
                excess -= 1
        assert excess <= 0, "no evictable page left"

        for j, page in enumerate(missed[::-1]):
            s = self.free.pop()
            self.slot_layer[s], self.slot_page[s] = layer, page
            self.page2slot[layer, page] = s
            self.slot_ts[s] = base_ts + 256 + j
            self.used += self.occ[layer] >= fl[layer]
            self.occ[layer] += 1
        return missed, self.page2slot[layer, pages].copy()


def history(streams, t, layer):
    """Pages layer `layer` selects at step `t`, without the newest page (listed last)."""
    ids, offsets = streams[0][layer]
    return ids[offsets[t] : offsets[t + 1] - 1]


def simulate_request(streams, request, capacity, floors, bucket):
    """`(misses, occupancy)` of the simulator for request index `request`. The GPU kernel starts
    its victim scan at bucket `(step + layer + request) % n_buckets`, the simulator at
    `(step + layer) % n_buckets`: `request` empty steps in front put the simulator in phase."""
    layers, newest = streams
    pad = np.zeros(request, np.int64)
    late = [(ids, np.concatenate([pad, offsets])) for ids, offsets in layers]
    late_newest = np.concatenate([newest[:1].repeat(request), newest])
    _, misses, _, occupancy = simulate_pages(
        (late, late_newest), capacity, floors, bucket_pages=bucket
    )
    assert not misses[:request].any()
    return misses[request:], occupancy[request:]


@pytest.mark.parametrize(
    ("seed", "layers", "capacity", "floor", "bucket"),
    [(0, 4, 40, 6, 16), (1, 4, 30, 6, 64), (2, 6, 77, 8, 16), (3, 3, 64, 12, 32)],
)
def test_pool_controller_reference_equals_bucketed_simulator(seed, layers, capacity, floor, bucket):
    streams = make_streams(seed, steps=64, layers=layers, select=floor)
    for request in range(4):
        misses, occupancy = simulate_request(streams, request, capacity, floor, bucket)
        assert misses.sum() > misses[0].sum() + 20, "streams must force evictions"
        ref = ReferencePool(layers, capacity, floor, int(streams[1].max()) + 1, bucket, request)
        for t in range(64):
            for layer in range(layers):
                missed, _ = ref.step(t, layer, history(streams, t, layer))
                assert len(missed) == misses[t, layer], (request, t, layer)
            np.testing.assert_array_equal(ref.occ, occupancy[t])


def test_benchmark_prompts_are_evenly_spread_windows_of_the_text():
    from kvpool.serve.bench import windows

    ids = list(range(100))
    assert windows(ids, 3, 20) == [ids[0:20], ids[40:60], ids[80:100]]
    assert windows(ids, 3, 90) == [ids[0:90], ids[5:95], ids[10:100]]
    assert windows(ids, 1, 100) == [ids]
    with pytest.raises(ValueError, match="fewer than 101"):
        windows(ids, 2, 101)


def test_equal_split_rejects_budgets_that_are_not_whole_pages():
    from kvpool.serve.engine import equal_split

    capacity, equal, pool = equal_split(48, 4096, 2048)
    assert capacity == 48 * 255 and equal.tolist() == [255] * 48 and pool.tolist() == [127] * 48
    for budget, floor in ((4100, 2048), (4096, 2040), (2048, 4096)):
        with pytest.raises(ValueError, match="multiples of page_size"):
            equal_split(48, budget, floor)


# ---- Below: needs a CUDA device ----


@pytest.fixture(scope="module")
def torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return torch


def drive(torch, ctrl, streams_per_request, n_layers, steps):
    """Feed recorded selections to a `CacheController`; yields `(t, layer, missed, gather)`
    with `missed[r]` the set of pages request `r` fetched and `gather[r]` its selected slots."""
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    pos = torch.zeros(ctrl.n_req, dtype=torch.int32, device="cuda")
    for t in range(steps):
        step.fill_(t)
        for layer in range(n_layers):
            top = np.stack([history(s, t, layer) for s in streams_per_request])
            ctrl.step_layer(
                layer, None, pos, step, 0, page_size=16, top_pages=torch.from_numpy(top).cuda()
            )
            n = int(ctrl.miss_count.item())
            hids = ctrl.miss_hids[:n].cpu().numpy()
            request, page = hids // (n_layers * ctrl.n_pages), hids % ctrl.n_pages
            assert np.all(hids // ctrl.n_pages % n_layers == layer)
            missed = [set(page[request == r].tolist()) for r in range(ctrl.n_req)]
            yield t, layer, missed, ctrl.gather_slots.cpu().numpy()
    assert int(ctrl.err_flag.item()) == 0


@pytest.mark.cuda
@pytest.mark.parametrize(("capacity", "bucket"), [(40, 16), (77, 16), (64, 64)])
def test_cuda_pool_controller_equals_reference_and_simulator(torch, capacity, bucket):
    from kvpool.serve.kernels import CacheController

    layers, floor, steps, n_req = 4, 6, 64, 3
    streams = [make_streams(seed, steps=steps, layers=layers, select=floor) for seed in range(3)]
    n_pages = int(streams[0][1].max()) + 1
    ctrl = CacheController(
        True, n_req, layers, capacity, [floor] * layers, n_pages, floor, "cuda", bucket
    )
    refs = [ReferencePool(layers, capacity, floor, n_pages, bucket, r) for r in range(n_req)]
    sims = [simulate_request(streams[r], r, capacity, floor, bucket) for r in range(n_req)]
    total = 0
    for t, layer, missed, gather in drive(torch, ctrl, streams, layers, steps):
        total += sum(len(m) for m in missed)
        for r, ref in enumerate(refs):
            ref_missed, ref_slots = ref.step(t, layer, history(streams[r], t, layer))
            assert missed[r] == set(ref_missed.tolist()), (t, layer, r)
            np.testing.assert_array_equal(gather[r], r * capacity + ref_slots)
            assert len(missed[r]) == sims[r][0][t, layer], (t, layer, r)
        if layer == layers - 1:
            np.testing.assert_array_equal(ctrl.occ.cpu().numpy(), [occ[t] for _, occ in sims])
    np.testing.assert_array_equal(ctrl.occ.cpu().numpy(), [ref.occ for ref in refs])
    assert int(ctrl.layer_misses.sum()) == total and int(ctrl.layer_reqs.sum()) == steps * 72


@pytest.mark.cuda
def test_cuda_lru_controller_equals_simulator_with_private_slots_only(torch):
    """Per-layer LRU is the pool with every slot private and one bucket spanning it."""
    from kvpool.serve.kernels import CacheController

    layers, select, per_layer, steps = 4, 6, 9, 64
    capacity = layers * per_layer
    streams = [make_streams(seed, steps=steps, layers=layers, select=select) for seed in range(2)]
    n_pages = int(streams[0][1].max()) + 1
    ctrl = CacheController(
        False, 2, layers, capacity, [per_layer] * layers, n_pages, select, "cuda"
    )
    sims = [simulate_pages(s, capacity, per_layer, bucket_pages=capacity)[1] for s in streams]
    assert sims[0].sum() > sims[0][0].sum() + 20
    for t, layer, missed, _ in drive(torch, ctrl, streams, layers, steps):
        assert [len(m) for m in missed] == [sim[t, layer] for sim in sims], (t, layer)


@pytest.fixture(scope="module")
def tiny_model(torch):
    """A random 3-layer Qwen3 MoE model whose experts already hold FP8-representable weights,
    so `transformers` and the engine compute with the same numbers."""
    transformers = pytest.importorskip("transformers")
    from kvpool.serve.engine import _quantize_experts_fp8, fp8_missing

    if reason := fp8_missing("cuda"):  # the device the model is built on below
        pytest.skip(reason)

    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, intermediate_size=64, moe_intermediate_size=64,
        num_experts=4, num_experts_per_tok=2, max_position_embeddings=4096,
        eos_token_id=1, bos_token_id=0,
    )  # fmt: skip
    model = transformers.Qwen3MoeForCausalLM(config).to("cuda", torch.bfloat16).eval()
    for layer in model.model.layers:
        for weight in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            q, scale = _quantize_experts_fp8(weight.data)
            weight.data = (q.float() * scale[:, None, None]).to(torch.bfloat16)
    return model


def prompts(n, length, seed=0):
    return np.random.default_rng(seed).integers(2, 512, size=(n, length)).tolist()


@pytest.mark.cuda
@pytest.mark.parametrize("chunk", [2048, 64])
def test_cuda_decode_selecting_every_page_matches_transformers(torch, tiny_model, chunk):
    """With Quest selecting all pages the engine is plain greedy decoding. With 64-token
    prefill chunks the prompt takes five, each attending to those before."""
    from kvpool.serve.engine import ServingEngine, equal_split

    n_req, pages, steps = 2, 20, 12  # the prompt ends on a page boundary; no page fills in 12
    ids = prompts(n_req, pages * 16 + 1)
    engine = ServingEngine(
        tiny_model, None, batch_size=n_req, context_len=pages * 16 + 1,
        max_decode_steps=steps + 16, quest_tokens=(pages + 1) * 16,
    )  # fmt: skip
    engine.prefill(ids, chunk_size=chunk)
    capacity, floors, _ = equal_split(3, (pages + 1) * 16, (pages + 1) * 16)
    got = engine.decode(pooled=False, capacity=capacity, floors=floors, steps=steps, warmup_steps=0)

    seq = torch.tensor(ids, device="cuda")
    with torch.no_grad():
        for _ in range(steps):
            logits = tiny_model(seq).logits[:, -1].float()
            logits[:, 1] = -float("inf")
            seq = torch.cat([seq, logits.argmax(-1, keepdim=True)], dim=1)
    np.testing.assert_array_equal(got.tokens.numpy().T, seq[:, -steps:].cpu().numpy())


@pytest.mark.cuda
def test_cuda_decode_is_independent_of_cache_size_and_policy(torch, tiny_model):
    """Eviction and fetching must not change what is attended to: a tight cache under either
    policy generates the tokens of a cache that never evicts, across page boundaries."""
    from kvpool.serve.engine import ServingEngine, equal_split

    n_req, steps, warmup = 4, 56, 8
    engine = ServingEngine(
        tiny_model, None, batch_size=n_req, context_len=40 * 16 + 5,
        max_decode_steps=steps + 16, quest_tokens=128,
    )  # fmt: skip
    engine.prefill(prompts(n_req, 40 * 16 + 5, seed=1))
    roomy, roomy_floors, _ = equal_split(3, 16 * 64, 128)
    tight, equal_floors, pool_floors = equal_split(3, 192, 128)
    kw = {"steps": steps, "warmup_steps": warmup}
    reference = engine.decode(pooled=False, capacity=roomy, floors=roomy_floors, **kw)
    assert len(np.unique(reference.tokens.numpy())) > 4
    for pooled, floors in ((False, equal_floors), (True, pool_floors)):
        got = engine.decode(pooled=pooled, capacity=tight, floors=floors, **kw)
        assert got.requests == (steps - warmup) * n_req * 3 * 7
        assert 0 < got.misses < got.requests and len(got.step_ms) == steps - warmup
        np.testing.assert_array_equal(got.tokens.numpy(), reference.tokens.numpy())
