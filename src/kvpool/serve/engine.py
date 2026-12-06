"""Batched greedy decode with Quest sparse attention over a GPU page cache.

All keys and values live in pinned host memory, one record per (request, layer, page). The GPU
holds, per request, a cache of page slots run by a `CacheController`, plus the page being
written for every layer. Each decode step selects pages per layer with Quest, fetches the
missing ones from the host and attends over the selected slots. The step is captured once as a
CUDA graph and replayed, so no Python and no host round trip sits inside the timed region.

Supports the model family of the benchmark only: Qwen3 mixture-of-experts checkpoints from
`transformers`, in bfloat16, with expert weights quantized to FP8 here.
"""

import math
import time
from typing import Any, NamedTuple

import numpy as np

from kvpool.serve.kernels import (
    MAX_DECODE_STEPS,
    CacheController,
    get_uva_device_ptr,
    launch_fused_moe_decode,
    launch_fused_qkv_rope_append,
    launch_fused_quest_score,
    launch_fused_res_rmsnorm,
    launch_fused_rmsnorm,
    launch_paged_sparse_flash_decode,
    launch_seal_page_and_backup,
    launch_uva_swap_in,
)

FLASH_SPLITS = 8


class DecodeResult(NamedTuple):
    step_ms: list[float]  # wall time of each timed step, synchronized before and after
    requests: int  # page requests in the timed steps, all requests and layers
    misses: int  # of which fetched from the host
    fill: float  # share of cache slots in use when timing started
    tokens: Any  # int64[steps, n_req], generated token ids (CPU tensor)


class _Layer(NamedTuple):
    in_norm_w: Any
    post_norm_w: Any
    w_qkv: Any  # [(H_q + 2 * H_kv) * D, H]
    q_norm_w: Any
    k_norm_w: Any
    w_o: Any  # [H, H_q * D]
    router_w: Any  # [E, H]
    w_gate_up: Any  # [E, 2 * I, H] fp8
    w_down: Any  # [E, H, I] fp8
    gate_up_scale: Any  # [E] fp32
    down_scale: Any  # [E] fp32
    top_k: int
    norm_topk_prob: bool


def _quantize_experts_fp8(weight):
    """Per-expert symmetric FP8 (E4M3) quantization of `[E, M, K]` weights; returns `(q, scale)`."""
    import torch

    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    amax = weight.float().abs().amax(dim=(1, 2)).clamp(min=1e-8)
    scale = (amax / fp8_max).to(torch.float32)
    q = (weight.float() / scale[:, None, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def fp8_missing(device) -> str | None:
    """Why `device` cannot run the FP8 (E4M3) expert weights, or None: they need Ada or newer."""
    import torch

    if torch.cuda.get_device_capability(device) >= (8, 9):
        return None
    name = torch.cuda.get_device_name(device)
    return f"{name} has no FP8 support; the serving path needs compute capability 8.9 or newer"


def _apply_rope(q, k, cos, sin):
    """RoPE as in `transformers`, on `[B, heads, S, D]` tensors."""
    import torch

    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat((-q2, q1), dim=-1)
    k_rot = torch.cat((-k2, k1), dim=-1)
    return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)


class ServingEngine:
    def __init__(
        self,
        model,
        tokenizer,
        *,
        batch_size: int,
        context_len: int,
        max_decode_steps: int,
        quest_tokens: int = 2048,
        page_size: int = 16,
        device: str = "cuda",
    ):
        import torch

        self.model = model
        self.device = torch.device(device)
        if reason := fp8_missing(self.device):
            raise RuntimeError(reason)
        cfg = model.config
        self.L = int(cfg.num_hidden_layers)
        self.H = int(cfg.hidden_size)
        self.H_q = int(cfg.num_attention_heads)
        self.H_kv = int(cfg.num_key_value_heads)
        self.D = int(model.model.layers[0].self_attn.head_dim)
        self.rms_eps = float(cfg.rms_norm_eps)
        self.N = int(batch_size)
        self.context_len = int(context_len)
        self.page_size = int(page_size)
        # Quest selects `quest_tokens` per layer: K_hist past pages plus the newest page.
        self.K_hist = quest_tokens // self.page_size - 1
        if self.K_hist <= 0 or (self.context_len - 1) // self.page_size < self.K_hist:
            raise ValueError(f"context_len={context_len} is shorter than quest_tokens")
        self.dtype = next(model.parameters()).dtype
        if self.dtype != torch.bfloat16:
            raise ValueError("load the model in bfloat16")
        self.max_len = self.context_len + int(max_decode_steps) + self.page_size
        self.P_max = math.ceil(self.max_len / self.page_size)
        self.page_bytes = 2 * self.H_kv * self.page_size * self.D * 2

        # The decode never emits EOS, so every request generates for the whole run.
        eos = getattr(model.generation_config, "eos_token_id", None)
        banned = set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        if tokenizer is not None and tokenizer.eos_token_id is not None:
            banned.add(tokenizer.eos_token_id)
        self.banned_ids = (
            torch.tensor(sorted(int(x) for x in banned), dtype=torch.long, device=self.device)
            if banned
            else None
        )

        self.layers: list[_Layer] = []
        with torch.no_grad():
            for layer in model.model.layers:
                attn, mlp = layer.self_attn, layer.mlp
                projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
                if not hasattr(mlp, "experts") or any(p.bias is not None for p in projs):
                    raise ValueError("only Qwen3 mixture-of-experts models are supported")
                w_gu, sc_gu = _quantize_experts_fp8(mlp.experts.gate_up_proj.data)
                w_dn, sc_dn = _quantize_experts_fp8(mlp.experts.down_proj.data)
                self.layers.append(
                    _Layer(
                        in_norm_w=layer.input_layernorm.weight.data.contiguous(),
                        post_norm_w=layer.post_attention_layernorm.weight.data.contiguous(),
                        w_qkv=torch.cat([p.weight.data for p in projs[:3]]).contiguous(),
                        q_norm_w=attn.q_norm.weight.data.contiguous(),
                        k_norm_w=attn.k_norm.weight.data.contiguous(),
                        w_o=attn.o_proj.weight.data.contiguous(),
                        router_w=mlp.gate.weight.data.contiguous(),
                        w_gate_up=w_gu,
                        w_down=w_dn,
                        gate_up_scale=sc_gu,
                        down_scale=sc_dn,
                        top_k=int(mlp.gate.top_k),
                        norm_topk_prob=bool(mlp.gate.norm_topk_prob),
                    )
                )
            self.moe_I = int(model.model.layers[0].mlp.experts.intermediate_dim)
            self.moe_top_k = self.layers[0].top_k
            self.embed_w = model.model.embed_tokens.weight.data
            self.final_norm_w = model.model.norm.weight.data.contiguous()
            self.lm_head_w = model.lm_head.weight.data

            # RoPE cos/sin table [max_len, D], taken from the model itself.
            dummy_x = torch.empty((1, self.max_len, self.H), dtype=self.dtype, device=self.device)
            all_pos = torch.arange(self.max_len, dtype=torch.long, device=self.device).unsqueeze(0)
            cos, sin = model.model.rotary_emb(dummy_x, all_pos)
            self.cos_table = cos[0].to(self.dtype).contiguous()
            self.sin_table = sin[0].to(self.dtype).contiguous()
            del dummy_x, all_pos

        N, L, P, H_kv, S, D = self.N, self.L, self.P_max, self.H_kv, self.page_size, self.D
        # Host store of every page, and the address at which GPU kernels read and write it.
        self.host_kv = torch.empty((N, L, P, 2, H_kv, S, D), dtype=self.dtype, pin_memory=True)
        self.host_uva_ptr = get_uva_device_ptr(self.host_kv, self.device)
        # Per-page key bounds for Quest.
        self.kmax_gpu = torch.empty((N, L, H_kv, P, D), dtype=self.dtype, device=self.device)
        self.kmin_gpu = torch.empty((N, L, H_kv, P, D), dtype=self.dtype, device=self.device)
        # The page being written, one per (request, layer): on the GPU, outside the cache.
        self.init_newest_kv_cpu = torch.zeros((N, L, 2, H_kv, S, D), dtype=self.dtype)
        self.newest_kv = torch.zeros((N, L, 2, H_kv, S, D), dtype=self.dtype, device=self.device)
        self.newest_kv_u32 = self.newest_kv.view(torch.uint32).view(N, L, self.page_bytes // 4)
        self.init_next_tokens = torch.zeros((N, 1), dtype=torch.long, device=self.device)
        self.init_prompt_lens_gpu = torch.full(
            (N,), self.context_len, dtype=torch.int32, device=self.device
        )
        self.prefilled = False
        self.compute_stream = torch.cuda.Stream(device=self.device)

    def _moe_scratch(self, n_tokens: int):
        import torch

        return torch.empty(
            (n_tokens * self.moe_top_k, self.moe_I), dtype=self.dtype, device=self.device
        )

    def _moe(self, lw: _Layer, x, res, out, mid) -> None:
        launch_fused_moe_decode(
            x, res, out, lw.router_w, lw.w_gate_up, lw.w_down, lw.gate_up_scale, lw.down_scale,
            mid, top_k=lw.top_k, norm_topk_prob=lw.norm_topk_prob,
        )  # fmt: skip

    def _prefill_one_request(self, req_idx: int, prompt_ids: list[int], chunk_size: int) -> None:
        """Dense forward over all but the last prompt token; stores K, V and Quest bounds."""
        import torch
        import torch.nn.functional as F

        prefill_ids = prompt_ids[:-1]
        n_tok = len(prefill_ids)
        if len(prompt_ids) > self.context_len:
            raise ValueError(f"prompt length {len(prompt_ids)} > context_len {self.context_len}")
        if n_tok // self.page_size < self.K_hist:
            raise ValueError(f"prompt length {len(prompt_ids)} is shorter than quest_tokens")

        ids_t = torch.tensor([prefill_ids], dtype=torch.long, device=self.device)
        shape = (1, self.H_kv, n_tok, self.D)
        k_req = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in self.layers]
        v_req = [torch.empty(shape, dtype=self.dtype, device=self.device) for _ in self.layers]
        q_dim = self.H_q * self.D
        kv_dim = self.H_kv * self.D

        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                S = end - start
                h = F.embedding(ids_t[:, start:end], self.embed_w)  # [1, S, H]
                cos = self.cos_table[start:end].unsqueeze(0)
                sin = self.sin_table[start:end].unsqueeze(0)
                mid = self._moe_scratch(S)
                # Causal over the prompt so far; the first chunk is causal on its own.
                mask = None
                if start:
                    k_pos = torch.arange(0, end, device=self.device)[None, :]
                    mask = k_pos <= torch.arange(start, end, device=self.device)[:, None]
                for l_i, lw in enumerate(self.layers):
                    residual = h
                    hf_layer = self.model.model.layers[l_i]
                    qkv = F.linear(hf_layer.input_layernorm(h), lw.w_qkv)
                    q = qkv[..., :q_dim].view(1, S, self.H_q, self.D)
                    k = qkv[..., q_dim : q_dim + kv_dim].view(1, S, self.H_kv, self.D)
                    v = qkv[..., q_dim + kv_dim :].view(1, S, self.H_kv, self.D)
                    q = hf_layer.self_attn.q_norm(q).transpose(1, 2)
                    k = hf_layer.self_attn.k_norm(k).transpose(1, 2)
                    v = v.transpose(1, 2)
                    q, k = _apply_rope(q, k, cos, sin)
                    k_req[l_i][:, :, start:end, :] = k
                    v_req[l_i][:, :, start:end, :] = v
                    k_ctx = k_req[l_i][:, :, :end, :]
                    v_ctx = v_req[l_i][:, :, :end, :]
                    attn_out = F.scaled_dot_product_attention(
                        q, k_ctx, v_ctx, attn_mask=mask, is_causal=mask is None, enable_gqa=True
                    )
                    o_in = attn_out.transpose(1, 2).reshape(1, S, q_dim)
                    h = residual + F.linear(o_in, lw.w_o)
                    x2d = hf_layer.post_attention_layernorm(h).view(S, self.H)
                    o2d = torch.empty_like(x2d)
                    self._moe(lw, x2d, h.view(S, self.H), o2d, mid)
                    h = o2d.view(1, S, self.H)

            n_full = n_tok // self.page_size
            rem = n_tok % self.page_size
            for l_i in range(self.L):
                kl = k_req[l_i][0]
                vl = v_req[l_i][0]
                paged = (self.H_kv, n_full, self.page_size, self.D)
                kf = kl[:, : n_full * self.page_size].view(paged)
                vf = vl[:, : n_full * self.page_size].view(paged)
                self.kmax_gpu[req_idx, l_i, :, :n_full, :] = kf.amax(dim=2)
                self.kmin_gpu[req_idx, l_i, :, :n_full, :] = kf.amin(dim=2)
                kv_pages = torch.stack([kf.permute(1, 0, 2, 3), vf.permute(1, 0, 2, 3)], dim=1)
                self.host_kv[req_idx, l_i, :n_full].copy_(kv_pages, non_blocking=False)
                self.init_newest_kv_cpu[req_idx, l_i].zero_()
                if rem > 0:
                    tail = slice(n_full * self.page_size, None)
                    self.init_newest_kv_cpu[req_idx, l_i, 0, :, :rem, :].copy_(kl[:, tail])
                    self.init_newest_kv_cpu[req_idx, l_i, 1, :, :rem, :].copy_(vl[:, tail])

        self.init_next_tokens[req_idx, 0] = int(prompt_ids[-1])
        self.init_prompt_lens_gpu[req_idx] = len(prompt_ids)
        del k_req, v_req
        torch.cuda.empty_cache()

    def prefill(self, prompts: list[list[int]], chunk_size: int = 2048) -> None:
        """Run the prompts (token ids, one list per request) and store their keys and values."""
        import torch

        if len(prompts) != self.N:
            raise ValueError(f"expected {self.N} prompts, got {len(prompts)}")
        for r, ids in enumerate(prompts):
            self._prefill_one_request(r, ids, chunk_size)
        torch.cuda.synchronize(self.device)
        self.prefilled = True

    def decode(
        self, *, pooled: bool, capacity: int, floors, steps: int, warmup_steps: int
    ) -> DecodeResult:
        """Decode `steps` tokens per request from the prefilled prompts, timing those after
        `warmup_steps`. The cache starts empty and has `capacity` page slots per request; see
        `CacheController` for `pooled` and `floors`. Every call restarts from the prompts.
        """
        import torch

        if not self.prefilled:
            raise RuntimeError("call prefill() before decode()")
        if not 0 <= warmup_steps <= steps or steps < 1 or steps + 8 >= MAX_DECODE_STEPS:
            raise ValueError(f"bad steps={steps}, warmup_steps={warmup_steps}")
        last_pos = self.context_len - 1 + steps
        if last_pos >= self.max_len or last_pos // self.page_size >= self.P_max:
            raise ValueError(f"steps={steps} exceeds max_decode_steps")

        dev, dt, N, L = self.device, self.dtype, self.N, self.L
        gpu_kv = torch.zeros(
            (N * capacity, 2, self.H_kv, self.page_size, self.D), dtype=dt, device=dev
        )
        gpu_kv_u32 = gpu_kv.view(torch.uint32).view(N * capacity, self.page_bytes // 4)
        ctrl = CacheController(pooled, N, L, capacity, floors, self.P_max, self.K_hist, dev)

        # Every buffer of a step is allocated here, none inside the CUDA graph.
        q_dim = self.H_q * self.D
        g_rep = self.H_q // self.H_kv
        h_full = torch.empty((N, self.H), dtype=dt, device=dev)
        h_next = torch.empty((N, self.H), dtype=dt, device=dev)
        h_res = torch.empty((N, self.H), dtype=dt, device=dev)
        h_norm = torch.empty((N, self.H), dtype=dt, device=dev)
        qkv_buf = torch.empty((N, q_dim + 2 * self.H_kv * self.D), dtype=dt, device=dev)
        q_buf = torch.empty((N, self.H_q, self.D), dtype=dt, device=dev)
        scores = torch.empty((N, self.P_max), dtype=torch.float32, device=dev)
        mid_o = torch.empty(
            (N, self.H_kv, FLASH_SPLITS, g_rep, self.D), dtype=torch.float32, device=dev
        )
        mid_lse = torch.empty((N, self.H_kv, FLASH_SPLITS, g_rep), dtype=torch.float32, device=dev)
        attn_out = torch.empty((N, self.H_q, self.D), dtype=dt, device=dev)
        o_out = torch.empty((N, self.H), dtype=dt, device=dev)
        moe_mid = self._moe_scratch(N)
        logits = torch.empty((N, self.lm_head_w.shape[0]), dtype=dt, device=dev)
        cur_tokens = torch.empty((N,), dtype=torch.long, device=dev)
        pos = torch.zeros((N,), dtype=torch.int32, device=dev)
        step_gpu = torch.zeros((1,), dtype=torch.int32, device=dev)
        kmax = torch.empty_like(self.kmax_gpu)  # filled by reset_state
        kmin = torch.empty_like(self.kmin_gpu)
        all_tokens = torch.empty((steps, N), dtype=torch.long, device=dev)

        def reset_state() -> None:
            ctrl.reset()
            self.newest_kv.copy_(self.init_newest_kv_cpu, non_blocking=False)
            kmax.copy_(self.kmax_gpu, non_blocking=False)
            kmin.copy_(self.kmin_gpu, non_blocking=False)
            cur_tokens.copy_(self.init_next_tokens[:, 0], non_blocking=False)
            pos.copy_(self.init_prompt_lens_gpu - 1)
            step_gpu.zero_()

        def one_layer(l_i: int, h_in, h_out) -> None:
            lw = self.layers[l_i]
            launch_fused_rmsnorm(h_in, lw.in_norm_w, h_norm, self.rms_eps)
            torch.matmul(h_norm, lw.w_qkv.t(), out=qkv_buf)
            launch_fused_qkv_rope_append(
                qkv_buf, q_buf, self.newest_kv, lw.q_norm_w, lw.k_norm_w,
                self.cos_table, self.sin_table, pos, layer=l_i, eps=self.rms_eps,
            )  # fmt: skip
            launch_seal_page_and_backup(
                self.newest_kv, self.newest_kv_u32, kmax, kmin, self.host_uva_ptr, pos,
                layer=l_i, page_bytes=self.page_bytes,
            )  # fmt: skip
            launch_fused_quest_score(
                q_buf, kmax, kmin, scores, pos, layer=l_i, page_size=self.page_size
            )
            ctrl.step_layer(l_i, scores, pos, step_gpu, warmup_steps, page_size=self.page_size)
            launch_uva_swap_in(
                self.host_uva_ptr, gpu_kv_u32, ctrl.miss_hids, ctrl.miss_slots, ctrl.miss_count,
                page_bytes=self.page_bytes,
            )  # fmt: skip
            launch_paged_sparse_flash_decode(
                q_buf, gpu_kv, self.newest_kv, ctrl.gather_slots, pos, mid_o, mid_lse, attn_out,
                layer=l_i,
            )  # fmt: skip
            torch.matmul(attn_out.view(N, q_dim), lw.w_o.t(), out=o_out)
            launch_fused_res_rmsnorm(h_in, o_out, lw.post_norm_w, h_res, h_norm, self.rms_eps)
            self._moe(lw, h_norm, h_res, h_out, moe_mid)

        def one_step() -> None:
            torch.index_select(self.embed_w, 0, cur_tokens, out=h_full)
            h_cur, h_alt = h_full, h_next
            for l_i in range(L):
                one_layer(l_i, h_cur, h_alt)
                h_cur, h_alt = h_alt, h_cur
            # h_alt is free here: final norm, LM head, greedy argmax into cur_tokens.
            launch_fused_rmsnorm(h_cur, self.final_norm_w, h_alt, self.rms_eps)
            torch.matmul(h_alt, self.lm_head_w.t(), out=logits)
            if self.banned_ids is not None:
                logits.index_fill_(1, self.banned_ids, -float("inf"))
            torch.argmax(logits, dim=-1, out=cur_tokens)
            pos.add_(1)
            step_gpu.add_(1)

        # Two untimed steps compile the kernels; then the step is captured from a clean state.
        reset_state()
        self.compute_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(self.compute_stream), torch.no_grad():
            for _ in range(2):
                one_step()
        torch.cuda.current_stream(dev).wait_stream(self.compute_stream)
        torch.cuda.synchronize(dev)
        reset_state()
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.compute_stream), torch.no_grad():
            one_step()
        torch.cuda.synchronize(dev)

        step_ms: list[float] = []
        fill = 0.0
        with torch.no_grad():
            for step in range(steps):
                timed = step >= warmup_steps
                if timed:
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                graph.replay()
                if timed:
                    torch.cuda.synchronize(dev)
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
                all_tokens[step].copy_(cur_tokens)
                if step == warmup_steps - 1:
                    torch.cuda.synchronize(dev)
                    fill = float(ctrl.occ.sum().item() / (N * capacity))
        torch.cuda.synchronize(dev)
        if int(ctrl.err_flag.item()) != 0:
            raise RuntimeError("cache controller found no page to evict or no free slot")
        return DecodeResult(
            step_ms,
            int(ctrl.layer_reqs.sum().item()),
            int(ctrl.layer_misses.sum().item()),
            fill,
            all_tokens.cpu(),
        )


def equal_split(n_layers: int, budget_tokens: int, floor_tokens: int, page_size: int = 16):
    """`(capacity, baseline floors, pool floors)` in pages for a budget in tokens per layer.

    One page per layer is set aside for the page being written. The baseline gives every layer
    the same share; the pool guarantees every layer its Quest selection and shares the rest. As
    in the benchmark, the pool's bookkeeping is not charged here, unlike in `simulate_pool`.
    """
    if budget_tokens % page_size or floor_tokens % page_size or budget_tokens < floor_tokens:
        raise ValueError("need multiples of page_size with floor_tokens <= budget_tokens")
    per_layer = budget_tokens // page_size - 1
    floor = floor_tokens // page_size - 1
    return (
        n_layers * per_layer,
        np.full(n_layers, per_layer, np.int32),
        np.full(n_layers, floor, np.int32),
    )
