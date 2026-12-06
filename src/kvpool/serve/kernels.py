"""Triton kernels of the GPU serving path and the page-cache controller that drives them.

One decode step of the benchmark replays a CUDA graph made of these kernels and three matmuls
per layer. Per layer, in order: RMSNorm, query/key/value split with QK-norm and RoPE, sealing of
a full newest page (Quest bounds, backup to host), Quest page scores, top-k page selection, the
cache controller (per-layer LRU or the shared pool), the fetch of missed pages from pinned host
memory, attention over the cached pages, and the mixture-of-experts MLP on FP8 weights.

`torch` and `triton` are imported on first use, so importing this module needs neither.
"""

import ctypes
import glob
import math
import os
from functools import lru_cache

import numpy as np

from kvpool._kernels import free_stack_order

# Timestamps are `step << 10` in int32; this keeps them below 2**30.
MAX_DECODE_STEPS = 1 << 19


@lru_cache(maxsize=1)
def _load_cudart() -> ctypes.CDLL:
    """Locate and load libcudart for `cudaHostGetDevicePointer`."""
    import torch

    torch_dir = os.path.dirname(torch.__file__)
    nvidia = os.path.join(torch_dir, "..", "nvidia")
    candidates = [
        *sorted(glob.glob(os.path.join(nvidia, "cu*", "lib", "libcudart.so*"))),
        *sorted(glob.glob(os.path.join(nvidia, "cuda_runtime", "lib", "libcudart.so*"))),
        *sorted(glob.glob(os.path.join(torch_dir, "lib", "libcudart.so*"))),
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
    ]
    last_err: Exception | None = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            return lib
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"Unable to load libcudart for UVA pointer lookup: {last_err}")


def get_uva_device_ptr(pinned_tensor, device) -> int:
    """Address at which the GPU reads a contiguous pinned CPU tensor directly.

    The tensor must outlive every kernel and CUDA graph that uses the address.
    """
    import torch

    if not pinned_tensor.is_pinned() or not pinned_tensor.is_contiguous():
        raise ValueError("host tensor must be pinned and contiguous")
    with torch.cuda.device(device):
        dev_ptr = ctypes.c_void_p()
        rc = _load_cudart().cudaHostGetDevicePointer(
            ctypes.byref(dev_ptr), ctypes.c_void_p(pinned_tensor.data_ptr()), 0
        )
    if rc != 0 or not dev_ptr.value:
        raise RuntimeError(f"cudaHostGetDevicePointer failed with rc={rc}")
    return int(dev_ptr.value)


@lru_cache(maxsize=1)
def _get_kernels() -> dict:
    """Define the Triton kernels on first GPU use."""
    import triton
    import triton.language as tl

    # Fetch: copy missed pages from pinned host memory straight into their cache slots.
    @triton.jit
    def _uva_swap_in_kernel(
        host_base_i64,
        dst_u32_ptr,
        src_idx_ptr,
        dst_idx_ptr,
        n_pages_ptr,
        PAGE_U32: tl.constexpr,
        CHUNKS_PER_PAGE: tl.constexpr,
        CHUNK_U32: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_grid = tl.num_programs(0)
        n_pages = tl.load(n_pages_ptr)
        total_chunks = n_pages * CHUNKS_PER_PAGE
        host_ptr = host_base_i64.to(tl.pointer_type(tl.uint32))
        offs = tl.arange(0, CHUNK_U32).to(tl.int64)
        task = pid
        while task < total_chunks:
            page_i = task // CHUNKS_PER_PAGE
            chunk_i = task - page_i * CHUNKS_PER_PAGE
            s_id = tl.load(src_idx_ptr + page_i).to(tl.int64)
            d_id = tl.load(dst_idx_ptr + page_i).to(tl.int64)
            c_off = chunk_i.to(tl.int64) * CHUNK_U32
            vals = tl.load(host_ptr + s_id * PAGE_U32 + c_off + offs, eviction_policy="evict_first")
            tl.store(dst_u32_ptr + d_id * PAGE_U32 + c_off + offs, vals)
            task += n_grid

    # A newest page that just filled: per-head min/max of its keys, for Quest scoring.
    @triton.jit
    def _seal_page_bounds_kernel(
        newest_kv_ptr,  # [N, L, 2, H_kv, PAGE_SIZE, D] bf16
        kmax_ptr,  # [N, L, H_kv, P_max, D] bf16
        kmin_ptr,  # [N, L, H_kv, P_max, D] bf16
        pos_ptr,  # int32[N]
        layer_idx,
        P_max,
        stride_nk_n,
        stride_nk_l,
        stride_nk_h,
        stride_nk_p,
        stride_km_n,
        stride_km_l,
        stride_km_h,
        stride_km_p,
        PAGE_S: tl.constexpr,
        HEAD_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h = tl.program_id(1)
        m64 = m.to(tl.int64)
        pos = tl.load(pos_ptr + m64)
        off = pos % PAGE_S
        p_cur = pos // PAGE_S
        if off != PAGE_S - 1 or p_cur >= P_max:
            return
        l64 = tl.cast(layer_idx, tl.int64)
        h64 = h.to(tl.int64)
        p_cur64 = p_cur.to(tl.int64)
        d_offs = tl.arange(0, HEAD_D).to(tl.int64)
        p_offs = tl.arange(0, PAGE_S).to(tl.int64)
        # newest_kv[r, layer_idx, 0, h, :, :] -> [PAGE_S, HEAD_D]; 64-bit offsets, sizes exceed 2^31
        base_k = newest_kv_ptr + m64 * stride_nk_n + l64 * stride_nk_l + h64 * stride_nk_h
        k_tile = tl.load(base_k + p_offs[:, None] * stride_nk_p + d_offs[None, :])
        k_mx = tl.max(k_tile, axis=0)
        k_mn = tl.min(k_tile, axis=0)
        dst_off = m64 * stride_km_n + l64 * stride_km_l + h64 * stride_km_h + p_cur64 * stride_km_p
        tl.store(kmax_ptr + dst_off + d_offs, k_mx)
        tl.store(kmin_ptr + dst_off + d_offs, k_mn)

    # A newest page that just filled: copy it to its place in pinned host memory.
    @triton.jit
    def _uva_backup_sealed_page_kernel(
        newest_u32_ptr,  # newest_kv viewed as uint32 [N, L, PAGE_U32]
        host_base_i64,  # host_kv flat UVA uint32 [N * L * P_max, PAGE_U32]
        pos_ptr,  # int32[N]
        layer_idx,
        L_total,
        P_max,
        PAGE_S: tl.constexpr,
        PAGE_U32: tl.constexpr,
        CHUNK_U32: tl.constexpr,
    ):
        m = tl.program_id(0)
        c = tl.program_id(1)
        m64 = m.to(tl.int64)
        pos = tl.load(pos_ptr + m64)
        p_cur = pos // PAGE_S
        if (pos % PAGE_S) != PAGE_S - 1 or p_cur >= P_max:
            return
        l64 = tl.cast(layer_idx, tl.int64)
        offs = tl.arange(0, CHUNK_U32).to(tl.int64)
        c_off = c.to(tl.int64) * CHUNK_U32
        src_page = (m64 * L_total + l64) * PAGE_U32
        dst_page = ((m64 * L_total + l64) * P_max + p_cur.to(tl.int64)) * PAGE_U32
        host_ptr = host_base_i64.to(tl.pointer_type(tl.uint32))
        vals = tl.load(newest_u32_ptr + src_page + c_off + offs)
        tl.store(host_ptr + dst_page + c_off + offs, vals)

    # Quest score of every past page: upper bound of q.k from the page's key bounds.
    @triton.jit
    def _fused_quest_score_kernel(
        q_ptr,  # [M, H_q, D] bf16
        kmax_ptr,  # [N, L, H_kv, P_max, D] bf16
        kmin_ptr,  # [N, L, H_kv, P_max, D] bf16
        scores_ptr,  # [M, P_max] fp32
        pos_ptr,  # int32[N]
        layer_idx,
        stride_q_m,
        stride_q_h,
        stride_km_n,
        stride_km_l,
        stride_km_h,
        stride_km_p,
        stride_sc_m,
        P_max,
        PAGE_S: tl.constexpr,
        H_KV: tl.constexpr,
        G_REP: tl.constexpr,
        HEAD_D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        m = tl.program_id(0)
        pid_p = tl.program_id(1)
        m64 = m.to(tl.int64)
        l64 = tl.cast(layer_idx, tl.int64)
        p_cur = tl.load(pos_ptr + m64) // PAGE_S
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_in = (p_offs < p_cur) & (p_offs < P_max)
        p_store = p_offs < P_max
        p_offs64 = p_offs.to(tl.int64)
        d_offs = tl.arange(0, HEAD_D).to(tl.int64)

        acc = tl.zeros([BLOCK_P], dtype=tl.float32)
        km_req_base = m64 * stride_km_n + l64 * stride_km_l
        for h_kv in tl.static_range(H_KV):
            q_pos_sum = tl.zeros([HEAD_D], dtype=tl.float32)
            q_neg_sum = tl.zeros([HEAD_D], dtype=tl.float32)
            for g in tl.static_range(G_REP):
                h_q = h_kv * G_REP + g
                qv = tl.load(
                    q_ptr + m64 * stride_q_m + tl.cast(h_q, tl.int64) * stride_q_h + d_offs
                ).to(tl.float32)
                q_pos_sum += tl.maximum(qv, 0.0)
                q_neg_sum += tl.minimum(qv, 0.0)
            km_h_base = km_req_base + tl.cast(h_kv, tl.int64) * stride_km_h
            kmx = tl.load(
                kmax_ptr + km_h_base + p_offs64[:, None] * stride_km_p + d_offs[None, :],
                mask=p_in[:, None],
                other=0.0,
            ).to(tl.float32)
            kmn = tl.load(
                kmin_ptr + km_h_base + p_offs64[:, None] * stride_km_p + d_offs[None, :],
                mask=p_in[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(kmx * q_pos_sum[None, :] + kmn * q_neg_sum[None, :], axis=1)

        # Normalize -0.0 -> +0.0 and mask pages >= min(p_cur, P_max) to -inf
        acc = tl.where(p_in, acc + 0.0, -float("inf"))
        tl.store(scores_ptr + m64 * stride_sc_m + p_offs64, acc, mask=p_store)

    # The K_HIST best-scoring past pages per request, ties to the lower page id.
    @triton.jit
    def _fused_topk_pages_kernel(
        scores_ptr,  # [M, P_max] fp32
        out_top_ptr,  # [M, K_hist] int32
        out_miss_count_ptr,  # int32[1] (zeroed by program 0)
        pos_ptr,  # int32[N]
        P_max,
        stride_sc_m,
        stride_top_m,
        PAGE_S: tl.constexpr,
        K_HIST: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m == 0:
            tl.store(out_miss_count_ptr, 0)
        m64 = m.to(tl.int64)
        p_cur = tl.minimum(tl.load(pos_ptr + m64) // PAGE_S, P_max)
        offs = tl.arange(0, BLOCK_P)
        in_bounds = offs < p_cur
        sc = tl.load(
            scores_ptr + m64 * stride_sc_m + offs.to(tl.int64), mask=in_bounds, other=0.0
        ).to(tl.float32)
        # Canonicalize NaN -> -inf and -0.0 -> +0.0
        sc = tl.where(sc == sc, sc + 0.0, -float("inf"))
        bits = sc.to(tl.uint32, bitcast=True)
        sign_mask = tl.where(
            (bits & 0x80000000) != 0,
            tl.full([BLOCK_P], 0xFFFFFFFF, tl.uint32),
            tl.full([BLOCK_P], 0x80000000, tl.uint32),
        )
        ord_u32 = tl.where(in_bounds, bits ^ sign_mask, tl.full([BLOCK_P], 0, tl.uint32))
        packed = tl.where(
            in_bounds,
            (ord_u32.to(tl.uint64) << 16) | ((0xFFFF - offs).to(tl.uint64) & 0xFFFF),
            tl.full([BLOCK_P], 0, tl.uint64),
        )
        sorted_packed = tl.sort(packed, descending=True)
        page_idx = tl.where(offs < p_cur, (0xFFFF - (sorted_packed & 0xFFFF)).to(tl.int32), 0)
        tl.store(out_top_ptr + m64 * stride_top_m + offs.to(tl.int64), page_idx, mask=offs < K_HIST)

    # Baseline cache controller: every layer evicts its own least recently used page.
    @triton.jit
    def _gpu_lru_controller_kernel(
        top_pages_ptr,  # [M, K_hist] int32
        step_ptr,  # int32[1] (current decode step t)
        warmup_steps,  # int32 scalar
        layer_idx,
        P_max,
        L_total,
        C_req,
        s_pool_req,
        max_layer_slots,  # int32: stride of layer_slots[N, L, max_layer_slots]
        floors_ptr,  # int32[L]
        slot_page_ptr,  # int32[N, C_req]
        slot_pos_ptr,  # int32[N, C_req] (slot's index in its layer's dense layer_slots array)
        slot_ts_ptr,  # int32[N, C_req] (step << 10 plus sub-step rank, misses before hits)
        hit_stamp_ptr,  # int32[N, C_req]
        layer_slots_ptr,  # int32[N, L, max_layer_slots]
        free_stack_ptr,  # int32[N, C_req]
        n_free_ptr,  # int32[N]
        occ_ptr,  # int32[N, L]
        pool_used_ptr,  # int32[N]
        page2slot_ptr,  # int32[N, L, P_max]
        err_flag_ptr,  # int32[1] (set to 1 on invariant violation)
        misses_p_ptr,  # int32[N, K_hist] scratch
        out_miss_count_ptr,  # int32[1] (zeroed by the top-k kernel)
        out_miss_hids_ptr,  # int64[M * K_hist]
        out_miss_slots_ptr,  # int64[M * K_hist]
        out_gather_slots_ptr,  # int32[M, K_hist]
        layer_misses_ptr,  # int64[L]
        layer_reqs_ptr,  # int64[L]
        stride_top_m,
        stride_gath_m,
        K_HIST: tl.constexpr,
        K_PAD: tl.constexpr,
        SCAN_BLK: tl.constexpr,
    ):
        MAX_TS: tl.constexpr = 2147483647
        m = tl.program_id(0)
        m64 = m.to(tl.int64)
        l64 = tl.cast(layer_idx, tl.int64)
        step_t = tl.load(step_ptr)
        stamp = (step_t * L_total + layer_idx + 1) * 2
        host_base = (m64 * L_total + l64) * P_max

        r_c = m64 * C_req
        r_l = m64 * L_total
        p2s_l = page2slot_ptr + (r_l + l64) * P_max
        ls_l = layer_slots_ptr + (r_l + l64) * max_layer_slots
        top_m = top_pages_ptr + m64 * stride_top_m
        mp_r = misses_p_ptr + m64 * K_HIST

        base_ts = step_t << 10

        # 1. Vectorized 128-wide lookup & exact misses-before-hits int32 hit timestamps
        k_offs = tl.arange(0, K_PAD)
        k_m = k_offs < K_HIST
        tp_vec = tl.load(top_m + k_offs, mask=k_m, other=0)
        sl_vec = tl.load(p2s_l + tp_vec.to(tl.int64), mask=k_m, other=-1)
        is_hit = k_m & (sl_vec >= 0)
        is_miss = k_m & (sl_vec < 0)
        h_u = tl.sum(is_hit.to(tl.int32), axis=0)
        m_u = tl.sum(is_miss.to(tl.int32), axis=0)

        if h_u > 0:
            safe_sl = tl.where(is_hit, sl_vec, 0).to(tl.int64)
            hit_rank = tl.cumsum(is_hit.to(tl.int32), axis=0) - 1
            j_hit = (h_u - 1) - hit_rank
            # Normalized strictly-monotonic [512..767] sub-step rank (strictly > misses [256..511])
            hit_ts = base_ts + 512 + ((j_hit * 255) // h_u)
            tl.store(slot_ts_ptr + r_c + safe_sl, hit_ts, mask=is_hit)
            tl.store(hit_stamp_ptr + r_c + safe_sl, stamp, mask=is_hit)

        if m_u > 0:
            miss_pos = tl.cumsum(is_miss.to(tl.int32), axis=0) - 1
            tl.store(mp_r + tl.where(is_miss, miss_pos, 0), tp_vec, mask=is_miss)
        tl.debug_barrier()

        fl_l = tl.load(floors_ptr + l64)
        occ_l = tl.load(occ_ptr + r_l + l64)
        pu = tl.load(pool_used_ptr + m64)
        nf = tl.load(n_free_ptr + m64)

        old_above = tl.where(occ_l > fl_l, occ_l - fl_l, 0)
        new_occ_l = occ_l + m_u
        new_above = tl.where(new_occ_l > fl_l, new_occ_l - fl_l, 0)
        excess = (pu - old_above + new_above) - s_pool_req

        sc_offs = tl.arange(0, SCAN_BLK)

        # 2. Eviction: per-layer LRU, oldest slot not hit in this step
        MAX_U64: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        if excess > 0:
            # Oldest of the layer's own slots, all scanned in one block (occ_l <= SCAN_BLK).
            im = sc_offs < occ_l
            s_v = tl.load(ls_l + sc_offs, mask=im, other=0)
            s_v64 = s_v.to(tl.int64)
            st_v = tl.load(hit_stamp_ptr + r_c + s_v64, mask=im, other=0)
            ts_v = tl.load(slot_ts_ptr + r_c + s_v64, mask=im, other=MAX_TS)
            packed_ts = (ts_v.to(tl.uint64) << 32) | s_v.to(tl.uint32).to(tl.uint64)
            cand_u64 = tl.where(
                im & (st_v != stamp), packed_ts, tl.full([SCAN_BLK], MAX_U64, tl.uint64)
            )
            while excess > 0:
                mn = tl.min(cand_u64, axis=0)
                if mn >= MAX_U64:
                    tl.store(err_flag_ptr, 1)
                    excess = 0
                else:
                    best_s = (mn & 0xFFFFFFFF).to(tl.int32)
                    cand_u64 = tl.where(
                        cand_u64 == mn, tl.full([SCAN_BLK], MAX_U64, tl.uint64), cand_u64
                    )
                    s64 = best_s.to(tl.int64)
                    pos_s = tl.load(slot_pos_ptr + r_c + s64)
                    occ_l -= 1
                    if pos_s < occ_l:
                        last_s = tl.load(ls_l + occ_l)
                        tl.store(ls_l + pos_s, last_s)
                        tl.store(slot_pos_ptr + r_c + last_s.to(tl.int64), pos_s)
                    ev_p = tl.load(slot_page_ptr + r_c + s64).to(tl.int64)
                    tl.store(p2s_l + ev_p, -1)
                    tl.store(slot_page_ptr + r_c + s64, -1)
                    tl.store(slot_pos_ptr + r_c + s64, -1)
                    tl.store(free_stack_ptr + r_c + nf, best_s)
                    nf += 1
                    excess -= 1
                tl.debug_barrier()
            tl.store(occ_ptr + r_l + l64, occ_l)

        # 3. Insert misses into layer_slots[r, layer_idx]
        if m_u > 0:
            miss_base = tl.atomic_add(out_miss_count_ptr, m_u)
            j = 0
            while j < m_u:
                p = tl.load(mp_r + (m_u - 1 - j))
                p64 = p.to(tl.int64)
                if nf <= 0:
                    tl.store(err_flag_ptr, 1)
                    tl.store(out_miss_hids_ptr + miss_base + j, host_base)
                    tl.store(out_miss_slots_ptr + miss_base + j, r_c)
                else:
                    nf -= 1
                    s = tl.load(free_stack_ptr + r_c + nf)
                    s64 = s.to(tl.int64)
                    tl.store(slot_page_ptr + r_c + s64, p)
                    tl.store(p2s_l + p64, s)
                    sub_m = (j * 255) // m_u
                    tl.store(slot_ts_ptr + r_c + s64, base_ts + 256 + sub_m)
                    tl.store(ls_l + occ_l, s)
                    tl.store(slot_pos_ptr + r_c + s64, occ_l)
                    if occ_l >= fl_l:
                        pu += 1
                    occ_l += 1
                    tl.store(out_miss_hids_ptr + miss_base + j, host_base + p64)
                    tl.store(out_miss_slots_ptr + miss_base + j, r_c + s64)
                j += 1

        tl.store(occ_ptr + r_l + l64, occ_l)
        tl.store(pool_used_ptr + m64, pu)
        tl.store(n_free_ptr + m64, nf)
        tl.debug_barrier()

        # 5. Vectorized write of exact gather_slots[m, :K_HIST] (clamped >= 0 on error path!)
        sl_final = tl.maximum(tl.load(p2s_l + tp_vec.to(tl.int64), mask=k_m, other=0), 0).to(
            tl.int64
        )
        tl.store(
            out_gather_slots_ptr + m64 * stride_gath_m + k_offs,
            (r_c + sl_final).to(tl.int32),
            mask=k_m,
        )

        if step_t >= warmup_steps:
            tl.atomic_add(layer_misses_ptr + l64, m_u.to(tl.int64))
            tl.atomic_add(layer_reqs_ptr + l64, K_HIST)

    # Shared-pool cache controller; `kvpool._kernels.bucketed` is its CPU twin.
    @triton.jit
    def _gpu_layer_clock_bucketed_controller_kernel(
        top_pages_ptr,  # [M, K_hist] int32
        step_ptr,  # int32[1]
        warmup_steps,
        layer_idx,
        P_max,
        L_total,
        C_req,
        s_pool_req,
        floors_ptr,  # int32[L]
        slot_layer_ptr,  # int32[N, C_req] (-1 if free)
        slot_page_ptr,  # int32[N, C_req] (-1 if free)
        slot_ts_ptr,  # int32[N, C_req] (exact <<10 misses-before-hits timestamp)
        hit_stamp_ptr,  # int32[N, C_req]
        free_stack_ptr,  # int32[N, C_req] (bucket-strided at reset!)
        n_free_ptr,  # int32[N]
        occ_ptr,  # int32[N, L]
        pool_used_ptr,  # int32[N]
        page2slot_ptr,  # int32[N, L, P_max]
        err_flag_ptr,  # int32[1]
        misses_p_ptr,  # int32[N, K_hist]
        out_miss_count_ptr,
        out_miss_hids_ptr,
        out_miss_slots_ptr,
        out_gather_slots_ptr,
        layer_misses_ptr,
        layer_reqs_ptr,
        stride_top_m,
        stride_gath_m,
        K_HIST: tl.constexpr,
        K_PAD: tl.constexpr,
        BUCKET_SZ: tl.constexpr,
        N_BUCKETS: tl.constexpr,
    ):
        MAX_TS: tl.constexpr = 2147483647
        MAX_U64: tl.constexpr = 0x7FFFFFFFFFFFFFFF
        ADJ_BIAS: tl.constexpr = 1073741824  # 1 << 30: keeps adj_ts non-negative even at step 0
        m = tl.program_id(0)
        m64 = m.to(tl.int64)
        l64 = tl.cast(layer_idx, tl.int64)
        step_t = tl.load(step_ptr)
        stamp = step_t * L_total + layer_idx + 1
        host_base = (m64 * L_total + l64) * P_max

        r_c = m64 * C_req
        r_l = m64 * L_total
        p2s_l = page2slot_ptr + (r_l + l64) * P_max
        top_m = top_pages_ptr + m64 * stride_top_m
        mp_r = misses_p_ptr + m64 * K_HIST
        base_ts = step_t << 10

        # 1. Parallel lookup; hit timestamps are younger than this step's miss timestamps
        k_offs = tl.arange(0, K_PAD)
        k_m = k_offs < K_HIST
        tp_vec = tl.load(top_m + k_offs, mask=k_m, other=0)
        sl_vec = tl.load(p2s_l + tp_vec.to(tl.int64), mask=k_m, other=-1)
        is_hit = k_m & (sl_vec >= 0)
        is_miss = k_m & (sl_vec < 0)
        hit_ts = base_ts + 512 + (K_HIST - 1 - k_offs)
        safe_sl = tl.where(is_hit, sl_vec, 0).to(tl.int64)
        tl.store(slot_ts_ptr + r_c + safe_sl, hit_ts, mask=is_hit)
        tl.store(hit_stamp_ptr + r_c + safe_sl, stamp, mask=is_hit)

        m_u = tl.sum(is_miss.to(tl.int32), axis=0)
        if m_u > 0:
            miss_pos = tl.cumsum(is_miss.to(tl.int32), axis=0) - 1
            tl.store(mp_r + tl.where(is_miss, miss_pos, 0), tp_vec, mask=is_miss)
        tl.debug_barrier()

        fl_l = tl.load(floors_ptr + l64)
        occ_l = tl.load(occ_ptr + r_l + l64)
        pu = tl.load(pool_used_ptr + m64)
        nf = tl.load(n_free_ptr + m64)

        old_above = tl.where(occ_l > fl_l, occ_l - fl_l, 0)
        new_occ_l = occ_l + m_u
        new_above = tl.where(new_occ_l > fl_l, new_occ_l - fl_l, 0)
        excess = (pu - old_above + new_above) - s_pool_req

        # 2. Register-resident Layer-Clock bucketed victim selection (ZERO inner-loop vector loads!)
        if excess > 0:
            cur_target_l = new_occ_l
            b_offs = tl.arange(0, BUCKET_SZ)
            # Start bucket advances by one per layer, per step and per request.
            start_b = (step_t + layer_idx + m) % N_BUCKETS
            b_try = 0
            while excess > 0 and b_try < N_BUCKETS:
                b_id = (start_b + b_try) % N_BUCKETS
                s_idx = b_id * BUCKET_SZ + b_offs
                s_valid = s_idx < C_req
                s_idx64 = s_idx.to(tl.int64)
                sl_ly = tl.load(slot_layer_ptr + r_c + s_idx64, mask=s_valid, other=-1)
                sl_st = tl.load(hit_stamp_ptr + r_c + s_idx64, mask=s_valid, other=0)
                sl_ts = tl.load(slot_ts_ptr + r_c + s_idx64, mask=s_valid, other=MAX_TS)
                safe_ly = tl.where(sl_ly >= 0, sl_ly, 0).to(tl.int64)
                ly_occ = tl.load(occ_ptr + r_l + safe_ly, mask=(sl_ly >= 0), other=0)
                ly_fl = tl.load(floors_ptr + safe_ly, mask=(sl_ly >= 0), other=0)
                eff_o = tl.where(sl_ly == layer_idx, cur_target_l, ly_occ)
                elig = s_valid & (sl_ly >= 0) & (sl_st != stamp) & (eff_o > ly_fl)
                # Exact Layer-Clock aging: minimize (slot_ts - 1[sl_ly <= layer_idx] << 10)
                adj_ts = sl_ts - tl.where(sl_ly <= layer_idx, 1024, 0)
                adj_u32 = (adj_ts + ADJ_BIAS).to(tl.uint32)
                packed = (adj_u32.to(tl.uint64) << 32) | b_offs.to(tl.uint32).to(tl.uint64)
                cand_u64 = tl.where(elig, packed, tl.full([BUCKET_SZ], MAX_U64, tl.uint64))

                has_cand = 1
                while excess > 0 and has_cand == 1:
                    mn = tl.min(cand_u64, axis=0)
                    if mn < MAX_U64:
                        best_loc = (mn & 0xFFFFFFFF).to(tl.int32)
                        s = b_id * BUCKET_SZ + best_loc
                        s64 = s.to(tl.int64)
                        bv = tl.load(slot_layer_ptr + r_c + s64)
                        bv64 = bv.to(tl.int64)
                        ev_p = tl.load(slot_page_ptr + r_c + s64).to(tl.int64)
                        tl.store(page2slot_ptr + (r_l + bv64) * P_max + ev_p, -1)
                        tl.store(slot_layer_ptr + r_c + s64, -1)
                        tl.store(slot_page_ptr + r_c + s64, -1)
                        tl.store(free_stack_ptr + r_c + nf, s)
                        nf += 1
                        cand_u64 = tl.where(
                            b_offs == best_loc, tl.full([BUCKET_SZ], MAX_U64, tl.uint64), cand_u64
                        )
                        fl_bv = tl.load(floors_ptr + bv64)
                        if bv == layer_idx:
                            if occ_l > fl_l:
                                pu -= 1
                            occ_l -= 1
                            cur_target_l -= 1
                            tl.store(occ_ptr + r_l + l64, occ_l)
                            new_eff_bv = cur_target_l
                        else:
                            pu -= 1
                            bv_occ = tl.load(occ_ptr + r_l + bv64) - 1
                            tl.store(occ_ptr + r_l + bv64, bv_occ)
                            new_eff_bv = bv_occ
                        if new_eff_bv <= fl_bv:
                            cand_u64 = tl.where(
                                sl_ly == bv, tl.full([BUCKET_SZ], MAX_U64, tl.uint64), cand_u64
                            )
                        excess -= 1
                    else:
                        has_cand = 0
                tl.debug_barrier()
                b_try += 1
            if excess > 0:
                tl.store(err_flag_ptr, 1)

        # 3. Admit misses into popped free slots (exact misses-before-hits int32 timestamp)
        if m_u > 0:
            miss_base = tl.atomic_add(out_miss_count_ptr, m_u)
            j = 0
            while j < m_u:
                p = tl.load(mp_r + (m_u - 1 - j))
                p64 = p.to(tl.int64)
                if nf <= 0:
                    tl.store(err_flag_ptr, 1)
                    tl.store(out_miss_hids_ptr + miss_base + j, host_base)
                    tl.store(out_miss_slots_ptr + miss_base + j, r_c)
                else:
                    nf -= 1
                    s = tl.load(free_stack_ptr + r_c + nf)
                    s64 = s.to(tl.int64)
                    tl.store(slot_layer_ptr + r_c + s64, layer_idx)
                    tl.store(slot_page_ptr + r_c + s64, p)
                    tl.store(p2s_l + p64, s)
                    tl.store(slot_ts_ptr + r_c + s64, base_ts + 256 + j)
                    if occ_l >= fl_l:
                        pu += 1
                    occ_l += 1
                    tl.store(out_miss_hids_ptr + miss_base + j, host_base + p64)
                    tl.store(out_miss_slots_ptr + miss_base + j, r_c + s64)
                j += 1

        tl.store(occ_ptr + r_l + l64, occ_l)
        tl.store(pool_used_ptr + m64, pu)
        tl.store(n_free_ptr + m64, nf)
        tl.debug_barrier()

        # 4. Vectorized gather_slots output (clamped >= 0 on error path!)
        sl_final = tl.maximum(tl.load(p2s_l + tp_vec.to(tl.int64), mask=k_m, other=0), 0).to(
            tl.int64
        )
        tl.store(
            out_gather_slots_ptr + m64 * stride_gath_m + k_offs,
            (r_c + sl_final).to(tl.int32),
            mask=k_m,
        )
        if step_t >= warmup_steps:
            tl.atomic_add(layer_misses_ptr + l64, m_u.to(tl.int64))
            tl.atomic_add(layer_reqs_ptr + l64, K_HIST)

    # Attention over the selected cache slots plus the newest page, in NUM_SPLITS parts.
    @triton.jit
    def _paged_flash_decode_stage1_kernel(
        q_ptr,  # [M, H_q, D] bf16
        gpu_kv_ptr,  # [total_slots, 2, H_kv, PAGE_S, D] bf16
        newest_kv_ptr,  # [N, L, 2, H_kv, PAGE_S, D] bf16
        gather_slots_ptr,  # [M, K_hist] int32
        pos_ptr,  # int32[N]
        mid_o_ptr,  # [M, H_kv, NUM_SPLITS, G_REP, D] fp32
        mid_lse_ptr,  # [M, H_kv, NUM_SPLITS, G_REP] fp32
        layer_idx,
        sm_scale,
        stride_q_m,
        stride_q_h,
        stride_gkv_s,
        stride_gkv_kv,
        stride_gkv_h,
        stride_gkv_p,
        stride_nkv_n,
        stride_nkv_l,
        stride_nkv_kv,
        stride_nkv_h,
        stride_nkv_p,
        stride_gs_m,
        stride_mo_m,
        stride_mo_h,
        stride_mo_sp,
        stride_mo_g,
        stride_ml_m,
        stride_ml_h,
        stride_ml_sp,
        K_HIST: tl.constexpr,
        PAGES_PER_SPLIT: tl.constexpr,
        PAGE_S: tl.constexpr,
        G_REP: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_kv = tl.program_id(1)
        sp = tl.program_id(2)
        m64 = m.to(tl.int64)
        h_kv64 = h_kv.to(tl.int64)
        sp64 = sp.to(tl.int64)
        l64 = tl.cast(layer_idx, tl.int64)
        n_tail = (tl.load(pos_ptr + m64) % PAGE_S) + 1

        g_offs = tl.arange(0, G_PAD)
        g_mask = g_offs < G_REP
        d_offs = tl.arange(0, HEAD_D).to(tl.int64)
        p_offs = tl.arange(0, PAGE_S)
        p_offs64 = p_offs.to(tl.int64)

        # Load Q group [G_PAD, HEAD_D] (bf16 for Tensor Core dot)
        q_ptrs = (
            q_ptr
            + m64 * stride_q_m
            + (h_kv64 * G_REP + g_offs[:, None].to(tl.int64)) * stride_q_h
            + d_offs[None, :]
        )
        q_blk = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)

        m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        acc = tl.zeros([G_PAD, HEAD_D], dtype=tl.float32)

        total_pages = K_HIST + 1
        p_start = sp * PAGES_PER_SPLIT
        p_end = tl.minimum(p_start + PAGES_PER_SPLIT, total_pages)
        gs_m = gather_slots_ptr + m64 * stride_gs_m

        for pi in range(p_start, p_end):
            is_newest = pi == K_HIST
            if is_newest:
                k_base = (
                    newest_kv_ptr + m64 * stride_nkv_n + l64 * stride_nkv_l + h_kv64 * stride_nkv_h
                )
                v_base = k_base + stride_nkv_kv
                # Mask unused rows of the newest page to 0 so stale NaN/Inf cannot reach the dots
                tail_m = p_offs[:, None] < n_tail
                k_blk = tl.load(
                    k_base + p_offs64[:, None] * stride_nkv_p + d_offs[None, :],
                    mask=tail_m,
                    other=0.0,
                )
                v_blk = tl.load(
                    v_base + p_offs64[:, None] * stride_nkv_p + d_offs[None, :],
                    mask=tail_m,
                    other=0.0,
                )
            else:
                slot = tl.load(gs_m + pi).to(tl.int64)
                k_base = gpu_kv_ptr + slot * stride_gkv_s + h_kv64 * stride_gkv_h
                v_base = k_base + stride_gkv_kv
                k_blk = tl.load(k_base + p_offs64[:, None] * stride_gkv_p + d_offs[None, :])
                v_blk = tl.load(v_base + p_offs64[:, None] * stride_gkv_p + d_offs[None, :])

            # [G_PAD, HEAD_D] @ [HEAD_D, PAGE_S] -> [G_PAD, PAGE_S] fp32
            qk = tl.dot(q_blk, tl.trans(k_blk)) * sm_scale
            if is_newest:
                qk = tl.where(p_offs[None, :] < n_tail, qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p_w = tl.exp(qk - m_new[:, None])
            l_new = l_i * alpha + tl.sum(p_w, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_w.to(v_blk.dtype), v_blk)
            m_i = m_new
            l_i = l_new

        # Store normalized partial output & exact log-sum-exp
        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))

        mo_base = mid_o_ptr + m64 * stride_mo_m + h_kv64 * stride_mo_h + sp64 * stride_mo_sp
        tl.store(
            mo_base + g_offs[:, None].to(tl.int64) * stride_mo_g + d_offs[None, :],
            acc,
            mask=g_mask[:, None],
        )
        ml_base = mid_lse_ptr + m64 * stride_ml_m + h_kv64 * stride_ml_h + sp64 * stride_ml_sp
        tl.store(ml_base + g_offs.to(tl.int64), lse, mask=g_mask)

    # Merge the parts of the kernel above by their log-sum-exp.
    @triton.jit
    def _paged_flash_decode_combine_kernel(
        mid_o_ptr,  # [M, H_kv, NUM_SPLITS, G_REP, D] fp32
        mid_lse_ptr,  # [M, H_kv, NUM_SPLITS, G_REP] fp32
        out_ptr,  # [M, H_q, D] bf16
        stride_mo_m,
        stride_mo_h,
        stride_mo_sp,
        stride_mo_g,
        stride_ml_m,
        stride_ml_h,
        stride_ml_sp,
        stride_o_m,
        stride_o_h,
        G_REP: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HEAD_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h_q = tl.program_id(1)
        m64 = m.to(tl.int64)
        h_q64 = h_q.to(tl.int64)
        h_kv64 = (h_q // G_REP).to(tl.int64)
        g64 = (h_q - (h_q // G_REP) * G_REP).to(tl.int64)
        d_offs = tl.arange(0, HEAD_D).to(tl.int64)
        sp_offs = tl.arange(0, NUM_SPLITS).to(tl.int64)

        ml_base = mid_lse_ptr + m64 * stride_ml_m + h_kv64 * stride_ml_h + g64
        lse_all = tl.load(ml_base + sp_offs * stride_ml_sp)
        lse_max = tl.max(lse_all, axis=0)
        # Guard all-invalid (-inf) splits against (-inf - -inf = NaN)
        safe_max = tl.where(lse_max > -1e30, lse_max, 0.0)
        w = tl.where(lse_all > -1e30, tl.exp(lse_all - safe_max), 0.0)
        w_sum = tl.sum(w, axis=0)
        w_norm = tl.where(w_sum > 0.0, w / tl.where(w_sum > 0.0, w_sum, 1.0), 0.0)

        mo_base = mid_o_ptr + m64 * stride_mo_m + h_kv64 * stride_mo_h + g64 * stride_mo_g
        o_all = tl.load(mo_base + sp_offs[:, None] * stride_mo_sp + d_offs[None, :])
        out = tl.sum(o_all * w_norm[:, None], axis=0)
        tl.store(
            out_ptr + m64 * stride_o_m + h_q64 * stride_o_h + d_offs,
            out.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _fused_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_x,
        stride_o,
        eps,
        H_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H_DIM
        x = tl.load(x_ptr + m * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H_DIM
        rstd = tl.rsqrt(var + eps)
        # Match HF Qwen3RMSNorm / LlamaRMSNorm: cast normed x to input dtype before weight multiply
        x_norm = (x * rstd).to(out_ptr.dtype.element_ty).to(tl.float32)
        y = (x_norm * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + m * stride_o + offs, y, mask=mask)

    @triton.jit
    def _fused_res_rmsnorm_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        out_res_ptr,
        out_norm_ptr,
        stride_r,
        stride_d,
        stride_or,
        stride_on,
        eps,
        H_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H_DIM
        r = tl.load(res_ptr + m * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(delta_ptr + m * stride_d + offs, mask=mask, other=0.0).to(tl.float32)
        h = (r + d).to(out_res_ptr.dtype.element_ty)
        tl.store(out_res_ptr + m * stride_or + offs, h, mask=mask)
        hf = h.to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(hf * hf, axis=0) / H_DIM
        rstd = tl.rsqrt(var + eps)
        h_norm = (hf * rstd).to(out_norm_ptr.dtype.element_ty).to(tl.float32)
        y = (h_norm * w).to(out_norm_ptr.dtype.element_ty)
        tl.store(out_norm_ptr + m * stride_on + offs, y, mask=mask)

    @triton.jit
    def _fused_qkv_rope_append_kernel(
        qkv_ptr,  # [M, (H_q + 2*H_kv) * D] bf16
        q_out_ptr,  # [M, H_q, D] bf16
        newest_kv_ptr,  # [N, L, 2, H_kv, PAGE_S, D] bf16
        q_norm_w_ptr,  # [D] bf16
        k_norm_w_ptr,  # [D] bf16
        cos_table_ptr,  # [max_len, D] bf16
        sin_table_ptr,  # [max_len, D] bf16
        pos_ptr,  # int32[N]
        layer_idx,
        eps,
        stride_qkv_m,
        stride_qo_m,
        stride_qo_h,
        stride_nk_n,
        stride_nk_l,
        stride_nk_kv,
        stride_nk_h,
        stride_nk_p,
        stride_cs_p,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        PAGE_S: tl.constexpr,
        HEAD_D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        head_id = tl.program_id(1)  # 0..H_Q-1 = Q, H_Q..H_Q+H_KV-1 = K, H_Q+H_KV..H_Q+2*H_KV-1 = V
        m64 = m.to(tl.int64)
        head_id64 = head_id.to(tl.int64)
        l64 = tl.cast(layer_idx, tl.int64)
        pos = tl.load(pos_ptr + m64)
        pos64 = pos.to(tl.int64)
        off64 = (pos % PAGE_S).to(tl.int64)

        half_offs = tl.arange(0, HALF_D).to(tl.int64)
        qkv_base = qkv_ptr + m64 * stride_qkv_m + head_id64 * HEAD_D

        if head_id >= H_Q + H_KV:
            # V head: direct copy into newest_kv[r, layer_idx, 1, hv, off, :]
            hv64 = (head_id - (H_Q + H_KV)).to(tl.int64)
            v1 = tl.load(qkv_base + half_offs)
            v2 = tl.load(qkv_base + HALF_D + half_offs)
            dst_v = (
                newest_kv_ptr
                + m64 * stride_nk_n
                + l64 * stride_nk_l
                + stride_nk_kv
                + hv64 * stride_nk_h
                + off64 * stride_nk_p
            )
            tl.store(dst_v + half_offs, v1)
            tl.store(dst_v + HALF_D + half_offs, v2)
            return

        x1 = tl.load(qkv_base + half_offs).to(tl.float32)
        x2 = tl.load(qkv_base + HALF_D + half_offs).to(tl.float32)

        w_ptr = q_norm_w_ptr if head_id < H_Q else k_norm_w_ptr
        w1 = tl.load(w_ptr + half_offs).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_D + half_offs).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_D
        rstd = tl.rsqrt(var + eps)
        # As HF Qwen3RMSNorm: cast normed x to the input dtype, multiply by weight, round again
        x1n = (x1 * rstd).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        x2n = (x2 * rstd).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        x1 = (x1n * w1).to(qkv_ptr.dtype.element_ty).to(tl.float32)
        x2 = (x2n * w2).to(qkv_ptr.dtype.element_ty).to(tl.float32)

        c1 = tl.load(cos_table_ptr + pos64 * stride_cs_p + half_offs).to(tl.float32)
        c2 = tl.load(cos_table_ptr + pos64 * stride_cs_p + HALF_D + half_offs).to(tl.float32)
        s1 = tl.load(sin_table_ptr + pos64 * stride_cs_p + half_offs).to(tl.float32)
        s2 = tl.load(sin_table_ptr + pos64 * stride_cs_p + HALF_D + half_offs).to(tl.float32)

        # RoPE: out1 = x1 * c1 - x2 * s1; out2 = x2 * c2 + x1 * s2
        y1 = (x1 * c1 - x2 * s1).to(qkv_ptr.dtype.element_ty)
        y2 = (x2 * c2 + x1 * s2).to(qkv_ptr.dtype.element_ty)

        if head_id < H_Q:
            dst_q = q_out_ptr + m64 * stride_qo_m + head_id64 * stride_qo_h
            tl.store(dst_q + half_offs, y1)
            tl.store(dst_q + HALF_D + half_offs, y2)
        else:
            hk64 = (head_id - H_Q).to(tl.int64)
            dst_k = (
                newest_kv_ptr
                + m64 * stride_nk_n
                + l64 * stride_nk_l
                + hk64 * stride_nk_h
                + off64 * stride_nk_p
            )
            tl.store(dst_k + half_offs, y1)
            tl.store(dst_k + HALF_D + half_offs, y2)

    # MoE, first half: SwiGLU(gate, up) of one token for one of its experts.
    @triton.jit
    def _moe_decode_gate_up_swiglu_kernel(
        x_ptr,  # [M, H] bf16
        w_gu_ptr,  # [E, 2*I, H] fp8
        w_scale_ptr,  # [E] fp32
        topk_idx_ptr,  # [M, TOP_K] int32/int64
        out_ptr,  # [M * TOP_K, I] bf16
        stride_x_m,
        stride_w_e,
        stride_w_n,
        stride_tk_m,
        stride_o_t,
        H_DIM: tl.constexpr,
        I_DIM: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Each CTA computes [BLOCK_N] SwiGLU outputs for one (m, k_slot) pair!
        t_id = tl.program_id(0)
        pid_n = tl.program_id(1)
        t_id64 = t_id.to(tl.int64)
        m64 = (t_id // TOP_K).to(tl.int64)
        k_slot64 = (t_id - (t_id // TOP_K) * TOP_K).to(tl.int64)
        ex = tl.load(topk_idx_ptr + m64 * stride_tk_m + k_slot64).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < I_DIM
        n_offs64 = n_offs.to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)

        acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
        w_ex_base = w_gu_ptr + ex * stride_w_e
        x_m = x_ptr + m64 * stride_x_m

        for k0 in range(0, H_DIM, BLOCK_K):
            kk = k0 + k_offs
            km = kk < H_DIM
            kk64 = kk.to(tl.int64)
            xv = tl.load(x_m + kk64, mask=km, other=0.0).to(tl.float32)
            wg = tl.load(
                w_ex_base + n_offs64[:, None] * stride_w_n + kk64[None, :],
                mask=n_mask[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            wu = tl.load(
                w_ex_base + (I_DIM + n_offs64[:, None]) * stride_w_n + kk64[None, :],
                mask=n_mask[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_g += tl.sum(wg * xv[None, :], axis=1)
            acc_u += tl.sum(wu * xv[None, :], axis=1)

        sc = tl.load(w_scale_ptr + ex).to(tl.float32)
        acc_g *= sc
        acc_u *= sc

        y = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            out_ptr + t_id64 * stride_o_t + n_offs64, y.to(out_ptr.dtype.element_ty), mask=n_mask
        )

    # MoE, second half: down-projection, routing-weighted sum over experts, residual.
    @triton.jit
    def _moe_decode_down_reduce_kernel(
        mid_ptr,  # [M * TOP_K, I] bf16
        w_down_ptr,  # [E, H, I] fp8
        w_scale_ptr,  # [E] fp32
        topk_idx_ptr,  # [M, TOP_K] int32/int64
        topk_w_ptr,  # [M, TOP_K] bf16
        res_ptr,  # [M, H] bf16
        out_ptr,  # [M, H] bf16
        stride_mid_t,
        stride_w_e,
        stride_w_h,
        stride_tk_m,
        stride_r_m,
        stride_o_m,
        H_DIM: tl.constexpr,
        I_DIM: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Each CTA computes [BLOCK_H] final output (sum over TOP_K experts + residual) for token m!
        m = tl.program_id(0)
        pid_h = tl.program_id(1)
        m64 = m.to(tl.int64)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_DIM
        h_offs64 = h_offs.to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)

        acc_tot = tl.load(res_ptr + m64 * stride_r_m + h_offs64, mask=h_mask, other=0.0).to(
            tl.float32
        )
        for k_slot in tl.static_range(TOP_K):
            t_id64 = m64 * TOP_K + k_slot
            ex = tl.load(topk_idx_ptr + m64 * stride_tk_m + k_slot).to(tl.int64)
            rw = tl.load(topk_w_ptr + m64 * stride_tk_m + k_slot).to(tl.float32)
            w_ex_base = w_down_ptr + ex * stride_w_e
            mid_t = mid_ptr + t_id64 * stride_mid_t
            acc_e = tl.zeros([BLOCK_H], dtype=tl.float32)
            for k0 in range(0, I_DIM, BLOCK_K):
                kk = k0 + k_offs
                km = kk < I_DIM
                kk64 = kk.to(tl.int64)
                mv = tl.load(mid_t + kk64, mask=km, other=0.0).to(tl.float32)
                wd = tl.load(
                    w_ex_base + h_offs64[:, None] * stride_w_h + kk64[None, :],
                    mask=h_mask[:, None] & km[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_e += tl.sum(wd * mv[None, :], axis=1)
            sc = tl.load(w_scale_ptr + ex).to(tl.float32)
            acc_e *= sc
            acc_tot += acc_e * rw

        tl.store(
            out_ptr + m64 * stride_o_m + h_offs64, acc_tot.to(out_ptr.dtype.element_ty), mask=h_mask
        )

    return {
        "uva_swap_in": _uva_swap_in_kernel,
        "seal_page_bounds": _seal_page_bounds_kernel,
        "uva_backup_sealed": _uva_backup_sealed_page_kernel,
        "fused_quest_score": _fused_quest_score_kernel,
        "fused_topk_pages": _fused_topk_pages_kernel,
        "gpu_lru_controller": _gpu_lru_controller_kernel,
        "gpu_layer_clock_bucketed_controller": _gpu_layer_clock_bucketed_controller_kernel,
        "paged_flash_stage1": _paged_flash_decode_stage1_kernel,
        "paged_flash_combine": _paged_flash_decode_combine_kernel,
        "fused_rmsnorm": _fused_rmsnorm_kernel,
        "fused_res_rmsnorm": _fused_res_rmsnorm_kernel,
        "fused_qkv_rope_append": _fused_qkv_rope_append_kernel,
        "moe_decode_gate_up": _moe_decode_gate_up_swiglu_kernel,
        "moe_decode_down_reduce": _moe_decode_down_reduce_kernel,
    }


# ---- Launchers: grids, strides and compile-time constants as the benchmark ran them ----


def launch_uva_swap_in(host_ptr, gpu_kv_u32, miss_hids, miss_slots, miss_count, *, page_bytes):
    """Copy the pages the controller reported missing from pinned host memory into their slots."""
    page_u32 = page_bytes // 4
    chunks = 8 if page_bytes >= 65536 else 4
    _get_kernels()["uva_swap_in"][(256,)](
        host_ptr, gpu_kv_u32, miss_hids, miss_slots, miss_count,
        PAGE_U32=page_u32, CHUNKS_PER_PAGE=chunks, CHUNK_U32=page_u32 // chunks, num_warps=8,
    )  # fmt: skip


def launch_seal_page_and_backup(
    newest_kv, newest_kv_u32, kmax, kmin, host_ptr, pos, *, layer, page_bytes
):
    """Where a request's newest page just filled: write its Quest bounds and back it up to host."""
    ks = _get_kernels()
    n_req, n_layers, _, h_kv, page_size, head_dim = newest_kv.shape
    n_pages = kmax.shape[3]
    ks["seal_page_bounds"][(n_req, h_kv)](
        newest_kv, kmax, kmin, pos, layer, n_pages,
        newest_kv.stride(0), newest_kv.stride(1), newest_kv.stride(3), newest_kv.stride(4),
        kmax.stride(0), kmax.stride(1), kmax.stride(2), kmax.stride(3),
        PAGE_S=page_size, HEAD_D=head_dim, num_warps=4,
    )  # fmt: skip
    page_u32 = page_bytes // 4
    ks["uva_backup_sealed"][(n_req, 8)](
        newest_kv_u32, host_ptr, pos, layer, n_layers, n_pages,
        PAGE_S=page_size, PAGE_U32=page_u32, CHUNK_U32=page_u32 // 8,
        num_warps=8,
    )  # fmt: skip


def launch_fused_quest_score(q, kmax, kmin, scores, pos, *, layer, page_size):
    """Quest upper bound of every past page's attention score, summed over heads."""
    m, h_q, head_dim = q.shape
    h_kv, n_pages = kmax.shape[2], kmax.shape[3]
    _get_kernels()["fused_quest_score"][(m, (n_pages + 31) // 32)](
        q, kmax, kmin, scores, pos, layer, q.stride(0), q.stride(1),
        kmax.stride(0), kmax.stride(1), kmax.stride(2), kmax.stride(3), scores.stride(0), n_pages,
        PAGE_S=page_size, H_KV=h_kv, G_REP=h_q // h_kv, HEAD_D=head_dim, BLOCK_P=32, num_warps=4,
    )  # fmt: skip


def launch_paged_sparse_flash_decode(
    q, gpu_kv, newest_kv, gather_slots, pos, mid_o, mid_lse, out, *, layer
):
    """Attention of one query per request over its selected cache slots and its newest page."""
    m, h_q, head_dim = q.shape
    h_kv, page_size = gpu_kv.shape[2], gpu_kv.shape[3]
    k_hist, g_rep, n_splits = gather_slots.shape[1], h_q // h_kv, mid_o.shape[2]
    for name, v in (("head_dim", head_dim), ("page_size", page_size)):
        if v < 16 or v & (v - 1):
            raise ValueError(f"{name} must be a power of 2 >= 16, got {v}")
    ks = _get_kernels()
    ks["paged_flash_stage1"][(m, h_kv, n_splits)](
        q, gpu_kv, newest_kv, gather_slots, pos, mid_o, mid_lse, layer,
        1.0 / math.sqrt(head_dim), q.stride(0), q.stride(1),
        gpu_kv.stride(0), gpu_kv.stride(1), gpu_kv.stride(2), gpu_kv.stride(3),
        newest_kv.stride(0), newest_kv.stride(1), newest_kv.stride(2), newest_kv.stride(3),
        newest_kv.stride(4), gather_slots.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        K_HIST=k_hist, PAGES_PER_SPLIT=(k_hist + n_splits) // n_splits,
        PAGE_S=page_size, G_REP=g_rep, G_PAD=max(16, 1 << (g_rep - 1).bit_length()),
        HEAD_D=head_dim, num_warps=4,
    )  # fmt: skip
    ks["paged_flash_combine"][(m, h_q)](
        mid_o, mid_lse, out, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2), out.stride(0), out.stride(1),
        G_REP=g_rep, NUM_SPLITS=n_splits, HEAD_D=head_dim, num_warps=2,
    )  # fmt: skip


def launch_fused_rmsnorm(x, weight, out, eps):
    import triton

    m, hidden = x.shape
    _get_kernels()["fused_rmsnorm"][(m,)](
        x, weight, out, x.stride(0), out.stride(0), eps,
        H_DIM=hidden, BLOCK_H=triton.next_power_of_2(hidden), num_warps=8,
    )  # fmt: skip


def launch_fused_res_rmsnorm(res, delta, weight, out_res, out_norm, eps):
    """`out_res = res + delta`, `out_norm = RMSNorm(out_res)`."""
    import triton

    m, hidden = res.shape
    _get_kernels()["fused_res_rmsnorm"][(m,)](
        res, delta, weight, out_res, out_norm,
        res.stride(0), delta.stride(0), out_res.stride(0), out_norm.stride(0), eps,
        H_DIM=hidden, BLOCK_H=triton.next_power_of_2(hidden), num_warps=8,
    )  # fmt: skip


def launch_fused_qkv_rope_append(
    qkv, q_out, newest_kv, q_norm_w, k_norm_w, cos, sin, pos, *, layer, eps
):
    """Split the projection into heads, apply QK-norm and RoPE, append K, V to the newest page."""
    m, h_q, head_dim = q_out.shape
    h_kv, page_size = newest_kv.shape[3], newest_kv.shape[4]
    _get_kernels()["fused_qkv_rope_append"][(m, h_q + 2 * h_kv)](
        qkv, q_out, newest_kv, q_norm_w, k_norm_w, cos, sin, pos, layer, eps,
        qkv.stride(0), q_out.stride(0), q_out.stride(1),
        newest_kv.stride(0), newest_kv.stride(1), newest_kv.stride(2), newest_kv.stride(3),
        newest_kv.stride(4), cos.stride(0),
        H_Q=h_q, H_KV=h_kv, PAGE_S=page_size, HEAD_D=head_dim, HALF_D=head_dim // 2,
        num_warps=2,
    )  # fmt: skip


def launch_fused_moe_decode(
    x, res, out, router_w, w_gate_up, w_down, gu_scale, down_scale, mid, *, top_k, norm_topk_prob
):
    """`out = res + MoE(x)` on FP8 expert weights: route in PyTorch, experts in two kernels."""
    import torch
    import torch.nn.functional as F

    m, hidden = x.shape
    inter = w_gate_up.shape[1] // 2
    logits = torch.nan_to_num(F.linear(x, router_w).float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    topk_w, topk_idx = torch.topk(F.softmax(logits, dim=-1), top_k, dim=-1)
    if norm_topk_prob:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    topk_w = topk_w.to(x.dtype)
    ks = _get_kernels()
    ks["moe_decode_gate_up"][(m * top_k, (inter + 31) // 32)](
        x, w_gate_up, gu_scale, topk_idx, mid,
        x.stride(0), w_gate_up.stride(0), w_gate_up.stride(1), topk_idx.stride(0), mid.stride(0),
        H_DIM=hidden, I_DIM=inter, TOP_K=top_k, BLOCK_N=32, BLOCK_K=128,
        num_warps=4,
    )  # fmt: skip
    ks["moe_decode_down_reduce"][(m, (hidden + 31) // 32)](
        mid, w_down, down_scale, topk_idx, topk_w, res, out,
        mid.stride(0), w_down.stride(0), w_down.stride(1), topk_idx.stride(0), res.stride(0),
        out.stride(0),
        H_DIM=hidden, I_DIM=inter, TOP_K=top_k, BLOCK_H=32, BLOCK_K=128,
        num_warps=4,
    )  # fmt: skip


# ---- Page-cache controller ----


class CacheController:
    """Page cache of `n_req` requests, resident on the GPU, stepped once per layer.

    Each request has `capacity` page slots for all its layers. `pooled=False` is the baseline:
    every layer owns `floors[l]` slots (they must add up to `capacity`) and evicts its own least
    recently used page. `pooled=True` is the shared pool of `kvpool.simulate_pool`'s `bucketed`
    variant: slots beyond the floors go to whichever layer needs them. A step selects each
    request's `k_hist` best pages, updates the cache and leaves in `gather_slots` where the
    selected pages are and in `miss_hids` / `miss_slots` / `miss_count` what has to be fetched.
    """

    def __init__(
        self, pooled, n_req, n_layers, capacity, floors, n_pages, k_hist, device, bucket_size=1024
    ):
        import torch

        floors = np.ascontiguousarray(floors, dtype=np.int32)
        shared = capacity - int(floors.sum())
        if floors.shape != (n_layers,) or floors.min() < k_hist or shared < 0:
            raise ValueError("need one floor >= k_hist per layer and sum(floors) <= capacity")
        if not pooled and (shared or floors.max() > 1024):
            raise ValueError("per-layer LRU needs sum(floors) == capacity and floors <= 1024")
        if not 1 <= k_hist <= 255 or not k_hist <= n_pages <= 4096:
            raise ValueError("need 1 <= k_hist <= 255 and k_hist <= n_pages <= 4096")
        if n_req * capacity >= 1 << 31 or bucket_size < 16 or bucket_size & (bucket_size - 1):
            raise ValueError("need n_req * capacity < 2**31 and bucket_size a power of 2 >= 16")
        self.pooled, self.n_req, self.n_layers, self.capacity = pooled, n_req, n_layers, capacity
        self.n_pages, self.k_hist, self.shared = n_pages, k_hist, shared
        self.k_pad = max(16, 1 << (k_hist - 1).bit_length())
        self.bucket_size = min(bucket_size, max(64, 1 << (capacity - 1).bit_length()))
        self.n_buckets = -(-capacity // self.bucket_size)
        self.scan_block = min(1024, max(128, 1 << (int(floors.max()) - 1).bit_length()))
        self.max_layer_slots = min(n_pages, capacity)
        free = free_stack_order(capacity, self.bucket_size if pooled else capacity)
        self._free_init = torch.from_numpy(free).to(device).expand(n_req, -1)

        def i32(*shape):
            return torch.empty(shape, dtype=torch.int32, device=device)

        self.floors = torch.from_numpy(floors).to(device)
        self.page2slot, self.occ = i32(n_req, n_layers, n_pages), i32(n_req, n_layers)
        self.slot_page, self.slot_ts = i32(n_req, capacity), i32(n_req, capacity)
        self.hit_stamp, self.free_stack = i32(n_req, capacity), i32(n_req, capacity)
        self.n_free, self.pool_used, self.err_flag = i32(n_req), i32(n_req), i32(1)
        self.misses_p = i32(n_req, k_hist)
        # Pool: owner layer of each slot. Per-layer LRU: each layer's dense slot list.
        self.slot_layer = i32(n_req, capacity) if pooled else None
        self.slot_pos = None if pooled else i32(n_req, capacity)
        self.layer_slots = None if pooled else i32(n_req, n_layers, self.max_layer_slots)
        self.miss_count = i32(1)
        self.miss_hids = torch.empty(n_req * k_hist, dtype=torch.int64, device=device)
        self.miss_slots = torch.empty(n_req * k_hist, dtype=torch.int64, device=device)
        self.gather_slots, self.top_pages = i32(n_req, k_hist), i32(n_req, k_hist)
        # Counted from `warmup_steps` on.
        self.layer_misses = torch.empty(n_layers, dtype=torch.int64, device=device)
        self.layer_reqs = torch.empty(n_layers, dtype=torch.int64, device=device)
        self.reset()

    def reset(self) -> None:
        for t in (self.page2slot, self.slot_page, self.slot_layer, self.slot_pos, self.layer_slots):
            if t is not None:
                t.fill_(-1)
        for t in (self.occ, self.slot_ts, self.hit_stamp, self.pool_used, self.err_flag,
                  self.miss_count, self.layer_misses, self.layer_reqs):  # fmt: skip
            t.zero_()
        self.free_stack.copy_(self._free_init)
        self.n_free.fill_(self.capacity)

    def step_layer(self, layer, scores, pos, step, warmup_steps, *, page_size, top_pages=None):
        """Select pages from `scores` (or take `top_pages`, distinct past pages) and update."""
        import triton

        ks = _get_kernels()
        m = scores.shape[0] if top_pages is None else top_pages.shape[0]
        if top_pages is None:
            block_p = max(256, triton.next_power_of_2(max(self.n_pages, self.k_hist)))
            ks["fused_topk_pages"][(m,)](
                scores, self.top_pages, self.miss_count, pos, self.n_pages,
                scores.stride(0), self.top_pages.stride(0),
                PAGE_S=page_size, K_HIST=self.k_hist, BLOCK_P=block_p,
                num_warps=8 if block_p >= 1024 else 4,
            )  # fmt: skip
        else:
            self.top_pages[:m].copy_(top_pages)
            self.miss_count.zero_()
        common = (self.top_pages, step, warmup_steps, layer, self.n_pages, self.n_layers,
                  self.capacity, self.shared)  # fmt: skip
        outputs = (self.misses_p, self.miss_count, self.miss_hids, self.miss_slots,
                   self.gather_slots, self.layer_misses, self.layer_reqs,
                   self.top_pages.stride(0), self.gather_slots.stride(0))  # fmt: skip
        if self.pooled:
            ks["gpu_layer_clock_bucketed_controller"][(m,)](
                *common, self.floors, self.slot_layer, self.slot_page, self.slot_ts,
                self.hit_stamp, self.free_stack, self.n_free, self.occ, self.pool_used,
                self.page2slot, self.err_flag, *outputs,
                K_HIST=self.k_hist, K_PAD=self.k_pad, BUCKET_SZ=self.bucket_size,
                N_BUCKETS=self.n_buckets,
                num_warps=8 if self.bucket_size >= 1024 else 4,
            )  # fmt: skip
        else:
            ks["gpu_lru_controller"][(m,)](
                *common, self.max_layer_slots, self.floors, self.slot_page, self.slot_pos,
                self.slot_ts, self.hit_stamp, self.layer_slots, self.free_stack, self.n_free,
                self.occ, self.pool_used, self.page2slot, self.err_flag, *outputs,
                K_HIST=self.k_hist, K_PAD=self.k_pad, SCAN_BLK=self.scan_block,
                num_warps=4,
            )  # fmt: skip
