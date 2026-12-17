#!/usr/bin/env python3
"""
nemochonk_oracle.py - Reference math oracle & golden vector generator for
mistralai/NemoChonk-Nano-95B-A7B-Preview (matching Mistral5-NemoChonk-Preview verbatim).

Zero heavy dependencies: uses pure NumPy + Python stdlib (mmap/struct/json).
Writes NCGOLD01 binary files readable directly by engine/src/nemochonk/nc_format.h (NcGoldenFile).

Modes:
  1. Unit golden vectors (synthetic full-dimension inputs, runs in ~2s):
       python3 nemochonk_oracle.py --mode unit --out-dir /work/nemochonk-dev/oracle
  2. Real-weight 16-token 40-block + 3-step MTP golden vector:
       python3 nemochonk_oracle.py --mode real \
           --model-dir /work/models/NemoChonk-Nano-95B-A7B-Preview \
           --out /work/nemochonk-dev/oracle/real_golden.bin
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ============================================================================
# Constants matching nc_format.h
# ============================================================================

NC_GOLDEN_MAGIC = b"NCGOLD01"
NC_ALIGN = 64

NC_DTYPE_F32 = 0
NC_DTYPE_BF16 = 1
NC_DTYPE_F16 = 2
NC_DTYPE_I32 = 3
NC_DTYPE_U8 = 4
NC_DTYPE_Q8_0 = 5
NC_DTYPE_MXFP4 = 6
NC_DTYPE_I64 = 7

NC_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# E2M1 codebook (OCP MXFP4) and Strata kvalues_fp4 = 2 * E2M1
_E2M1_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.int8,
)


# ============================================================================
# Low-level numeric & quantization codecs (exact Strata/ggml & Mistral parity)
# ============================================================================

def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    u32 = x.view(np.uint32)
    # Round-to-nearest-even (matching IEEE / PyTorch bfloat16)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return rounded


def e8m0_to_f32(e: np.ndarray) -> np.ndarray:
    """Standard OCP UE8M0 scale: 2^(e - 127) for e in 1..254, 2^-127 for e=0."""
    e_u32 = e.astype(np.uint32)
    bits = np.where(e_u32 == 0, np.uint32(0x00400000), e_u32 << 23)
    return bits.view(np.float32)


def e8m0_to_f32_half(e: np.ndarray) -> np.ndarray:
    """Exact match to Strata internal.hpp e8m0_to_fp32_half(uint8_t x)."""
    e_u32 = e.astype(np.uint32)
    bits = np.where(e_u32 < 2, np.uint32(0x00200000) << e_u32, (e_u32 - 1) << 23)
    return bits.view(np.float32)


def quantize_q8_0(x_f32: np.ndarray) -> bytes:
    """Quantize FP32 array (last dim % 32 == 0) to Strata/ggml block_q8_0 (34 B / 32)."""
    x = np.ascontiguousarray(x_f32, dtype=np.float32)
    assert x.shape[-1] % 32 == 0
    nb = x.size // 32
    xb = x.reshape(nb, 32)
    amax = np.max(np.abs(xb), axis=1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    qs = np.clip(np.rint(xb * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    nb = int(np.prod(shape)) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = np.ascontiguousarray(arr[:, 0:2]).view(np.float16).reshape(nb, 1).astype(np.float32)
    qs = arr[:, 2:34].view(np.int8).astype(np.float32)
    return (d * qs).reshape(shape)


def dequantize_mxfp4_hf(w_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Exact match to Mistral vLLM mxfp4_utils.py dequantize_mxfp4_e8m0.
    HF/OCP layout: w_u8[..., K//2], byte k holds col 2k in low nibble, col 2k+1 in high nibble.
    """
    assert w_u8.dtype == np.uint8 and scale_u8.dtype == np.uint8
    orig_prefix = w_u8.shape[:-1]
    k_half = w_u8.shape[-1]
    k = k_half * 2
    assert scale_u8.shape == (*orig_prefix, k // 32)
    lo = _E2M1_F32[w_u8 & 0x0F]
    hi = _E2M1_F32[w_u8 >> 4]
    vals = np.empty((*orig_prefix, k), dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    sc = e8m0_to_f32(scale_u8)
    vals = vals.reshape(*orig_prefix, k // 32, 32) * sc[..., None]
    return vals.reshape(*orig_prefix, k)


def repack_mxfp4_hf_to_ggml(w_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Convert HF interleaved MXFP4 (w_u8 [..., K//2], scale_u8 [..., K//32])
    into Strata/ggml block_mxfp4 (17 B per 32 elems, SPLIT_HALF nibble layout):
      block.e = scale_u8
      block.qs[j] = elem[j] | (elem[j+16] << 4)   for j = 0..15.
    Returns contiguous uint8 array of shape (..., K//32, 17).
    """
    assert w_u8.dtype == np.uint8 and scale_u8.dtype == np.uint8
    prefix = w_u8.shape[:-1]
    k_half = w_u8.shape[-1]
    nb_k = k_half // 16
    assert scale_u8.shape == (*prefix, nb_k)

    rb = w_u8.reshape(*prefix, nb_k, 16)
    nib = np.empty((*prefix, nb_k, 32), dtype=np.uint8)
    nib[..., 0::2] = rb & np.uint8(0x0F)
    nib[..., 1::2] = rb >> np.uint8(4)
    qs = nib[..., 0:16] | (nib[..., 16:32] << np.uint8(4))

    out = np.empty((*prefix, nb_k, 17), dtype=np.uint8)
    out[..., 0] = scale_u8
    out[..., 1:17] = qs
    return out


def dequantize_mxfp4_ggml(packed: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Exact match to Strata dequant.cpp dequant_mxfp4."""
    nb = int(np.prod(shape)) // 32
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(nb, 17)
    d = e8m0_to_f32_half(arr[:, 0])[:, None]
    qs = arr[:, 1:17]
    lo = _KVALUES_FP4[qs & 0x0F].astype(np.float32)
    hi = _KVALUES_FP4[qs >> 4].astype(np.float32)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, 0:16] = lo * d
    out[:, 16:32] = hi * d
    return out.reshape(shape)


# ============================================================================
# NCGOLD01 Binary Writer (exact match to NcGoldenHeader / NcGoldenEntry)
# ============================================================================

def _align_up(val: int, align: int = NC_ALIGN) -> int:
    return (val + align - 1) & ~(align - 1)


class GoldenWriter:
    def __init__(self) -> None:
        self.items: List[Tuple[str, int, Tuple[int, ...], bytes]] = []

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.items.append((name, NC_DTYPE_F32, a.shape, a.tobytes()))

    def add_bf16(self, name: str, u16: np.ndarray) -> None:
        a = np.ascontiguousarray(u16, dtype=np.uint16)
        self.items.append((name, NC_DTYPE_BF16, a.shape, a.tobytes()))

    def add_f16(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        self.items.append((name, NC_DTYPE_F16, a.shape, a.tobytes()))

    def add_i32(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.int32)
        self.items.append((name, NC_DTYPE_I32, a.shape, a.tobytes()))

    def add_u8(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        self.items.append((name, NC_DTYPE_U8, a.shape, a.tobytes()))

    def add_q8_0(self, name: str, raw: bytes, logical_shape: Tuple[int, ...]) -> None:
        self.items.append((name, NC_DTYPE_Q8_0, logical_shape, raw))

    def add_mxfp4(self, name: str, raw: bytes, logical_shape: Tuple[int, ...]) -> None:
        self.items.append((name, NC_DTYPE_MXFP4, logical_shape, raw))

    def write(self, path: str | Path) -> int:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.items)
        hdr_size = 32
        entry_size = 128
        data_offset = _align_up(hdr_size + n * entry_size, NC_ALIGN)

        cur = data_offset
        entry_blobs = []
        offsets = []
        for name, dtype, shape, payload in self.items:
            name_b = name.encode("ascii")
            assert len(name_b) < 64, f"Tensor name too long: {name}"
            name_padded = name_b + b"\x00" * (64 - len(name_b))
            ndim = len(shape)
            assert 1 <= ndim <= 4
            sh4 = list(shape) + [0] * (4 - ndim)
            off = _align_up(cur, NC_ALIGN)
            offsets.append(off)
            entry_blobs.append(
                struct.pack(
                    "<64sII4qQQQ",
                    name_padded,
                    dtype,
                    ndim,
                    sh4[0], sh4[1], sh4[2], sh4[3],
                    off,
                    len(payload),
                    0,
                )
            )
            cur = off + len(payload)
        total_bytes = _align_up(cur, NC_ALIGN)
        header = struct.pack("<8sIIQQ", NC_GOLDEN_MAGIC, 1, n, data_offset, total_bytes)

        with open(path, "wb") as f:
            f.write(header)
            for eb in entry_blobs:
                f.write(eb)
            pos = hdr_size + n * entry_size
            for off, (_, _, _, payload) in zip(offsets, self.items):
                if off > pos:
                    f.write(b"\x00" * (off - pos))
                f.write(payload)
                pos = off + len(payload)
            if total_bytes > pos:
                f.write(b"\x00" * (total_bytes - pos))
        return total_bytes


# ============================================================================
# Exact Official Mistral 5 Reference Math Ops
# ============================================================================

def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))).astype(np.float32)


def silu_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x * sigmoid_f32(x)).astype(np.float32)


def softplus_f32(x: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x > threshold, x, np.log1p(np.exp(np.minimum(x, threshold)))).astype(np.float32)


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(var + np.float32(eps)) * weight.astype(np.float32)).astype(np.float32)


def layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    mean = np.mean(xf, axis=-1, keepdims=True)
    diff = xf - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return ((diff / np.sqrt(var + np.float32(eps))) * weight.astype(np.float32) + bias.astype(np.float32)).astype(np.float32)


def clamped_relu2(x: np.ndarray, clamp_scale: float = 16.0) -> np.ndarray:
    """Exact match to mlp.py: relu(scale * tanh(x / scale))^2."""
    xf = x.astype(np.float32)
    clamped = np.float32(clamp_scale) * np.tanh(xf / np.float32(clamp_scale))
    r = np.maximum(np.float32(0.0), clamped)
    return (r * r).astype(np.float32)


def wide_res_write(
    streams: np.ndarray,
    update: np.ndarray,
    write_logit: np.ndarray,
    retention_logit: np.ndarray,
    max_forget: float = 0.1,
) -> np.ndarray:
    """Exact match to wide_residual.py WideResidualConnection.write.
    streams: [T, S, D], update: [T, D], logits: [S].
    """
    w = (np.float32(2.0) * sigmoid_f32(write_logit))[None, :, None]
    r = (np.float32(1.0) - np.float32(max_forget) * sigmoid_f32(-retention_logit))[None, :, None]
    return (streams.astype(np.float32) * r + update.astype(np.float32)[:, None, :] * w).astype(np.float32)


def wide_res_read(streams: np.ndarray, read_logit: np.ndarray) -> np.ndarray:
    """Exact match to wide_residual.py WideResidualReadout.read."""
    factors = sigmoid_f32(read_logit)[None, :, None]
    return np.sum(streams.astype(np.float32) * factors, axis=1).astype(np.float32)


def gdp_causal_conv1d_silu(
    mixed_qkv: np.ndarray,
    conv_weight: np.ndarray,
    conv_state: np.ndarray,
    record_steps: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Exact match to gdp_decode_prep.py _conv (width=4, zero bias, SiLU).
    mixed_qkv: [T, C], conv_weight: [C, 4], conv_state: [C, 3] (pre-conv last 3 inputs).
    """
    T, C = mixed_qkv.shape
    w0 = conv_weight[:, 0].astype(np.float32)
    w1 = conv_weight[:, 1].astype(np.float32)
    w2 = conv_weight[:, 2].astype(np.float32)
    w3 = conv_weight[:, 3].astype(np.float32)

    s0 = conv_state[:, 0].astype(np.float32).copy()
    s1 = conv_state[:, 1].astype(np.float32).copy()
    s2 = conv_state[:, 2].astype(np.float32).copy()

    out = np.empty((T, C), dtype=np.float32)
    steps = np.empty((T, C, 3), dtype=np.float32) if record_steps else None

    for t in range(T):
        xv = mixed_qkv[t].astype(np.float32)
        acc = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3
        out[t] = silu_f32(acc)
        s0, s1, s2 = s1, s2, xv
        if steps is not None:
            steps[t, :, 0] = s0
            steps[t, :, 1] = s1
            steps[t, :, 2] = s2

    final_state = np.stack([s0, s1, s2], axis=-1).astype(np.float32)
    return out, final_state, steps


def gdp_recurrence(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta_logits: np.ndarray,
    A_log: np.ndarray,
    dt_bias: np.ndarray,
    ssm_state: np.ndarray,
    l2_eps: float = 1e-6,
    record_steps: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Exact match to gdp.py + FLA fused_recurrent.py (num_householder = 3).
    q: [T, H, K], k: [T, H, NH, K], v: [T, HV, NH, V]
    decay: [T, HV], beta_logits: [T, HV, NH], A_log: [HV], dt_bias: [HV]
    ssm_state: [HV, V, K] float32.
    """
    T, H, K = q.shape
    _, HV, NH, V = v.shape
    assert H == HV
    scale = np.float32(K ** -0.5)
    S = ssm_state.astype(np.float32).copy()
    out = np.empty((T, HV, V), dtype=np.float32)
    steps = np.empty((T, HV, V, K), dtype=np.float32) if record_steps else None

    a_exp = np.exp(A_log.astype(np.float32))  # [HV]
    g_all = -a_exp[None, :] * softplus_f32(decay.astype(np.float32) + dt_bias.astype(np.float32)[None, :])  # [T, HV]
    beta_all = sigmoid_f32(beta_logits.astype(np.float32))  # [T, HV, NH]

    for t in range(T):
        # Step h=0 applies decay exp(g); steps h=1..NH-1 apply g=0 (exp(0)=1)
        decay_factor = np.exp(g_all[t])[:, None, None]  # [HV, 1, 1]
        S *= decay_factor
        for h in range(NH):
            kh = k[t, :, h, :].astype(np.float32)  # [H, K]
            kh = kh / np.sqrt(np.sum(kh * kh, axis=-1, keepdims=True) + np.float32(l2_eps))
            vh = v[t, :, h, :].astype(np.float32)  # [HV, V]
            bh = beta_all[t, :, h][:, None]  # [HV, 1]
            # v_pred = S @ kh  -> [HV, V]
            v_pred = np.einsum("hvk,hk->hv", S, kh)
            delta = (vh - v_pred) * bh
            S += delta[:, :, None] * kh[:, None, :]
        # Only last Householder step reads S with q
        qt = q[t].astype(np.float32)  # [H, K]
        qt = (qt / np.sqrt(np.sum(qt * qt, axis=-1, keepdims=True) + np.float32(l2_eps))) * scale
        out[t] = np.einsum("hvk,hk->hv", S, qt)
        if steps is not None:
            steps[t] = S

    return out, S, steps


def rms_norm_gated(
    x: np.ndarray,
    gate: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    group_size: int = 64,
) -> np.ndarray:
    """Exact match to gdp.py o_norm: RMSNormGated(group_size=64, norm_before_gate=False, activation='silu').
    out = RMSNorm_per_group(x * silu(gate)) * weight.
    """
    xf = x.astype(np.float32) * silu_f32(gate.astype(np.float32))
    orig_shape = xf.shape
    xg = xf.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    var = np.mean(xg * xg, axis=-1, keepdims=True)
    xn = (xg / np.sqrt(var + np.float32(eps))).reshape(orig_shape)
    return (xn * weight.astype(np.float32)).astype(np.float32)


def dsa_indexer_scores_and_topk(
    q_idx: np.ndarray,
    k_cache: np.ndarray,
    weights_eff: np.ndarray,
    start_pos: int,
    topk: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact match to indexer.py + test_deepgemm_attention.py _ref_fp8_mqa_logits.
    q_idx: [T, 4, 128], k_cache: [S_kv, 128], weights_eff: [T, 4] (= weights_proj * (128^-0.5 * 4^-0.5)).
    Returns (scores [T, S_kv], topk_ids [T, topk] int32 with -1 padding).
    """
    T = q_idx.shape[0]
    S_kv = k_cache.shape[0]
    # raw_dot: [T, 4, S_kv]
    raw_dot = np.einsum("thd,sd->ths", q_idx.astype(np.float32), k_cache.astype(np.float32))
    scores = np.sum(np.maximum(raw_dot, np.float32(0.0)) * weights_eff.astype(np.float32)[:, :, None], axis=1)
    # Causal mask: j <= start_pos + t
    j_idx = np.arange(S_kv, dtype=np.int32)[None, :]
    q_pos = (start_pos + np.arange(T, dtype=np.int32))[:, None]
    scores = np.where(j_idx <= q_pos, scores, np.float32(-np.inf))

    topk_ids = np.full((T, topk), -1, dtype=np.int32)
    for t in range(T):
        n_valid = min(S_kv, start_pos + t + 1)
        if n_valid <= topk:
            topk_ids[t, :n_valid] = np.arange(n_valid, dtype=np.int32)
        else:
            row = scores[t, :n_valid]
            # Deterministic descending score, ascending index on tie
            # Use lexsort on (index, -score) or mergesort on -score
            order = np.argsort(-row, kind="stable")[:topk]
            topk_ids[t, :] = order.astype(np.int32)
    return scores.astype(np.float32), topk_ids


def dsa_sparse_mqa(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    topk_ids: np.ndarray,
    scale: float = 256.0 ** -0.5,
) -> np.ndarray:
    """Exact match to sparse_mqa_triton.py NoPE 16:1 Sparse MQA.
    q: [T, 16, 256], k_cache: [S_kv, 256], v_cache: [S_kv, 256], topk_ids: [T, K_top].
    """
    T, H, D = q.shape
    out = np.zeros((T, H, D), dtype=np.float32)
    kf = k_cache.astype(np.float32)
    vf = v_cache.astype(np.float32)
    for t in range(T):
        ids = topk_ids[t]
        valid = ids >= 0
        sel = ids[valid]
        if sel.size == 0:
            continue
        kt = kf[sel]  # [M, D]
        vt = vf[sel]  # [M, D]
        qt = q[t].astype(np.float32)  # [H, D]
        logits = (qt @ kt.T) * np.float32(scale)  # [H, M]
        m = np.max(logits, axis=-1, keepdims=True)
        p = np.exp(logits - m)
        p = p / np.sum(p, axis=-1, keepdims=True)
        out[t] = p @ vt
    return out


def sigmoid_bias_topk(
    logits: np.ndarray,
    bias: np.ndarray,
    topk: int = 10,
    routed_scale: float = 3.16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact match to moe.py _sigmoid_bias_topk_kernel (bias_space='score').
    logits: [T, E], bias: [E].
    """
    lf = logits.astype(np.float32)
    scores = sigmoid_f32(lf)
    keys = scores + bias.astype(np.float32)[None, :]
    T, E = lf.shape
    topk_ids = np.empty((T, topk), dtype=np.int32)
    topk_w = np.empty((T, topk), dtype=np.float32)
    for t in range(T):
        # Match _sigmoid_bias_topk_kernel tie-break: smaller expert index wins
        order = np.argsort(-keys[t], kind="stable")[:topk]
        topk_ids[t] = order.astype(np.int32)
        w = scores[t, order]
        topk_w[t] = (w / np.sum(w)) * np.float32(routed_scale)
    return topk_w, topk_ids


# ============================================================================
# Mode 1: Synthetic Full-Dimension Unit Golden Vectors (unit_*.bin)
# ============================================================================

def emit_unit_vectors(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261218)

    # ---- 1. unit_wide_res.bin ----
    t0 = time.time()
    T, S, D, H_dense = 4, 3, 3072, 12288
    streams_in = rng.standard_normal((T, S, D)).astype(np.float32) * 0.5
    update = rng.standard_normal((T, D)).astype(np.float32) * 0.3
    extra_update = rng.standard_normal((T, D)).astype(np.float32) * 0.2
    write_logit = np.array([-4.5, -2.0, 0.5], dtype=np.float32)
    retention_logit = np.array([2.5, 4.0, 1.0], dtype=np.float32)
    read_logit = np.array([0.8, -0.3, 1.2], dtype=np.float32)
    read_logit2 = np.array([-0.5, 1.1, 0.2], dtype=np.float32)
    norm_w1 = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    norm_w2 = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    relu2_in = (rng.standard_normal((T, H_dense)) * 8.0).astype(np.float32)

    streams_out = wide_res_write(streams_in, update + extra_update, write_logit, retention_logit, 0.1)
    normed1 = rmsnorm(wide_res_read(streams_out, read_logit), norm_w1, 1e-5)
    normed2 = rmsnorm(wide_res_read(streams_out, read_logit2), norm_w2, 1e-5)
    relu2_out = clamped_relu2(relu2_in, 16.0)

    gw = GoldenWriter()
    gw.add_f32("streams_in", streams_in)
    gw.add_f32("update", update)
    gw.add_f32("extra_update", extra_update)
    gw.add_f32("write_logit", write_logit)
    gw.add_f32("retention_logit", retention_logit)
    gw.add_f32("read_logit", read_logit)
    gw.add_f32("norm_weight", norm_w1)
    gw.add_f32("read_logit2", read_logit2)
    gw.add_f32("norm_weight2", norm_w2)
    gw.add_f32("relu2_in", relu2_in)
    gw.add_f32("streams_out", streams_out)
    gw.add_f32("normed_out1", normed1)
    gw.add_f32("normed_out2", normed2)
    gw.add_f32("relu2_out", relu2_out)
    gw.add_q8_0("normed_out1_q8", quantize_q8_0(normed1), normed1.shape)
    gw.add_q8_0("relu2_out_q8", quantize_q8_0(relu2_out), relu2_out.shape)
    sz = gw.write(out_dir / "unit_wide_res.bin")
    print(f"  wrote unit_wide_res.bin ({sz/1e6:.2f} MB) in {time.time()-t0:.2f}s")

    # ---- 2. unit_q8_mmvq.bin ----
    t0 = time.time()
    N_q8, K_q8, T_q8 = 512, 3072, 16
    w_q8_f32 = (rng.standard_normal((N_q8, K_q8)) * 0.05).astype(np.float32)
    x_f32 = (rng.standard_normal((T_q8, K_q8)) * 0.5).astype(np.float32)
    w_q8_bytes = quantize_q8_0(w_q8_f32)
    x_q8_bytes = quantize_q8_0(x_f32)
    w_q8_deq = dequantize_q8_0(w_q8_bytes, w_q8_f32.shape)
    x_q8_deq = dequantize_q8_0(x_q8_bytes, x_f32.shape)
    y_q8_exact = (x_q8_deq @ w_q8_deq.T).astype(np.float32)
    y_f32_ref = (x_f32 @ w_q8_f32.T).astype(np.float32)

    N_bf16 = 768
    w_bf16_u16 = f32_to_bf16((rng.standard_normal((N_bf16, K_q8)) * 0.05).astype(np.float32))
    x_bf16_in = x_f32[:4].copy()
    y_bf16_ref = (x_bf16_in @ bf16_to_f32(w_bf16_u16).T).astype(np.float32)

    gw = GoldenWriter()
    gw.add_f32("w_q8_f32", w_q8_f32)
    gw.add_q8_0("w_q8", w_q8_bytes, w_q8_f32.shape)
    gw.add_f32("x_f32", x_f32)
    gw.add_q8_0("x_q8", x_q8_bytes, x_f32.shape)
    gw.add_f32("y_q8_exact_deq", y_q8_exact)
    gw.add_f32("y_f32_ref", y_f32_ref)
    gw.add_bf16("w_bf16", w_bf16_u16)
    gw.add_f32("x_bf16_in", x_bf16_in)
    gw.add_f32("y_bf16_ref", y_bf16_ref)
    sz = gw.write(out_dir / "unit_q8_mmvq.bin")
    print(f"  wrote unit_q8_mmvq.bin ({sz/1e6:.2f} MB) in {time.time()-t0:.2f}s")

    # ---- 3. unit_gdp.bin ----
    t0 = time.time()
    H, K, V, NH = 24, 128, 64, 3
    q_dim, k_dim, v_dim, o_dim = H * K, H * NH * K, H * NH * V, H * V
    C = q_dim + k_dim + v_dim  # 16896
    T_pre, T_dec = 16, 4

    conv_w = (rng.standard_normal((C, 4)) * 0.3).astype(np.float32)
    A_log = (rng.uniform(-2.0, 0.5, size=(H,))).astype(np.float32)
    dt_bias = (rng.uniform(-1.5, 1.0, size=(H,))).astype(np.float32)
    o_norm = (1.0 + 0.1 * rng.standard_normal((o_dim,))).astype(np.float32)

    pre_qkv = (rng.standard_normal((T_pre, C)) * 0.4).astype(np.float32)
    pre_decay = (rng.standard_normal((T_pre, H)) * 0.8).astype(np.float32)
    pre_beta = (rng.standard_normal((T_pre, H, NH)) * 1.0).astype(np.float32)
    pre_gate = (rng.standard_normal((T_pre, o_dim)) * 0.6).astype(np.float32)

    dec_qkv = (rng.standard_normal((T_dec, C)) * 0.4).astype(np.float32)
    dec_decay = (rng.standard_normal((T_dec, H)) * 0.8).astype(np.float32)
    dec_beta = (rng.standard_normal((T_dec, H, NH)) * 1.0).astype(np.float32)
    dec_gate = (rng.standard_normal((T_dec, o_dim)) * 0.6).astype(np.float32)

    zero_conv = np.zeros((C, 3), dtype=np.float32)
    zero_ssm = np.zeros((H, V, K), dtype=np.float32)

    pre_conv_out, pre_conv_state, _ = gdp_causal_conv1d_silu(pre_qkv, conv_w, zero_conv, False)
    pq = pre_conv_out[:, :q_dim].reshape(T_pre, H, K)
    pk = pre_conv_out[:, q_dim:q_dim + k_dim].reshape(T_pre, H, NH, K)
    pv = pre_conv_out[:, q_dim + k_dim:].reshape(T_pre, H, NH, V)
    pre_core, pre_ssm_state, _ = gdp_recurrence(
        pq, pk, pv, pre_decay, pre_beta, A_log, dt_bias, zero_ssm, 1e-6, False
    )
    pre_normed = rms_norm_gated(pre_core.reshape(T_pre, o_dim), pre_gate, o_norm, 1e-5, V)

    dec_conv_out, dec_conv_state, dec_conv_steps = gdp_causal_conv1d_silu(
        dec_qkv, conv_w, pre_conv_state, True
    )
    dq = dec_conv_out[:, :q_dim].reshape(T_dec, H, K)
    dk = dec_conv_out[:, q_dim:q_dim + k_dim].reshape(T_dec, H, NH, K)
    dv = dec_conv_out[:, q_dim + k_dim:].reshape(T_dec, H, NH, V)
    dec_core, dec_ssm_state, dec_ssm_steps = gdp_recurrence(
        dq, dk, dv, dec_decay, dec_beta, A_log, dt_bias, pre_ssm_state, 1e-6, True
    )
    dec_normed = rms_norm_gated(dec_core.reshape(T_dec, o_dim), dec_gate, o_norm, 1e-5, V)

    gw = GoldenWriter()
    gw.add_f32("conv_weight", conv_w)
    gw.add_f32("A_log", A_log)
    gw.add_f32("dt_bias", dt_bias)
    gw.add_f32("o_norm", o_norm)
    gw.add_f32("prefill_qkv", pre_qkv)
    gw.add_f32("prefill_decay", pre_decay)
    gw.add_f32("prefill_beta", pre_beta)
    gw.add_f32("prefill_gate", pre_gate)
    gw.add_f32("prefill_conv_qkv", pre_conv_out)
    gw.add_f32("prefill_conv_state", pre_conv_state)
    gw.add_f32("prefill_core_out", pre_core)
    gw.add_f32("prefill_normed_out", pre_normed)
    gw.add_f32("prefill_ssm_state", pre_ssm_state)
    gw.add_f32("decode_qkv", dec_qkv)
    gw.add_f32("decode_decay", dec_decay)
    gw.add_f32("decode_beta", dec_beta)
    gw.add_f32("decode_gate", dec_gate)
    gw.add_f32("decode_conv_qkv", dec_conv_out)
    gw.add_f32("decode_conv_state", dec_conv_state)
    gw.add_f32("decode_conv_state_steps", dec_conv_steps)
    gw.add_f32("decode_core_out", dec_core)
    gw.add_f32("decode_normed_out", dec_normed)
    gw.add_f32("decode_ssm_state", dec_ssm_state)
    gw.add_f32("decode_ssm_state_steps", dec_ssm_steps)
    sz = gw.write(out_dir / "unit_gdp.bin")
    print(f"  wrote unit_gdp.bin ({sz/1e6:.2f} MB) in {time.time()-t0:.2f}s")

    # ---- 4. unit_dsa.bin ----
    t0 = time.time()
    H_mqa, D_mqa = 16, 256
    H_idx, D_idx, TOPK = 4, 128, 2048
    S_kv, T_dec_dsa = 3000, 4
    start_pos = S_kv - T_dec_dsa  # 2996

    x_in = (rng.standard_normal((T_dec_dsa, D)) * 0.5).astype(np.float32)
    q_in_ln_w = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    q_in_ln_b = (0.05 * rng.standard_normal(D)).astype(np.float32)
    wq_b_f32 = (rng.standard_normal((H_idx * D_idx, D)) * 0.04).astype(np.float32)
    wq_b_q8 = quantize_q8_0(wq_b_f32)
    wk_bf16 = f32_to_bf16((rng.standard_normal((D_idx, D)) * 0.04).astype(np.float32))
    wproj_bf16 = f32_to_bf16((rng.standard_normal((H_idx, D)) * 0.05).astype(np.float32))
    k_ln_w = (1.0 + 0.1 * rng.standard_normal(D_idx)).astype(np.float32)
    k_ln_b = (0.05 * rng.standard_normal(D_idx)).astype(np.float32)

    q_in_normed = layernorm(x_in, q_in_ln_w, q_in_ln_b, 1e-6)
    idx_q = (q_in_normed @ wq_b_f32.T).reshape(T_dec_dsa, H_idx, D_idx).astype(np.float32)
    idx_q_q8 = (
        dequantize_q8_0(quantize_q8_0(q_in_normed), q_in_normed.shape)
        @ dequantize_q8_0(wq_b_q8, wq_b_f32.shape).T
    ).reshape(T_dec_dsa, H_idx, D_idx).astype(np.float32)
    idx_k_new = layernorm(x_in @ bf16_to_f32(wk_bf16).T, k_ln_w, k_ln_b, 1e-6)
    w_scale = np.float32((D_idx ** -0.5) * (H_idx ** -0.5))
    idx_weights = ((x_in @ bf16_to_f32(wproj_bf16).T) * w_scale).astype(np.float32)

    idx_k_cache = (rng.standard_normal((S_kv, D_idx)) * 0.5).astype(np.float32)
    idx_k_cache[start_pos:] = idx_k_new

    idx_scores, idx_topk_ids = dsa_indexer_scores_and_topk(
        idx_q, idx_k_cache, idx_weights, start_pos, TOPK
    )

    k_cache_f16 = (rng.standard_normal((S_kv, D_mqa)) * 0.3).astype(np.float16)
    v_cache_f16 = (rng.standard_normal((S_kv, D_mqa)) * 0.3).astype(np.float16)
    q_mqa = (rng.standard_normal((T_dec_dsa, H_mqa, D_mqa)) * 0.3).astype(np.float32)
    mqa_sparse_out = dsa_sparse_mqa(q_mqa, k_cache_f16, v_cache_f16, idx_topk_ids, D_mqa ** -0.5)

    # Short prefill causal attention check (T=16 <= 2048)
    T_sh = 16
    short_q = (rng.standard_normal((T_sh, H_mqa, D_mqa)) * 0.3).astype(np.float32)
    short_k = (rng.standard_normal((T_sh, D_mqa)) * 0.3).astype(np.float16)
    short_v = (rng.standard_normal((T_sh, D_mqa)) * 0.3).astype(np.float16)
    short_ids = np.full((T_sh, T_sh), -1, dtype=np.int32)
    for t in range(T_sh):
        short_ids[t, : t + 1] = np.arange(t + 1, dtype=np.int32)
    short_out = dsa_sparse_mqa(short_q, short_k, short_v, short_ids, D_mqa ** -0.5)

    gw = GoldenWriter()
    gw.add_f32("x_in", x_in)
    gw.add_f32("q_input_norm_w", q_in_ln_w)
    gw.add_f32("q_input_norm_b", q_in_ln_b)
    gw.add_f32("wq_b_f32", wq_b_f32)
    gw.add_q8_0("wq_b_q8", wq_b_q8, wq_b_f32.shape)
    gw.add_bf16("wk_bf16", wk_bf16)
    gw.add_bf16("weights_proj_bf16", wproj_bf16)
    gw.add_f32("k_norm_w", k_ln_w)
    gw.add_f32("k_norm_b", k_ln_b)
    gw.add_f32("idx_q", idx_q)
    gw.add_f32("idx_q_from_q8", idx_q_q8)
    gw.add_f32("idx_k_new", idx_k_new)
    gw.add_f32("idx_weights", idx_weights)
    gw.add_f32("idx_k_cache", idx_k_cache)
    gw.add_f32("idx_scores", idx_scores)
    gw.add_i32("idx_topk_ids", idx_topk_ids)
    gw.add_f16("k_cache_f16", k_cache_f16)
    gw.add_f16("v_cache_f16", v_cache_f16)
    gw.add_f32("q_mqa", q_mqa)
    gw.add_f32("mqa_sparse_out", mqa_sparse_out)
    gw.add_f32("short_q", short_q)
    gw.add_f16("short_k", short_k)
    gw.add_f16("short_v", short_v)
    gw.add_f32("short_out", short_out)
    sz = gw.write(out_dir / "unit_dsa.bin")
    print(f"  wrote unit_dsa.bin ({sz/1e6:.2f} MB) in {time.time()-t0:.2f}s")

    # ---- 5. unit_moe.bin ----
    t0 = time.time()
    E_tot, E_sub, K_top = 512, 16, 10
    L_dim, H_exp = 768, 4096
    T_moe = 4

    shortcut_in = (rng.standard_normal((T_moe, D)) * 0.5).astype(np.float32)
    gate_bf16 = f32_to_bf16((rng.standard_normal((E_tot, D)) * 0.04).astype(np.float32))
    # Bias experts 0..15 strongly upward so all 4 tokens route strictly inside 0..15
    router_biases = np.full((E_tot,), -5.0, dtype=np.float32)
    router_biases[:E_sub] = rng.uniform(0.0, 0.4, size=(E_sub,)).astype(np.float32)

    down_proj_bf16 = f32_to_bf16((rng.standard_normal((L_dim, D)) * 0.04).astype(np.float32))
    latent_norm = (1.0 + 0.1 * rng.standard_normal(L_dim)).astype(np.float32)
    up_proj_bf16 = f32_to_bf16((rng.standard_normal((D, L_dim)) * 0.04).astype(np.float32))

    router_logits = (shortcut_in @ bf16_to_f32(gate_bf16).T).astype(np.float32)
    topk_weights, topk_ids = sigmoid_bias_topk(router_logits, router_biases, K_top, 3.16)
    assert np.all(topk_ids < E_sub), f"Expected all selected experts < {E_sub}, got {topk_ids.max()}"

    latent_in = (shortcut_in @ bf16_to_f32(down_proj_bf16).T).astype(np.float32)
    latent_in_q8_bytes = quantize_q8_0(latent_in)
    latent_in_q8_deq = dequantize_q8_0(latent_in_q8_bytes, latent_in.shape)

    # Synthesize 16 MXFP4 experts in HF interleaved layout, then repack to GGML split-half
    w1_hf_u8 = rng.integers(0, 256, size=(E_sub, H_exp, L_dim // 2), dtype=np.uint8)
    w1_hf_sc = rng.integers(120, 127, size=(E_sub, H_exp, L_dim // 32), dtype=np.uint8)
    w2_hf_u8 = rng.integers(0, 256, size=(E_sub, L_dim, H_exp // 2), dtype=np.uint8)
    w2_hf_sc = rng.integers(120, 127, size=(E_sub, L_dim, H_exp // 32), dtype=np.uint8)

    w1_ggml = repack_mxfp4_hf_to_ggml(w1_hf_u8, w1_hf_sc)  # [16, 4096, 24, 17]
    w2_ggml = repack_mxfp4_hf_to_ggml(w2_hf_u8, w2_hf_sc)  # [16, 768, 128, 17]

    # BIT-EXACT SELF-CHECK: HF interleaved dequant == Strata GGML split-half dequant
    e0_w1_hf_deq = dequantize_mxfp4_hf(w1_hf_u8[0], w1_hf_sc[0])
    e0_w1_ggml_deq = dequantize_mxfp4_ggml(w1_ggml[0].tobytes(), (H_exp, L_dim))
    max_diff = float(np.max(np.abs(e0_w1_hf_deq - e0_w1_ggml_deq)))
    assert max_diff == 0.0, f"MXFP4 nibble repack mismatch! max_diff={max_diff}"

    e0_w1_out_f32 = (latent_in @ e0_w1_hf_deq.T).astype(np.float32)
    e0_w1_out_q8 = (latent_in_q8_deq @ e0_w1_ggml_deq.T).astype(np.float32)

    routed_latent_f32 = np.zeros((T_moe, L_dim), dtype=np.float32)
    routed_latent_q8 = np.zeros((T_moe, L_dim), dtype=np.float32)
    for e in range(E_sub):
        toks, slots = np.where(topk_ids == e)
        if toks.size == 0:
            continue
        w1_deq = dequantize_mxfp4_ggml(w1_ggml[e].tobytes(), (H_exp, L_dim))
        w2_deq = dequantize_mxfp4_ggml(w2_ggml[e].tobytes(), (L_dim, H_exp))

        # FP32 activation path
        h1_f = clamped_relu2(latent_in[toks] @ w1_deq.T, 16.0)
        y_f = h1_f @ w2_deq.T

        # Exact Q8_0 activation path (matching CPU AVX2 dot_mxfp4_q8_0 & GPU sdot4 MXFP4)
        h1_q = clamped_relu2(latent_in_q8_deq[toks] @ w1_deq.T, 16.0)
        h1_q_deq = dequantize_q8_0(quantize_q8_0(h1_q), h1_q.shape)
        y_q = h1_q_deq @ w2_deq.T

        for idx_i, (t_i, s_i) in enumerate(zip(toks, slots)):
            w_s = topk_weights[t_i, s_i]
            routed_latent_f32[t_i] += w_s * y_f[idx_i]
            routed_latent_q8[t_i] += w_s * y_q[idx_i]

    routed_out_f32 = (rmsnorm(routed_latent_f32, latent_norm, 1e-5) @ bf16_to_f32(up_proj_bf16).T).astype(np.float32)
    routed_out_q8 = (rmsnorm(routed_latent_q8, latent_norm, 1e-5) @ bf16_to_f32(up_proj_bf16).T).astype(np.float32)

    gw = GoldenWriter()
    gw.add_f32("shortcut_in", shortcut_in)
    gw.add_bf16("gate_bf16", gate_bf16)
    gw.add_f32("router_biases", router_biases)
    gw.add_bf16("down_proj_bf16", down_proj_bf16)
    gw.add_f32("latent_norm", latent_norm)
    gw.add_bf16("up_proj_bf16", up_proj_bf16)
    gw.add_mxfp4("experts_w1_mxfp4", w1_ggml.tobytes(), (E_sub, H_exp, L_dim))
    gw.add_mxfp4("experts_w2_mxfp4", w2_ggml.tobytes(), (E_sub, L_dim, H_exp))
    gw.add_u8("e0_w1_raw_hf", w1_hf_u8[0])
    gw.add_u8("e0_w1_scale_hf", w1_hf_sc[0])
    gw.add_f32("router_logits", router_logits)
    gw.add_i32("topk_ids", topk_ids)
    gw.add_f32("topk_weights", topk_weights)
    gw.add_f32("latent_in", latent_in)
    gw.add_q8_0("latent_in_q8", latent_in_q8_bytes, latent_in.shape)
    gw.add_f32("e0_w1_out_f32", e0_w1_out_f32)
    gw.add_f32("e0_w1_out_q8", e0_w1_out_q8)
    gw.add_f32("routed_latent_f32", routed_latent_f32)
    gw.add_f32("routed_latent_q8", routed_latent_q8)
    gw.add_f32("routed_out_f32", routed_out_f32)
    gw.add_f32("routed_out_q8", routed_out_q8)
    sz = gw.write(out_dir / "unit_moe.bin")
    print(f"  wrote unit_moe.bin ({sz/1e6:.2f} MB) in {time.time()-t0:.2f}s [MXFP4 repack bit-exact diff=0.0]")


# ============================================================================
# Zero-Dependency Safetensors Reader (mmap, streaming)
# ============================================================================

class SafetensorsStore:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        with open(model_dir / "consolidated.safetensors.index.json", "r") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._files: Dict[str, object] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        self._headers: Dict[str, dict] = {}
        self._data_starts: Dict[str, int] = {}

    def _open_shard(self, shard_name: str) -> None:
        if shard_name in self._mmaps:
            return
        fp = open(self.model_dir / shard_name, "rb")
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len))
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._files[shard_name] = fp
        self._mmaps[shard_name] = mm
        self._headers[shard_name] = hdr
        self._data_starts[shard_name] = 8 + hdr_len

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for fp in self._files.values():
            fp.close()
        self._mmaps.clear()
        self._files.clear()

    def get_raw(self, name: str) -> Tuple[memoryview, str, Tuple[int, ...]]:
        shard = self.weight_map[name]
        self._open_shard(shard)
        meta = self._headers[shard][name]
        s0, s1 = meta["data_offsets"]
        base = self._data_starts[shard]
        mv = memoryview(self._mmaps[shard])[base + s0 : base + s1]
        return mv, meta["dtype"], tuple(meta["shape"])

    def get_f32(self, name: str) -> np.ndarray:
        mv, dt, shape = self.get_raw(name)
        try:
            if dt == "F32":
                return np.frombuffer(mv, dtype=np.float32).reshape(shape).copy()
            if dt == "BF16":
                u16 = np.frombuffer(mv, dtype=np.uint16).reshape(shape)
                res = bf16_to_f32(u16)
                del u16
                return res
            if dt == "F16":
                return np.frombuffer(mv, dtype=np.float16).reshape(shape).astype(np.float32)
            raise ValueError(f"Unsupported dtype {dt} for {name}")
        finally:
            mv.release()

    def get_u8(self, name: str) -> np.ndarray:
        mv, dt, shape = self.get_raw(name)
        try:
            assert dt == "U8", f"Expected U8 for {name}, got {dt}"
            return np.frombuffer(mv, dtype=np.uint8).reshape(shape).copy()
        finally:
            mv.release()

    def get_embed_rows_f32(self, token_ids: np.ndarray) -> np.ndarray:
        mv, dt, shape = self.get_raw("tok_embeddings.weight")
        try:
            assert dt == "BF16"
            dim = shape[1]
            out = np.empty((len(token_ids), dim), dtype=np.float32)
            for i, tid in enumerate(token_ids):
                off = int(tid) * dim * 2
                u16 = np.frombuffer(mv[off : off + dim * 2], dtype=np.uint16)
                out[i] = bf16_to_f32(u16)
                del u16
            return out
        finally:
            mv.release()


def parse_block_specs(pattern: str = NC_HYBRID_PATTERN) -> List[dict]:
    specs: List[dict] = []
    gdp_i = dsa_i = dense_i = moe_i = 0
    for s, ch in enumerate(pattern):
        if ch in ("M", "*"):
            specs.append(
                {
                    "block_idx": len(specs),
                    "mixer": "gdp" if ch == "M" else "dsa",
                    "ffn": "none",
                    "mixer_sub": s,
                    "ffn_sub": -1,
                    "gdp_idx": gdp_i if ch == "M" else -1,
                    "dsa_idx": dsa_i if ch == "*" else -1,
                    "dense_idx": -1,
                    "moe_idx": -1,
                }
            )
            if ch == "M":
                gdp_i += 1
            else:
                dsa_i += 1
        elif ch == "-":
            specs[-1]["ffn"] = "dense"
            specs[-1]["ffn_sub"] = s
            specs[-1]["dense_idx"] = dense_i
            dense_i += 1
        elif ch == "E":
            specs[-1]["ffn"] = "moe"
            specs[-1]["ffn_sub"] = specs[-1]["mixer_sub"]
            specs[-1]["moe_idx"] = moe_i
            moe_i += 1
        else:
            raise ValueError(f"Unknown pattern symbol {ch!r}")
    return specs


# ============================================================================
# Mode 2: Real-Weight 16-Token 40-Block + 3-Step MTP Golden Vector
# ============================================================================

def run_real_oracle(model_dir: Path, out_path: Path, prompt_ids: List[int]) -> None:
    t_start = time.time()
    store = SafetensorsStore(model_dir)
    specs = parse_block_specs(NC_HYBRID_PATTERN)
    T = len(prompt_ids)
    D = 3072
    ids_arr = np.array(prompt_ids, dtype=np.int32)
    print(f"[oracle-real] Running 40-block + 3-step MTP exact reference on {T} tokens: {prompt_ids}")

    # Initial wide residual streams: repeat embedding across 3 streams in FP32
    emb = store.get_embed_rows_f32(ids_arr)  # [T, 3072]
    R = np.repeat(emb[:, None, :], 3, axis=1).astype(np.float32)  # [T, 3, 3072]
    block_streams = np.empty((len(specs), T, 3, D), dtype=np.float32)

    for b in specs:
        bt0 = time.time()
        bidx = b["block_idx"]
        ms = b["mixer_sub"]
        fs = b["ffn_sub"]
        p_m = f"layers.{ms}"

        # Shortcut MoE reads R BEFORE mixer write!
        shortcut = None
        if b["ffn"] == "moe":
            sc_read = store.get_f32(f"{p_m}.shortcut_moe_reader.read_logit")
            sc_norm = store.get_f32(f"{p_m}.shortcut_moe_pre_norm.weight")
            shortcut = rmsnorm(wide_res_read(R, sc_read), sc_norm, 1e-5)

        # Mixer input read + norm
        att_read = store.get_f32(f"{p_m}.attention_connection.reader.read_logit")
        att_write = store.get_f32(f"{p_m}.attention_connection.writer.write_logit")
        att_ret = store.get_f32(f"{p_m}.attention_connection.writer.discount.retention_logit")
        att_norm = store.get_f32(f"{p_m}.attention_norm.weight")
        x_m = rmsnorm(wide_res_read(R, att_read), att_norm, 1e-5)

        if b["mixer"] == "gdp":
            wq = store.get_f32(f"{p_m}.attention.wq.weight")
            wk = store.get_f32(f"{p_m}.attention.wk.weight")
            wv = store.get_f32(f"{p_m}.attention.wv.weight")
            wo_gate = store.get_f32(f"{p_m}.attention.wo_gate.weight")
            w_decay = store.get_f32(f"{p_m}.attention.w_decay.weight")
            w_beta = store.get_f32(f"{p_m}.attention.w_beta.weight")
            q_conv = store.get_f32(f"{p_m}.attention.q_conv1d.weight")
            k_conv = store.get_f32(f"{p_m}.attention.k_conv1d.weight")
            v_conv = store.get_f32(f"{p_m}.attention.v_conv1d.weight")
            A_log = store.get_f32(f"{p_m}.attention.decay.A_log")
            dt_bias = store.get_f32(f"{p_m}.attention.decay.dt_bias")
            o_norm = store.get_f32(f"{p_m}.attention.o_norm.weight")
            wo = store.get_f32(f"{p_m}.attention.wo.weight")

            mixed_qkv = np.concatenate([x_m @ wq.T, x_m @ wk.T, x_m @ wv.T], axis=-1)
            conv_w = np.concatenate([q_conv, k_conv, v_conv], axis=0)
            conv_out, _, _ = gdp_causal_conv1d_silu(
                mixed_qkv, conv_w, np.zeros((16896, 3), dtype=np.float32), False
            )
            q_g = conv_out[:, :3072].reshape(T, 24, 128)
            k_g = conv_out[:, 3072:12288].reshape(T, 24, 3, 128)
            v_g = conv_out[:, 12288:].reshape(T, 24, 3, 64)
            decay_g = x_m @ w_decay.T
            beta_g = (x_m @ w_beta.T).reshape(T, 24, 3)
            core_out, _, _ = gdp_recurrence(
                q_g, k_g, v_g, decay_g, beta_g, A_log, dt_bias,
                np.zeros((24, 64, 128), dtype=np.float32), 1e-6, False,
            )
            gate_g = x_m @ wo_gate.T
            normed_g = rms_norm_gated(core_out.reshape(T, 1536), gate_g, o_norm, 1e-5, 64)
            mixer_out = (normed_g @ wo.T).astype(np.float32)
            del wq, wk, wv, wo_gate, w_decay, w_beta, wo
        else:
            # NoPE DSA Sparse MQA
            wq = store.get_f32(f"{p_m}.attention.wq.weight")
            wk = store.get_f32(f"{p_m}.attention.wk.weight")
            wv = store.get_f32(f"{p_m}.attention.wv.weight")
            wo = store.get_f32(f"{p_m}.attention.wo.weight")

            q_in_ln_w = store.get_f32(f"{p_m}.attention.indexer.q_input_norm.weight")
            q_in_ln_b = store.get_f32(f"{p_m}.attention.indexer.q_input_norm.bias")
            wq_b = store.get_f32(f"{p_m}.attention.indexer.wq_b.weight")
            wk_idx = store.get_f32(f"{p_m}.attention.indexer.wk.weight")
            wproj = store.get_f32(f"{p_m}.attention.indexer.weights_proj.weight")
            k_ln_w = store.get_f32(f"{p_m}.attention.indexer.k_norm.weight")
            k_ln_b = store.get_f32(f"{p_m}.attention.indexer.k_norm.bias")

            q_idx = (layernorm(x_m, q_in_ln_w, q_in_ln_b, 1e-6) @ wq_b.T).reshape(T, 4, 128)
            k_idx = layernorm(x_m @ wk_idx.T, k_ln_w, k_ln_b, 1e-6)
            w_idx = (x_m @ wproj.T) * np.float32((128.0 ** -0.5) * (4.0 ** -0.5))
            _, topk_ids = dsa_indexer_scores_and_topk(q_idx, k_idx, w_idx, 0, 2048)

            q_a = (x_m @ wq.T).reshape(T, 16, 256)
            k_a = (x_m @ wk.T)
            v_a = (x_m @ wv.T)
            attn_out = dsa_sparse_mqa(q_a, k_a, v_a, topk_ids, 256.0 ** -0.5).reshape(T, 4096)
            mixer_out = (attn_out @ wo.T).astype(np.float32)
            del wq, wk, wv, wo, wq_b, wk_idx, wproj

        # Write mixer output into wide residual
        R = wide_res_write(R, mixer_out, att_write, att_ret, 0.1)

        # FFN / MoE sublayer
        if b["ffn"] != "none":
            p_f = f"layers.{fs}"
            f_read = store.get_f32(f"{p_f}.ffn_connection.reader.read_logit")
            f_write = store.get_f32(f"{p_f}.ffn_connection.writer.write_logit")
            f_ret = store.get_f32(f"{p_f}.ffn_connection.writer.discount.retention_logit")
            f_norm = store.get_f32(f"{p_f}.ffn_norm.weight")
            x_f = rmsnorm(wide_res_read(R, f_read), f_norm, 1e-5)

            if b["ffn"] == "dense":
                w1 = store.get_f32(f"{p_f}.ffn.ffn.w1.weight")
                w2 = store.get_f32(f"{p_f}.ffn.ffn.w2.weight")
                ffn_out = (clamped_relu2(x_f @ w1.T, 16.0) @ w2.T).astype(np.float32)
                del w1, w2
            else:
                assert shortcut is not None
                gate_w = store.get_f32(f"{p_f}.gate.weight")
                r_bias = store.get_f32(f"{p_f}.router_biases")
                down_w = store.get_f32(f"{p_f}.routed_expert_down_proj.weight")
                l_norm = store.get_f32(f"{p_f}.routed_expert_norm.weight")
                up_w = store.get_f32(f"{p_f}.routed_expert_up_proj.weight")
                sw1 = store.get_f32(f"{p_f}.shared_experts.w1.weight")
                sw2 = store.get_f32(f"{p_f}.shared_experts.w2.weight")

                r_logits = shortcut @ gate_w.T
                topk_w, topk_e = sigmoid_bias_topk(r_logits, r_bias, 10, 3.16)
                latent_in = shortcut @ down_w.T  # [T, 768]

                routed_latent = np.zeros((T, 768), dtype=np.float32)
                unique_e = np.unique(topk_e)
                for e in unique_e:
                    toks, slots = np.where(topk_e == e)
                    ew1 = dequantize_mxfp4_hf(
                        store.get_u8(f"{p_f}.experts.{e}.w1.weight"),
                        store.get_u8(f"{p_f}.experts.{e}.w1.weight_scale"),
                    )
                    ew2 = dequantize_mxfp4_hf(
                        store.get_u8(f"{p_f}.experts.{e}.w2.weight"),
                        store.get_u8(f"{p_f}.experts.{e}.w2.weight_scale"),
                    )
                    yh = clamped_relu2(latent_in[toks] @ ew1.T, 16.0) @ ew2.T
                    for idx_i, (t_i, s_i) in enumerate(zip(toks, slots)):
                        routed_latent[t_i] += topk_w[t_i, s_i] * yh[idx_i]

                routed_out = rmsnorm(routed_latent, l_norm, 1e-5) @ up_w.T
                shared_out = clamped_relu2(x_f @ sw1.T, 16.0) @ sw2.T
                ffn_out = (routed_out + shared_out).astype(np.float32)
                del gate_w, down_w, up_w, sw1, sw2

            R = wide_res_write(R, ffn_out, f_write, f_ret, 0.1)

        block_streams[bidx] = R
        if bidx % 5 == 0 or bidx == len(specs) - 1:
            print(
                f"  block {bidx:02d} ({b['mixer']}/{b['ffn']}) done in {time.time()-bt0:.2f}s "
                f"| R_rms={float(np.sqrt(np.mean(R**2))):.4f}"
            )

    # Final readout + norm + lm_head
    ro_logit = store.get_f32("wide_residual_readout.read_logit")
    final_norm_w = store.get_f32("norm.weight")
    final_hidden = rmsnorm(wide_res_read(R, ro_logit), final_norm_w, 1e-5)  # [T, 3072]

    print("[oracle-real] Computing trunk lm_head logits...")
    out_w = store.get_f32("output.weight")  # [262144, 3072]
    all_logits = final_hidden @ out_w.T  # [T, 262144]
    trunk_logits_last = all_logits[-1].astype(np.float32)

    trunk_top16_ids = np.empty((T, 16), dtype=np.int32)
    trunk_top16_vals = np.empty((T, 16), dtype=np.float32)
    for t in range(T):
        row = all_logits[t]
        idx16 = np.argpartition(-row, 16)[:16]
        idx16 = idx16[np.argsort(-row[idx16], kind="stable")]
        trunk_top16_ids[t] = idx16.astype(np.int32)
        trunk_top16_vals[t] = row[idx16].astype(np.float32)
    next_tok0 = int(trunk_top16_ids[-1, 0])
    print(f"  trunk greedy next token: {next_tok0} (logit={trunk_top16_vals[-1, 0]:.4f})")

    # ---- Built-in Sequential MTP (mtp_layers.0, depth=3) ----
    # Exact MistralLarge5MTP alignment (matches vLLM EAGLE/MTP sequential drafter):
    #   Prefill MTP KV/indexer cache on positions 0..(T-2) using (prompt_ids[1..T-1], final_hidden[0..T-2]),
    #   then autoregressive draft steps d=0,1,2 at positions (T-1), T, (T+1):
    #     d=0: input=(next_tok0, final_hidden[T-1]) -> h_mtp_0 -> logits_0 -> draft_tok_0
    #     d=1: input=(draft_tok_0, h_mtp_0)         -> h_mtp_1 -> logits_1 -> draft_tok_1
    #     d=2: input=(draft_tok_1, h_mtp_1)         -> h_mtp_2 -> logits_2 -> draft_tok_2
    print("[oracle-real] Running 3-step sequential MTP (mtp_layers.0)...")
    mtp_norm_e = store.get_f32("mtp_norm_e.weight")
    mtp_norm_h = store.get_f32("mtp_norm_h.weight")
    mtp_norm = store.get_f32("mtp_norm.weight")
    mtp_linear = store.get_f32("mtp_linear.weight")  # [3072, 6144]

    mp = "mtp_layers.0"
    m_att_norm = store.get_f32(f"{mp}.attention_norm.weight")
    m_wq = store.get_f32(f"{mp}.attention.wq.weight")
    m_wk = store.get_f32(f"{mp}.attention.wk.weight")
    m_wv = store.get_f32(f"{mp}.attention.wv.weight")
    m_wo = store.get_f32(f"{mp}.attention.wo.weight")
    m_qin_w = store.get_f32(f"{mp}.attention.indexer.q_input_norm.weight")
    m_qin_b = store.get_f32(f"{mp}.attention.indexer.q_input_norm.bias")
    m_wqb = store.get_f32(f"{mp}.attention.indexer.wq_b.weight")
    m_wki = store.get_f32(f"{mp}.attention.indexer.wk.weight")
    m_wpr = store.get_f32(f"{mp}.attention.indexer.weights_proj.weight")
    m_kn_w = store.get_f32(f"{mp}.attention.indexer.k_norm.weight")
    m_kn_b = store.get_f32(f"{mp}.attention.indexer.k_norm.bias")
    m_ffn_norm = store.get_f32(f"{mp}.ffn_norm.weight")
    m_sc_norm = store.get_f32(f"{mp}.shortcut_moe_pre_norm.weight")
    m_gate = store.get_f32(f"{mp}.gate.weight")
    m_rbias = store.get_f32(f"{mp}.router_biases")
    m_down = store.get_f32(f"{mp}.routed_expert_down_proj.weight")
    m_lnorm = store.get_f32(f"{mp}.routed_expert_norm.weight")
    m_up = store.get_f32(f"{mp}.routed_expert_up_proj.weight")
    m_sw1 = store.get_f32(f"{mp}.shared_experts.w1.weight")
    m_sw2 = store.get_f32(f"{mp}.shared_experts.w2.weight")

    mtp_k_cache = np.zeros((T + 4, 256), dtype=np.float32)
    mtp_v_cache = np.zeros((T + 4, 256), dtype=np.float32)
    mtp_idx_k_cache = np.zeros((T + 4, 128), dtype=np.float32)

    def run_mtp_forward(tok_ids_step: np.ndarray, h_in: np.ndarray, start_pos: int) -> np.ndarray:
        n_t = len(tok_ids_step)
        e_in = rmsnorm(store.get_embed_rows_f32(tok_ids_step), mtp_norm_e, 1e-5)
        h_n = rmsnorm(h_in, mtp_norm_h, 1e-5)
        x = np.concatenate([e_in, h_n], axis=-1) @ mtp_linear.T  # [n_t, 3072]

        residual = x
        normed_attn = rmsnorm(x, m_att_norm, 1e-5)
        shortcut_in = residual

        q_idx = (layernorm(normed_attn, m_qin_w, m_qin_b, 1e-6) @ m_wqb.T).reshape(n_t, 4, 128)
        k_idx = layernorm(normed_attn @ m_wki.T, m_kn_w, m_kn_b, 1e-6)
        w_idx = (normed_attn @ m_wpr.T) * np.float32((128.0 ** -0.5) * (4.0 ** -0.5))
        mtp_idx_k_cache[start_pos : start_pos + n_t] = k_idx
        _, tk_ids = dsa_indexer_scores_and_topk(
            q_idx, mtp_idx_k_cache[: start_pos + n_t], w_idx, start_pos, 2048
        )

        q_a = (normed_attn @ m_wq.T).reshape(n_t, 16, 256)
        k_a = normed_attn @ m_wk.T
        v_a = normed_attn @ m_wv.T
        mtp_k_cache[start_pos : start_pos + n_t] = k_a
        mtp_v_cache[start_pos : start_pos + n_t] = v_a
        attn_out = dsa_sparse_mqa(
            q_a, mtp_k_cache[: start_pos + n_t], mtp_v_cache[: start_pos + n_t], tk_ids, 256.0 ** -0.5
        ).reshape(n_t, 4096) @ m_wo.T

        residual = residual + attn_out
        normed_ffn = rmsnorm(residual, m_ffn_norm, 1e-5)
        routed_in = rmsnorm(shortcut_in, m_sc_norm, 1e-5)

        r_logits = routed_in @ m_gate.T
        tk_w, tk_e = sigmoid_bias_topk(r_logits, m_rbias, 10, 3.16)
        lat_in = routed_in @ m_down.T
        routed_lat = np.zeros((n_t, 768), dtype=np.float32)
        for e in np.unique(tk_e):
            toks, slots = np.where(tk_e == e)
            ew1 = dequantize_mxfp4_hf(
                store.get_u8(f"{mp}.experts.{e}.w1.weight"),
                store.get_u8(f"{mp}.experts.{e}.w1.weight_scale"),
            )
            ew2 = dequantize_mxfp4_hf(
                store.get_u8(f"{mp}.experts.{e}.w2.weight"),
                store.get_u8(f"{mp}.experts.{e}.w2.weight_scale"),
            )
            yh = clamped_relu2(lat_in[toks] @ ew1.T, 16.0) @ ew2.T
            for idx_i, (t_i, s_i) in enumerate(zip(toks, slots)):
                routed_lat[t_i] += tk_w[t_i, s_i] * yh[idx_i]
        routed_out = rmsnorm(routed_lat, m_lnorm, 1e-5) @ m_up.T
        shared_out = clamped_relu2(normed_ffn @ m_sw1.T, 16.0) @ m_sw2.T
        residual = residual + routed_out + shared_out
        return rmsnorm(residual, mtp_norm, 1e-5)

    # 1) MTP prompt prefill for positions 0..(T-2)
    if T > 1:
        _ = run_mtp_forward(ids_arr[1:], final_hidden[:-1], start_pos=0)

    # 2) 3 autoregressive MTP draft steps
    mtp_in_tokens = np.empty((3,), dtype=np.int32)
    mtp_draft_tokens = np.empty((3,), dtype=np.int32)
    mtp_hidden_steps = np.empty((3, D), dtype=np.float32)
    mtp_logits_steps = np.empty((3, 262144), dtype=np.float32)
    mtp_top16_ids = np.empty((3, 16), dtype=np.int32)
    mtp_top16_vals = np.empty((3, 16), dtype=np.float32)

    cur_tok = next_tok0
    cur_h = final_hidden[-1:]  # [1, 3072]
    for step in range(3):
        mtp_in_tokens[step] = cur_tok
        h_out = run_mtp_forward(np.array([cur_tok], dtype=np.int32), cur_h, start_pos=(T - 1) + step)
        mtp_hidden_steps[step] = h_out[0]
        lg = (h_out @ out_w.T)[0].astype(np.float32)
        mtp_logits_steps[step] = lg
        idx16 = np.argpartition(-lg, 16)[:16]
        idx16 = idx16[np.argsort(-lg[idx16], kind="stable")]
        mtp_top16_ids[step] = idx16.astype(np.int32)
        mtp_top16_vals[step] = lg[idx16].astype(np.float32)
        cur_tok = int(idx16[0])
        mtp_draft_tokens[step] = cur_tok
        cur_h = h_out
        print(f"  MTP step {step}: in_tok={mtp_in_tokens[step]} -> draft_tok={cur_tok} (logit={mtp_top16_vals[step, 0]:.4f})")

    store.close()

    gw = GoldenWriter()
    gw.add_i32("prompt_ids", ids_arr)
    gw.add_f32("block_streams", block_streams)
    gw.add_f32("final_hidden", final_hidden)
    gw.add_f32("trunk_logits_last", trunk_logits_last)
    gw.add_i32("trunk_top16_ids", trunk_top16_ids)
    gw.add_f32("trunk_top16_vals", trunk_top16_vals)
    gw.add_i32("mtp_input_tokens", mtp_in_tokens)
    gw.add_i32("mtp_draft_tokens", mtp_draft_tokens)
    gw.add_f32("mtp_hidden_steps", mtp_hidden_steps)
    gw.add_f32("mtp_logits_steps", mtp_logits_steps)
    gw.add_i32("mtp_top16_ids", mtp_top16_ids)
    gw.add_f32("mtp_top16_vals", mtp_top16_vals)
    sz = gw.write(out_path)
    print(f"[oracle-real] Wrote {out_path} ({sz/1e6:.2f} MB) in {time.time()-t_start:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B Reference Oracle")
    ap.add_argument("--mode", choices=["unit", "real"], required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/work/nemochonk-dev/oracle"))
    ap.add_argument("--model-dir", type=Path, default=Path("/work/models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--out", type=Path, default=Path("/work/nemochonk-dev/oracle/real_golden.bin"))
    ap.add_argument(
        "--tokens",
        type=str,
        default="1,2599,9056,1398,10188,1460,13125,1046,1700,19553,1044,9846,1263,2663,1376,9953",
        help="Comma-separated 16 token IDs for --mode real (default: real Tekken v15 prompt)",
    )
    args = ap.parse_args()

    if args.mode == "unit":
        emit_unit_vectors(args.out_dir)
    else:
        toks = [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
        run_real_oracle(args.model_dir, args.out, toks)


if __name__ == "__main__":
    main()
