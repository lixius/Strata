#!/usr/bin/env python3
"""
nemochonk_pack.py - Fast multi-process binary packer for
mistralai/NemoChonk-Nano-95B-A7B-Preview -> Strata standalone MI50 (gfx906) pack.

Produces in --out-dir (default /work/Strata-data/packs/nemochonk-nano-95b):
  - trunk.bin     (~6.10 GiB: ~4.60 GiB contiguous GPU region + 1.50 GiB host tok_embeddings)
  - experts.bin   (44.625 GiB: 28 x 512 MXFP4 routed experts in GGML split-half block_mxfp4)
  - mtp.bin       (~1.68 GiB: mtp_layers.0 trunk/DSA/MoE-trunk + 512 MXFP4 experts)
  - manifest.json (human-readable metadata + tensor inventory + self-check stats)
  - tekken.json   (symlink to source checkpoint)
  - params.json   (symlink to source checkpoint)

Binary layout matches Strata/engine/src/nemochonk/nc_format.h verbatim.
Zero heavy dependencies: pure NumPy + Python stdlib.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ============================================================================
# Constants matching engine/src/nemochonk/nc_format.h
# ============================================================================

NC_PACK_VERSION = 1
NC_ALIGN = 64
NC_PAGE_ALIGN = 4096

NC_TRUNK_MAGIC = b"NCTRUNK1"
NC_EXPERTS_MAGIC = b"NCEXPRT1"
NC_MTP_MAGIC = b"NCMTP001"

NC_DTYPE_F32 = 0
NC_DTYPE_BF16 = 1
NC_DTYPE_F16 = 2
NC_DTYPE_I32 = 3
NC_DTYPE_U8 = 4
NC_DTYPE_Q8_0 = 5
NC_DTYPE_MXFP4 = 6
NC_DTYPE_I64 = 7

NC_PLACE_GPU = 0
NC_PLACE_HOST = 1
NC_PLACE_HYBRID = 2

NC_TENSOR_FLAG_ALIAS = 1

NC_MIXER_GDP = 0
NC_MIXER_DSA = 1

NC_FFN_NONE = 0
NC_FFN_DENSE = 1
NC_FFN_MOE = 2

NC_MXFP4_NIBBLE_SPLIT_HALF = 1

NC_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

NC_NUM_BLOCKS = 40
NC_NUM_MOE_LAYERS = 28
NC_MOE_NUM_EXPERTS = 512
NC_MOE_LATENT_DIM = 768
NC_MOE_EXPERT_HIDDEN = 4096

NC_EXPERT_W1_BYTES = 4096 * (768 // 32) * 17   # 1,671,168 B
NC_EXPERT_W2_BYTES = 768 * (4096 // 32) * 17   # 1,671,168 B
NC_EXPERT_BYTES = NC_EXPERT_W1_BYTES + NC_EXPERT_W2_BYTES  # 3,342,336 B
NC_EXPERTS_DATA_OFFSET = 4096

_E2M1_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.int8,
)


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quantize_q8_0_from_bf16_rows(u16_2d: np.ndarray) -> bytes:
    """Quantize BF16 [rows, cols] (cols % 32 == 0) to Strata block_q8_0 (34 B / 32)."""
    rows, cols = u16_2d.shape
    assert cols % 32 == 0
    # Chunk over rows to keep peak RAM tiny even on [262144, 3072]
    nb_per_row = cols // 32
    out = np.empty((rows, nb_per_row, 34), dtype=np.uint8)
    chunk_rows = 4096
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        xf = bf16_to_f32(u16_2d[r0:r1]).reshape(-1, 32)
        amax = np.max(np.abs(xf), axis=1)
        d_f16 = (amax / np.float32(127.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        safe_d = np.where(d_f32 > 0.0, d_f32, np.float32(1.0))
        inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / safe_d, np.float32(0.0))
        qs = np.clip(np.rint(xf * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

        nb_c = (r1 - r0) * nb_per_row
        dst = out[r0:r1].reshape(nb_c, 34)
        dst[:, 0:2] = d_f16.view(np.uint8).reshape(nb_c, 2)
        dst[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def repack_mxfp4_fast(w_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Fast vectorized conversion of HF/OCP interleaved MXFP4 (w_u8 [R, K//2], scale_u8 [R, K//32])
    into Strata/ggml block_mxfp4 [R, K//32, 17] (SPLIT_HALF nibble layout):
      block.e = scale_u8
      block.qs[0::2] = (rb[0:8] & 0x0F) | ((rb[8:16] & 0x0F) << 4)
      block.qs[1::2] = (rb[0:8] >> 4)   | (rb[8:16] & 0xF0)
    Matches dot_mxfp4_q8_0 (x86_dots.inc) and dequant_mxfp4 (dequant.cpp) bit-for-bit!
    """
    R, k_half = w_u8.shape
    nb_k = k_half // 16
    assert scale_u8.shape == (R, nb_k)
    rb = w_u8.reshape(R, nb_k, 16)
    lo_half = rb[:, :, 0:8]
    hi_half = rb[:, :, 8:16]

    out = np.empty((R, nb_k, 17), dtype=np.uint8)
    out[:, :, 0] = scale_u8
    out[:, :, 1:17:2] = (lo_half & np.uint8(0x0F)) | ((hi_half & np.uint8(0x0F)) << np.uint8(4))
    out[:, :, 2:17:2] = (lo_half >> np.uint8(4)) | (hi_half & np.uint8(0xF0))
    return out


def _selfcheck_mxfp4_repack() -> None:
    rng = np.random.default_rng(42)
    w = rng.integers(0, 256, size=(8, 48), dtype=np.uint8)
    s = rng.integers(115, 132, size=(8, 3), dtype=np.uint8)
    packed = repack_mxfp4_fast(w, s)

    # Reference HF dequant
    lo = _E2M1_F32[w & 0x0F]
    hi = _E2M1_F32[w >> 4]
    ref = np.empty((8, 96), dtype=np.float32)
    ref[:, 0::2] = lo
    ref[:, 1::2] = hi
    sc = (s.astype(np.uint32) << 23).view(np.float32)
    ref = (ref.reshape(8, 3, 32) * sc[:, :, None]).reshape(8, 96)

    # Reference Strata ggml dequant
    e = packed[:, :, 0].astype(np.uint32)
    d_half = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).view(np.float32)
    qs = packed[:, :, 1:17]
    got = np.empty((8, 3, 32), dtype=np.float32)
    got[:, :, 0:16] = _KVALUES_FP4[qs & 0x0F].astype(np.float32) * d_half[:, :, None]
    got[:, :, 16:32] = _KVALUES_FP4[qs >> 4].astype(np.float32) * d_half[:, :, None]
    got = got.reshape(8, 96)

    diff = float(np.max(np.abs(ref - got)))
    assert diff == 0.0, f"repack_mxfp4_fast self-check failed: max diff={diff}"


# ============================================================================
# Safetensors Reader (mmap)
# ============================================================================

class SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        with open(model_dir / "consolidated.safetensors.index.json", "r") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._files: Dict[str, object] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        self._headers: Dict[str, dict] = {}
        self._data_starts: Dict[str, int] = {}

    def _open(self, shard: str) -> None:
        if shard in self._mmaps:
            return
        fp = open(self.model_dir / shard, "rb")
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len))
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._files[shard] = fp
        self._mmaps[shard] = mm
        self._headers[shard] = hdr
        self._data_starts[shard] = 8 + hdr_len

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for fp in self._files.values():
            fp.close()
        self._mmaps.clear()
        self._files.clear()

    def get_view(self, name: str) -> Tuple[memoryview, str, Tuple[int, ...]]:
        shard = self.weight_map[name]
        self._open(shard)
        meta = self._headers[shard][name]
        s0, s1 = meta["data_offsets"]
        base = self._data_starts[shard]
        return memoryview(self._mmaps[shard])[base + s0 : base + s1], meta["dtype"], tuple(meta["shape"])


def parse_block_specs(pattern: str = NC_HYBRID_PATTERN) -> List[dict]:
    specs: List[dict] = []
    gdp_i = dsa_i = dense_i = moe_i = 0
    for s, ch in enumerate(pattern):
        if ch in ("M", "*"):
            specs.append(
                {
                    "block_idx": len(specs),
                    "mixer_type": NC_MIXER_GDP if ch == "M" else NC_MIXER_DSA,
                    "ffn_type": NC_FFN_NONE,
                    "mixer_sublayer_idx": s,
                    "ffn_sublayer_idx": -1,
                    "gdp_idx": gdp_i if ch == "M" else -1,
                    "dsa_idx": dsa_i if ch == "*" else -1,
                    "dense_idx": -1,
                    "moe_idx": -1,
                    "has_indexer": 1 if ch == "*" else 0,
                }
            )
            if ch == "M":
                gdp_i += 1
            else:
                dsa_i += 1
        elif ch == "-":
            specs[-1]["ffn_type"] = NC_FFN_DENSE
            specs[-1]["ffn_sublayer_idx"] = s
            specs[-1]["dense_idx"] = dense_i
            dense_i += 1
        elif ch == "E":
            specs[-1]["ffn_type"] = NC_FFN_MOE
            specs[-1]["ffn_sublayer_idx"] = specs[-1]["mixer_sublayer_idx"]
            specs[-1]["moe_idx"] = moe_i
            moe_i += 1
        else:
            raise ValueError(f"Unknown symbol {ch!r}")
    assert len(specs) == NC_NUM_BLOCKS
    return specs


# ============================================================================
# Binary Header Serializers (matching nc_format.h byte-for-byte!)
# ============================================================================

def pack_nc_config() -> bytes:
    flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
    pat_b = NC_HYBRID_PATTERN.encode("ascii")
    pat_padded = pat_b + b"\x00" * (80 - len(pat_b))
    blob = struct.pack(
        "<30i7fI80s",
        3072, 262144, 1048576, 40, 72,
        32, 8, 4, 28, 3,
        12288,
        24, 24, 128, 64, 3, 4,
        16, 1, 256, 4, 128, 2048,
        512, 10, 768, 4096, 4096,
        1, 3,
        1e-5, 1e-6, 1e-6, 16.0, 3.16, 0.1, 0.01,
        flags,
        pat_padded,
    )
    assert len(blob) == 232, f"NcConfig bytes={len(blob)} != 232"
    return blob


def pack_nc_block_specs(specs: List[dict]) -> bytes:
    out = bytearray()
    for b in specs:
        out += struct.pack(
            "<BBBBbbbbbB6x",
            b["block_idx"],
            b["mixer_type"],
            b["ffn_type"],
            b["mixer_sublayer_idx"],
            b["ffn_sublayer_idx"],
            b["gdp_idx"],
            b["dsa_idx"],
            b["dense_idx"],
            b["moe_idx"],
            b["has_indexer"],
        )
    assert len(out) == 40 * 16 == 640
    return bytes(out)


def pack_tensor_desc(
    name: str, dtype: int, placement: int, shape: Tuple[int, ...], flags: int, offset: int, nbytes: int
) -> bytes:
    nb = name.encode("ascii")
    assert len(nb) < 64, f"Tensor name too long: {name}"
    name_pad = nb + b"\x00" * (64 - len(nb))
    ndim = len(shape)
    assert 1 <= ndim <= 4
    sh4 = list(shape) + [0] * (4 - ndim)
    blob = struct.pack(
        "<64sIIII4qQQ",
        name_pad, dtype, placement, ndim, flags,
        sh4[0], sh4[1], sh4[2], sh4[3],
        offset, nbytes,
    )
    assert len(blob) == 128
    return blob


def pack_header_bytes(
    magic: bytes,
    num_tensors: int,
    table_offset: int,
    gpu_data_offset: int,
    gpu_data_bytes: int,
    host_data_offset: int,
    host_data_bytes: int,
    experts_data_offset: int,
    experts_data_bytes: int,
    total_file_bytes: int,
    specs: List[dict],
) -> bytes:
    fixed = struct.pack(
        "<8sIIQQQQQQQQQ",
        magic,
        NC_PACK_VERSION,
        num_tensors,
        table_offset,
        gpu_data_offset,
        gpu_data_bytes,
        host_data_offset,
        host_data_bytes,
        experts_data_offset,
        experts_data_bytes,
        total_file_bytes,
        0,
    )
    hdr = fixed + pack_nc_config() + pack_nc_block_specs(specs)
    assert len(hdr) == 960, f"NcPackHeader bytes={len(hdr)} != 960"
    return hdr


def pack_experts_header(specs: List[dict], total_file_bytes: int) -> bytes:
    moe_to_block = bytearray(32)
    for b in specs:
        if b["moe_idx"] >= 0:
            moe_to_block[b["moe_idx"]] = b["block_idx"]
    hdr = struct.pack(
        "<8sIIIIIIQQQQQ32s24x",
        NC_EXPERTS_MAGIC,
        NC_PACK_VERSION,
        NC_NUM_MOE_LAYERS,
        NC_MOE_NUM_EXPERTS,
        NC_MOE_LATENT_DIM,
        NC_MOE_EXPERT_HIDDEN,
        NC_MXFP4_NIBBLE_SPLIT_HALF,
        NC_EXPERT_W1_BYTES,
        NC_EXPERT_W2_BYTES,
        NC_EXPERT_BYTES,
        NC_EXPERTS_DATA_OFFSET,
        total_file_bytes,
        bytes(moe_to_block),
    )
    assert len(hdr) == 128, f"NcExpertsHeader bytes={len(hdr)} != 128"
    return hdr


# ============================================================================
# Worker Functions for Multi-Process Packing (zero-IPC os.pwrite to NVMe!)
# ============================================================================

_WORKER_READER: Optional[SafetensorsReader] = None
_WORKER_MODEL_DIR: Optional[str] = None


def _get_worker_reader(model_dir_s: str) -> SafetensorsReader:
    global _WORKER_READER, _WORKER_MODEL_DIR
    if _WORKER_READER is None or _WORKER_MODEL_DIR != model_dir_s:
        if _WORKER_READER is not None:
            _WORKER_READER.close()
        _WORKER_READER = SafetensorsReader(Path(model_dir_s))
        _WORKER_MODEL_DIR = model_dir_s
    return _WORKER_READER


def _convert_tensor_job(args: Tuple[str, str, str, int, Tuple[int, ...], int]) -> Tuple[str, int, int]:
    """Convert one tensor from safetensors and os.pwrite directly to output file."""
    model_dir_s, out_file_s, src_name, dst_dtype, expected_shape, dst_offset = args
    reader = _get_worker_reader(model_dir_s)
    mv, src_dt, shape = reader.get_view(src_name)
    try:
        assert shape == expected_shape, f"{src_name}: shape {shape} != {expected_shape}"
        if dst_dtype == NC_DTYPE_Q8_0:
            assert src_dt == "BF16", f"{src_name}: expected BF16 for Q8_0, got {src_dt}"
            u16 = np.frombuffer(mv, dtype=np.uint16).reshape(shape)
            payload = quantize_q8_0_from_bf16_rows(u16)
            del u16
        elif dst_dtype == NC_DTYPE_BF16:
            assert src_dt == "BF16", f"{src_name}: expected BF16, got {src_dt}"
            payload = bytes(mv)
        elif dst_dtype == NC_DTYPE_F32:
            if src_dt == "F32":
                payload = bytes(mv)
            elif src_dt == "BF16":
                u16 = np.frombuffer(mv, dtype=np.uint16).reshape(shape)
                payload = bf16_to_f32(u16).tobytes()
                del u16
            else:
                raise ValueError(f"Unsupported src_dt {src_dt} for F32 {src_name}")
        else:
            raise ValueError(f"Unsupported dst_dtype {dst_dtype}")
    finally:
        mv.release()

    fd = os.open(out_file_s, os.O_RDWR)
    try:
        pos = 0
        total = len(payload)
        view = memoryview(payload)
        while pos < total:
            n = os.pwrite(fd, view[pos : pos + 128 * 1024 * 1024], dst_offset + pos)
            if n <= 0:
                raise OSError("Short pwrite")
            pos += n
        view.release()
    finally:
        os.close(fd)
    return src_name, dst_offset, len(payload)


def _pack_expert_batch_job(args: Tuple[str, str, List[Tuple[str, int, int]]]) -> int:
    """Pack a batch of (prefix, expert_id, dst_file_offset) MXFP4 experts directly via os.pwrite."""
    model_dir_s, out_file_s, batch = args
    reader = _get_worker_reader(model_dir_s)
    fd = os.open(out_file_s, os.O_RDWR)
    count = 0
    try:
        for prefix, eid, dst_off in batch:
            w1_mv, dt1, sh1 = reader.get_view(f"{prefix}.experts.{eid}.w1.weight")
            s1_mv, ds1, shs1 = reader.get_view(f"{prefix}.experts.{eid}.w1.weight_scale")
            w2_mv, dt2, sh2 = reader.get_view(f"{prefix}.experts.{eid}.w2.weight")
            s2_mv, ds2, shs2 = reader.get_view(f"{prefix}.experts.{eid}.w2.weight_scale")
            try:
                assert dt1 == ds1 == dt2 == ds2 == "U8"
                assert sh1 == (4096, 384) and shs1 == (4096, 24)
                assert sh2 == (768, 2048) and shs2 == (768, 128)

                p1 = repack_mxfp4_fast(
                    np.frombuffer(w1_mv, dtype=np.uint8).reshape(sh1),
                    np.frombuffer(s1_mv, dtype=np.uint8).reshape(shs1),
                )
                p2 = repack_mxfp4_fast(
                    np.frombuffer(w2_mv, dtype=np.uint8).reshape(sh2),
                    np.frombuffer(s2_mv, dtype=np.uint8).reshape(shs2),
                )
            finally:
                w1_mv.release()
                s1_mv.release()
                w2_mv.release()
                s2_mv.release()
            b1 = memoryview(p1).cast("B")
            b2 = memoryview(p2).cast("B")
            assert len(b1) == NC_EXPERT_W1_BYTES and len(b2) == NC_EXPERT_W2_BYTES
            assert os.pwrite(fd, b1, dst_off) == NC_EXPERT_W1_BYTES
            assert os.pwrite(fd, b2, dst_off + NC_EXPERT_W1_BYTES) == NC_EXPERT_W2_BYTES
            b1.release()
            b2.release()
            count += 1
    finally:
        os.close(fd)
    return count


# ============================================================================
# Tensor Plan Builders for trunk.bin and mtp.bin
# ============================================================================

def calc_nbytes(dtype: int, shape: Tuple[int, ...]) -> int:
    ne = 1
    for s in shape:
        ne *= s
    if dtype == NC_DTYPE_F32:
        return ne * 4
    if dtype == NC_DTYPE_BF16 or dtype == NC_DTYPE_F16:
        return ne * 2
    if dtype == NC_DTYPE_Q8_0:
        assert shape[-1] % 32 == 0
        return (ne // 32) * 34
    if dtype == NC_DTYPE_MXFP4:
        assert shape[-1] % 32 == 0
        return (ne // 32) * 17
    raise ValueError(f"Unknown dtype {dtype}")


def build_trunk_plan(
    specs: List[dict], bf16_lm_head: bool = False, bf16_idx_wqb: bool = False
) -> Tuple[List[dict], List[dict]]:
    """Returns (real_tensors, aliases) for trunk.bin.
    All GPU tensors come first; host-only tok_embeddings.weight comes last.
    """
    gpu_items: List[dict] = []
    aliases: List[dict] = []

    def add(name: str, src: str, dtype: int, shape: Tuple[int, ...], placement: int = NC_PLACE_GPU) -> dict:
        item = {
            "name": name,
            "src": src,
            "dtype": dtype,
            "shape": shape,
            "placement": placement,
            "nbytes": calc_nbytes(dtype, shape),
            "flags": 0,
        }
        gpu_items.append(item)
        return item

    def add_alias(name: str, first_name: str, last_name: str, dtype: int, shape: Tuple[int, ...]) -> None:
        aliases.append(
            {
                "name": name,
                "first": first_name,
                "last": last_name,
                "dtype": dtype,
                "shape": shape,
                "placement": NC_PLACE_GPU,
                "nbytes": calc_nbytes(dtype, shape),
                "flags": NC_TENSOR_FLAG_ALIAS,
            }
        )

    # Global GPU tensors
    add("wide_residual_readout.read_logit", "wide_residual_readout.read_logit", NC_DTYPE_F32, (3,))
    add("norm.weight", "norm.weight", NC_DTYPE_F32, (3072,))
    add("output.weight", "output.weight", NC_DTYPE_BF16 if bf16_lm_head else NC_DTYPE_Q8_0, (262144, 3072))

    # 40 blocks
    for b in specs:
        bidx = b["block_idx"]
        bp = f"b{bidx:02d}"
        mp = f"layers.{b['mixer_sublayer_idx']}"

        add(f"{bp}.attn_conn.read_logit", f"{mp}.attention_connection.reader.read_logit", NC_DTYPE_F32, (3,))
        add(f"{bp}.attn_conn.write_logit", f"{mp}.attention_connection.writer.write_logit", NC_DTYPE_F32, (3,))
        add(f"{bp}.attn_conn.retention_logit", f"{mp}.attention_connection.writer.discount.retention_logit", NC_DTYPE_F32, (3,))
        add(f"{bp}.attn_norm", f"{mp}.attention_norm.weight", NC_DTYPE_F32, (3072,))

        if b["mixer_type"] == NC_MIXER_GDP:
            # Contiguous wq + wk + wv -> alias wqkv
            add(f"{bp}.gdp.wq", f"{mp}.attention.wq.weight", NC_DTYPE_Q8_0, (3072, 3072))
            add(f"{bp}.gdp.wk", f"{mp}.attention.wk.weight", NC_DTYPE_Q8_0, (9216, 3072))
            add(f"{bp}.gdp.wv", f"{mp}.attention.wv.weight", NC_DTYPE_Q8_0, (4608, 3072))
            add_alias(f"{bp}.gdp.wqkv", f"{bp}.gdp.wq", f"{bp}.gdp.wv", NC_DTYPE_Q8_0, (16896, 3072))

            add(f"{bp}.gdp.wo", f"{mp}.attention.wo.weight", NC_DTYPE_Q8_0, (3072, 1536))
            add(f"{bp}.gdp.wo_gate", f"{mp}.attention.wo_gate.weight", NC_DTYPE_BF16, (1536, 3072))

            # Contiguous w_decay + w_beta -> alias w_decay_beta
            add(f"{bp}.gdp.w_decay", f"{mp}.attention.w_decay.weight", NC_DTYPE_BF16, (24, 3072))
            add(f"{bp}.gdp.w_beta", f"{mp}.attention.w_beta.weight", NC_DTYPE_BF16, (72, 3072))
            add_alias(f"{bp}.gdp.w_decay_beta", f"{bp}.gdp.w_decay", f"{bp}.gdp.w_beta", NC_DTYPE_BF16, (96, 3072))

            # Contiguous q_conv1d + k_conv1d + v_conv1d -> alias conv1d
            add(f"{bp}.gdp.q_conv1d", f"{mp}.attention.q_conv1d.weight", NC_DTYPE_F32, (3072, 4))
            add(f"{bp}.gdp.k_conv1d", f"{mp}.attention.k_conv1d.weight", NC_DTYPE_F32, (9216, 4))
            add(f"{bp}.gdp.v_conv1d", f"{mp}.attention.v_conv1d.weight", NC_DTYPE_F32, (4608, 4))
            add_alias(f"{bp}.gdp.conv1d", f"{bp}.gdp.q_conv1d", f"{bp}.gdp.v_conv1d", NC_DTYPE_F32, (16896, 4))

            add(f"{bp}.gdp.A_log", f"{mp}.attention.decay.A_log", NC_DTYPE_F32, (24,))
            add(f"{bp}.gdp.dt_bias", f"{mp}.attention.decay.dt_bias", NC_DTYPE_F32, (24,))
            add(f"{bp}.gdp.o_norm", f"{mp}.attention.o_norm.weight", NC_DTYPE_F32, (1536,))
        else:
            # Contiguous wq + wk + wv -> alias qkv
            add(f"{bp}.dsa.wq", f"{mp}.attention.wq.weight", NC_DTYPE_Q8_0, (4096, 3072))
            add(f"{bp}.dsa.wk", f"{mp}.attention.wk.weight", NC_DTYPE_Q8_0, (256, 3072))
            add(f"{bp}.dsa.wv", f"{mp}.attention.wv.weight", NC_DTYPE_Q8_0, (256, 3072))
            add_alias(f"{bp}.dsa.qkv", f"{bp}.dsa.wq", f"{bp}.dsa.wv", NC_DTYPE_Q8_0, (4608, 3072))

            add(f"{bp}.dsa.wo", f"{mp}.attention.wo.weight", NC_DTYPE_Q8_0, (3072, 4096))
            add(f"{bp}.dsa.idx.q_input_norm.w", f"{mp}.attention.indexer.q_input_norm.weight", NC_DTYPE_F32, (3072,))
            add(f"{bp}.dsa.idx.q_input_norm.b", f"{mp}.attention.indexer.q_input_norm.bias", NC_DTYPE_F32, (3072,))
            add(f"{bp}.dsa.idx.wq_b", f"{mp}.attention.indexer.wq_b.weight",
                NC_DTYPE_BF16 if bf16_idx_wqb else NC_DTYPE_Q8_0, (512, 3072))

            # Contiguous wk + weights_proj -> alias wk_weights
            add(f"{bp}.dsa.idx.wk", f"{mp}.attention.indexer.wk.weight", NC_DTYPE_BF16, (128, 3072))
            add(f"{bp}.dsa.idx.weights_proj", f"{mp}.attention.indexer.weights_proj.weight", NC_DTYPE_BF16, (4, 3072))
            add_alias(f"{bp}.dsa.idx.wk_weights", f"{bp}.dsa.idx.wk", f"{bp}.dsa.idx.weights_proj", NC_DTYPE_BF16, (132, 3072))

            add(f"{bp}.dsa.idx.k_norm.w", f"{mp}.attention.indexer.k_norm.weight", NC_DTYPE_F32, (128,))
            add(f"{bp}.dsa.idx.k_norm.b", f"{mp}.attention.indexer.k_norm.bias", NC_DTYPE_F32, (128,))

        if b["ffn_type"] != NC_FFN_NONE:
            fp = f"layers.{b['ffn_sublayer_idx']}"
            add(f"{bp}.ffn_conn.read_logit", f"{fp}.ffn_connection.reader.read_logit", NC_DTYPE_F32, (3,))
            add(f"{bp}.ffn_conn.write_logit", f"{fp}.ffn_connection.writer.write_logit", NC_DTYPE_F32, (3,))
            add(f"{bp}.ffn_conn.retention_logit", f"{fp}.ffn_connection.writer.discount.retention_logit", NC_DTYPE_F32, (3,))
            add(f"{bp}.ffn_norm", f"{fp}.ffn_norm.weight", NC_DTYPE_F32, (3072,))

            if b["ffn_type"] == NC_FFN_DENSE:
                add(f"{bp}.dense.w1", f"{fp}.ffn.ffn.w1.weight", NC_DTYPE_Q8_0, (12288, 3072))
                add(f"{bp}.dense.w2", f"{fp}.ffn.ffn.w2.weight", NC_DTYPE_Q8_0, (3072, 12288))
            else:
                add(f"{bp}.moe.shortcut_read_logit", f"{fp}.shortcut_moe_reader.read_logit", NC_DTYPE_F32, (3,))
                add(f"{bp}.moe.shortcut_pre_norm", f"{fp}.shortcut_moe_pre_norm.weight", NC_DTYPE_F32, (3072,))
                add(f"{bp}.moe.gate", f"{fp}.gate.weight", NC_DTYPE_BF16, (512, 3072))
                add(f"{bp}.moe.router_biases", f"{fp}.router_biases", NC_DTYPE_F32, (512,))
                add(f"{bp}.moe.down_proj", f"{fp}.routed_expert_down_proj.weight", NC_DTYPE_BF16, (768, 3072))
                add(f"{bp}.moe.latent_norm", f"{fp}.routed_expert_norm.weight", NC_DTYPE_F32, (768,))
                add(f"{bp}.moe.up_proj", f"{fp}.routed_expert_up_proj.weight", NC_DTYPE_BF16, (3072, 768))
                add(f"{bp}.moe.shared_w1", f"{fp}.shared_experts.w1.weight", NC_DTYPE_Q8_0, (4096, 3072))
                add(f"{bp}.moe.shared_w2", f"{fp}.shared_experts.w2.weight", NC_DTYPE_Q8_0, (3072, 4096))

    # Host-only embedding table at the end
    add("tok_embeddings.weight", "tok_embeddings.weight", NC_DTYPE_BF16, (262144, 3072), NC_PLACE_HOST)
    return gpu_items, aliases


def build_mtp_plan(bf16_idx_wqb: bool = False) -> Tuple[List[dict], List[dict]]:
    items: List[dict] = []
    aliases: List[dict] = []

    def add(name: str, src: str, dtype: int, shape: Tuple[int, ...]) -> None:
        items.append(
            {
                "name": name,
                "src": src,
                "dtype": dtype,
                "shape": shape,
                "placement": NC_PLACE_GPU,
                "nbytes": calc_nbytes(dtype, shape),
                "flags": 0,
            }
        )

    def add_alias(name: str, first_name: str, last_name: str, dtype: int, shape: Tuple[int, ...]) -> None:
        aliases.append(
            {
                "name": name,
                "first": first_name,
                "last": last_name,
                "dtype": dtype,
                "shape": shape,
                "placement": NC_PLACE_GPU,
                "nbytes": calc_nbytes(dtype, shape),
                "flags": NC_TENSOR_FLAG_ALIAS,
            }
        )

    add("mtp.norm_e", "mtp_norm_e.weight", NC_DTYPE_F32, (3072,))
    add("mtp.norm_h", "mtp_norm_h.weight", NC_DTYPE_F32, (3072,))
    add("mtp.norm", "mtp_norm.weight", NC_DTYPE_F32, (3072,))
    add("mtp.linear", "mtp_linear.weight", NC_DTYPE_Q8_0, (3072, 6144))

    mp = "mtp_layers.0"
    add("mtp.l0.attn_norm", f"{mp}.attention_norm.weight", NC_DTYPE_F32, (3072,))
    add("mtp.l0.dsa.wq", f"{mp}.attention.wq.weight", NC_DTYPE_Q8_0, (4096, 3072))
    add("mtp.l0.dsa.wk", f"{mp}.attention.wk.weight", NC_DTYPE_Q8_0, (256, 3072))
    add("mtp.l0.dsa.wv", f"{mp}.attention.wv.weight", NC_DTYPE_Q8_0, (256, 3072))
    add_alias("mtp.l0.dsa.qkv", "mtp.l0.dsa.wq", "mtp.l0.dsa.wv", NC_DTYPE_Q8_0, (4608, 3072))
    add("mtp.l0.dsa.wo", f"{mp}.attention.wo.weight", NC_DTYPE_Q8_0, (3072, 4096))

    add("mtp.l0.dsa.idx.q_input_norm.w", f"{mp}.attention.indexer.q_input_norm.weight", NC_DTYPE_F32, (3072,))
    add("mtp.l0.dsa.idx.q_input_norm.b", f"{mp}.attention.indexer.q_input_norm.bias", NC_DTYPE_F32, (3072,))
    add("mtp.l0.dsa.idx.wq_b", f"{mp}.attention.indexer.wq_b.weight",
        NC_DTYPE_BF16 if bf16_idx_wqb else NC_DTYPE_Q8_0, (512, 3072))
    add("mtp.l0.dsa.idx.wk", f"{mp}.attention.indexer.wk.weight", NC_DTYPE_BF16, (128, 3072))
    add("mtp.l0.dsa.idx.weights_proj", f"{mp}.attention.indexer.weights_proj.weight", NC_DTYPE_BF16, (4, 3072))
    add_alias("mtp.l0.dsa.idx.wk_weights", "mtp.l0.dsa.idx.wk", "mtp.l0.dsa.idx.weights_proj", NC_DTYPE_BF16, (132, 3072))
    add("mtp.l0.dsa.idx.k_norm.w", f"{mp}.attention.indexer.k_norm.weight", NC_DTYPE_F32, (128,))
    add("mtp.l0.dsa.idx.k_norm.b", f"{mp}.attention.indexer.k_norm.bias", NC_DTYPE_F32, (128,))

    add("mtp.l0.ffn_norm", f"{mp}.ffn_norm.weight", NC_DTYPE_F32, (3072,))
    add("mtp.l0.moe.shortcut_pre_norm", f"{mp}.shortcut_moe_pre_norm.weight", NC_DTYPE_F32, (3072,))
    add("mtp.l0.moe.gate", f"{mp}.gate.weight", NC_DTYPE_BF16, (512, 3072))
    add("mtp.l0.moe.router_biases", f"{mp}.router_biases", NC_DTYPE_F32, (512,))
    add("mtp.l0.moe.down_proj", f"{mp}.routed_expert_down_proj.weight", NC_DTYPE_BF16, (768, 3072))
    add("mtp.l0.moe.latent_norm", f"{mp}.routed_expert_norm.weight", NC_DTYPE_F32, (768,))
    add("mtp.l0.moe.up_proj", f"{mp}.routed_expert_up_proj.weight", NC_DTYPE_BF16, (3072, 768))
    add("mtp.l0.moe.shared_w1", f"{mp}.shared_experts.w1.weight", NC_DTYPE_Q8_0, (4096, 3072))
    add("mtp.l0.moe.shared_w2", f"{mp}.shared_experts.w2.weight", NC_DTYPE_Q8_0, (3072, 4096))
    return items, aliases


# ============================================================================
# Pack Execution
# ============================================================================

def pack_tensor_file(
    model_dir: Path,
    out_path: Path,
    magic: bytes,
    specs: List[dict],
    items: List[dict],
    aliases: List[dict],
    workers: int,
    extra_mtp_experts: bool = False,
) -> dict:
    t0 = time.time()
    n_descs = len(items) + len(aliases) + (1 if extra_mtp_experts else 0)
    table_offset = NC_PAGE_ALIGN
    gpu_data_offset = align_up(table_offset + n_descs * 128, NC_PAGE_ALIGN)

    # Assign offsets: all GPU tensors packed consecutively (64-byte aligned)
    cur = gpu_data_offset
    by_name: Dict[str, dict] = {}
    gpu_end = gpu_data_offset
    host_data_offset = 0
    host_data_bytes = 0

    gpu_list = [x for x in items if x["placement"] == NC_PLACE_GPU]
    host_list = [x for x in items if x["placement"] == NC_PLACE_HOST]

    for it in gpu_list:
        cur = align_up(cur, NC_ALIGN)
        it["offset"] = cur
        cur += it["nbytes"]
        by_name[it["name"]] = it
    gpu_end = align_up(cur, NC_PAGE_ALIGN)
    gpu_data_bytes = gpu_end - gpu_data_offset

    cur = gpu_end
    if host_list:
        host_data_offset = cur
        for it in host_list:
            cur = align_up(cur, NC_ALIGN)
            it["offset"] = cur
            cur += it["nbytes"]
            by_name[it["name"]] = it
        cur = align_up(cur, NC_PAGE_ALIGN)
        host_data_bytes = cur - host_data_offset

    # Resolve & strictly validate contiguous aliases (ZERO gap guaranteed!)
    for al in aliases:
        first = by_name[al["first"]]
        last = by_name[al["last"]]
        span = (last["offset"] + last["nbytes"]) - first["offset"]
        assert span == al["nbytes"], (
            f"Alias {al['name']} non-contiguous! span={span} != expected {al['nbytes']}"
        )
        al["offset"] = first["offset"]

    experts_data_offset = 0
    experts_data_bytes = 0
    extra_entries: List[dict] = []
    if extra_mtp_experts:
        experts_data_offset = align_up(cur, NC_PAGE_ALIGN)
        experts_data_bytes = NC_MOE_NUM_EXPERTS * NC_EXPERT_BYTES
        extra_entries.append(
            {
                "name": "mtp.l0.experts",
                "dtype": NC_DTYPE_MXFP4,
                "placement": NC_PLACE_HYBRID,
                "shape": (NC_MOE_NUM_EXPERTS, NC_EXPERT_BYTES),
                "flags": 0,
                "offset": experts_data_offset,
                "nbytes": experts_data_bytes,
            }
        )
        cur = experts_data_offset + experts_data_bytes

    total_file_bytes = align_up(cur, NC_PAGE_ALIGN)

    # Pre-allocate file and write header + tensor table
    with open(out_path, "wb") as f:
        f.truncate(total_file_bytes)
        hdr = pack_header_bytes(
            magic, n_descs, table_offset,
            gpu_data_offset, gpu_data_bytes,
            host_data_offset, host_data_bytes,
            experts_data_offset, experts_data_bytes,
            total_file_bytes, specs,
        )
        f.seek(0)
        f.write(hdr)
        f.seek(table_offset)
        for d in (*gpu_list, *host_list, *aliases, *extra_entries):
            f.write(
                pack_tensor_desc(
                    d["name"], d["dtype"], d["placement"], d["shape"], d["flags"], d["offset"], d["nbytes"]
                )
            )

    # Multi-process parallel quantization & pwrite for all real tensors
    jobs = [
        (str(model_dir), str(out_path), it["src"], it["dtype"], it["shape"], it["offset"])
        for it in (*gpu_list, *host_list)
    ]
    # Sort largest tensors first for better load balancing
    jobs.sort(key=lambda j: calc_nbytes(j[3], j[4]), reverse=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        done_cnt = 0
        for _ in ex.map(_convert_tensor_job, jobs):
            done_cnt += 1

    # If mtp.bin, also pack its 512 MXFP4 experts in parallel
    if extra_mtp_experts:
        e_tasks = [
            ("mtp_layers.0", eid, experts_data_offset + eid * NC_EXPERT_BYTES)
            for eid in range(NC_MOE_NUM_EXPERTS)
        ]
        chunk = max(1, len(e_tasks) // (workers * 2))
        batches = [
            (str(model_dir), str(out_path), e_tasks[i : i + chunk])
            for i in range(0, len(e_tasks), chunk)
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            total_e = sum(ex.map(_pack_expert_batch_job, batches))
        assert total_e == NC_MOE_NUM_EXPERTS

    dt = time.time() - t0
    print(
        f"[pack] Wrote {out_path.name}: {total_file_bytes / (1024**3):.3f} GiB "
        f"(gpu={gpu_data_bytes / (1024**3):.3f} GiB, host={host_data_bytes / (1024**3):.3f} GiB, "
        f"experts={experts_data_bytes / (1024**3):.3f} GiB, {n_descs} descs) in {dt:.1f}s"
    )
    return {
        "file": out_path.name,
        "total_bytes": total_file_bytes,
        "gpu_data_offset": gpu_data_offset,
        "gpu_data_bytes": gpu_data_bytes,
        "host_data_offset": host_data_offset,
        "host_data_bytes": host_data_bytes,
        "experts_data_offset": experts_data_offset,
        "experts_data_bytes": experts_data_bytes,
        "num_tensors": n_descs,
        "pack_seconds": round(dt, 2),
    }


def pack_experts_file(model_dir: Path, out_path: Path, specs: List[dict], workers: int) -> dict:
    t0 = time.time()
    total_experts = NC_NUM_MOE_LAYERS * NC_MOE_NUM_EXPERTS
    total_file_bytes = NC_EXPERTS_DATA_OFFSET + total_experts * NC_EXPERT_BYTES
    assert total_file_bytes == 4096 + 14336 * 3342336

    with open(out_path, "wb") as f:
        f.truncate(total_file_bytes)
        f.seek(0)
        f.write(pack_experts_header(specs, total_file_bytes))

    # Build all 14,336 expert tasks grouped in 32-expert chunks (~107 MB/batch)
    all_tasks: List[Tuple[str, int, int]] = []
    for b in specs:
        if b["moe_idx"] < 0:
            continue
        moe_i = b["moe_idx"]
        prefix = f"layers.{b['ffn_sublayer_idx']}"
        for eid in range(NC_MOE_NUM_EXPERTS):
            off = NC_EXPERTS_DATA_OFFSET + (moe_i * NC_MOE_NUM_EXPERTS + eid) * NC_EXPERT_BYTES
            all_tasks.append((prefix, eid, off))
    assert len(all_tasks) == total_experts

    batch_size = 32
    batches = [
        (str(model_dir), str(out_path), all_tasks[i : i + batch_size])
        for i in range(0, len(all_tasks), batch_size)
    ]

    done_experts = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for cnt in ex.map(_pack_expert_batch_job, batches):
            done_experts += cnt
            if done_experts % 2048 == 0 or done_experts == total_experts:
                el = time.time() - t0
                gb_s = (done_experts * NC_EXPERT_BYTES) / (1024**3) / max(el, 1e-6)
                print(
                    f"  [experts.bin] {done_experts:5d}/{total_experts} "
                    f"({100.0*done_experts/total_experts:5.1f}%) | {gb_s:.2f} GiB/s | {el:.1f}s",
                    flush=True,
                )

    dt = time.time() - t0
    print(
        f"[pack] Wrote {out_path.name}: {total_file_bytes / (1024**3):.3f} GiB "
        f"({total_experts} experts) in {dt:.1f}s"
    )
    return {
        "file": out_path.name,
        "total_bytes": total_file_bytes,
        "num_moe_layers": NC_NUM_MOE_LAYERS,
        "num_experts_per_layer": NC_MOE_NUM_EXPERTS,
        "expert_stride_bytes": NC_EXPERT_BYTES,
        "data_offset": NC_EXPERTS_DATA_OFFSET,
        "nibble_layout": "split_half_ggml",
        "pack_seconds": round(dt, 2),
    }


def verify_pack(model_dir: Path, out_dir: Path, specs: List[dict]) -> dict:
    """Spot-check packed trunk.bin, experts.bin, and mtp.bin against raw safetensors."""
    print("[verify] Running spot-check verification against raw safetensors...")
    reader = SafetensorsReader(model_dir)
    stats: Dict[str, float] = {}

    # 1. Verify MXFP4 bit-exact dequant on 8 experts across experts.bin + 2 in mtp.bin
    def check_mxfp4(bin_path: Path, off: int, prefix: str, eid: int) -> float:
        with open(bin_path, "rb") as f:
            f.seek(off)
            raw = f.read(NC_EXPERT_BYTES)
        max_d = 0.0
        for part, sub_off, n_bytes, sh_w, sh_s in (
            ("w1", 0, NC_EXPERT_W1_BYTES, (4096, 384), (4096, 24)),
            ("w2", NC_EXPERT_W1_BYTES, NC_EXPERT_W2_BYTES, (768, 2048), (768, 128)),
        ):
            w_mv, _, _ = reader.get_view(f"{prefix}.experts.{eid}.{part}.weight")
            s_mv, _, _ = reader.get_view(f"{prefix}.experts.{eid}.{part}.weight_scale")
            w_u8 = np.frombuffer(w_mv, dtype=np.uint8).reshape(sh_w).copy()
            s_u8 = np.frombuffer(s_mv, dtype=np.uint8).reshape(sh_s).copy()
            w_mv.release()
            s_mv.release()

            # HF dequant
            lo = _E2M1_F32[w_u8 & 0x0F]
            hi = _E2M1_F32[w_u8 >> 4]
            ref = np.empty((sh_w[0], sh_w[1] * 2), dtype=np.float32)
            ref[:, 0::2] = lo
            ref[:, 1::2] = hi
            sc = (s_u8.astype(np.uint32) << 23).view(np.float32)
            ref = (ref.reshape(sh_w[0], sh_s[1], 32) * sc[:, :, None]).reshape(sh_w[0], sh_w[1] * 2)

            # Strata block_mxfp4 dequant
            arr = np.frombuffer(raw[sub_off : sub_off + n_bytes], dtype=np.uint8).reshape(sh_w[0], sh_s[1], 17)
            e = arr[:, :, 0].astype(np.uint32)
            d_half = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).view(np.float32)
            qs = arr[:, :, 1:17]
            got = np.empty((sh_w[0], sh_s[1], 32), dtype=np.float32)
            got[:, :, 0:16] = _KVALUES_FP4[qs & 0x0F].astype(np.float32) * d_half[:, :, None]
            got[:, :, 16:32] = _KVALUES_FP4[qs >> 4].astype(np.float32) * d_half[:, :, None]
            got = got.reshape(sh_w[0], sh_w[1] * 2)

            max_d = max(max_d, float(np.max(np.abs(ref - got))))
        return max_d

    moe_blocks = [b for b in specs if b["moe_idx"] >= 0]
    mxfp4_max_diff = 0.0
    if (out_dir / "experts.bin").exists():
        for mi, eid in [(0, 0), (0, 511), (7, 123), (14, 256), (27, 42), (27, 511)]:
            b = moe_blocks[mi]
            off = NC_EXPERTS_DATA_OFFSET + (mi * NC_MOE_NUM_EXPERTS + eid) * NC_EXPERT_BYTES
            d = check_mxfp4(out_dir / "experts.bin", off, f"layers.{b['ffn_sublayer_idx']}", eid)
            mxfp4_max_diff = max(mxfp4_max_diff, d)

    # Check mtp.bin experts
    with open(out_dir / "mtp.bin", "rb") as f:
        hdr = f.read(88)
        _, _, _, _, _, _, _, _, exp_off, _ = struct.unpack("<8sIIQQQQQQQ", hdr[:72])
    for eid in (0, 255, 511):
        d = check_mxfp4(out_dir / "mtp.bin", exp_off + eid * NC_EXPERT_BYTES, "mtp_layers.0", eid)
        mxfp4_max_diff = max(mxfp4_max_diff, d)
    assert mxfp4_max_diff == 0.0, f"MXFP4 pack mismatch: {mxfp4_max_diff}"
    stats["mxfp4_max_abs_diff"] = mxfp4_max_diff

    # 2. Verify Q8_0 dequant RMSE on 3 trunk matrices (b00.gdp.wq, b03.dsa.wq, output.weight slice)
    with open(out_dir / "trunk.bin", "rb") as f:
        hdr_raw = f.read(88)
        magic, ver, n_tens, tbl_off = struct.unpack("<8sIIQ", hdr_raw[:24])
        assert magic == NC_TRUNK_MAGIC and ver == NC_PACK_VERSION
        f.seek(tbl_off)
        descs = {}
        for _ in range(n_tens):
            raw_d = f.read(128)
            nm_b, dt, pl, nd, fl, s0, s1, s2, s3, off, nb = struct.unpack("<64sIIII4qQQ", raw_d)
            nm = nm_b.split(b"\x00", 1)[0].decode("ascii")
            descs[nm] = (dt, pl, (s0, s1, s2, s3)[:nd], fl, off, nb)

        q8_max_rel = 0.0
        for cname, sname in [
            ("b00.gdp.wq", "layers.0.attention.wq.weight"),
            ("b03.dsa.wq", "layers.5.attention.wq.weight"),
            ("b00.dense.w1", "layers.1.ffn.ffn.w1.weight"),
        ]:
            dt, _, sh, _, off, nb = descs[cname]
            assert dt == NC_DTYPE_Q8_0
            f.seek(off)
            raw_q8 = f.read(nb)
            arr = np.frombuffer(raw_q8, dtype=np.uint8).reshape(sh[0] * (sh[1] // 32), 34)
            d = np.ascontiguousarray(arr[:, 0:2]).view(np.float16).astype(np.float32)
            qs = arr[:, 2:34].view(np.int8).astype(np.float32)
            deq = (d * qs).reshape(sh)

            mv, _, _ = reader.get_view(sname)
            ref = bf16_to_f32(np.frombuffer(mv, dtype=np.uint16).reshape(sh))
            mv.release()
            rel = float(np.sqrt(np.mean((ref - deq) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-12))
            q8_max_rel = max(q8_max_rel, rel)
        assert q8_max_rel < 0.01, f"Q8_0 rel RMSE too high: {q8_max_rel}"
        stats["q8_0_max_rel_rmse"] = round(q8_max_rel, 6)

        # Verify BF16 exact byte match on output.weight & b03.dsa.idx.wq_b when packed as BF16
        bf16_checked = 0
        for cname, sname in [
            ("output.weight", "output.weight"),
            ("b03.dsa.idx.wq_b", "layers.5.attention.indexer.wq_b.weight"),
        ]:
            dt, _, sh, _, off, nb = descs[cname]
            if dt == NC_DTYPE_BF16:
                f.seek(off)
                sample_bytes = min(nb, 4096 * sh[1] * 2)
                raw_bf = f.read(sample_bytes)
                mv, _, _ = reader.get_view(sname)
                assert raw_bf == bytes(mv[:sample_bytes]), f"BF16 byte mismatch on {cname}"
                mv.release()
                bf16_checked += 1
        stats["bf16_exact_checked"] = bf16_checked

    reader.close()
    print(f"[verify] PASS! mxfp4_max_abs_diff={stats['mxfp4_max_abs_diff']}, q8_0_max_rel_rmse={stats['q8_0_max_rel_rmse']}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B Binary Packer for MI50 (gfx906)")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/work/models/NemoChonk-Nano-95B-A7B-Preview"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/work/Strata-data/packs/nemochonk-nano-95b"),
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-experts", action="store_true", help="Skip experts.bin (for fast trunk/mtp re-pack)")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--precision", choices=("default", "plana"), default="default",
                    help="Precision preset: 'default' (Q8_0 trunk/lm_head) or 'plana' (BF16 lm_head + BF16 idx.wq_b)")
    ap.add_argument("--bf16-lm-head", action="store_true", help="Store output.weight [262144,3072] in lossless BF16")
    ap.add_argument("--bf16-idx-wqb", action="store_true", help="Store *.dsa.idx.wq_b [512,3072] in lossless BF16")
    args = ap.parse_args()

    bf16_lm_head = args.bf16_lm_head or (args.precision == "plana")
    bf16_idx_wqb = args.bf16_idx_wqb or (args.precision == "plana")

    _selfcheck_mxfp4_repack()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = parse_block_specs(NC_HYBRID_PATTERN)
    t_all = time.time()

    # Symlink tekken.json & params.json (relative so links work both on host and in container)
    for fn in ("tekken.json", "params.json"):
        dst = args.out_dir / fn
        src = args.model_dir / fn
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.relpath(src, args.out_dir), dst)

    trunk_items, trunk_aliases = build_trunk_plan(
        specs, bf16_lm_head=bf16_lm_head, bf16_idx_wqb=bf16_idx_wqb
    )
    trunk_info = pack_tensor_file(
        args.model_dir, args.out_dir / "trunk.bin", NC_TRUNK_MAGIC, specs,
        trunk_items, trunk_aliases, args.workers, extra_mtp_experts=False,
    )

    mtp_items, mtp_aliases = build_mtp_plan(bf16_idx_wqb=bf16_idx_wqb)
    mtp_info = pack_tensor_file(
        args.model_dir, args.out_dir / "mtp.bin", NC_MTP_MAGIC, specs,
        mtp_items, mtp_aliases, args.workers, extra_mtp_experts=True,
    )

    if not args.skip_experts:
        experts_info = pack_experts_file(args.model_dir, args.out_dir / "experts.bin", specs, args.workers)
    else:
        experts_info = {"file": "experts.bin", "skipped": True}

    verify_stats = {} if args.skip_verify else verify_pack(args.model_dir, args.out_dir, specs)

    manifest = {
        "format": "strata-nemochonk-v1",
        "version": NC_PACK_VERSION,
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "precision": {
            "preset": args.precision,
            "lm_head_dtype": "BF16" if bf16_lm_head else "Q8_0",
            "idx_wq_b_dtype": "BF16" if bf16_idx_wqb else "Q8_0",
        },
        "hybrid_layer_pattern": NC_HYBRID_PATTERN,
        "num_blocks": NC_NUM_BLOCKS,
        "mxfp4_nibble_layout": "split_half_ggml",
        "trunk": trunk_info,
        "mtp": mtp_info,
        "experts": experts_info,
        "verify": verify_stats,
        "total_pack_seconds": round(time.time() - t_all, 2),
        "blocks": specs,
    }
    with open(args.out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[pack] ALL DONE in {time.time() - t_all:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
