// engine/src/kernels/cuda/gfx906_fwht_q40_common.cuh
// Stage Q4-21 Pillar 2: Shared MI50 (gfx906) FWHT-64 * D_64 + Q4_0_SOA64 BLK_A=32 + v_dot8_i32_i4
// (sdot8 W4A4) Prefill Primitives & GEMM Kernels (backported from Track C `gfx906_fwht_q40_sdot8.cuh`).
//
// Orthogonal block-diagonal rotation along K (K % 256 == 0):
//   Q = H_64 * D_64,  D_64 = diag(s_0..s_63),  s_i = ((kFwhtMask >> i) & 1) ? -1 : +1
//   Q^T Q = I_64  =>  <Q x, Q w> == <x, w> identically!
//
// Canonical Q4_0_SOA64 Layout (9,216 B per 64 rows x 256 weights = 144 B/row):
//   - Bytes [0 .. 8192):    uint4    qs[8][64]  (signed 4-bit two's complement [-7, 7], ZERO min offset!)
//   - Bytes [8192 .. 9216): uint32_t d2[4][64]  (packed half2(d_{2s}, d_{2s+1}) per 64-weight pair)
//
// Prefill Activation Tile (`PfTile32`, BLK_A=32, 8,960 B per 64 tokens x 256 dims):
//   - uint4 qs[8][64]    (signed 4-bit [-7, 7])
//   - float dA_base[64]  (base FP32 scale; dA_eff[j] = dA_base * m_j)
//   - uint2 qs_u8[64]    (8 x uint8_t sub-block multipliers m_0..m_7 in [0, 255])
//
// Strict 0 B scratch spill across all kernels; guarded by `#if defined(STRATA_HIP_GFX906) || ...`.
#pragma once

#if defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::gfx906_fwht_q40 {

#define FW40_AS1 __attribute__((address_space(1)))
#define FW40_AI  __attribute__((always_inline))
typedef uint16_t fw40_u16a2    __attribute__((aligned(2)));
typedef uint32_t fw40_u32a4    __attribute__((aligned(4)));
typedef uint32_t fw40_u32x2a8  __attribute__((ext_vector_type(2), aligned(8)));
typedef uint32_t fw40_u32x4a16 __attribute__((ext_vector_type(4), aligned(16)));
using Fw40GPtr = const FW40_AS1 uint8_t*;

// Exact balanced 64-bit Rademacher sign mask (32 ones, 32 zeros)
static constexpr uint64_t kFwhtMask          = 0x9669A55A5AA56996ull;
static constexpr size_t   kQ40SoaFullTileB   = 9216u;  // 64 rows x 144 B (256B-aligned)
static constexpr size_t   kQ40SoaRowUnitB    = 144u;   // 128 B qs + 16 B d2 per 256 weights

struct alignas(16) PfTile32 {
    uint4 qs[8][64];    // 8,192 B: [j=0..7][r=0..63], signed 4-bit [-7, 7]
    float dA_base[64];  //   256 B: base scale (dA_eff[j] = dA_base * m[j])
    uint2 qs_u8[64];    //   512 B: 8 x uint8_t sub-block multipliers (.x=m0..m3, .y=m4..m7)
};
static_assert(sizeof(PfTile32) == 8960, "PfTile32 must be 8,960 B");

struct alignas(16) PfTile256 {
    uint4 qs[8][64];    // 8,192 B: [j=0..7][r=0..63], signed 4-bit [-7, 7]
    float dA[64];       //   256 B: 1 scale per 256 elements (ZERO As_ma, ZERO mul24!)
};
static_assert(sizeof(PfTile256) == 8448, "PfTile256 must be 8,448 B");

__device__ __forceinline__ int32_t fw40_sdot8(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot8(a, b, c, false);
}

__device__ __forceinline__ int32_t fw40_sdot8_0(int32_t a, int32_t b) {
#if defined(__gfx906__)
    int32_t r;
    __asm__("v_dot8_i32_i4 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return __builtin_amdgcn_sdot8(a, b, 0, false);
#endif
}

__device__ __forceinline__ int32_t fw40_mul24(int32_t a, int32_t b) {
#if defined(__gfx906__)
    int32_t r;
    __asm__("v_mul_i32_i24 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return a * b;
#endif
}

__device__ __forceinline__ int32_t fw40_mad24(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx906__)
    int32_t r;
    __asm__("v_mad_i32_i24 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#else
    return a * b + c;
#endif
}

__device__ __forceinline__ int fw40_rfl(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint64_t fw40_rfl64(uint64_t v) {
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(v))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(v >> 32))));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ Fw40GPtr fw40_uniform_gptr(const uint8_t* p) {
    return reinterpret_cast<Fw40GPtr>(static_cast<uintptr_t>(fw40_rfl64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)))));
}

__device__ __forceinline__ int fw40_pin_v(int v) {
#if defined(__gfx906__)
    __asm__("" : "+v"(v));
#endif
    return v;
}

__device__ __forceinline__ float fw40_h2_lo(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits & 0xFFFFu)));
}

__device__ __forceinline__ float fw40_h2_hi(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits >> 16)));
}

__device__ __forceinline__ uint32_t fw40_pack_h2(float a, float b) {
    const uint16_t ha = __half_as_ushort(__float2half_rn(a));
    const uint16_t hb = __half_as_ushort(__float2half_rn(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

// Zero-LDS Wave64 FWHT-64 * D_64: 2x DPP + 3x ds_swizzle + ONLY 1x ds_bpermute (was 4x ds_bpermute!)
__device__ __forceinline__ float fw40_fwht64_wave(float x, int lane, uint64_t rademacher_mask) {
    if ((rademacher_mask >> lane) & 1ull) x = -x;
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 0xf, 0xf, false));
        x = (lane & 1) ? (p - x) : (x + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 0xf, 0xf, false));
        x = (lane & 2) ? (p - x) : (x + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101f));
        x = (lane & 4) ? (p - x) : (x + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x201f));
        x = (lane & 8) ? (p - x) : (x + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401f));
        x = (lane & 16) ? (p - x) : (x + p);
    }
    {
        const float p = __shfl_xor(x, 32, 64);
        x = (lane & 32) ? (p - x) : (x + p);
    }
    return x * 0.125f;
}

// 0-bpermute 32-lane max: 4x DPP (16-lane) + 1x ds_swizzle(0x401f)
__device__ __forceinline__ float fw40_halfwave32_max(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f)));
    return v;
}

// Ultra-fast 8-elements/lane FWHT-64 * D_64 + Q4_0 quantizer (8 rows simultaneously per Wave64, ZERO ds_bpermute!):
//   Lane b = (lane & 7) owns contiguous elements [8*b .. 8*b + 7] of row (lane >> 3).
//   Outputs:
//     out_word : 8 packed signed 4-bit nibbles for [8*b .. 8*b + 7] (0 shuffles!)
//     out_d    : scale for sub-block 0 (b < 4) or sub-block 1 (b >= 4)
__device__ __forceinline__ void fw40_quant_8x8_q40(
    float (&v)[8], int b, uint32_t& out_word, float& out_d) {
    const uint32_t m8 = static_cast<uint32_t>(kFwhtMask >> (b * 8));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if ((m8 >> i) & 1u) v[i] = -v[i];
    }
    // Stages 0, 1, 2 (strides 1, 2, 4): 100% in-register!
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], c = v[j + 1];
        v[j] = a + c; v[j + 1] = a - c;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j + 0], c0 = v[j + 2];
        const float a1 = v[j + 1], c1 = v[j + 3];
        v[j + 0] = a0 + c0; v[j + 2] = a0 - c0;
        v[j + 1] = a1 + c1; v[j + 3] = a1 - c1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], c = v[j + 4];
        v[j] = a + c; v[j + 4] = a - c;
    }
    // Stages 3, 4 (strides 8, 16): single-cycle DPP!
    const bool b1 = (b & 1) != 0;
    const bool b2 = (b & 2) != 0;
    const bool b4 = (b & 4) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0xb1, 0xf, 0xf, false));
        v[i] = b1 ? (p - v[i]) : (v[i] + p);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v[i]), 0x4e, 0xf, 0xf, false));
        v[i] = b2 ? (p - v[i]) : (v[i] + p);
    }
    // Stage 5 (stride 32 = b ^ 4): 4-cycle ds_swizzle(0x101f), ZERO ds_bpermute!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[i]), 0x101f));
        v[i] = (b4 ? (p - v[i]) : (v[i] + p)) * 0.125f;
    }
    // Per-32-elem max across 4 lanes (b=0..3 and b=4..7): ONLY 2 single-cycle DPPs!
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0xb1, 0xf, 0xf, false)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(am), 0x4e, 0xf, 0xf, false)));

    const bool ok = (am > 0.0f) && isfinite(am);
    out_d = ok ? (am * (1.0f / 7.0f)) : 0.0f;
    const float inv = ok ? (7.0f / am) : 0.0f;
    uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(v[i] * inv);
        qi = qi > 7 ? 7 : (qi < -7 ? -7 : qi);
        word |= static_cast<uint32_t>(qi & 0xF) << (4 * i);
    }
    out_word = word;
}

// Packs 32 contiguous signed 4-bit nibbles from lanes [0..31] (at lane==0) & [32..63] (at lane==32) into uint4.
__device__ __forceinline__ uint4 fw40_pack_wave64_s4_to_u4(int q) {
    uint32_t p = static_cast<uint32_t>(q & 0xF);
    p |= static_cast<uint32_t>(__shfl_down(q & 0xF, 1, 64)) << 4;
    p |= __shfl_down(p, 2, 64) << 8;
    p |= __shfl_down(p, 4, 64) << 16;
    const uint32_t w0 = p;
    const uint32_t w1 = __shfl_down(p, 8, 64);
    const uint32_t w2 = __shfl_down(p, 16, 64);
    const uint32_t w3 = __shfl_down(p, 24, 64);
    return make_uint4(w0, w1, w2, w3);
}

// Quantize one rotated 64-weight row across a Wave64 into two 32-weight Q4_0 sub-blocks (symmetric [-7, 7]):
//   lane 0  receives (pk0, d0) for elements 0..31;
//   lane 32 receives (pk1, d1) for elements 32..63.
__device__ __forceinline__ void fw40_quant_row64_q40(float x_raw, int lane, uint4& out_pk, float& out_d) {
    const float x = fw40_fwht64_wave(x_raw, lane, kFwhtMask);
    const float am = fw40_halfwave32_max(fabsf(x));
    const bool ok = (am > 0.0f) && isfinite(am);
    const float d = ok ? (am * (1.0f / 7.0f)) : 0.0f;
    const float inv = ok ? (7.0f / am) : 0.0f;
    int qi = __float2int_rn(x * inv);
    qi = qi > 7 ? 7 : (qi < -7 ? -7 : qi);
    out_pk = fw40_pack_wave64_s4_to_u4(qi);
    out_d = d;
}

// Unpack 4 prefetched half2 scales (d01, d23, d45, d67) into dW_base = dW_max / 511 + signed 10-bit mw in [-511, 511].
__device__ __forceinline__ void fw40_pack_mw_from_d2(
    const uint32_t (&d2)[4],
    float& out_dbase,
    int32_t (&out_mw_lo)[4],
    uint32_t (&out_mw_hi_pk)[2]) {
    float df[8];
    df[0] = fw40_h2_lo(d2[0]); df[1] = fw40_h2_hi(d2[0]);
    df[2] = fw40_h2_lo(d2[1]); df[3] = fw40_h2_hi(d2[1]);
    df[4] = fw40_h2_lo(d2[2]); df[5] = fw40_h2_hi(d2[2]);
    df[6] = fw40_h2_lo(d2[3]); df[7] = fw40_h2_hi(d2[3]);

    float dmax = fmaxf(fmaxf(fabsf(df[0]), fabsf(df[1])), fmaxf(fabsf(df[2]), fabsf(df[3])));
    dmax       = fmaxf(dmax, fmaxf(fmaxf(fabsf(df[4]), fabsf(df[5])), fmaxf(fabsf(df[6]), fabsf(df[7]))));

    const bool  ok  = (dmax > 0.0f) && isfinite(dmax);
    out_dbase       = ok ? (dmax * (1.0f / 511.0f)) : 0.0f;
    const float inv = ok ? (511.0f / dmax) : 0.0f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int m = __float2int_rn(df[s] * inv);
        out_mw_lo[s] = m > 511 ? 511 : (m < -511 ? -511 : m);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int m0 = __float2int_rn(df[4 + 2 * p + 0] * inv);
        int m1 = __float2int_rn(df[4 + 2 * p + 1] * inv);
        m0 = m0 > 511 ? 511 : (m0 < -511 ? -511 : m0);
        m1 = m1 > 511 ? 511 : (m1 < -511 ? -511 : m1);
        out_mw_hi_pk[p] = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(m0))) |
                          (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(m1))) << 16);
    }
}

// Quantize 4 x 64 floats held in registers (v[0..3]) for one token across Wave64 -> PfTile32 slot r.
__device__ __forceinline__ void fw40_quant_tok_to_pftile32(
    const float (&v_raw)[4], int lane, PfTile32& tile, int r) {
    float v[4];
    float am_sub[4];
    float am_256 = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float x = fw40_fwht64_wave(v_raw[s], lane, kFwhtMask);
        v[s] = x;
        am_sub[s] = fw40_halfwave32_max(fabsf(x));
        am_256 = fmaxf(am_256, fmaxf(am_sub[s], __shfl_xor(am_sub[s], 32, 64)));
    }
    const bool  ok256   = (am_256 > 0.0f) && isfinite(am_256);
    const float d_base  = ok256 ? (am_256 / (7.0f * 255.0f)) : 0.0f;
    const float inv_max = ok256 ? (255.0f / am_256) : 0.0f;
    uint32_t pk_lo = 0u, pk_hi = 0u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int m = ok256 ? __float2int_rn(am_sub[s] * inv_max) : 0;
        if (am_sub[s] > 0.0f && m < 1) m = 1;
        if (m > 255) m = 255;
        const int m_peer = __shfl_xor(m, 32, 64);
        if (s < 2) {
            pk_lo |= static_cast<uint32_t>(m)      << (16 * s + 0);
            pk_lo |= static_cast<uint32_t>(m_peer) << (16 * s + 8);
        } else {
            pk_hi |= static_cast<uint32_t>(m)      << (16 * (s - 2) + 0);
            pk_hi |= static_cast<uint32_t>(m_peer) << (16 * (s - 2) + 8);
        }
        const float d_eff = d_base * static_cast<float>(m);
        const float inv   = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        int qi = __float2int_rn(v[s] * inv);
        qi = qi > 7 ? 7 : (qi < -7 ? -7 : qi);
        const uint4 pk = fw40_pack_wave64_s4_to_u4(qi);
        if (lane == 0)  tile.qs[s * 2 + 0][r] = pk;
        if (lane == 32) tile.qs[s * 2 + 1][r] = pk;
    }
    if (lane == 0) {
        tile.dA_base[r] = d_base;
        tile.qs_u8[r]   = make_uint2(pk_lo, pk_hi);
    }
}

// Quantize 4 x 64 floats (v_raw[0..3]) for one token across Wave64 -> PfTile256 slot r (1 scale/256).
__device__ __forceinline__ void fw40_quant_tok_to_pftile256(
    const float (&v_raw)[4], int lane, PfTile256& tile, int r) {
    float v[4];
    float am_256 = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float x = fw40_fwht64_wave(v_raw[s], lane, kFwhtMask);
        v[s] = x;
        am_256 = fmaxf(am_256, fabsf(x));
    }
    am_256 = fw40_halfwave32_max(am_256);
    am_256 = fmaxf(am_256, __shfl_xor(am_256, 32, 64));
    const bool  ok  = (am_256 > 0.0f) && isfinite(am_256);
    const float d   = ok ? (am_256 * (1.0f / 7.0f)) : 0.0f;
    const float inv = ok ? (7.0f / am_256) : 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int qi = __float2int_rn(v[s] * inv);
        qi = qi > 7 ? 7 : (qi < -7 ? -7 : qi);
        const uint4 pk = fw40_pack_wave64_s4_to_u4(qi);
        if (lane == 0)  tile.qs[s * 2 + 0][r] = pk;
        if (lane == 32) tile.qs[s * 2 + 1][r] = pk;
    }
    if (lane == 0) tile.dA[r] = d;
}

struct SmemFw40_128x128_B256 {
    alignas(16) uint32_t As[2][16][128];    // 16,384 B
    alignas(16) uint32_t Bs[2][16][128];    // 16,384 B
    alignas(16) int32_t  Bs_mw[2][4][128];  //  4,096 B
    alignas(16) float    Bs_db[2][128];     //  1,024 B
    alignas(16) float    As_db[2][128];     //  1,024 B
};
static_assert(sizeof(SmemFw40_128x128_B256) <= 65536, "SmemFw40_128x128_B256 must fit 64 KB");

// ============================================================================
// Shared Dense/MoE W4A4 GEMM LDS layouts (BLK_A = 32)
// ============================================================================
struct SmemFw40_64x128 {
    alignas(16) uint32_t As[2][16][64];    //  8,192 B
    alignas(16) uint32_t Bs[2][16][128];   // 16,384 B
    alignas(16) int32_t  Bs_mw[2][4][128]; //  4,096 B
    alignas(16) int32_t  As_ma[2][4][64];  //  2,048 B
    alignas(16) float    Bs_db[2][128];    //  1,024 B
    alignas(16) float    As_db[2][64];     //    512 B
};
static_assert(sizeof(SmemFw40_64x128) <= 32768, "SmemFw40_64x128 must fit 2 blk/CU (<= 32 KB)");

struct SmemFw40_128x128 {
    alignas(16) uint32_t As[2][16][128];    // 16,384 B
    alignas(16) uint32_t Bs[2][16][128];    // 16,384 B
    alignas(16) int32_t  Bs_mw[2][4][128];  //  4,096 B
    alignas(16) int32_t  As_ma[2][4][128];  //  4,096 B
    alignas(16) float    Bs_db[2][128];     //  1,024 B
    alignas(16) float    As_db[2][128];     //  1,024 B
};
static_assert(sizeof(SmemFw40_128x128) <= 65536, "SmemFw40_128x128 must fit 64 KB (1 blk/CU)");

}  // namespace strata::kernels::gfx906_fwht_q40

#endif  // defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)
