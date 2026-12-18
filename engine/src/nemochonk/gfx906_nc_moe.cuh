// engine/src/nemochonk/gfx906_nc_moe.cuh
// Standalone MI50 (gfx906) Wave64 0-Spill Shortcut Latent MoE (512 choose 10, MXFP4 x Q8_0).
//
// Matches Mistral5-NemoChonk-Preview (`moe.py`, `mlp.py`, `mxfp4_routed_experts.py`, `model.py`) verbatim:
//   - 28 trunk MoE layers + 1 MTP MoE layer (`mtp_layers.0`), `num_experts = 512`, `topk = 10`
//   - Latent dim = 768, expert hidden dim = 4096, `routed_scale = 3.16f`, `clamp_scale = 16.0f`
//   - Wave64 BF16 Router GEMV (`gate [512, 3072]` FP32 accum) + pure-register Wave64 `sigmoid_bias_topk`
//     (`bias_space = "score"`: `keys = sigmoid(logits) + router_biases`, exact smaller-ID tie-break,
//     `weights = sigmoid(logits[topk]) / sum * 3.16f`)
//   - In-place 64-row SoA (`SoA64`) `block_mxfp4` repacker (`+0 B` VRAM, 64-byte aligned 1,088 B tiles:
//     `e[64]` + `qs[64]` 16B coalesced `global_load_dwordx4 slc`)
//   - Exact 6-op `v_perm_b32` 4-nibble E2M1x2 unpack -> 1-cycle `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`)
//     matching `strata::quant` `dot_mxfp4_q8_0` (`NC_MXFP4_NIBBLE_SPLIT_HALF`, `e8m0_to_fp32_half`)
//   - Fused `w1 [4096, 768]` + `ClampedReLU2(16.0)` + 32-lane DPP `Q8_0` quantize (0 LDS, 0 B spill)
//   - Split-K (`NW=4`) `w2 [768, 4096]` -> deterministic per-pair latent outputs
//   - Fused deterministic weighted combine (VRAM hits + H2D CPU misses) + `routed_expert_norm` RMSNorm(768)
//   - Multi-token expert grouping (`MT = 1, 2, 4, 8`) for decode, MTP verify (`T=1..8`), and prefill!
//
// Opt-out env flag: STRATA_NC_MOE_SOA64=0 (falls back to raw AoS block_mxfp4 GPU kernels).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "nc_format.h"

namespace nc_moe {

// ============================================================================
// Constants & Structures
// ============================================================================
constexpr int kHiddenDim       = nc::NC_DIM;                // 3072
constexpr int kNumExperts      = nc::NC_MOE_NUM_EXPERTS;    // 512
constexpr int kTopK            = nc::NC_MOE_TOPK;           // 10
constexpr int kLatentDim       = nc::NC_MOE_LATENT_DIM;     // 768
constexpr int kExpertHidden    = nc::NC_MOE_EXPERT_HIDDEN;  // 4096
constexpr int kLatentBlocks    = kLatentDim / 32;           // 24
constexpr int kHiddenBlocks    = kExpertHidden / 32;        // 128
constexpr float kClampScale    = 16.0f;
constexpr float kInvClampScale = 1.0f / 16.0f;
constexpr float kRoutedScale   = 3.16f;
constexpr float kRmsEps        = 1e-5f;

constexpr size_t kSoa64TileBytes = 64u * nc::NC_MXFP4_BLOCK_BYTES; // 1,088 B (64-byte aligned!)
constexpr size_t kExpertW1Bytes  = nc::NC_EXPERT_W1_BYTES;         // 1,671,168 B
constexpr size_t kExpertW2Bytes  = nc::NC_EXPERT_W2_BYTES;         // 1,671,168 B
constexpr size_t kExpertBytes    = nc::NC_EXPERT_BYTES;            // 3,342,336 B

static_assert(kSoa64TileBytes == 1088u && (kSoa64TileBytes % 64u) == 0u, "SoA64 tile must be 64B aligned");
static_assert((kExpertHidden / 64u) * kLatentBlocks * kSoa64TileBytes == kExpertW1Bytes, "w1 SoA64 size match");
static_assert((kLatentDim / 64u) * kHiddenBlocks * kSoa64TileBytes == kExpertW2Bytes, "w2 SoA64 size match");

// Raw 17-byte GGML/Strata block_mxfp4 (split-half nibble order)
struct __attribute__((packed)) NcBlockMxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(NcBlockMxfp4) == 17, "NcBlockMxfp4 must be 17 bytes");

// Raw 34-byte GGML/Strata block_q8_0 (used for CPU AVX2 dot_mxfp4_q8_0)
struct __attribute__((packed)) NcBlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(NcBlockQ8_0) == 34, "NcBlockQ8_0 must be 34 bytes");

// 36-byte 4-byte-aligned GPU activation block (d holds exact FP16-rounded float for bit-exact CPU parity)
struct alignas(4) NcQ8_0Gpu {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(NcQ8_0Gpu) == 36, "NcQ8_0Gpu must be 36 bytes");

// Grouped tile descriptor: up to 8 tokens sharing one VRAM expert slot
struct NcMoeTile {
    int32_t slot;        // VRAM slot index (0 .. num_slots-1)
    int32_t count;       // 1..8 active tokens in this tile
    int32_t tok_idx[8];  // token index in [0..T-1]
    int32_t pair_idx[8]; // output pair index in [0..T*10-1]
};

#define NC_MOE_AS_GLOBAL __attribute__((address_space(1)))
#define NC_MOE_AS_CONST  __attribute__((address_space(4)))

typedef uint32_t u32x4_a4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
using GPtr  = const NC_MOE_AS_GLOBAL uint8_t*;
using CPtr  = const NC_MOE_AS_CONST NcQ8_0Gpu*;

inline bool moe_soa64_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_SOA64");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// Plan A precision upgrade: full 8-bit unsigned [0, 255] + FP32 scale for ClampedReLU2(16.0)
// and FP32 scale for latent_in (eliminates 7-bit waste & FP16 scale underflow).
// Opt-out env flag: STRATA_NC_MOE_U8_ACT=0 restores legacy [0, 127] + FP16 scale.
inline bool moe_u8_act_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_U8_ACT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// ============================================================================
// gfx906 Device Helpers (0-spill, self-contained)
// ============================================================================
__device__ __forceinline__ GPtr moe_uniform_gptr(const uint8_t* p) {
    const uint64_t v  = (uint64_t)(uintptr_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return (GPtr)(uintptr_t)(((uint64_t)hi << 32) | lo);
}

__device__ __forceinline__ CPtr moe_uniform_cptr(const NcQ8_0Gpu* p) {
    const uint64_t v  = (uint64_t)(uintptr_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return (CPtr)(uintptr_t)(((uint64_t)hi << 32) | lo);
}

__device__ __forceinline__ u32x4_a16 moe_nt_u4(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(reinterpret_cast<const NC_MOE_AS_GLOBAL u32x4_a16*>(base + byte_off));
}

__device__ __forceinline__ uint8_t moe_nt_u8(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(base + byte_off);
}

__device__ __forceinline__ int moe_sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// Exact 6-op E2M1x2 unpack of 4 nibbles (in low nibbles of each byte of `nib4_raw`) -> 4 signed int8 in int32:
// kvalues_fp4[0..15] = {0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12}
// Verified exact for all 16 nibble values including -0.0 (nibble 8 -> 0).
__device__ __forceinline__ int moe_mxfp4_unpack4(uint32_t nib4_raw) {
    const uint32_t idx = nib4_raw & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    const uint32_t s   = (nib4_raw >> 3) & 0x01010101u;
    const uint32_t m   = (s << 8) - s;
    return (int)((neg & m) | (pos & ~m));
}

// Exact match to ggml/Strata `e8m0_to_fp32_half(uint8_t e)` = 0.5 * 2^(e - 127)
__device__ __forceinline__ float moe_e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    return __uint_as_float(bits);
}

template <int CTRL>
__device__ __forceinline__ float moe_dpp_f32(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xf, 0xf, false));
}

template <int CTRL>
__device__ __forceinline__ uint32_t moe_dpp_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_mov_dpp((int)v, CTRL, 0xf, 0xf, false);
}

__device__ __forceinline__ float moe_w64_sum_f32(float v) {
    v += moe_dpp_f32<0xb1>(v);
    v += moe_dpp_f32<0x4e>(v);
    v += moe_dpp_f32<0x141>(v);
    v += moe_dpp_f32<0x140>(v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x142, 0xa, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x143, 0xc, 0xf, true));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}

__device__ __forceinline__ float moe_w32_max_f32(float v, int lane64) {
    v = fmaxf(v, moe_dpp_f32<0xb1>(v));
    v = fmaxf(v, moe_dpp_f32<0x4e>(v));
    v = fmaxf(v, moe_dpp_f32<0x141>(v));
    v = fmaxf(v, moe_dpp_f32<0x140>(v));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? r0 : r1;
}

__device__ __forceinline__ float moe_clamped_relu2(float x) {
    const float c = kClampScale * tanhf(x * kInvClampScale);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// ============================================================================
// Kernel 1: Wave64 BF16 Router GEMV (`gate [512, 3072]` -> FP32 logits [T, 512])
// Also reusable for `down_proj [768, 3072]` and `up_proj [3072, 768]` (n_in % 256 == 0).
// ============================================================================
template <int NT>
__device__ __forceinline__ void moe_bf16_eval4_r1(
    uint32_t w01, uint32_t w23, const float4* __restrict__ x4_it, int64_t ldx4, int l2, int trem, float (&acc)[NT]) {
    const float f0 = __uint_as_float(w01 << 16);
    const float f1 = __uint_as_float(w01 & 0xffff0000u);
    const float f2 = __uint_as_float(w23 << 16);
    const float f3 = __uint_as_float(w23 & 0xffff0000u);
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (k < trem) {
            const float4 xv = (x4_it + (size_t)k * (size_t)ldx4)[l2];
            float a = acc[k];
            a = fmaf(f0, xv.x, a);
            a = fmaf(f1, xv.y, a);
            a = fmaf(f2, xv.z, a);
            a = fmaf(f3, xv.w, a);
            acc[k] = a;
        }
    }
}

template <int NT, int NW>
__global__ void __launch_bounds__(64 * NW, 4) nc_moe_bf16_gemv_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy,
    const float* __restrict__ add_residual, int64_t ldr, // nullable (for up_proj + shared_output)
    int n_out, int n_in, int total_tok) {
    const int tid  = (int)threadIdx.x;
    const int l    = tid & 63;
    const int w_id = (NW > 1) ? __builtin_amdgcn_readfirstlane(tid >> 6) : 0;
    const int row  = (int)blockIdx.x;
    const int t0   = (int)blockIdx.y * NT;
    const int trem = min(NT, total_tok - t0);
    if (row >= n_out || trem <= 0) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t0 * (size_t)ldx);
    const int64_t ldx4 = ldx >> 2;
    const int l2 = l << 1;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    // 512-element chunks (8 bf16 = 16B per lane x 64 lanes = 512 elements)
    const int n_it512 = n_in >> 9;
    const u32x4_a4* w4 = reinterpret_cast<const u32x4_a4*>(w + (size_t)row * (size_t)n_in) + l;
    for (int it = w_id; it < n_it512; it += NW) {
        const u32x4_a4 wv = __builtin_nontemporal_load(w4 + (size_t)it * 64);
        const float4* x4_it = x4 + (it << 7);
        moe_bf16_eval4_r1<NT>(wv[0], wv[1], x4_it,     ldx4, l2, trem, acc);
        moe_bf16_eval4_r1<NT>(wv[2], wv[3], x4_it + 1, ldx4, l2, trem, acc);
    }
    // Remainder 256 elements (for n_in = 768 = 512 + 256!)
    const int rem_start = n_it512 << 9;
    if (rem_start < n_in && w_id == 0) {
        const int rem_elems = n_in - rem_start; // 256
        if (l * 4 < rem_elems) {
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t)row * (size_t)n_in + rem_start);
            const uint32_t w01 = w2[l * 2 + 0];
            const uint32_t w23 = w2[l * 2 + 1];
            const float4* x4_rem = x4 + (rem_start >> 2);
            moe_bf16_eval4_r1<NT>(w01, w23, x4_rem, ldx4, l, trem, acc);
        }
    }

    __shared__ float s_part[(NW > 1) ? NW : 1][NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float s = moe_w64_sum_f32(acc[k]);
        if constexpr (NW == 1) {
            if (l == 0 && k < trem) {
                float v = s;
                if (add_residual) v += add_residual[(size_t)(t0 + k) * (size_t)ldr + row];
                y[(size_t)(t0 + k) * (size_t)ldy + row] = v;
            }
        } else {
            if (l == 0) s_part[w_id][k] = s;
        }
    }
    if constexpr (NW > 1) {
        __syncthreads();
        if (w_id == 0 && l < trem) {
            float s = s_part[0][l];
#pragma unroll
            for (int j = 1; j < NW; ++j) s += s_part[j][l];
            if (add_residual) s += add_residual[(size_t)(t0 + l) * (size_t)ldr + row];
            y[(size_t)(t0 + l) * (size_t)ldy + row] = s;
        }
    }
}

// ============================================================================
// Kernel 2: Pure-Register Wave64 `sigmoid_bias_topk` (512 choose 10, 0 B LDS, 0 B spill)
// Exact match to `moe.py` `_sigmoid_bias_topk_kernel` (`bias_space = "score"`):
//   sig[e]     = 1 / (1 + exp(-logits[e]))
//   key[e]     = sig[e] + router_biases[e]   (NaN -> +inf)
//   tie-break  = smaller expert index e wins
//   weights[k] = sig[topk_ids[k]] / sum(sig[topk_ids]) * routed_scale (3.16f)
// ============================================================================
__device__ __forceinline__ void moe_w64_max_pair(uint32_t& hi, uint32_t& lo) {
    auto step = [&](uint32_t ohi, uint32_t olo) {
        const bool better = (ohi > hi) || (ohi == hi && olo > lo);
        if (better) { hi = ohi; lo = olo; }
    };
    step(moe_dpp_u32<0xb1>(hi), moe_dpp_u32<0xb1>(lo));
    step(moe_dpp_u32<0x4e>(hi), moe_dpp_u32<0x4e>(lo));
    step((uint32_t)__builtin_amdgcn_ds_swizzle((int)hi, 0x101f),
         (uint32_t)__builtin_amdgcn_ds_swizzle((int)lo, 0x101f));
    step((uint32_t)__builtin_amdgcn_ds_swizzle((int)hi, 0x201f),
         (uint32_t)__builtin_amdgcn_ds_swizzle((int)lo, 0x201f));
    step((uint32_t)__builtin_amdgcn_ds_swizzle((int)hi, 0x401f),
         (uint32_t)__builtin_amdgcn_ds_swizzle((int)lo, 0x401f));
    const uint32_t hi0 = (uint32_t)__builtin_amdgcn_readlane((int)hi, 0);
    const uint32_t lo0 = (uint32_t)__builtin_amdgcn_readlane((int)lo, 0);
    const uint32_t hi1 = (uint32_t)__builtin_amdgcn_readlane((int)hi, 32);
    const uint32_t lo1 = (uint32_t)__builtin_amdgcn_readlane((int)lo, 32);
    const bool take1 = (hi1 > hi0) || (hi1 == hi0 && lo1 > lo0);
    hi = take1 ? hi1 : hi0;
    lo = take1 ? lo1 : lo0;
}

__global__ void __launch_bounds__(64, 8) nc_moe_sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,       // [T, 512]
    const float* __restrict__ router_bias,  // [512] (nullable -> 0)
    int32_t* __restrict__ topk_ids,         // [T, 10]
    float*   __restrict__ topk_weights,     // [T, 10]
    int n_tok,
    float routed_scale) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int lane = (int)threadIdx.x; // 0..63

    const float* lrow = logits + (size_t)tok * kNumExperts;
    uint32_t keys_hi[8];
    float    sigs[8];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane + (j << 6);
        const float lg  = lrow[e];
        const float sig = 1.0f / (1.0f + expf(-lg));
        const float b   = router_bias ? router_bias[e] : 0.0f;
        float k = sig + b;
        if (isnan(k)) k = INFINITY;
        const uint32_t u = __float_as_uint(k);
        // Exact match to moe.py int32 sign-magnitude -> monotone uint32
        keys_hi[j] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        sigs[j]    = sig;
    }

    int32_t my_top_id = 0;
    float   my_top_w  = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        uint32_t best_hi = 0u;
        uint32_t best_lo = 0u;
        int best_j = -1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t kh = keys_hi[j];
            const uint32_t kl = (uint32_t)(511 - (lane + (j << 6)));
            if (best_j < 0 || kh > best_hi || (kh == best_hi && kl > best_lo)) {
                best_hi = kh;
                best_lo = kl;
                best_j  = j;
            }
        }
        uint32_t win_hi = best_hi;
        uint32_t win_lo = best_lo;
        moe_w64_max_pair(win_hi, win_lo);

        const int win_e    = 511 - (int)win_lo;
        const int win_lane = win_e & 63;
        const int win_j    = win_e >> 6;
        float cand_sig = 0.0f;
        if (lane == win_lane) {
            // Pick sig[win_j] and mark consumed with 0 (lower than any valid key including -inf=0x007fffff)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j == win_j) {
                    cand_sig   = sigs[j];
                    keys_hi[j] = 0u;
                }
            }
        }
        const float win_sig = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, cand_sig), win_lane));
        if (lane == k) {
            my_top_id = win_e;
            my_top_w  = win_sig;
        }
    }

    const float w_sum = moe_w64_sum_f32((lane < kTopK) ? my_top_w : 0.0f);
    if (lane < kTopK) {
        topk_ids[(size_t)tok * kTopK + lane]     = my_top_id;
        topk_weights[(size_t)tok * kTopK + lane] = (w_sum > 0.0f) ? (my_top_w / w_sum * routed_scale) : 0.0f;
    }
}

// ============================================================================
// Kernel 3: Quantize Latent FP32 [T, 768] -> NcQ8_0Gpu [T, 24] (+ optional NcBlockQ8_0 [T, 24] for CPU)
// 256 threads = 8 32-lane sub-waves, 3 blocks per sub-wave = 24 blocks = 768 elems.
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_moe_quantize_latent_q8_kernel(
    const float* __restrict__ x_f32,          // [T, 768]
    NcQ8_0Gpu*   __restrict__ out_gpu_q8,     // [T, 24] (nullable)
    NcBlockQ8_0* __restrict__ out_cpu_q8,     // [T, 24] (nullable)
    int n_tok,
    int use_fp32_scale) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int tid    = (int)threadIdx.x;
    const int lane64 = tid & 63;
    const int lane32 = tid & 31;
    const int subw32 = tid >> 5; // 0..7

    const float* xrow = x_f32 + (size_t)tok * kLatentDim;
    NcQ8_0Gpu*   grow = out_gpu_q8 ? (out_gpu_q8 + (size_t)tok * kLatentBlocks) : nullptr;
    NcBlockQ8_0* crow = out_cpu_q8 ? (out_cpu_q8 + (size_t)tok * kLatentBlocks) : nullptr;

#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int blk = subw32 * 3 + b;
        const float v = xrow[blk * 32 + lane32];
        const float amax = moe_w32_max_f32(fabsf(v), lane64);
        const float d_raw = amax * (1.0f / 127.0f);
        if (use_fp32_scale) {
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            if (grow) {
                grow[blk].qs[lane32] = (int8_t)q;
                if (lane32 == 0) grow[blk].d = d_raw;
            }
            if (crow) {
                const __half dh = __float2half_rn(d_raw);
                crow[blk].qs[lane32] = (int8_t)q;
                if (lane32 == 0) crow[blk].d = *reinterpret_cast<const uint16_t*>(&dh);
            }
        } else {
            const __half dh   = __float2half_rn(d_raw);
            const float d_f16 = __half2float(dh);
            const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            if (grow) {
                grow[blk].qs[lane32] = (int8_t)q;
                if (lane32 == 0) grow[blk].d = d_f16;
            }
            if (crow) {
                crow[blk].qs[lane32] = (int8_t)q;
                if (lane32 == 0) crow[blk].d = *reinterpret_cast<const uint16_t*>(&dh);
            }
        }
    }
}

// ============================================================================
// Kernel 4: Repack Raw AoS block_mxfp4 -> 64-Row SoA (`SoA64`, +0 B VRAM, 0 B spill)
// Each 64-row x 32-col tile = 1,088 B (64B aligned):
//   [+0..+63]   : uint8_t e[64]
//   [+64..+1087]: uint4   qs[64]  (16B per lane, 100% coalesced global_load_dwordx4 slc)
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_moe_repack_mxfp4_soa64_kernel(
    const uint8_t* __restrict__ src_aos,
    uint8_t*       __restrict__ dst_soa64,
    int n_rows, int nb) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int tot = n_rows * nb;
    if (idx >= tot) return;
    const int row = idx / nb;
    const int kb  = idx - row * nb;
    const int rt  = row >> 6;
    const int l   = row & 63;

    const uint8_t* sp = src_aos + (size_t)idx * 17u;
    uint8_t* tp = dst_soa64 + ((size_t)rt * (size_t)nb + (size_t)kb) * kSoa64TileBytes;
    tp[l] = sp[0];

    // Read 16 unaligned bytes into 4 uint32s and write aligned uint4
    uint32_t q0, q1, q2, q3;
    __builtin_memcpy(&q0, sp + 1,  4);
    __builtin_memcpy(&q1, sp + 5,  4);
    __builtin_memcpy(&q2, sp + 9,  4);
    __builtin_memcpy(&q3, sp + 13, 4);
    reinterpret_cast<uint4*>(tp + 64u)[l] = make_uint4(q0, q1, q2, q3);
}

// Repack one full expert (w1 [4096, 768] + w2 [768, 4096]) from AoS -> SoA64 in 1 launch!
__global__ void __launch_bounds__(256, 4) nc_moe_repack_expert_soa64_kernel(
    const uint8_t* __restrict__ src_expert_aos,
    uint8_t*       __restrict__ dst_expert_soa64) {
    // w1: 4096 * 24 = 98,304 blocks; w2: 768 * 128 = 98,304 blocks (EXACT SAME BLOCK COUNT!)
    constexpr int kHalfBlocks = kExpertHidden * kLatentBlocks; // 98,304
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= 2 * kHalfBlocks) return;

    const bool is_w2 = (idx >= kHalfBlocks);
    const int loc    = is_w2 ? (idx - kHalfBlocks) : idx;
    const int nb     = is_w2 ? kHiddenBlocks : kLatentBlocks;
    const int row    = loc / nb;
    const int kb     = loc - row * nb;
    const int rt     = row >> 6;
    const int l      = row & 63;

    const uint8_t* sp = src_expert_aos + (is_w2 ? kExpertW1Bytes : 0u) + (size_t)loc * 17u;
    uint8_t* tp = dst_expert_soa64 + (is_w2 ? kExpertW1Bytes : 0u)
                + ((size_t)rt * (size_t)nb + (size_t)kb) * kSoa64TileBytes;
    tp[l] = sp[0];
    uint32_t q0, q1, q2, q3;
    __builtin_memcpy(&q0, sp + 1,  4);
    __builtin_memcpy(&q1, sp + 5,  4);
    __builtin_memcpy(&q2, sp + 9,  4);
    __builtin_memcpy(&q3, sp + 13, 4);
    reinterpret_cast<uint4*>(tp + 64u)[l] = make_uint4(q0, q1, q2, q3);
}

// ============================================================================
// Kernel 5: Wave64 0-Spill Grouped SoA64 MXFP4 W1 + ClampedReLU2(16.0) + Q8_0 Quant
// Grid: (64 row_tiles, n_tiles), Block: 64 (1 Wave64, 0 B LDS, 0 B spill!)
// ============================================================================
template <int MT, bool U8_ACT = false>
__device__ __forceinline__ void moe_mxfp4_dot_block_mt(
    const u32x4_a16& qs, float scale_w,
    const CPtr (&xptrs)[MT], int kb, int count, float (&acc)[MT]) {
    // Low nibbles -> elems 0..15
    const int w0 = moe_mxfp4_unpack4(qs[0]);
    const int w1 = moe_mxfp4_unpack4(qs[1]);
    const int w2 = moe_mxfp4_unpack4(qs[2]);
    const int w3 = moe_mxfp4_unpack4(qs[3]);

    int wsum = 0;
    if constexpr (U8_ACT) {
        wsum = moe_sdot4(w0, 0x01010101, 0);
        wsum = moe_sdot4(w1, 0x01010101, wsum);
        wsum = moe_sdot4(w2, 0x01010101, wsum);
        wsum = moe_sdot4(w3, 0x01010101, wsum);
    }

    int dot_lo[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < count) {
            const NC_MOE_AS_CONST int* xq = reinterpret_cast<const NC_MOE_AS_CONST int*>(xptrs[m][kb].qs);
            int d = moe_sdot4(w0, xq[0], 0);
            d     = moe_sdot4(w1, xq[1], d);
            d     = moe_sdot4(w2, xq[2], d);
            d     = moe_sdot4(w3, xq[3], d);
            dot_lo[m] = d;
        } else {
            dot_lo[m] = 0;
        }
    }

    // High nibbles -> elems 16..31 (reuse same 4 unpack VGPRs!)
    const int w4 = moe_mxfp4_unpack4(qs[0] >> 4);
    const int w5 = moe_mxfp4_unpack4(qs[1] >> 4);
    const int w6 = moe_mxfp4_unpack4(qs[2] >> 4);
    const int w7 = moe_mxfp4_unpack4(qs[3] >> 4);

    int wbias = 0;
    if constexpr (U8_ACT) {
        wsum  = moe_sdot4(w4, 0x01010101, wsum);
        wsum  = moe_sdot4(w5, 0x01010101, wsum);
        wsum  = moe_sdot4(w6, 0x01010101, wsum);
        wsum  = moe_sdot4(w7, 0x01010101, wsum);
        wbias = wsum * 128;
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < count) {
            const NC_MOE_AS_CONST int* xq = reinterpret_cast<const NC_MOE_AS_CONST int*>(xptrs[m][kb].qs);
            int d = moe_sdot4(w4, xq[4], dot_lo[m] + wbias);
            d     = moe_sdot4(w5, xq[5], d);
            d     = moe_sdot4(w6, xq[6], d);
            d     = moe_sdot4(w7, xq[7], d);
            const float xd = xptrs[m][kb].d;
            acc[m] = fmaf(scale_w * xd, (float)d, acc[m]);
        }
    }
}

template <int MT, bool U8_ACT = false>
__global__ void __launch_bounds__(64, 4) nc_moe_w1_act_q8_soa64_kernel(
    const uint8_t*    __restrict__ vram_pool,    // [num_slots, kExpertBytes] SoA64
    const NcQ8_0Gpu*  __restrict__ x_latent_q8,  // [T, 24]
    const NcMoeTile*  __restrict__ tiles,        // [n_tiles]
    NcQ8_0Gpu*        __restrict__ h_mid_q8,     // [T*10, 128]
    int n_tiles) {
    const int rt  = (int)blockIdx.x; // 0..63 (64 rows per tile -> 4096 rows)
    const int tid = (int)blockIdx.y;
    if (tid >= n_tiles) return;
    const int l = (int)threadIdx.x;  // 0..63

    const int slot  = __builtin_amdgcn_readfirstlane(tiles[tid].slot);
    const int count = __builtin_amdgcn_readfirstlane(tiles[tid].count);
    const GPtr w_rt = moe_uniform_gptr(
        vram_pool + (size_t)slot * kExpertBytes + (size_t)rt * (size_t)kLatentBlocks * kSoa64TileBytes);

    CPtr xptrs[MT];
    int  pidx[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int tk = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].tok_idx[m]) : 0;
        xptrs[m] = moe_uniform_cptr(x_latent_q8 + (size_t)tk * kLatentBlocks);
        pidx[m]  = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].pair_idx[m]) : 0;
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint8_t   e_cur  = moe_nt_u8(w_rt, (uint32_t)l);
    u32x4_a16 qs_cur = moe_nt_u4(w_rt, 64u + (uint32_t)(l << 4));
    for (int kb = 0; kb < kLatentBlocks; ++kb) {
        uint8_t   e_nxt  = 0;
        u32x4_a16 qs_nxt = {};
        if (kb + 1 < kLatentBlocks) {
            const uint32_t noff = (uint32_t)(kb + 1) * (uint32_t)kSoa64TileBytes;
            e_nxt  = moe_nt_u8(w_rt, noff + (uint32_t)l);
            qs_nxt = moe_nt_u4(w_rt, noff + 64u + (uint32_t)(l << 4));
        }
        const float scale_w = moe_e8m0_to_fp32_half(e_cur);
        // W1 input x_latent_q8 is always signed symmetric int8 [-127, 127] (only W2 input h_mid_q8 uses U8_ACT!)
        moe_mxfp4_dot_block_mt<MT, false>(qs_cur, scale_w, xptrs, kb, count, acc);
        e_cur  = e_nxt;
        qs_cur = qs_nxt;
    }

    // Fused ClampedReLU2(16.0) + 32-lane DPP quantize (lanes 0..31 -> blk 2*rt, 32..63 -> 2*rt+1)
    const int half_blk = (rt << 1) + (l >> 5);
    const int l32      = l & 31;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < count) {
            const float a     = moe_clamped_relu2(acc[m]);
            const float amax  = moe_w32_max_f32(a, l);
            NcQ8_0Gpu* dst = h_mid_q8 + (size_t)pidx[m] * kHiddenBlocks + half_blk;
            if constexpr (U8_ACT) {
                const float d   = amax * (1.0f / 255.0f);
                const float inv = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
                int q = __float2int_rn(a * inv);
                q = q < 0 ? 0 : (q > 255 ? 255 : q);
                dst->qs[l32] = (int8_t)(q - 128);
                if (l32 == 0) dst->d = d;
            } else {
                const __half dh   = __float2half_rn(amax * (1.0f / 127.0f));
                const float d_f16 = __half2float(dh);
                const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
                int q = __float2int_rn(a * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                dst->qs[l32] = (int8_t)q;
                if (l32 == 0) dst->d = d_f16;
            }
        }
    }
}

// ============================================================================
// Kernel 6: Wave64 0-Spill Grouped SoA64 MXFP4 W2 (Split-K NW=4, 256 threads)
// Grid: (12 row_tiles, n_tiles), Block: 256 (4 Wave64s along K=4096 -> 32 blocks/wave)
// ============================================================================
template <int MT, bool U8_ACT = false>
__global__ void __launch_bounds__(256, 2) nc_moe_w2_soa64_kernel(
    const uint8_t*    __restrict__ vram_pool,    // [num_slots, kExpertBytes] SoA64
    const NcQ8_0Gpu*  __restrict__ h_mid_q8,     // [T*10, 128]
    const NcMoeTile*  __restrict__ tiles,        // [n_tiles]
    float*            __restrict__ pair_out,     // [T*10, 768]
    int n_tiles) {
    constexpr int NW = 4;
    const int rt   = (int)blockIdx.x; // 0..11 (12 x 64 = 768 rows)
    const int tid  = (int)blockIdx.y;
    if (tid >= n_tiles) return;
    const int t    = (int)threadIdx.x;
    const int l    = t & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(t >> 6); // 0..3

    const int slot  = __builtin_amdgcn_readfirstlane(tiles[tid].slot);
    const int count = __builtin_amdgcn_readfirstlane(tiles[tid].count);
    const GPtr w_rt = moe_uniform_gptr(
        vram_pool + (size_t)slot * kExpertBytes + kExpertW1Bytes
        + (size_t)rt * (size_t)kHiddenBlocks * kSoa64TileBytes);

    CPtr xptrs[MT];
    int  pidx[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int p = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].pair_idx[m]) : 0;
        pidx[m]  = p;
        xptrs[m] = moe_uniform_cptr(h_mid_q8 + (size_t)p * kHiddenBlocks);
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint8_t   e_cur  = moe_nt_u8(w_rt, (uint32_t)w_id * (uint32_t)kSoa64TileBytes + (uint32_t)l);
    u32x4_a16 qs_cur = moe_nt_u4(w_rt, (uint32_t)w_id * (uint32_t)kSoa64TileBytes + 64u + (uint32_t)(l << 4));
    for (int kb = w_id; kb < kHiddenBlocks; kb += NW) {
        uint8_t   e_nxt  = 0;
        u32x4_a16 qs_nxt = {};
        const int kb_nxt = kb + NW;
        if (kb_nxt < kHiddenBlocks) {
            const uint32_t noff = (uint32_t)kb_nxt * (uint32_t)kSoa64TileBytes;
            e_nxt  = moe_nt_u8(w_rt, noff + (uint32_t)l);
            qs_nxt = moe_nt_u4(w_rt, noff + 64u + (uint32_t)(l << 4));
        }
        const float scale_w = moe_e8m0_to_fp32_half(e_cur);
        moe_mxfp4_dot_block_mt<MT, U8_ACT>(qs_cur, scale_w, xptrs, kb, count, acc);
        e_cur  = e_nxt;
        qs_cur = qs_nxt;
    }

    __shared__ float s_part[NW][MT][64]; // 1..8 KB LDS
#pragma unroll
    for (int m = 0; m < MT; ++m) s_part[w_id][m][l] = acc[m];
    __syncthreads();

    if (w_id == 0) {
        const int row = (rt << 6) + l;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                const float sum = s_part[0][m][l] + s_part[1][m][l] + s_part[2][m][l] + s_part[3][m][l];
                pair_out[(size_t)pidx[m] * kLatentDim + row] = sum;
            }
        }
    }
}

// ============================================================================
// Kernel 7: Raw AoS MXFP4 Fallback Kernels (STRATA_NC_MOE_SOA64=0 or unit parity)
// ============================================================================
template <int MT, bool U8_ACT = false>
__global__ void __launch_bounds__(64, 4) nc_moe_w1_act_q8_aos_kernel(
    const uint8_t*    __restrict__ vram_pool,    // [num_slots, kExpertBytes] Raw AoS
    const NcQ8_0Gpu*  __restrict__ x_latent_q8,  // [T, 24]
    const NcMoeTile*  __restrict__ tiles,        // [n_tiles]
    NcQ8_0Gpu*        __restrict__ h_mid_q8,     // [T*10, 128]
    int n_tiles) {
    const int rt  = (int)blockIdx.x; // 0..63
    const int tid = (int)blockIdx.y;
    if (tid >= n_tiles) return;
    const int l   = (int)threadIdx.x; // 0..63
    const int row = (rt << 6) + l;

    const int slot  = __builtin_amdgcn_readfirstlane(tiles[tid].slot);
    const int count = __builtin_amdgcn_readfirstlane(tiles[tid].count);
    const uint8_t* w_row = vram_pool + (size_t)slot * kExpertBytes + (size_t)row * (size_t)kLatentBlocks * 17u;

    CPtr xptrs[MT];
    int  pidx[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int tk = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].tok_idx[m]) : 0;
        xptrs[m] = moe_uniform_cptr(x_latent_q8 + (size_t)tk * kLatentBlocks);
        pidx[m]  = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].pair_idx[m]) : 0;
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < kLatentBlocks; ++kb) {
        const uint8_t* bp = w_row + (size_t)kb * 17u;
        const float scale_w = moe_e8m0_to_fp32_half(bp[0]);
        u32x4_a16 qs;
        uint32_t q0, q1, q2, q3;
        __builtin_memcpy(&q0, bp + 1,  4);
        __builtin_memcpy(&q1, bp + 5,  4);
        __builtin_memcpy(&q2, bp + 9,  4);
        __builtin_memcpy(&q3, bp + 13, 4);
        qs[0] = q0; qs[1] = q1; qs[2] = q2; qs[3] = q3;
        moe_mxfp4_dot_block_mt<MT>(qs, scale_w, xptrs, kb, count, acc);
    }

    const int half_blk = (rt << 1) + (l >> 5);
    const int l32      = l & 31;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < count) {
            const float a     = moe_clamped_relu2(acc[m]);
            const float amax  = moe_w32_max_f32(a, l);
            NcQ8_0Gpu* dst = h_mid_q8 + (size_t)pidx[m] * kHiddenBlocks + half_blk;
            if constexpr (U8_ACT) {
                const float d   = amax * (1.0f / 255.0f);
                const float inv = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
                int q = __float2int_rn(a * inv);
                q = q < 0 ? 0 : (q > 255 ? 255 : q);
                dst->qs[l32] = (int8_t)(q - 128);
                if (l32 == 0) dst->d = d;
            } else {
                const __half dh   = __float2half_rn(amax * (1.0f / 127.0f));
                const float d_f16 = __half2float(dh);
                const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
                int q = __float2int_rn(a * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                dst->qs[l32] = (int8_t)q;
                if (l32 == 0) dst->d = d_f16;
            }
        }
    }
}

template <int MT, bool U8_ACT = false>
__global__ void __launch_bounds__(256, 2) nc_moe_w2_aos_kernel(
    const uint8_t*    __restrict__ vram_pool,    // [num_slots, kExpertBytes] Raw AoS
    const NcQ8_0Gpu*  __restrict__ h_mid_q8,     // [T*10, 128]
    const NcMoeTile*  __restrict__ tiles,        // [n_tiles]
    float*            __restrict__ pair_out,     // [T*10, 768]
    int n_tiles) {
    constexpr int NW = 4;
    const int rt   = (int)blockIdx.x; // 0..11
    const int tid  = (int)blockIdx.y;
    if (tid >= n_tiles) return;
    const int t    = (int)threadIdx.x;
    const int l    = t & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(t >> 6);
    const int row  = (rt << 6) + l;

    const int slot  = __builtin_amdgcn_readfirstlane(tiles[tid].slot);
    const int count = __builtin_amdgcn_readfirstlane(tiles[tid].count);
    const uint8_t* w_row = vram_pool + (size_t)slot * kExpertBytes + kExpertW1Bytes
                         + (size_t)row * (size_t)kHiddenBlocks * 17u;

    CPtr xptrs[MT];
    int  pidx[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int p = (m < count) ? __builtin_amdgcn_readfirstlane(tiles[tid].pair_idx[m]) : 0;
        pidx[m]  = p;
        xptrs[m] = moe_uniform_cptr(h_mid_q8 + (size_t)p * kHiddenBlocks);
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int kb = w_id; kb < kHiddenBlocks; kb += NW) {
        const uint8_t* bp = w_row + (size_t)kb * 17u;
        const float scale_w = moe_e8m0_to_fp32_half(bp[0]);
        u32x4_a16 qs;
        uint32_t q0, q1, q2, q3;
        __builtin_memcpy(&q0, bp + 1,  4);
        __builtin_memcpy(&q1, bp + 5,  4);
        __builtin_memcpy(&q2, bp + 9,  4);
        __builtin_memcpy(&q3, bp + 13, 4);
        qs[0] = q0; qs[1] = q1; qs[2] = q2; qs[3] = q3;
        moe_mxfp4_dot_block_mt<MT, U8_ACT>(qs, scale_w, xptrs, kb, count, acc);
    }

    __shared__ float s_part[NW][MT][64];
#pragma unroll
    for (int m = 0; m < MT; ++m) s_part[w_id][m][l] = acc[m];
    __syncthreads();

    if (w_id == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                const float sum = s_part[0][m][l] + s_part[1][m][l] + s_part[2][m][l] + s_part[3][m][l];
                pair_out[(size_t)pidx[m] * kLatentDim + row] = sum;
            }
        }
    }
}

// ============================================================================
// Kernel 8: Scatter H2D CPU Miss Outputs into pair_out[pair_idx, 768]
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_moe_scatter_miss_kernel(
    const float*   __restrict__ miss_out,       // [n_miss, 768]
    const int32_t* __restrict__ miss_pair_idx,  // [n_miss]
    float*         __restrict__ pair_out,       // [T*10, 768]
    int n_miss) {
    const int m = (int)blockIdx.x;
    if (m >= n_miss) return;
    const int p = miss_pair_idx[m];
    const int tid = (int)threadIdx.x;
    const float* src = miss_out + (size_t)m * kLatentDim;
    float*       dst = pair_out + (size_t)p * kLatentDim;
    dst[tid +   0] = src[tid +   0];
    dst[tid + 256] = src[tid + 256];
    dst[tid + 512] = src[tid + 512];
}

// ============================================================================
// Kernel 9: Fused Deterministic Weighted Latent Combine + `routed_expert_norm` RMSNorm(768)
// Combines all 10 active experts in exact k=0..9 order (both GPU hits and CPU misses!)
// and applies RMSNorm(768, latent_norm_w, eps=1e-5) -> `routed_normed [T, 768]`.
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_moe_combine_rmsnorm_kernel(
    const float* __restrict__ pair_out,      // [T*10, 768]
    const float* __restrict__ topk_weights,  // [T, 10]
    const float* __restrict__ latent_norm_w, // [768] (nullable -> skip RMSNorm)
    float*       __restrict__ out_latent,    // [T, 768]
    int n_tok,
    float eps) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int tid    = (int)threadIdx.x; // 0..255 (3 cols/thread: tid, tid+256, tid+512)
    const int lane64 = tid & 63;
    const int wave64 = tid >> 6;

    const float* wrow = topk_weights + (size_t)tok * kTopK;
    const float* prow = pair_out + (size_t)tok * kTopK * kLatentDim;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const float wk = wrow[k];
        if (wk != 0.0f) {
            const float* ek = prow + (size_t)k * kLatentDim;
            v0 = fmaf(wk, ek[tid +   0], v0);
            v1 = fmaf(wk, ek[tid + 256], v1);
            v2 = fmaf(wk, ek[tid + 512], v2);
        }
    }

    float* orow = out_latent + (size_t)tok * kLatentDim;
    if (!latent_norm_w) {
        orow[tid +   0] = v0;
        orow[tid + 256] = v1;
        orow[tid + 512] = v2;
        return;
    }

    __shared__ float s_sq[4];
    const float wsq = moe_w64_sum_f32(v0 * v0 + v1 * v1 + v2 * v2);
    if (lane64 == 0) s_sq[wave64] = wsq;
    __syncthreads();
    const float mean_sq = (s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / (float)kLatentDim);
    const float rstd    = rsqrtf(mean_sq + eps);

    orow[tid +   0] = v0 * rstd * latent_norm_w[tid +   0];
    orow[tid + 256] = v1 * rstd * latent_norm_w[tid + 256];
    orow[tid + 512] = v2 * rstd * latent_norm_w[tid + 512];
}

// ============================================================================
// High-Level Host Launch Wrappers
// ============================================================================

inline void launch_bf16_gemv(
    const float* x, int64_t ldx,
    const uint16_t* w,
    float* y, int64_t ldy,
    int n_out, int n_in, int n_tok,
    hipStream_t stream,
    const float* add_residual = nullptr, int64_t ldr = 0) {
    if (n_tok <= 0 || n_out <= 0) return;
    if (n_tok == 1) {
        if (n_in >= 2048) {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<1, 2>), dim3((unsigned)n_out, 1), dim3(128), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        } else {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<1, 1>), dim3((unsigned)n_out, 1), dim3(64), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        }
    } else if (n_tok <= 4) {
        if (n_in >= 2048) {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<4, 2>), dim3((unsigned)n_out, 1), dim3(128), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        } else {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<4, 1>), dim3((unsigned)n_out, 1), dim3(64), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        }
    } else {
        const unsigned gy = (unsigned)((n_tok + 7) / 8);
        if (n_in >= 2048) {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<8, 2>), dim3((unsigned)n_out, gy), dim3(128), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        } else {
            hipLaunchKernelGGL((nc_moe_bf16_gemv_kernel<8, 1>), dim3((unsigned)n_out, gy), dim3(64), 0, stream,
                               x, ldx, w, y, ldy, add_residual, ldr, n_out, n_in, n_tok);
        }
    }
}

inline void launch_router_and_topk(
    const float* shortcut_normed,    // [T, 3072]
    const uint16_t* gate_bf16,       // [512, 3072]
    const float* router_biases,      // [512]
    float* logits_buf,               // [T, 512] scratch
    int32_t* topk_ids,               // [T, 10]
    float* topk_weights,             // [T, 10]
    int n_tok,
    hipStream_t stream,
    float routed_scale = kRoutedScale) {
    if (n_tok <= 0) return;
    launch_bf16_gemv(shortcut_normed, kHiddenDim, gate_bf16, logits_buf, kNumExperts,
                     kNumExperts, kHiddenDim, n_tok, stream);
    hipLaunchKernelGGL(nc_moe_sigmoid_bias_topk_kernel,
                       dim3((unsigned)n_tok), dim3(64), 0, stream,
                       logits_buf, router_biases, topk_ids, topk_weights, n_tok, routed_scale);
}

inline void launch_sigmoid_bias_topk(
    const float* logits, const float* router_biases,
    int32_t* topk_ids, float* topk_weights,
    int n_tok, hipStream_t stream, float routed_scale = kRoutedScale) {
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(nc_moe_sigmoid_bias_topk_kernel,
                       dim3((unsigned)n_tok), dim3(64), 0, stream,
                       logits, router_biases, topk_ids, topk_weights, n_tok, routed_scale);
}

inline void launch_quantize_latent_q8(
    const float* x_f32, NcQ8_0Gpu* out_gpu_q8, NcBlockQ8_0* out_cpu_q8,
    int n_tok, hipStream_t stream, int fp32_scale_override = -1) {
    if (n_tok <= 0) return;
    const int use_fp32 = (fp32_scale_override >= 0) ? (fp32_scale_override != 0 ? 1 : 0)
                                                    : (moe_u8_act_on() ? 1 : 0);
    hipLaunchKernelGGL(nc_moe_quantize_latent_q8_kernel,
                       dim3((unsigned)n_tok), dim3(256), 0, stream,
                       x_f32, out_gpu_q8, out_cpu_q8, n_tok, use_fp32);
}

inline void launch_repack_expert_soa64(
    const uint8_t* src_expert_aos, uint8_t* dst_expert_soa64, hipStream_t stream) {
    constexpr int kTotBlocks = 2 * kExpertHidden * kLatentBlocks; // 196,608
    hipLaunchKernelGGL(nc_moe_repack_expert_soa64_kernel,
                       dim3((unsigned)((kTotBlocks + 255) / 256)), dim3(256), 0, stream,
                       src_expert_aos, dst_expert_soa64);
}

// Execute grouped VRAM-hit experts (w1 -> ClampedReLU2(16.0) -> Q8_0 -> w2 -> pair_out[pair_idx, 768]).
// `max_tile_count` is the max `count` across tiles (1..8) to dispatch the tightest MT template.
inline void launch_grouped_mxfp4_experts(
    const uint8_t* vram_pool,
    const NcQ8_0Gpu* x_latent_q8,
    const NcMoeTile* d_tiles,
    int n_tiles,
    int max_tile_count,
    NcQ8_0Gpu* h_mid_q8,
    float* pair_out,
    hipStream_t stream,
    bool is_soa64 = true,
    int u8_act_override = -1) {
    if (n_tiles <= 0) return;
    const bool use_soa = is_soa64 && moe_soa64_on();
    const bool use_u8  = (u8_act_override >= 0) ? (u8_act_override != 0) : moe_u8_act_on();
    const dim3 g_w1(64u, (unsigned)n_tiles);
    const dim3 g_w2(12u, (unsigned)n_tiles);

    auto run_soa = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        if (use_u8) {
            hipLaunchKernelGGL((nc_moe_w1_act_q8_soa64_kernel<MT, true>), g_w1, dim3(64),  0, stream,
                               vram_pool, x_latent_q8, d_tiles, h_mid_q8, n_tiles);
            hipLaunchKernelGGL((nc_moe_w2_soa64_kernel<MT, true>),        g_w2, dim3(256), 0, stream,
                               vram_pool, h_mid_q8, d_tiles, pair_out, n_tiles);
        } else {
            hipLaunchKernelGGL((nc_moe_w1_act_q8_soa64_kernel<MT, false>), g_w1, dim3(64),  0, stream,
                               vram_pool, x_latent_q8, d_tiles, h_mid_q8, n_tiles);
            hipLaunchKernelGGL((nc_moe_w2_soa64_kernel<MT, false>),        g_w2, dim3(256), 0, stream,
                               vram_pool, h_mid_q8, d_tiles, pair_out, n_tiles);
        }
    };
    auto run_aos = [&](auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        if (use_u8) {
            hipLaunchKernelGGL((nc_moe_w1_act_q8_aos_kernel<MT, true>), g_w1, dim3(64),  0, stream,
                               vram_pool, x_latent_q8, d_tiles, h_mid_q8, n_tiles);
            hipLaunchKernelGGL((nc_moe_w2_aos_kernel<MT, true>),        g_w2, dim3(256), 0, stream,
                               vram_pool, h_mid_q8, d_tiles, pair_out, n_tiles);
        } else {
            hipLaunchKernelGGL((nc_moe_w1_act_q8_aos_kernel<MT, false>), g_w1, dim3(64),  0, stream,
                               vram_pool, x_latent_q8, d_tiles, h_mid_q8, n_tiles);
            hipLaunchKernelGGL((nc_moe_w2_aos_kernel<MT, false>),        g_w2, dim3(256), 0, stream,
                               vram_pool, h_mid_q8, d_tiles, pair_out, n_tiles);
        }
    };

    if (use_soa) {
        if      (max_tile_count <= 1) run_soa(std::integral_constant<int, 1>{});
        else if (max_tile_count <= 2) run_soa(std::integral_constant<int, 2>{});
        else if (max_tile_count <= 4) run_soa(std::integral_constant<int, 4>{});
        else                          run_soa(std::integral_constant<int, 8>{});
    } else {
        if      (max_tile_count <= 1) run_aos(std::integral_constant<int, 1>{});
        else if (max_tile_count <= 2) run_aos(std::integral_constant<int, 2>{});
        else if (max_tile_count <= 4) run_aos(std::integral_constant<int, 4>{});
        else                          run_aos(std::integral_constant<int, 8>{});
    }
}

inline void launch_scatter_miss(
    const float* d_miss_out, const int32_t* d_miss_pair_idx, float* d_pair_out,
    int n_miss, hipStream_t stream) {
    if (n_miss <= 0) return;
    hipLaunchKernelGGL(nc_moe_scatter_miss_kernel,
                       dim3((unsigned)n_miss), dim3(256), 0, stream,
                       d_miss_out, d_miss_pair_idx, d_pair_out, n_miss);
}

inline void launch_combine_rmsnorm(
    const float* d_pair_out, const float* d_topk_weights, const float* d_latent_norm_w,
    float* d_out_latent, int n_tok, hipStream_t stream, float eps = kRmsEps) {
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(nc_moe_combine_rmsnorm_kernel,
                       dim3((unsigned)n_tok), dim3(256), 0, stream,
                       d_pair_out, d_topk_weights, d_latent_norm_w, d_out_latent, n_tok, eps);
}

} // namespace nc_moe
