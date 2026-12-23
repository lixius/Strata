// engine/src/kernels/cuda/gfx906_qsa_e12_decode.cuh
// Stage Q4-20 Pillar A: MI50 (gfx906) 0-ULP Wave64 E12-DECODE QSA Block Scorer & Shadow Quantizer.
//
// Strictly opt-in (STRATA_E12_DECODE=1 INT8 132 B/block, =2 FP16 260 B/block; default 0=OFF),
// paired with STRATA_E12_DECODE_HOST_FP32=1|2 (moves 640 MiB/session FP32 idx_pooled to pinned
// mapped host RAM, freeing ~315 MiB/session VRAM at FP16 shadow or ~475 MiB/session at INT8).
//
// 3-kernel zero-atomic-in-Pass1 Wave64 architecture (all 0 B register spill, 0 hipMemsetAsync):
//   1. Pass-1 (`gfx906_e12_pass1_score_kernel<MODE, MAX_NT, BIT_EXACT>`):
//      - FP16 shadow uses native 2x-rate `v_dot2_f32_f16` with per-query power-of-2 scaled FP16
//        queries in LDS (`qs16` = 8 KB for T=8 -> 2 CTAs/CU = 16 Wave64/CU, single shadow read!).
//      - Reuses unused low 16 bits of FP16 `meta` to store `bf16_ru(||k_f16||_2)` (+0 B VRAM).
//      - `meta[b]` loaded ONLY on sub-warp `lane == 28`; 1-Lipschitz ReLU scalar bound computed
//        ONLY on `lane == 28` (zero extra DPP instructions, zero LDS histogram atomics!).
//   2. Pass-2 (`gfx906_e12_band_find_kernel`):
//      - 1 CTA (512 threads) per query, coalesced `uint4` scan of L2-hot `bounds_bf16`, 2-way
//        bank-replicated full 1,024-bin `int32` LDS histograms (full 1024-bin precision for ALL
//        T=1..8, zero 16-bit overflow), emits 16-byte `{t_lo, t_hi, full}` band per query.
//   3. Pass-3 (`gfx906_e12_rescore_kernel<BIT_EXACT>`):
//      - Reads 16-byte band per query (no per-CTA histogram scan!), Wave64 split-lo32/hi32
//        `__ballot` over `bounds_bf16`, exact FP32 rescore of the <0.8% ambiguous blocks matching
//        `gfx906_qsa_select.cuh` (`rs4_relu_sum_l28`) or stock 32-lane `shfl_xor` (`BIT_EXACT=true`).
//
// Self-contained header; include at file scope under `#if defined(STRATA_HIP_GFX906)`.
#pragma once

#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/qsa.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace strata::kernels::gfx906_e12 {

namespace e12 = strata::kernels::e12_decode;

constexpr int kDim = e12::kIdxDim;        // 128
constexpr int kHeads = e12::kIdxHeads;    // 4
constexpr int kR = e12::kIdxBlock;        // 4
constexpr int kMaxGroupTok = 8;           // Single-pass T=1..8 (full DFlash2 verify window!)
constexpr int kMaxGroups = 16;

constexpr int kPass1Threads = 512;        // 8 Wave64 = 16 32-lane sub-warps per CTA
constexpr int kPass1SubWarps = kPass1Threads / 32;  // 16
constexpr int kBandThreads = 512;         // 8 Wave64 per query CTA
constexpr int kBandWaves = kBandThreads / 64;       // 8
constexpr int kRescoreThreads = 256;      // 4 Wave64 = 8 32-lane sub-warps per CTA
constexpr int kRescoreSubWarps = kRescoreThreads / 32;  // 8

typedef uint32_t u32x2 __attribute__((ext_vector_type(2), aligned(8)));
typedef float f32x4 __attribute__((ext_vector_type(4), aligned(16)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

#if !defined(STRATA_GFX906_E12_INDEXER_ONLY)
__device__ __forceinline__ uint2 nt_load_u2(const void* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint32_t nt_load_u32(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
}

__device__ __forceinline__ float4 nt_load_f4(const float* p) {
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float fdot2_u32(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a), __builtin_bit_cast(f16x2, b), acc, false);
}

// 4-head pure-DPP reduce-scatter + single cross-16 shfl + parallel ReLU + 2-DPP head sum.
// Uses `!(r <= 0.0f)` so NaN propagates rather than clamping to 0. Valid on sub-warp lane == 28.
__device__ __forceinline__ float rs4_relu_sum_l28(float d0, float d1, float d2, float d3, int lane) {
    const bool o1 = (lane & 1) != 0;
    const bool o2 = (lane & 2) != 0;
    const float s0 = o1 ? d0 : d2;
    const float s1 = o1 ? d1 : d3;
    const float k0 = o1 ? d2 : d0;
    const float k1 = o1 ? d3 : d1;
    const float r0 = k0 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s0), 0xb1, 0xf, 0xf, false));
    const float r1 = k1 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s1), 0xb1, 0xf, 0xf, false));
    const float s2 = o2 ? r0 : r1;
    const float k2 = o2 ? r1 : r0;
    float r = k2 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s2), 0x4e, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x114, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x118, 0xf, 0xf, false));
    r += __shfl_xor(r, 16, 32);
    r = !(r <= 0.0f) ? r : 0.0f;
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0xb1, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x4e, 0xf, 0xf, false));
    return r;
}

// Exact match to stock 32-lane shfl_xor FP32 score (valid on sub-warp lane == 0).
__device__ __forceinline__ float exact_shfl_relu_sum_l0(const float4 k4, const float* q_lane) {
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q_lane + h * kDim);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor(d, o, 32);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}
#endif  // !STRATA_GFX906_E12_INDEXER_ONLY

#if !defined(STRATA_GFX906_E12_SELECT_ONLY)
// ---- Wave64-native 128-thread (2-Wave64) shadow quantizers (used by indexer & standalone) ----

struct alignas(16) E12QuantSmemW64 {
    uint32_t amax_w[2];
    int bad_w[2];
    double sum_res2_w[2];
    double sum_k2_w[2];
    double sum_kdeq2_w[2];
    uint16_t sf16;
    float scale;
    int fail_closed;
    int zero_row;
};

__device__ __forceinline__ void quantize_int8_row_cta_w64(float y, int d, int8_t* __restrict__ q8_row,
                                                          uint32_t* __restrict__ meta_out,
                                                          E12QuantSmemW64& sm) {
    const int l64 = d & 63;
    const int w64 = d >> 6;
    if (d < kDim) {
        const bool fin = e12::is_finite_f32(y);
        uint32_t abits = fin ? (e12::float_to_bits(y) & 0x7fffffffu) : 0u;
        const uint64_t bad_mask = __ballot(!fin);
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const uint32_t other = __shfl_xor(abits, o, 64);
            if (other > abits) abits = other;
        }
        if (l64 == 0) {
            sm.amax_w[w64] = abits;
            sm.bad_w[w64] = bad_mask != 0ull ? 1 : 0;
        }
    }
    __syncthreads();
    if (d == 0) {
        const uint32_t amax_bits = sm.amax_w[0] > sm.amax_w[1] ? sm.amax_w[0] : sm.amax_w[1];
        const int bad = sm.bad_w[0] | sm.bad_w[1];
        sm.fail_closed = 0;
        sm.zero_row = 0;
        sm.sf16 = 0u;
        sm.scale = 0.0f;
        if (bad || amax_bits > e12::float_to_bits(e12::kMaxAbsKey)) {
            sm.fail_closed = 1;
        } else if (amax_bits == 0u) {
            sm.zero_row = 1;
        } else if (amax_bits < 0x00800000u) {
            sm.fail_closed = 1;
        } else {
            const float amax = e12::bits_to_float(amax_bits);
            const uint16_t sf = e12::pack_f16_rn(amax / 127.0f);
            if (sf < 0x0400u || sf >= 0x7c00u) {
                sm.fail_closed = 1;
            } else {
                sm.sf16 = sf;
                sm.scale = e12::unpack_f16(sf);
            }
        }
    }
    __syncthreads();
    if (sm.fail_closed || sm.zero_row) {
        if (d < kDim) q8_row[d] = 0;
        if (d == 0) *meta_out = sm.fail_closed ? e12::kMetaFailClosed : 0u;
        __syncthreads();
        return;
    }
    if (d < kDim) {
        const float sc = sm.scale;
        const float inv_sc = 1.0f / sc;
        int qi = __float2int_rn(y * inv_sc);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q8_row[d] = static_cast<int8_t>(qi);
        const double kd = static_cast<double>(y);
        const double kdeq = static_cast<double>(sc) * static_cast<double>(qi);
        const double diff = kd - kdeq;
        double r2 = diff * diff;
        double k2 = kd * kd;
        double d2 = kdeq * kdeq;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            r2 += __shfl_xor(r2, o, 64);
            k2 += __shfl_xor(k2, o, 64);
            d2 += __shfl_xor(d2, o, 64);
        }
        if (l64 == 0) {
            sm.sum_res2_w[w64] = r2;
            sm.sum_k2_w[w64] = k2;
            sm.sum_kdeq2_w[w64] = d2;
        }
    }
    __syncthreads();
    if (d == 0) {
        const double sr = sm.sum_res2_w[0] + sm.sum_res2_w[1];
        const double sk = sm.sum_k2_w[0] + sm.sum_k2_w[1];
        const double sd = sm.sum_kdeq2_w[0] + sm.sum_kdeq2_w[1];
        const double reff = (sqrt(sr) + e12::kGammaFp32 * (sqrt(sk) + sqrt(sd))) * (1.0 + 1e-12);
        *meta_out = e12::pack_meta(sm.sf16, e12::pack_bf16_ru(reff));
    }
    __syncthreads();
}

// FP16 shadow quantizer: stores {bf16_ru(||k_f16||_2), bf16_ru(r_eff)} in meta (0 extra bytes!)
__device__ __forceinline__ void quantize_fp16_row_cta_w64(float y, int d, uint16_t* __restrict__ f16_row,
                                                          uint32_t* __restrict__ meta_out,
                                                          E12QuantSmemW64& sm) {
    const int l64 = d & 63;
    const int w64 = d >> 6;
    uint16_t h16 = 0u;
    if (d < kDim) {
        const bool fin = e12::is_finite_f32(y);
        const uint32_t abits = e12::float_to_bits(y) & 0x7fffffffu;
        const bool subnorm = fin && abits != 0u && abits < 0x00800000u;
        h16 = (fin && !subnorm) ? e12::pack_f16_rn(y) : 0x7c00u;
        const bool bad_lane = !fin || subnorm || ((h16 & 0x7c00u) == 0x7c00u);
        const uint64_t bad_mask = __ballot(bad_lane);
        const double kd = bad_lane ? 0.0 : static_cast<double>(y);
        const double kdeq = bad_lane ? 0.0 : static_cast<double>(e12::unpack_f16(h16));
        const double diff = kd - kdeq;
        double r2 = diff * diff;
        double k2 = kd * kd;
        double d2 = kdeq * kdeq;
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            r2 += __shfl_xor(r2, o, 64);
            k2 += __shfl_xor(k2, o, 64);
            d2 += __shfl_xor(d2, o, 64);
        }
        if (l64 == 0) {
            sm.bad_w[w64] = bad_mask != 0ull ? 1 : 0;
            sm.sum_res2_w[w64] = r2;
            sm.sum_k2_w[w64] = k2;
            sm.sum_kdeq2_w[w64] = d2;
        }
    }
    __syncthreads();
    if (d == 0) {
        const int bad = sm.bad_w[0] | sm.bad_w[1];
        sm.fail_closed = bad != 0 ? 1 : 0;
        if (bad != 0) {
            *meta_out = e12::kMetaFailClosed;
        } else {
            const double sr = sm.sum_res2_w[0] + sm.sum_res2_w[1];
            const double sk = sm.sum_k2_w[0] + sm.sum_k2_w[1];
            const double sd = sm.sum_kdeq2_w[0] + sm.sum_kdeq2_w[1];
            if (sk == 0.0) {
                *meta_out = 0u;
            } else {
                const double knorm = sqrt(sd) * (1.0 + 1e-12);
                const double reff = (sqrt(sr) + e12::kGammaFp32 * (sqrt(sk) + sqrt(sd))) * (1.0 + 1e-12);
                const uint16_t kn16 = e12::pack_bf16_ru(knorm);
                const uint16_t re16 = e12::pack_bf16_ru(reff);
                *meta_out = (kn16 == e12::kBf16PosInf || re16 == e12::kBf16PosInf)
                    ? e12::kMetaFailClosed
                    : e12::pack_meta(kn16, re16);
            }
        }
    }
    __syncthreads();
    if (d < kDim) {
        f16_row[d] = sm.fail_closed ? 0u : h16;
    }
    __syncthreads();
}

template <int E12_MODE>
__device__ __forceinline__ void quantize_dispatch_cta_w64(float y, int d, int8_t* __restrict__ pooled_q8,
                                                          uint32_t* __restrict__ pooled_q8_meta,
                                                          size_t row, E12QuantSmemW64& sm) {
    if constexpr (E12_MODE == e12::kE12ModeInt8) {
        quantize_int8_row_cta_w64(y, d, pooled_q8 + row * kDim, pooled_q8_meta + row, sm);
    } else if constexpr (E12_MODE == e12::kE12ModeFp16) {
        quantize_fp16_row_cta_w64(y, d, reinterpret_cast<uint16_t*>(pooled_q8) + row * kDim,
                                  pooled_q8_meta + row, sm);
    } else {
        (void) y; (void) d; (void) pooled_q8; (void) pooled_q8_meta; (void) row; (void) sm;
    }
}

template <int E12_MODE>
__global__ void __launch_bounds__(128, 4) gfx906_e12_quantize_rows_kernel(
    const float* __restrict__ pooled, int8_t* __restrict__ pooled_q8,
    uint32_t* __restrict__ pooled_q8_meta, int64_t row0, int64_t n_rows) {
    __shared__ E12QuantSmemW64 sm;
    const int d = static_cast<int>(threadIdx.x);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < n_rows; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t row = row0 + r;
        const float y = (d < kDim) ? pooled[static_cast<size_t>(row) * kDim + d] : 0.0f;
        quantize_dispatch_cta_w64<E12_MODE>(y, d, pooled_q8, pooled_q8_meta, static_cast<size_t>(row), sm);
    }
}

template <bool IS_FP16>
__global__ void __launch_bounds__(256, 4) gfx906_e12_zero_pooled_kernel(
    float* __restrict__ pooled, int8_t* __restrict__ q8, uint32_t* __restrict__ meta, int64_t rows) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int swarp = static_cast<int>(threadIdx.x) >> 5;
    const int64_t swarps_per_cta = static_cast<int64_t>(blockDim.x) >> 5;
    const int64_t wstride = static_cast<int64_t>(gridDim.x) * swarps_per_cta;
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * swarps_per_cta + swarp; r < rows; r += wstride) {
        if (pooled != nullptr) {
            *reinterpret_cast<float4*>(pooled + static_cast<size_t>(r) * kDim + lane * 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (q8 != nullptr) {
            if constexpr (IS_FP16) {
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(q8) + static_cast<size_t>(r) * kDim + lane * 4) =
                    make_uint2(0u, 0u);
            } else {
                *reinterpret_cast<int32_t*>(q8 + static_cast<size_t>(r) * kDim + lane * 4) = 0;
            }
        }
        if (meta != nullptr && lane == 0) meta[r] = 0u;
    }
}
#endif  // !STRATA_GFX906_E12_SELECT_ONLY

#if !defined(STRATA_GFX906_E12_INDEXER_ONLY)
// ---- 3-Kernel Zero-Atomic-in-Pass1 E12 Decode Pipeline ----

struct E12DecodeGroups {
    const float* pooled[kMaxGroups] = {};
    const float* dead[kMaxGroups] = {};
    const int8_t* pooled_q8[kMaxGroups] = {};
    const uint32_t* pooled_q8_meta[kMaxGroups] = {};
    int32_t sh_rows[kMaxGroups] = {};
    int first[kMaxGroups] = {};
    int ntok[kMaxGroups] = {};
    uint8_t is_host[kMaxGroups] = {};
    int ng = 0;
};

// Per-query band output from Pass-2 (stored at sv.qhist base — strictly smaller than E12QueryHist!)
struct alignas(16) E12QueryBand {
    float t_lo;
    float t_hi;
    int32_t full;
    int32_t skip;
};
static_assert(sizeof(E12QueryBand) <= sizeof(e12::E12QueryHist), "E12QueryBand fits inside E12QueryHist slot");

__device__ __forceinline__ int hist_bin_from_bf16(uint16_t b16) {
    const uint32_t k = static_cast<uint32_t>(b16) >> 2;
    if (k <= e12::kHistKeyBase) return 0;
    if (k >= e12::kHistKeyMax) return e12::kHistBins - 1;
    return static_cast<int>(k - e12::kHistKeyBase);
}

// Ultra-compact branchless 12-instruction bound packer on lane==28:
// Because eps >= kEpsTinyFloor (2^-100 >> 2^-126), finite non-negative s1 implies hi = s1 + eps >= 2^-100
// (never 0, never subnormal). Any NaN, +/-Inf, negative, or >kBf16Max forces uhi > 0x7f7f0000u.
__device__ __forceinline__ uint32_t pack_scalar_bounds_l28(float s1, float eps_raw, bool inputs_ok) {
    const float eps = fmaf(s1, 4.0e-6f, fmaf(eps_raw, 1.000004f, e12::kEpsTinyFloor));
    const float lo = fmaxf(0.0f, s1 - eps);
    const float hi = s1 + eps;
    const uint32_t ulo = __float_as_uint(lo);
    const uint32_t uhi = __float_as_uint(hi);
    const uint32_t lo16 = (ulo >= 0x00800000u) ? (ulo >> 16) : 0u;
    const uint32_t hi_shifted = (uhi + 0x0000ffffu) & 0xffff0000u;
    return (inputs_ok && uhi <= 0x7f7f0000u) ? (hi_shifted | lo16) : e12::kBoundsFailClosed;
}

// Pass-1: Zero LDS histogram, zero atomics, meta loaded ONLY on lane==28.
// FP16 mode: qs16 = 8 KB LDS (T=8) -> 2 CTAs/CU = 16 Wave64/CU at native v_dot2_f32_f16 throughput!
template <int E12_MODE, int MAX_NT, bool BIT_EXACT>
__global__ void __launch_bounds__(kPass1Threads, 2) gfx906_e12_pass1_score_kernel(
    E12DecodeGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, int64_t min_blocks, float* __restrict__ out,
    uint32_t* __restrict__ bounds_bf16, int32_t* __restrict__ q_mode) {
    static_assert(MAX_NT == 2 || MAX_NT == 4 || MAX_NT == 8, "MAX_NT in {2,4,8}");
    constexpr bool kIsFp16 = (E12_MODE == e12::kE12ModeFp16);

    __shared__ __align__(16) uint32_t qs_mem[kIsFp16 ? (MAX_NT * kHeads * (kDim / 2)) : (MAX_NT * kHeads * kDim)];
    __shared__ __align__(16) float4 s_qinfo[MAX_NT];  // {qsc, qsum, qerr, qok_flag (1.0f or 0.0f)}
    __shared__ int64_t s_nkv[MAX_NT], s_nbid[MAX_NT], s_width[MAX_NT];
    __shared__ int s_exact[MAX_NT], s_qbad[MAX_NT];
    __shared__ float s_qscale[MAX_NT], s_qsum[MAX_NT], s_qerr[MAX_NT];
    __shared__ uint32_t s_qamax[MAX_NT][kHeads];
    __shared__ float s_qhn[MAX_NT][kHeads], s_qen[MAX_NT][kHeads];

    const int g = static_cast<int>(blockIdx.y);
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int8_t* q8 = groups.pooled_q8[g];
    const uint32_t* meta = groups.pooled_q8_meta[g];
    const int64_t sh_rows = static_cast<int64_t>(groups.sh_rows[g]);
    const int is_host = static_cast<int>(groups.is_host[g]);
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < ntok) {
        const int32_t* stp = steps + static_cast<int64_t>(first + tid) * kStepCount;
        const int64_t nkv = stp[kStepNKv];
        const int64_t nbid = stp[kStepNBid];
        const int64_t width = stp[kStepWidth];
        s_nkv[tid] = nkv;
        s_nbid[tid] = nbid;
        s_width[tid] = width;
        const bool ex = (q8 == nullptr || meta == nullptr || nkv <= 0 || width <= 0 || nkv <= width ||
                         nbid < 0 || nbid >= max_blocks || nbid >= sh_rows ||
                         (is_host == 0 && nbid < min_blocks));
        s_exact[tid] = ex ? 1 : 0;
        s_qbad[tid] = 0;
        s_qscale[tid] = 1.0f;
        s_qsum[tid] = 0.0f;
        s_qerr[tid] = 0.0f;
        if (blockIdx.x == 0) {
            q_mode[first + tid] = ex ? e12::kModeExactDone : e12::kModeTwoPass;
        }
    }
    __syncthreads();

    int64_t top = -1;
    bool any_twopass = false;
    for (int qi = 0; qi < ntok; ++qi) {
        if (s_nbid[qi] > top) top = s_nbid[qi];
        if (!s_exact[qi]) any_twopass = true;
    }
    if (top < 0 || static_cast<int64_t>(blockIdx.x) * kPass1SubWarps > top) return;

    const float* q_global = q_idx + static_cast<size_t>(first) * kHeads * kDim;
    if constexpr (!kIsFp16) {
        const float4* q_src = reinterpret_cast<const float4*>(q_global);
        float4* q_dst = reinterpret_cast<float4*>(qs_mem);
        const int q_f4 = ntok * (kHeads * kDim / 4);
        for (int i = tid; i < q_f4; i += kPass1Threads) q_dst[i] = q_src[i];
        __syncthreads();
    }

    const int swarp = tid >> 5;
    const int lane = tid & 31;
    const int half = swarp & 1;
    constexpr float kMaxSafeQ = kIsFp16 ? e12::kMaxSafeQNormFp16 : e12::kMaxSafeQNormScale;

    if (any_twopass) {
        const int total_qh = ntok * kHeads;
        for (int idx = swarp; idx < total_qh; idx += kPass1SubWarps) {
            const int qi = idx / kHeads;
            const int h = idx % kHeads;
            if (s_exact[qi]) continue;
            const float4 q4 = *reinterpret_cast<const float4*>(
                q_global + (static_cast<size_t>(qi) * kHeads + static_cast<size_t>(h)) * kDim + lane * 4);
            const bool fin = e12::is_finite_f32(q4.x) && e12::is_finite_f32(q4.y) &&
                             e12::is_finite_f32(q4.z) && e12::is_finite_f32(q4.w);
            const uint64_t bad64 = __ballot(!fin);
            const unsigned bad = half ? static_cast<unsigned>(bad64 >> 32)
                                      : static_cast<unsigned>(bad64 & 0xffffffffu);
            float sq = e12::fmul_ru(q4.x, q4.x);
            sq = e12::fma_ru(q4.y, q4.y, sq);
            sq = e12::fma_ru(q4.z, q4.z, sq);
            sq = e12::fma_ru(q4.w, q4.w, sq);
            uint32_t ab = fin ? (e12::float_to_bits(q4.x) & 0x7fffffffu) : 0u;
            if (fin) {
                uint32_t a1 = e12::float_to_bits(q4.y) & 0x7fffffffu;
                uint32_t a2 = e12::float_to_bits(q4.z) & 0x7fffffffu;
                uint32_t a3 = e12::float_to_bits(q4.w) & 0x7fffffffu;
                if (a1 > ab) ab = a1;
                if (a2 > ab) ab = a2;
                if (a3 > ab) ab = a3;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sq = e12::fadd_ru(sq, __shfl_xor(sq, o, 32));
                uint32_t oa = __shfl_xor(ab, o, 32);
                if (oa > ab) ab = oa;
            }
            if (lane == 0) {
                const float n = bad != 0u ? e12::bits_to_float(0x7f800000u) : e12::fsqrt_ru(sq);
                s_qhn[qi][h] = n;
                s_qamax[qi][h] = ab;
                if (bad != 0u || !e12::is_finite_f32(n) || !(n <= kMaxSafeQ)) {
                    atomicExch(&s_qbad[qi], 1);
                }
            }
        }
        __syncthreads();

        if (tid < ntok && !s_exact[tid]) {
            float qs_sum = e12::fadd_ru(e12::fadd_ru(s_qhn[tid][0], s_qhn[tid][1]),
                                        e12::fadd_ru(s_qhn[tid][2], s_qhn[tid][3]));
            s_qsum[tid] = qs_sum;
            if (!e12::is_finite_f32(qs_sum) || !(qs_sum <= kMaxSafeQ)) s_qbad[tid] = 1;
            if constexpr (kIsFp16) {
                uint32_t am = s_qamax[tid][0];
                if (s_qamax[tid][1] > am) am = s_qamax[tid][1];
                if (s_qamax[tid][2] > am) am = s_qamax[tid][2];
                if (s_qamax[tid][3] > am) am = s_qamax[tid][3];
                if (am == 0u) {
                    s_qscale[tid] = 1.0f;
                } else {
                    const uint32_t exp_u = am & 0x7f800000u;
                    if (exp_u < (20u << 23) || exp_u > (235u << 23)) {
                        s_qbad[tid] = 1;
                        s_qscale[tid] = 1.0f;
                    } else {
                        s_qscale[tid] = e12::bits_to_float(exp_u);
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (kIsFp16) {
            for (int idx = swarp; idx < total_qh; idx += kPass1SubWarps) {
                const int qi = idx / kHeads;
                const int h = idx % kHeads;
                if (s_exact[qi]) continue;
                const float sc = s_qscale[qi];
                const float inv_sc = e12::bits_to_float((254u << 23) - (e12::float_to_bits(sc) & 0x7f800000u));
                const float4 q4 = *reinterpret_cast<const float4*>(
                    q_global + (static_cast<size_t>(qi) * kHeads + static_cast<size_t>(h)) * kDim + lane * 4);
                const float4 qn = make_float4(q4.x * inv_sc, q4.y * inv_sc, q4.z * inv_sc, q4.w * inv_sc);
                const __half2 h01 = __float22half2_rn(make_float2(qn.x, qn.y));
                const __half2 h23 = __float22half2_rn(make_float2(qn.z, qn.w));
                reinterpret_cast<uint2*>(qs_mem + (static_cast<size_t>(qi) * kHeads + static_cast<size_t>(h)) * (kDim / 2))[lane] =
                    make_uint2(__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23));
                const float2 d01 = __half22float2(h01);
                const float2 d23 = __half22float2(h23);
                const float e0 = q4.x - d01.x * sc;
                const float e1 = q4.y - d01.y * sc;
                const float e2 = q4.z - d23.x * sc;
                const float e3 = q4.w - d23.y * sc;
                float esq = e12::fmul_ru(e0, e0);
                esq = e12::fma_ru(e1, e1, esq);
                esq = e12::fma_ru(e2, e2, esq);
                esq = e12::fma_ru(e3, e3, esq);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) esq = e12::fadd_ru(esq, __shfl_xor(esq, o, 32));
                if (lane == 0) s_qen[qi][h] = e12::fsqrt_ru(esq);
            }
            __syncthreads();
            if (tid < ntok && !s_exact[tid]) {
                float qe_sum = e12::fadd_ru(e12::fadd_ru(s_qen[tid][0], s_qen[tid][1]),
                                            e12::fadd_ru(s_qen[tid][2], s_qen[tid][3]));
                qe_sum = e12::fma_ru(static_cast<float>(e12::kGammaFp32), s_qsum[tid], qe_sum);
                s_qerr[tid] = qe_sum;
                if (!e12::is_finite_f32(qe_sum)) s_qbad[tid] = 1;
            }
            __syncthreads();
        }
        if (tid < ntok) {
            s_qinfo[tid] = make_float4(s_qscale[tid], s_qsum[tid], s_qerr[tid], s_qbad[tid] == 0 ? 1.0f : 0.0f);
        }
        __syncthreads();
    }

    const int64_t wstride = static_cast<int64_t>(gridDim.x) * kPass1SubWarps;
    const int64_t limit = top < max_blocks - 1 ? top : max_blocks - 1;
    int64_t b = static_cast<int64_t>(blockIdx.x) * kPass1SubWarps + swarp;

    int64_t fast_end = 0;
    bool all_twopass = any_twopass;
    if (any_twopass) {
        int64_t bot = s_nbid[0];
        for (int qi = 0; qi < ntok; ++qi) {
            if (s_exact[qi]) { all_twopass = false; break; }
            if (s_nbid[qi] < bot) bot = s_nbid[qi];
        }
        if (all_twopass) fast_end = bot < max_blocks ? bot : max_blocks;
    }

    // Fast branch-free 2-block-at-a-time loop (meta loaded ONLY on lane==28, ZERO atomics!)
    if (all_twopass) {
        for (; b + wstride < fast_end; b += 2 * wstride) {
            const int64_t b2 = b + wstride;
            uint32_t mta = 0u, mtb = 0u;
            if (lane == 28) {
                mta = meta[b];
                mtb = meta[b2];
            }
            if constexpr (kIsFp16) {
                const uint2 pa = nt_load_u2(reinterpret_cast<const uint16_t*>(q8) + static_cast<size_t>(b) * kDim + lane * 4);
                const uint2 pb = nt_load_u2(reinterpret_cast<const uint16_t*>(q8) + static_cast<size_t>(b2) * kDim + lane * 4);
                const uint16_t reffa_bf16 = e12::meta_reff_bf16(mta);
                const uint16_t reffb_bf16 = e12::meta_reff_bf16(mtb);
                const float reffa = e12::unpack_bf16(reffa_bf16);
                const float reffb = e12::unpack_bf16(reffb_bf16);
                const float auxa = e12::unpack_bf16(e12::meta_scale_f16(mta));
                const float auxb = e12::unpack_bf16(e12::meta_scale_f16(mtb));
                const bool moka = (reffa_bf16 != e12::kBf16PosInf);
                const bool mokb = (reffb_bf16 != e12::kBf16PosInf);
                for (int qi = 0; qi < ntok; ++qi) {
                    const uint32_t* q = qs_mem + static_cast<size_t>(qi) * kHeads * (kDim / 2) + lane * 2;
                    const uint2 q0 = *reinterpret_cast<const uint2*>(q + 0 * (kDim / 2));
                    const uint2 q1 = *reinterpret_cast<const uint2*>(q + 1 * (kDim / 2));
                    const uint2 q2 = *reinterpret_cast<const uint2*>(q + 2 * (kDim / 2));
                    const uint2 q3 = *reinterpret_cast<const uint2*>(q + 3 * (kDim / 2));
                    float s1a = rs4_relu_sum_l28(
                        fdot2_u32(pa.y, q0.y, fdot2_u32(pa.x, q0.x, 0.f)),
                        fdot2_u32(pa.y, q1.y, fdot2_u32(pa.x, q1.x, 0.f)),
                        fdot2_u32(pa.y, q2.y, fdot2_u32(pa.x, q2.x, 0.f)),
                        fdot2_u32(pa.y, q3.y, fdot2_u32(pa.x, q3.x, 0.f)), lane);
                    float s1b = rs4_relu_sum_l28(
                        fdot2_u32(pb.y, q0.y, fdot2_u32(pb.x, q0.x, 0.f)),
                        fdot2_u32(pb.y, q1.y, fdot2_u32(pb.x, q1.x, 0.f)),
                        fdot2_u32(pb.y, q2.y, fdot2_u32(pb.x, q2.x, 0.f)),
                        fdot2_u32(pb.y, q3.y, fdot2_u32(pb.x, q3.x, 0.f)), lane);
                    if (lane == 28) {
                        const float4 qi_info = s_qinfo[qi];
                        const bool qok = qi_info.w != 0.0f;
                        s1a *= qi_info.x;
                        s1b *= qi_info.x;
                        const size_t ro = static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks);
                        out[ro + static_cast<size_t>(b)] = s1a;
                        out[ro + static_cast<size_t>(b2)] = s1b;
                        bounds_bf16[ro + static_cast<size_t>(b)] = pack_scalar_bounds_l28(
                            s1a, fmaf(reffa, qi_info.y, auxa * qi_info.z), qok && moka);
                        bounds_bf16[ro + static_cast<size_t>(b2)] = pack_scalar_bounds_l28(
                            s1b, fmaf(reffb, qi_info.y, auxb * qi_info.z), qok && mokb);
                    }
                }
            } else {
                const uint32_t pa = nt_load_u32(q8 + static_cast<size_t>(b) * kDim + lane * 4);
                const uint32_t pb = nt_load_u32(q8 + static_cast<size_t>(b2) * kDim + lane * 4);
                const uint16_t reffa_bf16 = e12::meta_reff_bf16(mta);
                const uint16_t reffb_bf16 = e12::meta_reff_bf16(mtb);
                const float reffa = e12::unpack_bf16(reffa_bf16);
                const float reffb = e12::unpack_bf16(reffb_bf16);
                const float auxa = e12::unpack_f16(e12::meta_scale_f16(mta));
                const float auxb = e12::unpack_f16(e12::meta_scale_f16(mtb));
                const float ax = static_cast<float>(static_cast<int8_t>(pa & 0xffu));
                const float ay = static_cast<float>(static_cast<int8_t>((pa >> 8) & 0xffu));
                const float az = static_cast<float>(static_cast<int8_t>((pa >> 16) & 0xffu));
                const float aw = static_cast<float>(static_cast<int8_t>((pa >> 24) & 0xffu));
                const float bx = static_cast<float>(static_cast<int8_t>(pb & 0xffu));
                const float by = static_cast<float>(static_cast<int8_t>((pb >> 8) & 0xffu));
                const float bz = static_cast<float>(static_cast<int8_t>((pb >> 16) & 0xffu));
                const float bw = static_cast<float>(static_cast<int8_t>((pb >> 24) & 0xffu));
                for (int qi = 0; qi < ntok; ++qi) {
                    const float* q = reinterpret_cast<const float*>(qs_mem) + static_cast<size_t>(qi) * kHeads * kDim + lane * 4;
                    const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * kDim);
                    const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * kDim);
                    const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * kDim);
                    const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * kDim);
                    float s1a = rs4_relu_sum_l28(
                        ax * q0.x + ay * q0.y + az * q0.z + aw * q0.w,
                        ax * q1.x + ay * q1.y + az * q1.z + aw * q1.w,
                        ax * q2.x + ay * q2.y + az * q2.z + aw * q2.w,
                        ax * q3.x + ay * q3.y + az * q3.z + aw * q3.w, lane);
                    float s1b = rs4_relu_sum_l28(
                        bx * q0.x + by * q0.y + bz * q0.z + bw * q0.w,
                        bx * q1.x + by * q1.y + bz * q1.z + bw * q1.w,
                        bx * q2.x + by * q2.y + bz * q2.z + bw * q2.w,
                        bx * q3.x + by * q3.y + bz * q3.z + bw * q3.w, lane);
                    if (lane == 28) {
                        const float qsum = s_qsum[qi];
                        const bool qok = s_qbad[qi] == 0;
                        const bool oka = qok && (reffa_bf16 != e12::kBf16PosInf) && e12::is_finite_f32(qsum * auxa) && ((qsum * auxa) <= e12::kMaxSafeQNormScale);
                        const bool okb = qok && (reffb_bf16 != e12::kBf16PosInf) && e12::is_finite_f32(qsum * auxb) && ((qsum * auxb) <= e12::kMaxSafeQNormScale);
                        s1a *= auxa;
                        s1b *= auxb;
                        const size_t ro = static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks);
                        out[ro + static_cast<size_t>(b)] = s1a;
                        out[ro + static_cast<size_t>(b2)] = s1b;
                        bounds_bf16[ro + static_cast<size_t>(b)] = pack_scalar_bounds_l28(s1a, reffa * qsum, oka);
                        bounds_bf16[ro + static_cast<size_t>(b2)] = pack_scalar_bounds_l28(s1b, reffb * qsum, okb);
                    }
                }
            }
        }
    }

    // Tail / mixed-mode loop
    if (b <= limit) {
        const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (; b <= limit; b += wstride) {
            bool need_shadow = false;
            bool need_fp32_pool = false;
            for (int qi = 0; qi < ntok; ++qi) {
                const int64_t nb = s_nbid[qi];
                if (b < nb) {
                    if (s_exact[qi]) need_fp32_pool = true;
                    else need_shadow = true;
                }
            }
            float4 kp = make_float4(0.f, 0.f, 0.f, 0.f);
            if (need_fp32_pool) kp = nt_load_f4(pooled + static_cast<size_t>(b) * kDim + lane * 4);

            uint16_t reff_bf16 = e12::kBf16PosInf;
            float r_eff = 0.0f, aux = 0.0f;
            uint2 pk16 = make_uint2(0u, 0u);
            float kx = 0.f, ky = 0.f, kz = 0.f, kw = 0.f;
            if (need_shadow) {
                if (lane == 28) {
                    const uint32_t mt = meta[b];
                    reff_bf16 = e12::meta_reff_bf16(mt);
                    r_eff = e12::unpack_bf16(reff_bf16);
                    if constexpr (kIsFp16) aux = e12::unpack_bf16(e12::meta_scale_f16(mt));
                    else aux = e12::unpack_f16(e12::meta_scale_f16(mt));
                }
                if constexpr (kIsFp16) {
                    pk16 = nt_load_u2(reinterpret_cast<const uint16_t*>(q8) + static_cast<size_t>(b) * kDim + lane * 4);
                } else {
                    const uint32_t pk = nt_load_u32(q8 + static_cast<size_t>(b) * kDim + lane * 4);
                    kx = static_cast<float>(static_cast<int8_t>(pk & 0xffu));
                    ky = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu));
                    kz = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu));
                    kw = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu));
                }
            }

            for (int qi = 0; qi < ntok; ++qi) {
                const int64_t nb = s_nbid[qi];
                if (b > nb) continue;
                const size_t idx = static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks) + static_cast<size_t>(b);
                if (!s_exact[qi] && b < nb) {
                    if constexpr (kIsFp16) {
                        const uint32_t* q = qs_mem + static_cast<size_t>(qi) * kHeads * (kDim / 2) + lane * 2;
                        const uint2 q0 = *reinterpret_cast<const uint2*>(q + 0 * (kDim / 2));
                        const uint2 q1 = *reinterpret_cast<const uint2*>(q + 1 * (kDim / 2));
                        const uint2 q2 = *reinterpret_cast<const uint2*>(q + 2 * (kDim / 2));
                        const uint2 q3 = *reinterpret_cast<const uint2*>(q + 3 * (kDim / 2));
                        float s1 = rs4_relu_sum_l28(
                            fdot2_u32(pk16.y, q0.y, fdot2_u32(pk16.x, q0.x, 0.f)),
                            fdot2_u32(pk16.y, q1.y, fdot2_u32(pk16.x, q1.x, 0.f)),
                            fdot2_u32(pk16.y, q2.y, fdot2_u32(pk16.x, q2.x, 0.f)),
                            fdot2_u32(pk16.y, q3.y, fdot2_u32(pk16.x, q3.x, 0.f)), lane);
                        if (lane == 28) {
                            s1 *= s_qscale[qi];
                            out[idx] = s1;
                            bounds_bf16[idx] = pack_scalar_bounds_l28(
                                s1, fmaf(r_eff, s_qsum[qi], aux * s_qerr[qi]),
                                (s_qbad[qi] == 0) && (reff_bf16 != e12::kBf16PosInf));
                        }
                    } else {
                        const float* q = reinterpret_cast<const float*>(qs_mem) + static_cast<size_t>(qi) * kHeads * kDim + lane * 4;
                        const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * kDim);
                        const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * kDim);
                        const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * kDim);
                        const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * kDim);
                        float s1 = rs4_relu_sum_l28(
                            kx * q0.x + ky * q0.y + kz * q0.z + kw * q0.w,
                            kx * q1.x + ky * q1.y + kz * q1.z + kw * q1.w,
                            kx * q2.x + ky * q2.y + kz * q2.z + kw * q2.w,
                            kx * q3.x + ky * q3.y + kz * q3.z + kw * q3.w, lane);
                        if (lane == 28) {
                            const float qsum = s_qsum[qi];
                            const bool ok_sc = (s_qbad[qi] == 0) && (reff_bf16 != e12::kBf16PosInf) &&
                                               e12::is_finite_f32(qsum * aux) && ((qsum * aux) <= e12::kMaxSafeQNormScale);
                            s1 *= aux;
                            out[idx] = s1;
                            bounds_bf16[idx] = pack_scalar_bounds_l28(s1, r_eff * qsum, ok_sc);
                        }
                    }
                } else {
                    const float4 k4 = (b == nb) ? kd : kp;
                    const float* q = q_global + static_cast<size_t>(qi) * kHeads * kDim + lane * 4;
                    float score = 0.0f;
                    int write_lane = 28;
                    if constexpr (BIT_EXACT) {
                        score = exact_shfl_relu_sum_l0(k4, q);
                        write_lane = 0;
                    } else {
                        const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * kDim);
                        const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * kDim);
                        const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * kDim);
                        const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * kDim);
                        score = rs4_relu_sum_l28(
                            k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w,
                            k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w,
                            k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w,
                            k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w, lane);
                    }
                    if (lane == write_lane) {
                        if (b == nb && s_nkv[qi] % kR != 0) score += 1e9f;
                        out[idx] = score;
                        if (!s_exact[qi]) {
                            bounds_bf16[idx] = (e12::is_finite_f32(score) && score >= 0.0f)
                                ? e12::pack_bounds_bf16(e12::pack_bf16_rd_nonneg(score), e12::pack_bf16_ru_f32(score))
                                : e12::kBoundsFailClosed;
                        }
                    }
                }
            }
        }
    }
}

// 8-Wave64 (512-thread) descending prefix-sum over 1,024 histogram bins (2 bins/thread).
__device__ __forceinline__ int scan_hist_desc_512(const int32_t* __restrict__ hist, int width,
                                                  int tid, int32_t* s_wscan, int32_t* s_bin) {
    const int l64 = tid & 63;
    const int w64 = tid >> 6;  // 0..7
    const int base = e12::kHistBins - 1 - tid * 2;
    const int v0 = hist[base];
    const int v1 = hist[base - 1];
    const int sum2 = v0 + v1;
    int x = sum2;
#pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int y = __shfl_up(x, o, 64);
        if (l64 >= o) x += y;
    }
    if (l64 == 63) s_wscan[w64] = x;
    if (tid == 0) *s_bin = -1;
    __syncthreads();
    if (w64 == 0) {
        int wv = l64 < kBandWaves ? s_wscan[l64] : 0;
#pragma unroll
        for (int o = 1; o < kBandWaves; o <<= 1) {
            const int y = __shfl_up(wv, o, 64);
            if (l64 >= o) wv += y;
        }
        if (l64 < kBandWaves) s_wscan[l64] = wv;
    }
    __syncthreads();
    const int excl = (x - sum2) + (w64 > 0 ? s_wscan[w64 - 1] : 0);
    if (excl < width && excl + sum2 >= width) {
        *s_bin = (excl + v0 >= width) ? base : (base - 1);
    }
    __syncthreads();
    const int res = *s_bin;
    __syncthreads();
    return res;
}

// Pass-2: 1 CTA (512 threads) per query, coalesced scan of L2-hot bounds_bf16 -> 16B E12QueryBand.
// Uses 2-way replicated 1024-bin int32 LDS histograms (16 KB LDS, 0 overflow, full 1024-bin precision for T=1..8).
__global__ void __launch_bounds__(kBandThreads, 2) gfx906_e12_band_find_kernel(
    const uint32_t* __restrict__ bounds_bf16, const int32_t* __restrict__ steps,
    const int32_t* __restrict__ q_mode, int64_t max_blocks,
    E12QueryBand* __restrict__ qband) {
    __shared__ int32_t s_lo[2][e12::kHistBins];
    __shared__ int32_t s_hi[2][e12::kHistBins];
    __shared__ int32_t s_wscan[kBandWaves], s_bin, s_fail;

    const int qid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t* stp = steps + static_cast<int64_t>(qid) * kStepCount;
    const int64_t nkv = stp[kStepNKv];
    const int64_t nbid = stp[kStepNBid];
    const int width = stp[kStepWidth];
    const int64_t clamped = nbid < max_blocks ? nbid : max_blocks;

    if (q_mode[qid] == e12::kModeExactDone || clamped <= 0 || width <= 0) {
        if (tid == 0) qband[qid] = {0.0f, e12::bits_to_float(0x7f7fffffu), 0, 1};
        return;
    }

    for (int i = tid; i < e12::kHistBins; i += kBandThreads) {
        s_lo[0][i] = 0; s_lo[1][i] = 0;
        s_hi[0][i] = 0; s_hi[1][i] = 0;
    }
    if (tid == 0) s_fail = 0;
    __syncthreads();

    const uint32_t* row = bounds_bf16 + static_cast<size_t>(qid) * static_cast<size_t>(max_blocks);
    const int bank = tid & 1;
    int local_fail = 0;

    auto accum_bd = [&](uint32_t bd) {
        const uint16_t lo16 = e12::bounds_lo_bf16(bd);
        const uint16_t hi16 = e12::bounds_hi_bf16(bd);
        if (lo16 == e12::kBf16PosInf || hi16 == e12::kBf16PosInf) {
            local_fail = 1;
            return;
        }
        atomicAdd(&s_lo[bank][hist_bin_from_bf16(lo16)], kR);
        atomicAdd(&s_hi[bank][hist_bin_from_bf16(hi16)], kR);
    };

    const int64_t n_vec = clamped >> 2;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int64_t i = tid; i < n_vec; i += kBandThreads) {
        const uint4 v = row4[i];
        accum_bd(v.x);
        accum_bd(v.y);
        accum_bd(v.z);
        accum_bd(v.w);
    }
    for (int64_t b = (n_vec << 2) + tid; b < clamped; b += kBandThreads) {
        accum_bd(row[b]);
    }
    // Tail block b == nbid with weight w_tail = nkv - nbid * R
    if (tid == 0 && nbid < max_blocks) {
        const int w_tail = static_cast<int>(nkv - nbid * kR);
        if (w_tail > 0) {
            const uint32_t bd = row[nbid];
            const uint16_t lo16 = e12::bounds_lo_bf16(bd);
            const uint16_t hi16 = e12::bounds_hi_bf16(bd);
            if (lo16 == e12::kBf16PosInf || hi16 == e12::kBf16PosInf) {
                local_fail = 1;
            } else {
                atomicAdd(&s_lo[0][hist_bin_from_bf16(lo16)], w_tail);
                atomicAdd(&s_hi[0][hist_bin_from_bf16(hi16)], w_tail);
            }
        }
    }
    if (local_fail) atomicExch(&s_fail, 1);
    __syncthreads();

    if (s_fail != 0) {
        if (tid == 0) qband[qid] = {0.0f, e12::bits_to_float(0x7f7fffffu), 1, 0};
        return;
    }

    for (int i = tid; i < e12::kHistBins; i += kBandThreads) {
        s_lo[0][i] += s_lo[1][i];
        s_hi[0][i] += s_hi[1][i];
    }
    __syncthreads();

    const int b_lo = scan_hist_desc_512(s_lo[0], width, tid, s_wscan, &s_bin);
    const int b_hi = scan_hist_desc_512(s_hi[0], width, tid, s_wscan, &s_bin);
    if (tid == 0) {
        if (b_lo < 0 || b_hi < 0) {
            qband[qid] = {0.0f, e12::bits_to_float(0x7f7fffffu), 1, 0};
        } else {
            const float t_lo = e12::hist_bin_floor(b_lo);
            const float t_hi = e12::hist_bin_ceil(b_hi);
            if (t_lo > t_hi) qband[qid] = {0.0f, e12::bits_to_float(0x7f7fffffu), 1, 0};
            else qband[qid] = {t_lo, t_hi, 0, 0};
        }
    }
}

// Pass-3: Multi-CTA Wave64 split-ballot union FP32 rescore (zero per-CTA histogram scan!).
template <bool BIT_EXACT>
__global__ void __launch_bounds__(kRescoreThreads, 3) gfx906_e12_rescore_kernel(
    E12DecodeGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    const uint32_t* __restrict__ bounds_bf16, const E12QueryBand* __restrict__ qband,
    int64_t max_blocks, float* __restrict__ out,
    unsigned long long* __restrict__ ambig_counter = nullptr) {
    __shared__ __align__(16) float qs[kMaxGroupTok * kHeads * kDim];
    __shared__ int64_t s_nbid[kMaxGroupTok];
    __shared__ int s_skip[kMaxGroupTok], s_full[kMaxGroupTok];
    __shared__ float s_tlo[kMaxGroupTok], s_thi[kMaxGroupTok];

    const int g = static_cast<int>(blockIdx.y);
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    const float* pooled = groups.pooled[g];
    const int tid = static_cast<int>(threadIdx.x);

    if (tid < ntok) {
        const int32_t* stp = steps + static_cast<int64_t>(first + tid) * kStepCount;
        const int64_t nbid = stp[kStepNBid];
        const int64_t clamped = nbid < max_blocks ? nbid : max_blocks;
        s_nbid[tid] = clamped > 0 ? clamped : 0;
        const E12QueryBand qb = qband[first + tid];
        s_skip[tid] = qb.skip;
        s_full[tid] = qb.full;
        s_tlo[tid] = qb.t_lo;
        s_thi[tid] = qb.t_hi;
    }
    __syncthreads();

    int64_t top_nbid = 0;
    bool any_active = false;
    for (int qi = 0; qi < ntok; ++qi) {
        if (s_skip[qi] == 0) {
            any_active = true;
            if (s_nbid[qi] > top_nbid) top_nbid = s_nbid[qi];
        }
    }
    if (!any_active || top_nbid <= 0 ||
        static_cast<int64_t>(blockIdx.x) * (kRescoreSubWarps * 32) >= top_nbid) return;

    const float4* q_src = reinterpret_cast<const float4*>(q_idx + static_cast<size_t>(first) * kHeads * kDim);
    float4* q_dst = reinterpret_cast<float4*>(qs);
    const int q_f4 = ntok * (kHeads * kDim / 4);
    for (int i = tid; i < q_f4; i += kRescoreThreads) q_dst[i] = q_src[i];
    __syncthreads();

    const int swarp = tid >> 5;
    const int lane = tid & 31;
    const int half = swarp & 1;
    const int64_t b_chunk_stride = static_cast<int64_t>(gridDim.x) * kRescoreSubWarps * 32;
    unsigned long long local_ambig = 0ull;

    for (int64_t b0 = (static_cast<int64_t>(blockIdx.x) * kRescoreSubWarps + swarp) * 32;
         b0 < top_nbid; b0 += b_chunk_stride) {
        const int64_t b = b0 + lane;
        unsigned qmask = 0u;
        if (b < top_nbid) {
            for (int qi = 0; qi < ntok; ++qi) {
                if (s_skip[qi] != 0 || b >= s_nbid[qi]) continue;
                bool amb = (s_full[qi] != 0);
                if (!amb) {
                    const uint32_t bd = bounds_bf16[static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks) + static_cast<size_t>(b)];
                    const uint16_t lo16 = e12::bounds_lo_bf16(bd);
                    const uint16_t hi16 = e12::bounds_hi_bf16(bd);
                    if (lo16 == e12::kBf16PosInf || hi16 == e12::kBf16PosInf) {
                        amb = true;
                    } else {
                        const float lo_b = e12::unpack_bf16(lo16);
                        const float hi_b = e12::unpack_bf16(hi16);
                        amb = (hi_b >= s_tlo[qi]) && (lo_b <= s_thi[qi]);
                    }
                }
                if (amb) qmask |= (1u << qi);
            }
        }
        const uint64_t any64 = __ballot(qmask != 0u);
        unsigned any_mask = half ? static_cast<unsigned>(any64 >> 32)
                                 : static_cast<unsigned>(any64 & 0xffffffffu);
        if (ambig_counter != nullptr && lane == 0) local_ambig += static_cast<unsigned long long>(__popc(any_mask));
        while (any_mask != 0u) {
            const int bit = __ffs(any_mask) - 1;
            any_mask &= (any_mask - 1u);
            const int64_t bm = b0 + bit;
            const unsigned bm_qmask = __shfl(qmask, bit, 32);
            const float4 k4 = *reinterpret_cast<const float4*>(pooled + static_cast<size_t>(bm) * kDim + lane * 4);
            for (int qi = 0; qi < ntok; ++qi) {
                if ((bm_qmask & (1u << qi)) == 0u) continue;
                const float* q = qs + static_cast<size_t>(qi) * kHeads * kDim + lane * 4;
                if constexpr (BIT_EXACT) {
                    const float score = exact_shfl_relu_sum_l0(k4, q);
                    if (lane == 0) {
                        out[static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks) + static_cast<size_t>(bm)] = score;
                    }
                } else {
                    const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * kDim);
                    const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * kDim);
                    const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * kDim);
                    const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * kDim);
                    const float score = rs4_relu_sum_l28(
                        k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w,
                        k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w,
                        k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w,
                        k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w, lane);
                    if (lane == 28) {
                        out[static_cast<size_t>(first + qi) * static_cast<size_t>(max_blocks) + static_cast<size_t>(bm)] = score;
                    }
                }
            }
        }
    }
    if (ambig_counter != nullptr && lane == 0 && local_ambig != 0ull) {
        atomicAdd(ambig_counter, local_ambig);
    }
}

inline bool launch_e12_decode_pipeline(
    const E12DecodeGroups& eg, int nq_total, const float* q_idx, const int32_t* steps,
    int64_t max_blocks, int64_t min_blocks, float* scores, void* scratch_base,
    int64_t scratch_nq_cap, int64_t scratch_max_blocks, int e12_mode, bool bit_exact,
    hipStream_t st, unsigned long long* ambig_counter = nullptr) {
    if (eg.ng <= 0 || nq_total <= 0 || nq_total > scratch_nq_cap || max_blocks > scratch_max_blocks) return false;
    int max_nt = 0;
    for (int g = 0; g < eg.ng; ++g) {
        if (eg.ntok[g] > max_nt) max_nt = eg.ntok[g];
    }
    if (max_nt <= 0 || max_nt > kMaxGroupTok) return false;

    const e12::E12ScratchView sv = e12::e12_scratch_view(scratch_base, scratch_nq_cap, scratch_max_blocks);
    auto* qband = reinterpret_cast<E12QueryBand*>(sv.qhist);

    const unsigned bx = (eg.ng == 1) ? 120u : (120u / static_cast<unsigned>(eg.ng) < 16u ? 16u : 120u / static_cast<unsigned>(eg.ng));
    const unsigned rx = (eg.ng == 1) ? 180u : (180u / static_cast<unsigned>(eg.ng) < 24u ? 24u : 180u / static_cast<unsigned>(eg.ng));

    auto launch_all = [&](auto mode_tag, auto be_tag) {
        constexpr int M = decltype(mode_tag)::value;
        constexpr bool BE = decltype(be_tag)::value;
        if (max_nt <= 2) {
            gfx906_e12_pass1_score_kernel<M, 2, BE><<<dim3(bx, (unsigned) eg.ng), kPass1Threads, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode);
        } else if (max_nt <= 4) {
            gfx906_e12_pass1_score_kernel<M, 4, BE><<<dim3(bx, (unsigned) eg.ng), kPass1Threads, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode);
        } else {
            gfx906_e12_pass1_score_kernel<M, 8, BE><<<dim3(bx, (unsigned) eg.ng), kPass1Threads, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode);
        }
        gfx906_e12_band_find_kernel<<<(unsigned) nq_total, kBandThreads, 0, st>>>(
            sv.bounds_bf16, steps, sv.q_mode, max_blocks, qband);
        gfx906_e12_rescore_kernel<BE><<<dim3(rx, (unsigned) eg.ng), kRescoreThreads, 0, st>>>(
            eg, q_idx, steps, sv.bounds_bf16, qband, max_blocks, scores, ambig_counter);
    };

    if (e12_mode == e12::kE12ModeFp16) {
        if (bit_exact) launch_all(std::integral_constant<int, e12::kE12ModeFp16>{}, std::true_type{});
        else           launch_all(std::integral_constant<int, e12::kE12ModeFp16>{}, std::false_type{});
    } else if (e12_mode == e12::kE12ModeInt8) {
        if (bit_exact) launch_all(std::integral_constant<int, e12::kE12ModeInt8>{}, std::true_type{});
        else           launch_all(std::integral_constant<int, e12::kE12ModeInt8>{}, std::false_type{});
    } else {
        return false;
    }
    return hipGetLastError() == hipSuccess;
}
#endif  // !STRATA_GFX906_E12_INDEXER_ONLY

}  // namespace strata::kernels::gfx906_e12
