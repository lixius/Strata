// engine/src/nemochonk/nc_expert_cache.hpp
// Hybrid MI50 HBM2 Adaptive Slot Cache (~21.5 GiB) + 18-Thread Xeon AVX2 mxfp4_q8_0 Host Pool
// for NemoChonk-Nano-95B-A7B-Preview (28 trunk MoE layers + 1 MTP MoE layer = 29 parameterized layers).
//
// Features:
//   - Maps `experts.bin` (44.625 GiB) with MADV_HUGEPAGE (+ optional mlock2(MLOCK_ONFAULT))
//     and supports an additional MTP expert bank (layer 28, 512 experts = 1.594 GiB)
//   - Parameterized `num_moe_layers` (default 29 = 28 trunk + 1 MTP; works with any N >= 1)
//   - Repacks VRAM-resident experts into 64-row SoA (`SoA64`, +0 B VRAM) for peak gfx906 bandwidth
//   - Persistent 18-thread Xeon AVX2+FMA+F16C worker pool pinned to physical cores 0..17,
//     hybrid spin/futex wakeup (<1 us latency), row-chunk parallelism (even 1 miss saturates 18 cores!),
//     and multi-token shared-weight AVX2 `mxfp4_q8_0` batching (3-4x less DDR4 traffic on MTP verify & prefill!)
//   - True GPU/CPU overlap via split `submit_layer_cpu(...)` / `launch_layer_gpu(...)` / `wait_and_merge_cpu(...)`
//     (leverages NemoChonk's `shortcut_moe_pos1 = true` so CPU misses overlap with mixer + shared + GPU hits!)
//   - Async EMA frequency slot promotion + binary profile save/load
//
// Opt-out env flags:
//   STRATA_NC_MOE_AVX2_MT=0         -> forces single-token strata::quant::dot_kernel(MXFP4) per pair on CPU
//   STRATA_NC_MOE_PIN_CPU=0         -> disables pthread CPU affinity pinning
//   STRATA_NC_MOE_GPU_STREAM_MISS=0 -> disables PCIe-to-GPU streaming of high-count miss experts during prefill
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "gfx906_nc_moe.cuh"
#include "nc_format.h"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

namespace nc_moe {

// ============================================================================
// Exact CPU MXFP4 x Q8_0 Kernels (Bit-aligned with strata::quant & gfx906 GPU)
// ============================================================================

inline constexpr int8_t kCpuFp4Table[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline float cpu_e8m0_to_fp32_half(uint8_t e) noexcept {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    float r;
    std::memcpy(&r, &bits, sizeof(float));
    return r;
}

static inline float cpu_fp16_to_fp32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

static inline uint16_t cpu_fp32_to_fp16(float f) noexcept {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

static inline float cpu_clamped_relu2(float x) noexcept {
    if (x <= 0.0f) return 0.0f;
    if (x >= 160.0f) return kClampScale * kClampScale;
    const float c = kClampScale * std::tanh(x * kInvClampScale);
    return c * c;
}

#if defined(__AVX2__)
// Fast 8-wide branchless AVX2 ClampedReLU2(16.0): (16 * tanh(max(x, 0) / 16))^2.
// Piecewise (< 2 ULP vs libm std::tanh across all finite FP32):
//   z in [0, 0.5]  : degree-11 odd Taylor/minimax polynomial (exact to < 1e-7)
//   z in (0.5, 9]  : (1 - exp(-2z)) / (1 + exp(-2z)) via Cody-Waite range-reduced exp2
//   z > 9.0        : saturated 1.0f -> 256.0f
static inline __m256 cpu_clamped_relu2_avx2(__m256 x) noexcept {
    const __m256 zero  = _mm256_setzero_ps();
    const __m256 z_raw = _mm256_mul_ps(_mm256_max_ps(x, zero), _mm256_set1_ps(kInvClampScale));
    const __m256 z     = _mm256_min_ps(z_raw, _mm256_set1_ps(9.0f));

    // Branch 1: small z <= 0.5 -> z * (1 + z^2 * P(z^2))
    const __m256 z2 = _mm256_mul_ps(z, z);
    __m256 p = _mm256_set1_ps(-0.008863235529902197f);                   // -1382 / 155925
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(0.021869488536155203f));   // +62 / 2835
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(-0.05396825396825397f));   // -17 / 315
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(0.13333333333333333f));    // +2 / 15
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(-0.3333333333333333f));    // -1 / 3
    const __m256 th_small = _mm256_fmadd_ps(_mm256_mul_ps(z, z2), p, z);

    // Branch 2: z > 0.5 -> e = exp(-2z) in [1.5e-8, 0.368], th = (1 - e) / (1 + e)
    const __m256 t = _mm256_mul_ps(z, _mm256_set1_ps(-2.0f));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(t, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite split of ln(2): 0.693145751953125 + 1.4286068203094172e-6
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), t);
    r        = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.4286068203094172e-6f), r);
    __m256 ep = _mm256_set1_ps(0.0013888889f);                           // 1/720
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.0083333338f));          // 1/120
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.0416666679f));          // 1/24
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.1666666716f));          // 1/6
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(0.5f));                   // 1/2
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(1.0f));
    ep = _mm256_fmadd_ps(ep, r, _mm256_set1_ps(1.0f));
    const __m256i ki   = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    const __m256 e     = _mm256_mul_ps(ep, pow2k);
    const __m256 one   = _mm256_set1_ps(1.0f);
    const __m256 th_lg = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

    const __m256 use_lg = _mm256_cmp_ps(z, _mm256_set1_ps(0.5f), _CMP_GT_OQ);
    const __m256 th     = _mm256_blendv_ps(th_small, th_lg, use_lg);
    const __m256 c      = _mm256_mul_ps(th, _mm256_set1_ps(kClampScale));
    return _mm256_mul_ps(c, c);
}

static inline void cpu_quantize_q8_0_block32(const float* src32, NcBlockQ8_0* dst) noexcept {
    const __m256 v0 = _mm256_loadu_ps(src32 + 0);
    const __m256 v1 = _mm256_loadu_ps(src32 + 8);
    const __m256 v2 = _mm256_loadu_ps(src32 + 16);
    const __m256 v3 = _mm256_loadu_ps(src32 + 24);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    __m256 m   = _mm256_max_ps(m01, m23);
    __m128 ml  = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    ml = _mm_max_ps(ml, _mm_movehl_ps(ml, ml));
    ml = _mm_max_ss(ml, _mm_shuffle_ps(ml, ml, 1));
    const float amax = _mm_cvtss_f32(ml);

    const uint16_t dh = cpu_fp32_to_fp16(amax * (1.0f / 127.0f));
    const float d_f16 = cpu_fp16_to_fp32(dh);
    const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
    dst->d = dh;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i vhi = _mm256_set1_epi32(127);
    __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)), vlo), vhi);
    __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)), vlo), vhi);
    __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)), vlo), vhi);
    __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)), vlo), vhi);

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst->qs), b03);
}

static inline void cpu_apply_relu2_and_quantize_q8_0(const float* src32, NcBlockQ8_0* dst) noexcept {
    // Reference fallback path (used when STRATA_NC_MOE_AVX2_MT=0): exact libm std::tanh
    alignas(32) float act[32];
    for (int i = 0; i < 32; ++i) act[i] = cpu_clamped_relu2(src32[i]);
    cpu_quantize_q8_0_block32(act, dst);
}

// Fused ClampedReLU2(16.0) + non-negative quantization directly into 32B-aligned uint8 qs[32]
// and FP32 scale `d_out`:
//   u8_mode=true  (Plan A): full 8-bit [0, 255] + exact FP32 scale (2x finer, zero FP16 underflow!)
//   u8_mode=false (legacy): [0, 127] + FP16-rounded scale (bit-exact with NcBlockQ8_0)
// Both feed zero-vpsignb `_mm256_maddubs_epi16(u8_act, i8_w)` directly (max 255*12*2 = 6120 << 32767)!
static inline void cpu_apply_relu2_and_quantize_nonneg_avx2(
    const float* __restrict__ src32,
    uint8_t* __restrict__ qs32_aligned,
    float* __restrict__ d_out,
    bool u8_mode = true) noexcept {
    const __m256 v0 = cpu_clamped_relu2_avx2(_mm256_loadu_ps(src32 + 0));
    const __m256 v1 = cpu_clamped_relu2_avx2(_mm256_loadu_ps(src32 + 8));
    const __m256 v2 = cpu_clamped_relu2_avx2(_mm256_loadu_ps(src32 + 16));
    const __m256 v3 = cpu_clamped_relu2_avx2(_mm256_loadu_ps(src32 + 24));
    __m256 m  = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
    __m128 ml = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    ml = _mm_max_ps(ml, _mm_movehl_ps(ml, ml));
    ml = _mm_max_ss(ml, _mm_shuffle_ps(ml, ml, 1));
    const float amax = _mm_cvtss_f32(ml);

    const __m256i vzero = _mm256_setzero_si256();
    if (u8_mode) {
        const float d   = amax * (1.0f / 255.0f);
        const float inv = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
        *d_out = d;
        const __m256  vinv = _mm256_set1_ps(inv);
        const __m256i vhi  = _mm256_set1_epi32(255);
        __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)), vzero), vhi);
        __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)), vzero), vhi);
        __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)), vzero), vhi);
        __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)), vzero), vhi);

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        __m256i b03 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(qs32_aligned), b03);
    } else {
        const uint16_t dh = cpu_fp32_to_fp16(amax * (1.0f / 127.0f));
        const float d_f16 = cpu_fp16_to_fp32(dh);
        const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
        *d_out = d_f16;

        const __m256  vinv = _mm256_set1_ps(inv);
        const __m256i vhi  = _mm256_set1_epi32(127);
        __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)), vzero), vhi);
        __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)), vzero), vhi);
        __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)), vzero), vhi);
        __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)), vzero), vhi);

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(qs32_aligned), b03);
    }
}
#else
static inline void cpu_quantize_q8_0_block32(const float* src32, NcBlockQ8_0* dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    const uint16_t dh = cpu_fp32_to_fp16(amax * (1.0f / 127.0f));
    const float d_f16 = cpu_fp16_to_fp32(dh);
    const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
    dst->d = dh;
    for (int i = 0; i < 32; ++i) {
        int q = (int)std::nearbyintf(src32[i] * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        dst->qs[i] = (int8_t)q;
    }
}

static inline void cpu_apply_relu2_and_quantize_q8_0(const float* src32, NcBlockQ8_0* dst) noexcept {
    float act[32];
    for (int i = 0; i < 32; ++i) act[i] = cpu_clamped_relu2(src32[i]);
    cpu_quantize_q8_0_block32(act, dst);
}
#endif

#if defined(__AVX2__)
static inline __m256i cpu_avx2_mul_add_epi8(__m256i a, __m256i b) noexcept {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i sy = _mm256_sign_epi8(b, a);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline float cpu_avx2_hsum8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Multi-token shared-weight AVX2 MXFP4 x Q8_0 dot product (zero YMM spill, hoisted abs(q4),
// pre-unpacked FP32 activation scales x_d[MT][nb]):
// Supports both NcBlockQ8_0 (legacy FP16 d) and NcQ8_0Gpu (Plan A FP32 d) via template XBlock!
template <int MT, typename XBlock = NcBlockQ8_0>
static inline void cpu_dot_mxfp4_q8_0_mt_avx2(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const XBlock* const (&xrows)[MT],
    const float (&x_d)[MT][kHiddenBlocks],
    float (&out)[MT]) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kCpuFp4Table));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    const __m256i mone   = _mm256_set1_epi16(1);

    if constexpr (MT == 1) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            if (ib + 6 < nb) _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
            const __m128i q4a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 0].qs));
            const __m128i q4b  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 1].qs));
            const __m256i q4v0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
            const __m256i q4v1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4b, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4b, 4), m4b)), 1);
            const __m256i ax0  = _mm256_sign_epi8(q4v0, q4v0);
            const __m256i ax1  = _mm256_sign_epi8(q4v1, q4v1);
            const float sw0    = cpu_e8m0_to_fp32_half(wrow[ib + 0].e);
            const float sw1    = cpu_e8m0_to_fp32_half(wrow[ib + 1].e);
            const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[0][ib + 0].qs));
            const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[0][ib + 1].qs));
            const __m256i p0   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(q8_0, q4v0)), mone);
            const __m256i p1   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(q8_1, q4v1)), mone);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[0][ib + 0] * sw0), _mm256_cvtepi32_ps(p0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[0][ib + 1] * sw1), _mm256_cvtepi32_ps(p1), acc1);
        }
        out[0] = cpu_avx2_hsum8(_mm256_add_ps(acc0, acc1));
        return;
    }

    if constexpr (MT == 2) {
        // MT=2 fits 2x unrolled dual accumulators cleanly inside 16 YMM registers (0 stack spill)
        __m256 acc0_0 = _mm256_setzero_ps(), acc0_1 = _mm256_setzero_ps();
        __m256 acc1_0 = _mm256_setzero_ps(), acc1_1 = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            if (ib + 6 < nb) _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
            const __m128i q4a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 0].qs));
            const __m128i q4b  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 1].qs));
            const __m256i q4v0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
            const __m256i q4v1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4b, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4b, 4), m4b)), 1);
            const __m256i ax0  = _mm256_sign_epi8(q4v0, q4v0);
            const __m256i ax1  = _mm256_sign_epi8(q4v1, q4v1);
            const float sw0    = cpu_e8m0_to_fp32_half(wrow[ib + 0].e);
            const float sw1    = cpu_e8m0_to_fp32_half(wrow[ib + 1].e);

            {
                const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[0][ib + 0].qs));
                const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[0][ib + 1].qs));
                const __m256i p0   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(q8_0, q4v0)), mone);
                const __m256i p1   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(q8_1, q4v1)), mone);
                acc0_0 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[0][ib + 0] * sw0), _mm256_cvtepi32_ps(p0), acc0_0);
                acc0_1 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[0][ib + 1] * sw1), _mm256_cvtepi32_ps(p1), acc0_1);
            }
            {
                const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[1][ib + 0].qs));
                const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[1][ib + 1].qs));
                const __m256i p0   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(q8_0, q4v0)), mone);
                const __m256i p1   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(q8_1, q4v1)), mone);
                acc1_0 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[1][ib + 0] * sw0), _mm256_cvtepi32_ps(p0), acc1_0);
                acc1_1 = _mm256_fmadd_ps(_mm256_set1_ps(x_d[1][ib + 1] * sw1), _mm256_cvtepi32_ps(p1), acc1_1);
            }
        }
        out[0] = cpu_avx2_hsum8(_mm256_add_ps(acc0_0, acc0_1));
        out[1] = cpu_avx2_hsum8(_mm256_add_ps(acc1_0, acc1_1));
        return;
    }

    // MT=3,4: single accumulator per token (<= 12 YMM live -> 0 x86 stack spill!), hoisted abs(q4v)!
    __m256 acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if ((ib & 3) == 0 && ib + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
        }
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib].qs));
        const __m256i q4v = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        const __m256i ax  = _mm256_sign_epi8(q4v, q4v);
        const float   sw  = cpu_e8m0_to_fp32_half(wrow[ib].e);

        for (int m = 0; m < MT; ++m) {
            const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[m][ib].qs));
            const __m256i p   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q8v, q4v)), mone);
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib] * sw), _mm256_cvtepi32_ps(p), acc[m]);
        }
    }

    for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(acc[m]);
}

// Unpack one MXFP4 weight row ONCE into L1D-resident aligned arrays (reused across 5..16 tokens in prefill!).
static inline void cpu_unpack_mxfp4_row_avx2(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    int8_t (*__restrict__ wq4)[32],
    uint8_t (*__restrict__ wax)[32],
    float* __restrict__ wsw) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kCpuFp4Table));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    for (int ib = 0; ib < nb; ++ib) {
        if ((ib & 3) == 0 && ib + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
        }
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib].qs));
        const __m256i q4v = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        const __m256i ax  = _mm256_sign_epi8(q4v, q4v);
        _mm256_store_si256(reinterpret_cast<__m256i*>(wq4[ib]), q4v);
        _mm256_store_si256(reinterpret_cast<__m256i*>(wax[ib]), ax);
        wsw[ib] = cpu_e8m0_to_fp32_half(wrow[ib].e);
    }
}

// Dot 1..4 tokens against an already-unpacked L1D weight row (zero nibble unpack, zero DDR4 traffic, 0 YMM spill!)
template <int MT, typename XBlock = NcBlockQ8_0>
static inline void cpu_dot_unpacked_mt_avx2(
    int nb,
    const int8_t (*__restrict__ wq4)[32],
    const uint8_t (*__restrict__ wax)[32],
    const float* __restrict__ wsw,
    const XBlock* const* __restrict__ xrows,
    const float* const* __restrict__ x_d,
    float* __restrict__ out) noexcept {
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i q4v = _mm256_load_si256(reinterpret_cast<const __m256i*>(wq4[ib]));
        const __m256i ax  = _mm256_load_si256(reinterpret_cast<const __m256i*>(wax[ib]));
        const float   sw  = wsw[ib];
        for (int m = 0; m < MT; ++m) {
            const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[m][ib].qs));
            const __m256i p   = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(q8v, q4v)), mone);
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib] * sw), _mm256_cvtepi32_ps(p), acc[m]);
        }
    }
    for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(acc[m]);
}

// Fast W2 unpack (non-negative Q8 activations in [0, 127] from ClampedReLU2):
// No wax[] array needed -> 50% smaller L1D footprint, zero vpsignb in unpack AND dot loop!
static inline void cpu_unpack_mxfp4_row_q4_only_avx2(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    int8_t (*__restrict__ wq4)[32],
    float* __restrict__ wsw) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kCpuFp4Table));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    for (int ib = 0; ib < nb; ++ib) {
        if ((ib & 3) == 0 && ib + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
        }
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib].qs));
        const __m256i q4v = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(wq4[ib]), q4v);
        wsw[ib] = cpu_e8m0_to_fp32_half(wrow[ib].e);
    }
}

using NcQs32Ptr = const uint8_t (*)[32];

// W2 prefill dot (non-negative 32B-aligned uint8 qs[ib] in [0, 127] x unpacked int8 wq4[ib] in [-12, 12]):
// Direct _mm256_maddubs_epi16(q8v, q4v) -> ZERO vpsignb, ZERO wax load, 100% aligned loads, bit-exact!
template <int MT>
static inline void cpu_dot_unpacked_nonneg_mt_avx2(
    int nb,
    const int8_t (*__restrict__ wq4)[32],
    const float* __restrict__ wsw,
    const NcQs32Ptr* __restrict__ xqs,
    const float* const* __restrict__ x_d,
    float* __restrict__ out) noexcept {
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256i q4v = _mm256_load_si256(reinterpret_cast<const __m256i*>(wq4[ib]));
        const float   sw  = wsw[ib];
        for (int m = 0; m < MT; ++m) {
            const __m256i q8v = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs[m][ib]));
            const __m256i p   = _mm256_madd_epi16(_mm256_maddubs_epi16(q8v, q4v), mone);
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib] * sw), _mm256_cvtepi32_ps(p), acc[m]);
        }
    }
    for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(acc[m]);
}

// W2 decode/verify direct dot (MT=1..4, non-negative 32B-aligned uint8 qs in [0, 127] -> zero vpsignb!).
template <int MT>
static inline void cpu_dot_mxfp4_nonneg_mt_avx2(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const NcQs32Ptr* __restrict__ xqs,
    const float* const* __restrict__ x_d,
    float* __restrict__ out) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kCpuFp4Table));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    const __m256i mone   = _mm256_set1_epi16(1);
    if constexpr (MT <= 2) {
        __m256 acc0[MT], acc1[MT];
        for (int m = 0; m < MT; ++m) { acc0[m] = _mm256_setzero_ps(); acc1[m] = _mm256_setzero_ps(); }
        for (int ib = 0; ib + 1 < nb; ib += 2) {
            if (ib + 6 < nb) _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
            const __m128i q4a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 0].qs));
            const __m128i q4b  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 1].qs));
            const __m256i q4v0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
            const __m256i q4v1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4b, m4b))),
                _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4b, 4), m4b)), 1);
            const float sw0 = cpu_e8m0_to_fp32_half(wrow[ib + 0].e);
            const float sw1 = cpu_e8m0_to_fp32_half(wrow[ib + 1].e);
            for (int m = 0; m < MT; ++m) {
                const __m256i q8_0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs[m][ib + 0]));
                const __m256i q8_1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs[m][ib + 1]));
                const __m256i p0   = _mm256_madd_epi16(_mm256_maddubs_epi16(q8_0, q4v0), mone);
                const __m256i p1   = _mm256_madd_epi16(_mm256_maddubs_epi16(q8_1, q4v1), mone);
                acc0[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib + 0] * sw0), _mm256_cvtepi32_ps(p0), acc0[m]);
                acc1[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib + 1] * sw1), _mm256_cvtepi32_ps(p1), acc1[m]);
            }
        }
        for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(_mm256_add_ps(acc0[m], acc1[m]));
        return;
    }
    __m256 acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if ((ib & 3) == 0 && ib + 6 < nb) _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib].qs));
        const __m256i q4v = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        const float sw = cpu_e8m0_to_fp32_half(wrow[ib].e);
        for (int m = 0; m < MT; ++m) {
            const __m256i q8v = _mm256_load_si256(reinterpret_cast<const __m256i*>(xqs[m][ib]));
            const __m256i p   = _mm256_madd_epi16(_mm256_maddubs_epi16(q8v, q4v), mone);
            acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(x_d[m][ib] * sw), _mm256_cvtepi32_ps(p), acc[m]);
        }
    }
    for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(acc[m]);
}

// Non-temporal AVX2 streaming copy into 32B-aligned pinned DMA staging buffers (eliminates RFO & L3 pollution!)
static inline void cpu_copy_nt_avx2(void* __restrict__ dst, const void* __restrict__ src, size_t bytes) noexcept {
    auto* d       = reinterpret_cast<uint8_t*>(dst);
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    size_t i = 0;
    // Align dst to 32 bytes if needed
    while (i < bytes && ((reinterpret_cast<uintptr_t>(d + i) & 31u) != 0u)) {
        d[i] = s[i];
        ++i;
    }
    for (; i + 128 <= bytes; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 0));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 96), v3);
    }
    for (; i < bytes; ++i) d[i] = s[i];
    _mm_sfence();
}
#endif

static inline void cpu_dot_mxfp4_q8_0_scalar(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const NcBlockQ8_0* __restrict__ xrow,
    float* out) noexcept {
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = cpu_fp16_to_fp32(xrow[ib].d) * cpu_e8m0_to_fp32_half(wrow[ib].e);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = wrow[ib].qs[j];
            sumi += (int)xrow[ib].qs[j]      * (int)kCpuFp4Table[b & 0x0Fu];
            sumi += (int)xrow[ib].qs[j + 16] * (int)kCpuFp4Table[b >> 4];
        }
        sumf += d * (float)sumi;
    }
    *out = sumf;
}

static inline void cpu_dot_mxfp4_f32d_scalar(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const NcQ8_0Gpu* __restrict__ xrow,
    float* out) noexcept {
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = xrow[ib].d * cpu_e8m0_to_fp32_half(wrow[ib].e);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = wrow[ib].qs[j];
            sumi += (int)xrow[ib].qs[j]      * (int)kCpuFp4Table[b & 0x0Fu];
            sumi += (int)xrow[ib].qs[j + 16] * (int)kCpuFp4Table[b >> 4];
        }
        sumf += d * (float)sumi;
    }
    *out = sumf;
}

static inline void cpu_apply_relu2_and_quantize_u8_scalar(
    const float* __restrict__ src32,
    uint8_t* __restrict__ qs32,
    float* __restrict__ d_out) noexcept {
    float act[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        act[i] = cpu_clamped_relu2(src32[i]);
        if (act[i] > amax) amax = act[i];
    }
    const float d   = amax * (1.0f / 255.0f);
    const float inv = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
    *d_out = d;
    for (int i = 0; i < 32; ++i) {
        int q = (int)std::nearbyintf(act[i] * inv);
        if (q < 0) q = 0;
        else if (q > 255) q = 255;
        qs32[i] = (uint8_t)q;
    }
}

static inline void cpu_dot_mxfp4_u8_scalar(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const uint8_t (*__restrict__ xqs)[32],
    const float* __restrict__ x_d,
    float* out) noexcept {
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = x_d[ib] * cpu_e8m0_to_fp32_half(wrow[ib].e);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = wrow[ib].qs[j];
            sumi += (int)xqs[ib][j]      * (int)kCpuFp4Table[b & 0x0Fu];
            sumi += (int)xqs[ib][j + 16] * (int)kCpuFp4Table[b >> 4];
        }
        sumf += d * (float)sumi;
    }
    *out = sumf;
}

inline bool moe_cpu_avx2_mt_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_AVX2_MT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool moe_cpu_pin_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_PIN_CPU");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool moe_gpu_stream_miss_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_GPU_STREAM_MISS");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// ============================================================================
// Persistent 18-Thread Xeon AVX2 Worker Pool (expert-centric L1/L2 W1 -> W2)
// ============================================================================
static constexpr int kMaxCpuGroup = 16;

struct CpuMissGroup {
    const uint8_t* expert_ptr             = nullptr; // raw AoS [w1 | w2], kExpertBytes
    int32_t count                         = 0;       // 1..16 tokens sharing this expert (1x DDR4 load!)
    int32_t tok_idx[kMaxCpuGroup]         = {};      // index into x_latent_q8 [T, 24]
    int32_t miss_out_idx[kMaxCpuGroup]    = {};      // index into miss_out [n_miss, 768]
};

// Persistent 2-thread AVX2 non-temporal DMA staging copy helper pinned to dedicated physical cores 18 & 19
// (never collides with NcCpuExpertPool workers pinned to cores 0..17, and never mutates caller thread affinity!).
// Splits 3.34 MB expert copies across Cores 18 & 19 -> deterministic 12.2 GB/s (92% of PCIe Gen3 x16)!
class NcNtCopyHelper {
public:
    NcNtCopyHelper() = default;
    ~NcNtCopyHelper() { shutdown(); }
    NcNtCopyHelper(const NcNtCopyHelper&) = delete;
    NcNtCopyHelper& operator=(const NcNtCopyHelper&) = delete;

    void init(int core0 = 18, int core1 = 19) {
        shutdown();
        cores_[0] = core0;
        cores_[1] = core1;
        stop_.store(false, std::memory_order_release);
        gen_.store(0, std::memory_order_release);
        done_count_.store(0, std::memory_order_release);
        sleeping_.store(0, std::memory_order_release);
        for (int i = 0; i < 2; ++i) {
            th_[i] = std::thread([this, i]() { loop(i); });
        }
    }

    void shutdown() {
        if (!th_[0].joinable() && !th_[1].joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (int i = 0; i < 2; ++i) {
            if (th_[i].joinable()) th_[i].join();
        }
    }

    void copy(void* dst, const void* src, size_t bytes) noexcept {
#if defined(__AVX2__)
        if (!th_[0].joinable() || bytes < 262144u) {
            cpu_copy_nt_avx2(dst, src, bytes);
            return;
        }
        const size_t half = (bytes / 2u) & ~size_t(127u);
        dsts_[0]  = reinterpret_cast<uint8_t*>(dst);
        srcs_[0]  = reinterpret_cast<const uint8_t*>(src);
        bytes_[0] = half;
        dsts_[1]  = reinterpret_cast<uint8_t*>(dst) + half;
        srcs_[1]  = reinterpret_cast<const uint8_t*>(src) + half;
        bytes_[1] = bytes - half;
        done_count_.store(0, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        while (done_count_.load(std::memory_order_acquire) < 2) {
            _mm_pause();
        }
#else
        std::memcpy(dst, src, bytes);
#endif
    }

private:
    void loop(int idx) {
#if defined(__linux__)
        if (moe_cpu_pin_on()) {
            const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpu >= 20 && cores_[idx] >= 0 && cores_[idx] < ncpu) {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                CPU_SET(cores_[idx], &cpuset);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
            }
        }
#endif
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 200000) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                } else {
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return gen_.load(std::memory_order_seq_cst) != seen ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = gen_.load(std::memory_order_acquire);
#if defined(__AVX2__)
            cpu_copy_nt_avx2(dsts_[idx], srcs_[idx], bytes_[idx]);
#else
            std::memcpy(dsts_[idx], srcs_[idx], bytes_[idx]);
#endif
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int cores_[2] = {18, 19};
    std::thread th_[2];
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_{0};
    uint8_t* dsts_[2]       = {};
    const uint8_t* srcs_[2] = {};
    size_t bytes_[2]        = {};
};

class NcCpuExpertPool {
public:
    static constexpr int kW1ChunkRows = 64;  // 4096 / 64 = 64 chunks/expert (2 Q8_0 blocks/chunk -> finer balance!)
    static constexpr int kW1Chunks    = kExpertHidden / kW1ChunkRows; // 64
    static constexpr int kW2ChunkRows = 32;  // 768 / 32 = 24 chunks/expert (>= 18 cores even for 1 miss expert!)
    static constexpr int kW2Chunks    = kLatentDim / kW2ChunkRows;    // 24

    NcCpuExpertPool() = default;
    ~NcCpuExpertPool() { shutdown(); }
    NcCpuExpertPool(const NcCpuExpertPool&) = delete;
    NcCpuExpertPool& operator=(const NcCpuExpertPool&) = delete;

    void init(int num_workers = 18) {
        shutdown();
        if (num_workers < 1) num_workers = 1;
        n_workers_ = num_workers;

        // Resolve strata::quant AVX2 mxfp4_q8_0 dot function for single-token / fallback verification
        const auto* dk = strata::quant::dot_kernel(strata::quant::Type::MXFP4, strata::quant::Arith::Avx2);
        if (!dk) dk = strata::quant::dot_kernel(strata::quant::Type::MXFP4, strata::quant::Arith::Generic);
        strata_dot_fn_ = dk ? dk->fn : nullptr;

        stop_.store(false, std::memory_order_release);
        gen_.store(0, std::memory_order_release);
        workers_.reserve((size_t)n_workers_);
        for (int w = 0; w < n_workers_; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        n_workers_ = 0;
    }

    // Asynchronous submission: returns immediately while 18 Xeon threads compute W1 + ClampedReLU2 + quant + W2!
    void submit(
        const CpuMissGroup* groups, int n_groups,
        const NcBlockQ8_0* x_latent_q8,
        float* miss_out,
        const NcQ8_0Gpu* x_latent_f32d = nullptr,
        bool u8_act = true) {
        if (n_groups <= 0) {
            in_flight_ = false;
            return;
        }
        // Ensure scratch intermediate buffer for all active miss pairs
        int total_pairs = 0;
        for (int g = 0; g < n_groups; ++g) total_pairs += groups[g].count;
        cur_use_mt_ = moe_cpu_avx2_mt_on();
        cur_u8_act_ = u8_act;
        if (cur_use_mt_ || cur_u8_act_) {
            if ((int)mid_q8_qs_.size() < total_pairs * kHiddenBlocks) {
                mid_q8_qs_.resize((size_t)total_pairs * kHiddenBlocks);
                mid_q8_d_.resize((size_t)total_pairs * kHiddenBlocks);
            }
        } else {
            if ((int)mid_q8_buf_.size() < total_pairs * kHiddenBlocks) {
                mid_q8_buf_.resize((size_t)total_pairs * kHiddenBlocks);
            }
        }

        cur_groups_     = groups;
        cur_n_groups_   = n_groups;
        cur_x_q8_       = x_latent_q8;
        cur_x_q8_f32d_  = x_latent_f32d;
        cur_miss_out_   = miss_out;

        w1_next_.store(0, std::memory_order_relaxed);
        w1_done_chunks_.store(0, std::memory_order_relaxed);
        w2_next_.store(0, std::memory_order_relaxed);
        workers_done_.store(0, std::memory_order_release);

        in_flight_ = true;
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    void wait() {
        if (!in_flight_) return;
        // Brief spin then yield/wait for all workers to finish
        while (workers_done_.load(std::memory_order_acquire) < n_workers_) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        in_flight_ = false;
    }

    int num_workers() const noexcept { return n_workers_; }
    strata::quant::DotFn strata_dot_fn() const noexcept { return strata_dot_fn_; }

private:
    template <typename XBlock>
    void run_w1_chunk_typed(const CpuMissGroup& grp, const NcBlockMxfp4* w1, int row0, const XBlock* x_base) noexcept {
        const int cnt = grp.count;
        auto get_xd = [](const XBlock& b) -> float {
            if constexpr (std::is_same_v<XBlock, NcQ8_0Gpu>) return b.d;
            else return cpu_fp16_to_fp32(b.d);
        };

        alignas(32) float raw_vals[kMaxCpuGroup][32];
#if defined(__AVX2__)
        const bool use_mt = cur_use_mt_ && (cnt >= 2 || std::is_same_v<XBlock, NcQ8_0Gpu>);
        if (use_mt && cnt >= 5) {
            const XBlock* xs_all[kMaxCpuGroup];
            float x_d_all[kMaxCpuGroup][kLatentBlocks];
            const float* xdp_all[kMaxCpuGroup];
            for (int m = 0; m < cnt; ++m) {
                const XBlock* xr = x_base + (size_t)grp.tok_idx[m] * kLatentBlocks;
                xs_all[m]  = xr;
                xdp_all[m] = x_d_all[m];
                for (int ib = 0; ib < kLatentBlocks; ++ib) x_d_all[m][ib] = get_xd(xr[ib]);
            }
            alignas(32) int8_t  wq4[kLatentBlocks][32];
            alignas(32) uint8_t wax[kLatentBlocks][32];
            float wsw[kLatentBlocks];
            for (int blk2 = 0; blk2 < 2; ++blk2) {
                const int rbase = blk2 * 32;
                const int out_blk = (row0 >> 5) + blk2;
                for (int r = 0; r < 32; ++r) {
                    cpu_unpack_mxfp4_row_avx2(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, wq4, wax, wsw);
                    for (int m0 = 0; m0 < cnt; m0 += 4) {
                        const int rem = cnt - m0;
                        float out4[4];
                        if (rem >= 4) {
                            cpu_dot_unpacked_mt_avx2<4, XBlock>(kLatentBlocks, wq4, wax, wsw, xs_all + m0, xdp_all + m0, out4);
                            raw_vals[m0 + 0][r] = out4[0]; raw_vals[m0 + 1][r] = out4[1];
                            raw_vals[m0 + 2][r] = out4[2]; raw_vals[m0 + 3][r] = out4[3];
                        } else if (rem == 3) {
                            cpu_dot_unpacked_mt_avx2<3, XBlock>(kLatentBlocks, wq4, wax, wsw, xs_all + m0, xdp_all + m0, out4);
                            raw_vals[m0 + 0][r] = out4[0]; raw_vals[m0 + 1][r] = out4[1]; raw_vals[m0 + 2][r] = out4[2];
                        } else if (rem == 2) {
                            cpu_dot_unpacked_mt_avx2<2, XBlock>(kLatentBlocks, wq4, wax, wsw, xs_all + m0, xdp_all + m0, out4);
                            raw_vals[m0 + 0][r] = out4[0]; raw_vals[m0 + 1][r] = out4[1];
                        } else {
                            cpu_dot_unpacked_mt_avx2<1, XBlock>(kLatentBlocks, wq4, wax, wsw, xs_all + m0, xdp_all + m0, out4);
                            raw_vals[m0 + 0][r] = out4[0];
                        }
                    }
                }
                for (int m = 0; m < cnt; ++m) {
                    const size_t bid = (size_t)grp.miss_out_idx[m] * kHiddenBlocks + out_blk;
                    cpu_apply_relu2_and_quantize_nonneg_avx2(raw_vals[m], mid_q8_qs_[bid].qs, &mid_q8_d_[bid], cur_u8_act_);
                }
            }
            return;
        }

        float x_d1[1][kHiddenBlocks], x_d2[2][kHiddenBlocks], x_d3[3][kHiddenBlocks], x_d4[4][kHiddenBlocks];
        if (use_mt) {
            if (cnt == 1) {
                const XBlock* xr = x_base + (size_t)grp.tok_idx[0] * kLatentBlocks;
                for (int ib = 0; ib < kLatentBlocks; ++ib) x_d1[0][ib] = get_xd(xr[ib]);
            } else if (cnt == 2) {
                for (int m = 0; m < 2; ++m) {
                    const XBlock* xr = x_base + (size_t)grp.tok_idx[m] * kLatentBlocks;
                    for (int ib = 0; ib < kLatentBlocks; ++ib) x_d2[m][ib] = get_xd(xr[ib]);
                }
            } else if (cnt == 3) {
                for (int m = 0; m < 3; ++m) {
                    const XBlock* xr = x_base + (size_t)grp.tok_idx[m] * kLatentBlocks;
                    for (int ib = 0; ib < kLatentBlocks; ++ib) x_d3[m][ib] = get_xd(xr[ib]);
                }
            } else {
                for (int m = 0; m < 4; ++m) {
                    const XBlock* xr = x_base + (size_t)grp.tok_idx[m] * kLatentBlocks;
                    for (int ib = 0; ib < kLatentBlocks; ++ib) x_d4[m][ib] = get_xd(xr[ib]);
                }
            }
        }
#endif
        for (int blk2 = 0; blk2 < 2; ++blk2) {
            const int rbase = blk2 * 32;
            const int out_blk = (row0 >> 5) + blk2;
#if defined(__AVX2__)
            if (use_mt) {
                if (cnt == 1) {
                    const XBlock* xs[1] = { x_base + (size_t)grp.tok_idx[0] * kLatentBlocks };
                    for (int r = 0; r < 32; ++r) {
                        float out1[1];
                        cpu_dot_mxfp4_q8_0_mt_avx2<1, XBlock>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, x_d1, out1);
                        raw_vals[0][r] = out1[0];
                    }
                } else if (cnt == 2) {
                    const XBlock* xs[2] = {
                        x_base + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[1] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out2[2];
                        cpu_dot_mxfp4_q8_0_mt_avx2<2, XBlock>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, x_d2, out2);
                        raw_vals[0][r] = out2[0]; raw_vals[1][r] = out2[1];
                    }
                } else if (cnt == 3) {
                    const XBlock* xs[3] = {
                        x_base + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[1] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[2] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out3[3];
                        cpu_dot_mxfp4_q8_0_mt_avx2<3, XBlock>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, x_d3, out3);
                        raw_vals[0][r] = out3[0]; raw_vals[1][r] = out3[1]; raw_vals[2][r] = out3[2];
                    }
                } else {
                    const XBlock* xs[4] = {
                        x_base + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[1] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[2] * kLatentBlocks,
                        x_base + (size_t)grp.tok_idx[3] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out4[4];
                        cpu_dot_mxfp4_q8_0_mt_avx2<4, XBlock>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, x_d4, out4);
                        raw_vals[0][r] = out4[0]; raw_vals[1][r] = out4[1];
                        raw_vals[2][r] = out4[2]; raw_vals[3][r] = out4[3];
                    }
                }
            } else
#endif
            {
                for (int r = 0; r < 32; ++r) {
                    const NcBlockMxfp4* wr = w1 + (size_t)(rbase + r) * kLatentBlocks;
                    for (int m = 0; m < cnt; ++m) {
                        float dot = 0.0f;
                        const XBlock* xr = x_base + (size_t)grp.tok_idx[m] * kLatentBlocks;
                        if constexpr (std::is_same_v<XBlock, NcQ8_0Gpu>) {
                            cpu_dot_mxfp4_f32d_scalar(kLatentBlocks, wr, xr, &dot);
                        } else {
                            if (strata_dot_fn_) strata_dot_fn_(kLatentDim, &dot, wr, xr);
                            else cpu_dot_mxfp4_q8_0_scalar(kLatentBlocks, wr, xr, &dot);
                        }
                        raw_vals[m][r] = dot;
                    }
                }
            }

            for (int m = 0; m < cnt; ++m) {
                const size_t bid = (size_t)grp.miss_out_idx[m] * kHiddenBlocks + out_blk;
#if defined(__AVX2__)
                if (cur_use_mt_) {
                    cpu_apply_relu2_and_quantize_nonneg_avx2(raw_vals[m], mid_q8_qs_[bid].qs, &mid_q8_d_[bid], cur_u8_act_);
                    continue;
                }
#endif
                if (cur_u8_act_) {
                    cpu_apply_relu2_and_quantize_u8_scalar(raw_vals[m], mid_q8_qs_[bid].qs, &mid_q8_d_[bid]);
                } else {
                    cpu_apply_relu2_and_quantize_q8_0(raw_vals[m], mid_q8_buf_.data() + bid);
                }
            }
        }
    }

    void run_w1_chunk(int chunk_global) noexcept {
        const int g     = chunk_global / kW1Chunks;
        const int c     = chunk_global - g * kW1Chunks;
        const int row0  = c * kW1ChunkRows;
        const auto& grp = cur_groups_[g];
        const auto* w1  = reinterpret_cast<const NcBlockMxfp4*>(grp.expert_ptr)
                        + (size_t)row0 * kLatentBlocks;
        if (cur_x_q8_f32d_) {
            run_w1_chunk_typed<NcQ8_0Gpu>(grp, w1, row0, cur_x_q8_f32d_);
        } else {
            run_w1_chunk_typed<NcBlockQ8_0>(grp, w1, row0, cur_x_q8_);
        }
    }

    void run_w2_chunk(int chunk_global) noexcept {
        const int g     = chunk_global / kW2Chunks;
        const int c     = chunk_global - g * kW2Chunks;
        const int row0  = c * kW2ChunkRows;
        const auto& grp = cur_groups_[g];
        const int cnt   = grp.count;
        const auto* w2  = reinterpret_cast<const NcBlockMxfp4*>(grp.expert_ptr + kExpertW1Bytes)
                        + (size_t)row0 * kHiddenBlocks;

#if defined(__AVX2__)
        if (cur_use_mt_) {
            if (cnt >= 5) {
                // Prefill L1D-reuse path (5..16 tokens, unsigned maddubs -> 0 vpsignb, 4.5 KB L1D!):
                const uint8_t (*xqs_all[kMaxCpuGroup])[32];
                const float* xdp_all[kMaxCpuGroup];
                float* outs[kMaxCpuGroup];
                for (int m = 0; m < cnt; ++m) {
                    const size_t base = (size_t)grp.miss_out_idx[m] * kHiddenBlocks;
                    xqs_all[m] = reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[base]);
                    xdp_all[m] = &mid_q8_d_[base];
                    outs[m]    = cur_miss_out_ + (size_t)grp.miss_out_idx[m] * kLatentDim + row0;
                }
                alignas(32) int8_t wq4[kHiddenBlocks][32];
                float wsw[kHiddenBlocks];
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    cpu_unpack_mxfp4_row_q4_only_avx2(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, wq4, wsw);
                    for (int m0 = 0; m0 < cnt; m0 += 4) {
                        const int rem = cnt - m0;
                        float out4[4];
                        if (rem >= 4) {
                            cpu_dot_unpacked_nonneg_mt_avx2<4>(kHiddenBlocks, wq4, wsw, xqs_all + m0, xdp_all + m0, out4);
                            outs[m0 + 0][r] = out4[0]; outs[m0 + 1][r] = out4[1];
                            outs[m0 + 2][r] = out4[2]; outs[m0 + 3][r] = out4[3];
                        } else if (rem == 3) {
                            cpu_dot_unpacked_nonneg_mt_avx2<3>(kHiddenBlocks, wq4, wsw, xqs_all + m0, xdp_all + m0, out4);
                            outs[m0 + 0][r] = out4[0]; outs[m0 + 1][r] = out4[1]; outs[m0 + 2][r] = out4[2];
                        } else if (rem == 2) {
                            cpu_dot_unpacked_nonneg_mt_avx2<2>(kHiddenBlocks, wq4, wsw, xqs_all + m0, xdp_all + m0, out4);
                            outs[m0 + 0][r] = out4[0]; outs[m0 + 1][r] = out4[1];
                        } else {
                            cpu_dot_unpacked_nonneg_mt_avx2<1>(kHiddenBlocks, wq4, wsw, xqs_all + m0, xdp_all + m0, out4);
                            outs[m0 + 0][r] = out4[0];
                        }
                    }
                }
                return;
            }
            if (cnt == 1) {
                const size_t b0 = (size_t)grp.miss_out_idx[0] * kHiddenBlocks;
                const uint8_t (*xqs[1])[32] = { reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b0]) };
                const float* xdp[1]         = { &mid_q8_d_[b0] };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out1[1];
                    cpu_dot_mxfp4_nonneg_mt_avx2<1>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xqs, xdp, out1);
                    o0[r] = out1[0];
                }
            } else if (cnt == 2) {
                const size_t b0 = (size_t)grp.miss_out_idx[0] * kHiddenBlocks;
                const size_t b1 = (size_t)grp.miss_out_idx[1] * kHiddenBlocks;
                const uint8_t (*xqs[2])[32] = {
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b0]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b1])
                };
                const float* xdp[2] = { &mid_q8_d_[b0], &mid_q8_d_[b1] };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out2[2];
                    cpu_dot_mxfp4_nonneg_mt_avx2<2>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xqs, xdp, out2);
                    o0[r] = out2[0]; o1[r] = out2[1];
                }
            } else if (cnt == 3) {
                const size_t b0 = (size_t)grp.miss_out_idx[0] * kHiddenBlocks;
                const size_t b1 = (size_t)grp.miss_out_idx[1] * kHiddenBlocks;
                const size_t b2 = (size_t)grp.miss_out_idx[2] * kHiddenBlocks;
                const uint8_t (*xqs[3])[32] = {
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b0]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b1]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b2])
                };
                const float* xdp[3] = { &mid_q8_d_[b0], &mid_q8_d_[b1], &mid_q8_d_[b2] };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                float* o2 = cur_miss_out_ + (size_t)grp.miss_out_idx[2] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out3[3];
                    cpu_dot_mxfp4_nonneg_mt_avx2<3>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xqs, xdp, out3);
                    o0[r] = out3[0]; o1[r] = out3[1]; o2[r] = out3[2];
                }
            } else {
                const size_t b0 = (size_t)grp.miss_out_idx[0] * kHiddenBlocks;
                const size_t b1 = (size_t)grp.miss_out_idx[1] * kHiddenBlocks;
                const size_t b2 = (size_t)grp.miss_out_idx[2] * kHiddenBlocks;
                const size_t b3 = (size_t)grp.miss_out_idx[3] * kHiddenBlocks;
                const uint8_t (*xqs[4])[32] = {
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b0]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b1]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b2]),
                    reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[b3])
                };
                const float* xdp[4] = { &mid_q8_d_[b0], &mid_q8_d_[b1], &mid_q8_d_[b2], &mid_q8_d_[b3] };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                float* o2 = cur_miss_out_ + (size_t)grp.miss_out_idx[2] * kLatentDim + row0;
                float* o3 = cur_miss_out_ + (size_t)grp.miss_out_idx[3] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out4[4];
                    cpu_dot_mxfp4_nonneg_mt_avx2<4>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xqs, xdp, out4);
                    o0[r] = out4[0]; o1[r] = out4[1]; o2[r] = out4[2]; o3[r] = out4[3];
                }
            }
            return;
        }
#endif
        for (int r = 0; r < kW2ChunkRows; ++r) {
            const NcBlockMxfp4* wr = w2 + (size_t)r * kHiddenBlocks;
            for (int m = 0; m < cnt; ++m) {
                float dot = 0.0f;
                if (cur_u8_act_) {
                    const size_t base = (size_t)grp.miss_out_idx[m] * kHiddenBlocks;
                    cpu_dot_mxfp4_u8_scalar(kHiddenBlocks, wr,
                                            reinterpret_cast<const uint8_t (*)[32]>(&mid_q8_qs_[base]),
                                            &mid_q8_d_[base], &dot);
                } else {
                    const NcBlockQ8_0* xr = mid_q8_buf_.data() + (size_t)grp.miss_out_idx[m] * kHiddenBlocks;
                    if (strata_dot_fn_) strata_dot_fn_(kExpertHidden, &dot, wr, xr);
                    else cpu_dot_mxfp4_q8_0_scalar(kHiddenBlocks, wr, xr, &dot);
                }
                cur_miss_out_[(size_t)grp.miss_out_idx[m] * kLatentDim + row0 + r] = dot;
            }
        }
    }

    void worker_loop(int worker_id) {
#if defined(__linux__)
        if (moe_cpu_pin_on()) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(worker_id, &cpuset); // Physical cores 0..17 on Xeon E5-2673 v4
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        }
#endif
        uint64_t seen_gen = 0;
        for (;;) {
            // Hybrid spin (~2 ms on Broadwell ~4 ns/pause -> 0 futex wakeups across 28 layers,
            // 0% idle CPU after 2 ms quiescence!)
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 400000) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                } else {
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return gen_.load(std::memory_order_seq_cst) != seen_gen ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen_gen = gen_.load(std::memory_order_acquire);

            const int tot_w1 = cur_n_groups_ * kW1Chunks;
            for (;;) {
                const int idx = w1_next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tot_w1) break;
                run_w1_chunk(idx);
                w1_done_chunks_.fetch_add(1, std::memory_order_release);
            }

            // Wait until all W1 chunks complete before starting W2
            while (w1_done_chunks_.load(std::memory_order_acquire) < tot_w1) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }

            const int tot_w2 = cur_n_groups_ * kW2Chunks;
            for (;;) {
                const int idx = w2_next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tot_w2) break;
                run_w2_chunk(idx);
            }

            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_workers_ = 0;
    strata::quant::DotFn strata_dot_fn_ = nullptr;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_workers_{0};

    const CpuMissGroup* cur_groups_    = nullptr;
    int                 cur_n_groups_  = 0;
    const NcBlockQ8_0*  cur_x_q8_      = nullptr;
    const NcQ8_0Gpu*    cur_x_q8_f32d_ = nullptr;
    float*              cur_miss_out_  = nullptr;
    bool                cur_use_mt_    = true;
    bool                cur_u8_act_    = true;
    bool                in_flight_     = false;

    struct alignas(32) NcMidQs32 {
        uint8_t qs[32];
    };
    static_assert(sizeof(NcMidQs32) == 32, "NcMidQs32 must be 32 bytes");

    std::atomic<int> w1_next_{0};
    std::atomic<int> w1_done_chunks_{0};
    std::atomic<int> w2_next_{0};
    std::atomic<int> workers_done_{0};
    std::vector<NcBlockQ8_0> mid_q8_buf_;
    std::vector<NcMidQs32>   mid_q8_qs_;
    std::vector<float>       mid_q8_d_;
};

// ============================================================================
// Hybrid VRAM Adaptive Slot Cache + Overlap Dispatcher (28 trunk + 1 MTP = 29 layers)
// ============================================================================
struct NcExpertCacheConfig {
    int32_t num_moe_layers        = nc::NC_NUM_MOE_LAYERS; // Set to 29 when MTP layer 28 is attached
    int32_t num_experts_per_layer = kNumExperts;           // 512
    size_t  vram_budget_bytes     = 0;                     // 0 = auto (free_vram - vram_reserve_bytes), unless force_cpu_only=true
    size_t  vram_reserve_bytes    = 1024ull * 1024 * 1024; // 1 GiB reserve when auto-sizing
    int32_t max_tokens            = 512;                   // workspace sizing for prefill chunks
    int32_t pool_workers          = 18;
    int32_t mtp_layer_idx         = -1;                    // e.g. 28 if num_moe_layers == 29
    int32_t mtp_initial_slots     = 256;                   // initial slots reserved for MTP layer on startup
    bool    pin_mtp_slots         = false;                 // true = step_promote never evicts mtp_layer_idx slots
    int32_t gpu_stream_min_tokens = 64;                    // stream high-count miss experts to GPU when n_tok >= this
    bool    force_cpu_only        = false;                 // true = 0 VRAM slots (all experts on CPU AVX2 pool)
    bool    mlock_experts         = false;
    bool    use_soa64             = true;
    int     u8_act_override       = -1; // -1: obey STRATA_NC_MOE_U8_ACT (default 1), 0: legacy, 1: Plan A u8+FP32
    float   ema_decay             = 0.995f;
    float   promote_hysteresis    = 1.25f;
    int32_t max_promote_per_step  = 4;
    std::string profile_path;
};

// Per-layer in-flight dispatch handle enabling true GPU/CPU overlap
struct NcMoeDispatchHandle {
    int32_t layer_idx         = -1;
    int32_t n_tok             = 0;
    int32_t n_gpu_tiles       = 0;
    int32_t max_tile_count    = 0;
    int32_t n_gpu_stream_jobs = 0;
    int32_t n_gpu_stream_miss = 0;
    int32_t n_cpu_groups      = 0;
    int32_t n_cpu_miss        = 0;
    bool    cpu_submitted     = false;
};

class NcExpertCache {
public:
    NcExpertCache() = default;
    ~NcExpertCache() { destroy(); }
    NcExpertCache(const NcExpertCache&) = delete;
    NcExpertCache& operator=(const NcExpertCache&) = delete;

    // Initialize from `experts.bin` (trunk layers 0..27) + optional `mtp.bin` experts (layer 28).
    hipError_t init_from_files(
        const std::string& experts_bin_path,
        const NcExpertCacheConfig& cfg,
        const std::string& mtp_bin_path = "",
        uint64_t mtp_experts_offset = 0) {
        destroy();
        cfg_ = cfg;
        use_soa64_ = cfg.use_soa64 && moe_soa64_on();
        use_u8_act_ = (cfg.u8_act_override >= 0) ? (cfg.u8_act_override != 0) : moe_u8_act_on();

        // Map trunk experts.bin
        if (!mmap_file(experts_bin_path, trunk_fd_, trunk_map_, trunk_map_bytes_, cfg.mlock_experts)) {
            return hipErrorFileNotFound;
        }
        if (trunk_map_bytes_ < sizeof(nc::NcExpertsHeader)) { destroy(); return hipErrorInvalidValue; }
        nc::NcExpertsHeader hdr{};
        std::memcpy(&hdr, trunk_map_, sizeof(hdr));
        if (std::memcmp(hdr.magic, nc::NC_EXPERTS_MAGIC, 8) != 0 ||
            hdr.version != nc::NC_PACK_VERSION ||
            hdr.expert_stride_bytes != kExpertBytes) {
            destroy();
            return hipErrorInvalidValue;
        }

        const int32_t trunk_layers = (int32_t)hdr.num_moe_layers;
        const bool has_mtp = !mtp_bin_path.empty() && mtp_experts_offset > 0;
        num_layers_ = has_mtp ? (trunk_layers + 1) : trunk_layers;
        if (cfg_.num_moe_layers > 0 && cfg_.num_moe_layers <= num_layers_) {
            num_layers_ = cfg_.num_moe_layers;
        }
        num_experts_ = (int32_t)hdr.num_experts_per_layer;
        if (has_mtp) {
            if (!mmap_file(mtp_bin_path, mtp_fd_, mtp_map_, mtp_map_bytes_, cfg.mlock_experts)) {
                destroy();
                return hipErrorFileNotFound;
            }
            if (mtp_experts_offset + (uint64_t)num_experts_ * kExpertBytes > mtp_map_bytes_) {
                destroy();
                return hipErrorInvalidValue;
            }
        }

        layer_host_bases_.resize((size_t)num_layers_, nullptr);
        for (int32_t l = 0; l < std::min(trunk_layers, num_layers_); ++l) {
            layer_host_bases_[l] = trunk_map_ + hdr.data_offset + (size_t)l * (size_t)num_experts_ * kExpertBytes;
        }
        if (has_mtp && trunk_layers < num_layers_) {
            layer_host_bases_[trunk_layers] = mtp_map_ + mtp_experts_offset;
            if (cfg_.mtp_layer_idx < 0) cfg_.mtp_layer_idx = trunk_layers;
        }

        return init_runtime_resources();
    }

    // Initialize from caller-owned host pointers (ideal for unit tests & synthetic benchmarks!).
    hipError_t init_from_memory(
        const std::vector<const uint8_t*>& layer_host_ptrs,
        const NcExpertCacheConfig& cfg) {
        destroy();
        cfg_ = cfg;
        use_soa64_ = cfg.use_soa64 && moe_soa64_on();
        use_u8_act_ = (cfg.u8_act_override >= 0) ? (cfg.u8_act_override != 0) : moe_u8_act_on();
        num_layers_  = (int32_t)layer_host_ptrs.size();
        num_experts_ = cfg.num_experts_per_layer;
        layer_host_bases_ = layer_host_ptrs;
        return init_runtime_resources();
    }

    // ---- Step 1: Partition hits/misses & asynchronously dispatch CPU misses to 18 Xeon threads! ----
    // Call right after router topk + latent_q8 D2H (BEFORE mixer if using shortcut_moe_pos1 overlap!).
    void submit_layer_cpu(
        int32_t layer_idx,
        int32_t n_tok,
        const int32_t* h_topk_ids,      // [n_tok * 10]
        const NcBlockQ8_0* h_x_q8,      // [n_tok * 24]
        NcMoeDispatchHandle& h) {
        submit_layer_cpu_impl(layer_idx, n_tok, h_topk_ids, h_x_q8, nullptr, h);
    }

    // Plan A FP32-scale overload: CPU shares the exact NcQ8_0Gpu (float d + int8 qs[32]) buffer with GPU!
    void submit_layer_cpu(
        int32_t layer_idx,
        int32_t n_tok,
        const int32_t* h_topk_ids,      // [n_tok * 10]
        const NcQ8_0Gpu* h_x_q8_f32d,   // [n_tok * 24]
        NcMoeDispatchHandle& h) {
        submit_layer_cpu_impl(layer_idx, n_tok, h_topk_ids, nullptr, h_x_q8_f32d, h);
    }

    void submit_layer_cpu_impl(
        int32_t layer_idx,
        int32_t n_tok,
        const int32_t* h_topk_ids,      // [n_tok * 10]
        const NcBlockQ8_0* h_x_q8,      // [n_tok * 24] (nullable if h_x_q8_f32d set)
        const NcQ8_0Gpu* h_x_q8_f32d,   // [n_tok * 24] (nullable if h_x_q8 set)
        NcMoeDispatchHandle& h) {
        h = {};
        h.layer_idx = layer_idx;
        h.n_tok     = n_tok;
        if (n_tok <= 0 || layer_idx < 0 || layer_idx >= num_layers_) return;

        ++step_counter_;
        if ((step_counter_ & 127ull) == 0ull) decay_all_ema();

        // Bucket active pairs by expert id (O(T * 10) flat buckets — zero heap allocs!)
        active_experts_.clear();
        for (int32_t t = 0; t < n_tok; ++t) {
            for (int32_t k = 0; k < kTopK; ++k) {
                const int32_t p = t * kTopK + k;
                const int32_t e = h_topk_ids[p];
                if (e < 0 || e >= num_experts_) continue;
                auto& b = exp_buckets_[e];
                if (b.empty()) active_experts_.push_back(e);
                b.push_back({t, p});
            }
        }

        const int32_t layer_off = layer_idx * num_experts_;
        h_tiles_buf_.clear();
        cpu_groups_.clear();
        h_miss_pair_idx_.clear();
        gpu_stream_jobs_.clear();
        gpu_stream_tiles_.clear();
        miss_experts_tmp_.clear();
        int32_t max_tc = 0;
        int32_t miss_cursor = 0;
        int32_t stream_miss_pairs = 0;

        for (int32_t e : active_experts_) {
            auto& pairs = exp_buckets_[e];
            const int32_t gidx = layer_off + e;
            auto& meta = exp_meta_[gidx];
            meta.ema += (float)pairs.size();
            meta.last_step = step_counter_;

            total_lookups_ += (uint64_t)pairs.size();
            if (meta.slot >= 0) {
                total_hits_ += (uint64_t)pairs.size();
                // Tile into groups of up to 8 tokens sharing this VRAM slot
                for (size_t i = 0; i < pairs.size(); i += 8) {
                    NcMoeTile tile{};
                    tile.slot  = meta.slot;
                    const int32_t c = (int32_t)std::min<size_t>(8, pairs.size() - i);
                    tile.count = c;
                    if (c > max_tc) max_tc = c;
                    for (int32_t m = 0; m < c; ++m) {
                        tile.tok_idx[m]  = pairs[i + m].first;
                        tile.pair_idx[m] = pairs[i + m].second;
                    }
                    h_tiles_buf_.push_back(tile);
                }
                pairs.clear();
            } else {
                // Record every missed expert across all 29 layers (deduped via cand_seen_, no 64-entry starvation!)
                if (!cand_seen_[gidx]) {
                    cand_seen_[gidx] = 1;
                    promote_candidates_.push_back(gidx);
                }
                miss_experts_tmp_.push_back(e);
            }
        }

        const bool allow_gpu_stream =
            (n_tok >= cfg_.gpu_stream_min_tokens) &&
            moe_gpu_stream_miss_on() &&
            (num_slots_ > 0) &&
            !miss_experts_tmp_.empty();

        auto enqueue_cpu_expert = [&](int32_t e) {
            auto& pairs = exp_buckets_[e];
            const uint8_t* eptr = host_expert_ptr(layer_idx, e);
            for (size_t i = 0; i < pairs.size(); i += kMaxCpuGroup) {
                CpuMissGroup grp{};
                grp.expert_ptr = eptr;
                const int32_t c = (int32_t)std::min<size_t>(kMaxCpuGroup, pairs.size() - i);
                grp.count = c;
                for (int32_t m = 0; m < c; ++m) {
                    grp.tok_idx[m]      = pairs[i + m].first;
                    grp.miss_out_idx[m] = miss_cursor;
                    h_miss_pair_idx_.push_back(pairs[i + m].second);
                    ++miss_cursor;
                }
                cpu_groups_.push_back(grp);
            }
            pairs.clear();
        };

        auto enqueue_gpu_stream_expert = [&](int32_t e) {
            auto& pairs = exp_buckets_[e];
            GpuStreamJob job{};
            job.expert_ptr = host_expert_ptr(layer_idx, e);
            job.tile_off   = (int32_t)gpu_stream_tiles_.size();
            int32_t jmax   = 0;
            for (size_t i = 0; i < pairs.size(); i += 8) {
                NcMoeTile tile{};
                tile.slot = 0; // d_staging_[b] acts as a 1-slot raw AoS pool
                const int32_t c = (int32_t)std::min<size_t>(8, pairs.size() - i);
                tile.count = c;
                if (c > jmax) jmax = c;
                for (int32_t m = 0; m < c; ++m) {
                    tile.tok_idx[m]  = pairs[i + m].first;
                    tile.pair_idx[m] = pairs[i + m].second;
                }
                gpu_stream_tiles_.push_back(tile);
            }
            job.n_tiles = (int32_t)gpu_stream_tiles_.size() - job.tile_off;
            job.max_tc  = jmax;
            gpu_stream_jobs_.push_back(job);
            stream_miss_pairs += (int32_t)pairs.size();
            pairs.clear();
        };

        if (allow_gpu_stream) {
            // Sort misses descending by token count: heavy misses stream to MI50 GPU over PCIe
            // (2T AVX2 NT copy @ 12.2 GB/s = ~0.31 ms/exp), light misses run concurrently on 18 Xeon
            // AVX2 cores (L1D-reuse 1x DDR4 weight load = ~0.065 + 0.012*c ms/exp).
            std::sort(miss_experts_tmp_.begin(), miss_experts_tmp_.end(),
                      [&](int32_t a, int32_t b) { return exp_buckets_[a].size() > exp_buckets_[b].size(); });
            int lo = 0;
            int hi = (int)miss_experts_tmp_.size() - 1;
            float t_gpu = (float)h_tiles_buf_.size() * 0.004f; // VRAM-hit overlap head-start
            float t_cpu = 0.0f;
            while (lo <= hi) {
                const int32_t e_hi = miss_experts_tmp_[lo];
                const int32_t e_lo = miss_experts_tmp_[hi];
                const int32_t c_hi = (int32_t)exp_buckets_[e_hi].size();
                const int32_t c_lo = (int32_t)exp_buckets_[e_lo].size();
                if (c_hi >= 4 && t_gpu <= t_cpu) {
                    enqueue_gpu_stream_expert(e_hi);
                    t_gpu += 0.315f + 0.002f * (float)c_hi;
                    ++lo;
                } else {
                    enqueue_cpu_expert(e_lo);
                    t_cpu += 0.052f + 0.0205f * (float)c_lo;
                    --hi;
                }
            }
        } else {
            for (int32_t e : miss_experts_tmp_) enqueue_cpu_expert(e);
        }

        h.n_gpu_tiles       = (int32_t)h_tiles_buf_.size();
        h.max_tile_count    = max_tc;
        h.n_gpu_stream_jobs = (int32_t)gpu_stream_jobs_.size();
        h.n_gpu_stream_miss = stream_miss_pairs;
        h.n_cpu_groups      = (int32_t)cpu_groups_.size();
        h.n_cpu_miss        = miss_cursor;

        if (h.n_cpu_groups > 0) {
            ensure_miss_buffers(miss_cursor);
            cpu_pool_.submit(cpu_groups_.data(), h.n_cpu_groups, h_x_q8, h_miss_out_pinned_, h_x_q8_f32d, use_u8_act_);
            h.cpu_submitted = true;
        }
    }

    // ---- Step 2: Launch VRAM-hit experts (+ optional quad-buffered PCIe-streamed heavy misses) on MI50 GPU! ----
    void launch_layer_gpu(
        const NcMoeDispatchHandle& h,
        const NcQ8_0Gpu* d_x_latent_q8,
        float* d_pair_out,
        hipStream_t stream) {
        if (h.n_gpu_tiles <= 0 && h.n_gpu_stream_jobs <= 0) return;
        ensure_gpu_tile_buffers(std::max(h.n_gpu_tiles, 1), h.n_tok);
        const int u8_flag = use_u8_act_ ? 1 : 0;
        if (h.n_gpu_tiles > 0) {
            const int rslot = tile_ring_idx_++ & 3;
            NcMoeTile* h_dst = h_tiles_pinned_ + (size_t)rslot * (size_t)cap_tiles_;
            std::memcpy(h_dst, h_tiles_buf_.data(), (size_t)h.n_gpu_tiles * sizeof(NcMoeTile));
            (void)hipMemcpyAsync(d_tiles_, h_dst, (size_t)h.n_gpu_tiles * sizeof(NcMoeTile),
                                 hipMemcpyHostToDevice, stream);
            launch_grouped_mxfp4_experts(
                d_vram_pool_, d_x_latent_q8, d_tiles_, h.n_gpu_tiles, h.max_tile_count,
                d_h_mid_q8_, d_pair_out, stream, use_soa64_, u8_flag);
        }
        if (h.n_gpu_stream_jobs > 0) {
            int32_t max_job_tiles = 0;
            for (const auto& jb : gpu_stream_jobs_) {
                if (jb.n_tiles > max_job_tiles) max_job_tiles = jb.n_tiles;
            }
            ensure_stream_tile_buffers(max_job_tiles);
            for (int32_t ji = 0; ji < h.n_gpu_stream_jobs; ++ji) {
                const auto& jb = gpu_stream_jobs_[ji];
                const int b = staging_idx_ & (kStageBufs - 1);
                staging_idx_ = (staging_idx_ + 1) & (kStageBufs - 1);
                // Wait only until prior H2D from h_staging_pinned_[b] finished (3-4 experts earlier!);
                // hardware stream-wait ensures d_staging_[b] isn't overwritten before prior GPU kernel ends.
                (void)hipEventSynchronize(h2d_done_[b]);
                nt_copy_.copy(h_staging_pinned_[b], jb.expert_ptr, kExpertBytes);
                const size_t tbytes = (size_t)jb.n_tiles * sizeof(NcMoeTile);
                std::memcpy(h_stream_tiles_[b], &gpu_stream_tiles_[jb.tile_off], tbytes);
                (void)hipStreamWaitEvent(promote_stream_, gpu_done_[b], 0);
                (void)hipMemcpyAsync(d_staging_[b], h_staging_pinned_[b], kExpertBytes,
                                     hipMemcpyHostToDevice, promote_stream_);
                (void)hipMemcpyAsync(d_stream_tiles_[b], h_stream_tiles_[b], tbytes,
                                     hipMemcpyHostToDevice, promote_stream_);
                (void)hipEventRecord(h2d_done_[b], promote_stream_);
                (void)hipStreamWaitEvent(stream, h2d_done_[b], 0);
                // Execute directly on raw AoS d_staging_[b] with 0-spill nc_moe_w1/w2_aos_kernel (0 repack!)
                launch_grouped_mxfp4_experts(
                    d_staging_[b], d_x_latent_q8, d_stream_tiles_[b], jb.n_tiles, jb.max_tc,
                    d_h_mid_q8_, d_pair_out, stream, /*is_soa64=*/false, u8_flag);
                (void)hipEventRecord(gpu_done_[b], stream);
            }
        }
    }

    // ---- Step 3: Join Xeon CPU misses, H2D tiny [n_miss, 768] outputs, scatter into d_pair_out! ----
    void wait_and_merge_cpu(
        NcMoeDispatchHandle& h,
        float* d_pair_out,
        hipStream_t stream) {
        if (!h.cpu_submitted || h.n_cpu_miss <= 0) return;
        cpu_pool_.wait();
        h.cpu_submitted = false;
        const size_t out_bytes = (size_t)h.n_cpu_miss * kLatentDim * sizeof(float);
        const size_t idx_bytes = (size_t)h.n_cpu_miss * sizeof(int32_t);
        std::memcpy(h_miss_idx_pinned_, h_miss_pair_idx_.data(), idx_bytes);
        (void)hipMemcpyAsync(d_miss_out_, h_miss_out_pinned_, out_bytes, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_miss_pair_idx_, h_miss_idx_pinned_, idx_bytes, hipMemcpyHostToDevice, stream);
        launch_scatter_miss(d_miss_out_, d_miss_pair_idx_, d_pair_out, h.n_cpu_miss, stream);
    }

    // Convenience synchronous wrapper (when caller doesn't split across mixer/shared_experts).
    void run_layer_sync(
        int32_t layer_idx, int32_t n_tok,
        const int32_t* h_topk_ids, const NcBlockQ8_0* h_x_q8,
        const NcQ8_0Gpu* d_x_latent_q8, float* d_pair_out, hipStream_t stream) {
        NcMoeDispatchHandle h;
        submit_layer_cpu(layer_idx, n_tok, h_topk_ids, h_x_q8, h);
        launch_layer_gpu(h, d_x_latent_q8, d_pair_out, stream);
        wait_and_merge_cpu(h, d_pair_out, stream);
    }

    // ---- Async EMA Frequency Slot Promotion (fair across all 29 layers, respects pin_mtp_slots!) ----
    int32_t step_promote(hipStream_t stream = nullptr, int32_t max_promotes = -1) {
        if (num_slots_ <= 0 || promote_candidates_.empty()) return 0;
        if (max_promotes < 0) max_promotes = cfg_.max_promote_per_step;
        if (max_promotes <= 0) {
            clear_promote_candidates();
            return 0;
        }

        // Sort candidates descending by EMA across all layers so every layer competes fairly
        std::sort(promote_candidates_.begin(), promote_candidates_.end(),
                  [&](int32_t a, int32_t b) { return exp_meta_[a].ema > exp_meta_[b].ema; });

        const bool protect_mtp = cfg_.pin_mtp_slots && cfg_.mtp_layer_idx >= 0;
        const int32_t mtp_lo   = protect_mtp ? (cfg_.mtp_layer_idx * num_experts_) : -1;
        const int32_t mtp_hi   = protect_mtp ? (mtp_lo + num_experts_) : -1;
        auto is_pinned_owner = [&](int32_t owner) -> bool {
            return protect_mtp && owner >= mtp_lo && owner < mtp_hi;
        };

        hipStream_t st = stream ? stream : promote_stream_;
        int32_t promoted = 0;
        for (int32_t cand_gidx : promote_candidates_) {
            if (promoted >= max_promotes) break;
            if (exp_meta_[cand_gidx].slot >= 0) continue;

            // Find coldest non-pinned resident slot via 64-slot strided probe (O(1), <400 ns)
            int32_t victim_slot = -1;
            float   victim_ema  = 1e30f;
            const int32_t sample_n = std::min(num_slots_, 64);
            for (int32_t s = 0; s < sample_n; ++s) {
                const int32_t sl = (int32_t)((promote_probe_ + (uint64_t)s * 2654435761ull) % (uint64_t)num_slots_);
                const int32_t owner = slot_owner_[sl];
                if (owner < 0) { victim_slot = sl; victim_ema = -1.0f; break; }
                if (is_pinned_owner(owner)) continue;
                const float e = exp_meta_[owner].ema;
                if (e < victim_ema) { victim_ema = e; victim_slot = sl; }
            }
            promote_probe_ += 61ull;
            // Fallback linear scan if probe happened to hit only pinned MTP slots
            if (victim_slot < 0) {
                for (int32_t sl = 0; sl < num_slots_; ++sl) {
                    const int32_t owner = slot_owner_[sl];
                    if (owner < 0) { victim_slot = sl; victim_ema = -1.0f; break; }
                    if (is_pinned_owner(owner)) continue;
                    const float e = exp_meta_[owner].ema;
                    if (e < victim_ema) { victim_ema = e; victim_slot = sl; }
                }
            }
            if (victim_slot < 0) break; // All slots are pinned

            if (victim_ema >= 0.0f && exp_meta_[cand_gidx].ema <= victim_ema * cfg_.promote_hysteresis) {
                continue;
            }

            const int32_t old_owner = slot_owner_[victim_slot];
            if (old_owner >= 0) exp_meta_[old_owner].slot = -1;

            const int32_t l = cand_gidx / num_experts_;
            const int32_t e = cand_gidx % num_experts_;
            upload_expert_to_slot(l, e, victim_slot, st);
            slot_owner_[victim_slot] = cand_gidx;
            exp_meta_[cand_gidx].slot = victim_slot;
            ++promoted;
            ++total_promotions_;
        }
        clear_promote_candidates();
        if (promoted > 0 && st == promote_stream_) (void)hipStreamSynchronize(promote_stream_);
        return promoted;
    }

    // ---- Frequency Profile Save / Load ----
    bool save_profile(const std::string& path) const {
        if (path.empty() || exp_meta_.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const uint32_t hdr[4] = {0x4E435052u, 1u, (uint32_t)num_layers_, (uint32_t)num_experts_};
        std::vector<float> emas(exp_meta_.size());
        for (size_t i = 0; i < exp_meta_.size(); ++i) emas[i] = exp_meta_[i].ema;
        const bool ok = (std::fwrite(hdr, sizeof(uint32_t), 4, f) == 4) &&
                        (std::fwrite(emas.data(), sizeof(float), emas.size(), f) == emas.size());
        std::fclose(f);
        return ok;
    }

    bool load_profile(const std::string& path) {
        if (path.empty() || exp_meta_.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[4] = {};
        if (std::fread(hdr, sizeof(uint32_t), 4, f) != 4 ||
            hdr[0] != 0x4E435052u || hdr[1] != 1u ||
            (int32_t)hdr[2] != num_layers_ || (int32_t)hdr[3] != num_experts_) {
            std::fclose(f);
            return false;
        }
        std::vector<float> emas(exp_meta_.size());
        const bool ok = (std::fread(emas.data(), sizeof(float), emas.size(), f) == emas.size());
        std::fclose(f);
        if (!ok) return false;
        for (size_t i = 0; i < exp_meta_.size(); ++i) exp_meta_[i].ema = emas[i];
        return true;
    }

    // Force-pin specific expert (l, e) into VRAM slot (useful for tests & warmup)
    bool pin_expert_to_slot(int32_t layer_idx, int32_t expert_id, int32_t slot, hipStream_t stream = nullptr) {
        if (layer_idx < 0 || layer_idx >= num_layers_ || expert_id < 0 || expert_id >= num_experts_ ||
            slot < 0 || slot >= num_slots_) return false;
        const int32_t old_owner = slot_owner_[slot];
        if (old_owner >= 0) exp_meta_[old_owner].slot = -1;
        const int32_t gidx = layer_idx * num_experts_ + expert_id;
        if (exp_meta_[gidx].slot >= 0) slot_owner_[exp_meta_[gidx].slot] = -1;
        hipStream_t st = stream ? stream : promote_stream_;
        upload_expert_to_slot(layer_idx, expert_id, slot, st);
        (void)hipStreamSynchronize(st);
        slot_owner_[slot] = gidx;
        exp_meta_[gidx].slot = slot;
        return true;
    }

    void evict_all_slots() noexcept {
        std::fill(slot_owner_.begin(), slot_owner_.end(), -1);
        for (auto& m : exp_meta_) m.slot = -1;
    }

    // Accessors & stats
    int32_t num_layers()  const noexcept { return num_layers_; }
    int32_t num_experts() const noexcept { return num_experts_; }
    int32_t num_slots()   const noexcept { return num_slots_; }
    int32_t total_logical_experts() const noexcept { return num_layers_ * num_experts_; }
    bool    is_soa64()    const noexcept { return use_soa64_; }
    int32_t pool_workers() const noexcept { return cpu_pool_.num_workers(); }
    uint64_t total_hits() const noexcept { return total_hits_; }
    uint64_t total_lookups() const noexcept { return total_lookups_; }
    uint64_t total_promotions() const noexcept { return total_promotions_; }
    double   hit_rate() const noexcept { return total_lookups_ ? (double)total_hits_ / (double)total_lookups_ : 0.0; }
    void     reset_stats() noexcept { total_hits_ = 0; total_lookups_ = 0; total_promotions_ = 0; }
    int32_t  expert_slot(int32_t layer_idx, int32_t expert_id) const noexcept {
        return exp_meta_[(size_t)layer_idx * num_experts_ + expert_id].slot;
    }
    const uint8_t* host_expert_ptr(int32_t layer_idx, int32_t expert_id) const noexcept {
        return layer_host_bases_[layer_idx] + (size_t)expert_id * kExpertBytes;
    }
    uint8_t* d_vram_pool() const noexcept { return d_vram_pool_; }

    void destroy() noexcept {
        cpu_pool_.shutdown();
        nt_copy_.shutdown();
        if (promote_stream_)   { (void)hipStreamDestroy(promote_stream_); promote_stream_ = nullptr; }
        for (int b = 0; b < kStageBufs; ++b) {
            if (h2d_done_[b])         { (void)hipEventDestroy(h2d_done_[b]);     h2d_done_[b] = nullptr; }
            if (gpu_done_[b])         { (void)hipEventDestroy(gpu_done_[b]);     gpu_done_[b] = nullptr; }
            if (d_staging_[b])        { (void)hipFree(d_staging_[b]);            d_staging_[b] = nullptr; }
            if (h_staging_pinned_[b]) { (void)hipHostFree(h_staging_pinned_[b]); h_staging_pinned_[b] = nullptr; }
            if (d_stream_tiles_[b])   { (void)hipFree(d_stream_tiles_[b]);       d_stream_tiles_[b] = nullptr; }
            if (h_stream_tiles_[b])   { (void)hipHostFree(h_stream_tiles_[b]);   h_stream_tiles_[b] = nullptr; }
        }
        cap_stream_tiles_ = 0;
        if (d_vram_pool_)      { (void)hipFree(d_vram_pool_);             d_vram_pool_ = nullptr; }
        if (d_tiles_)          { (void)hipFree(d_tiles_);                 d_tiles_ = nullptr; }
        if (h_tiles_pinned_)   { (void)hipHostFree(h_tiles_pinned_);      h_tiles_pinned_ = nullptr; }
        if (d_h_mid_q8_)       { (void)hipFree(d_h_mid_q8_);              d_h_mid_q8_ = nullptr; }
        if (d_miss_out_)       { (void)hipFree(d_miss_out_);              d_miss_out_ = nullptr; }
        if (d_miss_pair_idx_)  { (void)hipFree(d_miss_pair_idx_);         d_miss_pair_idx_ = nullptr; }
        if (h_miss_out_pinned_){ (void)hipHostFree(h_miss_out_pinned_);   h_miss_out_pinned_ = nullptr; }
        if (h_miss_idx_pinned_){ (void)hipHostFree(h_miss_idx_pinned_);   h_miss_idx_pinned_ = nullptr; }
        unmap_file(trunk_fd_, trunk_map_, trunk_map_bytes_);
        unmap_file(mtp_fd_, mtp_map_, mtp_map_bytes_);
        layer_host_bases_.clear();
        exp_meta_.clear();
        cand_seen_.clear();
        promote_candidates_.clear();
        slot_owner_.clear();
        num_layers_ = 0; num_experts_ = 0; num_slots_ = 0;
        cap_tiles_ = 0; cap_mid_tok_ = 0; cap_miss_ = 0;
    }

private:
    struct ExpertMeta {
        int32_t  slot      = -1;
        float    ema       = 0.0f;
        uint64_t last_step = 0;
    };

    static bool mmap_file(const std::string& path, int& fd, const uint8_t*& ptr, size_t& bytes, bool do_mlock) {
#if defined(__linux__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); fd = -1; return false; }
        bytes = (size_t)st.st_size;
        void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; bytes = 0; return false; }
#ifdef MADV_HUGEPAGE
        (void)::madvise(p, bytes, MADV_HUGEPAGE);
#endif
        if (do_mlock) {
            struct rlimit rl{};
            if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                (void)::setrlimit(RLIMIT_MEMLOCK, &rl);
            }
#if defined(SYS_mlock2) && defined(MLOCK_ONFAULT)
            (void)::syscall(SYS_mlock2, p, bytes, MLOCK_ONFAULT);
#else
            (void)::mlock(p, bytes);
#endif
        }
        ptr = reinterpret_cast<const uint8_t*>(p);
        return true;
#else
        (void)path; (void)fd; (void)ptr; (void)bytes; (void)do_mlock;
        return false;
#endif
    }

    static void unmap_file(int& fd, const uint8_t*& ptr, size_t& bytes) noexcept {
#if defined(__linux__)
        if (ptr && bytes > 0) (void)::munmap(const_cast<uint8_t*>(ptr), bytes);
        if (fd >= 0) (void)::close(fd);
#endif
        ptr = nullptr; bytes = 0; fd = -1;
    }

    hipError_t init_runtime_resources() {
        const int32_t total_exp = num_layers_ * num_experts_;
        exp_meta_.assign((size_t)total_exp, ExpertMeta{});
        cand_seen_.assign((size_t)total_exp, 0u);
        exp_buckets_.assign((size_t)num_experts_, {});
        active_experts_.reserve((size_t)num_experts_);
        miss_experts_tmp_.reserve((size_t)num_experts_);
        promote_candidates_.reserve(4096);

        size_t budget = 0;
        if (!cfg_.force_cpu_only) {
            if (cfg_.vram_budget_bytes == 0) {
                size_t free_b = 0, tot_b = 0;
                if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && free_b > cfg_.vram_reserve_bytes) {
                    budget = free_b - cfg_.vram_reserve_bytes;
                }
            } else {
                budget = cfg_.vram_budget_bytes;
            }
        }
        const int32_t max_slots = (int32_t)(budget / kExpertBytes);
        num_slots_ = std::min(total_exp, std::max(0, max_slots));
        slot_owner_.assign((size_t)num_slots_, -1);

        hipError_t err = hipStreamCreate(&promote_stream_);
        if (err != hipSuccess) { destroy(); return err; }

        if (num_slots_ > 0) {
            if ((err = hipMalloc((void**)&d_vram_pool_, (size_t)num_slots_ * kExpertBytes)) != hipSuccess) { destroy(); return err; }
            for (int b = 0; b < kStageBufs; ++b) {
                if ((err = hipMalloc((void**)&d_staging_[b], kExpertBytes)) != hipSuccess) { destroy(); return err; }
                if ((err = hipHostMalloc((void**)&h_staging_pinned_[b], kExpertBytes, hipHostMallocDefault)) != hipSuccess) { destroy(); return err; }
                if ((err = hipEventCreateWithFlags(&h2d_done_[b], hipEventDisableTiming)) != hipSuccess) { destroy(); return err; }
                if ((err = hipEventCreateWithFlags(&gpu_done_[b], hipEventDisableTiming)) != hipSuccess) { destroy(); return err; }
                (void)hipEventRecord(h2d_done_[b], promote_stream_);
                (void)hipEventRecord(gpu_done_[b], promote_stream_);
            }
            staging_idx_ = 0;
            ensure_stream_tile_buffers(16);
        }

        ensure_gpu_tile_buffers(std::max(64, cfg_.max_tokens * kTopK), cfg_.max_tokens);
        ensure_miss_buffers(std::max(64, cfg_.max_tokens * kTopK));

        cpu_pool_.init(cfg_.pool_workers);
        if (num_slots_ > 0) nt_copy_.init(18, 19);

        // Pre-populate VRAM slots (profile-guided if available, else balanced across layers)
        if (num_slots_ > 0) {
            const bool loaded_prof = !cfg_.profile_path.empty() && load_profile(cfg_.profile_path);
            std::vector<int32_t> order((size_t)total_exp);
            for (int32_t i = 0; i < total_exp; ++i) order[i] = i;
            if (loaded_prof) {
                std::stable_sort(order.begin(), order.end(),
                                 [&](int32_t a, int32_t b) { return exp_meta_[a].ema > exp_meta_[b].ema; });
            } else {
                // Prioritize MTP initial slots if present, then round-robin across all layers
                std::vector<int32_t> rr;
                rr.reserve((size_t)total_exp);
                if (cfg_.mtp_layer_idx >= 0 && cfg_.mtp_layer_idx < num_layers_) {
                    const int32_t n_mtp = std::min(cfg_.mtp_initial_slots, num_experts_);
                    for (int32_t e = 0; e < n_mtp; ++e) rr.push_back(cfg_.mtp_layer_idx * num_experts_ + e);
                }
                for (int32_t e = 0; e < num_experts_; ++e) {
                    for (int32_t l = 0; l < num_layers_; ++l) {
                        if (l == cfg_.mtp_layer_idx && e < cfg_.mtp_initial_slots) continue;
                        rr.push_back(l * num_experts_ + e);
                    }
                }
                order.swap(rr);
            }

            for (int32_t sl = 0; sl < num_slots_; ++sl) {
                const int32_t gidx = order[sl];
                const int32_t l = gidx / num_experts_;
                const int32_t e = gidx % num_experts_;
                upload_expert_to_slot(l, e, sl, promote_stream_);
                slot_owner_[sl] = gidx;
                exp_meta_[gidx].slot = sl;
            }
            (void)hipStreamSynchronize(promote_stream_);
        }
        return hipSuccess;
    }

    void clear_promote_candidates() noexcept {
        for (int32_t gidx : promote_candidates_) cand_seen_[gidx] = 0;
        promote_candidates_.clear();
    }

    void upload_expert_to_slot(int32_t layer_idx, int32_t expert_id, int32_t slot, hipStream_t stream) {
        const uint8_t* src = host_expert_ptr(layer_idx, expert_id);
        uint8_t* dst_slot  = d_vram_pool_ + (size_t)slot * kExpertBytes;
        const int b = staging_idx_ & (kStageBufs - 1);
        staging_idx_ = (staging_idx_ + 1) & (kStageBufs - 1);
        // Wait until previous DMA/repack/stream-compute on this staging buffer finishes!
        (void)hipEventSynchronize(h2d_done_[b]);
        (void)hipEventSynchronize(gpu_done_[b]);
        nt_copy_.copy(h_staging_pinned_[b], src, kExpertBytes);
        if (use_soa64_) {
            (void)hipMemcpyAsync(d_staging_[b], h_staging_pinned_[b], kExpertBytes, hipMemcpyHostToDevice, stream);
            launch_repack_expert_soa64(d_staging_[b], dst_slot, stream);
        } else {
            (void)hipMemcpyAsync(dst_slot, h_staging_pinned_[b], kExpertBytes, hipMemcpyHostToDevice, stream);
        }
        (void)hipEventRecord(h2d_done_[b], stream);
        (void)hipEventRecord(gpu_done_[b], stream);
    }

    void ensure_stream_tile_buffers(int32_t n_tiles) {
        if (n_tiles <= cap_stream_tiles_) return;
        const int32_t new_cap = std::max(n_tiles, cap_stream_tiles_ * 2);
        for (int b = 0; b < kStageBufs; ++b) {
            if (d_stream_tiles_[b]) (void)hipFree(d_stream_tiles_[b]);
            if (h_stream_tiles_[b]) (void)hipHostFree(h_stream_tiles_[b]);
            (void)hipMalloc((void**)&d_stream_tiles_[b], (size_t)new_cap * sizeof(NcMoeTile));
            (void)hipHostMalloc((void**)&h_stream_tiles_[b], (size_t)new_cap * sizeof(NcMoeTile), hipHostMallocDefault);
        }
        cap_stream_tiles_ = new_cap;
    }

    void ensure_gpu_tile_buffers(int32_t n_tiles, int32_t n_tok) {
        if (n_tiles > cap_tiles_) {
            if (d_tiles_)        (void)hipFree(d_tiles_);
            if (h_tiles_pinned_) (void)hipHostFree(h_tiles_pinned_);
            cap_tiles_ = std::max(n_tiles, cap_tiles_ * 2);
            (void)hipMalloc((void**)&d_tiles_, (size_t)cap_tiles_ * sizeof(NcMoeTile));
            (void)hipHostMalloc((void**)&h_tiles_pinned_, (size_t)cap_tiles_ * 4u * sizeof(NcMoeTile), hipHostMallocDefault);
        }
        if (n_tok > cap_mid_tok_) {
            if (d_h_mid_q8_) (void)hipFree(d_h_mid_q8_);
            cap_mid_tok_ = std::max(n_tok, cap_mid_tok_ * 2);
            (void)hipMalloc((void**)&d_h_mid_q8_, (size_t)cap_mid_tok_ * kTopK * kHiddenBlocks * sizeof(NcQ8_0Gpu));
        }
    }

    void ensure_miss_buffers(int32_t n_miss) {
        if (n_miss <= cap_miss_) return;
        if (d_miss_out_)        (void)hipFree(d_miss_out_);
        if (d_miss_pair_idx_)   (void)hipFree(d_miss_pair_idx_);
        if (h_miss_out_pinned_) (void)hipHostFree(h_miss_out_pinned_);
        if (h_miss_idx_pinned_) (void)hipHostFree(h_miss_idx_pinned_);
        cap_miss_ = std::max(n_miss, cap_miss_ * 2);
        (void)hipMalloc((void**)&d_miss_out_, (size_t)cap_miss_ * kLatentDim * sizeof(float));
        (void)hipMalloc((void**)&d_miss_pair_idx_, (size_t)cap_miss_ * sizeof(int32_t));
        (void)hipHostMalloc((void**)&h_miss_out_pinned_, (size_t)cap_miss_ * kLatentDim * sizeof(float), hipHostMallocDefault);
        (void)hipHostMalloc((void**)&h_miss_idx_pinned_, (size_t)cap_miss_ * sizeof(int32_t), hipHostMallocDefault);
    }

    void decay_all_ema() noexcept {
        const float dec = cfg_.ema_decay;
        for (auto& m : exp_meta_) m.ema *= dec;
    }

    NcExpertCacheConfig cfg_{};
    bool    use_soa64_   = true;
    bool    use_u8_act_  = true;
    int32_t num_layers_  = 0;
    int32_t num_experts_ = 0;
    int32_t num_slots_   = 0;

    int trunk_fd_ = -1;
    const uint8_t* trunk_map_ = nullptr;
    size_t trunk_map_bytes_ = 0;

    int mtp_fd_ = -1;
    const uint8_t* mtp_map_ = nullptr;
    size_t mtp_map_bytes_ = 0;

    static constexpr int kStageBufs = 4;
    struct GpuStreamJob {
        const uint8_t* expert_ptr = nullptr;
        int32_t tile_off          = 0;
        int32_t n_tiles           = 0;
        int32_t max_tc            = 0;
    };

    std::vector<const uint8_t*> layer_host_bases_;
    std::vector<ExpertMeta> exp_meta_;
    std::vector<uint8_t> cand_seen_;
    std::vector<int32_t> slot_owner_;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> exp_buckets_;
    std::vector<int32_t> active_experts_;
    std::vector<int32_t> miss_experts_tmp_;
    std::vector<int32_t> promote_candidates_;

    uint8_t*   d_vram_pool_               = nullptr;
    uint8_t*   d_staging_[kStageBufs]     = {};
    uint8_t*   h_staging_pinned_[kStageBufs] = {};
    NcMoeTile* d_stream_tiles_[kStageBufs] = {};
    NcMoeTile* h_stream_tiles_[kStageBufs] = {};
    int32_t    cap_stream_tiles_          = 0;
    hipEvent_t h2d_done_[kStageBufs]      = {};
    hipEvent_t gpu_done_[kStageBufs]      = {};
    int        staging_idx_               = 0;
    hipStream_t promote_stream_           = nullptr;

    std::vector<GpuStreamJob> gpu_stream_jobs_;
    std::vector<NcMoeTile>    gpu_stream_tiles_;

    NcMoeTile* d_tiles_          = nullptr;
    NcMoeTile* h_tiles_pinned_   = nullptr;
    int32_t    cap_tiles_        = 0;
    int32_t    tile_ring_idx_    = 0;
    NcQ8_0Gpu* d_h_mid_q8_       = nullptr;
    int32_t    cap_mid_tok_      = 0;

    float*     d_miss_out_        = nullptr;
    int32_t*   d_miss_pair_idx_   = nullptr;
    float*     h_miss_out_pinned_ = nullptr;
    int32_t*   h_miss_idx_pinned_ = nullptr;
    int32_t    cap_miss_          = 0;

    std::vector<NcMoeTile>    h_tiles_buf_;
    std::vector<CpuMissGroup> cpu_groups_;
    std::vector<int32_t>      h_miss_pair_idx_;
    NcCpuExpertPool           cpu_pool_;
    NcNtCopyHelper            nt_copy_;

    uint64_t step_counter_     = 0;
    uint64_t promote_probe_    = 0;
    uint64_t total_hits_       = 0;
    uint64_t total_lookups_    = 0;
    uint64_t total_promotions_ = 0;
};

} // namespace nc_moe
