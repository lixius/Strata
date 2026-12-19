// engine/src/kernels/cuda/gfx906_qsa_select_pf.cuh
// Stage Q4-17 Step 2 (MI50 gfx906): Exact 2-Pass Scaled-FP16 QSA Prefill Block Scorer (+0 B VRAM via m.attn).
//
// Accelerates the 10-layer QSA prefill indexer (`qsa select`: 466 ms @ 41K -> 7,495 ms = 8.3% @ 200K),
// which is compute-bound in pure FP32 FMA (`block_scores_simt2_kernel<32, 128>` ~7.2 TFLOPS, 51.37 TFLOPs @ 200K),
// using a mathematically exact Cauchy-Schwarz 2-pass enclosure matching `qsa_two_pass.hpp`:
//
//   Pass 0 (once/layer/chunk in qsa_two_pass_keys):
//     Pre-convert pooled keys [0..n_blocks-1, 128] into exact power-of-2 scaled FP16 inside `m.attn`
//     (sized by chunk `key_cap = n_blocks`, +0 B VRAM: ~5 MiB @ 41K, ~15 MiB @ 200K <= 32 MiB m.attn @ m.T=2048),
//     computing exact FP64 upper-bounded key norms `kn[b] = {||k_h||_2, ||k - k_h||_2}` and global `kn_max`.
//   Pass 1 (per batch of nq <= 256 queries):
//     `gfx906_qsa_tp_score1_f16_{128x64,128x128}_kernel`: Scaled FP16 `v_dot2_f32_f16` with `qtiles` varying fastest
//     for 8x L2 reuse of `k_f16`, `(acc * qs) * ks` FTZ-safe scaling, and unaligned-safe 4-byte-aligned `float4` stores.
//   Tail + Fast-Skip Wave64 Band + Exact FP32 Rescore:
//     - Exact FP32 tail block (`b == n_bid`).
//     - Wave64 coalesced `float4` streaming band kernel (`28.7 KiB` LDS -> 2 blk/CU = 16 waves/CU) using global
//       `e_glob(kn_max)` fast-skip (skips ~96% of `kn[b]` reads & interval math) + Wave64 ballot-compacted candidate push.
//     - Exact bit-for-bit FP32 `fmaf` (k = 0..127) rescore of the tiny 0.07-0.34% band (+ full-tile fallback on NaN/overflow).
//     - Guarantees 0 / N differing Top-K cell IDs vs exact FP32 `block_scores_simt2_kernel` on ALL distributions!
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::gfx906_qsa_sel {

static constexpr int kIdxDim       = 128;
static constexpr int kIdxHeads     = 4;
static constexpr int kBlockR       = 4;
// Must match strata::kernels::QsaStep in include/strata/kernels/qsa.hpp (static_asserted in qsa_select.cu)!
static constexpr int kStepPos      = 0;
static constexpr int kStepNKv      = 1;
static constexpr int kStepNBid     = 2;
static constexpr int kStepWidth    = 3;
static constexpr int kStepCount    = 4;

// Band & rescore limits:
//   kCandCap = 3072 -> c_key + c_blk (24 KiB) + hist[4][256] (4 KiB) = 28.7 KiB LDS -> 2 blk/CU (16 waves/CU)!
static constexpr int kCandCap      = 3072;
static constexpr int kFlatResCap   = 2048;
static constexpr int kSampleStride = 32;
static constexpr int kBandThreads  = 512;

// Exact FP32 reference accumulation bound (128 fmaf steps + 3 head adds, 4x safety margin)
static constexpr double kGammaRef = 512.0 * 0x1p-24 + 0x1p-21;
// Pass-1 FP16 v_dot2_f32_f16 accumulation bound (64 IEEE RN dot2 steps, 4x safety margin)
static constexpr double kGammaF16 = 512.0 * 0x1p-24;
static constexpr double kSlack    = 1.0 + 0x1p-10;
static constexpr float  kAbsEps   = 0x1p-100f;
static constexpr float  kMaxEps   = 1e30f;

typedef _Float16 qsel_h2_t __attribute__((ext_vector_type(2)));
typedef float qsel_f32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float qsel_fdot2(uint32_t a, uint32_t b, float c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(qsel_h2_t, a), __builtin_bit_cast(qsel_h2_t, b), c, false);
#else
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const float2 fa = __half22float2(ha), fb = __half22float2(hb);
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, c));
#endif
}

__device__ __forceinline__ int qsel_rfl(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ void qsel_sched_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ uint32_t qsel_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float qsel_key_float(uint32_t k) {
    const uint32_t b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(b);
}

// Strict IEEE-754 outward rounding (+1 ULP towards +inf / -1 ULP towards -inf).
__device__ __forceinline__ float qsel_f32_up(float x) {
    if (!isfinite(x)) return x;
    if (x == 0.0f) return __uint_as_float(1u);
    uint32_t u = __float_as_uint(x);
    u = (u & 0x80000000u) ? (u - 1u) : (u + 1u);
    return __uint_as_float(u);
}

__device__ __forceinline__ float qsel_f32_dn(float x) {
    if (!isfinite(x)) return x;
    if (x == 0.0f) return __uint_as_float(0x80000001u);
    uint32_t u = __float_as_uint(x);
    u = (u & 0x80000000u) ? (u + 1u) : (u - 1u);
    return __uint_as_float(u);
}

// Strict upper-bounded Cauchy-Schwarz enclosure [lo, hi] around Pass-1 score `s`.
__device__ __forceinline__ bool qsel_interval(
    float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    if (!isfinite(s) || !isfinite(kn.x) || !isfinite(kn.y) || kn.x < 0.0f || kn.y < 0.0f) return false;
    const float e0 = qsel_f32_up(fmaf(kn.x, Q, kAbsEps));
    e = qsel_f32_up(fmaf(kn.y, P, e0));
    if (!isfinite(e) || e > kMaxEps) return false;
    lo = qsel_f32_dn(s - e);
    hi = qsel_f32_up(s + e);
    return isfinite(lo) && isfinite(hi);
}

__device__ __forceinline__ int qsel_w64_inc_scan(int x) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xa, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xc, 0xf, true);
    return x;
}

__device__ __forceinline__ int qsel_w64_sum(int x) {
    return __builtin_amdgcn_readlane(qsel_w64_inc_scan(x), 63);
}

__device__ __forceinline__ float qsel_w64_maxf(float m) {
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m), 0xb1, 0xf, 0xf, true)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m), 0x4e, 0xf, 0xf, true)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, m), 0x101f)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, m), 0x201f)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, m), 0x401f)));
    const int b = __builtin_bit_cast(int, m);
    return fmaxf(__builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0)),
                 __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32)));
}

// Compute exact power-of-2 exponent scale (0-ULP shift) putting max |v * inv| in [16384, 32768).
__device__ __forceinline__ void qsel_pow2_f16_scale(float amax, float& scale, float& inv_scale) {
    if (amax == 0.0f) {
        scale = 0.0f;
        inv_scale = 0.0f;
        return;
    }
    const int exp_raw = static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 127;
    int shift = exp_raw - 14;
    if (shift > 110) shift = 110;
    if (shift < -110) shift = -110;
    scale     = __uint_as_float(static_cast<uint32_t>(shift + 127) << 23);
    inv_scale = __uint_as_float(static_cast<uint32_t>(-shift + 127) << 23);
}

// ============================================================================
// Scratch Layout (reuses m.attn, 256B-aligned, sized by chunk `key_cap`!)
//   Per-256-block superblock header array `hdr[(key_cap + 255) / 256]` isolates attention-sink
//   blocks (e.g. block 0) to superblock 0 so 99.5%+ of blocks keep tight F_skip!
// ============================================================================
struct KeyHeader {
    uint32_t max_kh_bits;
    uint32_t max_kl_bits;
    uint32_t any_k_bad;
    uint32_t pad;
};

struct ScratchLayout {
    uint64_t hdr     = 0;  // KeyHeader[(key_cap + 255) / 256]
    uint64_t kn      = 0;  // float2[key_cap]
    uint64_t k_scale = 0;  // float[key_cap]
    uint64_t k_data  = 0;  // uint16_t[key_cap * 128]
    uint64_t q_data  = 0;  // uint16_t[nq_cap * 4 * 128]
    uint64_t q_scale = 0;  // float[nq_cap * 4]
    uint64_t qc      = 0;  // float2[nq_cap]
    uint64_t mode    = 0;  // int[nq_cap]
    uint64_t cnt     = 0;  // int[nq_cap]
    uint64_t ids     = 0;  // int32_t[nq_cap * kFlatResCap]
    uint64_t tiles   = 0;  // int[(nq_cap + 31) / 32]
    uint64_t total   = 0;
};

inline ScratchLayout make_layout_f16(int64_t nq_cap, int64_t key_cap) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    const uint64_t kc = static_cast<uint64_t>(key_cap > 0 ? key_cap : 1);
    const uint64_t n_sb = (kc + 255u) >> 8;
    ScratchLayout L;
    uint64_t o = 0;
    L.hdr     = o; o += up(n_sb * sizeof(KeyHeader));
    L.kn      = o; o += up(kc * 8u);
    L.k_scale = o; o += up(kc * 4u);
    L.k_data  = o; o += up(kc * kIdxDim * 2u);
    L.q_data  = o; o += up(static_cast<uint64_t>(nq_cap) * kIdxHeads * kIdxDim * 2u);
    L.q_scale = o; o += up(static_cast<uint64_t>(nq_cap) * kIdxHeads * 4u);
    L.qc      = o; o += up(static_cast<uint64_t>(nq_cap) * 8u);
    L.mode    = o; o += up(static_cast<uint64_t>(nq_cap) * 4u);
    L.cnt     = o; o += up(static_cast<uint64_t>(nq_cap) * 4u);
    L.ids     = o; o += up(static_cast<uint64_t>(nq_cap) * kFlatResCap * 4u);
    L.tiles   = o; o += up(static_cast<uint64_t>((nq_cap + 31) / 32) * 4u);
    L.total   = o;
    return L;
}

// ============================================================================
// Pass 0: Key Pre-Conversion (once per QSA layer per chunk)
//   256 threads = 4 Wave64s = 4 blocks/CTA (64 lanes x 2 floats = 128 dims).
//   Tracks global kn_max = {max kh_b, max kl_b} and any_k_bad in KeyHeader.
// ============================================================================
__launch_bounds__(256, 4)
__global__ void gfx906_qsa_tp_keys_f16_kernel(
    const float* __restrict__ pooled,
    int64_t n_blocks,
    KeyHeader* __restrict__ hdr,
    float2* __restrict__ kn,
    float* __restrict__ k_scale,
    uint16_t* __restrict__ k_f16) {
    __shared__ double s_h[4][64];
    __shared__ double s_l[4][64];
    __shared__ float s_mkh[4];
    __shared__ float s_mkl[4];
    __shared__ int s_mbad[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 6;
    const int l = tid & 63;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 4 + w;
    const bool valid = (b < n_blocks);

    float2 v = make_float2(0.0f, 0.0f);
    if (valid) v = reinterpret_cast<const float2*>(pooled + b * kIdxDim)[l];
    const bool fin = isfinite(v.x) && isfinite(v.y);
    const float amax_local = fin ? fmaxf(fabsf(v.x), fabsf(v.y)) : __uint_as_float(0x7fc00000u);
    const bool any_bad = (__ballot(!fin) != 0ull);
    const float amax = qsel_w64_maxf(amax_local);

    float sc = 0.0f, inv = 0.0f;
    if (!any_bad) qsel_pow2_f16_scale(amax, sc, inv);

    const __half h0 = any_bad ? __float2half_rn(0.0f) : __float2half_rn(v.x * inv);
    const __half h1 = any_bad ? __float2half_rn(0.0f) : __float2half_rn(v.y * inv);
    if (valid) {
        const uint32_t packed = static_cast<uint32_t>(__half_as_ushort(h0)) |
                                (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
        reinterpret_cast<uint32_t*>(k_f16 + b * kIdxDim)[l] = packed;
    }

    const double kh0 = static_cast<double>(__half2float(h0)) * static_cast<double>(sc);
    const double kh1 = static_cast<double>(__half2float(h1)) * static_cast<double>(sc);
    const double kl0 = static_cast<double>(v.x) - kh0;
    const double kl1 = static_cast<double>(v.y) - kh1;
    s_h[w][l] = kh0 * kh0 + kh1 * kh1;
    s_l[w][l] = kl0 * kl0 + kl1 * kl1;
    __syncthreads();
    if (l < 32) { s_h[w][l] += s_h[w][l + 32]; s_l[w][l] += s_l[w][l + 32]; } __syncthreads();
    if (l < 16) { s_h[w][l] += s_h[w][l + 16]; s_l[w][l] += s_l[w][l + 16]; } __syncthreads();
    if (l <  8) { s_h[w][l] += s_h[w][l +  8]; s_l[w][l] += s_l[w][l +  8]; } __syncthreads();
    if (l <  4) { s_h[w][l] += s_h[w][l +  4]; s_l[w][l] += s_l[w][l +  4]; } __syncthreads();
    if (l <  2) { s_h[w][l] += s_h[w][l +  2]; s_l[w][l] += s_l[w][l +  2]; } __syncthreads();
    if (l == 0) {
        if (!valid) {
            s_mkh[w] = 0.0f;
            s_mkl[w] = 0.0f;
            s_mbad[w] = 0;
        } else if (any_bad) {
            k_scale[b] = 0.0f;
            kn[b] = make_float2(__uint_as_float(0x7fc00000u), __uint_as_float(0x7fc00000u));
            s_mkh[w] = 0.0f;
            s_mkl[w] = 0.0f;
            s_mbad[w] = 1;
        } else {
            const double eh = s_h[w][0] + s_h[w][1];
            const double el = s_l[w][0] + s_l[w][1];
            const float nh = qsel_f32_up(static_cast<float>(sqrt(eh) * (1.0 + 0x1p-40)));
            const float nl = qsel_f32_up(static_cast<float>(sqrt(el) * (1.0 + 0x1p-40)));
            k_scale[b] = sc;
            kn[b] = make_float2(nh, nl);
            const bool fin_n = isfinite(nh) && isfinite(nl);
            s_mkh[w] = fin_n ? nh : 0.0f;
            s_mkl[w] = fin_n ? nl : 0.0f;
            s_mbad[w] = fin_n ? 0 : 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        // All 4 blocks of this CTA (blockIdx.x * 4 + 0..3) lie in the same 256-block superblock (blockIdx.x >> 6).
        KeyHeader* const sbh = &hdr[blockIdx.x >> 6];
        if ((s_mbad[0] | s_mbad[1] | s_mbad[2] | s_mbad[3]) != 0) {
            atomicOr(&sbh->any_k_bad, 1u);
        } else {
            const float mkh = fmaxf(fmaxf(s_mkh[0], s_mkh[1]), fmaxf(s_mkh[2], s_mkh[3]));
            const float mkl = fmaxf(fmaxf(s_mkl[0], s_mkl[1]), fmaxf(s_mkl[2], s_mkl[3]));
            const uint32_t ukh = __float_as_uint(mkh);
            const uint32_t ukl = __float_as_uint(mkl);
            if (ukh > sbh->max_kh_bits) atomicMax(&sbh->max_kh_bits, ukh);
            if (ukl > sbh->max_kl_bits) atomicMax(&sbh->max_kl_bits, ukl);
        }
    }
}

// 1 CTA = 1 query (4 Wave64s = 4 heads, 64 lanes x 2 floats = 128 dims per head).
__launch_bounds__(256, 4)
__global__ void gfx906_qsa_tp_prep_q_f16_kernel(
    const float* __restrict__ q_idx,
    int64_t nq,
    uint16_t* __restrict__ q_f16,
    float* __restrict__ q_scale,
    float2* __restrict__ qc,
    int* __restrict__ tiles) {
    __shared__ double s_a[4][64];
    __shared__ double s_ah[4][64];
    __shared__ double s_c[4][64];
    __shared__ int s_bad[4];

    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    if (qi >= nq) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int h = tid >> 6;
    const int l = tid & 63;
    if (qi == 0 && tid < static_cast<int>((nq + 31) / 32)) tiles[tid] = 0;

    const float2 v = reinterpret_cast<const float2*>(q_idx + (qi * kIdxHeads + h) * kIdxDim)[l];
    const bool fin = isfinite(v.x) && isfinite(v.y);
    const bool any_bad = (__ballot(!fin) != 0ull);
    const float amax = qsel_w64_maxf(fin ? fmaxf(fabsf(v.x), fabsf(v.y)) : 0.0f);

    float sc = 0.0f, inv = 0.0f;
    if (!any_bad) qsel_pow2_f16_scale(amax, sc, inv);

    const __half h0 = any_bad ? __float2half_rn(0.0f) : __float2half_rn(v.x * inv);
    const __half h1 = any_bad ? __float2half_rn(0.0f) : __float2half_rn(v.y * inv);
    const uint32_t packed = static_cast<uint32_t>(__half_as_ushort(h0)) |
                            (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
    reinterpret_cast<uint32_t*>(q_f16 + (qi * kIdxHeads + h) * kIdxDim)[l] = packed;

    const double q0 = static_cast<double>(v.x);
    const double q1 = static_cast<double>(v.y);
    const double qh0 = static_cast<double>(__half2float(h0)) * static_cast<double>(sc);
    const double qh1 = static_cast<double>(__half2float(h1)) * static_cast<double>(sc);
    const double ql0 = q0 - qh0;
    const double ql1 = q1 - qh1;
    s_a[h][l]  = q0 * q0 + q1 * q1;
    s_ah[h][l] = qh0 * qh0 + qh1 * qh1;
    s_c[h][l]  = ql0 * ql0 + ql1 * ql1;
    if (l == 0) {
        q_scale[qi * kIdxHeads + h] = sc;
        s_bad[h] = any_bad ? 1 : 0;
    }
    __syncthreads();
    if (l < 32) { s_a[h][l] += s_a[h][l + 32]; s_ah[h][l] += s_ah[h][l + 32]; s_c[h][l] += s_c[h][l + 32]; } __syncthreads();
    if (l < 16) { s_a[h][l] += s_a[h][l + 16]; s_ah[h][l] += s_ah[h][l + 16]; s_c[h][l] += s_c[h][l + 16]; } __syncthreads();
    if (l <  8) { s_a[h][l] += s_a[h][l +  8]; s_ah[h][l] += s_ah[h][l +  8]; s_c[h][l] += s_c[h][l +  8]; } __syncthreads();
    if (l <  4) { s_a[h][l] += s_a[h][l +  4]; s_ah[h][l] += s_ah[h][l +  4]; s_c[h][l] += s_c[h][l +  4]; } __syncthreads();
    if (l <  2) { s_a[h][l] += s_a[h][l +  2]; s_ah[h][l] += s_ah[h][l +  2]; s_c[h][l] += s_c[h][l +  2]; } __syncthreads();
    if (tid == 0) {
        const bool bad = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0;
        if (bad) {
            qc[qi] = make_float2(__uint_as_float(0x7fc00000u), __uint_as_float(0x7fc00000u));
        } else {
            double a = 0.0, ah = 0.0, c = 0.0;
            for (int hh = 0; hh < kIdxHeads; ++hh) {
                a  += sqrt(s_a[hh][0]  + s_a[hh][1])  * (1.0 + 0x1p-40);
                ah += sqrt(s_ah[hh][0] + s_ah[hh][1]) * (1.0 + 0x1p-40);
                c  += sqrt(s_c[hh][0]  + s_c[hh][1])  * (1.0 + 0x1p-40);
            }
            const double P = (1.0 + kGammaRef) * a * kSlack;
            const double Q = (c + kGammaF16 * ah + kGammaRef * a) * kSlack;
            qc[qi] = make_float2(qsel_f32_up(static_cast<float>(P)), qsel_f32_up(static_cast<float>(Q)));
        }
    }
}

// ============================================================================
// Pass-1 Candidate 1: Scaled FP16 128x64 (BK2=16, 25.6 KiB LDS, 2 blk/CU, 0 B spill)
//   B_FAST=false: blockIdx.x=qtile (8x L2 reuse of k_f16); B_FAST=true: blockIdx.x=btile (TLB-local for 512K stride).
// ============================================================================
template <bool B_FAST = false>
__launch_bounds__(256, 2)
__global__ void gfx906_qsa_tp_score1_f16_128x64_kernel(
    const uint16_t* __restrict__ k_f16,
    const float* __restrict__ k_scale,
    const uint16_t* __restrict__ q_f16,
    const float* __restrict__ q_scale,
    const int32_t* __restrict__ steps,
    int64_t nq,
    int64_t max_blocks,
    int64_t reach,
    float* __restrict__ out) {
    constexpr int QT = 32;
    constexpr int BM = QT * kIdxHeads;  // 128
    constexpr int BN = 64;
    constexpr int BK2 = 16;             // 32 FP16 dims/stage, 4 stages
    constexpr int QS = BM + 4;          // 132
    constexpr int KS = BN + 4;          // 68

    const int64_t q0 = static_cast<int64_t>(B_FAST ? blockIdx.y : blockIdx.x) * QT;
    const int64_t b0 = static_cast<int64_t>(B_FAST ? blockIdx.x : blockIdx.y) * BN;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g   = qsel_rfl(tid >> 6);
    const int q   = (tid >> 4) & 3;
    const int ql  = tid & 15;
    const int tx  = ((q & 1) << 3) | (ql & 7);
    const int ty  = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off0 = ty * 4;
    const int a_off1 = ty * 4 + 64;
    const int b_off  = tx * 4;

    __shared__ alignas(16) uint32_t Qs[2][BK2][QS];
    __shared__ alignas(16) uint32_t Ks[2][BK2][KS];

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int rem_q_rows = static_cast<int>((nq - q0) * kIdxHeads);
    const int rem_k_rows = static_cast<int>(reach - b0);
    const uint32_t* const q_base = reinterpret_cast<const uint32_t*>(q_f16 + q0 * kIdxHeads * kIdxDim);
    const uint32_t* const k_base = reinterpret_cast<const uint32_t*>(k_f16 + b0 * kIdxDim);

    uint4 pq0, pq1, pk;
    auto load_gmem = [&](int st) {
        const int k_off = st * BK2;
        const int qk = (tid & 3) * 4;
        const int qr0 = tid >> 2;
        const int qr1 = qr0 + 64;
        pq0 = (qr0 < rem_q_rows) ? *reinterpret_cast<const uint4*>(q_base + qr0 * 64 + k_off + qk) : make_uint4(0u, 0u, 0u, 0u);
        pq1 = (qr1 < rem_q_rows) ? *reinterpret_cast<const uint4*>(q_base + qr1 * 64 + k_off + qk) : make_uint4(0u, 0u, 0u, 0u);
        pk  = (qr0 < rem_k_rows) ? *reinterpret_cast<const uint4*>(k_base + qr0 * 64 + k_off + qk) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_lds = [&](int buf) {
        const int qk = (tid & 3) * 4;
        const int qr0 = tid >> 2;
        const int qr1 = qr0 + 64;
        Qs[buf][qk + 0][qr0] = pq0.x; Qs[buf][qk + 1][qr0] = pq0.y;
        Qs[buf][qk + 2][qr0] = pq0.z; Qs[buf][qk + 3][qr0] = pq0.w;
        Qs[buf][qk + 0][qr1] = pq1.x; Qs[buf][qk + 1][qr1] = pq1.y;
        Qs[buf][qk + 2][qr1] = pq1.z; Qs[buf][qk + 3][qr1] = pq1.w;
        Ks[buf][qk + 0][qr0] = pk.x;  Ks[buf][qk + 1][qr0] = pk.y;
        Ks[buf][qk + 2][qr0] = pk.z;  Ks[buf][qk + 3][qr0] = pk.w;
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int st = 0; st < 4; ++st) {
        const int nxt = buf ^ 1;
        if (st + 1 < 4) load_gmem(st + 1);
        qsel_sched_barrier();

        auto mac_f16 = [&](const uint4& av0, const uint4& av1, const uint4& bv) {
            const uint32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            const uint32_t b[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = qsel_fdot2(a[i], b[j], acc[i][j]);
        };

        uint4 a0_0 = *reinterpret_cast<const uint4*>(&Qs[buf][0][a_off0]);
        uint4 a1_0 = *reinterpret_cast<const uint4*>(&Qs[buf][0][a_off1]);
        uint4 b_0  = *reinterpret_cast<const uint4*>(&Ks[buf][0][b_off]);
        uint4 a0_1 = *reinterpret_cast<const uint4*>(&Qs[buf][1][a_off0]);
        uint4 a1_1 = *reinterpret_cast<const uint4*>(&Qs[buf][1][a_off1]);
        uint4 b_1  = *reinterpret_cast<const uint4*>(&Ks[buf][1][b_off]);
        qsel_sched_barrier();
        mac_f16(a0_0, a1_0, b_0);
        qsel_sched_barrier();

        a0_0 = *reinterpret_cast<const uint4*>(&Qs[buf][2][a_off0]);
        a1_0 = *reinterpret_cast<const uint4*>(&Qs[buf][2][a_off1]);
        b_0  = *reinterpret_cast<const uint4*>(&Ks[buf][2][b_off]);
        qsel_sched_barrier();
        mac_f16(a0_1, a1_1, b_1);
        qsel_sched_barrier();

#pragma nounroll
        for (int p = 2; p < 14; p += 2) {
            a0_1 = *reinterpret_cast<const uint4*>(&Qs[buf][p + 1][a_off0]);
            a1_1 = *reinterpret_cast<const uint4*>(&Qs[buf][p + 1][a_off1]);
            b_1  = *reinterpret_cast<const uint4*>(&Ks[buf][p + 1][b_off]);
            qsel_sched_barrier();
            mac_f16(a0_0, a1_0, b_0);
            qsel_sched_barrier();

            a0_0 = *reinterpret_cast<const uint4*>(&Qs[buf][p + 2][a_off0]);
            a1_0 = *reinterpret_cast<const uint4*>(&Qs[buf][p + 2][a_off1]);
            b_0  = *reinterpret_cast<const uint4*>(&Ks[buf][p + 2][b_off]);
            qsel_sched_barrier();
            mac_f16(a0_1, a1_1, b_1);
            qsel_sched_barrier();
        }

        a0_1 = *reinterpret_cast<const uint4*>(&Qs[buf][15][a_off0]);
        a1_1 = *reinterpret_cast<const uint4*>(&Qs[buf][15][a_off1]);
        b_1  = *reinterpret_cast<const uint4*>(&Ks[buf][15][b_off]);
        qsel_sched_barrier();
        mac_f16(a0_0, a1_0, b_0);
        qsel_sched_barrier();
        mac_f16(a0_1, a1_1, b_1);
        qsel_sched_barrier();

        if (st + 1 < 4) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    float ks[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t b = b0 + b_off + j;
        ks[j] = (b < reach) ? k_scale[b] : 0.0f;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int64_t qi = q0 + ty + half * 16;
        if (qi >= nq) continue;
        const int64_t n_bid = steps[qi * kStepCount + kStepNBid];
        const int64_t lim = (n_bid < max_blocks) ? n_bid : max_blocks;
        const int64_t b_start = b0 + b_off;
        if (b_start >= lim) continue;

        const float4 qs = *reinterpret_cast<const float4*>(q_scale + qi * kIdxHeads);
        const int h0 = half * 4;
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // (acc * qs) * ks avoids FTZ flush when qs * ks < 2^-126 (acc is O(2^30..2^35))!
            const float d0 = (acc[h0 + 0][j] * qs.x) * ks[j];
            const float d1 = (acc[h0 + 1][j] * qs.y) * ks[j];
            const float d2 = (acc[h0 + 2][j] * qs.z) * ks[j];
            const float d3 = (acc[h0 + 3][j] * qs.w) * ks[j];
            sc[j] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                    (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
        }
        float* dst = out + qi * max_blocks + b_start;
        if (b_start + 4 <= lim) {
            qsel_f32x4_a4 v = {sc[0], sc[1], sc[2], sc[3]};
            *reinterpret_cast<qsel_f32x4_a4*>(dst) = v;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (b_start + j < lim) dst[j] = sc[j];
            }
        }
    }
}

// ============================================================================
// Pass-1 Candidate 2: Scaled FP16 128x128 (BK2=16, 32,768 B LDS exact, 2 blk/CU, 0 B spill)
//   64 v_dot2_f32_f16 per 4 ds_read_b128 (+50% ALU/LDS ratio), 4 stages (half the barriers),
//   0-bank-conflict XOR swizzle, staggered lgkmcnt(2) overlap, q-fast 8x L2 reuse of k_f16!
// ============================================================================
template <bool B_FAST = false>
__launch_bounds__(256, 2)
__global__ void gfx906_qsa_tp_score1_f16_128x128_kernel(
    const uint16_t* __restrict__ k_f16,
    const float* __restrict__ k_scale,
    const uint16_t* __restrict__ q_f16,
    const float* __restrict__ q_scale,
    const int32_t* __restrict__ steps,
    int64_t nq,
    int64_t max_blocks,
    int64_t reach,
    float* __restrict__ out) {
    constexpr int QT = 32;
    constexpr int BM = QT * kIdxHeads;  // 128
    constexpr int BN = 128;
    constexpr int BK2 = 16;             // 32 FP16 dims/stage, 4 stages

    const int64_t q0 = static_cast<int64_t>(B_FAST ? blockIdx.y : blockIdx.x) * QT;
    const int64_t b0 = static_cast<int64_t>(B_FAST ? blockIdx.x : blockIdx.y) * BN;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g   = qsel_rfl(tid >> 6);
    const int q   = (tid >> 4) & 3;
    const int ql  = tid & 15;
    const int tx  = ((q & 1) << 3) | (ql & 7);
    const int ty  = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off0 = ty * 4;
    const int a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4;
    const int b_off1 = tx * 4 + 64;

    __shared__ alignas(16) uint32_t Qs[2][BK2][BM];
    __shared__ alignas(16) uint32_t Ks[2][BK2][BN];

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int rem_q_rows = static_cast<int>((nq - q0) * kIdxHeads);
    const int rem_k_rows = static_cast<int>(reach - b0);
    const uint32_t* const q_base = reinterpret_cast<const uint32_t*>(q_f16 + q0 * kIdxHeads * kIdxDim);
    const uint32_t* const k_base = reinterpret_cast<const uint32_t*>(k_f16 + b0 * kIdxDim);

    uint4 pq0, pq1, pk0, pk1;
    auto load_gmem = [&](int st) {
        const int r0 = tid >> 2;
        const int r1 = r0 + 64;
        const int k_off = st * BK2 + (tid & 3) * 4;
        pq0 = (r0 < rem_q_rows) ? *reinterpret_cast<const uint4*>(q_base + r0 * 64 + k_off) : make_uint4(0u, 0u, 0u, 0u);
        pq1 = (r1 < rem_q_rows) ? *reinterpret_cast<const uint4*>(q_base + r1 * 64 + k_off) : make_uint4(0u, 0u, 0u, 0u);
        pk0 = (r0 < rem_k_rows) ? *reinterpret_cast<const uint4*>(k_base + r0 * 64 + k_off) : make_uint4(0u, 0u, 0u, 0u);
        pk1 = (r1 < rem_k_rows) ? *reinterpret_cast<const uint4*>(k_base + r1 * 64 + k_off) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_lds = [&](int buf) {
        const int r0 = tid >> 2;
        const int r1 = r0 + 64;
        const int k0 = (tid & 3) * 4;
        const int swz = k0 << 1;
        const int s0 = r0 ^ swz;
        const int s1 = r1 ^ swz;
        Qs[buf][k0 + 0][s0] = pq0.x; Qs[buf][k0 + 1][s0] = pq0.y;
        Qs[buf][k0 + 2][s0] = pq0.z; Qs[buf][k0 + 3][s0] = pq0.w;
        Qs[buf][k0 + 0][s1] = pq1.x; Qs[buf][k0 + 1][s1] = pq1.y;
        Qs[buf][k0 + 2][s1] = pq1.z; Qs[buf][k0 + 3][s1] = pq1.w;
        Ks[buf][k0 + 0][s0] = pk0.x; Ks[buf][k0 + 1][s0] = pk0.y;
        Ks[buf][k0 + 2][s0] = pk0.z; Ks[buf][k0 + 3][s0] = pk0.w;
        Ks[buf][k0 + 0][s1] = pk1.x; Ks[buf][k0 + 1][s1] = pk1.y;
        Ks[buf][k0 + 2][s1] = pk1.z; Ks[buf][k0 + 3][s1] = pk1.w;
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int st = 0; st < 4; ++st) {
        const int nxt = buf ^ 1;
        if (st + 1 < 4) load_gmem(st + 1);
        qsel_sched_barrier();

#pragma nounroll
        for (int p = 0; p < BK2; ++p) {
            const int swz = (p & 12) << 1;
            const uint4 av0 = *reinterpret_cast<const uint4*>(&Qs[buf][p][a_off0 ^ swz]);
            const uint4 bv0 = *reinterpret_cast<const uint4*>(&Ks[buf][p][b_off0 ^ swz]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&Qs[buf][p][a_off1 ^ swz]);
            const uint4 bv1 = *reinterpret_cast<const uint4*>(&Ks[buf][p][b_off1 ^ swz]);
            qsel_sched_barrier();
            const uint32_t a0[4] = {av0.x, av0.y, av0.z, av0.w};
            const uint32_t b0v[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
            const uint32_t a1[4] = {av1.x, av1.y, av1.z, av1.w};
            const uint32_t b1v[4] = {bv1.x, bv1.y, bv1.z, bv1.w};
            // Quadrant (0,0) first -> depends only on av0, bv0 (allows lgkmcnt(2) overlap of av1, bv1!)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = qsel_fdot2(a0[i], b0v[j], acc[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j + 4] = qsel_fdot2(a0[i], b1v[j], acc[i][j + 4]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i + 4][j] = qsel_fdot2(a1[i], b0v[j], acc[i + 4][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i + 4][j + 4] = qsel_fdot2(a1[i], b1v[j], acc[i + 4][j + 4]);
            qsel_sched_barrier();
        }

        if (st + 1 < 4) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    float ks[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t b_lo = b0 + b_off0 + j;
        const int64_t b_hi = b0 + b_off1 + j;
        ks[j]     = (b_lo < reach) ? k_scale[b_lo] : 0.0f;
        ks[j + 4] = (b_hi < reach) ? k_scale[b_hi] : 0.0f;
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int64_t qi = q0 + ty + half * 16;
        if (qi >= nq) continue;
        const int64_t n_bid = steps[qi * kStepCount + kStepNBid];
        const int64_t lim = (n_bid < max_blocks) ? n_bid : max_blocks;
        const float4 qs = *reinterpret_cast<const float4*>(q_scale + qi * kIdxHeads);
        const int h0 = half * 4;
        float* row_out = out + qi * max_blocks;

        // Low 4 blocks (b_off0)
        const int64_t bs0 = b0 + b_off0;
        if (bs0 < lim) {
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float d0 = (acc[h0 + 0][j] * qs.x) * ks[j];
                const float d1 = (acc[h0 + 1][j] * qs.y) * ks[j];
                const float d2 = (acc[h0 + 2][j] * qs.z) * ks[j];
                const float d3 = (acc[h0 + 3][j] * qs.w) * ks[j];
                sc[j] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                        (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            }
            if (bs0 + 4 <= lim) {
                qsel_f32x4_a4 v = {sc[0], sc[1], sc[2], sc[3]};
                *reinterpret_cast<qsel_f32x4_a4*>(row_out + bs0) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (bs0 + j < lim) row_out[bs0 + j] = sc[j];
            }
        }
        // High 4 blocks (b_off1)
        const int64_t bs1 = b0 + b_off1;
        if (bs1 < lim) {
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float d0 = (acc[h0 + 0][j + 4] * qs.x) * ks[j + 4];
                const float d1 = (acc[h0 + 1][j + 4] * qs.y) * ks[j + 4];
                const float d2 = (acc[h0 + 2][j + 4] * qs.z) * ks[j + 4];
                const float d3 = (acc[h0 + 3][j + 4] * qs.w) * ks[j + 4];
                sc[j] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                        (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            }
            if (bs1 + 4 <= lim) {
                qsel_f32x4_a4 v = {sc[0], sc[1], sc[2], sc[3]};
                *reinterpret_cast<qsel_f32x4_a4*>(row_out + bs1) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (bs1 + j < lim) row_out[bs1 + j] = sc[j];
            }
        }
    }
}

// ============================================================================
// Exact Tail Block Kernel (0-ULP bit-exact to block_scores_tail_kernel)
//   4 lanes per query (1 lane/head, float4 loads -> 4x faster than 1-thread serial, 0 LDS, 0 barriers!)
// ============================================================================
__launch_bounds__(64, 4)
__global__ void gfx906_qsa_tp_tail_kernel(
    const float* __restrict__ dead,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t nq,
    int64_t max_blocks,
    float* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int q_loc = tid >> 2;       // 16 queries per Wave64 CTA!
    const int h = tid & 3;            // head 0..3
    const int64_t qi = static_cast<int64_t>(blockIdx.x) * 16 + q_loc;
    float r = 0.0f;
    bool active = false;
    int64_t n_kv = 0;
    int64_t n_bid = 0;
    if (qi < nq) {
        n_kv = steps[qi * kStepCount + kStepNKv];
        n_bid = steps[qi * kStepCount + kStepNBid];
        active = (n_bid >= 0 && n_bid < max_blocks);
    }
    if (active) {
        const float4* q4 = reinterpret_cast<const float4*>(q_idx + (qi * kIdxHeads + h) * kIdxDim);
        const float4* d4 = reinterpret_cast<const float4*>(dead);
        float acc = 0.0f;
#pragma nounroll
        for (int k4 = 0; k4 < 32; ++k4) {
            const float4 qv = q4[k4];
            const float4 dv = d4[k4];
            acc = fmaf(qv.w, dv.w, fmaf(qv.z, dv.z, fmaf(qv.y, dv.y, fmaf(qv.x, dv.x, acc))));
        }
        r = (acc > 0.0f) ? acc : 0.0f;
    }
    // Exact order ((r0 + r1) + r2) + r3 within aligned 4-lane group via DPP!
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x00, 0xf, 0xf, true));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x55, 0xf, 0xf, true));
    const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0xaa, 0xf, 0xf, true));
    const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0xff, 0xf, 0xf, true));
    if (active && h == 0) {
        float sc = ((r0 + r1) + r2) + r3;
        if (n_kv % kBlockR != 0) sc += 1e9f;
        out[qi * max_blocks + n_bid] = sc;
    }
}

// ============================================================================
// Wave64 Fast-Skip Band Kernel (28.7 KiB LDS -> 2 blk/CU = 16 waves/CU, 0 B spill)
//   - 2-pass BF16 sample floor F (half the barriers, strictly <= exact sample floor!)
//   - 4x-float4 unrolled streaming scan (4x MLP, ~500 GB/s, zero per-iter wave sync!)
//   - Global kn_max fast-skip (skips ~96% of kn[b] loads & qsel_interval calls!)
// ============================================================================
template <int MIN_SHIFT>
__device__ __forceinline__ uint32_t qsel_w64_select(
    const uint32_t* __restrict__ c_key,
    const int32_t* __restrict__ c_blk,
    int n,
    int target,
    bool unit,
    int64_t n_bid,
    int w_tail,
    int hist[4][256],
    int* __restrict__ s_w4,
    int& s_digit,
    int& s_above,
    int t) {
    const int wave = t >> 6;
    int* my_h = hist[wave & 3];
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= MIN_SHIFT; shift -= 8) {
        int* flat = &hist[0][0];
        for (int i = t; i < 1024; i += kBandThreads) flat[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += kBandThreads) {
            const uint32_t k = c_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) {
                const int w = unit ? 1 : (c_blk[i] == static_cast<int32_t>(n_bid) ? w_tail : kBlockR);
                if (w > 0) atomicAdd(&my_h[(k >> shift) & 255u], w);
            }
        }
        __syncthreads();
        if (t < 256) {
            const int d = 255 - t;
            const int val = hist[0][d] + hist[1][d] + hist[2][d] + hist[3][d];
            const int l = t & 63, ww = t >> 6;
            int inc = qsel_w64_inc_scan(val);
            if (l == 63) s_w4[ww] = inc;
            __syncthreads();
            int pref = 0;
            if (ww >= 1) pref += s_w4[0];
            if (ww >= 2) pref += s_w4[1];
            if (ww >= 3) pref += s_w4[2];
            inc += pref;
            const int exc = inc - val;
            if (above + exc < target && above + inc >= target) {
                s_digit = d;
                s_above = above + exc;
            } else if (t == 255 && above + inc < target) {
                s_digit = 0;
                s_above = above + exc;
            }
        } else {
            __syncthreads();
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    return prefix;
}

__launch_bounds__(kBandThreads, 2)
__global__ void gfx906_qsa_tp_band_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    const KeyHeader* __restrict__ hdr,
    const float2* __restrict__ kn,
    const float2* __restrict__ qc,
    int* __restrict__ mode,
    int* __restrict__ cnt,
    int32_t* __restrict__ ids,
    int* __restrict__ tiles,
    unsigned long long* __restrict__ stats_opt) {
    __shared__ uint32_t c_key[kCandCap];
    __shared__ int32_t  c_blk[kCandCap];
    __shared__ int hist[4][256];
    __shared__ int s_w8[8];
    __shared__ float s_e8[8];
    __shared__ int s_digit, s_above, s_n, s_bad, s_cnt, s_wf_tot;
    __shared__ float s_E;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6;
    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv  = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];

    if (qi == 0 && t == 0 && stats_opt != nullptr) {
        atomicAdd(&stats_opt[0], 1ull);  // kStCalls
    }
    if (n_kv <= width) {
        if (t == 0) {
            mode[qi] = 0;
            cnt[qi] = 0;
            if (stats_opt != nullptr) atomicAdd(&stats_opt[2], 1ull);  // kStIdentity
        }
        return;
    }

    if (t == 0) {
        s_n = 0;
        s_bad = 0;
        s_cnt = 0;
    }
    __syncthreads();

    const float2 pq = qc[qi];
    const float P = pq.x, Q = pq.y;
    const int64_t nb = n_bid + 1;
    const int w_tail = static_cast<int>(n_kv - n_bid * kBlockR);
    const float* sc = scores + qi * max_blocks;

    bool full = !(isfinite(P) && isfinite(Q) && P >= 0.0f && Q >= 0.0f && P <= kMaxEps && Q <= kMaxEps);
    float F = -__uint_as_float(0x7f800000u);

    // Step 1: sample every stride-th block to establish floor F (only when nb > kCandCap)
    if (!full && nb > kCandCap) {
        int64_t stride = kSampleStride;
        while ((nb + stride - 1) / stride > kCandCap) stride <<= 1;
        const int ns = static_cast<int>((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += kBandThreads) {
            const int64_t b = static_cast<int64_t>(i) * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                if (qsel_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = qsel_order_key(lo);
            } else if (w_tail > 0) {
                k = qsel_order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = static_cast<int>(((width + kBlockR * stride - 1) / (kBlockR * stride)) * 3 / 2 + 16);
        const uint32_t fk = qsel_w64_select<16>(
            c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_w8, s_digit, s_above, t);
        if (fk != 0u) F = qsel_key_float(fk);
    }

    // Per-256-block superblock skip threshold F_skip(sb) = dn(F - eg_sb):
    // Isolates attention-sink blocks (e.g. b=0) to superblock 0 so 99.5%+ of blocks keep tight F_skip!
    const float neg_inf = -__uint_as_float(0x7f800000u);
    auto get_f_skip = [&](int sb) -> float {
        if (!isfinite(F)) return neg_inf;
        const KeyHeader h = hdr[sb];
        if (h.any_k_bad != 0u) return neg_inf;
        const float e0 = qsel_f32_up(fmaf(__uint_as_float(h.max_kh_bits), Q, kAbsEps));
        const float eg = qsel_f32_up(fmaf(__uint_as_float(h.max_kl_bits), P, e0));
        return (isfinite(eg) && eg <= kMaxEps) ? qsel_f32_dn(F - eg) : neg_inf;
    };

    // Step 2: 4x-float4 unrolled barrier-free streaming scan (4x MLP + wave-uniform superblock F_skip!)
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full) {
        const int64_t nb4 = n_bid >> 2;
        const qsel_f32x4_a4* sc4 = reinterpret_cast<const qsel_f32x4_a4*>(sc);
        auto proc4 = [&](const qsel_f32x4_a4& sv, int64_t b0, float f_skip) {
            if (isfinite(sv[0]) && isfinite(sv[1]) && isfinite(sv[2]) && isfinite(sv[3]) &&
                sv[0] < f_skip && sv[1] < f_skip && sv[2] < f_skip && sv[3] < f_skip) {
                return;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s = sv[j];
                if (isfinite(s) && s < f_skip) continue;
                const int64_t b = b0 + j;
                float lo, hi, e;
                if (!qsel_interval(s, kn[b], P, Q, lo, hi, e)) {
                    bad = true;
                    continue;
                }
                if (lo >= F) wf += kBlockR;
                if (hi >= F) {
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < kCandCap) {
                        c_key[pos] = qsel_order_key(s);
                        c_blk[pos] = static_cast<int32_t>(b);
                    }
                    emax = fmaxf(emax, e);
                }
            }
        };

        int64_t i = t;
        for (; i + 3 * kBandThreads < nb4; i += 4 * kBandThreads) {
            const qsel_f32x4_a4 v0 = sc4[i];
            const qsel_f32x4_a4 v1 = sc4[i + kBandThreads];
            const qsel_f32x4_a4 v2 = sc4[i + 2 * kBandThreads];
            const qsel_f32x4_a4 v3 = sc4[i + 3 * kBandThreads];
            // Each Wave64 reads 64 consecutive float4s = 256 blocks = 1 exact superblock (100% wave-uniform!).
            const float fs0 = get_f_skip(qsel_rfl(static_cast<int>(i >> 6)));
            const float fs1 = get_f_skip(qsel_rfl(static_cast<int>((i + kBandThreads) >> 6)));
            const float fs2 = get_f_skip(qsel_rfl(static_cast<int>((i + 2 * kBandThreads) >> 6)));
            const float fs3 = get_f_skip(qsel_rfl(static_cast<int>((i + 3 * kBandThreads) >> 6)));
            proc4(v0, i << 2, fs0);
            proc4(v1, (i + kBandThreads) << 2, fs1);
            proc4(v2, (i + 2 * kBandThreads) << 2, fs2);
            proc4(v3, (i + 3 * kBandThreads) << 2, fs3);
        }
        for (; i < nb4; i += kBandThreads) {
            proc4(sc4[i], i << 2, get_f_skip(qsel_rfl(static_cast<int>(i >> 6))));
        }
        // Remaining 0..3 full blocks + tail block n_bid
        for (int64_t b = (nb4 << 2) + t; b < nb; b += kBandThreads) {
            if (b < n_bid) {
                const float s = sc[b];
                if (isfinite(s) && s < get_f_skip(static_cast<int>(b >> 8))) continue;
                float lo, hi, e;
                if (!qsel_interval(s, kn[b], P, Q, lo, hi, e)) {
                    bad = true;
                    continue;
                }
                if (lo >= F) wf += kBlockR;
                if (hi >= F) {
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < kCandCap) {
                        c_key[pos] = qsel_order_key(s);
                        c_blk[pos] = static_cast<int32_t>(b);
                    }
                    emax = fmaxf(emax, e);
                }
            } else if (w_tail > 0) {
                const float s = sc[b];
                if (!isfinite(s)) {
                    bad = true;
                    continue;
                }
                if (s >= F) {
                    wf += w_tail;
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < kCandCap) {
                        c_key[pos] = qsel_order_key(s);
                        c_blk[pos] = static_cast<int32_t>(b);
                    }
                }
            }
        }
    }

    wf = qsel_w64_sum(wf);
    emax = qsel_w64_maxf(emax);
    const bool wave_bad = (__ballot(bad) != 0ull);
    if (lane == 0) {
        s_w8[wave] = wf;
        s_e8[wave] = emax;
        if (wave_bad) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < 8; ++w) {
            W += s_w8[w];
            E = fmaxf(E, s_e8[w]);
        }
        s_wf_tot = W;
        s_E = E;
    }
    __syncthreads();

    const int n = s_n;
    full = full || (s_bad != 0) || (n > kCandCap) || (s_wf_tot < width);
    if (!full) {
        const uint32_t t1k = qsel_w64_select<0>(
            c_key, c_blk, n, static_cast<int>(width), false, n_bid, w_tail, hist, s_w8, s_digit, s_above, t);
        const float T1 = qsel_key_float(t1k);
        const float E = s_E;
        const float lo_b = fmaxf(qsel_f32_dn(T1 - E), F);
        const float hi_b = qsel_f32_up(T1 + E);
        for (int i = t; i < n; i += kBandThreads) {
            const int32_t b = c_blk[i];
            if (b >= static_cast<int32_t>(n_bid)) continue;
            float lo, hi, e;
            qsel_interval(qsel_key_float(c_key[i]), kn[b], P, Q, lo, hi, e);
            if (hi >= lo_b && lo <= hi_b) {
                const int p = atomicAdd(&s_cnt, 1);
                if (p < kFlatResCap) ids[qi * kFlatResCap + p] = b;
            }
        }
        __syncthreads();
    }

    if (t == 0) {
        const int tot = s_cnt;
        if (tot > kFlatResCap) full = true;
        if (stats_opt != nullptr) {
            atomicAdd(&stats_opt[1], 1ull);  // kStQueries
            atomicAdd(&stats_opt[9], static_cast<unsigned long long>(n_bid));  // kStBlocks
        }
        if (full) {
            mode[qi] = 2;
            cnt[qi] = 0;
            const int prev = atomicExch(&tiles[qi / 32], 1);
            if (stats_opt != nullptr) {
                atomicAdd(&stats_opt[3], 1ull);  // kStFull
                if (prev == 0) atomicAdd(&stats_opt[4], 1ull);  // kStFullTiles
            }
        } else {
            mode[qi] = 1;
            cnt[qi] = tot;
            if (stats_opt != nullptr) {
                atomicAdd(&stats_opt[5], static_cast<unsigned long long>(tot));  // kStBand
                atomicMax(&stats_opt[6], static_cast<unsigned long long>(tot));  // kStBandMax
                atomicAdd(&stats_opt[7], static_cast<unsigned long long>(n));    // kStCand
                atomicMax(&stats_opt[8], static_cast<unsigned long long>(n));    // kStCandMax
            }
        }
    }
}

// ============================================================================
// Exact FP32 Band Rescore Kernel (0-ULP bit-exact to block_scores_simt2_kernel)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void gfx906_qsa_tp_rescore_kernel(
    const float* __restrict__ pooled,
    const float* __restrict__ q_idx,
    int64_t max_blocks,
    const int* __restrict__ mode,
    const int* __restrict__ cnt,
    const int32_t* __restrict__ ids,
    const int* __restrict__ tiles,
    float* __restrict__ scores) {
    __shared__ alignas(16) float sq[kIdxHeads][kIdxDim];
    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    if (mode[qi] != 1 || tiles[qi / 32] != 0) return;
    const int n_res = cnt[qi];
    if (n_res <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 128) {
        const int h = tid >> 5;
        const int k4 = tid & 31;
        *reinterpret_cast<float4*>(&sq[h][k4 * 4]) =
            *reinterpret_cast<const float4*>(q_idx + (qi * kIdxHeads + h) * kIdxDim + k4 * 4);
    }
    __syncthreads();

    const int32_t* my_ids = ids + qi * kFlatResCap;
    float* dst = scores + qi * max_blocks;
    for (int j = tid; j < n_res; j += 256) {
        const int64_t b = my_ids[j];
        const float4* kp = reinterpret_cast<const float4*>(pooled + b * kIdxDim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma nounroll
        for (int k4 = 0; k4 < 32; ++k4) {
            const float4 kv = kp[k4];
            const float4 q0 = *reinterpret_cast<const float4*>(&sq[0][k4 * 4]);
            const float4 q1 = *reinterpret_cast<const float4*>(&sq[1][k4 * 4]);
            const float4 q2 = *reinterpret_cast<const float4*>(&sq[2][k4 * 4]);
            const float4 q3 = *reinterpret_cast<const float4*>(&sq[3][k4 * 4]);
            a0 = fmaf(q0.w, kv.w, fmaf(q0.z, kv.z, fmaf(q0.y, kv.y, fmaf(q0.x, kv.x, a0))));
            a1 = fmaf(q1.w, kv.w, fmaf(q1.z, kv.z, fmaf(q1.y, kv.y, fmaf(q1.x, kv.x, a1))));
            a2 = fmaf(q2.w, kv.w, fmaf(q2.z, kv.z, fmaf(q2.y, kv.y, fmaf(q2.x, kv.x, a2))));
            a3 = fmaf(q3.w, kv.w, fmaf(q3.z, kv.z, fmaf(q3.y, kv.y, fmaf(q3.x, kv.x, a3))));
        }
        dst[b] = (a0 > 0.0f ? a0 : 0.0f) + (a1 > 0.0f ? a1 : 0.0f) +
                 (a2 > 0.0f ? a2 : 0.0f) + (a3 > 0.0f ? a3 : 0.0f);
    }
}

// ============================================================================
// Exact FP32 Full-Tile Fallback Kernel (runs ONLY on flagged 32-query tiles, 0 B spill)
// ============================================================================
__launch_bounds__(256, 2)
__global__ void gfx906_qsa_tp_full_kernel(
    const float* __restrict__ pooled,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t nq,
    int64_t max_blocks,
    int64_t reach,
    const int* __restrict__ tiles,
    float* __restrict__ out) {
    if (tiles[blockIdx.y] == 0) return;
    constexpr int QT = 32, BN = 64, KC = 16, ROWS = QT * kIdxHeads;
    constexpr int QS = ROWS + 4, KS = BN + 4;
    __shared__ alignas(16) float Qs[KC][QS];
    __shared__ alignas(16) float Ks[KC][KS];
    const int64_t q0 = static_cast<int64_t>(blockIdx.y) * QT;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    const int64_t hi_nbid = steps[qlast * kStepCount + kStepNBid];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;

    for (int64_t b0 = static_cast<int64_t>(blockIdx.x) * BN;
         b0 < reach && b0 < hi_nbid;
         b0 += static_cast<int64_t>(gridDim.x) * BN) {
        float acc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

#pragma nounroll
        for (int kc = 0; kc < kIdxDim; kc += KC) {
            for (int idx = tid; idx < ROWS * (KC / 4); idx += 256) {
                const int r = idx >> 2, k4 = idx & 3;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (q0 + (r >> 2) < nq)
                    v = *reinterpret_cast<const float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + kc + k4 * 4);
                Qs[k4 * 4 + 0][r] = v.x; Qs[k4 * 4 + 1][r] = v.y;
                Qs[k4 * 4 + 2][r] = v.z; Qs[k4 * 4 + 3][r] = v.w;
            }
            for (int idx = tid; idx < BN * (KC / 4); idx += 256) {
                const int c = idx >> 2, k4 = idx & 3;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + c < reach)
                    v = *reinterpret_cast<const float4*>(pooled + (b0 + c) * kIdxDim + kc + k4 * 4);
                Ks[k4 * 4 + 0][c] = v.x; Ks[k4 * 4 + 1][c] = v.y;
                Ks[k4 * 4 + 2][c] = v.z; Ks[k4 * 4 + 3][c] = v.w;
            }
            __syncthreads();
#pragma nounroll
            for (int k = 0; k < KC; ++k) {
                const float4 qr0 = *reinterpret_cast<const float4*>(&Qs[k][ty * 8]);
                const float4 qr1 = *reinterpret_cast<const float4*>(&Qs[k][ty * 8 + 4]);
                const float4 kr  = *reinterpret_cast<const float4*>(&Ks[k][tx * 4]);
                const float qv[8] = {qr0.x, qr0.y, qr0.z, qr0.w, qr1.x, qr1.y, qr1.z, qr1.w};
                const float kv[4] = {kr.x, kr.y, kr.z, kr.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] = fmaf(qv[i], kv[j], acc[i][j]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int64_t qi = q0 + ty * 2 + i;
            if (qi >= nq) continue;
            const int64_t n_bid = steps[qi * kStepCount + kStepNBid];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t b = b0 + tx * 4 + j;
                if (b >= n_bid || b >= max_blocks) continue;
                float sc = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    const float d = acc[i * 4 + h][j];
                    sc += (d > 0.0f) ? d : 0.0f;
                }
                out[qi * max_blocks + b] = sc;
            }
        }
    }
}

// ============================================================================
// Diagnostic Verification Kernel (STRATA_SELECT_TWO_PASS_CHECK=1, 0 B spill)
//   Verifies 0/N differing Top-K IDs, 0-ULP rescored score diffs, and 0 kept bound violations.
// ============================================================================
__launch_bounds__(256)
__global__ void gfx906_qsa_tp_check_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ ids,
    const float* __restrict__ ref,
    const int32_t* __restrict__ ref_ids,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    int64_t cap,
    const float2* __restrict__ kn,
    const float2* __restrict__ qc,
    const int* __restrict__ mode,
    const int* __restrict__ cnt,
    const int32_t* __restrict__ lists,
    const int* __restrict__ tiles,
    unsigned long long* __restrict__ stats) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = static_cast<int>(threadIdx.x);
    const int64_t qi = static_cast<int64_t>(blockIdx.x);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0ull;
    for (int64_t j = t; j < m; j += 256) dif += (ids[qi * cap + j] != ref_ids[qi * cap + j]) ? 1ull : 0ull;
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : (tiles[qi / 32] != 0 ? 2 : mode[qi]);
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) {
        for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    }
    __syncthreads();
    if (dif) atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        const int c = cnt[qi];
        const int32_t* my_list = lists + qi * kFlatResCap;
        for (int j = t; j < c; j += 256) {
            const int b = my_list[j];
            atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = (md == 1) ? qc[qi] : make_float2(0.0f, 0.0f);
        unsigned long long again = 0ull, again_dif = 0ull, kept = 0ull, kept_out = 0ull;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = (md == 2) || (b == n_bid) || (((tp_mark[b >> 5] >> (b & 31)) & 1u) != 0u);
            if (exact) {
                ++again;
                again_dif += (__float_as_uint(s1[b]) != __float_as_uint(s3[b])) ? 1ull : 0ull;
            } else {
                ++kept;
                const float e0 = qsel_f32_up(fmaf(kn[b].x, pq.y, kAbsEps));
                const float e  = qsel_f32_up(fmaf(kn[b].y, pq.x, e0));
                const double d = fabs(static_cast<double>(s1[b]) - static_cast<double>(s3[b]));
                kept_out += !(d <= static_cast<double>(e)) ? 1ull : 0ull;
                const float r = static_cast<float>(d / static_cast<double>(e));
                ratio = fmaxf(ratio, (r == r) ? r : __uint_as_float(0x7f800000u));
            }
        }
        if (again)     atomicAdd(&s_acc[1], again);
        if (again_dif) atomicAdd(&s_acc[2], again_dif);
        if (kept)      atomicAdd(&s_acc[3], kept);
        if (kept_out)  atomicAdd(&s_acc[4], kept_out);
        const uint32_t ru = __float_as_uint(ratio);
        if (ru > s_ratio) atomicMax(&s_ratio, ru);
    }
    __syncthreads();
    if (t == 0 && stats != nullptr) {
        atomicAdd(&stats[10], 1ull);                                      // kChkQueries
        if (s_acc[0]) atomicAdd(&stats[11], 1ull);                        // kChkIdQueries
        atomicAdd(&stats[12], s_acc[0]);                                  // kChkIdEntries
        atomicAdd(&stats[13], s_acc[1]);                                  // kChkRescored
        atomicAdd(&stats[14], s_acc[2]);                                  // kChkRescoredDiff
        atomicAdd(&stats[15], s_acc[3]);                                  // kChkKept
        atomicAdd(&stats[16], s_acc[4]);                                  // kChkKeptOut
        atomicMax(&stats[17], static_cast<unsigned long long>(s_ratio));  // kChkRatioMax
    }
}

// ============================================================================
// Feature Gate & Host Launchers (key_cap = actual chunk n_blocks!)
// ============================================================================
inline bool qsa_sel_pf_enabled() {
    static const bool on = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && be[0] == '1') return false;
        if (std::getenv("STRATA_SELECT_OLD") != nullptr) return false;
        if (const char* simt = std::getenv("STRATA_SELECT_SIMT"); simt != nullptr && simt[0] == '0') return false;
        if (const char* tp = std::getenv("STRATA_SELECT_TWO_PASS"); tp != nullptr && tp[0] == '0') return false;
        if (const char* e = std::getenv("STRATA_GFX906_QSA_SEL_PF"); e != nullptr && e[0] != '\0') {
            return e[0] != '0';
        }
        return true;
    }();
    return on;
}

inline bool launch_keys_f16(
    const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t key_cap,
    void* scratch, uint64_t scratch_bytes, hipStream_t stream) {
    if (n_blocks < 0 || n_blocks > key_cap || nq_cap <= 0 || nq_cap > 4096) return false;
    const ScratchLayout L = make_layout_f16(nq_cap, key_cap);
    if (!scratch || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t n_sb = static_cast<size_t>(((key_cap > 0 ? key_cap : 1) + 255) >> 8);
    if (hipMemsetAsync(base + L.hdr, 0, n_sb * sizeof(KeyHeader), stream) != hipSuccess) return false;
    if (n_blocks == 0) return true;
    hipLaunchKernelGGL(
        gfx906_qsa_tp_keys_f16_kernel,
        dim3(static_cast<unsigned>((n_blocks + 3) / 4)), dim3(256), 0, stream,
        pooled, n_blocks,
        reinterpret_cast<KeyHeader*>(base + L.hdr),
        reinterpret_cast<float2*>(base + L.kn),
        reinterpret_cast<float*>(base + L.k_scale),
        reinterpret_cast<uint16_t*>(base + L.k_data));
    return true;
}

// Lean engine-only Pass-1 launcher (instantiates only b-fast score1_f16_128x128<true>: 115V, 32 KiB LDS, 0 B spill;
// b-fast grid dim3(btiles128, qtiles) eliminates 256-row 512 KiB L2/TLB thrashing at live max_blocks=131074!).
// Caller launches upstream `block_scores_tail_kernel` between `launch_score1_f16_engine` and
// `launch_band_rescore_f16_engine` so the tail block is 0-ULP bit-identical to `qsa_block_scores_tc`.
inline bool launch_score1_f16_engine(
    const float* q_idx, const int32_t* steps,
    int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t key_cap, float* scores,
    void* scratch, uint64_t scratch_bytes, hipStream_t stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (nq > nq_cap || nq_cap > 4096) return false;
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach - 1 > key_cap) return false;
    const ScratchLayout L = make_layout_f16(nq_cap, key_cap);
    if (!scratch || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float*     k_scale = reinterpret_cast<const float*>(base + L.k_scale);
    const uint16_t*  k_f16   = reinterpret_cast<const uint16_t*>(base + L.k_data);
    uint16_t*        q_f16   = reinterpret_cast<uint16_t*>(base + L.q_data);
    float*           q_scale = reinterpret_cast<float*>(base + L.q_scale);
    float2*          qc      = reinterpret_cast<float2*>(base + L.qc);
    int*             tiles   = reinterpret_cast<int*>(base + L.tiles);
    const unsigned qtiles = static_cast<unsigned>((nq + 31) / 32);
    const int64_t key_reach = (reach <= key_cap) ? reach : key_cap;

    hipLaunchKernelGGL(gfx906_qsa_tp_prep_q_f16_kernel, dim3(static_cast<unsigned>(nq)), dim3(256), 0, stream,
                       q_idx, nq, q_f16, q_scale, qc, tiles);
    const unsigned btiles128 = static_cast<unsigned>((key_reach + 127) / 128);
    if (btiles128 > 0) {
        hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x128_kernel<true>), dim3(btiles128, qtiles), dim3(256), 0, stream,
                           k_f16, k_scale, q_f16, q_scale, steps, nq, max_blocks, key_reach, scores);
    }
    return true;
}

inline void launch_band_rescore_f16_engine(
    const float* pooled, const float* q_idx, const int32_t* steps,
    int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t key_cap, float* scores,
    void* scratch, hipStream_t stream, int64_t active_blocks,
    unsigned long long* stats_opt = nullptr) {
    if (nq <= 0) return;
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    const ScratchLayout L = make_layout_f16(nq_cap, key_cap);
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const KeyHeader* hdr   = reinterpret_cast<const KeyHeader*>(base + L.hdr);
    const float2*    kn    = reinterpret_cast<const float2*>(base + L.kn);
    float2*          qc    = reinterpret_cast<float2*>(base + L.qc);
    int*             mode  = reinterpret_cast<int*>(base + L.mode);
    int*             cnt   = reinterpret_cast<int*>(base + L.cnt);
    int32_t*         ids   = reinterpret_cast<int32_t*>(base + L.ids);
    int*             tiles = reinterpret_cast<int*>(base + L.tiles);
    const unsigned qtiles = static_cast<unsigned>((nq + 31) / 32);

    hipLaunchKernelGGL(gfx906_qsa_tp_band_kernel, dim3(static_cast<unsigned>(nq)), dim3(kBandThreads), 0, stream,
                       scores, steps, max_blocks, hdr, kn, qc, mode, cnt, ids, tiles, stats_opt);
    hipLaunchKernelGGL(gfx906_qsa_tp_rescore_kernel, dim3(static_cast<unsigned>(nq)), dim3(256), 0, stream,
                       pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const unsigned reach_bt64 = static_cast<unsigned>((reach + 63) / 64);
    const unsigned full_gx = reach_bt64 < 64u ? reach_bt64 : 64u;
    if (full_gx > 0) {
        hipLaunchKernelGGL(gfx906_qsa_tp_full_kernel, dim3(full_gx, qtiles), dim3(256), 0, stream,
                           pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    }
}

inline void launch_check_f16(
    const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
    const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t key_cap,
    int64_t cap, void* scratch, unsigned long long* stats, hipStream_t stream) {
    if (nq <= 0 || !scratch || !stats) return;
    const size_t mark = static_cast<size_t>((max_blocks + 31) / 32) * 4u;
    if (mark > 48u * 1024u) return;
    const ScratchLayout L = make_layout_f16(nq_cap, key_cap);
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    hipLaunchKernelGGL(
        gfx906_qsa_tp_check_kernel,
        dim3(static_cast<unsigned>(nq)), dim3(256), mark, stream,
        scores, ids, ref_scores, ref_ids, steps, max_blocks, cap,
        reinterpret_cast<const float2*>(base + L.kn),
        reinterpret_cast<const float2*>(base + L.qc),
        reinterpret_cast<const int*>(base + L.mode),
        reinterpret_cast<const int*>(base + L.cnt),
        reinterpret_cast<const int32_t*>(base + L.ids),
        reinterpret_cast<const int*>(base + L.tiles),
        stats);
}

// Standalone helper supporting both 128x64 / 128x128 and q-fast / b-fast grid orders.
inline bool launch_scores_two_pass_f16(
    const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
    int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t key_cap, float* scores,
    void* scratch, uint64_t scratch_bytes, hipStream_t stream, int64_t active_blocks,
    bool use_128x128 = true, unsigned long long* stats_opt = nullptr, bool b_fast = false) {
    if (nq <= 0) return true;
    if (nq > nq_cap || nq_cap > 4096) return false;
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // active_blocks is n_bid_last + 1; full blocks scored by score1 are strictly < n_bid_last <= key_cap!
    if (reach - 1 > key_cap) return false;
    const ScratchLayout L = make_layout_f16(nq_cap, key_cap);
    if (!scratch || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const KeyHeader* hdr     = reinterpret_cast<const KeyHeader*>(base + L.hdr);
    const float2*    kn      = reinterpret_cast<const float2*>(base + L.kn);
    const float*     k_scale = reinterpret_cast<const float*>(base + L.k_scale);
    const uint16_t*  k_f16   = reinterpret_cast<const uint16_t*>(base + L.k_data);
    uint16_t*        q_f16   = reinterpret_cast<uint16_t*>(base + L.q_data);
    float*           q_scale = reinterpret_cast<float*>(base + L.q_scale);
    float2*          qc      = reinterpret_cast<float2*>(base + L.qc);
    int*             mode    = reinterpret_cast<int*>(base + L.mode);
    int*             cnt     = reinterpret_cast<int*>(base + L.cnt);
    int32_t*         ids     = reinterpret_cast<int32_t*>(base + L.ids);
    int*             tiles   = reinterpret_cast<int*>(base + L.tiles);
    const unsigned qtiles = static_cast<unsigned>((nq + 31) / 32);
    const int64_t key_reach = (reach <= key_cap) ? reach : key_cap;

    hipLaunchKernelGGL(gfx906_qsa_tp_prep_q_f16_kernel, dim3(static_cast<unsigned>(nq)), dim3(256), 0, stream,
                       q_idx, nq, q_f16, q_scale, qc, tiles);
    if (use_128x128) {
        const unsigned btiles128 = static_cast<unsigned>((key_reach + 127) / 128);
        if (btiles128 > 0) {
            if (b_fast) {
                hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x128_kernel<true>), dim3(btiles128, qtiles), dim3(256), 0, stream,
                                   k_f16, k_scale, q_f16, q_scale, steps, nq, max_blocks, key_reach, scores);
            } else {
                hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x128_kernel<false>), dim3(qtiles, btiles128), dim3(256), 0, stream,
                                   k_f16, k_scale, q_f16, q_scale, steps, nq, max_blocks, key_reach, scores);
            }
        }
    } else {
        const unsigned btiles64 = static_cast<unsigned>((key_reach + 63) / 64);
        if (btiles64 > 0) {
            if (b_fast) {
                hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x64_kernel<true>), dim3(btiles64, qtiles), dim3(256), 0, stream,
                                   k_f16, k_scale, q_f16, q_scale, steps, nq, max_blocks, key_reach, scores);
            } else {
                hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x64_kernel<false>), dim3(qtiles, btiles64), dim3(256), 0, stream,
                                   k_f16, k_scale, q_f16, q_scale, steps, nq, max_blocks, key_reach, scores);
            }
        }
    }
    hipLaunchKernelGGL(gfx906_qsa_tp_tail_kernel, dim3(static_cast<unsigned>((nq + 15) / 16)), dim3(64), 0, stream,
                       dead, q_idx, steps, nq, max_blocks, scores);
    hipLaunchKernelGGL(gfx906_qsa_tp_band_kernel, dim3(static_cast<unsigned>(nq)), dim3(kBandThreads), 0, stream,
                       scores, steps, max_blocks, hdr, kn, qc, mode, cnt, ids, tiles, stats_opt);
    hipLaunchKernelGGL(gfx906_qsa_tp_rescore_kernel, dim3(static_cast<unsigned>(nq)), dim3(256), 0, stream,
                       pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const unsigned btiles64 = static_cast<unsigned>((reach + 63) / 64);
    const unsigned full_gx = btiles64 < 64u ? btiles64 : 64u;
    if (full_gx > 0) {
        hipLaunchKernelGGL(gfx906_qsa_tp_full_kernel, dim3(full_gx, qtiles), dim3(256), 0, stream,
                           pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    }
    return true;
}

}  // namespace strata::kernels::gfx906_qsa_sel

#endif  // defined(__HIPCC__)
