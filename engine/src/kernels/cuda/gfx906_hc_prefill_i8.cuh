// engine/src/kernels/cuda/gfx906_hc_prefill_i8.cuh
// Stage Q4-17 (MI50 gfx906): Direct SoA64 Q8_0 W8A8 sdot4 Hyper-Connection Prefill Pipeline (+0 B VRAM).
//
// Eliminates the remaining HC prefill bottlenecks on Qwen4-35B-A3B UD-Q5_K_XL / UD-Q6_K_XL (q4_lite)
// and Flash-Next by consuming the ALREADY in-place repacked 162 HC Q8_0 SoA64 matrices directly with
// gfx906 v_dot4_i32_i8 (sdot4, 56.8 TOP/s peak vs 28.4 TFLOPS FP16 dot2):
//
//   1. gfx906_hc_write_norm_rs_inj_q8_kernel<N, WRITE_R>:
//        Fuses gr_write (when WRITE_R) + RMSNorm rs + BF16 next-half inject + 8-lane DPP/ds_swizzle
//        Q8_0 activation quantization into row-major X_q8 (qs[T, D] + d[T, D/32]), packed directly
//        inside the already-allocated dead m.xn16 buffer (+0 B VRAM, fits for all T >= 1).
//   2. gfx906_hc_down_silu_q8_{64x128,64x64}_kernel<N, LR, WRITE_LO16, F16_ACT>:
//        Double-buffered rolled sdot4 GEMM reading row-major X_q8 (0-bank-conflict XOR-swizzled LDS)
//        and in-place SoA64 w_down (up_il == false), applying SiLU(acc / 4) and 8-lane DPP/ds_swizzle
//        Q8_0 quantization directly into row-major lo_q8 packed inside dead m.lo (+0 B VRAM, all T >= 1).
//   3. gfx906_hc_upmix_q8_64x128_kernel<N, LR, F16_ACT>:
//        Eliminates all 80/chunk hc_bf16_view(*wu) dequant launches + BF16->FP16 conversion!
//        Double-buffered rolled sdot4 GEMM reading row-major lo_q8 and in-place UP_INTERLEAVED SoA64
//        w_up (up_il == true: rt = col >> 4, l = (sc << 4) | (col & 15)) with 0 weight permutation and
//        0 LDS bank conflicts. All 4 streams of each thread's (4 tokens x 8 dims) lie in the same
//        Wave64 (lane ^ 4, lane ^ 16), enabling coalesced float4 R/w_norm loads, 2x ds_swizzle stream
//        reduction, and coalesced float4/uint2 stores to mixed / mixed16 / mixed_h.
//   4. gfx906_hc_quant_16_to_q8_row_kernel<LR, F16_ACT>:
//        Optional fallback quantizer (lo16 -> row-major lo_q8) if upmix runs without sdot4 down.
//
// Feature gate:
//   STRATA_GFX906_HC_PF_I8=0  opt-out back to Stage Q4-13 FP16 dot2 HC prefill path
//   Auto-disabled under STRATA_BIT_EXACT=1, STRATA_F16_RANGE, STRATA_DBG_NAN, or STRATA_HC_Q8_SOA64=0.
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace strata::prefill::gfx906_hc_i8 {

static constexpr uint32_t kWSoaTileBytes = 2176u;
static constexpr int kHC = 4;

typedef float hc_f32x4 __attribute__((ext_vector_type(4), aligned(16)));

__device__ __forceinline__ float4 hc_nt_load_f4(const float* p) {
    const hc_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const hc_f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ int32_t hc_sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ int hc_rfl(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ void hc_sched_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ float hc_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hc_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t hc_hf(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint16_t hc_hf_sat(float f) {
    return hc_hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ uint16_t hc_bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t hc_pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return static_cast<uint32_t>(x & 0xff);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

// 8-lane max reduction over aligned groups (lane & 7) in Wave64: 2x DPP + 1x ds_swizzle (0 LDS, 0 barriers).
__device__ __forceinline__ float hc_max8(float m) {
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m), 0xb1, 0xf, 0xf, true)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m), 0x4e, 0xf, 0xf, true)));
    m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, m), 0x101f)));
    return m;
}

// 4-stream sum reduction across lanes (l, l^4, l^16, l^20): 2x ds_swizzle (0 LDS, 0 ds_bpermute).
__device__ __forceinline__ float hc_sum_streams4(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));  // xor 4
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));  // xor 16
    return v;
}

__device__ __forceinline__ float hc_w64_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return (r0 + r16) + (r32 + r48);
}

// Row-major Q8_0 buffer split inside an existing scratch buffer (qs [T, K] followed by 256B-aligned d [T, K/32]).
struct RowQ8Buf {
    uint8_t* qs;
    float* d;
};

inline RowQ8Buf split_row_q8(void* base, int64_t T, int64_t K) {
    uint8_t* p = static_cast<uint8_t*>(base);
    const size_t d_off = (static_cast<size_t>(T) * static_cast<size_t>(K) + 255u) & ~static_cast<size_t>(255u);
    return RowQ8Buf{p, reinterpret_cast<float*>(p + d_off)};
}

inline size_t row_q8_bytes(int64_t T, int64_t K) {
    const size_t d_off = (static_cast<size_t>(T) * static_cast<size_t>(K) + 255u) & ~static_cast<size_t>(255u);
    return d_off + static_cast<size_t>(T) * static_cast<size_t>(K >> 5) * sizeof(float);
}

// ============================================================================
// 1. Fused [gr_write +] RMSNorm rs + BF16 next-half inject + row-major X_q8 quant
//    Grid = T CTAs, Block = 256 threads (4 Wave64s, __launch_bounds__(256, 4), 128 B LDS, 0 B spill).
// ============================================================================
template <int N, bool WRITE_R>
__launch_bounds__(256, (N <= 2048) ? 4 : 3)
__global__ void gfx906_hc_write_norm_rs_inj_q8_kernel(
    float* __restrict__ R,
    const float* __restrict__ bo,
    const float* __restrict__ inj_cur,
    int64_t inj_ld,
    const float* __restrict__ w_norm_next,
    const uint16_t* __restrict__ w_inj_next,
    float eps,
    float* __restrict__ rs_out,
    float* __restrict__ inj_next,
    uint8_t* __restrict__ x_q,
    float* __restrict__ x_d) {
    static_assert((N % 32) == 0, "N must be a multiple of 32");
    constexpr int D = kHC * N;
    constexpr int N4 = N / 4;
    constexpr int NB_STREAM = N / 32;
    constexpr int PER4 = (N4 + 255) / 256;
    constexpr bool EXACT_N4 = (N4 % 256) == 0;

    __shared__ float s_rs[kHC][4];
    __shared__ float s_inj[kHC][4];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = hc_rfl(tid >> 6);
    const int lane = tid & 63;

    float4 b_reg[PER4];
    if constexpr (WRITE_R) {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
#pragma unroll
        for (int p = 0; p < PER4; ++p) {
            const int d4 = tid + p * 256;
            if (EXACT_N4 || d4 < N4) b_reg[p] = bo4[d4];
        }
    }

    float inj_acc[kHC] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int c = 0; c < kHC; ++c) {
        float4* r4 = reinterpret_cast<float4*>(R + (t * kHC + c) * N);
        float sc = 0.0f;
        if constexpr (WRITE_R) {
            sc = 2.0f * hc_sigm(inj_cur[t * inj_ld + c] * (1.0f / static_cast<float>(kHC)));
        }
        float4 v[PER4];
        float ss = 0.0f;
#pragma unroll
        for (int p = 0; p < PER4; ++p) {
            const int d4 = tid + p * 256;
            if (EXACT_N4 || d4 < N4) {
                float4 xv = r4[d4];
                if constexpr (WRITE_R) {
                    const float4 bv = b_reg[p];
                    xv = make_float4(fmaf(bv.x, sc, xv.x), fmaf(bv.y, sc, xv.y),
                                     fmaf(bv.z, sc, xv.z), fmaf(bv.w, sc, xv.w));
                    r4[d4] = xv;
                }
                v[p] = xv;
                ss = fmaf(xv.x, xv.x, ss);
                ss = fmaf(xv.y, xv.y, ss);
                ss = fmaf(xv.z, xv.z, ss);
                ss = fmaf(xv.w, xv.w, ss);
            }
        }
        const float ws = hc_w64_sum(ss);
        if (lane == 0) s_rs[c][wave] = ws;
        __syncthreads();
        const float tot_ss = (s_rs[c][0] + s_rs[c][1]) + (s_rs[c][2] + s_rs[c][3]);
        const float rs = rsqrtf(tot_ss * (1.0f / static_cast<float>(N)) + eps);
        if (tid == 0) rs_out[t * kHC + c] = rs;

        const float4* wn4 = reinterpret_cast<const float4*>(w_norm_next + static_cast<size_t>(c) * N);
        uint32_t* xq4 = reinterpret_cast<uint32_t*>(x_q + (t * kHC + c) * N);
        float* xdc = x_d + (t * kHC + c) * NB_STREAM;

#pragma unroll
        for (int p = 0; p < PER4; ++p) {
            const int d4 = tid + p * 256;
            const bool valid = EXACT_N4 || (d4 < N4);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float m = 0.0f;
            if (valid) {
                const float4 wn = wn4[d4];
                y0 = v[p].x * rs * wn.x;
                y1 = v[p].y * rs * wn.y;
                y2 = v[p].z * rs * wn.z;
                y3 = v[p].w * rs * wn.w;
                m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
                for (int j = 0; j < kHC; ++j) {
                    const uint2 wi4 = reinterpret_cast<const uint2*>(
                        w_inj_next + static_cast<size_t>(j) * D + static_cast<size_t>(c) * N)[d4];
                    float acc_j = inj_acc[j];
                    acc_j = fmaf(y0, __uint_as_float(wi4.x << 16), acc_j);
                    acc_j = fmaf(y1, __uint_as_float(wi4.x & 0xffff0000u), acc_j);
                    acc_j = fmaf(y2, __uint_as_float(wi4.y << 16), acc_j);
                    acc_j = fmaf(y3, __uint_as_float(wi4.y & 0xffff0000u), acc_j);
                    inj_acc[j] = acc_j;
                }
            }
            // Uniform EXEC across all lanes of each 8-lane Q8_0 group (N % 32 == 0).
            m = hc_max8(m);
            if (valid) {
                const bool ok = (m > 0.0f) && isfinite(m);
                const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
                const float inv = ok ? (127.0f / m) : 0.0f;
                xq4[d4] = hc_pack4(y0, y1, y2, y3, inv);
                if ((tid & 7) == 0) xdc[d4 >> 3] = d;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < kHC; ++j) {
        const float ws = hc_w64_sum(inj_acc[j]);
        if (lane == 0) s_inj[j][wave] = ws;
    }
    __syncthreads();
    if (tid < kHC) {
        inj_next[t * kHC + tid] = (s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3]);
    }
}

// ============================================================================
// 2A. HC Down + SiLU + Row-Major lo_q8 Quant: BM=64 x BN=128 x BK=64 (2 blk/CU, 0 B spill)
//     Reads row-major X_q8 + in-place SoA64 w_down (up_il == false).
//     Supports both q4_lite (D=8192, LR=256) and flash_next (D=10240, LR=320).
// ============================================================================
template <int N, int LR, bool WRITE_LO16, bool F16_ACT>
__launch_bounds__(256, 2)
__global__ void gfx906_hc_down_silu_q8_64x128_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ X_d,
    const uint8_t* __restrict__ W_soa,
    uint8_t* __restrict__ lo_q,
    float* __restrict__ lo_d,
    uint16_t* __restrict__ lo16,
    int T) {
    constexpr int K = kHC * N;
    constexpr int NB = K >> 5;
    constexpr int NUM_KS = K >> 6;
    constexpr int NB_LO = LR >> 5;
    constexpr int BM = 64, BN = 128, GROUP_M = 8;
    constexpr int NUM_N = (LR + BN - 1) / BN;
    static_assert((K % 64) == 0 && (LR % 64) == 0, "HC down geometry");

    const int num_m = (T + BM - 1) / BM;
    const int pid = static_cast<int>(blockIdx.x);
    const int num_in_group = GROUP_M * NUM_N;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid - group_id * num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = hc_rfl(tid >> 6);
    const int l = tid & 63;

    const int q = (tid >> 4) & 3;
    const int ql = tid & 15;
    const int tx = ((q & 1) << 3) | (ql & 7);
    const int ty = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off = ty * 4;
    const int b_off0 = tx * 4;
    const int b_off1 = tx * 4 + 64;

    __shared__ alignas(16) uint32_t As[2][16][BM];
    __shared__ alignas(16) uint32_t Bs[2][16][BN];
    __shared__ alignas(16) float As_d[2][2][BM];
    __shared__ alignas(16) float Bs_d[2][2][BN];

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    // CTA-uniform bases in SGPRs + 32-bit per-thread offsets keep VGPRs <= 124 (0 B spill).
    const uint8_t* const xq_tile = X_q + static_cast<size_t>(block_m) * static_cast<size_t>(K);
    const float* const xd_tile = X_d + static_cast<size_t>(block_m) * static_cast<size_t>(NB);
    const int a_row = tid >> 2;             // 0..63
    const int a_col16 = tid & 3;            // 0..3 (64 B = 2 Q8_0 blocks)
    const bool a_valid = (block_m + a_row) < T;
    const uint32_t a_byte_base = static_cast<uint32_t>(a_row) * static_cast<uint32_t>(K) +
                                 static_cast<uint32_t>(a_col16) * 16u;
    const uint32_t ad_idx_base = static_cast<uint32_t>(a_row) * static_cast<uint32_t>(NB) +
                                 static_cast<uint32_t>(a_col16 >> 1);
    const int a_k0 = a_col16 << 2;          // 0, 4, 8, 12
    const int a_rsw = a_row ^ a_k0;         // 0-bank-conflict XOR swizzle (4-aligned!)

    const int b_row_base = hc_rfl(block_n + (g >= 2 ? 64 : 0));
    const int b_rt = hc_rfl(b_row_base >> 6);
    const bool b_valid = (b_row_base < LR);
    const int b_row_lds = (g >= 2 ? 64 : 0) + l;
    const int b_blk = hc_rfl(g & 1);
    const int b_k0 = hc_rfl(b_blk * 8);
    const uint8_t* const w_rt_base = W_soa + static_cast<size_t>(b_rt) * static_cast<size_t>(NB) * kWSoaTileBytes;

    uint4 pb_lo, pb_hi, pa_q;
    uint16_t pb_d = 0u;
    float pa_d = 0.0f;

    auto load_gmem = [&](int ks) {
        if (b_valid) {
            const uint8_t* tp = w_rt_base + static_cast<size_t>(ks * 2 + b_blk) * kWSoaTileBytes;
            pb_d  = *reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(l) * 2u);
            pb_lo = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(l) * 16u);
            pb_hi = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(l) * 16u);
        } else {
            pb_d = 0u;
            pb_lo = make_uint4(0u, 0u, 0u, 0u);
            pb_hi = make_uint4(0u, 0u, 0u, 0u);
        }
        if (a_valid) {
            pa_q = *reinterpret_cast<const uint4*>(xq_tile + a_byte_base + static_cast<uint32_t>(ks) * 64u);
            if ((a_col16 & 1) == 0) {
                pa_d = xd_tile[ad_idx_base + static_cast<uint32_t>(ks) * 2u];
            }
        } else {
            pa_q = make_uint4(0u, 0u, 0u, 0u);
            pa_d = 0.0f;
        }
    };

    auto store_lds = [&](int buf) {
        Bs_d[buf][b_blk][b_row_lds] = __half2float(__ushort_as_half(pb_d));
        Bs[buf][b_k0 + 0][b_row_lds] = pb_lo.x;
        Bs[buf][b_k0 + 1][b_row_lds] = pb_lo.y;
        Bs[buf][b_k0 + 2][b_row_lds] = pb_lo.z;
        Bs[buf][b_k0 + 3][b_row_lds] = pb_lo.w;
        Bs[buf][b_k0 + 4][b_row_lds] = pb_hi.x;
        Bs[buf][b_k0 + 5][b_row_lds] = pb_hi.y;
        Bs[buf][b_k0 + 6][b_row_lds] = pb_hi.z;
        Bs[buf][b_k0 + 7][b_row_lds] = pb_hi.w;
        As[buf][a_k0 + 0][a_rsw] = pa_q.x;
        As[buf][a_k0 + 1][a_rsw] = pa_q.y;
        As[buf][a_k0 + 2][a_rsw] = pa_q.z;
        As[buf][a_k0 + 3][a_rsw] = pa_q.w;
        if ((a_col16 & 1) == 0) {
            As_d[buf][a_col16 >> 1][a_row] = pa_d;
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < NUM_KS; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < NUM_KS) load_gmem(ks + 1);
        hc_sched_barrier();

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int k_base = bk_sub * 8;
            const int a_sw0 = a_off ^ (bk_sub * 8);
            const int a_sw1 = a_off ^ (bk_sub * 8 + 4);
            int32_t ic[4][8];
            auto mac_step = [&](const uint4& av0, const uint4& bv0, const uint4& bv1, bool first) {
                const int32_t a[4] = {
                    static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y),
                    static_cast<int32_t>(av0.z), static_cast<int32_t>(av0.w)
                };
                const int32_t b[8] = {
                    static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y),
                    static_cast<int32_t>(bv0.z), static_cast<int32_t>(bv0.w),
                    static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y),
                    static_cast<int32_t>(bv1.z), static_cast<int32_t>(bv1.w)
                };
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        ic[i][j] = hc_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };

            uint4 a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 0][a_sw0]);
            uint4 b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off0]);
            uint4 b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off1]);
            uint4 a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 1][a_sw0]);
            uint4 b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off0]);
            uint4 b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off1]);
            hc_sched_barrier();
            mac_step(a0_0, b0_0, b1_0, true);
            hc_sched_barrier();

            a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 2][a_sw0]);
            b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off0]);
            b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off1]);
            hc_sched_barrier();
            mac_step(a0_1, b0_1, b1_1, false);
            hc_sched_barrier();

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                const int k1 = k_base + p + 1;
                const int k2 = k_base + p + 2;
                a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k1][a_off ^ (k1 & 12)]);
                b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off1]);
                hc_sched_barrier();
                mac_step(a0_0, b0_0, b1_0, false);
                hc_sched_barrier();

                a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k2][a_off ^ (k2 & 12)]);
                b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off1]);
                hc_sched_barrier();
                mac_step(a0_1, b0_1, b1_1, false);
                hc_sched_barrier();
            }

            a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 7][a_sw1]);
            b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off0]);
            b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off1]);
            hc_sched_barrier();
            mac_step(a0_0, b0_0, b1_0, false);
            hc_sched_barrier();

            const float4 sa0 = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb0 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off0]);
            const float4 sb1 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off1]);
            hc_sched_barrier();
            mac_step(a0_1, b0_1, b1_1, false);
            hc_sched_barrier();

            const float sa[4] = {sa0.x, sa0.y, sa0.z, sa0.w};
            const float sb[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            hc_sched_barrier();
        }

        if (ks + 1 < NUM_KS) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    // Epilogue: SiLU(acc / 4) -> 8-lane DPP/ds_swizzle Q8_0 quant directly into row-major lo_q8!
    // Lanes (ql & 7) in 0..7 share identical `ty` (same 4 tokens) and cover 32 contiguous LR columns.
    const int c0 = block_n + b_off0;
    const int c1 = block_n + b_off1;
    const bool is_blk_lead = ((ql & 7) == 0);
    auto emit4 = [&](int r, int col, float a0, float a1, float a2, float a3) {
        const float v0 = hc_silu(a0 * (1.0f / static_cast<float>(kHC)));
        const float v1 = hc_silu(a1 * (1.0f / static_cast<float>(kHC)));
        const float v2 = hc_silu(a2 * (1.0f / static_cast<float>(kHC)));
        const float v3 = hc_silu(a3 * (1.0f / static_cast<float>(kHC)));
        const float m = hc_max8(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        if (r < T && col < LR) {
            const bool ok = (m > 0.0f) && isfinite(m);
            const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
            const float inv = ok ? (127.0f / m) : 0.0f;
            reinterpret_cast<uint32_t*>(lo_q + static_cast<size_t>(r) * LR)[col >> 2] =
                hc_pack4(v0, v1, v2, v3, inv);
            if (is_blk_lead) {
                lo_d[static_cast<size_t>(r) * NB_LO + (col >> 5)] = d;
            }
            if constexpr (WRITE_LO16) {
                const uint16_t h0 = F16_ACT ? hc_hf_sat(v0) : hc_bf(v0);
                const uint16_t h1 = F16_ACT ? hc_hf_sat(v1) : hc_bf(v1);
                const uint16_t h2 = F16_ACT ? hc_hf_sat(v2) : hc_bf(v2);
                const uint16_t h3 = F16_ACT ? hc_hf_sat(v3) : hc_bf(v3);
                *reinterpret_cast<uint2*>(lo16 + static_cast<size_t>(r) * LR + col) = make_uint2(
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
            }
        }
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        emit4(r, c0, acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        emit4(r, c1, acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

// ============================================================================
// 2B. Companion Small-Grid HC Down + SiLU + lo_q8: BM=64 x BN=64 x BK=64 (3 blk/CU, 0 B spill)
//     Eliminates 60-CU wave-tail quantization on LR=256/320 at medium T (e.g. T=2048..8192).
// ============================================================================
template <int N, int LR, bool WRITE_LO16, bool F16_ACT>
__launch_bounds__(256, 3)
__global__ void gfx906_hc_down_silu_q8_64x64_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ X_d,
    const uint8_t* __restrict__ W_soa,
    uint8_t* __restrict__ lo_q,
    float* __restrict__ lo_d,
    uint16_t* __restrict__ lo16,
    int T) {
    constexpr int K = kHC * N;
    constexpr int NB = K >> 5;
    constexpr int NUM_KS = K >> 6;
    constexpr int NB_LO = LR >> 5;
    constexpr int BM = 64, BN = 64;
    constexpr int NUM_N = LR / BN;
    static_assert((K % 64) == 0 && (LR % 64) == 0, "HC down 64x64 geometry");

    // bn varies fastest so all NUM_N (4 or 5) tiles of the same 64-token row share X_q (576 KiB) hot in L2.
    const int pid = static_cast<int>(blockIdx.x);
    const int bm = pid / NUM_N;
    const int bn = pid - bm * NUM_N;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = hc_rfl(tid >> 6);
    const int l = tid & 63;

    const int q = (tid >> 4) & 3;
    const int ql = tid & 15;
    const int tx = ((q & 1) << 3) | (ql & 7);
    const int ty = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off = ty * 4;
    const int b_off = tx * 4;

    __shared__ alignas(16) uint32_t As[2][16][BM];
    __shared__ alignas(16) uint32_t Bs[2][16][BN];
    __shared__ alignas(16) float As_d[2][2][BM];
    __shared__ alignas(16) float Bs_d[2][2][BN];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const uint8_t* const xq_tile = X_q + static_cast<size_t>(block_m) * static_cast<size_t>(K);
    const float* const xd_tile = X_d + static_cast<size_t>(block_m) * static_cast<size_t>(NB);
    const int rem_t = T - block_m;
    const int b_sub = hc_rfl(g & 1);
    const int b_k0 = hc_rfl(b_sub * 8);
    const uint8_t* const w_rt_base = W_soa + static_cast<size_t>(bn) * static_cast<size_t>(NB) * kWSoaTileBytes;

    uint4 pq0, pq1;
    uint32_t pd_raw = 0u;

    auto load_gmem = [&](int ks) {
        if (g < 2) {
            const int ar = tid >> 1;
            const int ak = tid & 1;
            if (ar < rem_t) {
                const uint8_t* xp = xq_tile + static_cast<uint32_t>(ar) * static_cast<uint32_t>(K) +
                                    static_cast<uint32_t>(ks * 64 + ak * 32);
                pq0    = *reinterpret_cast<const uint4*>(xp);
                pq1    = *reinterpret_cast<const uint4*>(xp + 16u);
                pd_raw = __float_as_uint(xd_tile[static_cast<uint32_t>(ar) * static_cast<uint32_t>(NB) +
                                                 static_cast<uint32_t>(ks * 2 + ak)]);
            } else {
                pq0    = make_uint4(0u, 0u, 0u, 0u);
                pq1    = make_uint4(0u, 0u, 0u, 0u);
                pd_raw = 0u;
            }
        } else {
            const uint8_t* tp = w_rt_base + static_cast<size_t>(ks * 2 + b_sub) * kWSoaTileBytes;
            pd_raw = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(l) * 2u));
            pq0    = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(l) * 16u);
            pq1    = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(l) * 16u);
        }
    };

    auto store_lds = [&](int buf) {
        if (g < 2) {
            const int ar = tid >> 1;
            const int ak = tid & 1;
            const int ak0 = ak * 8;
            const int rsw0 = ar ^ ak0;
            const int rsw1 = ar ^ (ak0 + 4);
            As_d[buf][ak][ar] = __uint_as_float(pd_raw);
            As[buf][ak0 + 0][rsw0] = pq0.x; As[buf][ak0 + 1][rsw0] = pq0.y;
            As[buf][ak0 + 2][rsw0] = pq0.z; As[buf][ak0 + 3][rsw0] = pq0.w;
            As[buf][ak0 + 4][rsw1] = pq1.x; As[buf][ak0 + 5][rsw1] = pq1.y;
            As[buf][ak0 + 6][rsw1] = pq1.z; As[buf][ak0 + 7][rsw1] = pq1.w;
        } else {
            Bs_d[buf][b_sub][l] = __half2float(__ushort_as_half(static_cast<uint16_t>(pd_raw)));
            Bs[buf][b_k0 + 0][l] = pq0.x; Bs[buf][b_k0 + 1][l] = pq0.y;
            Bs[buf][b_k0 + 2][l] = pq0.z; Bs[buf][b_k0 + 3][l] = pq0.w;
            Bs[buf][b_k0 + 4][l] = pq1.x; Bs[buf][b_k0 + 5][l] = pq1.y;
            Bs[buf][b_k0 + 6][l] = pq1.z; Bs[buf][b_k0 + 7][l] = pq1.w;
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < NUM_KS; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < NUM_KS) load_gmem(ks + 1);
        hc_sched_barrier();

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int kb0 = bk_sub * 8;
            const int a_sw0 = a_off ^ (bk_sub * 8);
            const int a_sw1 = a_off ^ (bk_sub * 8 + 4);
            int32_t ic[4][4];
            auto mac4 = [&](const uint4& av, const uint4& bv, bool first) {
                const int32_t a[4] = {static_cast<int32_t>(av.x), static_cast<int32_t>(av.y), static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
                const int32_t b[4] = {static_cast<int32_t>(bv.x), static_cast<int32_t>(bv.y), static_cast<int32_t>(bv.z), static_cast<int32_t>(bv.w)};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ic[i][j] = hc_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };

            uint4 a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 0][a_sw0]);
            uint4 b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 0][b_off]);
            uint4 a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 1][a_sw0]);
            uint4 b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 1][b_off]);
            hc_sched_barrier();
            mac4(a_0, b_0, true);
            hc_sched_barrier();

            a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 2][a_sw0]);
            b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 2][b_off]);
            hc_sched_barrier();
            mac4(a_1, b_1, false);
            hc_sched_barrier();

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                const int k1 = kb0 + p + 1;
                const int k2 = kb0 + p + 2;
                a_1 = *reinterpret_cast<const uint4*>(&As[buf][k1][a_off ^ (k1 & 12)]);
                b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off]);
                hc_sched_barrier();
                mac4(a_0, b_0, false);
                hc_sched_barrier();

                a_0 = *reinterpret_cast<const uint4*>(&As[buf][k2][a_off ^ (k2 & 12)]);
                b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off]);
                hc_sched_barrier();
                mac4(a_1, b_1, false);
                hc_sched_barrier();
            }

            a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 7][a_sw1]);
            b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 7][b_off]);
            hc_sched_barrier();
            mac4(a_0, b_0, false);
            hc_sched_barrier();

            const float4 sa_v = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb_v = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off]);
            hc_sched_barrier();
            mac4(a_1, b_1, false);
            hc_sched_barrier();

            const float sa[4] = {sa_v.x, sa_v.y, sa_v.z, sa_v.w};
            const float sb[4] = {sb_v.x, sb_v.y, sb_v.z, sb_v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            hc_sched_barrier();
        }

        if (ks + 1 < NUM_KS) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    const int col = block_n + b_off;
    const bool is_blk_lead = ((ql & 7) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        const float v0 = hc_silu(acc[i][0] * (1.0f / static_cast<float>(kHC)));
        const float v1 = hc_silu(acc[i][1] * (1.0f / static_cast<float>(kHC)));
        const float v2 = hc_silu(acc[i][2] * (1.0f / static_cast<float>(kHC)));
        const float v3 = hc_silu(acc[i][3] * (1.0f / static_cast<float>(kHC)));
        const float m = hc_max8(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        if (r < T) {
            const bool ok = (m > 0.0f) && isfinite(m);
            const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
            const float inv = ok ? (127.0f / m) : 0.0f;
            reinterpret_cast<uint32_t*>(lo_q + static_cast<size_t>(r) * LR)[col >> 2] =
                hc_pack4(v0, v1, v2, v3, inv);
            if (is_blk_lead) {
                lo_d[static_cast<size_t>(r) * NB_LO + (col >> 5)] = d;
            }
            if constexpr (WRITE_LO16) {
                const uint16_t h0 = F16_ACT ? hc_hf_sat(v0) : hc_bf(v0);
                const uint16_t h1 = F16_ACT ? hc_hf_sat(v1) : hc_bf(v1);
                const uint16_t h2 = F16_ACT ? hc_hf_sat(v2) : hc_bf(v2);
                const uint16_t h3 = F16_ACT ? hc_hf_sat(v3) : hc_bf(v3);
                *reinterpret_cast<uint2*>(lo16 + static_cast<size_t>(r) * LR + col) = make_uint2(
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
            }
        }
    }
}

// ============================================================================
// 3. HC Upmix: Direct UP_INTERLEAVED SoA64 w_up x row-major lo_q8 sdot4 + fused gr_mix_r
//    Tile: BM=64 tokens x BN=128 outputs (= 32 model dims x 4 streams = 2 consecutive UP SoA64 tiles),
//    BK=64 (2 Q8_0 blocks/stage, 4 stages on q4_lite LR=256 / 5 stages on flash_next LR=320).
//    2 blk/CU, 27,648 B LDS, <= 124 VGPR, 0 B spill, 0 weight dequant launches!
// ============================================================================
template <int N, int LR, bool F16_ACT>
__launch_bounds__(256, 2)
__global__ void gfx906_hc_upmix_q8_64x128_kernel(
    const uint8_t* __restrict__ lo_q,
    const float* __restrict__ lo_d,
    const uint8_t* __restrict__ W_up_soa,
    const float* __restrict__ R,
    const float* __restrict__ rs,
    const float* __restrict__ w_norm,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int T) {
    constexpr int K = LR;
    constexpr int NB = K >> 5;
    constexpr int NUM_KS = K >> 6;
    constexpr int BM = 64, BN = 128;
    constexpr int NUM_N = N / 32;  // 64 (q4_lite) or 80 (flash_next)
    static_assert((N % 32) == 0 && (LR % 64) == 0, "HC upmix geometry");

    // bn varies fastest (with coprime rotation per bm: gcd(17, 64)=gcd(17, 80)=1) so:
    //  1) all 32 HBM2 channels are spread evenly across concurrent CTAs (critical for D=8192 = 32 KiB stride),
    //  2) all NUM_N tiles of the same 64-token slice share lo_q8 (18 KiB) hot in L2,
    //  3) W_up_soa (2.23 MiB) stays resident in the 4 MiB L2 (with nontemporal R loads in epilogue).
    const int pid = static_cast<int>(blockIdx.x);
    const int bm = pid / NUM_N;
    const int bn = (pid - bm * NUM_N + bm * 17) % NUM_N;

    const int block_m = bm * BM;
    const int d0 = bn * 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = hc_rfl(tid >> 6);
    const int l = tid & 63;

    const int q = (tid >> 4) & 3;
    const int ql = tid & 15;
    const int tx = ((q & 1) << 3) | (ql & 7);
    const int ty = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off = ty * 4;
    const int b_off0 = tx * 4;
    const int b_off1 = tx * 4 + 64;

    __shared__ alignas(16) uint32_t As[2][16][BM];
    __shared__ alignas(16) uint32_t Bs[2][16][BN];
    __shared__ alignas(16) float As_d[2][2][BM];
    __shared__ alignas(16) float Bs_d[2][2][BN];

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const uint8_t* const lq_tile = lo_q + static_cast<size_t>(block_m) * static_cast<size_t>(K);
    const float* const ld_tile = lo_d + static_cast<size_t>(block_m) * static_cast<size_t>(NB);
    const int a_row = tid >> 2;
    const int a_col16 = tid & 3;
    const bool a_valid = (block_m + a_row) < T;
    const uint32_t a_byte_base = static_cast<uint32_t>(a_row) * static_cast<uint32_t>(K) +
                                 static_cast<uint32_t>(a_col16) * 16u;
    const uint32_t ad_idx_base = static_cast<uint32_t>(a_row) * static_cast<uint32_t>(NB) +
                                 static_cast<uint32_t>(a_col16 >> 1);
    const int a_k0 = a_col16 << 2;
    const int a_rsw = a_row ^ a_k0;

    // UP_INTERLEAVED SoA64: rt = bn * 2 (d0..d0+15) for waves 0..1; rt = bn * 2 + 1 (d0+16..d0+31) for waves 2..3.
    // Within each tile, lane l = (sc << 4) | c16, stored directly without permutation!
    const int b_rt = hc_rfl(bn * 2 + (g >= 2 ? 1 : 0));
    const int b_row_lds = (g >= 2 ? 64 : 0) + l;
    const int b_blk = hc_rfl(g & 1);
    const int b_k0 = hc_rfl(b_blk * 8);
    const uint8_t* const w_rt_base = W_up_soa + static_cast<size_t>(b_rt) * static_cast<size_t>(NB) * kWSoaTileBytes;

    uint4 pb_lo, pb_hi, pa_q;
    uint16_t pb_d = 0u;
    float pa_d = 0.0f;

    auto load_gmem = [&](int ks) {
        const uint8_t* tp = w_rt_base + static_cast<size_t>(ks * 2 + b_blk) * kWSoaTileBytes;
        pb_d  = *reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(l) * 2u);
        pb_lo = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(l) * 16u);
        pb_hi = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(l) * 16u);
        if (a_valid) {
            pa_q = *reinterpret_cast<const uint4*>(lq_tile + a_byte_base + static_cast<uint32_t>(ks) * 64u);
            if ((a_col16 & 1) == 0) pa_d = ld_tile[ad_idx_base + static_cast<uint32_t>(ks) * 2u];
        } else {
            pa_q = make_uint4(0u, 0u, 0u, 0u);
            pa_d = 0.0f;
        }
    };

    auto store_lds = [&](int buf) {
        Bs_d[buf][b_blk][b_row_lds] = __half2float(__ushort_as_half(pb_d));
        Bs[buf][b_k0 + 0][b_row_lds] = pb_lo.x;
        Bs[buf][b_k0 + 1][b_row_lds] = pb_lo.y;
        Bs[buf][b_k0 + 2][b_row_lds] = pb_lo.z;
        Bs[buf][b_k0 + 3][b_row_lds] = pb_lo.w;
        Bs[buf][b_k0 + 4][b_row_lds] = pb_hi.x;
        Bs[buf][b_k0 + 5][b_row_lds] = pb_hi.y;
        Bs[buf][b_k0 + 6][b_row_lds] = pb_hi.z;
        Bs[buf][b_k0 + 7][b_row_lds] = pb_hi.w;
        As[buf][a_k0 + 0][a_rsw] = pa_q.x;
        As[buf][a_k0 + 1][a_rsw] = pa_q.y;
        As[buf][a_k0 + 2][a_rsw] = pa_q.z;
        As[buf][a_k0 + 3][a_rsw] = pa_q.w;
        if ((a_col16 & 1) == 0) As_d[buf][a_col16 >> 1][a_row] = pa_d;
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < NUM_KS; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < NUM_KS) load_gmem(ks + 1);
        hc_sched_barrier();

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int k_base = bk_sub * 8;
            const int a_sw0 = a_off ^ (bk_sub * 8);
            const int a_sw1 = a_off ^ (bk_sub * 8 + 4);
            int32_t ic[4][8];
            auto mac_step = [&](const uint4& av0, const uint4& bv0, const uint4& bv1, bool first) {
                const int32_t a[4] = {
                    static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y),
                    static_cast<int32_t>(av0.z), static_cast<int32_t>(av0.w)
                };
                const int32_t b[8] = {
                    static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y),
                    static_cast<int32_t>(bv0.z), static_cast<int32_t>(bv0.w),
                    static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y),
                    static_cast<int32_t>(bv1.z), static_cast<int32_t>(bv1.w)
                };
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        ic[i][j] = hc_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };

            uint4 a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 0][a_sw0]);
            uint4 b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off0]);
            uint4 b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off1]);
            uint4 a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 1][a_sw0]);
            uint4 b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off0]);
            uint4 b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off1]);
            hc_sched_barrier();
            mac_step(a0_0, b0_0, b1_0, true);
            hc_sched_barrier();

            a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 2][a_sw0]);
            b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off0]);
            b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off1]);
            hc_sched_barrier();
            mac_step(a0_1, b0_1, b1_1, false);
            hc_sched_barrier();

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                const int k1 = k_base + p + 1;
                const int k2 = k_base + p + 2;
                a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k1][a_off ^ (k1 & 12)]);
                b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off1]);
                hc_sched_barrier();
                mac_step(a0_0, b0_0, b1_0, false);
                hc_sched_barrier();

                a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k2][a_off ^ (k2 & 12)]);
                b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off1]);
                hc_sched_barrier();
                mac_step(a0_1, b0_1, b1_1, false);
                hc_sched_barrier();
            }

            a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 7][a_sw1]);
            b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off0]);
            b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off1]);
            hc_sched_barrier();
            mac_step(a0_0, b0_0, b1_0, false);
            hc_sched_barrier();

            const float4 sa0 = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb0 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off0]);
            const float4 sb1 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off1]);
            hc_sched_barrier();
            mac_step(a0_1, b0_1, b1_1, false);
            hc_sched_barrier();

            const float sa[4] = {sa0.x, sa0.y, sa0.z, sa0.w};
            const float sb[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            hc_sched_barrier();
        }

        if (ks + 1 < NUM_KS) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    // Epilogue: thread (ty, tx) owns stream sc = tx >> 2 and 8 contiguous model dims:
    //   d_lo = d0 + (tx & 3) * 4 (+0..3)  and  d_hi = d_lo + 16 (+0..3).
    // All 4 streams for the same (ty, d_lo, d_hi) live at lanes {l, l^4, l^16, l^20} in the same Wave64!
    const int sc = tx >> 2;
    const int d_lo = d0 + (tx & 3) * 4;
    const int d_hi = d_lo + 16;

    const float4 wn_lo = *reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(sc) * N + d_lo);
    const float4 wn_hi = *reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(sc) * N + d_hi);

    const float* const R_tile = R + static_cast<size_t>(block_m) * static_cast<size_t>(kHC * N) +
                                static_cast<size_t>(sc) * N;
    const float* const rs_tile = rs + static_cast<size_t>(block_m) * kHC + sc;

    // Issue all 4 tokens' R + rs loads up front (nontemporal slc=1 on R so 1.07 GB streaming R
    // does not evict 2.23 MiB W_up_soa from L2, and all 4 rows overlap HBM latency!).
    float rsc_a[4];
    float4 rlo_a[4], rhi_a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r_loc = a_off + i;
        if (block_m + r_loc < T) {
            rsc_a[i] = rs_tile[static_cast<size_t>(r_loc) * kHC];
            const float* rp = R_tile + static_cast<size_t>(r_loc) * static_cast<size_t>(kHC * N);
            rlo_a[i] = hc_nt_load_f4(rp + d_lo);
            rhi_a[i] = hc_nt_load_f4(rp + d_hi);
        } else {
            rsc_a[i] = 0.0f;
            rlo_a[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rhi_a[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        const bool valid = (r < T);
        const float rsc = rsc_a[i];
        const float4 r_lo = rlo_a[i];
        const float4 r_hi = rhi_a[i];

        const float s0 = hc_sum_streams4((r_lo.x * rsc * wn_lo.x) * hc_sigm(acc[i][0])) * (1.0f / static_cast<float>(kHC));
        const float s1 = hc_sum_streams4((r_lo.y * rsc * wn_lo.y) * hc_sigm(acc[i][1])) * (1.0f / static_cast<float>(kHC));
        const float s2 = hc_sum_streams4((r_lo.z * rsc * wn_lo.z) * hc_sigm(acc[i][2])) * (1.0f / static_cast<float>(kHC));
        const float s3 = hc_sum_streams4((r_lo.w * rsc * wn_lo.w) * hc_sigm(acc[i][3])) * (1.0f / static_cast<float>(kHC));
        const float s4 = hc_sum_streams4((r_hi.x * rsc * wn_hi.x) * hc_sigm(acc[i][4])) * (1.0f / static_cast<float>(kHC));
        const float s5 = hc_sum_streams4((r_hi.y * rsc * wn_hi.y) * hc_sigm(acc[i][5])) * (1.0f / static_cast<float>(kHC));
        const float s6 = hc_sum_streams4((r_hi.z * rsc * wn_hi.z) * hc_sigm(acc[i][6])) * (1.0f / static_cast<float>(kHC));
        const float s7 = hc_sum_streams4((r_hi.w * rsc * wn_hi.w) * hc_sigm(acc[i][7])) * (1.0f / static_cast<float>(kHC));

        if (valid && sc == 0) {
            const size_t row_off = static_cast<size_t>(r) * N;
            if (mixed != nullptr) {
                *reinterpret_cast<float4*>(mixed + row_off + d_lo) = make_float4(s0, s1, s2, s3);
                *reinterpret_cast<float4*>(mixed + row_off + d_hi) = make_float4(s4, s5, s6, s7);
            }
            if (mixed16 != nullptr) {
                const uint16_t a0 = F16_ACT ? hc_hf_sat(s0) : hc_bf(s0);
                const uint16_t a1 = F16_ACT ? hc_hf_sat(s1) : hc_bf(s1);
                const uint16_t a2 = F16_ACT ? hc_hf_sat(s2) : hc_bf(s2);
                const uint16_t a3 = F16_ACT ? hc_hf_sat(s3) : hc_bf(s3);
                const uint16_t a4 = F16_ACT ? hc_hf_sat(s4) : hc_bf(s4);
                const uint16_t a5 = F16_ACT ? hc_hf_sat(s5) : hc_bf(s5);
                const uint16_t a6 = F16_ACT ? hc_hf_sat(s6) : hc_bf(s6);
                const uint16_t a7 = F16_ACT ? hc_hf_sat(s7) : hc_bf(s7);
                *reinterpret_cast<uint2*>(mixed16 + row_off + d_lo) = make_uint2(
                    static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
                    static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16));
                *reinterpret_cast<uint2*>(mixed16 + row_off + d_hi) = make_uint2(
                    static_cast<uint32_t>(a4) | (static_cast<uint32_t>(a5) << 16),
                    static_cast<uint32_t>(a6) | (static_cast<uint32_t>(a7) << 16));
            }
            if (mixed_h != nullptr) {
                const uint16_t h0 = hc_hf(s0), h1 = hc_hf(s1), h2 = hc_hf(s2), h3 = hc_hf(s3);
                const uint16_t h4 = hc_hf(s4), h5 = hc_hf(s5), h6 = hc_hf(s6), h7 = hc_hf(s7);
                *reinterpret_cast<uint2*>(mixed_h + row_off + d_lo) = make_uint2(
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                *reinterpret_cast<uint2*>(mixed_h + row_off + d_hi) = make_uint2(
                    static_cast<uint32_t>(h4) | (static_cast<uint32_t>(h5) << 16),
                    static_cast<uint32_t>(h6) | (static_cast<uint32_t>(h7) << 16));
            }
        }
    }
}

// ============================================================================
// 3b. Fused HC Up + Mix (sdot4 64x64, 3 blk/CU = 12 waves/CU, <= 84 VGPR, 0 B spill)
//     1 UP_INTERLEAVED SoA64 tile per CTA (16 model dims x 4 streams = 64 cols).
// ============================================================================
template <int N, int LR, bool F16_ACT>
__launch_bounds__(256, 3)
__global__ void gfx906_hc_upmix_q8_64x64_kernel(
    const uint8_t* __restrict__ lo_q,
    const float* __restrict__ lo_d,
    const uint8_t* __restrict__ W_up_soa,
    const float* __restrict__ R,
    const float* __restrict__ rs,
    const float* __restrict__ w_norm,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int T) {
    constexpr int K = LR;
    constexpr int NB = K >> 5;
    constexpr int NUM_KS = K >> 6;
    constexpr int BM = 64, BN = 64;
    constexpr int NUM_N = N / 16;  // 128 (q4_lite) or 160 (flash_next)
    static_assert((N % 16) == 0 && (LR % 64) == 0, "HC upmix 64x64 geometry");

    const int pid = static_cast<int>(blockIdx.x);
    const int bm = pid / NUM_N;
    const int bn = (pid - bm * NUM_N + bm * 17) % NUM_N;

    const int block_m = bm * BM;
    const int d0 = bn * 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = hc_rfl(tid >> 6);
    const int l = tid & 63;

    const int q = (tid >> 4) & 3;
    const int ql = tid & 15;
    const int tx = ((q & 1) << 3) | (ql & 7);
    const int ty = (g << 2) | ((q >> 1) << 1) | (ql >> 3);
    const int a_off = ty * 4;
    const int b_off = tx * 4;

    __shared__ alignas(16) uint32_t As[2][16][BM];
    __shared__ alignas(16) uint32_t Bs[2][16][BN];
    __shared__ alignas(16) float As_d[2][2][BM];
    __shared__ alignas(16) float Bs_d[2][2][BN];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const uint8_t* const lq_tile = lo_q + static_cast<size_t>(block_m) * static_cast<size_t>(K);
    const float* const ld_tile = lo_d + static_cast<size_t>(block_m) * static_cast<size_t>(NB);
    const int rem_t = T - block_m;
    const int b_sub = hc_rfl(g & 1);
    const int b_k0 = hc_rfl(b_sub * 8);
    const uint8_t* const w_rt_base = W_up_soa + static_cast<size_t>(bn) * static_cast<size_t>(NB) * kWSoaTileBytes;

    uint4 pq0, pq1;
    uint32_t pd_raw = 0u;

    auto load_gmem = [&](int ks) {
        if (g < 2) {
            const int ar = tid >> 1;
            const int ak = tid & 1;
            if (ar < rem_t) {
                const uint8_t* lp = lq_tile + static_cast<uint32_t>(ar) * static_cast<uint32_t>(K) +
                                    static_cast<uint32_t>(ks * 64 + ak * 32);
                pq0    = *reinterpret_cast<const uint4*>(lp);
                pq1    = *reinterpret_cast<const uint4*>(lp + 16u);
                pd_raw = __float_as_uint(ld_tile[static_cast<uint32_t>(ar) * static_cast<uint32_t>(NB) +
                                                 static_cast<uint32_t>(ks * 2 + ak)]);
            } else {
                pq0    = make_uint4(0u, 0u, 0u, 0u);
                pq1    = make_uint4(0u, 0u, 0u, 0u);
                pd_raw = 0u;
            }
        } else {
            const uint8_t* tp = w_rt_base + static_cast<size_t>(ks * 2 + b_sub) * kWSoaTileBytes;
            pd_raw = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(l) * 2u));
            pq0    = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(l) * 16u);
            pq1    = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(l) * 16u);
        }
    };

    auto store_lds = [&](int buf) {
        if (g < 2) {
            const int ar = tid >> 1;
            const int ak = tid & 1;
            const int ak0 = ak * 8;
            const int rsw0 = ar ^ ak0;
            const int rsw1 = ar ^ (ak0 + 4);
            As_d[buf][ak][ar] = __uint_as_float(pd_raw);
            As[buf][ak0 + 0][rsw0] = pq0.x; As[buf][ak0 + 1][rsw0] = pq0.y;
            As[buf][ak0 + 2][rsw0] = pq0.z; As[buf][ak0 + 3][rsw0] = pq0.w;
            As[buf][ak0 + 4][rsw1] = pq1.x; As[buf][ak0 + 5][rsw1] = pq1.y;
            As[buf][ak0 + 6][rsw1] = pq1.z; As[buf][ak0 + 7][rsw1] = pq1.w;
        } else {
            Bs_d[buf][b_sub][l] = __half2float(__ushort_as_half(static_cast<uint16_t>(pd_raw)));
            Bs[buf][b_k0 + 0][l] = pq0.x; Bs[buf][b_k0 + 1][l] = pq0.y;
            Bs[buf][b_k0 + 2][l] = pq0.z; Bs[buf][b_k0 + 3][l] = pq0.w;
            Bs[buf][b_k0 + 4][l] = pq1.x; Bs[buf][b_k0 + 5][l] = pq1.y;
            Bs[buf][b_k0 + 6][l] = pq1.z; Bs[buf][b_k0 + 7][l] = pq1.w;
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < NUM_KS; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < NUM_KS) load_gmem(ks + 1);
        hc_sched_barrier();

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int kb0 = bk_sub * 8;
            const int a_sw0 = a_off ^ (bk_sub * 8);
            const int a_sw1 = a_off ^ (bk_sub * 8 + 4);
            int32_t ic[4][4];
            auto mac4 = [&](const uint4& av, const uint4& bv, bool first) {
                const int32_t a[4] = {static_cast<int32_t>(av.x), static_cast<int32_t>(av.y), static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
                const int32_t b[4] = {static_cast<int32_t>(bv.x), static_cast<int32_t>(bv.y), static_cast<int32_t>(bv.z), static_cast<int32_t>(bv.w)};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ic[i][j] = hc_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };

            uint4 a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 0][a_sw0]);
            uint4 b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 0][b_off]);
            uint4 a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 1][a_sw0]);
            uint4 b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 1][b_off]);
            hc_sched_barrier();
            mac4(a_0, b_0, true);
            hc_sched_barrier();

            a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 2][a_sw0]);
            b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 2][b_off]);
            hc_sched_barrier();
            mac4(a_1, b_1, false);
            hc_sched_barrier();

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                const int k1 = kb0 + p + 1;
                const int k2 = kb0 + p + 2;
                a_1 = *reinterpret_cast<const uint4*>(&As[buf][k1][a_off ^ (k1 & 12)]);
                b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k1][b_off]);
                hc_sched_barrier();
                mac4(a_0, b_0, false);
                hc_sched_barrier();

                a_0 = *reinterpret_cast<const uint4*>(&As[buf][k2][a_off ^ (k2 & 12)]);
                b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k2][b_off]);
                hc_sched_barrier();
                mac4(a_1, b_1, false);
                hc_sched_barrier();
            }

            a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 7][a_sw1]);
            b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 7][b_off]);
            hc_sched_barrier();
            mac4(a_0, b_0, false);
            hc_sched_barrier();

            const float4 sa_v = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb_v = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off]);
            hc_sched_barrier();
            mac4(a_1, b_1, false);
            hc_sched_barrier();

            const float sa[4] = {sa_v.x, sa_v.y, sa_v.z, sa_v.w};
            const float sb[4] = {sb_v.x, sb_v.y, sb_v.z, sb_v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            hc_sched_barrier();
        }

        if (ks + 1 < NUM_KS) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    const int sc = tx >> 2;
    const int d_lo = d0 + (tx & 3) * 4;
    const float4 wn_lo = *reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(sc) * N + d_lo);
    const float* const R_tile = R + static_cast<size_t>(block_m) * static_cast<size_t>(kHC * N) +
                                static_cast<size_t>(sc) * N;
    const float* const rs_tile = rs + static_cast<size_t>(block_m) * kHC + sc;

    float rsc_a[4];
    float4 rlo_a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r_loc = a_off + i;
        if (block_m + r_loc < T) {
            rsc_a[i] = rs_tile[static_cast<size_t>(r_loc) * kHC];
            const float* rp = R_tile + static_cast<size_t>(r_loc) * static_cast<size_t>(kHC * N);
            rlo_a[i] = hc_nt_load_f4(rp + d_lo);
        } else {
            rsc_a[i] = 0.0f;
            rlo_a[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        const bool valid = (r < T);
        const float rsc = rsc_a[i];
        const float4 r_lo = rlo_a[i];

        const float s0 = hc_sum_streams4((r_lo.x * rsc * wn_lo.x) * hc_sigm(acc[i][0])) * (1.0f / static_cast<float>(kHC));
        const float s1 = hc_sum_streams4((r_lo.y * rsc * wn_lo.y) * hc_sigm(acc[i][1])) * (1.0f / static_cast<float>(kHC));
        const float s2 = hc_sum_streams4((r_lo.z * rsc * wn_lo.z) * hc_sigm(acc[i][2])) * (1.0f / static_cast<float>(kHC));
        const float s3 = hc_sum_streams4((r_lo.w * rsc * wn_lo.w) * hc_sigm(acc[i][3])) * (1.0f / static_cast<float>(kHC));

        if (valid && sc == 0) {
            const size_t row_off = static_cast<size_t>(r) * N;
            if (mixed != nullptr) {
                *reinterpret_cast<float4*>(mixed + row_off + d_lo) = make_float4(s0, s1, s2, s3);
            }
            if (mixed16 != nullptr) {
                const uint16_t a0 = F16_ACT ? hc_hf_sat(s0) : hc_bf(s0);
                const uint16_t a1 = F16_ACT ? hc_hf_sat(s1) : hc_bf(s1);
                const uint16_t a2 = F16_ACT ? hc_hf_sat(s2) : hc_bf(s2);
                const uint16_t a3 = F16_ACT ? hc_hf_sat(s3) : hc_bf(s3);
                *reinterpret_cast<uint2*>(mixed16 + row_off + d_lo) = make_uint2(
                    static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
                    static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16));
            }
            if (mixed_h != nullptr) {
                const uint16_t h0 = hc_hf(s0), h1 = hc_hf(s1), h2 = hc_hf(s2), h3 = hc_hf(s3);
                *reinterpret_cast<uint2*>(mixed_h + row_off + d_lo) = make_uint2(
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
            }
        }
    }
}

// ============================================================================
// 4. Fallback 16-bit -> row-major Q8_0 quantizer (for lo16 -> lo_q8 when down fell back)
//    128 threads/CTA, 16 blocks/CTA (1 row = LR/32 blocks), 0 LDS, 0 barriers, 0 B spill.
// ============================================================================
template <int LR, bool F16_ACT>
__launch_bounds__(128, 4)
__global__ void gfx906_hc_quant_16_to_q8_row_kernel(
    const uint16_t* __restrict__ src16,
    uint8_t* __restrict__ dst_q,
    float* __restrict__ dst_d,
    int T) {
    constexpr int NB = LR >> 5;
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_idx = static_cast<int>(blockIdx.x) * 16 + (tid >> 3);  // 16 Q8_0 blocks/CTA
    const int sub = tid & 7;
    const int tot_blk = T * NB;
    const bool valid = (blk_idx < tot_blk);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float m = 0.0f;
    if (valid) {
        const uint2 raw = reinterpret_cast<const uint2*>(src16 + static_cast<size_t>(blk_idx) * 32u)[sub];
        if constexpr (F16_ACT) {
            const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            v0 = __low2float(h0);  v1 = __high2float(h0);
            v2 = __low2float(h1);  v3 = __high2float(h1);
        } else {
            v0 = __uint_as_float(raw.x << 16);
            v1 = __uint_as_float(raw.x & 0xffff0000u);
            v2 = __uint_as_float(raw.y << 16);
            v3 = __uint_as_float(raw.y & 0xffff0000u);
        }
        m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    m = hc_max8(m);
    if (valid) {
        const bool ok = (m > 0.0f) && isfinite(m);
        const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = ok ? (127.0f / m) : 0.0f;
        reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(blk_idx) * 32u)[sub] =
            hc_pack4(v0, v1, v2, v3, inv);
        if (sub == 0) dst_d[blk_idx] = d;
    }
}

// ============================================================================
// 5. Feature gate & host launchers
// ============================================================================
inline bool hc_pf_i8_enabled() {
    static const bool on = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && be[0] == '1') return false;
        if (std::getenv("STRATA_F16_RANGE") != nullptr) return false;
        if (std::getenv("STRATA_DBG_NAN") != nullptr) return false;
        if (const char* soa = std::getenv("STRATA_HC_Q8_SOA64"); soa != nullptr && soa[0] == '0') return false;
        if (const char* e = std::getenv("STRATA_GFX906_HC_PF_I8"); e != nullptr && e[0] != '\0') {
            return e[0] != '0';
        }
        return true;
    }();
    return on;
}

inline int64_t hc_pf_i8_min_t() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_GFX906_HC_PF_I8_MIN_T");
        return e != nullptr && e[0] != '\0' ? static_cast<int64_t>(std::atoll(e)) : static_cast<int64_t>(256);
    }();
    return v;
}

template <int N>
inline bool launch_hc_norm_rs_inj_q8(
    const float* R, const float* w_norm, const uint16_t* w_inj, float eps,
    float* rs, float* inj, void* xq_buf, int64_t T, hipStream_t stream) {
    if (T <= 0 || !R || !w_norm || !w_inj || !rs || !inj || !xq_buf) return false;
    if ((((uintptr_t) R | (uintptr_t) w_norm | (uintptr_t) xq_buf) & 15u) != 0 ||
        (((uintptr_t) w_inj) & 7u) != 0) return false;
    const RowQ8Buf xb = split_row_q8(xq_buf, T, static_cast<int64_t>(kHC) * N);
    hipLaunchKernelGGL((gfx906_hc_write_norm_rs_inj_q8_kernel<N, false>),
                       dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       const_cast<float*>(R), nullptr, nullptr, 0,
                       w_norm, w_inj, eps, rs, inj, xb.qs, xb.d);
    return true;
}

template <int N>
inline bool launch_hc_write_norm_rs_inj_q8(
    float* R, const float* bo, const float* inj_cur, int64_t inj_ld,
    const float* w_norm_next, const uint16_t* w_inj_next, float eps,
    float* rs, float* inj_next, void* xq_buf, int64_t T, hipStream_t stream) {
    if (T <= 0 || !R || !bo || !inj_cur || !w_norm_next || !w_inj_next || !rs || !inj_next || !xq_buf ||
        inj_cur == inj_next) return false;
    if ((((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next | (uintptr_t) xq_buf) & 15u) != 0 ||
        (((uintptr_t) w_inj_next) & 7u) != 0) return false;
    const RowQ8Buf xb = split_row_q8(xq_buf, T, static_cast<int64_t>(kHC) * N);
    hipLaunchKernelGGL((gfx906_hc_write_norm_rs_inj_q8_kernel<N, true>),
                       dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                       R, bo, inj_cur, inj_ld, w_norm_next, w_inj_next, eps, rs, inj_next, xb.qs, xb.d);
    return true;
}

// tile_mode: 0 = auto, 1 = force 64x128, 2 = force 64x64
template <int N, int LR>
inline bool launch_hc_down_silu_q8(
    const void* xq_buf, const void* w_down_soa64, void* loq_buf,
    uint16_t* lo16_opt, bool f16_act, int64_t T, hipStream_t stream, int tile_mode = 0) {
    if (T <= 0 || !xq_buf || !w_down_soa64 || !loq_buf) return false;
    if ((((uintptr_t) xq_buf | (uintptr_t) w_down_soa64 | (uintptr_t) loq_buf) & 15u) != 0) return false;
    if (lo16_opt != nullptr && (((uintptr_t) lo16_opt) & 7u) != 0) return false;

    const RowQ8Buf xb = split_row_q8(const_cast<void*>(xq_buf), T, static_cast<int64_t>(kHC) * N);
    const RowQ8Buf lb = split_row_q8(loq_buf, T, LR);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_down_soa64);

    const int num_m = static_cast<int>((T + 63) >> 6);
    const int grid128 = num_m * ((LR + 127) / 128);
    const int grid64  = num_m * (LR / 64);

    bool use_64 = (tile_mode != 1);  // 64x64 (3 blk/CU = 12 waves/CU, 28.6 TOP/s) beats 64x128 at all T & geometries

    auto dispatch = [&](auto tag_w16, auto tag_f16) {
        constexpr bool W16 = decltype(tag_w16)::value;
        constexpr bool F16 = decltype(tag_f16)::value;
        if (use_64) {
            hipLaunchKernelGGL((gfx906_hc_down_silu_q8_64x64_kernel<N, LR, W16, F16>),
                               dim3(static_cast<unsigned>(grid64)), dim3(256), 0, stream,
                               xb.qs, xb.d, w, lb.qs, lb.d, lo16_opt, static_cast<int>(T));
        } else {
            hipLaunchKernelGGL((gfx906_hc_down_silu_q8_64x128_kernel<N, LR, W16, F16>),
                               dim3(static_cast<unsigned>(grid128)), dim3(256), 0, stream,
                               xb.qs, xb.d, w, lb.qs, lb.d, lo16_opt, static_cast<int>(T));
        }
    };

    if (lo16_opt != nullptr) {
        if (f16_act) dispatch(std::true_type{}, std::true_type{});
        else         dispatch(std::true_type{}, std::false_type{});
    } else {
        dispatch(std::false_type{}, std::true_type{});
    }
    return true;
}

// Lean engine-only launcher (instantiates only winning 64x64 down kernel in kernels.cu.o).
template <int N, int LR>
inline bool launch_hc_down_silu_q8_64x64(
    const void* xq_buf, const void* w_down_soa64, void* loq_buf,
    uint16_t* lo16_opt, bool f16_act, int64_t T, hipStream_t stream) {
    if (T <= 0 || !xq_buf || !w_down_soa64 || !loq_buf) return false;
    if ((((uintptr_t) xq_buf | (uintptr_t) w_down_soa64 | (uintptr_t) loq_buf) & 15u) != 0) return false;
    if (lo16_opt != nullptr && (((uintptr_t) lo16_opt) & 7u) != 0) return false;

    const RowQ8Buf xb = split_row_q8(const_cast<void*>(xq_buf), T, static_cast<int64_t>(kHC) * N);
    const RowQ8Buf lb = split_row_q8(loq_buf, T, LR);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_down_soa64);
    const unsigned grid64 = static_cast<unsigned>(((T + 63) >> 6) * (LR / 64));

    if (lo16_opt != nullptr) {
        if (f16_act) {
            hipLaunchKernelGGL((gfx906_hc_down_silu_q8_64x64_kernel<N, LR, true, true>),
                               dim3(grid64), dim3(256), 0, stream,
                               xb.qs, xb.d, w, lb.qs, lb.d, lo16_opt, static_cast<int>(T));
        } else {
            hipLaunchKernelGGL((gfx906_hc_down_silu_q8_64x64_kernel<N, LR, true, false>),
                               dim3(grid64), dim3(256), 0, stream,
                               xb.qs, xb.d, w, lb.qs, lb.d, lo16_opt, static_cast<int>(T));
        }
    } else {
        hipLaunchKernelGGL((gfx906_hc_down_silu_q8_64x64_kernel<N, LR, false, true>),
                           dim3(grid64), dim3(256), 0, stream,
                           xb.qs, xb.d, w, lb.qs, lb.d, nullptr, static_cast<int>(T));
    }
    return true;
}

// Lean engine-only launcher (instantiates only winning 64x64 upmix kernel in kernels.cu.o).
template <int N, int LR>
inline bool launch_hc_upmix_q8_64x64(
    const void* loq_buf, const void* w_up_soa64,
    const float* R, const float* rs, const float* w_norm,
    float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
    bool f16_act, int64_t T, hipStream_t stream) {
    if (T <= 0 || !loq_buf || !w_up_soa64 || !R || !rs || !w_norm) return false;
    if ((((uintptr_t) loq_buf | (uintptr_t) w_up_soa64 | (uintptr_t) R | (uintptr_t) w_norm) & 15u) != 0) return false;
    if ((mixed != nullptr && (((uintptr_t) mixed) & 15u) != 0) ||
        (mixed16 != nullptr && (((uintptr_t) mixed16) & 7u) != 0) ||
        (mixed_h != nullptr && (((uintptr_t) mixed_h) & 7u) != 0)) return false;

    const RowQ8Buf lb = split_row_q8(const_cast<void*>(loq_buf), T, LR);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_up_soa64);
    const unsigned grid = static_cast<unsigned>(((T + 63) >> 6) * (N / 16));
    if (f16_act) {
        hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x64_kernel<N, LR, true>),
                           dim3(grid), dim3(256), 0, stream,
                           lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
    } else {
        hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x64_kernel<N, LR, false>),
                           dim3(grid), dim3(256), 0, stream,
                           lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
    }
    return true;
}

// tile_mode: 0 = auto (default 64x64), 1 = force 64x128, 2 = force 64x64
template <int N, int LR>
inline bool launch_hc_upmix_q8(
    const void* loq_buf, const void* w_up_soa64,
    const float* R, const float* rs, const float* w_norm,
    float* mixed, uint16_t* mixed16, uint16_t* mixed_h,
    bool f16_act, int64_t T, hipStream_t stream, int tile_mode = 0) {
    if (T <= 0 || !loq_buf || !w_up_soa64 || !R || !rs || !w_norm) return false;
    if ((((uintptr_t) loq_buf | (uintptr_t) w_up_soa64 | (uintptr_t) R | (uintptr_t) w_norm) & 15u) != 0) return false;
    if ((mixed != nullptr && (((uintptr_t) mixed) & 15u) != 0) ||
        (mixed16 != nullptr && (((uintptr_t) mixed16) & 7u) != 0) ||
        (mixed_h != nullptr && (((uintptr_t) mixed_h) & 7u) != 0)) return false;

    const RowQ8Buf lb = split_row_q8(const_cast<void*>(loq_buf), T, LR);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_up_soa64);
    const bool use_64 = (tile_mode != 1);
    if (use_64) {
        const unsigned grid = static_cast<unsigned>(((T + 63) >> 6) * (N / 16));
        if (f16_act) {
            hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x64_kernel<N, LR, true>),
                               dim3(grid), dim3(256), 0, stream,
                               lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
        } else {
            hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x64_kernel<N, LR, false>),
                               dim3(grid), dim3(256), 0, stream,
                               lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
        }
    } else {
        const unsigned grid = static_cast<unsigned>(((T + 63) >> 6) * (N / 32));
        if (f16_act) {
            hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x128_kernel<N, LR, true>),
                               dim3(grid), dim3(256), 0, stream,
                               lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
        } else {
            hipLaunchKernelGGL((gfx906_hc_upmix_q8_64x128_kernel<N, LR, false>),
                               dim3(grid), dim3(256), 0, stream,
                               lb.qs, lb.d, w, R, rs, w_norm, mixed, mixed16, mixed_h, static_cast<int>(T));
        }
    }
    return true;
}

template <int LR>
inline bool launch_hc_quant_lo16_to_q8(
    const uint16_t* lo16, void* loq_buf, bool f16_act, int64_t T, hipStream_t stream) {
    if (T <= 0 || !lo16 || !loq_buf) return false;
    if ((((uintptr_t) lo16) & 7u) != 0 || (((uintptr_t) loq_buf) & 15u) != 0) return false;
    const RowQ8Buf lb = split_row_q8(loq_buf, T, LR);
    const int64_t tot_blk = T * (LR >> 5);
    const unsigned grid = static_cast<unsigned>((tot_blk + 15) / 16);
    if (f16_act) {
        hipLaunchKernelGGL((gfx906_hc_quant_16_to_q8_row_kernel<LR, true>),
                           dim3(grid), dim3(128), 0, stream, lo16, lb.qs, lb.d, static_cast<int>(T));
    } else {
        hipLaunchKernelGGL((gfx906_hc_quant_16_to_q8_row_kernel<LR, false>),
                           dim3(grid), dim3(128), 0, stream, lo16, lb.qs, lb.d, static_cast<int>(T));
    }
    return true;
}

}  // namespace strata::prefill::gfx906_hc_i8

#endif  // defined(__HIPCC__)
