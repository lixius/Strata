// src/prefill/dense_i8.cu - opt-in STRATA_DENSE_I8=1: the dense prompt GEMM as W8A8 int8 on RDNA2.
//
// The product kernel is rdna2_sdot4_128x128_prod from unixyo/rdna2-diffusion-sage-hip (MIT, Copyright (c) unixyo;
// LICENSE.unixyo-int8-gemm next to this file), cut down to the FP16-out, no-bias, no-residual form and given row strides:
// 128 x 128 x 64 tiles, 256 threads, an 8 x 8 int32 register block per thread, v_dot4 (sdot4) on double-buffered LDS,
// the scales applied once per output in the epilogue (per weight row x per token).  Measured 63-80 TOPS on Flash-Next's
// dense shapes, 1.79x the tuned FP16 rocBLAS table, time weighted.
//
// Quantization: the weight row and the token row each get maxabs / 127 (round to nearest, clamp +-127).  The weight
// arrives as the FP16 rows the caller has just dequantized into its scratch; each row's int8 form is written over the
// first K bytes of the same row (row stride 2K bytes), so the path takes no weight memory.

#include "dense_i8.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#if !defined(__gfx906__)
constexpr int kLdsPad = 4;
#endif

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// C[m, n] (FP16, row stride ldc halves) = sa[m] * sb[n] * sum_k A[m, k] B[n, k]; A rows lda16 int4s apart, B rows ldb16.
// kernels.cu's sigm / hf / hf_sat (without its STRATA_F16_RANGE note: the upmix path does not run with the range check)
__device__ __forceinline__ float um_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t um_hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ uint16_t um_hf_sat(float f) { return um_hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }

// MODE 0: C is FP16 (row stride ldc halves).  MODE 1 (STRATA_DENSE_I8_F32O=1): C is float (row stride ldc floats)
// holding the FP16-rounded value widened - what widen_rows_f16 would leave, without the FP16 pass over Y.
// MODE 2 (STRATA_DENSE_I8_UPMIX=1): the hyper-connection up projection; tile column j is stream j % 4 of model dim
// 32 bn + j / 4 (weight row (j % 4) n_embd + 32 bn + j / 4), and the epilogue is gr_mix_r (StrataUpmixArgs); C unused.
template <int BK, int MODE = 0>
#if defined(__gfx906__)
__launch_bounds__(256, 2) __global__
#else
__attribute__((amdgpu_waves_per_eu(6, 8))) __launch_bounds__(256) __global__
#endif
void i8_gemm_f16o(const int8_t* __restrict__ A, int64_t lda16, const int8_t* __restrict__ B, int64_t ldb16,
                  void* __restrict__ Cv, int64_t ldc, const float* __restrict__ scale_a,
                  const float* __restrict__ scale_b, int M, int N, int K, StrataUpmixArgs um = {}) {
    const int ne = (int) um.n_embd;
    constexpr int BM = 128, BN = 128, BK4 = BK / 4, K_CHUNKS = BK / 16;
#if defined(__gfx906__)
    // Zero-padding XOR-swizzled LDS: for BK=64, 2 * 16 * 128 * 4 * 2 = 32,768 B EXACT -> fits 2 blocks/CU!
    // Swizzle col_phys = r ^ ((k & 12) << 1): preserves 16-byte alignment for int4 reads and eliminates all
    // store_lds and ds_read_b128 bank conflicts for both BK=32 and BK=64.
    constexpr int STRIDE_A = BM, STRIDE_B = BN;
#else
    constexpr int STRIDE_A = BM + kLdsPad, STRIDE_B = BN + kLdsPad;
#endif
    constexpr int GROUP_M = 8;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;
    const int block_m = bm * BM, block_n = bn * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ alignas(16) int32_t As[2][BK4][STRIDE_A];
    __shared__ alignas(16) int32_t Bs[2][BK4][STRIDE_B];
    int32_t acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    constexpr int LOADS_PER_THR = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;
    int4 pa[LOADS_PER_THR], pb[LOADS_PER_THR];

    auto load_gmem = [&](int ks) {
        const int k16 = ks * K_CHUNKS + load_kc;
#pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
            const int ga = block_m + r, gb = MODE == 2 ? (r & 3) * ne + (block_n >> 2) + (r >> 2) : block_n + r;
            pa[l] = (ga < M && k16 < K16) ? A4[(int64_t) ga * lda16 + k16] : make_int4(0, 0, 0, 0);
            pb[l] = (gb < N && k16 < K16) ? B4[(int64_t) gb * ldb16 + k16] : make_int4(0, 0, 0, 0);
        }
    };
    auto store_lds = [&](int buf) {
#if defined(__gfx906__)
        const int swz = (load_k4 & 12) << 1;
#endif
#pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
#if defined(__gfx906__)
            const int rs = r ^ swz;
#else
            const int rs = r;
#endif
            As[buf][load_k4 + 0][rs] = pa[l].x;
            As[buf][load_k4 + 1][rs] = pa[l].y;
            As[buf][load_k4 + 2][rs] = pa[l].z;
            As[buf][load_k4 + 3][rs] = pa[l].w;
            Bs[buf][load_k4 + 0][rs] = pb[l].x;
            Bs[buf][load_k4 + 1][rs] = pb[l].y;
            Bs[buf][load_k4 + 2][rs] = pb[l].z;
            Bs[buf][load_k4 + 3][rs] = pb[l].w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;
    load_gmem(0);
    store_lds(0);
    __syncthreads();
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        const int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (int kk = 0; kk < BK4; ++kk) {
#if defined(__gfx906__)
            const int swz = (kk & 12) << 1;
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0 ^ swz]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1 ^ swz]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0 ^ swz]);
            const int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1 ^ swz]);
#else
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
            const int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
#endif
            const int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            const int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = sdot4(a[i], b[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    const int rows[8] = {block_m + a_off0 + 0, block_m + a_off0 + 1, block_m + a_off0 + 2, block_m + a_off0 + 3,
                         block_m + a_off1 + 0, block_m + a_off1 + 1, block_m + a_off1 + 2, block_m + a_off1 + 3};
    const int cols[8] = {block_n + b_off0 + 0, block_n + b_off0 + 1, block_n + b_off0 + 2, block_n + b_off0 + 3,
                         block_n + b_off1 + 0, block_n + b_off1 + 1, block_n + b_off1 + 2, block_n + b_off1 + 3};
    float sb[8];
    if constexpr (MODE == 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) sb[j] = scale_b[(j & 3) * ne + (block_n >> 2) + ((j < 4 ? b_off0 : b_off1) >> 2)];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = rows[i];
            if (t >= M) continue;
            const float sa = scale_a[t];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int d = (block_n >> 2) + ((g == 0 ? b_off0 : b_off1) >> 2);
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {   // gr_mix_r_kernel<true>'s order
                    const float gv = __half2float(__float2half((float) acc[i][g * 4 + c] * (sa * sb[g * 4 + c])));
                    const float x = um.R[(int64_t) t * 4 * ne + c * ne + d] * um.rs[(int64_t) t * 4 + c] * um.w[c * ne + d];
                    s = fmaf(x, um_sigm(gv), s);
                }
                s /= 4.0f;
                const int64_t o = (int64_t) t * ne + d;
                if (um.mixed) um.mixed[o] = s;
                if (um.mixed16) um.mixed16[o] = um_hf_sat(s);
                if (um.mixed_h) um.mixed_h[o] = um_hf(s);
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sb[j] = cols[j] < N ? scale_b[cols[j]] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = rows[i];
        if (r >= M) continue;
        const float sa = scale_a[r];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int c0 = cols[g * 4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int c = c0 + jj;
                if (c >= N) continue;
                const __half h = __float2half((float) acc[i][g * 4 + jj] * (sa * sb[g * 4 + jj]));
                if constexpr (MODE == 1) static_cast<float*>(Cv)[(int64_t) r * ldc + c] = __half2float(h);
                else static_cast<__half*>(Cv)[(int64_t) r * ldc + c] = h;
            }
        }
    }
}

// Narrow-N 128 x 64 tile (MODE 0 = FP16 out, MODE 1 = F32O) for shapes like hc_read (N=320, K=10240):
// 0% column waste on N=320 (5 tiles of 64), 32 accumulator VGPRs (<= 84 VGPRs -> 3 blocks/CU at BK=32 or 2 blocks/CU at BK=64),
// zero-padding XOR-swizzled LDS (12,288 B at BK=32 / 24,576 B at BK=64).
template <int BK, int MODE = 0>
#if defined(__gfx906__)
__launch_bounds__(256, BK == 32 ? 3 : 2) __global__
#else
__launch_bounds__(256) __global__
#endif
void i8_gemm_128x64_f16o(const int8_t* __restrict__ A, int64_t lda16, const int8_t* __restrict__ B, int64_t ldb16,
                         void* __restrict__ Cv, int64_t ldc, const float* __restrict__ scale_a,
                         const float* __restrict__ scale_b, int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK4 = BK / 4, K_CHUNKS = BK / 16;
    constexpr int GROUP_M = 8;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;
    const int block_m = bm * BM, block_n = bn * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ alignas(16) int32_t As[2][BK4][BM];
    __shared__ alignas(16) int32_t Bs[2][BK4][BN];
    int32_t acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    constexpr int LOADS_A = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;
    const bool b_load_ok = load_row_base < BN;
    int4 pa[LOADS_A], pb0;

    auto load_gmem = [&](int ks) {
        const int k16 = ks * K_CHUNKS + load_kc;
#pragma unroll
        for (int l = 0; l < LOADS_A; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
            const int ga = block_m + r;
            pa[l] = (ga < M && k16 < K16) ? A4[(int64_t) ga * lda16 + k16] : make_int4(0, 0, 0, 0);
        }
        if (b_load_ok) {
            const int gb = block_n + load_row_base;
            pb0 = (gb < N && k16 < K16) ? B4[(int64_t) gb * ldb16 + k16] : make_int4(0, 0, 0, 0);
        }
    };
    auto store_lds = [&](int buf) {
        const int swz = (load_k4 & 12) << 1;
#pragma unroll
        for (int l = 0; l < LOADS_A; ++l) {
            const int rs = (load_row_base + l * ROW_STRIDE_LOAD) ^ swz;
            As[buf][load_k4 + 0][rs] = pa[l].x;
            As[buf][load_k4 + 1][rs] = pa[l].y;
            As[buf][load_k4 + 2][rs] = pa[l].z;
            As[buf][load_k4 + 3][rs] = pa[l].w;
        }
        if (b_load_ok) {
            const int rs = load_row_base ^ swz;
            Bs[buf][load_k4 + 0][rs] = pb0.x;
            Bs[buf][load_k4 + 1][rs] = pb0.y;
            Bs[buf][load_k4 + 2][rs] = pb0.z;
            Bs[buf][load_k4 + 3][rs] = pb0.w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;
    load_gmem(0);
    store_lds(0);
    __syncthreads();
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64, b_off = tx * 4;
    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        const int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (int kk = 0; kk < BK4; ++kk) {
            const int swz = (kk & 12) << 1;
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0 ^ swz]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1 ^ swz]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off ^ swz]);
            const int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            const int32_t b[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = sdot4(a[i], b[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    const int rows[8] = {block_m + a_off0 + 0, block_m + a_off0 + 1, block_m + a_off0 + 2, block_m + a_off0 + 3,
                         block_m + a_off1 + 0, block_m + a_off1 + 1, block_m + a_off1 + 2, block_m + a_off1 + 3};
    const int c0 = block_n + b_off;
    float sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sb[j] = (c0 + j < N) ? scale_b[c0 + j] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = rows[i];
        if (r >= M) continue;
        const float sa = scale_a[r];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int c = c0 + jj;
            if (c >= N) continue;
            const __half h = __float2half((float) acc[i][jj] * (sa * sb[jj]));
            if constexpr (MODE == 1) static_cast<float*>(Cv)[(int64_t) r * ldc + c] = __half2float(h);
            else static_cast<__half*>(Cv)[(int64_t) r * ldc + c] = h;
        }
    }
}

__device__ __forceinline__ float block_max256(float m, float* red) {
    const int tid = threadIdx.x;
    red[tid] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    return red[0];
}

__device__ __forceinline__ int32_t pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return (uint32_t) (x & 0xff);
    };
    return (int32_t) (q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24));
}

// one block per row: src FP16 (stride lds halves) -> dst int8 (stride ldd bytes) + scale; dst may be the row itself
// (the row is staged in LDS before any byte is written).  ROT (STRATA_DENSE_I8_ROT=1): each 128-value block of the row
// is rotated by the normalized Walsh-Hadamard matrix H128 first; applied to both operands it leaves X . W^T unchanged
// (H H^T = I) and spreads a channel outlier over its block, so the per-row scale is no longer set by one value.
__device__ __forceinline__ float block_sum256(float v, float* red) {
    const int tid = threadIdx.x;
    __syncthreads();   // red may still be read by the previous reduction's callers
    red[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    return red[0];
}

// hb (ROT): the Hadamard block, a power of two in 128..512 dividing K.  clip (STRATA_DENSE_I8_CLIP=1): the row's scale is
// the one of c * maxabs, c in {1, .95, ..., .7}, with the least squared rounding+clamping error over the row.
template <bool ROT>
__global__ __launch_bounds__(256) void quant_rows_f16_i8(const __half* src, int64_t lds, int8_t* dst, int64_t ldd,
                                                         float* scale, int K, int hb, int clip) {
    extern __shared__ float row_sh[];
    __shared__ float red[256];
    const int64_t r = blockIdx.x;
    const __half* s = src + r * lds;
    float m = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        const float v = __half2float(s[i]);
        row_sh[i] = v;
        if (!ROT) m = fmaxf(m, fabsf(v));
    }
    if (ROT) {
        __syncthreads();
        const int pairs = K >> 1, half_b = hb >> 1;   // K % hb == 0: K / hb blocks of hb / 2 butterflies per stage
        for (int h = 1; h < hb; h <<= 1) {
            for (int i = threadIdx.x; i < pairs; i += 256) {
                const int base = (i / half_b) * hb, j = i % half_b;
                const int idx = base + (j / h) * 2 * h + (j % h);
                const float a = row_sh[idx], b = row_sh[idx + h];
                row_sh[idx] = a + b;
                row_sh[idx + h] = a - b;
            }
            __syncthreads();
        }
        const float nrm = rsqrtf((float) hb);
        for (int i = threadIdx.x; i < K; i += 256) {
            const float v = row_sh[i] * nrm;
            row_sh[i] = v;
            m = fmaxf(m, fabsf(v));
        }
    }
    m = block_max256(m, red);   // its barriers also order every read of the row before the writes below
    if (clip && m > 0.0f) {
        float best_e = 0.0f, best_c = 1.0f;
        for (int k = 0; k < 7; ++k) {
            const float c = 1.0f - 0.05f * (float) k, sc = c * m / 127.0f, iv = 127.0f / (c * m);
            float e = 0.0f;
            for (int i = threadIdx.x; i < K; i += 256) {
                const float v = row_sh[i];
                float q = rintf(v * iv);
                q = fminf(127.0f, fmaxf(-127.0f, q));
                const float d = v - q * sc;
                e += d * d;
            }
            e = block_sum256(e, red);
            if (k == 0 || e < best_e) { best_e = e; best_c = c; }
        }
        m *= best_c;
        __syncthreads();
    }
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    if (threadIdx.x == 0) scale[r] = m / 127.0f;
    int32_t* d = reinterpret_cast<int32_t*>(dst + r * ldd);
    for (int i = threadIdx.x * 4; i < K; i += 1024)
        d[i >> 2] = pack4(row_sh[i], row_sh[i + 1], row_sh[i + 2], row_sh[i + 3], inv);
}

bool grow(void** p, int64_t& have, int64_t want, hipStream_t st) {
    if (have >= want) return true;
    if (*p) {
        (void) hipStreamSynchronize(st);   // an earlier product on this stream may still read it
        (void) hipFree(*p);
        *p = nullptr;
        have = 0;
    }
    if (hipMalloc(p, (size_t) want) != hipSuccess) {
        (void) hipGetLastError();
        *p = nullptr;
        return false;
    }
    have = want;
    return true;
}

// STRATA_DENSE_I8_QV2=1: the ROT quantization with one wave per row (8 rows a block), the Hadamard block in registers
// (log2(HB/32) in-lane stages + 5 __shfl_xor stages, the same adds in the same order as quant_rows_f16_i8) and wave
// reductions: no LDS and no block barrier.  Same int8 rows and scales bit for bit (notes/bench/e947j/qv2.hip, 4b).
__device__ __forceinline__ float qv2_shfl_xor(float v, int m) {
#if defined(__gfx906__)
    int b = __float_as_int(v);
    if (m == 1)       b = __builtin_amdgcn_mov_dpp(b, 0xb1, 0xf, 0xf, false);
    else if (m == 2)  b = __builtin_amdgcn_mov_dpp(b, 0x4e, 0xf, 0xf, false);
    else if (m == 4)  b = __builtin_amdgcn_ds_swizzle(b, 0x101f);
    else if (m == 8)  b = __builtin_amdgcn_ds_swizzle(b, 0x201f);
    else if (m == 16) b = __builtin_amdgcn_ds_swizzle(b, 0x401f);
    else              return __shfl_xor(v, m, 32);
    return __int_as_float(b);
#else
    return __shfl_xor(v, m, 32);
#endif
}
template <int HB>
__device__ __forceinline__ void rot_block(const __half* s, int b, int lane, float (&v)[HB / 32]) {
    constexpr int E = HB / 32;
    const __half* p = s + (int64_t) b * HB + lane * E;
    if constexpr (E == 16) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(p), u1 = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w[j]);
            v[2 * j] = __low2float(h2);
            v[2 * j + 1] = __high2float(h2);
        }
    } else if constexpr (E == 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w[j]);
            v[2 * j] = __low2float(h2);
            v[2 * j + 1] = __high2float(h2);
        }
    } else if constexpr (E == 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w[j]);
            v[2 * j] = __low2float(h2);
            v[2 * j + 1] = __high2float(h2);
        }
    } else {
        static_assert(E == 2, "HB is 64, 128, 256 or 512");
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p);
        const __half2 h2 = *reinterpret_cast<const __half2*>(&w0);
        v[0] = __low2float(h2);
        v[1] = __high2float(h2);
    }
#pragma unroll
    for (int h = 1; h < E; h <<= 1)
#pragma unroll
        for (int j = 0; j < E; ++j)
            if (!(j & h)) {
                const float a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float p2 = qv2_shfl_xor(v[j], m);
            v[j] = up ? (p2 - v[j]) : (v[j] + p2);
        }
    }
    const float nrm = rsqrtf((float) HB);
#pragma unroll
    for (int j = 0; j < E; ++j) v[j] *= nrm;
}
__device__ __forceinline__ float qv2_wave_max(float x) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) x = fmaxf(x, qv2_shfl_xor(x, m));
    return x;
}
__device__ __forceinline__ float qv2_wave_sum(float x) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) x += qv2_shfl_xor(x, m);
    return x;
}
template <int HB, bool CLIP>
__global__ __launch_bounds__(256) void quant_rows_v2(const __half* src, int64_t lds, int8_t* dst, int64_t ldd, float* scale, int K, int rows) {
    constexpr int E = HB / 32;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const __half* s = src + r * lds;
    const int nb = K / HB;
    float v[E];
    float m = 0.0f;
    for (int b = 0; b < nb; ++b) {
        rot_block<HB>(s, b, lane, v);
#pragma unroll
        for (int j = 0; j < E; ++j) m = fmaxf(m, fabsf(v[j]));
    }
    m = qv2_wave_max(m);
    if (CLIP && m > 0.0f) {
        float e[7] = {0, 0, 0, 0, 0, 0, 0};
        float sc[7], iv[7];
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            const float c = 1.0f - 0.05f * (float) k;
            sc[k] = c * m / 127.0f;
            iv[k] = 127.0f / (c * m);
        }
        for (int b = 0; b < nb; ++b) {
            rot_block<HB>(s, b, lane, v);
#pragma unroll
            for (int k = 0; k < 7; ++k)
#pragma unroll
                for (int j = 0; j < E; ++j) {
                    float q = rintf(v[j] * iv[k]);
                    q = fminf(127.0f, fmaxf(-127.0f, q));
                    const float d = v[j] - q * sc[k];
                    e[k] += d * d;
                }
        }
        float best_e = 0.0f, best_c = 1.0f;
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            const float ek = qv2_wave_sum(e[k]);
            if (k == 0 || ek < best_e) { best_e = ek; best_c = 1.0f - 0.05f * (float) k; }
        }
        m *= best_c;
    }
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    if (lane == 0) scale[r] = m / 127.0f;
    int8_t* d = dst + r * ldd;
    for (int b = 0; b < nb; ++b) {
        rot_block<HB>(s, b, lane, v);
        int8_t* o = d + (int64_t) b * HB + lane * E;
        if constexpr (E == 2) {
            auto q1 = [inv](float x) -> uint32_t {
                int qi = __float2int_rn(x * inv);
                qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                return (uint32_t) (qi & 0xff);
            };
            *reinterpret_cast<uint16_t*>(o) = (uint16_t) (q1(v[0]) | (q1(v[1]) << 8));
        } else {
            int32_t q[E / 4];
#pragma unroll
            for (int j = 0; j < E / 4; ++j) q[j] = pack4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3], inv);
            if constexpr (E == 16) *reinterpret_cast<int4*>(o) = make_int4(q[0], q[1], q[2], q[3]);
            else if constexpr (E == 8) *reinterpret_cast<int2*>(o) = make_int2(q[0], q[1]);
            else *reinterpret_cast<int32_t*>(o) = q[0];
        }
    }
}

// Single-pass register-cached variant for K=320, HB=64 (hc_up: 5 blocks x 2 floats/lane = 10 VGPRs -> 1 HBM read & 1 Hadamard!).
template <bool CLIP>
__global__ __launch_bounds__(256) void quant_rows_v2_k320(const __half* src, int64_t lds, int8_t* dst, int64_t ldd,
                                                          float* scale, int rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const __half* s = src + r * lds;
    float v[5][2];
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        rot_block<64>(s, b, lane, v[b]);
        m = fmaxf(m, fmaxf(fabsf(v[b][0]), fabsf(v[b][1])));
    }
    m = qv2_wave_max(m);
    if (CLIP && m > 0.0f) {
        float best_e = 0.0f, best_c = 1.0f;
#pragma unroll
        for (int k = 0; k < 7; ++k) {
            const float c = 1.0f - 0.05f * (float) k, sc = c * m / 127.0f, iv = 127.0f / (c * m);
            float ek = 0.0f;
#pragma unroll
            for (int b = 0; b < 5; ++b) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float q = fminf(127.0f, fmaxf(-127.0f, rintf(v[b][j] * iv)));
                    const float df = v[b][j] - q * sc;
                    ek += df * df;
                }
            }
            ek = qv2_wave_sum(ek);
            if (k == 0 || ek < best_e) { best_e = ek; best_c = c; }
        }
        m *= best_c;
    }
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    if (lane == 0) scale[r] = m / 127.0f;
    int8_t* d = dst + r * ldd;
    auto q1 = [inv](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv);
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        return (uint32_t) (qi & 0xff);
    };
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        int8_t* o = d + (int64_t) b * 64 + lane * 2;
        *reinterpret_cast<uint16_t*>(o) = (uint16_t) (q1(v[b][0]) | (q1(v[b][1]) << 8));
    }
}

// Single-pass per-block Hadamard MXINT8 quantization (HB = 64 or 128):
// Reads HBM ONCE and runs rot_block<HB> ONCE per block (50% less HBM traffic & Hadamard compute than 2-pass per-row),
// giving each 64- or 128-element block its own scale[b * scale_stride + r] so multi-head projections (e.g. ssm_out K=6144)
// never crush quieter heads under one loud head's row-wide max.
template <int HB>
__global__ __launch_bounds__(256) void quant_rows_v2_blk(const __half* __restrict__ src, int64_t lds,
                                                         int8_t* __restrict__ dst, int64_t ldd,
                                                         float* __restrict__ scale, int64_t scale_stride,
                                                         int K, int rows) {
    static_assert(HB == 64 || HB == 128, "MXINT8 block size is 64 or 128");
    constexpr int E = HB / 32;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const __half* s = src + r * lds;
    int8_t* d = dst + r * ldd;
    const int nb = K / HB;
    for (int b = 0; b < nb; ++b) {
        float v[E];
        rot_block<HB>(s, b, lane, v);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < E; ++j) m = fmaxf(m, fabsf(v[j]));
        m = qv2_wave_max(m);
        const float inv = m > 0.0f ? (127.0f / m) : 0.0f;
        if (lane == 0) scale[(int64_t) b * scale_stride + r] = m * (1.0f / 127.0f);
        int8_t* o = d + (int64_t) b * HB + lane * E;
        if constexpr (E == 2) {
            auto q1 = [inv](float x) -> uint32_t {
                int qi = __float2int_rn(x * inv);
                qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                return (uint32_t) (qi & 0xff);
            };
            *reinterpret_cast<uint16_t*>(o) = (uint16_t) (q1(v[0]) | (q1(v[1]) << 8));
        } else {
            *reinterpret_cast<int32_t*>(o) = pack4(v[0], v[1], v[2], v[3], inv);
        }
    }
}

// Block-scaled 128 x 64 x 64 W8A8 GEMM for MXINT8 (HB_BLK = 64 or 128, MODE 0 = FP16 out, MODE 1 = F32O).
// Uses 24,576 B XOR-swizzled LDS (2 blocks/CU on gfx906) and 32 FP32 + 32 int32 accumulator VGPRs (~100 total VGPRs ->
// GUARANTEED 0 VGPR spills, 0 extra LDS reads, and for HB_BLK=128 flushes int32->FP32 only once every 128 columns!).
template <int HB_BLK, int MODE = 0>
#if defined(__gfx906__)
__launch_bounds__(256, 2) __global__
#else
__launch_bounds__(256) __global__
#endif
void i8_gemm_blk_f16o(const int8_t* __restrict__ A, int64_t lda16, const int8_t* __restrict__ B, int64_t ldb16,
                      void* __restrict__ Cv, int64_t ldc, const float* __restrict__ scale_a, int64_t scale_a_stride,
                      const float* __restrict__ scale_b, int64_t scale_b_stride, int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK = 64, BK4 = 16, K_CHUNKS = 4;
#if defined(__gfx906__)
    constexpr int STRIDE_A = BM, STRIDE_B = BN;
#else
    constexpr int STRIDE_A = BM + kLdsPad, STRIDE_B = BN + kLdsPad;
#endif
    constexpr int GROUP_M = 8;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;
    const int block_m = bm * BM, block_n = bn * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int K16 = K >> 4;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ alignas(16) int32_t As[2][BK4][STRIDE_A];
    __shared__ alignas(16) int32_t Bs[2][BK4][STRIDE_B];
    float acc_f[8][4];
    int32_t sub[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_f[i][j] = 0.0f;
            sub[i][j] = 0;
        }

    constexpr int LOADS_A = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;
    const bool b_load_ok = load_row_base < BN;
    int4 pa[LOADS_A], pb0;

    auto load_gmem = [&](int ks) {
        const int k16 = ks * K_CHUNKS + load_kc;
#pragma unroll
        for (int l = 0; l < LOADS_A; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
            const int ga = block_m + r;
            pa[l] = (ga < M && k16 < K16) ? A4[(int64_t) ga * lda16 + k16] : make_int4(0, 0, 0, 0);
        }
        if (b_load_ok) {
            const int gb = block_n + load_row_base;
            pb0 = (gb < N && k16 < K16) ? B4[(int64_t) gb * ldb16 + k16] : make_int4(0, 0, 0, 0);
        }
    };
    auto store_lds = [&](int buf) {
#if defined(__gfx906__)
        const int swz = (load_k4 & 12) << 1;
#endif
#pragma unroll
        for (int l = 0; l < LOADS_A; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
#if defined(__gfx906__)
            const int rs = r ^ swz;
#else
            const int rs = r;
#endif
            As[buf][load_k4 + 0][rs] = pa[l].x;
            As[buf][load_k4 + 1][rs] = pa[l].y;
            As[buf][load_k4 + 2][rs] = pa[l].z;
            As[buf][load_k4 + 3][rs] = pa[l].w;
        }
        if (b_load_ok) {
#if defined(__gfx906__)
            const int rs = load_row_base ^ swz;
#else
            const int rs = load_row_base;
#endif
            Bs[buf][load_k4 + 0][rs] = pb0.x;
            Bs[buf][load_k4 + 1][rs] = pb0.y;
            Bs[buf][load_k4 + 2][rs] = pb0.z;
            Bs[buf][load_k4 + 3][rs] = pb0.w;
        }
    };

    const int num_k = K / BK;
    if (num_k == 0) return;
    load_gmem(0);
    store_lds(0);
    __syncthreads();
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64, b_off = tx * 4;
    const bool m_full = (block_m + BM <= M);
    const bool n_full = (block_n + BN <= N);
    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        const int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (int kk = 0; kk < BK4; ++kk) {
#if defined(__gfx906__)
            const int swz = (kk & 12) << 1;
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0 ^ swz]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1 ^ swz]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off ^ swz]);
#else
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off]);
#endif
            const int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            const int32_t b[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) sub[i][j] = sdot4(a[i], b[j], sub[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (HB_BLK == 64 || (ks & 1) == 1 || ks + 1 == num_k) {
            const int blk = (HB_BLK == 128) ? (ks >> 1) : ks;
            const float* sa_ptr = scale_a + (int64_t) blk * scale_a_stride;
            const float* sb_ptr = scale_b + (int64_t) blk * scale_b_stride;
            float sa_v[8], sb_v[4];
            if (m_full) {
                const float4 sa0 = *reinterpret_cast<const float4*>(sa_ptr + block_m + a_off0);
                const float4 sa1 = *reinterpret_cast<const float4*>(sa_ptr + block_m + a_off1);
                sa_v[0] = sa0.x; sa_v[1] = sa0.y; sa_v[2] = sa0.z; sa_v[3] = sa0.w;
                sa_v[4] = sa1.x; sa_v[5] = sa1.y; sa_v[6] = sa1.z; sa_v[7] = sa1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = block_m + (i < 4 ? a_off0 + i : a_off1 + (i - 4));
                    sa_v[i] = (r < M) ? sa_ptr[r] : 0.0f;
                }
            }
            if (n_full) {
                const float4 sb0 = *reinterpret_cast<const float4*>(sb_ptr + block_n + b_off);
                sb_v[0] = sb0.x; sb_v[1] = sb0.y; sb_v[2] = sb0.z; sb_v[3] = sb0.w;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = block_n + b_off + j;
                    sb_v[j] = (c < N) ? sb_ptr[c] : 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_f[i][j] = fmaf((float) sub[i][j], sa_v[i] * sb_v[j], acc_f[i][j]);
                    sub[i][j] = 0;
                }
        }

        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

    const int rows[8] = {block_m + a_off0 + 0, block_m + a_off0 + 1, block_m + a_off0 + 2, block_m + a_off0 + 3,
                         block_m + a_off1 + 0, block_m + a_off1 + 1, block_m + a_off1 + 2, block_m + a_off1 + 3};
    const int c0 = block_n + b_off;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = rows[i];
        if (r >= M) continue;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int c = c0 + jj;
            if (c >= N) continue;
            const __half h = __float2half(acc_f[i][jj]);
            if constexpr (MODE == 1) static_cast<float*>(Cv)[(int64_t) r * ldc + c] = __half2float(h);
            else static_cast<__half*>(Cv)[(int64_t) r * ldc + c] = h;
        }
    }
}


std::atomic<int64_t> g_check_left{-1}, g_check_idx{0};

__global__ void pack_rows_f16(const uint16_t* src, int64_t ld_src, uint16_t* dst, int64_t n) {
    const uint16_t* s = src + (int64_t) blockIdx.x * ld_src;
    uint16_t* d = dst + (int64_t) blockIdx.x * n;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
}

}  // namespace

static int dense_i8_rot_block() {   // STRATA_DENSE_I8_ROT_BLOCK=128|256|512 (default 128)
    static const int b = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_ROT_BLOCK");
        const int x = v ? std::atoi(v) : 128;
        return (x == 256 || x == 512) ? x : 128;
    }();
    return b;
}
static int dense_i8_clip() {   // STRATA_DENSE_I8_CLIP=1: per-row clipping search
    static const int c = [] { const char* v = std::getenv("STRATA_DENSE_I8_CLIP"); return v && v[0] == '1' ? 1 : 0; }();
    return c;
}
static int dense_i8_qv2() {   // STRATA_DENSE_I8_QV2=1: the ROT quantization through quant_rows_v2; =2: v1 kept, v2 run beside it and compared
    static const int q = [] { const char* v = std::getenv("STRATA_DENSE_I8_QV2"); return v ? std::atoi(v) : 0; }();
    return q;
}
static bool dense_i8_rot64() {   // STRATA_DENSE_I8_ROT64=1: K % 128 != 0 but K % 64 == 0 (the hc up projections, K=320) rotate by H64 blocks
    static const bool b = [] { const char* v = std::getenv("STRATA_DENSE_I8_ROT64"); return v && v[0] == '1'; }();
    return b;
}
static int dense_i8_bk() {   // STRATA_DENSE_I8_BK=32|64 (0 = auto: 64 when K % 64 == 0; XOR-swizzled 32KB LDS fits 2 blocks/CU on gfx906)
    static const int b = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_BK");
        const int x = v ? std::atoi(v) : 0;
        if (x == 32 || x == 64) return x;
        return 0;
    }();
    return b;
}
static int64_t dense_i8_slice_mib() {   // STRATA_DENSE_I8_SLICE_MIB (default 64 on gfx906, 16 elsewhere)
    static const int64_t m = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_SLICE_MIB");
        if (v && std::atoll(v) >= 4) return (int64_t) std::atoll(v);
#if defined(STRATA_HIP_GFX906)
        return (int64_t) 64;
#else
        return (int64_t) 16;
#endif
    }();
    return m;
}
static bool dense_i8_rot() {
    static const bool r = [] { const char* v = std::getenv("STRATA_DENSE_I8_ROT"); return v && v[0] == '1'; }();
    return r;
}
static int dense_i8_blk() {   // STRATA_DENSE_I8_BLK=0|1|64|128 (default 128 on gfx906: all K use MXINT8-128; 1 = K>=4096 only)
    static const int b = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_BLK");
        if (v && v[0] != '\0') {
            const int x = std::atoi(v);
            if (x == 0) return 0;
            if (x == 1) return 1;
            if (x == 64) return 64;
            return 128;
        }
#if defined(STRATA_HIP_GFX906)
        return 128;
#else
        return 0;
#endif
    }();
    return b;
}

int strata_dense_i8_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_DENSE_I8");
        return v && v[0] == '1' ? 1 : 0;
    }();
    return m;
}

bool strata_dense_i8_f32o_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_F32O");
        const bool v = e && e[0] == '1';
        if (v) std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_F32O=1: int8 products write their FP16-rounded outputs as FP32 (no widen_rows_f16)\n");
        return v;
    }();
    return on;
}

bool strata_dense_i8_upmix_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_UPMIX");
        const bool v = e && e[0] == '1';
        if (v) std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_UPMIX=1: the int8 hyper-connection up projection runs gr_mix_r as its epilogue (no gated rows)\n");
        return v;
    }();
    return on;
}

bool strata_dense_i8_f16o(const uint16_t* X, uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                          StrataDenseI8Buf& buf, void* stream, bool f32o, const StrataUpmixArgs* upmix) {
    if (upmix && (upmix->n_embd <= 0 || N != 4 * upmix->n_embd || upmix->n_embd % 32 != 0)) return false;
    const hipStream_t st = (hipStream_t) stream;
    static std::atomic<bool> said{false}, said_skip{false};
    const bool rot = dense_i8_rot();
    // STRATA_DENSE_I8_SKIP_K=k1,k2,...: products of these K stay on FP16 (ssm_out K=6144 is the one over the error gate)
    static const std::vector<int64_t> skip_k = [] {
        std::vector<int64_t> v;
        if (const char* e = std::getenv("STRATA_DENSE_I8_SKIP_K"))
            for (const char* p = e; *p;) {
                char* q = nullptr;
                const long long k = std::strtoll(p, &q, 10);
                if (q == p) break;
                v.push_back(k);
                p = (*q == ',') ? q + 1 : q;
            }
        if (!v.empty()) std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_SKIP_K: %zu K value(s) kept on FP16\n", v.size());
        return v;
    }();
    for (int64_t k : skip_k)
        if (k == K) return false;
    // STRATA_DENSE_I8_MIN_N=n: products with N < n stay on FP16 (the activation quantization is ~ T*K work whatever N is,
    // so a narrow product saves less in its GEMM than its quantization costs)
    static const int64_t min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_MIN_N");
        const int64_t v = e ? std::atoll(e) : 0;
        if (v > 0) std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_MIN_N=%lld: narrower products kept on FP16\n", (long long) v);
        return v;
    }();
    if (N < min_n) return false;
    if (T < 128 || N < 64 || K % 32 != 0 || K > 12288 || (rot && K % 128 != 0 && !(dense_i8_rot64() && K % 64 == 0)) || (reinterpret_cast<uintptr_t>(W) & 15) != 0) {
        if (!said_skip.exchange(true))
            std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8: a product left on FP16 (first: T=%lld N=%lld K=%lld; "
                                 "the int8 path takes T >= 128, N >= 64, K %% 32 == 0 (128 with ROT), K <= 12288)\n",
                         (long long) T, (long long) N, (long long) K);
        return false;
    }
    // activation slices of at most slice_mib MiB of int8 (64 MiB default on gfx906 -> avoids re-reading W across 16K prompts)
    int64_t R = std::max<int64_t>(128, ((dense_i8_slice_mib() << 20) / K) / 128 * 128);
    if (R > T) R = T;
    const int blk_raw = (rot && !upmix && (K % 64 == 0)) ? dense_i8_blk() : 0;
    const int blk_cfg = (blk_raw == 1) ? (K >= 4096 ? 128 : 0) : blk_raw;
    const int blk_hb = (blk_cfg == 128 && (K % 128 != 0)) ? 64 : blk_cfg;
    const int64_t nb_blk = blk_hb > 0 ? (K / blk_hb) : 1;
    const int64_t sw_stride = blk_hb > 0 ? ((N + 3) & ~int64_t(3)) : N;
    const int64_t sx_cap_stride = blk_hb > 0 ? ((R + 3) & ~int64_t(3)) : R;
    int64_t sw_bytes = buf.sw_n * 4, sx_bytes = buf.sx_n * 4;
    if (!grow((void**) &buf.xq, buf.xq_bytes, R * K, st) ||
        !grow((void**) &buf.sw, sw_bytes, nb_blk * sw_stride * 4, st) ||
        !grow((void**) &buf.sx, sx_bytes, nb_blk * sx_cap_stride * 4, st)) {
        buf.sw_n = sw_bytes / 4;
        buf.sx_n = sx_bytes / 4;
        static std::atomic<bool> said_mem{false};
        if (!said_mem.exchange(true))
            std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8: no device memory for the int8 activations; FP16 kept\n");
        return false;
    }
    buf.sw_n = sw_bytes / 4;
    buf.sx_n = sx_bytes / 4;
    if (blk_hb > 0) {
        static std::atomic<bool> said_blk{false};
        if (!said_blk.exchange(true))
            std::fprintf(stderr, "prefill gemm: the dense projections run as MXINT8 block-scaled W8A8 (STRATA_DENSE_I8_BLK=%d: "
                                 "single-pass H%d Hadamard + per-%d scales, 128x128x64 sdot4; slices of %lld rows)\n",
                         blk_hb, blk_hb, blk_hb, (long long) R);
        const dim3 gw((unsigned) ((N + 7) / 8));
        if (blk_hb == 64)
            hipLaunchKernelGGL((quant_rows_v2_blk<64>), gw, dim3(256), 0, st, (const __half*) W, K, (int8_t*) W, 2 * K,
                               buf.sw, sw_stride, (int) K, (int) N);
        else
            hipLaunchKernelGGL((quant_rows_v2_blk<128>), gw, dim3(256), 0, st, (const __half*) W, K, (int8_t*) W, 2 * K,
                               buf.sw, sw_stride, (int) K, (int) N);
        for (int64_t t0 = 0; t0 < T; t0 += R) {
            const int64_t m = std::min(R, T - t0);
            const int64_t sx_stride = (m + 3) & ~int64_t(3);
            const dim3 gx((unsigned) ((m + 7) / 8));
            if (blk_hb == 64)
                hipLaunchKernelGGL((quant_rows_v2_blk<64>), gx, dim3(256), 0, st, (const __half*) (X + t0 * K), K,
                                   buf.xq, K, buf.sx, sx_stride, (int) K, (int) m);
            else
                hipLaunchKernelGGL((quant_rows_v2_blk<128>), gx, dim3(256), 0, st, (const __half*) (X + t0 * K), K,
                                   buf.xq, K, buf.sx, sx_stride, (int) K, (int) m);
            void* C = f32o ? (void*) (Y + t0 * ldy) : (void*) (reinterpret_cast<__half*>(Y) + t0 * 2 * ldy);
            const int64_t ldc = f32o ? ldy : 2 * ldy;
            const int grid = (int) (((m + 127) / 128) * ((N + 63) / 64));
            const auto kern = (blk_hb == 64)
                                  ? (f32o ? i8_gemm_blk_f16o<64, 1> : i8_gemm_blk_f16o<64, 0>)
                                  : (f32o ? i8_gemm_blk_f16o<128, 1> : i8_gemm_blk_f16o<128, 0>);
            hipLaunchKernelGGL(kern, dim3(grid), dim3(256), 0, st, buf.xq, K / 16, (const int8_t*) W, 2 * K / 16,
                               C, ldc, buf.sx, sx_stride, buf.sw, sw_stride, (int) m, (int) N, (int) K);
        }
        return true;
    }
    if (!said.exchange(true))
        std::fprintf(stderr, "prefill gemm: the dense projections run as W8A8 int8 (STRATA_DENSE_I8=1: per-row weight and "
                             "per-token activation scales, sdot4 128x128 kernel; activation slices of %lld rows%s)\n",
                     (long long) R, rot ? "; STRATA_DENSE_I8_ROT=1: both operands rotated by H128 blocks along K" : "");
    int hb = 128;
    if (rot) for (hb = dense_i8_rot_block(); hb > 128 && K % hb != 0; hb >>= 1) {}
    if (rot && K % 128 != 0) {   // only with STRATA_DENSE_I8_ROT64=1 (the check above)
        hb = 64;
        static std::atomic<bool> said64{false};
        if (!said64.exchange(true))
            std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_ROT64=1: products with K %% 128 != 0 (first K=%lld) rotate by 64-value blocks\n", (long long) K);
    }
    const int clip = dense_i8_clip();
    static std::atomic<bool> said_opt{false};
    if ((clip || dense_i8_rot_block() != 128) && !said_opt.exchange(true))
        std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8 options: Hadamard block up to %d (the largest of 512/256/128 "
                             "dividing K), clipping search %s\n", rot ? dense_i8_rot_block() : 0, clip ? "on" : "off");
    const size_t lds = (size_t) K * 4;
    const auto qk = rot ? quant_rows_f16_i8<true> : quant_rows_f16_i8<false>;
    // the weight in place: row r's int8 over its own first K bytes, row stride 2K bytes
    const bool v2 = rot && hb >= 64 && dense_i8_qv2() == 1;
    const bool v2_check = rot && hb >= 64 && dense_i8_qv2() == 2;
    static std::atomic<bool> said_v2{false};
    if (v2 && !said_v2.exchange(true))
        std::fprintf(stderr, "prefill gemm: STRATA_DENSE_I8_QV2=1: the rotated quantization runs one wave per row (quant_rows_v2)\n");
    auto quant = [&](const __half* q_src, int64_t q_lds, int8_t* q_dst, int64_t q_ldd, float* q_scale, int64_t q_rows,
                     bool use_v2) {
        if (use_v2) {
            const dim3 g((unsigned) ((q_rows + 7) / 8));
            if (hb == 64 && K == 320) {
                if (clip) hipLaunchKernelGGL((quant_rows_v2_k320<true>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) q_rows);
                else hipLaunchKernelGGL((quant_rows_v2_k320<false>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) q_rows);
            } else if (hb == 64) {
                if (clip) hipLaunchKernelGGL((quant_rows_v2<64, true>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
                else hipLaunchKernelGGL((quant_rows_v2<64, false>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
            } else if (hb == 512) {
                if (clip) hipLaunchKernelGGL((quant_rows_v2<512, true>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
                else hipLaunchKernelGGL((quant_rows_v2<512, false>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
            } else if (hb == 256) {
                if (clip) hipLaunchKernelGGL((quant_rows_v2<256, true>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
                else hipLaunchKernelGGL((quant_rows_v2<256, false>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
            } else {
                if (clip) hipLaunchKernelGGL((quant_rows_v2<128, true>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
                else hipLaunchKernelGGL((quant_rows_v2<128, false>), g, dim3(256), 0, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, (int) q_rows);
            }
        } else {
            hipLaunchKernelGGL(qk, dim3((unsigned) q_rows), dim3(256), lds, st, q_src, q_lds, q_dst, q_ldd, q_scale, (int) K, hb, clip);
        }
    };
    // STRATA_DENSE_I8_QV2=2 (debug): the first 48 quantizations also run through quant_rows_v2 into a side buffer, compared byte
    // for byte with v1's (which the product then uses)
    static std::atomic<int> v2_checks{48};
    static int8_t* side_q = nullptr;
    static float* side_s = nullptr;
    static int64_t side_qb = 0, side_sb = 0;
    auto side_compare = [&](const char* what, const int8_t* q1, int64_t ld1, const float* s1, int64_t rows) {
        (void) hipStreamSynchronize(st);
        std::vector<int8_t> full((size_t) (rows * ld1)), a((size_t) (rows * K)), b((size_t) (rows * K));
        std::vector<float> sa((size_t) rows), sb((size_t) rows);
        const hipError_t e1 = hipMemcpy(full.data(), q1, (size_t) (rows * ld1), hipMemcpyDeviceToHost);   // contiguous, then pick
        for (int64_t r = 0; r < rows; ++r) std::memcpy(&a[r * K], &full[r * ld1], (size_t) K);
        const hipError_t e2 = hipMemcpy(b.data(), side_q, (size_t) (rows * K), hipMemcpyDeviceToHost);
        if (e1 != hipSuccess || e2 != hipSuccess) {
            std::fprintf(stderr, "dense i8 qv2 check %s: copy failed (%s / %s)\n", what, hipGetErrorString(e1), hipGetErrorString(e2));
            (void) hipGetLastError();
            return;
        }
        (void) hipMemcpy(sa.data(), s1, (size_t) rows * 4, hipMemcpyDeviceToHost);
        (void) hipMemcpy(sb.data(), side_s, (size_t) rows * 4, hipMemcpyDeviceToHost);
        int64_t rd = 0, sd = 0, first = -1, bytes = 0;
        for (int64_t r = 0; r < rows; ++r) {
            if (std::memcmp(&sa[r], &sb[r], 4)) ++sd;
            if (std::memcmp(&a[r * K], &b[r * K], (size_t) K)) {
                if (first < 0) { first = r; for (int64_t i = 0; i < K; ++i) bytes += a[r * K + i] != b[r * K + i]; }
                ++rd;
            }
        }
        std::fprintf(stderr, "dense i8 qv2 check %s K=%lld rows=%lld hb=%d clip=%d: rows differ %lld, scales differ %lld (first row %lld: %lld bytes; scale %.9g vs %.9g)\n",
                     what, (long long) K, (long long) rows, hb, clip, (long long) rd, (long long) sd, (long long) first, (long long) bytes,
                     first >= 0 ? sa[first] : 0.0, first >= 0 ? sb[first] : 0.0);
    };
    auto side_run = [&](const __half* q_src, int64_t q_rows) -> bool {
        if (!v2_check || v2_checks.fetch_sub(1) <= 0) return false;
        if (!grow((void**) &side_q, side_qb, q_rows * K, st) || !grow((void**) &side_s, side_sb, q_rows * 4, st)) return false;
        quant(q_src, K, side_q, K, side_s, q_rows, true);
        return true;
    };
    const bool w_side = side_run((const __half*) W, N);   // before v1 overwrites W in place
    quant((const __half*) W, K, (int8_t*) W, 2 * K, buf.sw, N, v2);
    if (w_side) side_compare("weight", (const int8_t*) W, 2 * K, buf.sw, N);
    for (int64_t t0 = 0; t0 < T; t0 += R) {
        const int64_t m = std::min(R, T - t0);
        const bool x_side = side_run((const __half*) (X + t0 * K), m);
        quant((const __half*) (X + t0 * K), K, buf.xq, K, buf.sx, m, v2);
        if (x_side) side_compare("act", buf.xq, K, buf.sx, m);
        void* C = f32o ? (void*) (Y + t0 * ldy) : (void*) (reinterpret_cast<__half*>(Y) + t0 * 2 * ldy);
        const int64_t ldc = f32o ? ldy : 2 * ldy;
        StrataUpmixArgs ua{};
        if (upmix) {   // this slice's rows
            ua = *upmix;
            ua.R += t0 * 4 * ua.n_embd;
            ua.rs += t0 * 4;
            if (ua.mixed) ua.mixed += t0 * ua.n_embd;
            if (ua.mixed16) ua.mixed16 += t0 * ua.n_embd;
            if (ua.mixed_h) ua.mixed_h += t0 * ua.n_embd;
        }
        const int mode = upmix ? 2 : f32o ? 1 : 0;
        const bool use_bk64 = (K % 64 == 0) && (dense_i8_bk() != 32);
        const bool use_n64 = (mode != 2) && (N <= 256);   // N=320 is faster on 128x128 BK=64 (3 vs 5 X-reads & 2x AI)
        if (use_n64) {
            const int grid64 = (int) (((m + 127) / 128) * ((N + 63) / 64));
            if (use_bk64) {
                const auto kern64 = mode == 1 ? i8_gemm_128x64_f16o<64, 1> : i8_gemm_128x64_f16o<64, 0>;
                hipLaunchKernelGGL(kern64, dim3(grid64), dim3(256), 0, st, buf.xq, K / 16, (const int8_t*) W,
                                   2 * K / 16, C, ldc, buf.sx, buf.sw, (int) m, (int) N, (int) K);
            } else {
                const auto kern64 = mode == 1 ? i8_gemm_128x64_f16o<32, 1> : i8_gemm_128x64_f16o<32, 0>;
                hipLaunchKernelGGL(kern64, dim3(grid64), dim3(256), 0, st, buf.xq, K / 16, (const int8_t*) W,
                                   2 * K / 16, C, ldc, buf.sx, buf.sw, (int) m, (int) N, (int) K);
            }
        } else {
            const int grid = (int) (((m + 127) / 128) * ((N + 127) / 128));
            const auto kern = use_bk64 ? (mode == 2 ? i8_gemm_f16o<64, 2> : mode == 1 ? i8_gemm_f16o<64, 1> : i8_gemm_f16o<64, 0>)
                                       : (mode == 2 ? i8_gemm_f16o<32, 2> : mode == 1 ? i8_gemm_f16o<32, 1> : i8_gemm_f16o<32, 0>);
            hipLaunchKernelGGL(kern, dim3(grid), dim3(256), 0, st, buf.xq, K / 16, (const int8_t*) W,
                               2 * K / 16, C, ldc, buf.sx, buf.sw, (int) m, (int) N, (int) K, ua);
        }
    }
    return true;
}

uint16_t* strata_dense_i8_ref(StrataDenseI8Buf& buf, int64_t bytes, void* stream) {
    if (!grow((void**) &buf.ref, buf.ref_bytes, bytes, (hipStream_t) stream)) return nullptr;
    return reinterpret_cast<uint16_t*>(buf.ref);
}

bool strata_dense_i8_check_take(int64_t& index) {
    if (g_check_left.load() == -1) {
        const char* v = std::getenv("STRATA_DENSE_I8_CHECK");
        int64_t expected = -1;
        g_check_left.compare_exchange_strong(expected, v ? std::max<int64_t>(0, std::atoll(v)) : 0);
    }
    if (g_check_left.fetch_sub(1) <= 0) {
        g_check_left.store(0);
        return false;
    }
    index = g_check_idx.fetch_add(1);
    return true;
}

void strata_dense_i8_check_report(int64_t index, const uint16_t* ref, const float* Y, int64_t rows, int64_t T, int64_t N,
                                  int64_t K, int64_t ldy, void* stream) {
    const hipStream_t st = (hipStream_t) stream;
    std::vector<__half> a((size_t) (rows * N)), b((size_t) (rows * N));
    const hipError_t es = hipStreamSynchronize(st);
    const hipError_t e1 = hipMemcpy(a.data(), ref, (size_t) (rows * N * 2), hipMemcpyDeviceToHost);
    // Y's rows packed on the device first (hipMemcpy2D rejects some of the callers' Y buffers: invalid argument)
    uint16_t* packed = const_cast<uint16_t*>(ref) + rows * N;   // strata_dense_i8_ref allocated 2 x rows x N halves
    hipLaunchKernelGGL(pack_rows_f16, dim3((unsigned) rows), dim3(256), 0, st, reinterpret_cast<const uint16_t*>(Y),
                       2 * ldy, packed, N);
    const hipError_t ep = hipStreamSynchronize(st);   // the caller's stream may be non-blocking: hipMemcpy does not wait for it
    const hipError_t e2 = e1 != hipSuccess ? e1 : ep != hipSuccess ? ep : hipMemcpy(b.data(), packed, (size_t) (rows * N * 2), hipMemcpyDeviceToHost);
    if (e1 != hipSuccess || e2 != hipSuccess) {
        (void) hipGetLastError();
        std::fprintf(stderr, "dense i8 check #%lld: copy failed (T=%lld N=%lld K=%lld ldy=%lld; sync %s, ref %s, Y %s)\n",
                     (long long) index, (long long) T, (long long) N, (long long) K, (long long) ldy, hipGetErrorString(es),
                     hipGetErrorString(e1), hipGetErrorString(e2));
        return;
    }
    double se = 0, sr = 0, mr = 0, me = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double r = __half2float(a[i]), q = __half2float(b[i]);
        if (!std::isfinite(r) || !std::isfinite(q)) { ++bad; continue; }
        se += (q - r) * (q - r);
        sr += r * r;
        mr = std::max(mr, std::fabs(r));
        me = std::max(me, std::fabs(q - r));
    }
    int dev = -1;
    (void) hipGetDevice(&dev);
    std::fprintf(stderr, "dense i8 check #%lld dev %d T=%lld N=%lld K=%lld rows=%lld: rel_l2 %.3e max_rel %.3e nonfinite %lld\n",
                 (long long) index, dev, (long long) T, (long long) N, (long long) K, (long long) rows,
                 sr > 0 ? std::sqrt(se / sr) : 0.0, mr > 0 ? me / mr : 0.0, (long long) bad);
}

void strata_dense_i8_free(StrataDenseI8Buf& buf) {
    if (buf.xq) (void) hipFree(buf.xq);
    if (buf.sx) (void) hipFree(buf.sx);
    if (buf.sw) (void) hipFree(buf.sw);
    if (buf.ref) (void) hipFree(buf.ref);
    buf = StrataDenseI8Buf{};
}
