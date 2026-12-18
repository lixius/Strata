#pragma once
// Stage Q4-13 (gfx906): lossless fused prefill Hyper-Connection kernels (pure Wave64, 0 B spill, VGPR <= 64).
//
// Eliminates three MI50 prefill HC bottlenecks on Qwen4-35B-A3B UD-Q5_K_XL (q4_lite) and Flash-Next:
//   1. Dead xn16[T, D] HBM writes (-42.95 GB/prompt @ 32K) by fusing next-half inject (D -> 4, BF16 weights
//      64 KiB L2-resident) into gr_write_norm_rs_inject / gr_norm_rs_inject and computing RMSNorm on-the-fly
//      inside gr_norm_down_silu.
//   2. Per-half hc_bf16_view(w_down) dequant pass (80 launches/chunk) by reading 64-row SoA Q8_0 (2,176 B
//      tiles) directly into LDS (with BF16 w_down fallback when STRATA_HC_Q8=0).
//   3. Wasted 3rd column block (bn=2, 96.9% idle columns on q4_lite LR=256) in gr_down_silu_inj by separating
//      inject into the memory-bound norm pass and tiling down+SiLU cleanly with BM=64, BN=128, BK=32
//      (grid.x = 2 on LR=256, 100% column utilization, 12 KB LDS, <= 64 VGPR -> 4 CTAs/CU = 16 Wave64s/CU).
//
// Included inside `namespace strata::prefill { namespace { ... } }` in engine/src/prefill/kernels.cu.
// Feature flags (wired in engine/src/prefill/prefill.cpp):
//   STRATA_PF_FUSE_HC_SILU=0       opt-out back to gr_write_norm_rs + gr_down_silu_inj / rocBLAS
//   STRATA_PF_FUSE_HC_MIN_T=<int>  minimum chunk tokens T (default 1024)

#if defined(STRATA_HIP_GFX906)

namespace pf906_hc {

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int readfirstlane(int v) {
#if defined(__gfx906__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ void sched_barrier() {
#if defined(__gfx906__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ float w64_sum(float v) {
#if defined(__gfx906__)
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
#else
    return v;
#endif
}

__device__ __forceinline__ float fdot2(uint32_t a, uint32_t b, float c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, a), __builtin_bit_cast(h2_t, b), c, false);
#else
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const float2 fa = __half22float2(ha), fb = __half22float2(hb);
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, c));
#endif
}

__device__ __forceinline__ uint32_t f2_to_hf2_sat(float a, float b) {
    const float ca = isnan(a) ? a : fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = isnan(b) ? b : fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h2 = __floats2half2_rn(ca, cb);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t bf2_to_hf2_fast(uint32_t u) {
    const float f0 = __uint_as_float(u << 16);
    const float f1 = __uint_as_float(u & 0xffff0000u);
    const __half2 h2 = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

inline bool is_gfx906_device() {
    if constexpr ((N % 32) != 0 || (LR % 64) != 0 || HC != 4) {
        return false;
    } else {
        static strata::core::PerDeviceFlag<> dev_flag;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return dev_flag.get(dev, [](int d) {
            cudaDeviceProp p;
            return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
                   strata::kernels::gfx_arch_is(p.gcnArchName, "gfx906");
        });
    }
}

}  // namespace pf906_hc

// -----------------------------------------------------------------------------
// Kernel 1: gfx906_gr_write_norm_rs_inject_kernel
//   1 CTA per token (grid = T, block = 256 = 4 Wave64s, __launch_bounds__(256, 4), 128 B LDS).
//   Reads bo[t] once into registers, updates R[t, c] += bo[t] * 2*sigmoid(inj_cur[t, c]/HC),
//   computes next-half RMSNorm rs[t, c] via Wave64 DPP + disjoint s_rs[c][wave], and accumulates
//   next-half inject[t, 0..3] against L2-resident BF16 w_inj_next[4, D] without writing xn16.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) gfx906_gr_write_norm_rs_inject_kernel(
    float* __restrict__ R, const float* __restrict__ bo,
    const float* __restrict__ inj_cur, int64_t inj_ld,
    const float* __restrict__ w_norm_next, const uint16_t* __restrict__ w_inj_next,
    float eps, float* __restrict__ rs_out, float* __restrict__ inj_next) {
    if constexpr ((N % 4) == 0 && HC == 4) {
        constexpr int N4 = N / 4;
        constexpr int PER4 = (N4 + 255) / 256;
        constexpr bool EXACT_N4 = (N4 % 256) == 0;

        __shared__ float s_rs[HC][4];
        __shared__ float s_inj[HC][4];

        const int64_t t = (int64_t) blockIdx.x;
        const int tid = (int) threadIdx.x;
        const int wave = pf906_hc::readfirstlane(tid >> 6);
        const int lane = tid & 63;

        float4 b_reg[PER4];
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
#pragma unroll
        for (int p = 0; p < PER4; ++p) {
            const int d4 = tid + p * 256;
            if (EXACT_N4 || d4 < N4) b_reg[p] = bo4[d4];
        }

        float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (int c = 0; c < HC; ++c) {
            float4* r4 = reinterpret_cast<float4*>(R + (t * HC + c) * N);
            const float sc = 2.0f * sigm(inj_cur[t * inj_ld + c] / (float) HC);
            float4 v[PER4];
            float ss = 0.0f;
#pragma unroll
            for (int p = 0; p < PER4; ++p) {
                const int d4 = tid + p * 256;
                if (EXACT_N4 || d4 < N4) {
                    const float4 rv = r4[d4];
                    const float4 bv = b_reg[p];
                    const float4 xv = make_float4(fmaf(bv.x, sc, rv.x), fmaf(bv.y, sc, rv.y),
                                                  fmaf(bv.z, sc, rv.z), fmaf(bv.w, sc, rv.w));
                    r4[d4] = xv;
                    v[p] = xv;
                    ss = fmaf(xv.x, xv.x, ss);
                    ss = fmaf(xv.y, xv.y, ss);
                    ss = fmaf(xv.z, xv.z, ss);
                    ss = fmaf(xv.w, xv.w, ss);
                }
            }
            const float ws = pf906_hc::w64_sum(ss);
            if (lane == 0) s_rs[c][wave] = ws;
            __syncthreads();
            const float tot_ss = (s_rs[c][0] + s_rs[c][1]) + (s_rs[c][2] + s_rs[c][3]);
            const float rs = rsqrtf(tot_ss / (float) N + eps);
            if (tid == 0) rs_out[t * HC + c] = rs;

            const float4* wn4 = reinterpret_cast<const float4*>(w_norm_next + (size_t) c * N);
#pragma unroll
            for (int p = 0; p < PER4; ++p) {
                const int d4 = tid + p * 256;
                if (EXACT_N4 || d4 < N4) {
                    const float4 wn = wn4[d4];
                    const float y0 = v[p].x * rs * wn.x;
                    const float y1 = v[p].y * rs * wn.y;
                    const float y2 = v[p].z * rs * wn.z;
                    const float y3 = v[p].w * rs * wn.w;
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const uint2 wi4 = reinterpret_cast<const uint2*>(
                            w_inj_next + (size_t) j * D + (size_t) c * N)[d4];
                        float acc_j = inj_acc[j];
                        acc_j = fmaf(y0, __uint_as_float(wi4.x << 16), acc_j);
                        acc_j = fmaf(y1, __uint_as_float(wi4.x & 0xffff0000u), acc_j);
                        acc_j = fmaf(y2, __uint_as_float(wi4.y << 16), acc_j);
                        acc_j = fmaf(y3, __uint_as_float(wi4.y & 0xffff0000u), acc_j);
                        inj_acc[j] = acc_j;
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float ws = pf906_hc::w64_sum(inj_acc[j]);
            if (lane == 0) s_inj[j][wave] = ws;
        }
        __syncthreads();
        if (tid < HC) {
            inj_next[t * HC + tid] = (s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3]);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: gfx906_gr_norm_rs_inject_kernel
//   Companion to Kernel 1 for non-fused halves (l == LB half 0, post-PLE l == 1 half 0, post-KVA).
//   Computes rs[t, c] and inj[t, 0..3] in a single pass over R[t] without writing xn16.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) gfx906_gr_norm_rs_inject_kernel(
    const float* __restrict__ R, const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj, float eps,
    float* __restrict__ rs_out, float* __restrict__ inj_out) {
    if constexpr ((N % 4) == 0 && HC == 4) {
        constexpr int N4 = N / 4;
        constexpr int PER4 = (N4 + 255) / 256;
        constexpr bool EXACT_N4 = (N4 % 256) == 0;

        __shared__ float s_rs[HC][4];
        __shared__ float s_inj[HC][4];

        const int64_t t = (int64_t) blockIdx.x;
        const int tid = (int) threadIdx.x;
        const int wave = pf906_hc::readfirstlane(tid >> 6);
        const int lane = tid & 63;

        float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (int c = 0; c < HC; ++c) {
            const float4* r4 = reinterpret_cast<const float4*>(R + (t * HC + c) * N);
            float4 v[PER4];
            float ss = 0.0f;
#pragma unroll
            for (int p = 0; p < PER4; ++p) {
                const int d4 = tid + p * 256;
                if (EXACT_N4 || d4 < N4) {
                    const float4 xv = r4[d4];
                    v[p] = xv;
                    ss = fmaf(xv.x, xv.x, ss);
                    ss = fmaf(xv.y, xv.y, ss);
                    ss = fmaf(xv.z, xv.z, ss);
                    ss = fmaf(xv.w, xv.w, ss);
                }
            }
            const float ws = pf906_hc::w64_sum(ss);
            if (lane == 0) s_rs[c][wave] = ws;
            __syncthreads();
            const float tot_ss = (s_rs[c][0] + s_rs[c][1]) + (s_rs[c][2] + s_rs[c][3]);
            const float rs = rsqrtf(tot_ss / (float) N + eps);
            if (tid == 0) rs_out[t * HC + c] = rs;

            const float4* wn4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * N);
#pragma unroll
            for (int p = 0; p < PER4; ++p) {
                const int d4 = tid + p * 256;
                if (EXACT_N4 || d4 < N4) {
                    const float4 wn = wn4[d4];
                    const float y0 = v[p].x * rs * wn.x;
                    const float y1 = v[p].y * rs * wn.y;
                    const float y2 = v[p].z * rs * wn.z;
                    const float y3 = v[p].w * rs * wn.w;
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const uint2 wi4 = reinterpret_cast<const uint2*>(
                            w_inj + (size_t) j * D + (size_t) c * N)[d4];
                        float acc_j = inj_acc[j];
                        acc_j = fmaf(y0, __uint_as_float(wi4.x << 16), acc_j);
                        acc_j = fmaf(y1, __uint_as_float(wi4.x & 0xffff0000u), acc_j);
                        acc_j = fmaf(y2, __uint_as_float(wi4.y << 16), acc_j);
                        acc_j = fmaf(y3, __uint_as_float(wi4.y & 0xffff0000u), acc_j);
                        inj_acc[j] = acc_j;
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float ws = pf906_hc::w64_sum(inj_acc[j]);
            if (lane == 0) s_inj[j][wave] = ws;
        }
        __syncthreads();
        if (tid < HC) {
            inj_out[t * HC + tid] = (s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3]);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: gfx906_gr_norm_down_silu_kernel<F16_ACT, Q8_SOA64>
//   Fused on-the-fly RMSNorm (R * rs * w_norm) + HC down (D -> LR) + SiLU -> lo16.
//   Tile: BM=64 tokens x BN=128 cols x BK=32 (= 1 Q8_0 block = 16 FP16x2 pairs).
//   Block: 256 threads = 4 Wave64s, __launch_bounds__(256, 4), single-buffered 12 KB LDS
//   (As[16][64] = 4 KB + Bs[16][128] = 8 KB), acc[4][8] = 32 VGPRs (peak ~50-54 VGPRs <= 64, 0 B spill).
//   - Q8_SOA64 == true: reads 64-row SoA Q8_0 (2,176 B tiles) directly; 4 waves map cleanly onto
//     2 tiles x {qs_lo, qs_hi} with 1 coalesced uint4 + 1 half load per thread.
//   - Q8_SOA64 == false: reads row-major BF16 w_down[LR, D].
//   - CTA K-swizzle keyed on blockIdx.y keeps bn=0..grid.x-1 in lockstep on R (L2 sharing) while
//     spreading token tiles across HBM channels for w_down.
// -----------------------------------------------------------------------------
template <bool F16_ACT, bool Q8_SOA64>
__global__ void __launch_bounds__(256, 4) gfx906_gr_norm_down_silu_kernel(
    const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w_norm,
    const void* __restrict__ w_down, uint16_t* __restrict__ lo16, int64_t T) {
    if constexpr ((N % 32) == 0 && (LR % 64) == 0 && HC == 4) {
        constexpr int BM = 64, BN = 128, BK = 32, BK2 = BK / 2;
        constexpr int NB_STREAM = N / BK;
        constexpr int NK = D / BK;
        constexpr int D4 = D / 4;
        constexpr int K8_ROW = D / 8;
        constexpr int N_RT = LR / 64;

        __shared__ __align__(16) uint32_t As[BK2][BM];   // 4,096 B
        __shared__ __align__(16) uint32_t Bs[BK2][BN];   // 8,192 B

        const int bn = (int) blockIdx.x;
        const int n0 = bn * BN;
        const int64_t t0 = (int64_t) blockIdx.y * BM;
        const int rem_t = (int) ((T - t0 < (int64_t) BM) ? (T - t0) : (int64_t) BM);
        const int rem_n = (LR - n0 < BN) ? (LR - n0) : BN;
        const int tid = (int) threadIdx.x;

        // CTA-uniform base pointers stay in SGPRs; per-thread offsets stay 32-bit (saves ~10 VGPRs).
        const float4* R_tile = reinterpret_cast<const float4*>(R + (size_t) t0 * (size_t) D);
        const float4* W4 = reinterpret_cast<const float4*>(w_norm);
        const float* rs_tile = rs + (size_t) t0 * (size_t) HC;

        float4 c0_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c0_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c0_2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c0_3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c1_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c1_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c1_2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 c1_3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        const int c_start = (int) (blockIdx.y & 3u);
        const int kb_start = (int) (blockIdx.y % (unsigned) NB_STREAM);

        // Wave-uniform SoA64 tile parameters hoisted into SGPRs via readfirstlane.
        int rt = 0, q_byte_off = 128, kk0 = 0, rt_col0 = 0, swz_q0 = 0, swz_q1 = 8;
        if constexpr (Q8_SOA64) {
            const int w = pf906_hc::readfirstlane(tid >> 6);
            rt = pf906_hc::readfirstlane(bn * 2 + (w >> 1));
            const int half_k = pf906_hc::readfirstlane(w & 1);
            q_byte_off = pf906_hc::readfirstlane(half_k ? 1152 : 128);
            kk0 = pf906_hc::readfirstlane(half_k * 8);
            rt_col0 = pf906_hc::readfirstlane((w >> 1) * 64);
            swz_q0 = pf906_hc::readfirstlane(half_k ? 16 : 0);
            swz_q1 = pf906_hc::readfirstlane(half_k ? 24 : 8);
        }
        (void) rt; (void) q_byte_off; (void) kk0; (void) rt_col0; (void) swz_q0; (void) swz_q1;

#pragma unroll 1
        for (int c_i = 0; c_i < HC; ++c_i) {
            const int c = (c_start + c_i) & 3;
            const uint32_t a_row_c = (uint32_t) (tid >> 3);
            const float rs0 = ((int) a_row_c < rem_t) ? rs_tile[a_row_c * (uint32_t) HC + (uint32_t) c] : 0.0f;
            const float rs1 = ((int) (a_row_c + 32u) < rem_t)
                                  ? rs_tile[(a_row_c + 32u) * (uint32_t) HC + (uint32_t) c]
                                  : 0.0f;

            int kb_s = kb_start;
#pragma unroll 1
            for (int iter = 0; iter < NB_STREAM; ++iter) {
                const int ks = c * NB_STREAM + kb_s;
                if (++kb_s == NB_STREAM) kb_s = 0;

                // ---- Phase 1: load R * rs * w_norm -> As[BK2][BM] (a_swz = a_kc << 2)
                // Sequence row0 then row1 with sched_barrier so pa0/pa1 reuse 4 VGPRs and never overlap Phase 2.
                {
                    const uint32_t a_row = (uint32_t) (tid >> 3);   // 0..31
                    const uint32_t a_kc = (uint32_t) (tid & 7);     // 0..7
                    const uint32_t a_k2 = a_kc * 2u;                // 0,2,...,14
                    const uint32_t a_swz = a_kc << 2;               // 0,4,...,28
                    const uint32_t k4 = (uint32_t) (ks * 8) + a_kc;
                    const float4 wn = W4[k4];

                    uint32_t h0 = 0u, h1 = 0u;
                    if ((int) a_row < rem_t) {
                        const float4 pa0 = R_tile[a_row * (uint32_t) D4 + k4];
                        h0 = pf906_hc::f2_to_hf2_sat(pa0.x * rs0 * wn.x, pa0.y * rs0 * wn.y);
                        h1 = pf906_hc::f2_to_hf2_sat(pa0.z * rs0 * wn.z, pa0.w * rs0 * wn.w);
                    }
                    const uint32_t a_rsw0 = a_row ^ a_swz;
                    As[a_k2 + 0u][a_rsw0] = h0;
                    As[a_k2 + 1u][a_rsw0] = h1;

                    pf906_hc::sched_barrier();

                    uint32_t h2 = 0u, h3 = 0u;
                    if ((int) (a_row + 32u) < rem_t) {
                        const float4 pa1 = R_tile[(a_row + 32u) * (uint32_t) D4 + k4];
                        h2 = pf906_hc::f2_to_hf2_sat(pa1.x * rs1 * wn.x, pa1.y * rs1 * wn.y);
                        h3 = pf906_hc::f2_to_hf2_sat(pa1.z * rs1 * wn.z, pa1.w * rs1 * wn.w);
                    }
                    const uint32_t a_rsw1 = (a_row + 32u) ^ a_swz;
                    As[a_k2 + 0u][a_rsw1] = h2;
                    As[a_k2 + 1u][a_rsw1] = h3;
                }
                pf906_hc::sched_barrier();

                // ---- Phase 2: load w_down -> Bs[BK2][BN] (b_swz = (kk & 12) << 1)
                if constexpr (Q8_SOA64) {
                    const uint32_t lane = (uint32_t) (tid & 63);
                    const uint32_t col = (uint32_t) rt_col0 + lane;
                    const uint32_t col_swz0 = col ^ (uint32_t) swz_q0;
                    const uint32_t col_swz1 = col ^ (uint32_t) swz_q1;
                    float d_f32 = 0.0f;
                    uint4 qw = make_uint4(0u, 0u, 0u, 0u);
                    if (rt < N_RT) {
                        const uint8_t* tp = reinterpret_cast<const uint8_t*>(w_down) +
                                            ((size_t) rt * (size_t) NK + (size_t) ks) * 2176u;
                        d_f32 = __half2float(reinterpret_cast<const __half*>(tp)[lane]);
                        qw = *reinterpret_cast<const uint4*>(tp + (uint32_t) q_byte_off + lane * 16u);
                    }
                    auto store_qword = [&](uint32_t word, int kk_base, uint32_t csw) {
                        const float f0 = d_f32 * (float) (int8_t) (word & 0xffu);
                        const float f1 = d_f32 * (float) (int8_t) ((word >> 8) & 0xffu);
                        const float f2 = d_f32 * (float) (int8_t) ((word >> 16) & 0xffu);
                        const float f3 = d_f32 * (float) (int8_t) (word >> 24);
                        const __half2 p0 = __floats2half2_rn(f0, f1);
                        const __half2 p1 = __floats2half2_rn(f2, f3);
                        Bs[kk_base + 0][csw] = *reinterpret_cast<const uint32_t*>(&p0);
                        Bs[kk_base + 1][csw] = *reinterpret_cast<const uint32_t*>(&p1);
                    };
                    store_qword(qw.x, kk0 + 0, col_swz0);
                    store_qword(qw.y, kk0 + 2, col_swz0);
                    store_qword(qw.z, kk0 + 4, col_swz1);
                    store_qword(qw.w, kk0 + 6, col_swz1);
                } else {
                    const uint4* B_tile = reinterpret_cast<const uint4*>(w_down) + (size_t) n0 * (size_t) K8_ROW;
                    const uint32_t b_row_base = (uint32_t) (tid >> 2);    // 0..63
                    const uint32_t b_kc = (uint32_t) (tid & 3);           // 0..3
                    const uint32_t b_k2 = b_kc * 4u;                      // 0,4,8,12
                    const uint32_t b_swz = b_kc << 3;                     // 0,8,16,24
                    const uint32_t k8 = (uint32_t) (ks * 4) + b_kc;
#pragma unroll 1
                    for (uint32_t l = 0u; l < 2u; ++l) {
                        const uint32_t r = b_row_base + l * 64u;
                        const uint4 pb = ((int) r < rem_n) ? B_tile[r * (uint32_t) K8_ROW + k8]
                                                           : make_uint4(0u, 0u, 0u, 0u);
                        const uint32_t rsw = r ^ b_swz;
                        Bs[b_k2 + 0u][rsw] = pf906_hc::bf2_to_hf2_fast(pb.x);
                        Bs[b_k2 + 1u][rsw] = pf906_hc::bf2_to_hf2_fast(pb.y);
                        Bs[b_k2 + 2u][rsw] = pf906_hc::bf2_to_hf2_fast(pb.z);
                        Bs[b_k2 + 3u][rsw] = pf906_hc::bf2_to_hf2_fast(pb.w);
                    }
                }

                __syncthreads();

                // ---- Phase 3: 4x8 register outer product via v_dot2_f32_f16 (split bv0/bv1 -> <= 48 VGPRs)
                {
                    const uint32_t a_off = (uint32_t) ((tid >> 4) * 4);
                    const uint32_t b_off0 = (uint32_t) ((tid & 15) * 4);
                    const uint32_t b_off1 = 64u + b_off0;
                    auto dot4x4 = [](const uint4& a, const uint4& b,
                                     float4& r0, float4& r1, float4& r2, float4& r3) {
                        r0.x = pf906_hc::fdot2(a.x, b.x, r0.x);
                        r0.y = pf906_hc::fdot2(a.x, b.y, r0.y);
                        r0.z = pf906_hc::fdot2(a.x, b.z, r0.z);
                        r0.w = pf906_hc::fdot2(a.x, b.w, r0.w);
                        r1.x = pf906_hc::fdot2(a.y, b.x, r1.x);
                        r1.y = pf906_hc::fdot2(a.y, b.y, r1.y);
                        r1.z = pf906_hc::fdot2(a.y, b.z, r1.z);
                        r1.w = pf906_hc::fdot2(a.y, b.w, r1.w);
                        r2.x = pf906_hc::fdot2(a.z, b.x, r2.x);
                        r2.y = pf906_hc::fdot2(a.z, b.y, r2.y);
                        r2.z = pf906_hc::fdot2(a.z, b.z, r2.z);
                        r2.w = pf906_hc::fdot2(a.z, b.w, r2.w);
                        r3.x = pf906_hc::fdot2(a.w, b.x, r3.x);
                        r3.y = pf906_hc::fdot2(a.w, b.y, r3.y);
                        r3.z = pf906_hc::fdot2(a.w, b.z, r3.z);
                        r3.w = pf906_hc::fdot2(a.w, b.w, r3.w);
                    };
#pragma unroll 1
                    for (int kk = 0; kk < BK2; ++kk) {
                        const uint32_t a_swz = (uint32_t) ((kk >> 1) << 2);
                        const uint32_t b_swz = (uint32_t) ((kk & 12) << 1);
                        const uint4 av  = *reinterpret_cast<const uint4*>(
                            __builtin_assume_aligned(&As[kk][a_off ^ a_swz], 16));
                        const uint4 bv0 = *reinterpret_cast<const uint4*>(
                            __builtin_assume_aligned(&Bs[kk][b_off0 ^ b_swz], 16));
                        dot4x4(av, bv0, c0_0, c0_1, c0_2, c0_3);
                        pf906_hc::sched_barrier();
                        const uint4 bv1 = *reinterpret_cast<const uint4*>(
                            __builtin_assume_aligned(&Bs[kk][b_off1 ^ b_swz], 16));
                        dot4x4(av, bv1, c1_0, c1_1, c1_2, c1_3);
                    }
                }

                if (iter + 1 < NB_STREAM || c_i + 1 < HC) __syncthreads();
            }
        }

        // ---- Epilogue: SiLU(acc / HC) -> lo16[T, LR] (coalesced uint2 stores, zero local arrays)
        uint16_t* lo_tile = lo16 + (size_t) t0 * (size_t) LR + (size_t) n0;
        const uint32_t ty = (uint32_t) (tid >> 4);
        const uint32_t tx = (uint32_t) (tid & 15);
        const uint32_t col0 = tx * 4u;
        const uint32_t col1 = 64u + col0;
        auto cvt_silu = [](float a) -> uint16_t {
            const float x = a * (1.0f / (float) HC);
            const float v = x / (1.0f + __expf(-x));
            return F16_ACT ? hf_sat(v) : bf(v);
        };
        auto store_row = [&](uint32_t r, const float4& v0, const float4& v1) {
            if ((int) r >= rem_t) return;
            if ((int) col0 < rem_n) {
                const uint16_t h0 = cvt_silu(v0.x), h1 = cvt_silu(v0.y);
                const uint16_t h2 = cvt_silu(v0.z), h3 = cvt_silu(v0.w);
                *reinterpret_cast<uint2*>(lo_tile + r * (uint32_t) LR + col0) = make_uint2(
                    (uint32_t) h0 | ((uint32_t) h1 << 16),
                    (uint32_t) h2 | ((uint32_t) h3 << 16));
            }
            if ((int) col1 < rem_n) {
                const uint16_t h0 = cvt_silu(v1.x), h1 = cvt_silu(v1.y);
                const uint16_t h2 = cvt_silu(v1.z), h3 = cvt_silu(v1.w);
                *reinterpret_cast<uint2*>(lo_tile + r * (uint32_t) LR + col1) = make_uint2(
                    (uint32_t) h0 | ((uint32_t) h1 << 16),
                    (uint32_t) h2 | ((uint32_t) h3 << 16));
            }
        };
        store_row(ty * 4u + 0u, c0_0, c1_0);
        store_row(ty * 4u + 1u, c0_1, c1_1);
        store_row(ty * 4u + 2u, c0_2, c1_2);
        store_row(ty * 4u + 3u, c0_3, c1_3);
    }
}

namespace pf906_hc {

inline bool launch_gr_norm_rs_inject(const float* R, const float* w_norm, const uint16_t* w_inj,
                                     float eps, float* rs, float* inj, int64_t T, void* stream) {
    if (T <= 0 || !is_gfx906_device()) return false;
    if (!R || !w_norm || !w_inj || !rs || !inj) return false;
    if ((((uintptr_t) R | (uintptr_t) w_norm) & 15u) != 0 || (((uintptr_t) w_inj) & 7u) != 0) return false;
    gfx906_gr_norm_rs_inject_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R, w_norm, w_inj, eps, rs, inj);
    check("gfx906_gr_norm_rs_inject");
    return true;
}

inline bool launch_gr_write_norm_rs_inject(float* R, const float* bo, const float* inj_cur, int64_t inj_ld,
                                           const float* w_norm_next, const uint16_t* w_inj_next, float eps,
                                           float* rs, float* inj_next, int64_t T, void* stream) {
    if (T <= 0 || !is_gfx906_device()) return false;
    if (!R || !bo || !inj_cur || !w_norm_next || !w_inj_next || !rs || !inj_next || inj_cur == inj_next) return false;
    if ((((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) w_inj_next) & 7u) != 0) return false;
    gfx906_gr_write_norm_rs_inject_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R, bo, inj_cur, inj_ld, w_norm_next, w_inj_next, eps, rs, inj_next);
    check("gfx906_gr_write_norm_rs_inject");
    return true;
}

inline bool launch_gr_norm_down_silu(const float* R, const float* rs, const float* w_norm,
                                     const void* w_down, bool is_q8_soa64, uint16_t* lo16,
                                     int64_t T, void* stream) {
    if (T <= 0 || !is_gfx906_device()) return false;
    if (!R || !rs || !w_norm || !w_down || !lo16) return false;
    if ((((uintptr_t) R | (uintptr_t) w_norm | (uintptr_t) w_down) & 15u) != 0 ||
        (((uintptr_t) lo16) & 7u) != 0) return false;
    const dim3 grd((unsigned) ((LR + 127) / 128), (unsigned) ((T + 63) / 64));
    const bool f16 = (g_act_f16_host != 0);
    if (f16 && is_q8_soa64)
        gfx906_gr_norm_down_silu_kernel<true, true><<<grd, 256, 0, (cudaStream_t) stream>>>(
            R, rs, w_norm, w_down, lo16, T);
    else if (f16)
        gfx906_gr_norm_down_silu_kernel<true, false><<<grd, 256, 0, (cudaStream_t) stream>>>(
            R, rs, w_norm, w_down, lo16, T);
    else if (is_q8_soa64)
        gfx906_gr_norm_down_silu_kernel<false, true><<<grd, 256, 0, (cudaStream_t) stream>>>(
            R, rs, w_norm, w_down, lo16, T);
    else
        gfx906_gr_norm_down_silu_kernel<false, false><<<grd, 256, 0, (cudaStream_t) stream>>>(
            R, rs, w_norm, w_down, lo16, T);
    check("gfx906_gr_norm_down_silu");
    return true;
}

}  // namespace pf906_hc

#endif  // STRATA_HIP_GFX906
