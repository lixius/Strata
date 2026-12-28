// engine/src/kernels/cuda/gfx906_dense_i8_gemm.cuh
// Stage Q4-15 (MI50 gfx906): Direct Q8_0 (SoA64 + SoA16) W8A8 sdot4 Prefill GEMM.
//
// Reads Q8_0 weights directly from their in-place gfx906 SoA64 (110 matrices, 89.5% dense Q8_0 FLOPs)
// and SoA16 (140 matrices, 10.5% dense Q8_0 FLOPs) buffers with ZERO FP16 dequantization, ZERO Hadamard
// rotation, ZERO weight re-quantization, and +0 B extra VRAM (reuses Gemm::scratch_ for quantized X).
//
// Feature gate:
//   STRATA_GFX906_DENSE_Q8_GEMM=0  opt-out back to existing dense_i8 / FP16 path
//   STRATA_GFX906_DENSE_Q8_GEMM=1  force ON even when STRATA_DENSE_I8=0
//   Auto-disabled under STRATA_BIT_EXACT=1 (exact reference path) or STRATA_F16_RANGE.
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#if defined(STRATA_HIP_GFX906)
#include "gfx906_dense_i8_sgpr_gemm.cuh"
#endif

namespace strata::prefill::gfx906_q8 {

// Layout constants matching native_mmvq.cu:4708-4751:
//   W_soa64 tile (rt64, kb): 2,176 B = half d[64] (0..127) | qs_lo[64][16] (128..1151) | qs_hi[64][16] (1152..2175)
//   W_soa16 tile (rt16, kt): 2,176 B = half d[64] | qs_lo[64][16] | qs_hi[64][16], lane l = (k4 << 4) | r16
//   X_soa64 tile (tt64, kb): 2,304 B = float d[64] (0..255) | qs_lo[64][16] (256..1279) | qs_hi[64][16] (1280..2303)
static constexpr uint32_t kWSoaTileBytes = 2176u;
static constexpr uint32_t kXSoaTileBytes = 2304u;

__device__ __forceinline__ int32_t q8_sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ int q8_rfl(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return static_cast<uint32_t>(x & 0xff);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

// ============================================================================
// 1. FP16 [T, K] -> Q8_0 SoA64 [ceil(T/64), K/32] Quantizer (128T, 0 LDS, 0 barriers, 0 B spill)
//    Measured on MI50: 30 VGPR, 20 SGPR, 0 B spill, 0.090 ms @ T=8192 K=2048.
// ============================================================================
__launch_bounds__(128, 4)
__global__ void gfx906_quant_f16_to_q8_soa64_kernel(
    const __half* __restrict__ X,
    uint8_t* __restrict__ dst,
    int T, int K) {
    const int kb = static_cast<int>(blockIdx.x);
    const int tt = static_cast<int>(blockIdx.y);
    const int nb = K >> 5;
    const int tid = static_cast<int>(threadIdx.x);   // 0..127
    const int r = tid >> 1;                          // 0..63
    const int seg = tid & 1;                         // 0 or 1
    const int tok = (tt << 6) + r;
    const bool valid = (tok < T);

    float v[16];
    float m = 0.0f;
    if (valid) {
        const __half* xp = X + static_cast<int64_t>(tok) * K + static_cast<int64_t>(kb) * 32 + seg * 16;
        const uint4 u0 = *reinterpret_cast<const uint4*>(xp);
        const uint4 u1 = *reinterpret_cast<const uint4*>(xp + 8);
        const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w[i]);
            const float a = __low2float(h2);
            const float b = __high2float(h2);
            v[2 * i + 0] = a;
            v[2 * i + 1] = b;
            m = fmaxf(m, fmaxf(fabsf(a), fabsf(b)));
        }
    }

    // Uniform EXEC across wave64 for DPP swap between seg=0 and seg=1
    const float m_peer = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0xb1, 0xf, 0xf, false));
    m = fmaxf(m, m_peer);

    uint8_t* tp = dst + (static_cast<size_t>(tt) * static_cast<size_t>(nb) + static_cast<size_t>(kb)) * kXSoaTileBytes;
    if (valid) {
        const bool ok = (m > 0.0f) && isfinite(m);
        const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = ok ? (127.0f / m) : 0.0f;
        uint4 q;
        q.x = q8_pack4(v[0], v[1], v[2], v[3], inv);
        q.y = q8_pack4(v[4], v[5], v[6], v[7], inv);
        q.z = q8_pack4(v[8], v[9], v[10], v[11], inv);
        q.w = q8_pack4(v[12], v[13], v[14], v[15], inv);
        if (seg == 0) {
            reinterpret_cast<float*>(tp)[r] = d;
            *reinterpret_cast<uint4*>(tp + 256u + static_cast<uint32_t>(r) * 16u) = q;
        } else {
            *reinterpret_cast<uint4*>(tp + 1280u + static_cast<uint32_t>(r) * 16u) = q;
        }
    } else {
        if (seg == 0) {
            reinterpret_cast<float*>(tp)[r] = 0.0f;
            *reinterpret_cast<uint4*>(tp + 256u + static_cast<uint32_t>(r) * 16u) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            *reinterpret_cast<uint4*>(tp + 1280u + static_cast<uint32_t>(r) * 16u) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Helper: load one 64-row x 1-K-block slice from W_soa64 or W_soa16 (100% coalesced per quarter-wave).
template <bool SOA16, bool LOAD_LO, bool LOAD_HI, bool LOAD_D>
__device__ __forceinline__ void load_w_tile64(
    const uint8_t* __restrict__ w_base,
    int row_base, int kb, int nb, int N, int l,
    uint4& q_lo, uint4& q_hi, uint16_t& d_raw) {
    if constexpr (!SOA16) {
        if (row_base < N) {
            const int rt64 = row_base >> 6;
            const uint8_t* tp = w_base + (static_cast<size_t>(rt64) * static_cast<size_t>(nb) + static_cast<size_t>(kb)) * kWSoaTileBytes;
            if constexpr (LOAD_D)  d_raw = *reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(l) * 2u);
            if constexpr (LOAD_LO) q_lo  = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(l) * 16u);
            if constexpr (LOAD_HI) q_hi  = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(l) * 16u);
        } else {
            if constexpr (LOAD_D)  d_raw = 0u;
            if constexpr (LOAD_LO) q_lo  = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (LOAD_HI) q_hi  = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        const int row = row_base + l;
        if (row < N) {
            const int n_kt = nb >> 2;
            const int rt16 = row >> 4;
            const int r16 = l & 15;
            const int kt = kb >> 2;
            const int k4 = kb & 3;
            const int lt = (k4 << 4) | r16;
            const uint8_t* tp = w_base + (static_cast<size_t>(rt16) * static_cast<size_t>(n_kt) + static_cast<size_t>(kt)) * kWSoaTileBytes;
            if constexpr (LOAD_D)  d_raw = *reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(lt) * 2u);
            if constexpr (LOAD_LO) q_lo  = *reinterpret_cast<const uint4*>(tp + 128u + static_cast<uint32_t>(lt) * 16u);
            if constexpr (LOAD_HI) q_hi  = *reinterpret_cast<const uint4*>(tp + 1152u + static_cast<uint32_t>(lt) * 16u);
        } else {
            if constexpr (LOAD_D)  d_raw = 0u;
            if constexpr (LOAD_LO) q_lo  = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (LOAD_HI) q_hi  = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// ============================================================================
// 2A. Primary Winner: BM=64 (tokens) x BN=128 (rows) x BK=64 (2 Q8_0 blocks/stage)
//     - Measured on MI50: 123-124 VGPR, 36 SGPR, 0 B spill, 27,648 B LDS, 29.0-30.0 TOP/s!
//     - Rolled bk_sub + rolled p loop keeps live VGPRs strictly bounded (0 B spill on LLVM AMDGPU).
// ============================================================================
template <bool SOA16>
__launch_bounds__(256, 2)
__global__ void gfx906_dense_q8_gemm_64x128_kernel(
    const uint8_t* __restrict__ X_soa,
    const uint8_t* __restrict__ W_soa,
    float* __restrict__ Y,
    int64_t ldy,
    int T, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 64, GROUP_M = 8;

    const int num_m = (T + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = static_cast<int>(blockIdx.x);
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid - group_id * num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;
    const int nb = K >> 5;
    const int num_ks = K / BK;
    if (num_ks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = q8_rfl(tid >> 6);
    const int l = tid & 63;

    // Bank-conflict-free quarter-wave 16x16 thread grid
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

    const uint8_t* const x_row_base = X_soa + static_cast<size_t>(bm) * static_cast<size_t>(nb) * kXSoaTileBytes;
    const int b_row_base = q8_rfl(block_n + (g >= 2 ? 64 : 0));
    const int b_row_lds = (g >= 2 ? 64 : 0) + l;
    const int b_k0 = q8_rfl((g & 1) ? 8 : 0);
    const int b_blk = q8_rfl(g & 1);
    const int a_k0 = q8_rfl(g * 4);
    const int a_blk = q8_rfl(g >> 1);

    uint4 pb_lo, pb_hi, pa_q;
    uint16_t pb_d = 0u;
    float pa_d = 0.0f;

    auto load_gmem = [&](int ks) {
        const int kb_b = ks * 2 + b_blk;
        load_w_tile64<SOA16, true, true, true>(W_soa, b_row_base, kb_b, nb, N, l, pb_lo, pb_hi, pb_d);
        const int kb_a = ks * 2 + a_blk;
        const uint8_t* xp = x_row_base + static_cast<size_t>(kb_a) * kXSoaTileBytes;
        if ((g & 1) == 0) {
            pa_d = reinterpret_cast<const float*>(xp)[l];
            pa_q = *reinterpret_cast<const uint4*>(xp + 256u + static_cast<uint32_t>(l) * 16u);
        } else {
            pa_q = *reinterpret_cast<const uint4*>(xp + 1280u + static_cast<uint32_t>(l) * 16u);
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
        As[buf][a_k0 + 0][l] = pa_q.x;
        As[buf][a_k0 + 1][l] = pa_q.y;
        As[buf][a_k0 + 2][l] = pa_q.z;
        As[buf][a_k0 + 3][l] = pa_q.w;
        if ((g & 1) == 0) {
            As_d[buf][a_blk][l] = pa_d;
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < num_ks; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < num_ks) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int k_base = bk_sub * 8;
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
                        ic[i][j] = q8_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };

            uint4 a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 0][a_off]);
            uint4 b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off0]);
            uint4 b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 0][b_off1]);
            uint4 a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 1][a_off]);
            uint4 b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off0]);
            uint4 b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 1][b_off1]);
            __builtin_amdgcn_sched_barrier(0);
            mac_step(a0_0, b0_0, b1_0, true);
            __builtin_amdgcn_sched_barrier(0);

            a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 2][a_off]);
            b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off0]);
            b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 2][b_off1]);
            __builtin_amdgcn_sched_barrier(0);
            mac_step(a0_1, b0_1, b1_1, false);
            __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + p + 1][a_off]);
                b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + p + 1][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + p + 1][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, false);
                __builtin_amdgcn_sched_barrier(0);

                a0_0 = *reinterpret_cast<const uint4*>(&As[buf][k_base + p + 2][a_off]);
                b0_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + p + 2][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + p + 2][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);
            }

            a0_1 = *reinterpret_cast<const uint4*>(&As[buf][k_base + 7][a_off]);
            b0_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off0]);
            b1_1 = *reinterpret_cast<const uint4*>(&Bs[buf][k_base + 7][b_off1]);
            __builtin_amdgcn_sched_barrier(0);
            mac_step(a0_0, b0_0, b1_0, false);
            __builtin_amdgcn_sched_barrier(0);

            const float4 sa0 = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb0 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off0]);
            const float4 sb1 = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off1]);
            __builtin_amdgcn_sched_barrier(0);
            mac_step(a0_1, b0_1, b1_1, false);
            __builtin_amdgcn_sched_barrier(0);

            const float sa[4] = {sa0.x, sa0.y, sa0.z, sa0.w};
            const float sb[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ks + 1 < num_ks) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    const int c0 = block_n + b_off0;
    const int c1 = block_n + b_off1;
    const bool align_ok = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((ldy & 3) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        if (r >= T) continue;
        float* yr = Y + static_cast<int64_t>(r) * ldy;
        if (c0 < N) {
            if (align_ok && c0 + 3 < N) {
                *reinterpret_cast<float4*>(yr + c0) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (c0 + j < N) yr[c0 + j] = acc[i][j];
            }
        }
        if (c1 < N) {
            if (align_ok && c1 + 3 < N) {
                *reinterpret_cast<float4*>(yr + c1) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (c1 + j < N) yr[c1 + j] = acc[i][4 + j];
            }
        }
    }
}

// ============================================================================
// 2B. Companion Small-Grid Kernel: BM=64 x BN=64 x BK=64 (4x4 per thread, 18.4 KB LDS, 3 blocks/CU!)
//     - Measured on MI50: 77-79 VGPRs, 40-41 SGPRs, 0 B spill -> 12 waves/CU (180 concurrent blocks)
//     - Eliminates wave-tail quantization on narrow N=512 or smaller T chunks!
// ============================================================================
template <bool SOA16>
__launch_bounds__(256, 3)
__global__ void gfx906_dense_q8_gemm_64x64_kernel(
    const uint8_t* __restrict__ X_soa,
    const uint8_t* __restrict__ W_soa,
    float* __restrict__ Y,
    int64_t ldy,
    int T, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64, GROUP_M = 8;

    const int num_m = (T + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = static_cast<int>(blockIdx.x);
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid - group_id * num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;
    const int nb = K >> 5;
    const int num_ks = K / BK;
    if (num_ks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g = q8_rfl(tid >> 6);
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

    const uint8_t* const x_row_base = X_soa + static_cast<size_t>(bm) * static_cast<size_t>(nb) * kXSoaTileBytes;
    const int k_sub = q8_rfl(g & 1);
    const int k0 = q8_rfl(k_sub * 8);

    uint4 pq0, pq1;
    float pd_f = 0.0f;
    uint16_t pd_h = 0u;

    auto load_gmem = [&](int ks) {
        const int kb = ks * 2 + k_sub;
        if (g < 2) {
            const uint8_t* xp = x_row_base + static_cast<size_t>(kb) * kXSoaTileBytes;
            pd_f = reinterpret_cast<const float*>(xp)[l];
            pq0  = *reinterpret_cast<const uint4*>(xp + 256u + static_cast<uint32_t>(l) * 16u);
            pq1  = *reinterpret_cast<const uint4*>(xp + 1280u + static_cast<uint32_t>(l) * 16u);
        } else {
            load_w_tile64<SOA16, true, true, true>(W_soa, block_n, kb, nb, N, l, pq0, pq1, pd_h);
        }
    };

    auto store_lds = [&](int buf) {
        if (g < 2) {
            As_d[buf][k_sub][l] = pd_f;
            As[buf][k0 + 0][l] = pq0.x; As[buf][k0 + 1][l] = pq0.y;
            As[buf][k0 + 2][l] = pq0.z; As[buf][k0 + 3][l] = pq0.w;
            As[buf][k0 + 4][l] = pq1.x; As[buf][k0 + 5][l] = pq1.y;
            As[buf][k0 + 6][l] = pq1.z; As[buf][k0 + 7][l] = pq1.w;
        } else {
            Bs_d[buf][k_sub][l] = __half2float(__ushort_as_half(pd_h));
            Bs[buf][k0 + 0][l] = pq0.x; Bs[buf][k0 + 1][l] = pq0.y;
            Bs[buf][k0 + 2][l] = pq0.z; Bs[buf][k0 + 3][l] = pq0.w;
            Bs[buf][k0 + 4][l] = pq1.x; Bs[buf][k0 + 5][l] = pq1.y;
            Bs[buf][k0 + 6][l] = pq1.z; Bs[buf][k0 + 7][l] = pq1.w;
        }
    };

    load_gmem(0);
    store_lds(0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int ks = 0; ks < num_ks; ++ks) {
        const int nxt = buf ^ 1;
        if (ks + 1 < num_ks) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
        for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
            const int kb0 = bk_sub * 8;
            int32_t ic[4][4];
            auto mac4 = [&](const uint4& av, const uint4& bv, bool first) {
                const int32_t a[4] = {static_cast<int32_t>(av.x), static_cast<int32_t>(av.y), static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
                const int32_t b[4] = {static_cast<int32_t>(bv.x), static_cast<int32_t>(bv.y), static_cast<int32_t>(bv.z), static_cast<int32_t>(bv.w)};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ic[i][j] = q8_sdot4(a[i], b[j], first ? 0 : ic[i][j]);
            };
            uint4 a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 0][a_off]);
            uint4 b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 0][b_off]);
            uint4 a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 1][a_off]);
            uint4 b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 1][b_off]);
            __builtin_amdgcn_sched_barrier(0);
            mac4(a_0, b_0, true);
            __builtin_amdgcn_sched_barrier(0);

            a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 2][a_off]);
            b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 2][b_off]);
            __builtin_amdgcn_sched_barrier(0);
            mac4(a_1, b_1, false);
            __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
            for (int p = 2; p < 6; p += 2) {
                a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + p + 1][a_off]);
                b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + p + 1][b_off]);
                __builtin_amdgcn_sched_barrier(0);
                mac4(a_0, b_0, false);
                __builtin_amdgcn_sched_barrier(0);

                a_0 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + p + 2][a_off]);
                b_0 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + p + 2][b_off]);
                __builtin_amdgcn_sched_barrier(0);
                mac4(a_1, b_1, false);
                __builtin_amdgcn_sched_barrier(0);
            }

            a_1 = *reinterpret_cast<const uint4*>(&As[buf][kb0 + 7][a_off]);
            b_1 = *reinterpret_cast<const uint4*>(&Bs[buf][kb0 + 7][b_off]);
            __builtin_amdgcn_sched_barrier(0);
            mac4(a_0, b_0, false);
            __builtin_amdgcn_sched_barrier(0);

            const float4 sa_v = *reinterpret_cast<const float4*>(&As_d[buf][bk_sub][a_off]);
            const float4 sb_v = *reinterpret_cast<const float4*>(&Bs_d[buf][bk_sub][b_off]);
            __builtin_amdgcn_sched_barrier(0);
            mac4(a_1, b_1, false);
            __builtin_amdgcn_sched_barrier(0);

            const float sa[4] = {sa_v.x, sa_v.y, sa_v.z, sa_v.w};
            const float sb[4] = {sb_v.x, sb_v.y, sb_v.z, sb_v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (ks + 1 < num_ks) {
            store_lds(nxt);
            __syncthreads();
            buf = nxt;
        }
    }

    const int c0 = block_n + b_off;
    if (c0 >= N) return;
    const bool vec_ok = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((ldy & 3) == 0) && (c0 + 3 < N);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = block_m + a_off + i;
        if (r >= T) continue;
        float* yp = Y + static_cast<int64_t>(r) * ldy + c0;
        if (vec_ok) {
            *reinterpret_cast<float4*>(yp) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) if (c0 + j < N) yp[j] = acc[i][j];
        }
    }
}

// ============================================================================
// 3. Feature gate & host launcher
// ============================================================================
inline bool dense_q8_gemm_enabled(bool dense_i8_on) {
    static const int cfg = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && std::atoi(be) != 0) return 0;
        if (const char* e = std::getenv("STRATA_GFX906_DENSE_Q8_GEMM"); e != nullptr && e[0] != '\0') {
            return e[0] == '0' ? 0 : 2;   // 0 = force off, 2 = force on
        }
        return 1;   // default: ON when STRATA_DENSE_I8 != 0
    }();
    if (cfg == 0) return false;
    if (cfg == 2) return true;
    return dense_i8_on;
}

inline bool launch_dense_q8_gemm(
    const uint16_t* X_f16,
    const uint8_t* W_soa,
    bool soa16,
    float* Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy,
    void* scratch, size_t scratch_bytes,
    hipStream_t stream) {
    if (!X_f16 || !W_soa || !Y || !scratch || T <= 0 || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W_soa) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) return false;
    if (soa16 ? ((N & 15) != 0) : ((N & 63) != 0)) return false;

#if defined(STRATA_HIP_GFX906)
    // Stage Q4-22 Pillar 4B: zero-LDS SGPR-activation SoA64 GEMM (36.3 TOP/s vs 30.0 TOP/s on wide N >= 2048).
    if (strata::prefill::gfx906_q8_sgpr::should_use_sgpr(T, N, K, soa16) &&
        strata::prefill::gfx906_q8_sgpr::launch_dense_q8_sgpr_gemm(
            X_f16, W_soa, Y, T, N, K, ldy, scratch, scratch_bytes, stream)) {
        return true;
    }
#endif

    const int64_t nb = K >> 5;
    const size_t tile_row_bytes = static_cast<size_t>(nb) * kXSoaTileBytes;
    if (scratch_bytes < tile_row_bytes) return false;

    const int64_t max_tt = static_cast<int64_t>(scratch_bytes / tile_row_bytes);
    int64_t slice_t = max_tt * 64;   // both 64x128 and 64x64 have BM=64!
    if (slice_t > T) slice_t = T;
    if (ldy <= 0) ldy = N;

    uint8_t* x_soa = static_cast<uint8_t*>(scratch);
    const __half* xh = reinterpret_cast<const __half*>(X_f16);

    for (int64_t t0 = 0; t0 < T; t0 += slice_t) {
        const int m = static_cast<int>(std::min<int64_t>(slice_t, T - t0));
        const int n_tt = (m + 63) >> 6;
        hipLaunchKernelGGL(
            gfx906_quant_f16_to_q8_soa64_kernel,
            dim3(static_cast<unsigned>(nb), static_cast<unsigned>(n_tt)),
            dim3(128), 0, stream,
            xh + t0 * K, x_soa, m, static_cast<int>(K));

        const int num_m = n_tt;
        const int num_n128 = (static_cast<int>(N) + 127) / 128;
        const int grid128 = num_m * num_n128;
        // Use 64x64 (3 blocks/CU = 180 slots) when 64x128 grid is under-occupied (< 240 blocks)
        if (grid128 < 240) {
            const unsigned grid64 = static_cast<unsigned>(num_m * ((static_cast<int>(N) + 63) / 64));
            if (!soa16) {
                hipLaunchKernelGGL(
                    (gfx906_dense_q8_gemm_64x64_kernel<false>),
                    dim3(grid64), dim3(256), 0, stream,
                    x_soa, W_soa, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            } else {
                hipLaunchKernelGGL(
                    (gfx906_dense_q8_gemm_64x64_kernel<true>),
                    dim3(grid64), dim3(256), 0, stream,
                    x_soa, W_soa, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            }
        } else {
            const unsigned grid = static_cast<unsigned>(grid128);
            if (!soa16) {
                hipLaunchKernelGGL(
                    (gfx906_dense_q8_gemm_64x128_kernel<false>),
                    dim3(grid), dim3(256), 0, stream,
                    x_soa, W_soa, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            } else {
                hipLaunchKernelGGL(
                    (gfx906_dense_q8_gemm_64x128_kernel<true>),
                    dim3(grid), dim3(256), 0, stream,
                    x_soa, W_soa, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            }
        }
    }
    return true;
}

}  // namespace strata::prefill::gfx906_q8

#endif  // defined(__HIPCC__)
