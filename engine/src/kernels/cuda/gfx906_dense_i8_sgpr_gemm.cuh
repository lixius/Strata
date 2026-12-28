// engine/src/kernels/cuda/gfx906_dense_i8_sgpr_gemm.cuh
// Stage Q4-22 Pillar 4B (MI50 gfx906): Zero-LDS SGPR-Activation Q8_0 SoA64 Prefill GEMM.
//
// Adapts pescheckit/mi50-engine Patch 28 (k_mmq_sg) directly onto Strata's in-place W_soa64
// layout (2,176 B/tile: half d[64] | qs_lo[64][16] | qs_hi[64][16]):
//   - Eliminates all 8 v_alignbyte_b32 instructions/superblock (d and qs are pre-separated in SoA64).
//   - 0 B LDS, 0 __syncthreads(), 84 VGPR / 100 SGPR (3 waves/SIMD = 12 waves/CU), 0 B spill.
//   - Activations loaded into SGPRs via s_load_dwordx16 + s_load_dwordx2 (row-major xq/xd in caller
//     scratch, +0 B extra VRAM), cutting VGPR/LDS toggle energy so MI50 holds higher clocks at 275W
//     (36.3 TOP/s vs 30.0 TOP/s on Stage Q4-15 64x128; +19.0% weighted across 110 Q8_0 SoA64 mats).
//   - Exact same int32 sdot4 + per-block f32 scale math as gfx906_dense_q8_gemm_64x128_kernel
//     (bit_diff = 0, exact_l2 = 0.00e+00).
//
// Feature gate:
//   STRATA_GFX906_DENSE_Q8_SGPR=0  opt-out back to Stage Q4-15 64x128 / 64x64 LDS GEMM.
//   STRATA_GFX906_DENSE_Q8_SGPR=1  default: active on SoA64 N >= 2048 with grid >= 60 blocks.
//   STRATA_GFX906_DENSE_Q8_SGPR=2  force SGPR on all SoA64 N >= 64 (for testing).
//   Auto-disabled under STRATA_BIT_EXACT=1.
#pragma once

#if defined(STRATA_HIP_GFX906) && defined(__HIPCC__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "gfx906_dense_i8_sgpr_asm.inc"

namespace strata::prefill::gfx906_q8_sgpr {

static constexpr uint32_t kWSoaTileBytes = 2176u;

__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return static_cast<uint32_t>(x & 0xff);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

// 1. Row-major FP16 [T, K] -> Q8_0 (xq [T, K] int8 + xd [T, K/32] float) quantizer.
//    128T, 27 VGPR, 32 SGPR, 0 B LDS, 0 barriers, 0 B spill; works for any T >= 1, K % 128 == 0.
__launch_bounds__(128, 4)
__global__ void gfx906_quant_f16_to_q8_row_kernel(
    const __half* __restrict__ X,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    int T, int K) {
    const int64_t hb_per_tok = K >> 4;   // K / 16 (even since K % 128 == 0)
    const int64_t total_hb = static_cast<int64_t>(T) * hb_per_tok;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    const bool valid = idx < total_hb;

    float v[16];
    float m = 0.0f;
    int64_t tok = 0, hb = 0;
    if (valid) {
        tok = idx / hb_per_tok;
        hb = idx - tok * hb_per_tok;
        const __half* xp = X + tok * K + hb * 16;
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

    // Even/odd lanes always belong to the same (tok, kb) pair because hb_per_tok is even.
    const float m_peer = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0xb1, 0xf, 0xf, false));
    m = fmaxf(m, m_peer);

    if (valid) {
        const bool ok = (m > 0.0f) && isfinite(m);
        const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = ok ? (127.0f / m) : 0.0f;
        uint4 q;
        q.x = pack4_i8(v[0], v[1], v[2], v[3], inv);
        q.y = pack4_i8(v[4], v[5], v[6], v[7], inv);
        q.z = pack4_i8(v[8], v[9], v[10], v[11], inv);
        q.w = pack4_i8(v[12], v[13], v[14], v[15], inv);
        *reinterpret_cast<uint4*>(xq + tok * K + hb * 16) = q;
        if ((hb & 1) == 0) {
            xd[tok * (K >> 5) + (hb >> 1)] = d;
        }
    }
}

// 2. Zero-LDS SGPR-Activation Q8_0 SoA64 GEMM: BM=32 tokens x BN=256 rows (4 Wave64s x 64 rows).
//    84 VGPR, 100 SGPR, 0 B LDS, 0 B spill; requires N % 64 == 0, K % 128 == 0, K >= 128.
__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(3, 3)))
gfx906_dense_q8_sgpr_gemm_kernel(
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    const uint8_t* __restrict__ W_soa,
    float* __restrict__ Y,
    int64_t ldy,
    int T, int N, int K) {
#if defined(__gfx906__)
    constexpr int TB = 32;
    constexpr int GM = 8;

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;

    // Swizzled block order: groups of GM=8 row-blocks keep 2048 rows of weights + activations L2-hot.
    const int L = blockIdx.x + blockIdx.y * gridDim.x;
    const int per = GM * gridDim.x;
    const int grp = L / per;
    const int rem = L - grp * per;
    const int gm = min(GM, static_cast<int>(gridDim.y) - grp * GM);
    const int rb = grp * GM + (rem % gm);
    const int tt = rem / gm;

    const int n0 = __builtin_amdgcn_readfirstlane((rb * 4 + wave) * 64);
    const int t0 = __builtin_amdgcn_readfirstlane(tt * TB);
    const int nt = __builtin_amdgcn_readfirstlane(min(TB, T - t0));
    if (n0 >= N || nt <= 0) return;

    const int rt64 = n0 >> 6;
    const int nb = K >> 5;
    const uint32_t ns = static_cast<uint32_t>(K >> 6);   // even, >= 2 (K % 128 == 0)

    typedef int i4v __attribute__((ext_vector_type(4)));
    const uint64_t wa = reinterpret_cast<uint64_t>(W_soa);
    const i4v rw = {static_cast<int>(static_cast<uint32_t>(wa)),
                    static_cast<int>(static_cast<uint32_t>(wa >> 32)),
                    -1, 0x00020000};

    const uint32_t woq = 128u + 16u * static_cast<uint32_t>(lane);
    const uint32_t wod = 2u * static_cast<uint32_t>(lane);
    uint32_t sw = static_cast<uint32_t>(static_cast<size_t>(rt64) * static_cast<size_t>(nb) * kWSoaTileBytes);
    const uint32_t swl = sw + (ns - 1u) * 4352u;
    uint32_t cnt = ns;

    const uint64_t yq = reinterpret_cast<uint64_t>(xq + static_cast<size_t>(t0) * static_cast<size_t>(K));
    const uint64_t yd = reinterpret_cast<uint64_t>(xd + static_cast<size_t>(t0) * static_cast<size_t>(nb));
    const uint32_t kq = static_cast<uint32_t>(K);
    const uint32_t kd = static_cast<uint32_t>(K >> 3);   // (K / 32) * 4 bytes
    uint32_t koq = 0u, kod = 0u;
    uint32_t oqm = static_cast<uint32_t>(nt - 1) * kq;
    uint32_t odm = static_cast<uint32_t>(nt - 1) * kd;
    uint32_t oq, od;

    const uint32_t ptb = static_cast<uint32_t>(min(lane & 31, nt - 1)) * kq;
    const uint32_t ptm = ptb + static_cast<uint32_t>(K - 64);

    float acc[TB] = {};
    GFX906_Q8_SGPR_GEMM_ASM(acc);

    const int n = n0 + lane;
    float* yp = Y + static_cast<int64_t>(t0) * ldy + n;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (t < nt) yp[static_cast<int64_t>(t) * ldy] = acc[t];
    }
#else
    (void) xq; (void) xd; (void) W_soa; (void) Y; (void) ldy; (void) T; (void) N; (void) K;
#endif
}

// 3. Feature gate & launcher
inline int dense_q8_sgpr_mode() {
    static const int cfg = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && std::atoi(be) != 0) return 0;
        if (const char* e = std::getenv("STRATA_GFX906_DENSE_Q8_SGPR"); e != nullptr && e[0] != '\0') {
            return std::atoi(e);
        }
        return 1;   // default ON
    }();
    return cfg;
}

inline bool should_use_sgpr(int64_t T, int64_t N, int64_t K, bool soa16) {
    if (soa16 || T <= 0 || K < 128 || (K & 127) != 0) return false;
    const int mode = dense_q8_sgpr_mode();
    if (mode <= 0) return false;
    if (mode >= 2) return N >= 64 && (N & 63) == 0;
    if (N < 2048 || (N & 63) != 0) return false;
    // Require at least 60 blocks (1 blk/CU across MI50's 60 CUs) so tiny-T stays on 64x64.
    const int64_t grid_sgpr = ((T + 31) / 32) * ((N + 255) / 256);
    return grid_sgpr >= 60;
}

inline bool launch_dense_q8_sgpr_gemm(
    const uint16_t* X_f16,
    const uint8_t* W_soa,
    float* Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy,
    void* scratch, size_t scratch_bytes,
    hipStream_t stream) {
    if (!X_f16 || !W_soa || !Y || !scratch || T <= 0 || N < 64 || (N & 63) != 0 || K < 128 || (K & 127) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(X_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W_soa) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(N >> 6) * static_cast<size_t>(K >> 5) * kWSoaTileBytes;
    if (w_bytes >= (1ull << 32)) return false;
    if (ldy <= 0) ldy = N;

    // Scratch per token: K bytes (xq) + K/8 bytes (xd), plus 64 B alignment padding between xq and xd.
    const size_t per_tok = static_cast<size_t>(K) + static_cast<size_t>(K >> 3);
    if (scratch_bytes < per_tok + 64u) return false;
    int64_t slice_t = static_cast<int64_t>((scratch_bytes - 64u) / per_tok);
    // Keep t*K strictly < 2 GiB for 32-bit offsets and align slice_t to 32 tokens when > 32.
    const int64_t max_off_t = (1ll << 30) / K;
    slice_t = std::min(slice_t, max_off_t);
    if (slice_t > 32) slice_t &= ~31ll;
    if (slice_t <= 0) return false;

    const __half* xh = reinterpret_cast<const __half*>(X_f16);
    uint8_t* base = static_cast<uint8_t*>(scratch);

    for (int64_t t0 = 0; t0 < T; t0 += slice_t) {
        const int m = static_cast<int>(std::min<int64_t>(slice_t, T - t0));
        const size_t xq_bytes = (static_cast<size_t>(m) * static_cast<size_t>(K) + 63u) & ~63ull;
        int8_t* xq = reinterpret_cast<int8_t*>(base);
        float* xd = reinterpret_cast<float*>(base + xq_bytes);

        const int64_t total_hb = static_cast<int64_t>(m) * (K >> 4);
        const unsigned qgrid = static_cast<unsigned>((total_hb + 127) / 128);
        hipLaunchKernelGGL(
            gfx906_quant_f16_to_q8_row_kernel,
            dim3(qgrid), dim3(128), 0, stream,
            xh + t0 * K, xq, xd, m, static_cast<int>(K));

        const dim3 ggrid(static_cast<unsigned>((m + 31) / 32), static_cast<unsigned>((N + 255) / 256));
        hipLaunchKernelGGL(
            gfx906_dense_q8_sgpr_gemm_kernel,
            ggrid, dim3(256), 0, stream,
            xq, xd, W_soa, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
    }
    return true;
}

}  // namespace strata::prefill::gfx906_q8_sgpr

#endif  // STRATA_HIP_GFX906 && __HIPCC__
