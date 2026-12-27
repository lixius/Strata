// engine/src/kernels/cuda/gfx906_dense_w4a4_gemm.cuh
// Stage Q4-21 Pillar 2 (Scope 3): Opt-In MI50 (gfx906) On-the-Fly FWHT-64 * D_64 + Q4_0_SOA64 BLK=32
// sdot8 (v_dot8_i32_i4) Dense Q8_0 Prefill GEMM (+0 B permanent VRAM; reuses Gemm::scratch_!).
//
// Operates on existing in-place Q8_0 SoA64 (or SoA16) weights with ZERO permanent VRAM overhead:
//   1. `gfx906_q8_soa_to_fwht_q40_kernel<SOA16>`: 100% coalesced on-the-fly Q8_0 -> FWHT-64 Q4_0_SOA64
//      into `Gemm::scratch_` (`0.5625 B/weight`, 13.3 KB LDS, 0 B spill, ~25 us per matrix!).
//   2. `gfx906_fwht_q40_quant_f16_kernel`: Zero-LDS Wave64 FWHT-64 * D_64 FP16 -> `PfTile32` (BLK_A=32).
//   3. `gfx906_dense_w4a4_gemm_128x128_kernel` (1 blk/CU, ~64 TOP/s) + `64x128_kernel` (2 blk/CU, ~58 TOP/s)
//      with strict 0 B spill (reuses proven Track C `v_dot8_i32_i4` + `v_mad_i32_i24` pipeline).
//
// Feature gate (OPT-IN, DEFAULT OFF):
//   STRATA_GFX906_DENSE_PF_W4A4=0  OFF (default; keeps lossless W8A8 `gfx906_dense_i8_gemm.cuh`)
//   STRATA_GFX906_DENSE_PF_W4A4=1  ON for SoA64 matrices with N >= 512, K >= 512 (skips tiny N=32 GDN a/b gates)
//   STRATA_GFX906_DENSE_PF_W4A4=2  ON for large SoA64 matrices with N >= 1024, K >= 1024 (excludes QSA k/v & shexp 512)
//   STRATA_GFX906_DENSE_PF_W4A4=3  ON for all SoA64 + SoA16 matrices with K >= 256 (ablation only)
//   Auto-disabled under `STRATA_BIT_EXACT=1`.
#pragma once

#if defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)

#include "gfx906_fwht_q40_common.cuh"

namespace strata::prefill::gfx906_dense_w4a4 {

using namespace strata::kernels::gfx906_fwht_q40;

static constexpr uint32_t kQ8SoaTileBytes = 2176u;

inline int dense_w4a4_mode() noexcept {
    static const int mode = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && be[0] == '1') return 0;
        const char* v = std::getenv("STRATA_GFX906_DENSE_PF_W4A4");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        if (v[0] == '3') return 3;
        return 1;
    }();
    return mode;
}

inline int dense_w4a4_blk() noexcept {
    static const int blk = [] {
        const char* v = std::getenv("STRATA_GFX906_DENSE_W4A4_BLK");
        if (v != nullptr && std::atoi(v) == 256) return 256;
        return 32;
    }();
    return blk;
}

inline bool dense_w4a4_takes(bool soa16, int64_t T, int64_t N, int64_t K) noexcept {
    const int m = dense_w4a4_mode();
    if (m <= 0) return false;
    if (T < 64 || K < 256 || (K & 255) != 0) return false;
    if (soa16) {
        if (m < 3) return false;
        return (N & 15) == 0 && N >= 64;
    }
    if ((N & 63) != 0) return false;
    if (m == 2) return (N >= 1024 && K >= 1024);
    return (N >= 512 && K >= 512);
}

// ============================================================================
// 1. On-the-Fly Q8_0 (SoA64 / SoA16) -> FWHT-64 * D_64 Q4_0_SOA64 Repack Kernel
//    Grid: dim3(nu = K/256, n_rb = (N+63)/64), Block: dim3(256) (4 Wave64s)
//    LDS: 18,944 B (3 blk/CU), 100% coalesced reads & writes, strict 0 B spill!
//    Pads tail rows (N % 64 != 0) with 0 so every output tile is a full 9,216 B Q4_0_SOA64 tile!
// ============================================================================
template <bool SOA16>
__launch_bounds__(256, 3)
__global__ void gfx906_q8_soa_to_fwht_q40_kernel(
    const uint8_t* __restrict__ W_q8,
    uint8_t* __restrict__ W_q40,
    int N, int K) {
    const int u    = fw40_rfl(static_cast<int>(blockIdx.x));
    const int rb   = fw40_rfl(static_cast<int>(blockIdx.y));
    const int nu   = fw40_rfl(K >> 8);
    const int nb   = fw40_rfl(K >> 5);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = fw40_rfl(tid >> 6);   // 0..3
    const int lane = tid & 63;             // 0..63
    const int row_base = rb << 6;

    __shared__ __align__(16) float    sm_w[64][68];    // 17,408 B (16B-aligned rows, 0 conflicts!)
    __shared__ __align__(16) uint32_t sm_qs[2][64][4]; //  2,048 B (coalesced uint4 store)
    __shared__ __align__(16) uint16_t sm_d[2][64];     //    256 B

    uint8_t* const dst_tile = W_q40 + (static_cast<size_t>(rb) * static_cast<size_t>(nu) + static_cast<size_t>(u)) * kQ40SoaFullTileB;

    // 4 phases of 64 weights (2 Q8_0 blocks per phase -> 1 FWHT-64 block -> 2 Q4_0 sub-blocks)
#pragma nounroll
    for (int s = 0; s < 4; ++s) {
        // Coalesced load of 64 rows x 64 weights (2 Q8_0 blocks: kb0 = u*8 + 2*s, kb1 = kb0 + 1)
        // Wave 0: kb0 lo (0..15), Wave 1: kb0 hi (16..31), Wave 2: kb1 lo (32..47), Wave 3: kb1 hi (48..63)
        {
            const int lp = fw40_pin_v(lane);
            const int kb = u * 8 + s * 2 + (wave >> 1);
            const int hi = wave & 1;
            const int row = row_base + lp;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            float d  = 0.0f;
            if (row < N) {
                if constexpr (!SOA16) {
                    const uint8_t* tp = W_q8 + (static_cast<size_t>(rb) * static_cast<size_t>(nb) + static_cast<size_t>(kb)) * kQ8SoaTileBytes;
                    d  = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(lp) * 2u)));
                    qv = *reinterpret_cast<const uint4*>(tp + (hi ? 1152u : 128u) + static_cast<uint32_t>(lp) * 16u);
                } else {
                    const int n_kt = nb >> 2;
                    const int rt16 = row >> 4;
                    const int r16  = lp & 15;
                    const int kt   = kb >> 2;
                    const int k4   = kb & 3;
                    const int lt   = (k4 << 4) | r16;
                    const uint8_t* tp = W_q8 + (static_cast<size_t>(rt16) * static_cast<size_t>(n_kt) + static_cast<size_t>(kt)) * kQ8SoaTileBytes;
                    d  = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(tp + static_cast<uint32_t>(lt) * 2u)));
                    qv = *reinterpret_cast<const uint4*>(tp + (hi ? 1152u : 128u) + static_cast<uint32_t>(lt) * 16u);
                }
            }
            const int k_base = wave * 16;
            const uint32_t ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t xw = ws[w];
                sm_w[lp][k_base + w * 4 + 0] = static_cast<float>(static_cast<int8_t>(xw & 0xFFu)) * d;
                sm_w[lp][k_base + w * 4 + 1] = static_cast<float>(static_cast<int8_t>((xw >> 8) & 0xFFu)) * d;
                sm_w[lp][k_base + w * 4 + 2] = static_cast<float>(static_cast<int8_t>((xw >> 16) & 0xFFu)) * d;
                sm_w[lp][k_base + w * 4 + 3] = static_cast<float>(static_cast<int8_t>((xw >> 24) & 0xFFu)) * d;
            }
        }
        __syncthreads();

        // Each Wave64 transforms 8 rows simultaneously (2 iterations -> 16 rows/wave, ZERO ds_bpermute!)
        {
            const int lp = fw40_pin_v(lane);
            const int r8 = lp >> 3;
            const int b  = lp & 7;
            const int sub = b >> 2;
            const int w4  = b & 3;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r = wave * 16 + it * 8 + r8;
                const float4 f0 = *reinterpret_cast<const float4*>(&sm_w[r][b * 8 + 0]);
                const float4 f1 = *reinterpret_cast<const float4*>(&sm_w[r][b * 8 + 4]);
                float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                uint32_t word;
                float d;
                fw40_quant_8x8_q40(v, b, word, d);
                sm_qs[sub][r][w4] = word;
                if (w4 == 0) sm_d[sub][r] = __half_as_ushort(__float2half_rn(d));
            }
        }
        __syncthreads();

        // Coalesced global stores of qs[2*s + 0..1][0..63] and d2[s][0..63]
        {
            const int lp = fw40_pin_v(lane);
            if (wave < 2) {
                *reinterpret_cast<uint4*>(dst_tile + (static_cast<uint32_t>(s * 2 + wave) * 64u + static_cast<uint32_t>(lp)) * 16u) =
                    *reinterpret_cast<const uint4*>(&sm_qs[wave][lp][0]);
            } else if (wave == 2) {
                const uint32_t d2w = static_cast<uint32_t>(sm_d[0][lp]) | (static_cast<uint32_t>(sm_d[1][lp]) << 16);
                *reinterpret_cast<uint32_t*>(dst_tile + 8192u + (static_cast<uint32_t>(s) * 64u + static_cast<uint32_t>(lp)) * 4u) = d2w;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Zero-LDS Wave64 FWHT-64 * D_64 FP16 -> PfTile32 (BLK_A = 32) Quantizer
//    Grid: dim3(M_pad / 4, nu), Block: dim3(256) (4 Wave64s -> 4 tokens/CTA)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void gfx906_fwht_q40_quant_f16_kernel(
    const __half* __restrict__ X,
    PfTile32* __restrict__ dst_tiles,
    int M, int K) {
    const int n_mt  = (M + 63) >> 6;
    const int M_pad = n_mt << 6;
    const int tok   = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int u     = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x) & 63;
    if (tok >= M_pad) return;

    const int nu = K >> 8;
    const int bm = tok >> 6;
    const int r  = tok & 63;
    const bool valid = (tok < M);
    const __half* xp = valid ? (X + static_cast<int64_t>(tok) * K + static_cast<int64_t>(u) * 256) : nullptr;
    PfTile32& tile = dst_tiles[static_cast<size_t>(bm) * static_cast<size_t>(nu) + static_cast<size_t>(u)];

    float v_raw[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        v_raw[s] = valid ? __half2float(xp[s * 64 + lane]) : 0.0f;
    }
    fw40_quant_tok_to_pftile32(v_raw, lane, tile, r);
}

__launch_bounds__(256, 4)
__global__ void gfx906_fwht_q40_quant_f16_b256_kernel(
    const __half* __restrict__ X,
    PfTile256* __restrict__ dst_tiles,
    int M, int K) {
    const int n_mt  = (M + 63) >> 6;
    const int M_pad = n_mt << 6;
    const int tok   = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int u     = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x) & 63;
    if (tok >= M_pad) return;

    const int nu = K >> 8;
    const int bm = tok >> 6;
    const int r  = tok & 63;
    const bool valid = (tok < M);
    const __half* xp = valid ? (X + static_cast<int64_t>(tok) * K + static_cast<int64_t>(u) * 256) : nullptr;
    PfTile256& tile = dst_tiles[static_cast<size_t>(bm) * static_cast<size_t>(nu) + static_cast<size_t>(u)];

    float v_raw[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        v_raw[s] = valid ? __half2float(xp[s * 64 + lane]) : 0.0f;
    }
    fw40_quant_tok_to_pftile256(v_raw, lane, tile, r);
}

// ============================================================================
// 3A. Dense W4A4 GEMM: BM=64 x BN=128 x BK=128 (2 blk/CU, <= 32 KB LDS, 0 B spill)
//     W_q40 is padded to ceil(N/64) full 9,216 B tiles -> 100% uniform fast path!
// ============================================================================
__launch_bounds__(256, 2)
__global__ void gfx906_dense_w4a4_gemm_64x128_kernel(
    const PfTile32* __restrict__ A_tiles,
    const uint8_t* __restrict__ W_q40,
    float* __restrict__ Y,
    int64_t ldy, int M, int N, int K) {
    constexpr int BM = 64, BN = 128, GROUP_M = 8;
    const int num_m        = fw40_rfl((M + BM - 1) / BM);
    const int num_n        = fw40_rfl((N + BN - 1) / BN);
    const int pid          = fw40_rfl(static_cast<int>(blockIdx.x));
    const int num_in_group = fw40_rfl(GROUP_M * num_n);
    const int group_id     = fw40_rfl(pid / num_in_group);
    const int first_m      = fw40_rfl(group_id * GROUP_M);
    const int group_size_m = fw40_rfl(min(num_m - first_m, GROUP_M));
    const int in_group     = fw40_rfl(pid - group_id * num_in_group);
    const int bm           = fw40_rfl(first_m + (in_group % group_size_m));
    const int bn           = fw40_rfl(in_group / group_size_m);

    const int nu = fw40_rfl(K >> 8);
    if (nu <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g   = fw40_rfl(tid >> 6);
    const int l   = tid & 63;

    const int lp_h   = fw40_pin_v(l);
    const int a_off  = ((g << 2) | (((lp_h >> 5) & 1) << 1) | ((lp_h >> 3) & 1)) * 4;
    const int b_off0 = ((((lp_h >> 4) & 1) << 3) | (lp_h & 7)) * 4;
    const int b_off1 = b_off0 + 64;

    __shared__ SmemFw40_64x128 sm;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_rb = fw40_rfl((N + 63) >> 6);
    const int rb0  = fw40_rfl(bn * 2 + 0);
    const int rb1  = fw40_rfl(min(bn * 2 + 1, n_rb - 1));
    const bool has_rb1 = fw40_rfl((bn * 2 + 1) < n_rb);

    const PfTile32* const a_row_base = A_tiles + static_cast<size_t>(bm) * static_cast<size_t>(nu);
    const uint8_t*  const w0_base    = W_q40 + static_cast<size_t>(rb0) * static_cast<size_t>(nu) * kQ40SoaFullTileB;
    const uint8_t*  const w1_base    = W_q40 + static_cast<size_t>(rb1) * static_cast<size_t>(nu) * kQ40SoaFullTileB;

    uint4 pa, pb0, pb1;
    uint32_t psc[4] = {0u, 0u, 0u, 0u};
    uint32_t stash0 = 0u, stash1 = 0u;

    auto load_g = [&] FW40_AI (int u, int half) {
        const uint32_t j_idx = static_cast<uint32_t>((half << 2) | g);
        const uint32_t lp    = static_cast<uint32_t>(fw40_pin_v(l));
        const uint32_t q_off = (j_idx * 64u + lp) * 16u;
        Fw40GPtr ap  = fw40_uniform_gptr(reinterpret_cast<const uint8_t*>(a_row_base + u));
        Fw40GPtr wp0 = fw40_uniform_gptr(w0_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        Fw40GPtr wp1 = fw40_uniform_gptr(w1_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        const fw40_u32x4a16 av  = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(ap  + q_off);
        const fw40_u32x4a16 wv0 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp0 + q_off);
        pa  = make_uint4(av[0],  av[1],  av[2],  av[3]);
        pb0 = make_uint4(wv0[0], wv0[1], wv0[2], wv0[3]);
        if (has_rb1) {
            const fw40_u32x4a16 wv1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp1 + q_off);
            pb1 = make_uint4(wv1[0], wv1[1], wv1[2], wv1[3]);
        } else {
            pb1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (half == 0) {
            if (g < 2) {
                if (g == 0 || has_rb1) {
                    Fw40GPtr wp = (g == 0) ? wp0 : wp1;
                    const uint32_t d_off = 8192u + lp * 4u;
                    psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 0u);
                    psc[1] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 256u);
                    psc[2] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 512u);
                    psc[3] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 768u);
                } else {
                    psc[0] = psc[1] = psc[2] = psc[3] = 0u;
                }
            } else if (g == 2) {
                psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(ap + 8192u + lp * 4u);
                const fw40_u32x2a8 q2 = *reinterpret_cast<const FW40_AS1 fw40_u32x2a8*>(ap + 8448u + lp * 8u);
                psc[1] = q2[0]; psc[2] = q2[1];
            }
        }
    };

    auto store_s = [&] FW40_AI (int buf, int u, bool is_half0) {
        const int lp = fw40_pin_v(l);
        const int k0 = g * 4;
        sm.As[buf][k0 + 0][lp]      = pa.x;  sm.As[buf][k0 + 1][lp]      = pa.y;
        sm.As[buf][k0 + 2][lp]      = pa.z;  sm.As[buf][k0 + 3][lp]      = pa.w;
        sm.Bs[buf][k0 + 0][lp]      = pb0.x; sm.Bs[buf][k0 + 1][lp]      = pb0.y;
        sm.Bs[buf][k0 + 2][lp]      = pb0.z; sm.Bs[buf][k0 + 3][lp]      = pb0.w;
        sm.Bs[buf][k0 + 0][64 + lp] = pb1.x; sm.Bs[buf][k0 + 1][64 + lp] = pb1.y;
        sm.Bs[buf][k0 + 2][64 + lp] = pb1.z; sm.Bs[buf][k0 + 3][64 + lp] = pb1.w;

        if (is_half0) {
            const int ubuf = u & 1;
            if (g < 2) {
                const int col = (g == 0) ? lp : (64 + lp);
                float db;
                int32_t  mw_lo[4];
                uint32_t mw_hi_pk[2];
                fw40_pack_mw_from_d2(psc, db, mw_lo, mw_hi_pk);
                sm.Bs_db[ubuf][col] = db;
                sm.Bs_mw[0][0][col] = mw_lo[0]; sm.Bs_mw[0][1][col] = mw_lo[1];
                sm.Bs_mw[0][2][col] = mw_lo[2]; sm.Bs_mw[0][3][col] = mw_lo[3];
                stash0 = mw_hi_pk[0]; stash1 = mw_hi_pk[1];
            } else if (g == 2) {
                sm.As_db[ubuf][lp] = __uint_as_float(psc[0]);
                sm.As_ma[0][0][lp] = static_cast<int32_t>((psc[1] >>  0) & 0xFFu);
                sm.As_ma[0][1][lp] = static_cast<int32_t>((psc[1] >>  8) & 0xFFu);
                sm.As_ma[0][2][lp] = static_cast<int32_t>((psc[1] >> 16) & 0xFFu);
                sm.As_ma[0][3][lp] = static_cast<int32_t>((psc[1] >> 24) & 0xFFu);
                stash0             = psc[2];
            }
        } else {
            if (g < 2) {
                const int col = (g == 0) ? lp : (64 + lp);
                sm.Bs_mw[1][0][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 & 0xFFFFu));
                sm.Bs_mw[1][1][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 >> 16));
                sm.Bs_mw[1][2][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 & 0xFFFFu));
                sm.Bs_mw[1][3][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 >> 16));
            } else if (g == 2) {
                sm.As_ma[1][0][lp] = static_cast<int32_t>((stash0 >>  0) & 0xFFu);
                sm.As_ma[1][1][lp] = static_cast<int32_t>((stash0 >>  8) & 0xFFu);
                sm.As_ma[1][2][lp] = static_cast<int32_t>((stash0 >> 16) & 0xFFu);
                sm.As_ma[1][3][lp] = static_cast<int32_t>((stash0 >> 24) & 0xFFu);
            }
        }
    };

    load_g(0, 0);
    store_s(0, 0, true);
    __syncthreads();

#pragma nounroll
    for (int u = 0; u < nu; ++u) {
        const int ubuf = u & 1;
        int32_t itot[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) itot[i][j] = 0;

        auto run_half_sub32 = [&] FW40_AI (int buf) {
#pragma nounroll
            for (int sub4 = 0; sub4 < 4; ++sub4) {
                const int k_sub = sub4 * 4;
                auto run_half_n = [&] FW40_AI (int b_off_h, int j_base) {
                    int32_t iacc[4][4];
                    auto mac4 = [&] FW40_AI (const uint4& av, const uint4& bv, bool first) {
                        const int32_t a[4] = {static_cast<int32_t>(av.x), static_cast<int32_t>(av.y), static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
                        const int32_t b[4] = {static_cast<int32_t>(bv.x), static_cast<int32_t>(bv.y), static_cast<int32_t>(bv.z), static_cast<int32_t>(bv.w)};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                iacc[i][j] = first ? fw40_sdot8_0(a[i], b[j]) : fw40_sdot8(a[i], b[j], iacc[i][j]);
                    };

                    uint4 a0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 0][a_off]);
                    uint4 b0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 0][b_off_h]);
                    uint4 a1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 1][a_off]);
                    uint4 b1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 1][b_off_h]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4(a0, b0, true);
                    __builtin_amdgcn_sched_barrier(0);

                    a0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 2][a_off]);
                    b0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 2][b_off_h]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4(a1, b1, false);
                    __builtin_amdgcn_sched_barrier(0);

                    a1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 3][a_off]);
                    b1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 3][b_off_h]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4(a0, b0, false);
                    __builtin_amdgcn_sched_barrier(0);

                    const int4 mw_v = *reinterpret_cast<const int4*>(&sm.Bs_mw[buf][sub4][b_off_h]);
                    const int4 ma_v = *reinterpret_cast<const int4*>(&sm.As_ma[buf][sub4][a_off]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4(a1, b1, false);
                    __builtin_amdgcn_sched_barrier(0);

                    const int32_t mw[4] = {mw_v.x, mw_v.y, mw_v.z, mw_v.w};
                    const int32_t ma[4] = {ma_v.x, ma_v.y, ma_v.z, ma_v.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            itot[i][j_base + j] = fw40_mad24(fw40_mul24(ma[i], mw[j]), iacc[i][j], itot[i][j_base + j]);
                    __builtin_amdgcn_sched_barrier(0);
                };
                run_half_n(b_off0, 0);
                run_half_n(b_off1, 4);
            }
        };

        load_g(u, 1);
        __builtin_amdgcn_sched_barrier(0);
        run_half_sub32(0);
        store_s(1, u, false);
        __syncthreads();

        if (u + 1 < nu) load_g(u + 1, 0);
        __builtin_amdgcn_sched_barrier(0);
        run_half_sub32(1);

        const float4 dA_v = *reinterpret_cast<const float4*>(&sm.As_db[ubuf][a_off]);
        const float4 dW0  = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off0]);
        const float4 dW1  = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off1]);
        const float sa[4] = {dA_v.x, dA_v.y, dA_v.z, dA_v.w};
        const float sw[8] = {dW0.x, dW0.y, dW0.z, dW0.w, dW1.x, dW1.y, dW1.z, dW1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = fmaf(sa[i] * sw[j], static_cast<float>(itot[i][j]), acc[i][j]);

        if (u + 1 < nu) {
            store_s(0, u + 1, true);
            __syncthreads();
        }
    }

    const int m0 = bm * BM + a_off;
    const int n0 = bn * BN + b_off0;
    const int n1 = n0 + 64;
    const bool align_ok = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((ldy & 3) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + i;
        if (r >= M) continue;
        float* yr = Y + static_cast<int64_t>(r) * ldy;
        if (n0 < N) {
            if (align_ok && n0 + 3 < N) *reinterpret_cast<float4*>(yr + n0) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (n0 + j < N) yr[n0 + j] = acc[i][j];
            }
        }
        if (n1 < N) {
            if (align_ok && n1 + 3 < N) *reinterpret_cast<float4*>(yr + n1) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            else {
#pragma unroll
                for (int j = 0; j < 4; ++j) if (n1 + j < N) yr[n1 + j] = acc[i][4 + j];
            }
        }
    }
}

// ============================================================================
// 3B. High-Arithmetic-Intensity Dense W4A4 GEMM: BM=128 x BN=128 x BK=128 (1 blk/CU, 0 B spill)
// ============================================================================
__launch_bounds__(256, 1)
__global__ void gfx906_dense_w4a4_gemm_128x128_kernel(
    const PfTile32* __restrict__ A_tiles,
    const uint8_t* __restrict__ W_q40,
    float* __restrict__ Y,
    int64_t ldy, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, GROUP_M = 4;
    const int num_m        = fw40_rfl((M + BM - 1) / BM);
    const int num_n        = fw40_rfl((N + BN - 1) / BN);
    const int pid          = fw40_rfl(static_cast<int>(blockIdx.x));
    const int num_in_group = fw40_rfl(GROUP_M * num_n);
    const int group_id     = fw40_rfl(pid / num_in_group);
    const int first_m      = fw40_rfl(group_id * GROUP_M);
    const int group_size_m = fw40_rfl(min(num_m - first_m, GROUP_M));
    const int in_group     = fw40_rfl(pid - group_id * num_in_group);
    const int bm           = fw40_rfl(first_m + (in_group % group_size_m));
    const int bn           = fw40_rfl(in_group / group_size_m);

    const int nu = fw40_rfl(K >> 8);
    if (nu <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g   = fw40_rfl(tid >> 6);
    const int l   = tid & 63;

    const int lp_h   = fw40_pin_v(l);
    const int a_off0 = ((g << 2) | (((lp_h >> 5) & 1) << 1) | ((lp_h >> 3) & 1)) * 4;
    const int a_off1 = a_off0 + 64;
    const int b_off0 = ((((lp_h >> 4) & 1) << 3) | (lp_h & 7)) * 4;
    const int b_off1 = b_off0 + 64;

    __shared__ SmemFw40_128x128 sm;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_mt    = fw40_rfl((M + 63) >> 6);
    const int am0     = fw40_rfl(bm * 2 + 0);
    const int am1     = fw40_rfl(min(bm * 2 + 1, n_mt - 1));
    const bool has_a1 = fw40_rfl((bm * 2 + 1) < n_mt);
    const int n_rb    = fw40_rfl((N + 63) >> 6);
    const int rb0     = fw40_rfl(bn * 2 + 0);
    const int rb1     = fw40_rfl(min(bn * 2 + 1, n_rb - 1));
    const bool has_rb1 = fw40_rfl((bn * 2 + 1) < n_rb);

    const PfTile32* const a0_base = A_tiles + static_cast<size_t>(am0) * static_cast<size_t>(nu);
    const PfTile32* const a1_base = A_tiles + static_cast<size_t>(am1) * static_cast<size_t>(nu);
    const uint8_t*  const w0_base = W_q40 + static_cast<size_t>(rb0) * static_cast<size_t>(nu) * kQ40SoaFullTileB;
    const uint8_t*  const w1_base = W_q40 + static_cast<size_t>(rb1) * static_cast<size_t>(nu) * kQ40SoaFullTileB;

    uint4 pa0, pa1, pb0, pb1;
    uint32_t psc[4] = {0u, 0u, 0u, 0u};
    uint32_t stash0 = 0u, stash1 = 0u;

    auto load_g = [&] FW40_AI (int u, int half) {
        const uint32_t j_idx = static_cast<uint32_t>((half << 2) | g);
        const uint32_t lp    = static_cast<uint32_t>(fw40_pin_v(l));
        const uint32_t q_off = (j_idx * 64u + lp) * 16u;
        Fw40GPtr ap0 = fw40_uniform_gptr(reinterpret_cast<const uint8_t*>(a0_base + u));
        Fw40GPtr ap1 = fw40_uniform_gptr(reinterpret_cast<const uint8_t*>(a1_base + u));
        Fw40GPtr wp0 = fw40_uniform_gptr(w0_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        Fw40GPtr wp1 = fw40_uniform_gptr(w1_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        const fw40_u32x4a16 av0 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(ap0 + q_off);
        const fw40_u32x4a16 wv0 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp0 + q_off);
        pa0 = make_uint4(av0[0], av0[1], av0[2], av0[3]);
        pb0 = make_uint4(wv0[0], wv0[1], wv0[2], wv0[3]);
        if (has_a1) {
            const fw40_u32x4a16 av1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(ap1 + q_off);
            pa1 = make_uint4(av1[0], av1[1], av1[2], av1[3]);
        } else {
            pa1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (has_rb1) {
            const fw40_u32x4a16 wv1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp1 + q_off);
            pb1 = make_uint4(wv1[0], wv1[1], wv1[2], wv1[3]);
        } else {
            pb1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (half == 0) {
            if (g < 2) {
                if (g == 0 || has_rb1) {
                    Fw40GPtr wp = (g == 0) ? wp0 : wp1;
                    const uint32_t d_off = 8192u + lp * 4u;
                    psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 0u);
                    psc[1] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 256u);
                    psc[2] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 512u);
                    psc[3] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 768u);
                } else {
                    psc[0] = psc[1] = psc[2] = psc[3] = 0u;
                }
            } else {
                if (g == 2 || has_a1) {
                    Fw40GPtr ap = (g == 2) ? ap0 : ap1;
                    psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(ap + 8192u + lp * 4u);
                    const fw40_u32x2a8 q2 = *reinterpret_cast<const FW40_AS1 fw40_u32x2a8*>(ap + 8448u + lp * 8u);
                    psc[1] = q2[0]; psc[2] = q2[1];
                } else {
                    psc[0] = psc[1] = psc[2] = 0u;
                }
            }
        }
    };

    auto store_s = [&] FW40_AI (int buf, int u, bool is_half0) {
        const int lp = fw40_pin_v(l);
        const int k0 = g * 4;
        sm.As[buf][k0 + 0][lp]      = pa0.x; sm.As[buf][k0 + 1][lp]      = pa0.y;
        sm.As[buf][k0 + 2][lp]      = pa0.z; sm.As[buf][k0 + 3][lp]      = pa0.w;
        sm.As[buf][k0 + 0][64 + lp] = pa1.x; sm.As[buf][k0 + 1][64 + lp] = pa1.y;
        sm.As[buf][k0 + 2][64 + lp] = pa1.z; sm.As[buf][k0 + 3][64 + lp] = pa1.w;
        sm.Bs[buf][k0 + 0][lp]      = pb0.x; sm.Bs[buf][k0 + 1][lp]      = pb0.y;
        sm.Bs[buf][k0 + 2][lp]      = pb0.z; sm.Bs[buf][k0 + 3][lp]      = pb0.w;
        sm.Bs[buf][k0 + 0][64 + lp] = pb1.x; sm.Bs[buf][k0 + 1][64 + lp] = pb1.y;
        sm.Bs[buf][k0 + 2][64 + lp] = pb1.z; sm.Bs[buf][k0 + 3][64 + lp] = pb1.w;

        if (is_half0) {
            const int ubuf = u & 1;
            if (g < 2) {
                const int col = (g == 0) ? lp : (64 + lp);
                float db;
                int32_t  mw_lo[4];
                uint32_t mw_hi_pk[2];
                fw40_pack_mw_from_d2(psc, db, mw_lo, mw_hi_pk);
                sm.Bs_db[ubuf][col] = db;
                sm.Bs_mw[0][0][col] = mw_lo[0]; sm.Bs_mw[0][1][col] = mw_lo[1];
                sm.Bs_mw[0][2][col] = mw_lo[2]; sm.Bs_mw[0][3][col] = mw_lo[3];
                stash0 = mw_hi_pk[0]; stash1 = mw_hi_pk[1];
            } else {
                const int col = (g == 2) ? lp : (64 + lp);
                sm.As_db[ubuf][col] = __uint_as_float(psc[0]);
                sm.As_ma[0][0][col] = static_cast<int32_t>((psc[1] >>  0) & 0xFFu);
                sm.As_ma[0][1][col] = static_cast<int32_t>((psc[1] >>  8) & 0xFFu);
                sm.As_ma[0][2][col] = static_cast<int32_t>((psc[1] >> 16) & 0xFFu);
                sm.As_ma[0][3][col] = static_cast<int32_t>((psc[1] >> 24) & 0xFFu);
                stash0              = psc[2];
            }
        } else {
            if (g < 2) {
                const int col = (g == 0) ? lp : (64 + lp);
                sm.Bs_mw[1][0][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 & 0xFFFFu));
                sm.Bs_mw[1][1][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 >> 16));
                sm.Bs_mw[1][2][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 & 0xFFFFu));
                sm.Bs_mw[1][3][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 >> 16));
            } else {
                const int col = (g == 2) ? lp : (64 + lp);
                sm.As_ma[1][0][col] = static_cast<int32_t>((stash0 >>  0) & 0xFFu);
                sm.As_ma[1][1][col] = static_cast<int32_t>((stash0 >>  8) & 0xFFu);
                sm.As_ma[1][2][col] = static_cast<int32_t>((stash0 >> 16) & 0xFFu);
                sm.As_ma[1][3][col] = static_cast<int32_t>((stash0 >> 24) & 0xFFu);
            }
        }
    };

    load_g(0, 0);
    store_s(0, 0, true);
    __syncthreads();

#pragma nounroll
    for (int u = 0; u < nu; ++u) {
        const int ubuf = u & 1;
        int32_t itot[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) itot[i][j] = 0;

        auto run_half_blk32 = [&] FW40_AI (int buf) {
#pragma nounroll
            for (int sub4 = 0; sub4 < 4; ++sub4) {
                const int k_sub = sub4 * 4;
                auto run_row_half = [&] FW40_AI (int a_off_h, int i_base) {
                    int32_t iacc[4][8];
                    auto mac4x8 = [&] FW40_AI (const uint4& av, const uint4& bv0, const uint4& bv1, bool first) {
                        const int32_t a[4] = {static_cast<int32_t>(av.x), static_cast<int32_t>(av.y), static_cast<int32_t>(av.z), static_cast<int32_t>(av.w)};
                        const int32_t b[8] = {static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y), static_cast<int32_t>(bv0.z), static_cast<int32_t>(bv0.w),
                                              static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y), static_cast<int32_t>(bv1.z), static_cast<int32_t>(bv1.w)};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                iacc[i][j] = first ? fw40_sdot8_0(a[i], b[j]) : fw40_sdot8(a[i], b[j], iacc[i][j]);
                    };

                    uint4 a0  = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 0][a_off_h]);
                    uint4 b00 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 0][b_off0]);
                    uint4 b10 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 0][b_off1]);
                    uint4 a1  = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 1][a_off_h]);
                    uint4 b01 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 1][b_off0]);
                    uint4 b11 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 1][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4x8(a0, b00, b10, true);
                    __builtin_amdgcn_sched_barrier(0);

                    a0  = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 2][a_off_h]);
                    b00 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 2][b_off0]);
                    b10 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 2][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4x8(a1, b01, b11, false);
                    __builtin_amdgcn_sched_barrier(0);

                    a1  = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 3][a_off_h]);
                    b01 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 3][b_off0]);
                    b11 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 3][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4x8(a0, b00, b10, false);
                    __builtin_amdgcn_sched_barrier(0);

                    const int4 mw0_v = *reinterpret_cast<const int4*>(&sm.Bs_mw[buf][sub4][b_off0]);
                    const int4 mw1_v = *reinterpret_cast<const int4*>(&sm.Bs_mw[buf][sub4][b_off1]);
                    const int4 ma_v  = *reinterpret_cast<const int4*>(&sm.As_ma[buf][sub4][a_off_h]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac4x8(a1, b01, b11, false);
                    __builtin_amdgcn_sched_barrier(0);

                    const int32_t mw[8] = {mw0_v.x, mw0_v.y, mw0_v.z, mw0_v.w, mw1_v.x, mw1_v.y, mw1_v.z, mw1_v.w};
                    const int32_t ma[4] = {ma_v.x, ma_v.y, ma_v.z, ma_v.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            itot[i_base + i][j] = fw40_mad24(fw40_mul24(ma[i], mw[j]), iacc[i][j], itot[i_base + i][j]);
                    __builtin_amdgcn_sched_barrier(0);
                };
                run_row_half(a_off0, 0);
                run_row_half(a_off1, 4);
            }
        };

        load_g(u, 1);
        __builtin_amdgcn_sched_barrier(0);
        run_half_blk32(0);
        store_s(1, u, false);
        __syncthreads();

        if (u + 1 < nu) load_g(u + 1, 0);
        __builtin_amdgcn_sched_barrier(0);
        run_half_blk32(1);

        const float4 dA0 = *reinterpret_cast<const float4*>(&sm.As_db[ubuf][a_off0]);
        const float4 dA1 = *reinterpret_cast<const float4*>(&sm.As_db[ubuf][a_off1]);
        const float4 dW0 = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off0]);
        const float4 dW1 = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off1]);
        __builtin_amdgcn_sched_barrier(0);
        const float sa[8] = {dA0.x, dA0.y, dA0.z, dA0.w, dA1.x, dA1.y, dA1.z, dA1.w};
        const float sw[8] = {dW0.x, dW0.y, dW0.z, dW0.w, dW1.x, dW1.y, dW1.z, dW1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = fmaf(sa[i] * sw[j], static_cast<float>(itot[i][j]), acc[i][j]);

        if (u + 1 < nu) {
            store_s(0, u + 1, true);
            __syncthreads();
        }
    }

    const int m0 = bm * BM + a_off0;
    const int m1 = m0 + 64;
    const int n0 = bn * BN + b_off0;
    const int n1 = n0 + 64;
    const bool align_ok = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((ldy & 3) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m0 + i < M) {
            float* yr = Y + static_cast<int64_t>(m0 + i) * ldy;
            if (n0 < N) {
                if (align_ok && n0 + 3 < N) *reinterpret_cast<float4*>(yr + n0) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n0 + j < N) yr[n0 + j] = acc[i][j];
                }
            }
            if (n1 < N) {
                if (align_ok && n1 + 3 < N) *reinterpret_cast<float4*>(yr + n1) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n1 + j < N) yr[n1 + j] = acc[i][4 + j];
                }
            }
        }
        if (m1 + i < M) {
            float* yr = Y + static_cast<int64_t>(m1 + i) * ldy;
            if (n0 < N) {
                if (align_ok && n0 + 3 < N) *reinterpret_cast<float4*>(yr + n0) = make_float4(acc[i + 4][0], acc[i + 4][1], acc[i + 4][2], acc[i + 4][3]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n0 + j < N) yr[n0 + j] = acc[i + 4][j];
                }
            }
            if (n1 < N) {
                if (align_ok && n1 + 3 < N) *reinterpret_cast<float4*>(yr + n1) = make_float4(acc[i + 4][4], acc[i + 4][5], acc[i + 4][6], acc[i + 4][7]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n1 + j < N) yr[n1 + j] = acc[i + 4][4 + j];
                }
            }
        }
    }
}

// ============================================================================
// 3C. Full 16:1 sdot8:ds_read Monster: BM=128 x BN=128 x BK=128 BLK_A=256 (1 blk/CU, ~65 TOP/s, 0 B spill!)
// ============================================================================
__launch_bounds__(256, 1)
__global__ void gfx906_dense_w4a4_gemm_128x128_b256_kernel(
    const PfTile256* __restrict__ A_tiles,
    const uint8_t* __restrict__ W_q40,
    float* __restrict__ Y,
    int64_t ldy, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, GROUP_M = 4;
    const int num_m        = fw40_rfl((M + BM - 1) / BM);
    const int num_n        = fw40_rfl((N + BN - 1) / BN);
    const int pid          = fw40_rfl(static_cast<int>(blockIdx.x));
    const int num_in_group = fw40_rfl(GROUP_M * num_n);
    const int group_id     = fw40_rfl(pid / num_in_group);
    const int first_m      = fw40_rfl(group_id * GROUP_M);
    const int group_size_m = fw40_rfl(min(num_m - first_m, GROUP_M));
    const int in_group     = fw40_rfl(pid - group_id * num_in_group);
    const int bm           = fw40_rfl(first_m + (in_group % group_size_m));
    const int bn           = fw40_rfl(in_group / group_size_m);

    const int nu = fw40_rfl(K >> 8);
    if (nu <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int g   = fw40_rfl(tid >> 6);
    const int l   = tid & 63;

    const int lp_h   = fw40_pin_v(l);
    const int a_off0 = ((g << 2) | (((lp_h >> 5) & 1) << 1) | ((lp_h >> 3) & 1)) * 4;
    const int a_off1 = a_off0 + 64;
    const int b_off0 = ((((lp_h >> 4) & 1) << 3) | (lp_h & 7)) * 4;
    const int b_off1 = b_off0 + 64;

    __shared__ SmemFw40_128x128_B256 sm;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_mt    = fw40_rfl((M + 63) >> 6);
    const int am0     = fw40_rfl(bm * 2 + 0);
    const int am1     = fw40_rfl(min(bm * 2 + 1, n_mt - 1));
    const bool has_a1 = fw40_rfl((bm * 2 + 1) < n_mt);
    const int n_rb    = fw40_rfl((N + 63) >> 6);
    const int rb0     = fw40_rfl(bn * 2 + 0);
    const int rb1     = fw40_rfl(min(bn * 2 + 1, n_rb - 1));
    const bool has_rb1 = fw40_rfl((bn * 2 + 1) < n_rb);

    const PfTile256* const a0_base = A_tiles + static_cast<size_t>(am0) * static_cast<size_t>(nu);
    const PfTile256* const a1_base = A_tiles + static_cast<size_t>(am1) * static_cast<size_t>(nu);
    const uint8_t*   const w0_base = W_q40 + static_cast<size_t>(rb0) * static_cast<size_t>(nu) * kQ40SoaFullTileB;
    const uint8_t*   const w1_base = W_q40 + static_cast<size_t>(rb1) * static_cast<size_t>(nu) * kQ40SoaFullTileB;

    uint4 pa0, pa1, pb0, pb1;
    uint32_t psc[4] = {0u, 0u, 0u, 0u};
    uint32_t stash0 = 0u, stash1 = 0u;

    auto load_g = [&] FW40_AI (int u, int half) {
        const uint32_t j_idx = static_cast<uint32_t>((half << 2) | g);
        const uint32_t lp    = static_cast<uint32_t>(fw40_pin_v(l));
        const uint32_t q_off = (j_idx * 64u + lp) * 16u;
        Fw40GPtr ap0 = fw40_uniform_gptr(reinterpret_cast<const uint8_t*>(a0_base + u));
        Fw40GPtr ap1 = fw40_uniform_gptr(reinterpret_cast<const uint8_t*>(a1_base + u));
        Fw40GPtr wp0 = fw40_uniform_gptr(w0_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        Fw40GPtr wp1 = fw40_uniform_gptr(w1_base + static_cast<size_t>(u) * kQ40SoaFullTileB);
        const fw40_u32x4a16 av0 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(ap0 + q_off);
        const fw40_u32x4a16 wv0 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp0 + q_off);
        pa0 = make_uint4(av0[0], av0[1], av0[2], av0[3]);
        pb0 = make_uint4(wv0[0], wv0[1], wv0[2], wv0[3]);
        if (has_a1) {
            const fw40_u32x4a16 av1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(ap1 + q_off);
            pa1 = make_uint4(av1[0], av1[1], av1[2], av1[3]);
        } else {
            pa1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (has_rb1) {
            const fw40_u32x4a16 wv1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp1 + q_off);
            pb1 = make_uint4(wv1[0], wv1[1], wv1[2], wv1[3]);
        } else {
            pb1 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (half == 0) {
            if (g < 2) {
                if (g == 0 || has_rb1) {
                    Fw40GPtr wp = (g == 0) ? wp0 : wp1;
                    const uint32_t d_off = 8192u + lp * 4u;
                    psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 0u);
                    psc[1] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 256u);
                    psc[2] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 512u);
                    psc[3] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 768u);
                } else {
                    psc[0] = psc[1] = psc[2] = psc[3] = 0u;
                }
            } else {
                if (g == 2 || has_a1) {
                    Fw40GPtr ap = (g == 2) ? ap0 : ap1;
                    psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(ap + 8192u + lp * 4u);
                } else {
                    psc[0] = 0u;
                }
            }
        }
    };

    auto store_s = [&] FW40_AI (int buf, int u, bool is_half0) {
        const int lp = fw40_pin_v(l);
        const int k0 = g * 4;
        sm.As[buf][k0 + 0][lp]      = pa0.x; sm.As[buf][k0 + 1][lp]      = pa0.y;
        sm.As[buf][k0 + 2][lp]      = pa0.z; sm.As[buf][k0 + 3][lp]      = pa0.w;
        sm.As[buf][k0 + 0][64 + lp] = pa1.x; sm.As[buf][k0 + 1][64 + lp] = pa1.y;
        sm.As[buf][k0 + 2][64 + lp] = pa1.z; sm.As[buf][k0 + 3][64 + lp] = pa1.w;
        sm.Bs[buf][k0 + 0][lp]      = pb0.x; sm.Bs[buf][k0 + 1][lp]      = pb0.y;
        sm.Bs[buf][k0 + 2][lp]      = pb0.z; sm.Bs[buf][k0 + 3][lp]      = pb0.w;
        sm.Bs[buf][k0 + 0][64 + lp] = pb1.x; sm.Bs[buf][k0 + 1][64 + lp] = pb1.y;
        sm.Bs[buf][k0 + 2][64 + lp] = pb1.z; sm.Bs[buf][k0 + 3][64 + lp] = pb1.w;

        if (is_half0) {
            const int ubuf = u & 1;
            if (g < 2) {
                const int col = (g == 0) ? lp : (64 + lp);
                float db;
                int32_t  mw_lo[4];
                uint32_t mw_hi_pk[2];
                fw40_pack_mw_from_d2(psc, db, mw_lo, mw_hi_pk);
                sm.Bs_db[ubuf][col] = db;
                sm.Bs_mw[0][0][col] = mw_lo[0]; sm.Bs_mw[0][1][col] = mw_lo[1];
                sm.Bs_mw[0][2][col] = mw_lo[2]; sm.Bs_mw[0][3][col] = mw_lo[3];
                stash0 = mw_hi_pk[0]; stash1 = mw_hi_pk[1];
            } else {
                const int col = (g == 2) ? lp : (64 + lp);
                sm.As_db[ubuf][col] = __uint_as_float(psc[0]);
            }
        } else if (g < 2) {
            const int col = (g == 0) ? lp : (64 + lp);
            sm.Bs_mw[1][0][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 & 0xFFFFu));
            sm.Bs_mw[1][1][col] = static_cast<int32_t>(static_cast<int16_t>(stash0 >> 16));
            sm.Bs_mw[1][2][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 & 0xFFFFu));
            sm.Bs_mw[1][3][col] = static_cast<int32_t>(static_cast<int16_t>(stash1 >> 16));
        }
    };

    load_g(0, 0);
    store_s(0, 0, true);
    __syncthreads();

#pragma nounroll
    for (int u = 0; u < nu; ++u) {
        const int ubuf = u & 1;
        int32_t itot[8][8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) itot[i][j] = 0;

        auto run_half_8x8 = [&] FW40_AI (int buf) {
#pragma nounroll
            for (int sub4 = 0; sub4 < 4; ++sub4) {
                const int k_sub = sub4 * 4;
                int32_t iacc[8][8];
                auto mac_p = [&] FW40_AI (const uint4& av0, const uint4& av1, const uint4& bv0, const uint4& bv1,
                                          bool first, int p_next, uint4& na0, uint4& na1, uint4& nb0, uint4& nb1) {
                    const int32_t a[8] = {static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y), static_cast<int32_t>(av0.z), static_cast<int32_t>(av0.w),
                                          static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y), static_cast<int32_t>(av1.z), static_cast<int32_t>(av1.w)};
                    const int32_t b[8] = {static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y), static_cast<int32_t>(bv0.z), static_cast<int32_t>(bv0.w),
                                          static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y), static_cast<int32_t>(bv1.z), static_cast<int32_t>(bv1.w)};
#pragma unroll
                    for (int j = 0; j < 8; ++j) iacc[0][j] = first ? fw40_sdot8_0(a[0], b[j]) : fw40_sdot8(a[0], b[j], iacc[0][j]);
                    __builtin_amdgcn_sched_barrier(0);
                    na0 = *reinterpret_cast<const uint4*>(&sm.As[buf][p_next][a_off0]);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int i = 1; i < 3; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = first ? fw40_sdot8_0(a[i], b[j]) : fw40_sdot8(a[i], b[j], iacc[i][j]);
                    __builtin_amdgcn_sched_barrier(0);
                    na1 = *reinterpret_cast<const uint4*>(&sm.As[buf][p_next][a_off1]);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int i = 3; i < 5; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = first ? fw40_sdot8_0(a[i], b[j]) : fw40_sdot8(a[i], b[j], iacc[i][j]);
                    __builtin_amdgcn_sched_barrier(0);
                    nb0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][p_next][b_off0]);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int j = 0; j < 8; ++j) iacc[5][j] = first ? fw40_sdot8_0(a[5], b[j]) : fw40_sdot8(a[5], b[j], iacc[5][j]);
                    __builtin_amdgcn_sched_barrier(0);
                    nb1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][p_next][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int i = 6; i < 8; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = first ? fw40_sdot8_0(a[i], b[j]) : fw40_sdot8(a[i], b[j], iacc[i][j]);
                };
                auto mac_end = [&] FW40_AI (const uint4& av0, const uint4& av1, const uint4& bv0, const uint4& bv1) {
                    const int32_t a[8] = {static_cast<int32_t>(av0.x), static_cast<int32_t>(av0.y), static_cast<int32_t>(av0.z), static_cast<int32_t>(av0.w),
                                          static_cast<int32_t>(av1.x), static_cast<int32_t>(av1.y), static_cast<int32_t>(av1.z), static_cast<int32_t>(av1.w)};
                    const int32_t b[8] = {static_cast<int32_t>(bv0.x), static_cast<int32_t>(bv0.y), static_cast<int32_t>(bv0.z), static_cast<int32_t>(bv0.w),
                                          static_cast<int32_t>(bv1.x), static_cast<int32_t>(bv1.y), static_cast<int32_t>(bv1.z), static_cast<int32_t>(bv1.w)};
#pragma unroll
                    for (int i = 0; i < 8; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = fw40_sdot8(a[i], b[j], iacc[i][j]);
                };

                uint4 a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 0][a_off0]);
                uint4 a1_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_sub + 0][a_off1]);
                uint4 b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 0][b_off0]);
                uint4 b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_sub + 0][b_off1]);
                uint4 a0_1, a1_1, b0_1, b1_1;
                __builtin_amdgcn_sched_barrier(0);
                mac_p(a0_0, a1_0, b0_0, b1_0, true,  k_sub + 1, a0_1, a1_1, b0_1, b1_1);
                __builtin_amdgcn_sched_barrier(0);
                mac_p(a0_1, a1_1, b0_1, b1_1, false, k_sub + 2, a0_0, a1_0, b0_0, b1_0);
                __builtin_amdgcn_sched_barrier(0);
                mac_p(a0_0, a1_0, b0_0, b1_0, false, k_sub + 3, a0_1, a1_1, b0_1, b1_1);
                __builtin_amdgcn_sched_barrier(0);
                mac_end(a0_1, a1_1, b0_1, b1_1);
                __builtin_amdgcn_sched_barrier(0);

                const int4 mw0_v = *reinterpret_cast<const int4*>(&sm.Bs_mw[buf][sub4][b_off0]);
                const int4 mw1_v = *reinterpret_cast<const int4*>(&sm.Bs_mw[buf][sub4][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                const int32_t mw[8] = {mw0_v.x, mw0_v.y, mw0_v.z, mw0_v.w, mw1_v.x, mw1_v.y, mw1_v.z, mw1_v.w};
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        itot[i][j] = fw40_mad24(mw[j], iacc[i][j], itot[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        };

        load_g(u, 1);
        __builtin_amdgcn_sched_barrier(0);
        run_half_8x8(0);
        store_s(1, u, false);
        __syncthreads();

        if (u + 1 < nu) load_g(u + 1, 0);
        __builtin_amdgcn_sched_barrier(0);
        run_half_8x8(1);

        const float4 dA0 = *reinterpret_cast<const float4*>(&sm.As_db[ubuf][a_off0]);
        const float4 dA1 = *reinterpret_cast<const float4*>(&sm.As_db[ubuf][a_off1]);
        const float4 dW0 = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off0]);
        const float4 dW1 = *reinterpret_cast<const float4*>(&sm.Bs_db[ubuf][b_off1]);
        __builtin_amdgcn_sched_barrier(0);
        const float sa[8] = {dA0.x, dA0.y, dA0.z, dA0.w, dA1.x, dA1.y, dA1.z, dA1.w};
        const float sw[8] = {dW0.x, dW0.y, dW0.z, dW0.w, dW1.x, dW1.y, dW1.z, dW1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = fmaf(sa[i] * sw[j], static_cast<float>(itot[i][j]), acc[i][j]);

        if (u + 1 < nu) {
            store_s(0, u + 1, true);
            __syncthreads();
        }
    }

    const int m0 = bm * BM + a_off0;
    const int m1 = m0 + 64;
    const int n0 = bn * BN + b_off0;
    const int n1 = n0 + 64;
    const bool align_ok = ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u) && ((ldy & 3) == 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m0 + i < M) {
            float* yr = Y + static_cast<int64_t>(m0 + i) * ldy;
            if (n0 < N) {
                if (align_ok && n0 + 3 < N) *reinterpret_cast<float4*>(yr + n0) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n0 + j < N) yr[n0 + j] = acc[i][j];
                }
            }
            if (n1 < N) {
                if (align_ok && n1 + 3 < N) *reinterpret_cast<float4*>(yr + n1) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n1 + j < N) yr[n1 + j] = acc[i][4 + j];
                }
            }
        }
        if (m1 + i < M) {
            float* yr = Y + static_cast<int64_t>(m1 + i) * ldy;
            if (n0 < N) {
                if (align_ok && n0 + 3 < N) *reinterpret_cast<float4*>(yr + n0) = make_float4(acc[i + 4][0], acc[i + 4][1], acc[i + 4][2], acc[i + 4][3]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n0 + j < N) yr[n0 + j] = acc[i + 4][j];
                }
            }
            if (n1 < N) {
                if (align_ok && n1 + 3 < N) *reinterpret_cast<float4*>(yr + n1) = make_float4(acc[i + 4][4], acc[i + 4][5], acc[i + 4][6], acc[i + 4][7]);
                else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) if (n1 + j < N) yr[n1 + j] = acc[i + 4][4 + j];
                }
            }
        }
    }
}

// ============================================================================
// 4. Host Launcher (reuses Gemm::scratch_, +0 B permanent VRAM!)
// ============================================================================
inline bool launch_dense_w4a4_gemm(
    const uint16_t* X_f16,
    const uint8_t* W_soa,
    bool soa16,
    float* Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy,
    void* scratch, size_t scratch_bytes,
    hipStream_t stream) {
    if (!dense_w4a4_takes(soa16, T, N, K)) return false;
    if (!X_f16 || !W_soa || !Y || !scratch) return false;
    if ((reinterpret_cast<uintptr_t>(X_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(W_soa) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) return false;

    const int nu = static_cast<int>(K >> 8);
    const int n_rb = static_cast<int>((N + 63) >> 6);
    const size_t w_bytes = (static_cast<size_t>(n_rb) * static_cast<size_t>(nu) * kQ40SoaFullTileB + 255u) & ~size_t(255u);
    const size_t a_row_bytes = static_cast<size_t>(nu) * sizeof(PfTile32);
    if (scratch_bytes < w_bytes + a_row_bytes) return false;

    uint8_t* const w_q40 = static_cast<uint8_t*>(scratch);
    PfTile32* const a_tiles = reinterpret_cast<PfTile32*>(w_q40 + w_bytes);
    const size_t a_avail = scratch_bytes - w_bytes;
    const int64_t max_mt = static_cast<int64_t>(a_avail / a_row_bytes);
    int64_t slice_t = max_mt * 64;
    if (slice_t >= 128) slice_t &= ~int64_t(127);   // align slices to 128 when possible for 128x128 kernel
    if (slice_t > T) slice_t = T;
    if (ldy <= 0) ldy = N;

    // 1. Repack Q8_0 SoA -> FWHT-64 Q4_0_SOA64 ONCE for the entire T chunk!
    if (!soa16) {
        hipLaunchKernelGGL(
            (gfx906_q8_soa_to_fwht_q40_kernel<false>),
            dim3(static_cast<unsigned>(nu), static_cast<unsigned>(n_rb)),
            dim3(256), 0, stream,
            W_soa, w_q40, static_cast<int>(N), static_cast<int>(K));
    } else {
        hipLaunchKernelGGL(
            (gfx906_q8_soa_to_fwht_q40_kernel<true>),
            dim3(static_cast<unsigned>(nu), static_cast<unsigned>(n_rb)),
            dim3(256), 0, stream,
            W_soa, w_q40, static_cast<int>(N), static_cast<int>(K));
    }

    const __half* const xh = reinterpret_cast<const __half*>(X_f16);
    const bool use_b256 = (dense_w4a4_blk() == 256);
    for (int64_t t0 = 0; t0 < T; t0 += slice_t) {
        const int m = static_cast<int>(std::min<int64_t>(slice_t, T - t0));
        const int n_mt = (m + 63) >> 6;
        const int m_pad = n_mt << 6;
        const int num_m128 = (m + 127) >> 7;
        const int num_n128 = static_cast<int>((N + 127) >> 7);
        const int grid128 = num_m128 * num_n128;

        if (use_b256 && m >= 128 && N >= 128 && grid128 >= 120) {
            PfTile256* const a_tiles256 = reinterpret_cast<PfTile256*>(w_q40 + w_bytes);
            hipLaunchKernelGGL(
                gfx906_fwht_q40_quant_f16_b256_kernel,
                dim3(static_cast<unsigned>(m_pad >> 2), static_cast<unsigned>(nu)),
                dim3(256), 0, stream,
                xh + t0 * K, a_tiles256, m, static_cast<int>(K));
            hipLaunchKernelGGL(
                gfx906_dense_w4a4_gemm_128x128_b256_kernel,
                dim3(static_cast<unsigned>(grid128)),
                dim3(256), 0, stream,
                a_tiles256, w_q40, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
        } else {
            hipLaunchKernelGGL(
                gfx906_fwht_q40_quant_f16_kernel,
                dim3(static_cast<unsigned>(m_pad >> 2), static_cast<unsigned>(nu)),
                dim3(256), 0, stream,
                xh + t0 * K, a_tiles, m, static_cast<int>(K));
            if (m >= 128 && N >= 128 && grid128 >= 120) {
                hipLaunchKernelGGL(
                    gfx906_dense_w4a4_gemm_128x128_kernel,
                    dim3(static_cast<unsigned>(grid128)),
                    dim3(256), 0, stream,
                    a_tiles, w_q40, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            } else {
                const unsigned grid64 = static_cast<unsigned>(n_mt * num_n128);
                hipLaunchKernelGGL(
                    gfx906_dense_w4a4_gemm_64x128_kernel,
                    dim3(grid64),
                    dim3(256), 0, stream,
                    a_tiles, w_q40, Y + t0 * ldy, ldy, m, static_cast<int>(N), static_cast<int>(K));
            }
        }
    }
    return true;
}

}  // namespace strata::prefill::gfx906_dense_w4a4

#endif  // defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)
