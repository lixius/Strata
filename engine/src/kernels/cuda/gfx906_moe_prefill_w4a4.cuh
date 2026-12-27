// engine/src/kernels/cuda/gfx906_moe_prefill_w4a4.cuh
// Stage Q4-21 Pillar 2 (Scope 1 & Scope 2): Opt-In MI50 (gfx906) On-the-Fly FWHT-64 * D_64 +
// Q4_0_SOA64 BLK_A=32 sdot8 (v_dot8_i32_i4) MoE Prefill GEMM for Q5_K & Q6_K (SoA64 + Raw).
//
// Zero permanent VRAM when default OFF (`STRATA_GFX906_MOE_PF_W4A4=0`); when opted in (`=1` or `=2`),
// lazily allocates a single small reusable batch workspace (~71 MiB for B=32 experts + A_tiles)
// and executes:
//   1. `gfx906_moe_quant_q81_to_fwht_q40_kernel<GU>`: Zero-LDS Wave64 `block_q8_1 -> PfTile32` (BLK_A=32).
//   2. `gfx906_moe_repack_q56k_to_fwht_q40_kernel<T, GU, SOA>`: Coalesced `Q5_K`/`Q6_K -> FWHT-64 Q4_0_SOA64`
//      in batches of B=32 experts (18.9 KB LDS, 3 blk/CU, 0 B spill).
//   3. `gfx906_moe_pf_w4a4_64x128_kernel<GU>`: BM=64 x BN=128 x BK=128 `v_dot8_i32_i4` + `v_mad_i32_i24`
//      GEMM (2 blk/CU, <= 32 KB LDS, 0 B spill) with fused 0-LDS SwiGLU + q8_1 (`GU=true`) or FP32 `out` (`GU=false`).
//
// Feature gate (OPT-IN, DEFAULT OFF):
//   STRATA_GFX906_MOE_PF_W4A4=0  OFF (default; keeps lossless W5/W6A8 `gfx906_moe_prefill_soa64.cuh`)
//   STRATA_GFX906_MOE_PF_W4A4=1  Scope 1: MoE Gate+Up W4A4 sdot8, Down stays lossless sdot4
//   STRATA_GFX906_MOE_PF_W4A4=2  Scope 2: Full MoE Gate+Up+Down W4A4 sdot8
//   Auto-disabled under `STRATA_BIT_EXACT=1` or explicit `STRATA_I8_TM`.
#pragma once

#if defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)

#include "gfx906_fwht_q40_common.cuh"

#include <mutex>

namespace strata::kernels::gfx906_moe_w4a4 {

using namespace strata::kernels::gfx906_fwht_q40;

typedef uint32_t mw40_u32a2   __attribute__((aligned(2)));
typedef uint32_t mw40_u32x4a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t mw40_u32x4a4 __attribute__((ext_vector_type(4), aligned(4)));

static constexpr uint32_t kQ5KSoaTileBytes = 11264u;
static constexpr uint32_t kQ6KSoaTileBytes = 13440u;
static constexpr uint32_t kQ5KBlkBytes     = 176u;
static constexpr uint32_t kQ6KBlkBytes     = 210u;
static constexpr uint32_t kQ81BlkBytes     = 36u;
static constexpr int      kExpertBatch     = 32;

inline int mode() noexcept {
    static const int m = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && be[0] == '1') return 0;
        const char* v = std::getenv("STRATA_GFX906_MOE_PF_W4A4");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    return m;
}

inline bool layout_supported(int t, int64_t n_embd, int64_t n_ff) noexcept {
    return (t == 13 || t == 14) &&
           n_embd > 0 && n_ff > 0 &&
           (n_embd % 256) == 0 && (n_ff % 256) == 0;
}

__device__ __forceinline__ uint32_t mw40_q8_pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return static_cast<uint32_t>(x & 0xFF);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

__device__ __forceinline__ int8_t mw40_q6_s8(uint32_t ql_byte, int lsh, uint32_t qh_byte, int hsh) {
    const uint32_t lo = (ql_byte >> lsh) & 0x0Fu;
    const uint32_t hi = ((qh_byte >> hsh) & 0x03u) << 4;
    return static_cast<int8_t>(static_cast<int32_t>(lo | hi) - 32);
}

// ============================================================================
// 1. Zero-LDS Wave64 `block_q8_1 -> PfTile32` Activation Quantizer for MoE Tiles
//    Grid: dim3(tiles_ub, nu = K/256), Block: dim3(256) (4 Wave64s)
// ============================================================================
template <bool GU>
__launch_bounds__(256, 4)
__global__ void gfx906_moe_quant_q81_to_fwht_q40_kernel(
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ ent_idx,
    const uint8_t* __restrict__ A_q81,
    PfTile32* __restrict__ dst_tiles,
    int K) {
    const int ti = fw40_rfl(static_cast<int>(blockIdx.x));
    const int u  = fw40_rfl(static_cast<int>(blockIdx.y));
    const int ng = fw40_rfl(*n_groups);
    if (ng <= 0 || ti >= fw40_rfl(tile_off[ng])) return;

    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid;
        else hi = mid - 1;
    }
    const int g_idx = fw40_rfl(lo);
    const int e_lo  = fw40_rfl(grp_start[g_idx] + (ti - tile_off[g_idx]) * 64);
    const int e_hi  = fw40_rfl(min(grp_start[g_idx + 1], e_lo + 64));
    const int nv    = fw40_rfl(e_hi - e_lo);
    if (nv <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = fw40_rfl(tid >> 6);
    const int lane = tid & 63;
    const int nu   = fw40_rfl(K >> 8);
    const int nb32 = fw40_rfl(K >> 5);
    const size_t row_bytes = static_cast<size_t>(nb32) * kQ81BlkBytes;
    PfTile32& tile = dst_tiles[static_cast<size_t>(ti) * static_cast<size_t>(nu) + static_cast<size_t>(u)];

    const int kb_half = lane >> 5;   // 0 or 1
    const int q_idx   = lane & 31;   // 0..31

#pragma nounroll
    for (int r = wave; r < 64; r += 4) {
        float v_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r < nv) {
            const int row_id = GU ? ent_idx[e_lo + r] : (e_lo + r);
            const uint8_t* const rbase = A_q81 + static_cast<size_t>(row_id) * row_bytes;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kb = u * 8 + s * 2 + kb_half;
                const uint8_t* bp = rbase + static_cast<size_t>(kb) * kQ81BlkBytes;
                const float d = *reinterpret_cast<const float*>(bp);
                const int8_t qv = *reinterpret_cast<const int8_t*>(bp + 4 + q_idx);
                v_raw[s] = d * static_cast<float>(qv);
            }
        }
        fw40_quant_tok_to_pftile32(v_raw, lane, tile, r);
    }
}

// ============================================================================
// 2. Coalesced On-the-Fly Q5_K / Q6_K (SoA64 + Raw) -> FWHT-64 Q4_0_SOA64 Repack
//    Grid: dim3(nu = K/256, n_rb_total, B), Block: dim3(256) (3 blk/CU, 18.9 KB LDS, 0 B spill)
//    GU=true:  n_rb_total = 2 * (n_ff/64), mat=0 Gate [0..n_ff/64-1], mat=1 Up [n_ff/64..2*n_ff/64-1]
//    GU=false: n_rb_total = n_embd/64, mat=0 Down
// ============================================================================
template <int T, bool GU, bool SOA>
__launch_bounds__(256, 3)
__global__ void gfx906_moe_repack_q56k_to_fwht_q40_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ n_groups,
    uint8_t* __restrict__ W_q40_batch,
    int g0,
    int n_embd,
    int n_ff,
    uint64_t up_off,
    uint64_t down_off,
    uint64_t soa_lo,
    uint64_t soa_hi,
    int filter) {
    static_assert(T == 13 || T == 14, "Supports Q5_K (13) and Q6_K (14)");

    const int u      = fw40_rfl(static_cast<int>(blockIdx.x));
    const int rb_tot = fw40_rfl(static_cast<int>(blockIdx.y));
    const int b_idx  = fw40_rfl(static_cast<int>(blockIdx.z));
    const int g_idx  = fw40_rfl(g0 + b_idx);
    const int ng     = fw40_rfl(*n_groups);
    if (g_idx >= ng) return;

    const uint64_t blob_u64 = fw40_rfl64(static_cast<uint64_t>(grp_ptr[g_idx]));
    if (filter != 0) {
        const bool is_soa = (soa_lo < soa_hi) && (blob_u64 >= soa_lo) && (blob_u64 < soa_hi);
        if ((filter > 0) ? !is_soa : is_soa) return;
    }

    const int K        = fw40_rfl(GU ? n_embd : n_ff);
    const int nu       = fw40_rfl(K >> 8);
    const int n_rb_mat = fw40_rfl(GU ? (n_ff >> 6) : (n_embd >> 6));
    const int n_rb_tot = fw40_rfl(GU ? (2 * n_rb_mat) : n_rb_mat);
    const int mat      = GU ? fw40_rfl(rb_tot >= n_rb_mat ? 1 : 0) : 0;
    const int rb       = GU ? fw40_rfl(rb_tot - mat * n_rb_mat) : rb_tot;

    const uint8_t* const blob_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(blob_u64));
    const uint64_t mat_off = GU ? (mat ? up_off : 0ull) : down_off;
    constexpr uint32_t kTileB = (T == 13) ? kQ5KSoaTileBytes : kQ6KSoaTileBytes;
    constexpr uint32_t kBlkB  = (T == 13) ? kQ5KBlkBytes : kQ6KBlkBytes;
    Fw40GPtr const w_base = SOA
        ? fw40_uniform_gptr(blob_ptr + mat_off + (static_cast<size_t>(rb) * static_cast<size_t>(nu) + static_cast<size_t>(u)) * kTileB)
        : fw40_uniform_gptr(blob_ptr + mat_off + static_cast<size_t>(u) * kBlkB);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = fw40_rfl(tid >> 6);
    const int lane = tid & 63;

    const uint32_t raw_row_off = SOA
        ? 0u
        : static_cast<uint32_t>(static_cast<size_t>((rb << 6) | lane) * static_cast<size_t>(nu) * kBlkB);

    __shared__ __align__(16) float    sm_w[64][68];    // 17,408 B (16B-aligned rows)
    __shared__ __align__(16) uint32_t sm_qs[2][64][4]; //  2,048 B
    __shared__ __align__(16) uint16_t sm_d[2][64];     //    256 B

    uint8_t* const dst_tile = W_q40_batch +
        ((static_cast<size_t>(b_idx) * static_cast<size_t>(n_rb_tot) + static_cast<size_t>(rb_tot)) *
         static_cast<size_t>(nu) + static_cast<size_t>(u)) * kQ40SoaFullTileB;

    // Load super-block header once per CTA (Q5_K: d, dmin, scales[12]; Q6_K: d)
    uint32_t hdr0 = 0u, hdr1 = 0u, hdr2 = 0u, hdr3 = 0u;
    if constexpr (T == 13) {
        const uint32_t l4 = static_cast<uint32_t>(lane) << 2;
        if constexpr (SOA) {
            hdr0 = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(w_base + l4);
            hdr1 = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(w_base + 256u + l4);
            hdr2 = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(w_base + 512u + l4);
            hdr3 = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(w_base + 768u + l4);
        } else {
            const mw40_u32x4a4 h4 = *reinterpret_cast<const FW40_AS1 mw40_u32x4a4*>(w_base + raw_row_off);
            hdr0 = h4[0]; hdr1 = h4[1]; hdr2 = h4[2]; hdr3 = h4[3];
        }
    } else {
        if constexpr (SOA) {
            hdr0 = *reinterpret_cast<const FW40_AS1 fw40_u16a2*>(w_base + (static_cast<uint32_t>(lane) << 1));
        } else {
            hdr0 = *reinterpret_cast<const FW40_AS1 fw40_u16a2*>(w_base + raw_row_off + 208u);
        }
    }

    // 4 phases of 64 contiguous weights: s = 0..3 -> K = u*256 + s*64 + [0..63]
#pragma nounroll
    for (int s = 0; s < 4; ++s) {
        // Step A: Coalesced dequant of 64 rows x 64 weights into sm_w[r][0..63]
        {
            const int lp = fw40_pin_v(lane);
            const uint32_t l16 = static_cast<uint32_t>(lp) << 4;
            if constexpr (T == 13) {
                // Wave 0: ib0 [0..15], Wave 1: ib0 [16..31], Wave 2: ib1 [0..15], Wave 3: ib1 [16..31]
                const int sub_g  = wave & 1;       // 0 -> [0..15], 1 -> [16..31]
                const int hi_nib = wave >> 1;      // 0 -> ib0 (lo nibble), 1 -> ib1 (hi nibble)
                const int ib     = s * 2 + hi_nib;
                fw40_u32x4a16 qlv_u, qhv_u;
                if constexpr (SOA) {
                    qlv_u = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(w_base + 3072u + static_cast<uint32_t>(2 * s + sub_g) * 1024u + l16);
                    qhv_u = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(w_base + 1024u + static_cast<uint32_t>(sub_g) * 1024u + l16);
                } else {
                    const mw40_u32x4a4 tql = *reinterpret_cast<const FW40_AS1 mw40_u32x4a4*>(w_base + raw_row_off + 48u + static_cast<uint32_t>(2 * s + sub_g) * 16u);
                    const mw40_u32x4a4 tqh = *reinterpret_cast<const FW40_AS1 mw40_u32x4a4*>(w_base + raw_row_off + 16u + static_cast<uint32_t>(sub_g) * 16u);
                    qlv_u = {tql[0], tql[1], tql[2], tql[3]};
                    qhv_u = {tqh[0], tqh[1], tqh[2], tqh[3]};
                }
                const float d     = fw40_h2_lo(hdr0);
                const float mdmin = -fw40_h2_hi(hdr0);
                const uint32_t sc_w = (s < 2) ? (hdr1 & 0x3F3F3F3Fu) : ((hdr3 & 0x0F0F0F0Fu) | ((hdr1 >> 2) & 0x30303030u));
                const uint32_t m_w  = (s < 2) ? (hdr2 & 0x3F3F3F3Fu) : (((hdr3 >> 4) & 0x0F0F0F0Fu) | ((hdr2 >> 2) & 0x30303030u));
                const int sh = ((s & 1) << 4) + (hi_nib << 3);
                const float s0 = d     * static_cast<float>((sc_w >> sh) & 0xFFu);
                const float s1 = mdmin * static_cast<float>((m_w  >> sh) & 0xFFu);
                const int k_base = wave * 16;
                const int lsh = hi_nib ? 4 : 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t qlw = qlv_u[w];
                    const uint32_t qhw = qhv_u[w];
                    const uint32_t u5 = ((qlw >> lsh) & 0x0F0F0F0Fu) | (((qhw >> ib) & 0x01010101u) << 4);
                    sm_w[lp][k_base + w * 4 + 0] = fmaf(s0, static_cast<float>((u5 >>  0) & 0xFFu), s1);
                    sm_w[lp][k_base + w * 4 + 1] = fmaf(s0, static_cast<float>((u5 >>  8) & 0xFFu), s1);
                    sm_w[lp][k_base + w * 4 + 2] = fmaf(s0, static_cast<float>((u5 >> 16) & 0xFFu), s1);
                    sm_w[lp][k_base + w * 4 + 3] = fmaf(s0, static_cast<float>((u5 >> 24) & 0xFFu), s1);
                }
            } else {
                // Q6_K: h = s >> 1 (0 or 1), hi_half = s & 1 (0 -> [0..63], 1 -> [64..127])
                // Wave 0..3: pair = wave >> 1 (0 or 1), sub_g = wave & 1 (0 or 1)
                const int h       = s >> 1;
                const int hi_half = s & 1;
                const int pair    = wave >> 1;
                const int sub_g   = wave & 1;
                const int st4     = h * 2 + pair;
                const uint32_t l4 = static_cast<uint32_t>(lp) << 2;
                fw40_u32x4a16 qlv_u, qhv_u;
                uint32_t sc4 = 0u;
                if constexpr (SOA) {
                    qlv_u = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(w_base + 1152u + static_cast<uint32_t>(2 * st4 + sub_g) * 1024u + l16);
                    qhv_u = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(w_base + 9344u + static_cast<uint32_t>(2 * h + sub_g) * 1024u + l16);
                    sc4   = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(w_base + 128u + static_cast<uint32_t>(2 * h + hi_half) * 256u + l4);
                } else {
                    const mw40_u32x4a2 tql = *reinterpret_cast<const FW40_AS1 mw40_u32x4a2*>(w_base + raw_row_off + static_cast<uint32_t>(2 * st4 + sub_g) * 16u);
                    const mw40_u32x4a2 tqh = *reinterpret_cast<const FW40_AS1 mw40_u32x4a2*>(w_base + raw_row_off + 128u + static_cast<uint32_t>(2 * h + sub_g) * 16u);
                    qlv_u = {tql[0], tql[1], tql[2], tql[3]};
                    qhv_u = {tqh[0], tqh[1], tqh[2], tqh[3]};
                    sc4   = *reinterpret_cast<const FW40_AS1 mw40_u32a2*>(w_base + raw_row_off + 192u + static_cast<uint32_t>(2 * h + hi_half) * 4u);
                }
                const float d  = fw40_h2_lo(hdr0);
                const float sc = d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((sc4 >> (wave * 8)) & 0xFFu)));
                const int lsh  = hi_half ? 4 : 0;
                const int hsh  = (hi_half ? 4 : 0) + (pair << 1);
                const int k_base = wave * 16;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t qlw = qlv_u[w];
                    const uint32_t qhw = qhv_u[w];
                    sm_w[lp][k_base + w * 4 + 0] = sc * static_cast<float>(mw40_q6_s8((qlw >>  0) & 0xFFu, lsh, (qhw >>  0) & 0xFFu, hsh));
                    sm_w[lp][k_base + w * 4 + 1] = sc * static_cast<float>(mw40_q6_s8((qlw >>  8) & 0xFFu, lsh, (qhw >>  8) & 0xFFu, hsh));
                    sm_w[lp][k_base + w * 4 + 2] = sc * static_cast<float>(mw40_q6_s8((qlw >> 16) & 0xFFu, lsh, (qhw >> 16) & 0xFFu, hsh));
                    sm_w[lp][k_base + w * 4 + 3] = sc * static_cast<float>(mw40_q6_s8((qlw >> 24) & 0xFFu, lsh, (qhw >> 24) & 0xFFu, hsh));
                }
            }
        }
        __syncthreads();

        // Step B: Each Wave64 transforms 8 rows simultaneously (2 iterations -> 16 rows/wave, ZERO ds_bpermute!)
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

        // Step C: Coalesced global stores of qs & d2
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
// 3. Batch MoE W4A4 sdot8 GEMM: BM=64 x BN=128 x BK=128 (2 blk/CU, <= 32 KB LDS, 0 B spill)
//    GU=true:  Fused Gate+Up + SwiGLU + q8_1 H epilogue
//    GU=false: Down -> FP32 out[ent_dst]
// ============================================================================
template <bool GU>
__launch_bounds__(256, 2)
__global__ void gfx906_moe_pf_w4a4_64x128_kernel(
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ ent_idx,
    const PfTile32* __restrict__ A_tiles,
    const uint8_t* __restrict__ W_q40_batch,
    uint8_t* __restrict__ hq_bytes,
    float* __restrict__ out,
    int g0,
    int g1_cap,
    int n_embd,
    int n_ff) {
    const int ng = fw40_rfl(*n_groups);
    if (ng <= 0 || g0 >= ng) return;
    const int g1    = fw40_rfl(min(g1_cap, ng));
    const int ti_lo = fw40_rfl(tile_off[g0]);
    const int ti_hi = fw40_rfl(tile_off[g1]);
    if (ti_lo >= ti_hi) return;

    const int n_rt = fw40_rfl(GU ? (n_ff >> 6) : (n_embd >> 7));
    const int pid  = fw40_rfl(static_cast<int>(blockIdx.x));
    const int ti   = fw40_rfl(ti_lo + pid / n_rt);
    if (ti >= ti_hi) return;
    const int rt   = fw40_rfl(pid - (ti - ti_lo) * n_rt);

    int lo = g0, hi = g1 - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid;
        else hi = mid - 1;
    }
    const int g_idx = fw40_rfl(lo);
    const int b_idx = fw40_rfl(g_idx - g0);
    const int e_lo  = fw40_rfl(grp_start[g_idx] + (ti - tile_off[g_idx]) * 64);
    const int e_hi  = fw40_rfl(min(grp_start[g_idx + 1], e_lo + 64));
    const int nv    = fw40_rfl(e_hi - e_lo);
    if (nv <= 0) return;

    const int K        = fw40_rfl(GU ? n_embd : n_ff);
    const int nu       = fw40_rfl(K >> 8);
    const int n_rb_mat = fw40_rfl(GU ? (n_ff >> 6) : (n_embd >> 6));
    const int n_rb_tot = fw40_rfl(GU ? (2 * n_rb_mat) : n_rb_mat);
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

    const int rb0 = GU ? rt : (rt * 2 + 0);
    const int rb1 = GU ? (n_rb_mat + rt) : (rt * 2 + 1);
    const PfTile32* const a_row_base = A_tiles + static_cast<size_t>(ti) * static_cast<size_t>(nu);
    const uint8_t*  const w_exp_base = W_q40_batch + static_cast<size_t>(b_idx) * static_cast<size_t>(n_rb_tot) * static_cast<size_t>(nu) * kQ40SoaFullTileB;
    const uint8_t*  const w0_base    = w_exp_base + static_cast<size_t>(rb0) * static_cast<size_t>(nu) * kQ40SoaFullTileB;
    const uint8_t*  const w1_base    = w_exp_base + static_cast<size_t>(rb1) * static_cast<size_t>(nu) * kQ40SoaFullTileB;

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
        const fw40_u32x4a16 wv1 = *reinterpret_cast<const FW40_AS1 fw40_u32x4a16*>(wp1 + q_off);
        pa  = make_uint4(av[0],  av[1],  av[2],  av[3]);
        pb0 = make_uint4(wv0[0], wv0[1], wv0[2], wv0[3]);
        pb1 = make_uint4(wv1[0], wv1[1], wv1[2], wv1[3]);
        if (half == 0) {
            if (g < 2) {
                Fw40GPtr wp = (g == 0) ? wp0 : wp1;
                const uint32_t d_off = 8192u + lp * 4u;
                psc[0] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 0u);
                psc[1] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 256u);
                psc[2] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 512u);
                psc[3] = *reinterpret_cast<const FW40_AS1 fw40_u32a4*>(wp + d_off + 768u);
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

    // Epilogue (recomputes indices from live l -> zero extra VGPRs across loop!)
    const int lp_e    = fw40_pin_v(l);
    const int a_off_e = ((g << 2) | (((lp_e >> 5) & 1) << 1) | ((lp_e >> 3) & 1)) * 4;
    const int b_off_e = ((((lp_e >> 4) & 1) << 3) | (lp_e & 7)) * 4;
    if constexpr (GU) {
        const int nb_ff  = n_ff >> 5;
        const int half_b = (lp_e >> 4) & 1;
        const int lane8  = lp_e & 7;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rel = a_off_e + i;
            const float g0v = acc[i][0], g1v = acc[i][1], g2v = acc[i][2], g3v = acc[i][3];
            const float h0 = (g0v * __builtin_amdgcn_rcpf(1.0f + __expf(-g0v))) * acc[i][4];
            const float h1 = (g1v * __builtin_amdgcn_rcpf(1.0f + __expf(-g1v))) * acc[i][5];
            const float h2 = (g2v * __builtin_amdgcn_rcpf(1.0f + __expf(-g2v))) * acc[i][6];
            const float h3 = (g3v * __builtin_amdgcn_rcpf(1.0f + __expf(-g3v))) * acc[i][7];
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0xb1, 0xf, 0xf, false)));
            amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x4e, 0xf, 0xf, false)));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
            if (rel < nv) {
                const bool ok = (amax > 0.0f) && isfinite(amax);
                const float d_inv = ok ? (127.0f / amax) : 0.0f;
                const float d     = ok ? (1.0f / d_inv) : 0.0f;
                uint8_t* hb = hq_bytes + (static_cast<size_t>(e_lo + rel) * static_cast<size_t>(nb_ff) +
                                          static_cast<size_t>(rt * 2 + half_b)) * kQ81BlkBytes;
                *reinterpret_cast<uint32_t*>(hb + 4u + static_cast<uint32_t>(lane8) * 4u) = mw40_q8_pack4(h0, h1, h2, h3, d_inv);
                if (lane8 == 0) *reinterpret_cast<float*>(hb) = d;
            }
        }
    } else {
        const int c0 = (rt << 7) + b_off_e;
        const int c1 = c0 + 64;
        const bool align_ok = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rel = a_off_e + i;
            if (rel >= nv) continue;
            const int dst_row = ent_idx[e_lo + rel];
            float* yr = out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd);
            if (align_ok) {
                *reinterpret_cast<float4*>(yr + c0) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                *reinterpret_cast<float4*>(yr + c1) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) yr[c0 + j] = acc[i][j];
#pragma unroll
                for (int j = 0; j < 4; ++j) yr[c1 + j] = acc[i][4 + j];
            }
        }
    }
}

// ============================================================================
// 4. Lazy Reusable Scratch Workspace (+0 B when mode() == 0) & Launchers
// ============================================================================
struct MoeW4A4Workspace {
    std::mutex mu;
    void*  buf   = nullptr;
    size_t bytes = 0;
    bool   oom   = false;

    void* ensure(size_t need) {
        if (oom) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (oom) return nullptr;
        if (bytes >= need && buf != nullptr) return buf;
        if (buf != nullptr) {
            (void) hipFree(buf);
            buf = nullptr;
            bytes = 0;
        }
        const size_t alloc_b = (need + 65535u) & ~size_t(65535u);
        if (hipMalloc(&buf, alloc_b) != hipSuccess) {
            (void) hipGetLastError();
            buf = nullptr;
            bytes = 0;
            oom = true;
            return nullptr;
        }
        bytes = alloc_b;
        return buf;
    }
};

inline MoeW4A4Workspace& workspace() {
    static MoeW4A4Workspace ws;
    return ws;
}

template <int T, bool GU>
inline bool launch_64x128_typed(
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_idx,
    const void* A_q81, void* hq_bytes, float* out,
    int cap_groups, int n_embd, int n_ff, uint64_t up_off, uint64_t down_off,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    const int K        = GU ? n_embd : n_ff;
    const int nu       = K >> 8;
    const int n_rb_mat = GU ? (n_ff >> 6) : (n_embd >> 6);
    const int n_rb_tot = GU ? (2 * n_rb_mat) : n_rb_mat;
    const int n_rt     = GU ? (n_ff >> 6) : (n_embd >> 7);
    if (tiles_ub <= 0 || cap_groups <= 0 || nu <= 0 || n_rt <= 0) return false;

    const int B = std::min(kExpertBatch, cap_groups);
    const size_t w_batch_bytes = (static_cast<size_t>(B) * static_cast<size_t>(n_rb_tot) * static_cast<size_t>(nu) * kQ40SoaFullTileB + 255u) & ~size_t(255u);
    const size_t a_tiles_bytes = static_cast<size_t>(tiles_ub) * static_cast<size_t>(nu) * sizeof(PfTile32);
    void* ws = workspace().ensure(w_batch_bytes + a_tiles_bytes);
    if (ws == nullptr) return false;

    uint8_t*  const w_batch = static_cast<uint8_t*>(ws);
    PfTile32* const a_tiles = reinterpret_cast<PfTile32*>(w_batch + w_batch_bytes);

    // 1. Quantize all active tiles' q8_1 activations -> FWHT-64 PfTile32 ONCE
    hipLaunchKernelGGL(
        (gfx906_moe_quant_q81_to_fwht_q40_kernel<GU>),
        dim3(static_cast<unsigned>(tiles_ub), static_cast<unsigned>(nu)),
        dim3(256), 0, stream,
        grp_start, n_groups, tile_off, ent_idx,
        reinterpret_cast<const uint8_t*>(A_q81), a_tiles, K);

    // 2. Process experts in batches of B=32 (async on GPU stream, 0 host sync!)
    const unsigned gemm_grid = static_cast<unsigned>(tiles_ub * static_cast<int64_t>(n_rt));
    for (int g0 = 0; g0 < cap_groups; g0 += B) {
        const int cur_b = std::min(B, cap_groups - g0);
        const dim3 rgrid(static_cast<unsigned>(nu), static_cast<unsigned>(n_rb_tot), static_cast<unsigned>(cur_b));
        if (soa_lo < soa_hi) {
            if (!has_loan) {
                hipLaunchKernelGGL(
                    (gfx906_moe_repack_q56k_to_fwht_q40_kernel<T, GU, true>),
                    rgrid, dim3(256), 0, stream,
                    grp_ptr, n_groups, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
            } else {
                hipLaunchKernelGGL(
                    (gfx906_moe_repack_q56k_to_fwht_q40_kernel<T, GU, true>),
                    rgrid, dim3(256), 0, stream,
                    grp_ptr, n_groups, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 1);
                hipLaunchKernelGGL(
                    (gfx906_moe_repack_q56k_to_fwht_q40_kernel<T, GU, false>),
                    rgrid, dim3(256), 0, stream,
                    grp_ptr, n_groups, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, -1);
            }
        } else {
            hipLaunchKernelGGL(
                (gfx906_moe_repack_q56k_to_fwht_q40_kernel<T, GU, false>),
                rgrid, dim3(256), 0, stream,
                grp_ptr, n_groups, w_batch, g0, n_embd, n_ff, up_off, down_off, 0ull, 0ull, 0);
        }

        hipLaunchKernelGGL(
            (gfx906_moe_pf_w4a4_64x128_kernel<GU>),
            dim3(gemm_grid), dim3(256), 0, stream,
            grp_start, n_groups, tile_off, ent_idx, a_tiles, w_batch,
            reinterpret_cast<uint8_t*>(hq_bytes), out, g0, g0 + cur_b, n_embd, n_ff);
    }
    return true;
}

inline bool launch_gu_64x128(
    int gu_type, int64_t n_embd, int64_t n_ff, size_t up_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_tok, int64_t cap_groups,
    const void* x_q8_1, void* hq,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    if (mode() < 1 || !layout_supported(gu_type, n_embd, n_ff)) return false;
    if (gu_type == 13)
        return launch_64x128_typed<13, true>(grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_q8_1, hq, nullptr,
                                             (int)cap_groups, (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                             tiles_ub, soa_lo, soa_hi, has_loan, stream);
    return launch_64x128_typed<14, true>(grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_q8_1, hq, nullptr,
                                         (int)cap_groups, (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                         tiles_ub, soa_lo, soa_hi, has_loan, stream);
}

inline bool launch_down_64x128(
    int d_type, int64_t n_embd, int64_t n_ff, size_t up_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_dst, int64_t cap_groups,
    const void* hq, float* out,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    if (mode() < 2 || !layout_supported(d_type, n_embd, n_ff)) return false;
    if (d_type == 13)
        return launch_64x128_typed<13, false>(grp_ptr, grp_start, n_groups, tile_off, ent_dst, hq, nullptr, out,
                                              (int)cap_groups, (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                              tiles_ub, soa_lo, soa_hi, has_loan, stream);
    return launch_64x128_typed<14, false>(grp_ptr, grp_start, n_groups, tile_off, ent_dst, hq, nullptr, out,
                                          (int)cap_groups, (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                          tiles_ub, soa_lo, soa_hi, has_loan, stream);
}

}  // namespace strata::kernels::gfx906_moe_w4a4

#endif  // defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_W4A4_STANDALONE)
