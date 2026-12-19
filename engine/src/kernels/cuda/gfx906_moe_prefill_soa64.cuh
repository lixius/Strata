// engine/src/kernels/cuda/gfx906_moe_prefill_soa64.cuh
// Stage Q4-17 Pillar A (MI50 gfx906): Dedicated Q5_K & Q6_K MoE FFN Prefill GEMM (SoA64 + Raw GGUF).
//
// Replaces legacy i8b64_kernel<13/14> (~15.8 TOP/s, 11.4-11.8% sdot4 ratio, 40 B VGPR spill on Q5_K,
// un-overlapped serial weight loads, 3.64x/2.59x redundant super-block reads, backwards L2 grid order)
// with a quarter-wave BM=64 x BN=128 x BK=64 (4x8/thread, 256T, 2 blocks/CU, <=31.7 KB LDS, 0 B spill)
// sdot4 GEMM:
//   - Full 24-VGPR ping-pong LDS fragment pipeline hiding 100% of ds_read_b128 latency behind 32-sdot4
//     mac_steps (Q5_K: rolled p=2..5; Q6_K GU: rolled h16; Q6_K Down: unrolled h16=0/1 with single As_d
//     load + overlapped p=4 prefetch).
//   - pf_pin_v LICM barriers + recomputed epilogue indices (half_b/lane8 from b_off0) keeping ALL 8
//     instantiations strictly at 0 B spill while keeping 100% overlapped super-block hdr/qh/ql/A prefetch!
//   - Super-block-aware software pipeline: 1.00x exact weight traffic (Q6_K pairs (4h+0,4h+2) & (4h+1,4h+3)).
//   - Fused Gate+Up + SwiGLU + FP32-scale q8_1 quantization with ZERO LDS exchange & 3-op DPP+swizzle amax.
//   - 1D L2-local grid order (pid = ti * n_rt + rt): all 8 GU / 16 Down row-tiles share the same A tile in L2.
//   - Handles BOTH resident SoA64 slots (SOA=true) and streamed/loaned raw GGUF slots (SOA=false) with
//     zero dead branches inside hot kernels (filter = 0 all / +1 SoA64-only / -1 raw-only).
//
// Feature gate:
//   STRATA_GFX906_MOE_PF_SOA64=0  opt-out back to legacy i8_expert.cuh path
//   Auto-disabled under STRATA_BIT_EXACT=1 or explicit STRATA_I8_TM.
//   Guarded on n_embd % 256 == 0 && n_ff % 256 == 0 (preserves flash_next n_ff=640 untouched).
#pragma once

#if defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_MOE_PF_STANDALONE)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::gfx906_moe_pf {

#define MOEPF_AS1 __attribute__((address_space(1)))
typedef uint16_t pf_u16a2    __attribute__((aligned(2)));
typedef uint32_t pf_u32a2    __attribute__((aligned(2)));
typedef uint32_t pf_u32a4    __attribute__((aligned(4)));
typedef uint32_t pf_u32x4a2  __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t pf_u32x4a4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t pf_u32x4a16 __attribute__((ext_vector_type(4), aligned(16)));
using PfGPtr = const MOEPF_AS1 uint8_t*;

static constexpr uint32_t kQ5KSoaTileBytes = 11264u;   // 64 rows x 176 B
static constexpr uint32_t kQ6KSoaTileBytes = 13440u;   // 64 rows x 210 B
static constexpr uint32_t kQ5KBlkBytes     = 176u;
static constexpr uint32_t kQ6KBlkBytes     = 210u;
static constexpr uint32_t kQ81BlkBytes     = 36u;      // {float d; int8_t qs[32];}

__device__ __forceinline__ int32_t pf_sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ int32_t pf_sdot4_0(int32_t a, int32_t b) {
#if defined(__gfx906__)
    int32_t r;
    __asm__("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return __builtin_amdgcn_sdot4(a, b, 0, false);
#endif
}

__device__ __forceinline__ int pf_rfl(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint64_t pf_rfl64(uint64_t v) {
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(v))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(v >> 32))));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Prevents LLVM LICM from cloning derived address VGPRs across the dot loop (same trick as pa906_pin_v).
__device__ __forceinline__ int pf_pin_v(int v) {
#if defined(__gfx906__)
    __asm__("" : "+v"(v));
#endif
    return v;
}

__device__ __forceinline__ PfGPtr pf_uniform_gptr(const uint8_t* p) {
    return reinterpret_cast<PfGPtr>(static_cast<uintptr_t>(pf_rfl64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)))));
}

__device__ __forceinline__ float pf_h2f(uint32_t h16) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h16)));
}

__device__ __forceinline__ uint32_t pf_q6_unpack4(uint32_t ql, int lsh, uint32_t qh, int hsh) {
    const uint32_t lo = (ql >> lsh) & 0x0F0F0F0Fu;
    const uint32_t hi = ((qh >> hsh) & 0x03030303u) << 4;
    return ((lo | hi) + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t pf_q8_pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) -> uint32_t {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return static_cast<uint32_t>(x & 0xFF);
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

template <int T>
struct PfSmem128;

template <>
struct PfSmem128<13> {
    alignas(16) uint32_t As[2][16][64];      //  8,192 B
    alignas(16) uint32_t Bs[2][16][128];     // 16,384 B
    alignas(16) float    As_d[2][2][64];     //  1,024 B
    alignas(16) float    Bs_s0[2][2][128];   //  2,048 B  (d * sc)
    alignas(16) float    Bs_s1[2][2][128];   //  2,048 B  (-dmin * m)
    alignas(16) float    As_sum0[2][2][64];  //  1,024 B  (sum of a[0..15])
    alignas(16) float    As_sum1[2][2][64];  //  1,024 B  (sum of a[16..31])
};                                           // Total: 31,744 B <= 32,768 B (2 blocks/CU)

template <>
struct PfSmem128<14> {
    alignas(16) uint32_t As[2][16][64];      //  8,192 B
    alignas(16) uint32_t Bs[2][16][128];     // 16,384 B
    alignas(16) float    As_d[2][2][64];     //  1,024 B
    alignas(16) float    Bs_s0[2][2][128];   //  2,048 B  (d * s_lo)
    alignas(16) float    Bs_s1[2][2][128];   //  2,048 B  (d * s_hi)
};                                           // Total: 29,696 B <= 32,768 B (2 blocks/CU)

static_assert(sizeof(PfSmem128<13>) <= 32768, "PfSmem128<13> must fit 2 blocks/CU (<= 32 KB)");
static_assert(sizeof(PfSmem128<14>) <= 32768, "PfSmem128<14> must fit 2 blocks/CU (<= 32 KB)");

// ============================================================================
// Quarter-Wave BM=64 x BN=128 x BK=64 MoE Prefill GEMM Kernel (256T, 2 blk/CU)
//   T   : 13 (Q5_K) or 14 (Q6_K)
//   GU  : true (Gate+Up + SwiGLU + q8_1 H), false (Down -> FP32 out[ent_dst])
//   SOA : true (64-row SoA64 VRAM slots), false (raw GGUF blobs)
//   filter: 0 = run all experts, +1 = SoA64 experts only, -1 = raw GGUF experts only
// ============================================================================
template <int T, bool GU, bool SOA>
__launch_bounds__(256, 2)
__global__ void gfx906_moe_pf_64x128_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ tile_off,
    const int32_t* __restrict__ ent_idx,
    const uint8_t* __restrict__ A_bytes,
    uint8_t* __restrict__ hq_bytes,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    uint64_t up_off,
    uint64_t down_off,
    uint64_t soa_lo,
    uint64_t soa_hi,
    int filter) {
    static_assert(T == 13 || T == 14, "gfx906_moe_pf_64x128_kernel supports Q5_K (13) and Q6_K (14)");

    const int n_rt = pf_rfl(GU ? (n_ff >> 6) : (n_embd >> 7));
    const int pid  = pf_rfl(static_cast<int>(blockIdx.x));
    const int ti   = pf_rfl(pid / n_rt);
    const int rt   = pf_rfl(pid - ti * n_rt);

    const int ng = pf_rfl(*n_groups);
    if (ng <= 0 || ti >= pf_rfl(tile_off[ng])) return;

    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid;
        else hi = mid - 1;
    }
    const int g_idx = pf_rfl(lo);
    const int e_lo  = pf_rfl(grp_start[g_idx] + (ti - tile_off[g_idx]) * 64);
    const int e_hi  = pf_rfl(min(grp_start[g_idx + 1], e_lo + 64));
    const int nv    = pf_rfl(e_hi - e_lo);
    if (nv <= 0) return;

    const uint64_t blob_u64 = pf_rfl64(static_cast<uint64_t>(grp_ptr[g_idx]));
    if (filter != 0) {
        const bool is_soa = (soa_lo < soa_hi) && (blob_u64 >= soa_lo) && (blob_u64 < soa_hi);
        if ((filter > 0) ? !is_soa : is_soa) return;
    }

    __shared__ PfSmem128<T> sm;

    const int tid    = static_cast<int>(threadIdx.x);
    const int g      = pf_rfl(tid >> 6);        // Wave64 id: 0..3 (SGPR)
    const int l      = tid & 63;                // Lane id: 0..63 (1 VGPR)
    const int half_g = pf_rfl(g >> 1);          // SGPR
    const int sub_g  = pf_rfl(g & 1);           // SGPR

    const int K  = pf_rfl(GU ? n_embd : n_ff);
    const int nb = pf_rfl(K >> 8);
    const int ns = pf_rfl(K >> 6);
    if (ns <= 0) return;

    // Weight base pointers (uniform SGPR base per wave)
    const uint8_t* const blob_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(blob_u64));
    const uint64_t mat_off = GU ? (half_g ? up_off : 0ull) : down_off;
    const int rt64 = pf_rfl(GU ? rt : (rt * 2 + half_g));
    constexpr uint32_t kTileB = (T == 13) ? kQ5KSoaTileBytes : kQ6KSoaTileBytes;
    constexpr uint32_t kBlkB  = (T == 13) ? kQ5KBlkBytes : kQ6KBlkBytes;
    PfGPtr const w_base = SOA
        ? pf_uniform_gptr(blob_ptr + mat_off + static_cast<size_t>(rt64) * static_cast<size_t>(nb) * kTileB)
        : pf_uniform_gptr(blob_ptr + mat_off);
    const uint32_t w_row_off = SOA
        ? 0u
        : static_cast<uint32_t>(static_cast<size_t>((rt64 << 6) | l) * static_cast<size_t>(nb) * kBlkB);

    // Activation row offset (1 VGPR; validity checked against live l < nv)
    const uint32_t a_row_bytes = static_cast<uint32_t>((K >> 5) * static_cast<int>(kQ81BlkBytes));
    const uint32_t a_row_off = (l < nv)
        ? (static_cast<uint32_t>(GU ? ent_idx[e_lo + l] : (e_lo + l)) * a_row_bytes)
        : 0u;
    const int a_blk  = half_g;
    const int a_half = sub_g;
    const int a_k0   = pf_rfl(g * 4);

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    // Overlapped prefetch & super-block header registers
    pf_u32x4a4 pb_ql  = {0u, 0u, 0u, 0u};
    pf_u32x4a4 qh_cur = {0u, 0u, 0u, 0u};
    pf_u32x4a4 pa_q   = {0u, 0u, 0u, 0u};
    float pa_d = 0.0f;
    uint32_t hdr0 = 0u, hdr1 = 0u, hdr2 = 0u, hdr3 = 0u;

    auto load_w_hdr = [&](int sb, int h) {
        const int lp = pf_pin_v(l);
        const uint32_t l16 = static_cast<uint32_t>(lp) << 4;
        if constexpr (T == 13) {
            (void) h;
            if constexpr (SOA) {
                const uint32_t l4 = static_cast<uint32_t>(lp) << 2;
                PfGPtr tp = w_base + static_cast<size_t>(sb) * kQ5KSoaTileBytes;
                qh_cur = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a16*>(tp + 1024u + static_cast<uint32_t>(sub_g) * 1024u + l16);
                if (sub_g == 0) {
                    hdr0 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + l4);
                    hdr1 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + 256u + l4);
                    hdr2 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + 512u + l4);
                    hdr3 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + 768u + l4);
                }
            } else {
                PfGPtr bp = w_base + static_cast<size_t>(sb) * kQ5KBlkBytes;
                qh_cur = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a4*>(bp + w_row_off + 16u + static_cast<uint32_t>(sub_g) * 16u);
                if (sub_g == 0) {
                    const pf_u32x4a4 h4 = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a4*>(bp + w_row_off);
                    hdr0 = h4[0]; hdr1 = h4[1]; hdr2 = h4[2]; hdr3 = h4[3];
                }
            }
        } else {
            if constexpr (SOA) {
                const uint32_t l2 = static_cast<uint32_t>(lp) << 1;
                const uint32_t l4 = static_cast<uint32_t>(lp) << 2;
                PfGPtr tp = w_base + static_cast<size_t>(sb) * kQ6KSoaTileBytes;
                qh_cur = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a16*>(tp + 9344u + static_cast<uint32_t>(2 * h + sub_g) * 1024u + l16);
                if (sub_g == 0) {
                    if (h == 0) hdr0 = *reinterpret_cast<const MOEPF_AS1 pf_u16a2*>(tp + l2);
                    hdr1 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + 128u + static_cast<uint32_t>(2 * h + 0) * 256u + l4);
                    hdr2 = *reinterpret_cast<const MOEPF_AS1 pf_u32a4*>(tp + 128u + static_cast<uint32_t>(2 * h + 1) * 256u + l4);
                }
            } else {
                PfGPtr bp = w_base + static_cast<size_t>(sb) * kQ6KBlkBytes;
                qh_cur = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a2*>(bp + w_row_off + 128u + static_cast<uint32_t>(2 * h + sub_g) * 16u);
                if (sub_g == 0) {
                    if (h == 0) hdr0 = *reinterpret_cast<const MOEPF_AS1 pf_u16a2*>(bp + w_row_off + 208u);
                    hdr1 = *reinterpret_cast<const MOEPF_AS1 pf_u32a2*>(bp + w_row_off + 192u + static_cast<uint32_t>(2 * h + 0) * 4u);
                    hdr2 = *reinterpret_cast<const MOEPF_AS1 pf_u32a2*>(bp + w_row_off + 192u + static_cast<uint32_t>(2 * h + 1) * 4u);
                }
            }
        }
    };

    auto load_w_ql = [&](int sb, int st4) {
        const uint32_t l16 = static_cast<uint32_t>(pf_pin_v(l)) << 4;
        if constexpr (T == 13) {
            if constexpr (SOA) {
                PfGPtr tp = w_base + static_cast<size_t>(sb) * kQ5KSoaTileBytes;
                pb_ql = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a16*>(tp + 3072u + static_cast<uint32_t>(2 * st4 + sub_g) * 1024u + l16);
            } else {
                PfGPtr bp = w_base + static_cast<size_t>(sb) * kQ5KBlkBytes;
                pb_ql = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a4*>(bp + w_row_off + 48u + static_cast<uint32_t>(2 * st4 + sub_g) * 16u);
            }
        } else {
            if constexpr (SOA) {
                PfGPtr tp = w_base + static_cast<size_t>(sb) * kQ6KSoaTileBytes;
                pb_ql = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a16*>(tp + 1152u + static_cast<uint32_t>(2 * st4 + sub_g) * 1024u + l16);
            } else {
                PfGPtr bp = w_base + static_cast<size_t>(sb) * kQ6KBlkBytes;
                pb_ql = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a2*>(bp + w_row_off + static_cast<uint32_t>(2 * st4 + sub_g) * 16u);
            }
        }
    };

    auto load_a = [&](int st) {
        int kb_a;
        if constexpr (T == 13) {
            kb_a = (st << 1) + a_blk;
        } else {
            const int sb   = st >> 2;
            const int st4  = st & 3;
            const int h    = st4 >> 1;
            const int pair = st4 & 1;
            kb_a = (sb << 3) + (h << 2) + pair + (a_blk << 1);
        }
        PfGPtr ap = pf_uniform_gptr(A_bytes + static_cast<size_t>(kb_a) * kQ81BlkBytes);
        if (l < nv) {
            if (a_half == 0) {
                pa_d = *reinterpret_cast<const MOEPF_AS1 float*>(ap + a_row_off);
                pa_q = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a4*>(ap + a_row_off + 4u);
            } else {
                pa_q = *reinterpret_cast<const MOEPF_AS1 pf_u32x4a4*>(ap + a_row_off + 20u);
            }
        } else {
            pa_d = 0.0f;
            pa_q = pf_u32x4a4{0u, 0u, 0u, 0u};
        }
    };

    auto store_stage = [&](int buf, int st4) {
        const int lp      = pf_pin_v(l);
        const int b_kbase = sub_g * 4;
        const int w_row   = (half_g << 6) | lp;
        if constexpr (T == 13) {
            const int ib0 = st4 << 1;
            const int ib1 = ib0 + 1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlv = pb_ql[k];
                const uint32_t qhv = qh_cur[k];
                sm.Bs[buf][b_kbase + k][w_row]     = (qlv & 0x0F0F0F0Fu) | (((qhv >> ib0) & 0x01010101u) << 4);
                sm.Bs[buf][8 + b_kbase + k][w_row] = ((qlv >> 4) & 0x0F0F0F0Fu) | (((qhv >> ib1) & 0x01010101u) << 4);
            }
            if (sub_g == 0) {
                const float d     = pf_h2f(hdr0 & 0xFFFFu);
                const float mdmin = -pf_h2f(hdr0 >> 16);
                const uint32_t sc_w = (st4 < 2) ? (hdr1 & 0x3F3F3F3Fu) : ((hdr3 & 0x0F0F0F0Fu) | ((hdr1 >> 2) & 0x30303030u));
                const uint32_t m_w  = (st4 < 2) ? (hdr2 & 0x3F3F3F3Fu) : (((hdr3 >> 4) & 0x0F0F0F0Fu) | ((hdr2 >> 2) & 0x30303030u));
                const int sh0 = (st4 & 1) << 4;
                sm.Bs_s0[buf][0][w_row] = d     * static_cast<float>((sc_w >> sh0) & 0xFFu);
                sm.Bs_s1[buf][0][w_row] = mdmin * static_cast<float>((m_w  >> sh0) & 0xFFu);
                sm.Bs_s0[buf][1][w_row] = d     * static_cast<float>((sc_w >> (sh0 + 8)) & 0xFFu);
                sm.Bs_s1[buf][1][w_row] = mdmin * static_cast<float>((m_w  >> (sh0 + 8)) & 0xFFu);
            }
        } else {
            const int pair = st4 & 1;
            const int hsh0 = pair << 1;
            const int hsh1 = hsh0 + 4;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlv = pb_ql[k];
                const uint32_t qhv = qh_cur[k];
                sm.Bs[buf][b_kbase + k][w_row]     = pf_q6_unpack4(qlv, 0, qhv, hsh0);
                sm.Bs[buf][8 + b_kbase + k][w_row] = pf_q6_unpack4(qlv, 4, qhv, hsh1);
            }
            if (sub_g == 0) {
                const float d = pf_h2f(hdr0);
                const int p16 = pair << 4;
                sm.Bs_s0[buf][0][w_row] = d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((hdr1 >> p16) & 0xFFu)));
                sm.Bs_s1[buf][0][w_row] = d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((hdr1 >> (p16 + 8)) & 0xFFu)));
                sm.Bs_s0[buf][1][w_row] = d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((hdr2 >> p16) & 0xFFu)));
                sm.Bs_s1[buf][1][w_row] = d * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((hdr2 >> (p16 + 8)) & 0xFFu)));
            }
        }

        sm.As[buf][a_k0 + 0][lp] = pa_q[0];
        sm.As[buf][a_k0 + 1][lp] = pa_q[1];
        sm.As[buf][a_k0 + 2][lp] = pa_q[2];
        sm.As[buf][a_k0 + 3][lp] = pa_q[3];
        if (a_half == 0) sm.As_d[buf][a_blk][lp] = pa_d;
        if constexpr (T == 13) {
            int s = pf_sdot4_0(static_cast<int32_t>(pa_q[0]), 0x01010101);
            s = pf_sdot4(static_cast<int32_t>(pa_q[1]), 0x01010101, s);
            s = pf_sdot4(static_cast<int32_t>(pa_q[2]), 0x01010101, s);
            s = pf_sdot4(static_cast<int32_t>(pa_q[3]), 0x01010101, s);
            if (a_half == 0) sm.As_sum0[buf][a_blk][lp] = static_cast<float>(s);
            else             sm.As_sum1[buf][a_blk][lp] = static_cast<float>(s);
        }
    };

    // Prologue: stage 0
    load_w_hdr(0, 0);
    load_w_ql(0, 0);
    load_a(0);
    store_stage(0, 0);
    __syncthreads();

    int buf = 0;
#pragma nounroll
    for (int st = 0; st < ns; ++st) {
        const int nxt = buf ^ 1;
        const int nxt_st = st + 1;
        if (nxt_st < ns) {
            const int nxt_sb  = nxt_st >> 2;
            const int nxt_st4 = nxt_st & 3;
            if constexpr (T == 13) {
                if (nxt_st4 == 0) load_w_hdr(nxt_sb, 0);
            } else {
                if ((nxt_st4 & 1) == 0) load_w_hdr(nxt_sb, nxt_st4 >> 1);
            }
            load_w_ql(nxt_sb, nxt_st4);
            load_a(nxt_st);
        }
        __builtin_amdgcn_sched_barrier(0);

        // Derive a_off & b_off0 from pinned l INSIDE loop (prevents LICM from hoisting 6+ derived VGPRs across st!)
        const int lp     = pf_pin_v(l);
        const int a_off  = ((g << 2) | (((lp >> 5) & 1) << 1) | ((lp >> 3) & 1)) * 4;
        const int b_off0 = ((((lp >> 4) & 1) << 3) | (lp & 7)) * 4;
        const int b_off1 = b_off0 + 64;

        if constexpr (T == 13) {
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
                            ic[i][j] = first ? pf_sdot4_0(a[i], b[j]) : pf_sdot4(a[i], b[j], ic[i][j]);
                };

                uint4 a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 0][a_off]);
                uint4 b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off0]);
                uint4 b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off1]);
                uint4 a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 1][a_off]);
                uint4 b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off0]);
                uint4 b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, true);
                __builtin_amdgcn_sched_barrier(0);

                a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 2][a_off]);
                b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

#pragma nounroll
                for (int p = 2; p < 6; p += 2) {
                    a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + p + 1][a_off]);
                    b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + p + 1][b_off0]);
                    b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + p + 1][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac_step(a0_0, b0_0, b1_0, false);
                    __builtin_amdgcn_sched_barrier(0);

                    a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + p + 2][a_off]);
                    b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + p + 2][b_off0]);
                    b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + p + 2][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac_step(a0_1, b0_1, b1_1, false);
                    __builtin_amdgcn_sched_barrier(0);
                }

                a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 7][a_off]);
                b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 7][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 7][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, false);
                __builtin_amdgcn_sched_barrier(0);

                const float4 sa0 = *reinterpret_cast<const float4*>(&sm.As_d[buf][bk_sub][a_off]);
                const float4 sb0 = *reinterpret_cast<const float4*>(&sm.Bs_s0[buf][bk_sub][b_off0]);
                const float4 sb1 = *reinterpret_cast<const float4*>(&sm.Bs_s0[buf][bk_sub][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

                const float sa[4] = {sa0.x, sa0.y, sa0.z, sa0.w};
                const float sb[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
                // Overlap min-term LDS loads with i=2..3 ic fold (ic[0..1] already freed 16 VGPRs!)
                const float4 sm0 = *reinterpret_cast<const float4*>(&sm.As_sum0[buf][bk_sub][a_off]);
                const float4 sm1 = *reinterpret_cast<const float4*>(&sm.As_sum1[buf][bk_sub][a_off]);
                const float4 mn0 = *reinterpret_cast<const float4*>(&sm.Bs_s1[buf][bk_sub][b_off0]);
                const float4 mn1 = *reinterpret_cast<const float4*>(&sm.Bs_s1[buf][bk_sub][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int i = 2; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(sa[i] * sb[j], static_cast<float>(ic[i][j]), acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);

                const float sas[4] = {
                    sa[0] * (sm0.x + sm1.x), sa[1] * (sm0.y + sm1.y),
                    sa[2] * (sm0.z + sm1.z), sa[3] * (sm0.w + sm1.w)
                };
                const float mn[8] = {mn0.x, mn0.y, mn0.z, mn0.w, mn1.x, mn1.y, mn1.z, mn1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(mn[j], sas[i], acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else if constexpr (!GU) {
            // Q6_K Down (!GU): unrolled h16=0/1 inside rolled bk_sub -> sa loaded once, zero h16 branch/select,
            // and p=4 LDS reads overlapped behind h16=0's i=2..3 fold (vgpr=118-120, 0 B spill, 22.52 TOP/s).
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
                            ic[i][j] = first ? pf_sdot4_0(a[i], b[j]) : pf_sdot4(a[i], b[j], ic[i][j]);
                };

                // --- Half 0: p = 0..3 (Bs_s0) ---
                uint4 a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 0][a_off]);
                uint4 b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off0]);
                uint4 b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off1]);
                uint4 a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 1][a_off]);
                uint4 b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off0]);
                uint4 b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, true);
                __builtin_amdgcn_sched_barrier(0);

                a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 2][a_off]);
                b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

                a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 3][a_off]);
                b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 3][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 3][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, false);
                __builtin_amdgcn_sched_barrier(0);

                const float4 sa0 = *reinterpret_cast<const float4*>(&sm.As_d[buf][bk_sub][a_off]);
                const float4 sb0 = *reinterpret_cast<const float4*>(&sm.Bs_s0[buf][bk_sub][b_off0]);
                const float4 sb1 = *reinterpret_cast<const float4*>(&sm.Bs_s0[buf][bk_sub][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

                const float sa[4] = {sa0.x, sa0.y, sa0.z, sa0.w};
                const float sb_lo[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(sa[i] * sb_lo[j], static_cast<float>(ic[i][j]), acc[i][j]);
                // Overlap p=4 LDS prefetch with i=2..3 fold (ic[0..1] dead -> 16 free VGPRs!)
                a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 4][a_off]);
                b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 4][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 4][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int i = 2; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(sa[i] * sb_lo[j], static_cast<float>(ic[i][j]), acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);

                // --- Half 1: p = 4..7 (Bs_s1, reuses sa[4]!) ---
                a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 5][a_off]);
                b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 5][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 5][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, true);
                __builtin_amdgcn_sched_barrier(0);

                a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 6][a_off]);
                b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 6][b_off0]);
                b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 6][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

                a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 7][a_off]);
                b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 7][b_off0]);
                b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 7][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_0, b0_0, b1_0, false);
                __builtin_amdgcn_sched_barrier(0);

                const float4 sb2 = *reinterpret_cast<const float4*>(&sm.Bs_s1[buf][bk_sub][b_off0]);
                const float4 sb3 = *reinterpret_cast<const float4*>(&sm.Bs_s1[buf][bk_sub][b_off1]);
                __builtin_amdgcn_sched_barrier(0);
                mac_step(a0_1, b0_1, b1_1, false);
                __builtin_amdgcn_sched_barrier(0);

                const float sb_hi[8] = {sb2.x, sb2.y, sb2.z, sb2.w, sb3.x, sb3.y, sb3.z, sb3.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[i][j] = fmaf(sa[i] * sb_hi[j], static_cast<float>(ic[i][j]), acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            // Q6_K GU: rolled h16=0/1 inside rolled bk_sub keeps SwiGLU+Q8_1 epilogue at 115-117 VGPR, 0 B spill!
#pragma nounroll
            for (int bk_sub = 0; bk_sub < 2; ++bk_sub) {
#pragma nounroll
                for (int h16 = 0; h16 < 2; ++h16) {
                    const int k_base = bk_sub * 8 + h16 * 4;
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
                                ic[i][j] = first ? pf_sdot4_0(a[i], b[j]) : pf_sdot4(a[i], b[j], ic[i][j]);
                    };

                    uint4 a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 0][a_off]);
                    uint4 b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off0]);
                    uint4 b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 0][b_off1]);
                    uint4 a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 1][a_off]);
                    uint4 b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off0]);
                    uint4 b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 1][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac_step(a0_0, b0_0, b1_0, true);
                    __builtin_amdgcn_sched_barrier(0);

                    a0_0 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 2][a_off]);
                    b0_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off0]);
                    b1_0 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 2][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac_step(a0_1, b0_1, b1_1, false);
                    __builtin_amdgcn_sched_barrier(0);

                    a0_1 = *reinterpret_cast<const uint4*>(&sm.As[buf][k_base + 3][a_off]);
                    b0_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 3][b_off0]);
                    b1_1 = *reinterpret_cast<const uint4*>(&sm.Bs[buf][k_base + 3][b_off1]);
                    __builtin_amdgcn_sched_barrier(0);
                    mac_step(a0_0, b0_0, b1_0, false);
                    __builtin_amdgcn_sched_barrier(0);

                    const float* sb_row = (h16 == 0) ? sm.Bs_s0[buf][bk_sub] : sm.Bs_s1[buf][bk_sub];
                    const float4 sa0 = *reinterpret_cast<const float4*>(&sm.As_d[buf][bk_sub][a_off]);
                    const float4 sb0 = *reinterpret_cast<const float4*>(&sb_row[b_off0]);
                    const float4 sb1 = *reinterpret_cast<const float4*>(&sb_row[b_off1]);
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
            }
        }

        if (nxt_st < ns) {
            store_stage(nxt, nxt_st & 3);
            __syncthreads();
            buf = nxt;
        }
    }

    // Epilogue (recomputes a_off, half_b, lane8 directly from live l -> zero extra VGPRs across loop!)
    const int lp_e   = pf_pin_v(l);
    const int a_off  = ((g << 2) | (((lp_e >> 5) & 1) << 1) | ((lp_e >> 3) & 1)) * 4;
    const int b_off0 = ((((lp_e >> 4) & 1) << 3) | (lp_e & 7)) * 4;
    if constexpr (GU) {
        const int nb_ff  = n_ff >> 5;
        const int half_b = (lp_e >> 4) & 1;
        const int lane8  = lp_e & 7;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rel = a_off + i;
            const float g0 = acc[i][0], g1 = acc[i][1], g2 = acc[i][2], g3 = acc[i][3];
            const float h0 = (g0 * __builtin_amdgcn_rcpf(1.0f + __expf(-g0))) * acc[i][4];
            const float h1 = (g1 * __builtin_amdgcn_rcpf(1.0f + __expf(-g1))) * acc[i][5];
            const float h2 = (g2 * __builtin_amdgcn_rcpf(1.0f + __expf(-g2))) * acc[i][6];
            const float h3 = (g3 * __builtin_amdgcn_rcpf(1.0f + __expf(-g3))) * acc[i][7];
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
                *reinterpret_cast<uint32_t*>(hb + 4u + static_cast<uint32_t>(lane8) * 4u) = pf_q8_pack4(h0, h1, h2, h3, d_inv);
                if (lane8 == 0) *reinterpret_cast<float*>(hb) = d;
            }
        }
    } else {
        const int c0 = (rt << 7) + b_off0;
        const int c1 = c0 + 64;
        const bool align_ok = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rel = a_off + i;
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
// Feature gate & host launchers
// ============================================================================
inline bool enabled() noexcept {
    static const bool on = [] {
        if (const char* be = std::getenv("STRATA_BIT_EXACT"); be != nullptr && be[0] == '1') return false;
        if (const char* v = std::getenv("STRATA_GFX906_MOE_PF_SOA64"); v != nullptr && v[0] != '\0') {
            return v[0] != '0';
        }
        return true;
    }();
    return on;
}

inline bool layout_supported(int t, int64_t n_embd, int64_t n_ff) noexcept {
    return (t == 13 || t == 14) &&
           n_embd > 0 && n_ff > 0 &&
           (n_embd % 256) == 0 && (n_ff % 256) == 0;
}

template <int T, bool GU>
inline void launch_64x128_typed(
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_idx,
    const void* A_bytes, void* hq_bytes, float* out,
    int n_embd, int n_ff, uint64_t up_off, uint64_t down_off,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    const int n_rt = GU ? (n_ff >> 6) : (n_embd >> 7);
    const unsigned grid = static_cast<unsigned>(tiles_ub * static_cast<int64_t>(n_rt));
    if (grid == 0u) return;
    const uint8_t* ap = reinterpret_cast<const uint8_t*>(A_bytes);
    uint8_t* hp = reinterpret_cast<uint8_t*>(hq_bytes);
    if (soa_lo < soa_hi) {
        if (!has_loan) {
            hipLaunchKernelGGL((gfx906_moe_pf_64x128_kernel<T, GU, true>), dim3(grid), dim3(256), 0, stream,
                               grp_ptr, grp_start, n_groups, tile_off, ent_idx, ap, hp, out,
                               n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
        } else {
            hipLaunchKernelGGL((gfx906_moe_pf_64x128_kernel<T, GU, true>), dim3(grid), dim3(256), 0, stream,
                               grp_ptr, grp_start, n_groups, tile_off, ent_idx, ap, hp, out,
                               n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 1);
            hipLaunchKernelGGL((gfx906_moe_pf_64x128_kernel<T, GU, false>), dim3(grid), dim3(256), 0, stream,
                               grp_ptr, grp_start, n_groups, tile_off, ent_idx, ap, hp, out,
                               n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, -1);
        }
    } else {
        hipLaunchKernelGGL((gfx906_moe_pf_64x128_kernel<T, GU, false>), dim3(grid), dim3(256), 0, stream,
                           grp_ptr, grp_start, n_groups, tile_off, ent_idx, ap, hp, out,
                           n_embd, n_ff, up_off, down_off, 0ull, 0ull, 0);
    }
}

inline bool launch_gu_64x128(
    int gu_type, int64_t n_embd, int64_t n_ff, size_t up_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_tok,
    const void* x_q8_1, void* hq,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    if (!layout_supported(gu_type, n_embd, n_ff)) return false;
    if (gu_type == 13)
        launch_64x128_typed<13, true>(grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_q8_1, hq, nullptr,
                                      (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                      tiles_ub, soa_lo, soa_hi, has_loan, stream);
    else
        launch_64x128_typed<14, true>(grp_ptr, grp_start, n_groups, tile_off, ent_tok, x_q8_1, hq, nullptr,
                                      (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                      tiles_ub, soa_lo, soa_hi, has_loan, stream);
    return true;
}

inline bool launch_down_64x128(
    int d_type, int64_t n_embd, int64_t n_ff, size_t up_off, size_t down_off,
    const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
    const int32_t* tile_off, const int32_t* ent_dst,
    const void* hq, float* out,
    int64_t tiles_ub, uint64_t soa_lo, uint64_t soa_hi, bool has_loan, hipStream_t stream) {
    if (!layout_supported(d_type, n_embd, n_ff)) return false;
    if (d_type == 13)
        launch_64x128_typed<13, false>(grp_ptr, grp_start, n_groups, tile_off, ent_dst, hq, nullptr, out,
                                       (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                       tiles_ub, soa_lo, soa_hi, has_loan, stream);
    else
        launch_64x128_typed<14, false>(grp_ptr, grp_start, n_groups, tile_off, ent_dst, hq, nullptr, out,
                                       (int)n_embd, (int)n_ff, (uint64_t)up_off, (uint64_t)down_off,
                                       tiles_ub, soa_lo, soa_hi, has_loan, stream);
    return true;
}

}  // namespace strata::kernels::gfx906_moe_pf

#endif  // defined(STRATA_HIP_GFX906) || defined(STRATA_GFX906_MOE_PF_STANDALONE)
