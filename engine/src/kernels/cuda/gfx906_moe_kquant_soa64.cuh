// engine/src/kernels/cuda/gfx906_moe_kquant_soa64.cuh
// Stage Q4-10 (gfx906 / MI50): In-Place Zero-Loss 64-Row SoA Q5_K & Q6_K MoE Experts (+0 B VRAM).
//
// Included once inside iq_kernels.cu's anonymous namespace (under STRATA_HIP_GFX906),
// BEFORE i8_expert.cuh so prefill's i8_load<13/14> can also read SoA64 VRAM slots directly.
//
// Why this breaks the MI50 MoE ceiling (~400 GB/s -> 690-830 GB/s):
//   Raw GGUF Q5_K (176 B) / Q6_K (210 B) super-blocks force 176 B / 210 B strided unaligned
//   flat_load gathers across threads, LDS staging of x, and Warp32 ds_bpermute reductions.
//   Repacking each 64-row x 256-elem tile in-place into 64-lane SoA (same exact byte count:
//   Q5_K = 64 * 176 = 11,264 B; Q6_K = 64 * 210 = 13,440 B; +0 B VRAM):
//     - Every Wave64 lane l=0..63 owns 1 output row -> 100% coalesced 16-byte global_load_dwordx4 slc
//     - Zero flat_load (explicit address_space(1) SADDR + address_space(4) s_load for x)
//     - Zero LDS staging for x (broadcast via scalar K$ s_load_dwordx4 / s_load_dword)
//     - Q5_K uses half-0 (elems 0..15, qh0) then half-1 (elems 16..31, qh1) -> <= 61 VGPR, 0 B spill, 4 w/SIMD
//     - Q5_K uses block_q8_1::ds.y directly (saves 2x sdot4 vs dot2(0x01010101, x))
//     - Preserves Stage Q4-8 SH9 fusion (blockIdx.y == 0 computes SoA16 Q8_0 shared expert with 0 dynamic LDS)
//
// Gate: STRATA_MOE_KQUANT_SOA64=1 (default on gfx906; set =0 to opt out cleanly).

#if defined(STRATA_HIP_GFX906)

#include <atomic>
#include <cstring>
#include <type_traits>

namespace moe_soa64 {

#define SOA64_AS_GLOBAL __attribute__((address_space(1)))
#define SOA64_AS_CONST  __attribute__((address_space(4)))

typedef uint16_t u16a2    __attribute__((aligned(2)));
typedef uint32_t u32a2    __attribute__((aligned(2)));
typedef uint32_t u32x4a2  __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t u32x4a4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x4a16 __attribute__((ext_vector_type(4), aligned(16)));
using GPtr  = const SOA64_AS_GLOBAL uint8_t*;
using CPtr  = const SOA64_AS_CONST block_q8_1*;
using CU32P = const SOA64_AS_CONST uint32_t*;

// Device-visible [lo, hi) byte range of the active SoA64 VRAM expert cache (0,0 when inactive).
__constant__ uint64_t g_dev_range[2] = {0ull, 0ull};

// Host-side state for fast dispatch & rare iq_dequant fallback.
static std::atomic<uint64_t> g_host_lo{0ull};
static std::atomic<uint64_t> g_host_hi{0ull};
static std::atomic<int64_t>  g_host_d_nb{0ll};
static std::atomic<bool>     g_host_has_loan{false};

static inline bool host_active() noexcept {
    return g_host_lo.load(std::memory_order_relaxed) < g_host_hi.load(std::memory_order_relaxed);
}
static inline bool sh9_t8_enabled() noexcept {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_MOE_SOA64_SH9_T8");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}
static inline bool host_contains(const void* p) noexcept {
    const uint64_t a = (uint64_t) (uintptr_t) p;
    const uint64_t lo = g_host_lo.load(std::memory_order_relaxed);
    const uint64_t hi = g_host_hi.load(std::memory_order_relaxed);
    return lo < hi && a >= lo && a < hi;
}
__device__ __forceinline__ bool dev_contains(uint64_t addr) {
    const uint64_t lo = g_dev_range[0];
    const uint64_t hi = g_dev_range[1];
    return lo < hi && addr >= lo && addr < hi;
}

__device__ __forceinline__ GPtr uniform_gptr(const uint8_t* p) {
    const uint64_t v = (uint64_t) (uintptr_t) p;
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v);
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (v >> 32));
    return (GPtr) (uintptr_t) (((uint64_t) hi << 32) | lo);
}
__device__ __forceinline__ CPtr uniform_cptr(const block_q8_1* p) {
    const uint64_t v = (uint64_t) (uintptr_t) p;
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v);
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (v >> 32));
    return (CPtr) (uintptr_t) (((uint64_t) hi << 32) | lo);
}
__device__ __forceinline__ u32x4a16 g_nt_u4(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(reinterpret_cast<const SOA64_AS_GLOBAL u32x4a16*>(base + byte_off));
}
__device__ __forceinline__ uint32_t g_nt_u32(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(base + byte_off));
}
__device__ __forceinline__ uint16_t g_nt_u16(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(reinterpret_cast<const SOA64_AS_GLOBAL uint16_t*>(base + byte_off));
}
__device__ __forceinline__ u32x4a4 g_ld_u4a4(GPtr base, uint32_t byte_off) {
    return *reinterpret_cast<const SOA64_AS_GLOBAL u32x4a4*>(base + byte_off);
}
__device__ __forceinline__ uint32_t g_ld_u32(GPtr base, uint32_t byte_off) {
    return *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(base + byte_off);
}
__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// ----------------------------------------------------------------------------
// Repack kernels: Raw GGUF -> 64-row SoA (exact same byte count, +0 B VRAM)
//
// Q5_K tile (64 rows x 256 elems = 11,264 B):
//   +0     .. +255   : dm[64]        (uint32_t half2{d, dmin})
//   +256   .. +1023  : scales[3][64] (3 x uint32_t = 12 bytes)
//   +1024  .. +3071  : qh[2][64]     (2 x uint4 = 32 bytes: qh[0..15], qh[16..31])
//   +3072  .. +11263 : qs[8][64]     (8 x uint4 = 128 bytes: pairs p=0..3, low/high 16B)
//
// Q6_K tile (64 rows x 256 elems = 13,440 B):
//   +0     .. +127   : d[64]         (uint16_t half)
//   +128   .. +1151  : scales[4][64] (4 x uint32_t = 16 int8 scales)
//   +1152  .. +9343  : ql[8][64]     (8 x uint4 = 128 bytes)
//   +9344  .. +13439 : qh[4][64]     (4 x uint4 = 64 bytes)
// ----------------------------------------------------------------------------
__global__ void gfx906_repack_q5k_soa64_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                               int n_rows, int nb) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_rows * nb) return;
    const int row = idx / nb;
    const int kb  = idx - row * nb;
    const int rt  = row >> 6;
    const int l   = row & 63;
    const uint8_t* sp = src + (size_t) idx * 176u;
    uint8_t* tp = dst + ((size_t) rt * (size_t) nb + (size_t) kb) * 11264u;
    reinterpret_cast<uint32_t*>(tp)[l] = *reinterpret_cast<const u32a2*>(sp);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        reinterpret_cast<uint32_t*>(tp + 256u + (size_t) i * 256u)[l] =
            *reinterpret_cast<const u32a2*>(sp + 4u + (size_t) i * 4u);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        reinterpret_cast<u32x4a16*>(tp + 1024u + (size_t) i * 1024u)[l] =
            *reinterpret_cast<const u32x4a2*>(sp + 16u + (size_t) i * 16u);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<u32x4a16*>(tp + 3072u + (size_t) i * 1024u)[l] =
            *reinterpret_cast<const u32x4a2*>(sp + 48u + (size_t) i * 16u);
    }
}

__global__ void gfx906_repack_q6k_soa64_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                               int n_rows, int nb) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_rows * nb) return;
    const int row = idx / nb;
    const int kb  = idx - row * nb;
    const int rt  = row >> 6;
    const int l   = row & 63;
    const uint8_t* sp = src + (size_t) idx * 210u;
    uint8_t* tp = dst + ((size_t) rt * (size_t) nb + (size_t) kb) * 13440u;
    reinterpret_cast<uint16_t*>(tp)[l] = *reinterpret_cast<const u16a2*>(sp + 208u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<uint32_t*>(tp + 128u + (size_t) i * 256u)[l] =
            *reinterpret_cast<const u32a2*>(sp + 192u + (size_t) i * 4u);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<u32x4a16*>(tp + 1152u + (size_t) i * 1024u)[l] =
            *reinterpret_cast<const u32x4a2*>(sp + (size_t) i * 16u);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        reinterpret_cast<u32x4a16*>(tp + 9344u + (size_t) i * 1024u)[l] =
            *reinterpret_cast<const u32x4a2*>(sp + 128u + (size_t) i * 16u);
    }
}

// ----------------------------------------------------------------------------
// Rare FP16 dequant fallback for SoA64 VRAM slots (if STRATA_EXPERT_I8=0 or tiny prompt)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void dequant_q5k_soa64_block(const uint8_t* tp, int l, __half* dst) {
    const uint32_t dm_raw = reinterpret_cast<const uint32_t*>(tp)[l];
    const uint32_t su0 = reinterpret_cast<const uint32_t*>(tp + 256u)[l];
    const uint32_t su1 = reinterpret_cast<const uint32_t*>(tp + 512u)[l];
    const uint32_t su2 = reinterpret_cast<const uint32_t*>(tp + 768u)[l];
    const float d = __half2float(__ushort_as_half((uint16_t) (dm_raw & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t) (dm_raw >> 16)));
    const uint32_t sc_lo = su0 & 0x3F3F3F3Fu;
    const uint32_t m_lo  = su1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi = (su2 & 0x0F0F0F0Fu) | ((su0 >> 2) & 0x30303030u);
    const uint32_t m_hi  = ((su2 >> 4) & 0x0F0F0F0Fu) | ((su1 >> 2) & 0x30303030u);
    const uint8_t* qh0 = tp + 1024u + (size_t) l * 16u;
    const uint8_t* qh1 = tp + 2048u + (size_t) l * 16u;
    for (int p = 0; p < 4; ++p) {
        const uint8_t* ql0 = tp + 3072u + (size_t) (2 * p + 0) * 1024u + (size_t) l * 16u;
        const uint8_t* ql1 = tp + 3072u + (size_t) (2 * p + 1) * 1024u + (size_t) l * 16u;
        const uint32_t sc_w = (p < 2) ? sc_lo : sc_hi;
        const uint32_t m_w  = (p < 2) ? m_lo  : m_hi;
        const int ib0 = 2 * p, ib1 = ib0 + 1;
        const int sh0 = (ib0 & 3) * 8;
        const float ds0 = d * (float) ((sc_w >> sh0) & 0xFFu);
        const float dm0 = dmin * (float) ((m_w >> sh0) & 0xFFu);
        const float ds1 = d * (float) ((sc_w >> (sh0 + 8)) & 0xFFu);
        const float dm1 = dmin * (float) ((m_w >> (sh0 + 8)) & 0xFFu);
        for (int j = 0; j < 16; ++j) {
            const int q0 = (ql0[j] & 15) | (((qh0[j] >> ib0) & 1) << 4);
            const int q1 = (ql1[j] & 15) | (((qh1[j] >> ib0) & 1) << 4);
            const int q2 = (ql0[j] >> 4) | (((qh0[j] >> ib1) & 1) << 4);
            const int q3 = (ql1[j] >> 4) | (((qh1[j] >> ib1) & 1) << 4);
            dst[ib0 * 32 + j]      = __float2half(ds0 * (float) q0 - dm0);
            dst[ib0 * 32 + 16 + j] = __float2half(ds0 * (float) q1 - dm0);
            dst[ib1 * 32 + j]      = __float2half(ds1 * (float) q2 - dm1);
            dst[ib1 * 32 + 16 + j] = __float2half(ds1 * (float) q3 - dm1);
        }
    }
}

__device__ __forceinline__ void dequant_q6k_soa64_block(const uint8_t* tp, int l, __half* dst) {
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tp)[l]));
    for (int h = 0; h < 2; ++h) {
        const uint32_t sc0 = reinterpret_cast<const uint32_t*>(tp + 128u + (size_t) (2 * h + 0) * 256u)[l];
        const uint32_t sc1 = reinterpret_cast<const uint32_t*>(tp + 128u + (size_t) (2 * h + 1) * 256u)[l];
        const uint8_t* qh0 = tp + 9344u + (size_t) (2 * h + 0) * 1024u + (size_t) l * 16u;
        const uint8_t* qh1 = tp + 9344u + (size_t) (2 * h + 1) * 1024u + (size_t) l * 16u;
        for (int pair = 0; pair < 2; ++pair) {
            const uint8_t* ql0 = tp + 1152u + (size_t) (4 * h + 2 * pair + 0) * 1024u + (size_t) l * 16u;
            const uint8_t* ql1 = tp + 1152u + (size_t) (4 * h + 2 * pair + 1) * 1024u + (size_t) l * 16u;
            const int p16 = pair * 16;
            const float s0_lo = d * (float) (int8_t) ((sc0 >> p16) & 0xFFu);
            const float s0_hi = d * (float) (int8_t) ((sc0 >> (p16 + 8)) & 0xFFu);
            const float s1_lo = d * (float) (int8_t) ((sc1 >> p16) & 0xFFu);
            const float s1_hi = d * (float) (int8_t) ((sc1 >> (p16 + 8)) & 0xFFu);
            const int hsh0 = pair * 2, hsh1 = (2 + pair) * 2;
            const int base0 = (4 * h + pair) * 32;
            const int base1 = (4 * h + pair + 2) * 32;
            for (int j = 0; j < 16; ++j) {
                const int w00 = ((ql0[j] & 15) | (((qh0[j] >> hsh0) & 3) << 4)) - 32;
                const int w01 = ((ql1[j] & 15) | (((qh1[j] >> hsh0) & 3) << 4)) - 32;
                const int w10 = ((ql0[j] >> 4) | (((qh0[j] >> hsh1) & 3) << 4)) - 32;
                const int w11 = ((ql1[j] >> 4) | (((qh1[j] >> hsh1) & 3) << 4)) - 32;
                dst[base0 + j]      = __float2half(s0_lo * (float) w00);
                dst[base0 + 16 + j] = __float2half(s0_hi * (float) w01);
                dst[base1 + j]      = __float2half(s1_lo * (float) w10);
                dst[base1 + 16 + j] = __float2half(s1_hi * (float) w11);
            }
        }
    }
}

__global__ void gfx906_dequant_soa64_f16_kernel(int t, const uint8_t* __restrict__ src, int n_rows, int nb,
                                                __half* __restrict__ dst) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_rows * nb) return;
    const int row = idx / nb;
    const int kb  = idx - row * nb;
    const int rt  = row >> 6;
    const int l   = row & 63;
    if (t == 13) {
        dequant_q5k_soa64_block(src + ((size_t) rt * (size_t) nb + (size_t) kb) * 11264u, l, dst + (size_t) idx * 256u);
    } else {
        dequant_q6k_soa64_block(src + ((size_t) rt * (size_t) nb + (size_t) kb) * 13440u, l, dst + (size_t) idx * 256u);
    }
}

__global__ void gfx906_dequant_gu_soa64_f16_kernel(int t, const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                                                   int n_ff, int nb, __half* __restrict__ dst) {
    const int side = (int) blockIdx.y;
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_ff * nb) return;
    const int row = idx / nb;
    const int kb  = idx - row * nb;
    const int rt  = row >> 6;
    const int l   = row & 63;
    const uint8_t* src = side ? up : gate;
    __half* out = dst + ((size_t) side * (size_t) n_ff * (size_t) nb + (size_t) idx) * 256u;
    if (t == 13) {
        dequant_q5k_soa64_block(src + ((size_t) rt * (size_t) nb + (size_t) kb) * 11264u, l, out);
    } else {
        dequant_q6k_soa64_block(src + ((size_t) rt * (size_t) nb + (size_t) kb) * 13440u, l, out);
    }
}

// ----------------------------------------------------------------------------
// Core zero-spill Wave64 dot products (AS1 global weights + AS4 constant x)
// ----------------------------------------------------------------------------
template <int NTC, bool EXACT>
__device__ __forceinline__ void q5k_soa64_dot(
    GPtr tile_base, int kb0, int kb1, int nb,
    const block_q8_1* __restrict__ xq, int x_base_stride, const int32_t* __restrict__ tok_idx, int cn, int l,
    float (&acc)[NTC]) {
    (void) nb;
    CPtr xptrs[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const int tj = tok_idx
            ? ((EXACT || j < cn) ? __builtin_amdgcn_readfirstlane(tok_idx[j]) : __builtin_amdgcn_readfirstlane(tok_idx[0]))
            : ((EXACT || j < cn) ? j : 0);
        xptrs[j] = uniform_cptr(xq + (size_t) tj * (size_t) x_base_stride);
    }
    const uint32_t l4  = (uint32_t) l * 4u;
    const uint32_t l16 = (uint32_t) l * 16u;

#pragma nounroll
    for (int kb = kb0; kb < kb1; ++kb) {
        GPtr tp = tile_base + (size_t) kb * 11264u;
        const uint32_t dm_raw = g_nt_u32(tp, l4);
        const uint32_t su0 = g_nt_u32(tp, 256u + l4);
        const uint32_t su1 = g_nt_u32(tp, 512u + l4);
        const uint32_t su2 = g_nt_u32(tp, 768u + l4);

        const float d = __half2float(__ushort_as_half((uint16_t) (dm_raw & 0xFFFFu)));
        const float mdmin = -__half2float(__ushort_as_half((uint16_t) (dm_raw >> 16)));
        const uint32_t sc_lo = su0 & 0x3F3F3F3Fu;
        const uint32_t m_lo  = su1 & 0x3F3F3F3Fu;
        const uint32_t sc_hi = (su2 & 0x0F0F0F0Fu) | ((su0 >> 2) & 0x30303030u);
        const uint32_t m_hi  = ((su2 >> 4) & 0x0F0F0F0Fu) | ((su1 >> 2) & 0x30303030u);
        const int kb8 = __builtin_amdgcn_readfirstlane(kb * 8);

        // PASS 0: elements 0..15 (uses qh0 + ql[2p]) + min term dm*xds.y
        {
            const u32x4a16 qh = g_nt_u4(tp, 1024u + l16);
#pragma nounroll
            for (int p = 0; p < 4; ++p) {
                const u32x4a16 ql = g_nt_u4(tp, 3072u + (uint32_t) (2 * p) * 1024u + l16);
                const int ib0 = __builtin_amdgcn_readfirstlane(2 * p);
                const int ib1 = ib0 + 1;
                const uint32_t sc_w = (p < 2) ? sc_lo : sc_hi;
                const uint32_t m_w  = (p < 2) ? m_lo  : m_hi;
                const int sh0 = (ib0 & 3) * 8;
                const float ds0 = d * (float) ((sc_w >> sh0) & 0xFFu);
                const float dm0 = mdmin * (float) ((m_w >> sh0) & 0xFFu);
                {
                    const int w0 = (int) ((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> ib0) & 0x01010101u) << 4));
                    const int w1 = (int) ((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> ib0) & 0x01010101u) << 4));
                    const int w2 = (int) ((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> ib0) & 0x01010101u) << 4));
                    const int w3 = (int) ((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> ib0) & 0x01010101u) << 4));
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + ib0);
                            const uint32_t ds_raw = xp[0];
                            const float xd = __half2float(__ushort_as_half((uint16_t) (ds_raw & 0xFFFFu)));
                            const float xs = __half2float(__ushort_as_half((uint16_t) (ds_raw >> 16)));
                            int dot = dp4a(w0, (int) xp[1], 0);
                            dot = dp4a(w1, (int) xp[2], dot);
                            dot = dp4a(w2, (int) xp[3], dot);
                            dot = dp4a(w3, (int) xp[4], dot);
                            acc[j] = fmaf(ds0 * xd, (float) dot, fmaf(dm0, xs, acc[j]));
                        }
                    }
                }
                const float ds1 = d * (float) ((sc_w >> (sh0 + 8)) & 0xFFu);
                const float dm1 = mdmin * (float) ((m_w >> (sh0 + 8)) & 0xFFu);
                {
                    const int w0 = (int) (((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> ib1) & 0x01010101u) << 4));
                    const int w1 = (int) (((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> ib1) & 0x01010101u) << 4));
                    const int w2 = (int) (((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> ib1) & 0x01010101u) << 4));
                    const int w3 = (int) (((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> ib1) & 0x01010101u) << 4));
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + ib1);
                            const uint32_t ds_raw = xp[0];
                            const float xd = __half2float(__ushort_as_half((uint16_t) (ds_raw & 0xFFFFu)));
                            const float xs = __half2float(__ushort_as_half((uint16_t) (ds_raw >> 16)));
                            int dot = dp4a(w0, (int) xp[1], 0);
                            dot = dp4a(w1, (int) xp[2], dot);
                            dot = dp4a(w2, (int) xp[3], dot);
                            dot = dp4a(w3, (int) xp[4], dot);
                            acc[j] = fmaf(ds1 * xd, (float) dot, fmaf(dm1, xs, acc[j]));
                        }
                    }
                }
            }
        }
        // PASS 1: elements 16..31 (uses qh1 + ql[2p+1]), no min term
        {
            const u32x4a16 qh = g_nt_u4(tp, 2048u + l16);
#pragma nounroll
            for (int p = 0; p < 4; ++p) {
                const u32x4a16 ql = g_nt_u4(tp, 3072u + (uint32_t) (2 * p + 1) * 1024u + l16);
                const int ib0 = __builtin_amdgcn_readfirstlane(2 * p);
                const int ib1 = ib0 + 1;
                const uint32_t sc_w = (p < 2) ? sc_lo : sc_hi;
                const int sh0 = (ib0 & 3) * 8;
                const float ds0 = d * (float) ((sc_w >> sh0) & 0xFFu);
                {
                    const int w0 = (int) ((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> ib0) & 0x01010101u) << 4));
                    const int w1 = (int) ((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> ib0) & 0x01010101u) << 4));
                    const int w2 = (int) ((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> ib0) & 0x01010101u) << 4));
                    const int w3 = (int) ((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> ib0) & 0x01010101u) << 4));
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + ib0);
                            const float xd = __half2float(__ushort_as_half((uint16_t) (xp[0] & 0xFFFFu)));
                            int dot = dp4a(w0, (int) xp[5], 0);
                            dot = dp4a(w1, (int) xp[6], dot);
                            dot = dp4a(w2, (int) xp[7], dot);
                            dot = dp4a(w3, (int) xp[8], dot);
                            acc[j] = fmaf(ds0 * xd, (float) dot, acc[j]);
                        }
                    }
                }
                const float ds1 = d * (float) ((sc_w >> (sh0 + 8)) & 0xFFu);
                {
                    const int w0 = (int) (((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> ib1) & 0x01010101u) << 4));
                    const int w1 = (int) (((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> ib1) & 0x01010101u) << 4));
                    const int w2 = (int) (((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> ib1) & 0x01010101u) << 4));
                    const int w3 = (int) (((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> ib1) & 0x01010101u) << 4));
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + ib1);
                            const float xd = __half2float(__ushort_as_half((uint16_t) (xp[0] & 0xFFFFu)));
                            int dot = dp4a(w0, (int) xp[5], 0);
                            dot = dp4a(w1, (int) xp[6], dot);
                            dot = dp4a(w2, (int) xp[7], dot);
                            dot = dp4a(w3, (int) xp[8], dot);
                            acc[j] = fmaf(ds1 * xd, (float) dot, acc[j]);
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ int q6_unpack4(uint32_t ql, int lsh, uint32_t qh, int hsh) {
    const uint32_t lo = (ql >> lsh) & 0x0F0F0F0Fu;
    const uint32_t hi = ((qh >> hsh) & 0x03030303u) << 4;
    return (int) ((((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

template <int NTC, bool EXACT>
__device__ __forceinline__ void q6k_soa64_dot(
    GPtr tile_base, int kb0, int kb1, int nb,
    const block_q8_1* __restrict__ xq, int x_base_stride, const int32_t* __restrict__ tok_idx, int cn, int l,
    float (&acc)[NTC]) {
    (void) nb;
    CPtr xptrs[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const int tj = tok_idx
            ? ((EXACT || j < cn) ? __builtin_amdgcn_readfirstlane(tok_idx[j]) : __builtin_amdgcn_readfirstlane(tok_idx[0]))
            : ((EXACT || j < cn) ? j : 0);
        xptrs[j] = uniform_cptr(xq + (size_t) tj * (size_t) x_base_stride);
    }
    const uint32_t l2  = (uint32_t) l * 2u;
    const uint32_t l4  = (uint32_t) l * 4u;
    const uint32_t l16 = (uint32_t) l * 16u;

#pragma nounroll
    for (int kb = kb0; kb < kb1; ++kb) {
        GPtr tp = tile_base + (size_t) kb * 13440u;
        const float d = __half2float(__ushort_as_half(g_nt_u16(tp, l2)));
        const int kb8 = __builtin_amdgcn_readfirstlane(kb * 8);

#pragma nounroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t sc0 = g_nt_u32(tp, 128u + (uint32_t) (2 * h + 0) * 256u + l4);
            const uint32_t sc1 = g_nt_u32(tp, 128u + (uint32_t) (2 * h + 1) * 256u + l4);
            const u32x4a16 qh0 = g_nt_u4(tp, 9344u + (uint32_t) (2 * h + 0) * 1024u + l16);
            const u32x4a16 qh1 = g_nt_u4(tp, 9344u + (uint32_t) (2 * h + 1) * 1024u + l16);

#pragma nounroll
            for (int pair = 0; pair < 2; ++pair) {
                const u32x4a16 ql0 = g_nt_u4(tp, 1152u + (uint32_t) (4 * h + 2 * pair + 0) * 1024u + l16);
                const u32x4a16 ql1 = g_nt_u4(tp, 1152u + (uint32_t) (4 * h + 2 * pair + 1) * 1024u + l16);
                const int p16 = __builtin_amdgcn_readfirstlane(pair * 16);
                const int h4p = __builtin_amdgcn_readfirstlane(4 * h + pair);
                {
                    const int s_lo = (int) (int8_t) ((sc0 >> p16) & 0xFFu);
                    const int s_hi = (int) (int8_t) ((sc0 >> (p16 + 8)) & 0xFFu);
                    const int hsh = __builtin_amdgcn_readfirstlane(pair * 2);
                    const int w0 = q6_unpack4(ql0[0], 0, qh0[0], hsh);
                    const int w1 = q6_unpack4(ql0[1], 0, qh0[1], hsh);
                    const int w2 = q6_unpack4(ql0[2], 0, qh0[2], hsh);
                    const int w3 = q6_unpack4(ql0[3], 0, qh0[3], hsh);
                    int sum0[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + h4p);
                            int d0 = dp4a(w0, (int) xp[1], 0);
                            d0 = dp4a(w1, (int) xp[2], d0);
                            d0 = dp4a(w2, (int) xp[3], d0);
                            d0 = dp4a(w3, (int) xp[4], d0);
                            sum0[j] = d0 * s_lo;
                        }
                    }
                    const int w4 = q6_unpack4(ql1[0], 0, qh1[0], hsh);
                    const int w5 = q6_unpack4(ql1[1], 0, qh1[1], hsh);
                    const int w6 = q6_unpack4(ql1[2], 0, qh1[2], hsh);
                    const int w7 = q6_unpack4(ql1[3], 0, qh1[3], hsh);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + h4p);
                            const float xd = __half2float(__ushort_as_half((uint16_t) (xp[0] & 0xFFFFu)));
                            int d1 = dp4a(w4, (int) xp[5], 0);
                            d1 = dp4a(w5, (int) xp[6], d1);
                            d1 = dp4a(w6, (int) xp[7], d1);
                            d1 = dp4a(w7, (int) xp[8], d1);
                            acc[j] = fmaf(d * xd, (float) (sum0[j] + d1 * s_hi), acc[j]);
                        }
                    }
                }
                {
                    const int s_lo = (int) (int8_t) ((sc1 >> p16) & 0xFFu);
                    const int s_hi = (int) (int8_t) ((sc1 >> (p16 + 8)) & 0xFFu);
                    const int hsh = __builtin_amdgcn_readfirstlane((2 + pair) * 2);
                    const int w0 = q6_unpack4(ql0[0], 4, qh0[0], hsh);
                    const int w1 = q6_unpack4(ql0[1], 4, qh0[1], hsh);
                    const int w2 = q6_unpack4(ql0[2], 4, qh0[2], hsh);
                    const int w3 = q6_unpack4(ql0[3], 4, qh0[3], hsh);
                    int sum0[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + h4p + 2);
                            int d0 = dp4a(w0, (int) xp[1], 0);
                            d0 = dp4a(w1, (int) xp[2], d0);
                            d0 = dp4a(w2, (int) xp[3], d0);
                            d0 = dp4a(w3, (int) xp[4], d0);
                            sum0[j] = d0 * s_lo;
                        }
                    }
                    const int w4 = q6_unpack4(ql1[0], 4, qh1[0], hsh);
                    const int w5 = q6_unpack4(ql1[1], 4, qh1[1], hsh);
                    const int w6 = q6_unpack4(ql1[2], 4, qh1[2], hsh);
                    const int w7 = q6_unpack4(ql1[3], 4, qh1[3], hsh);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        if (EXACT || j < cn) {
                            CU32P xp = reinterpret_cast<CU32P>(xptrs[j] + kb8 + h4p + 2);
                            const float xd = __half2float(__ushort_as_half((uint16_t) (xp[0] & 0xFFFFu)));
                            int d1 = dp4a(w4, (int) xp[5], 0);
                            d1 = dp4a(w5, (int) xp[6], d1);
                            d1 = dp4a(w6, (int) xp[7], d1);
                            d1 = dp4a(w7, (int) xp[8], d1);
                            acc[j] = fmaf(d * xd, (float) (sum0[j] + d1 * s_hi), acc[j]);
                        }
                    }
                }
            }
        }
    }
}

// SH9 SoA16 Q8_0 dot product without dynamic LDS (16-lane uniform global loads -> 100% L1 hit).
// Branchless clamped offset `(EXACT || j < cn) ? j * row_b : 0` + mid-token sched_barrier(0) eliminates
// per-token s_and_saveexec SGPR pairs and 8-token live hoisting (keeps moe_gu_soa64 <= 100 SGPR, 0 B spill!).
template <int NTC, bool EXACT>
__device__ __forceinline__ void sh9_soa16_dot_nol(
    GPtr rbase, int n_kt, GPtr x_base, int xb, int cn, int l, int k4, float (&acc)[NTC]) {
#pragma unroll
    for (int j = 0; j < NTC; ++j) acc[j] = 0.0f;
    const uint32_t l2    = (uint32_t) l * 2u;
    const uint32_t l16   = (uint32_t) l * 16u;
    const uint32_t row_b = (uint32_t) xb * 36u;
#pragma nounroll
    for (int kt = 0; kt < n_kt; ++kt) {
        GPtr tp = rbase + (size_t) kt * 2176u;
        const float wd = __half2float(__ushort_as_half(g_nt_u16(tp, l2)));
        const u32x4a16 w0 = g_nt_u4(tp, 128u + l16);
        const u32x4a16 w1 = g_nt_u4(tp, 1152u + l16);
        const uint32_t kb_off = (uint32_t) ((kt << 2) + k4) * 36u;
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            if constexpr (NTC > 4) {
                if (j == 4) __builtin_amdgcn_sched_barrier(0);
            }
            const uint32_t x_off = kb_off + ((EXACT || j < cn) ? (uint32_t) j * row_b : 0u);
            const uint32_t ds_raw = g_ld_u32(x_base, x_off);
            const float xd = __half2float(__ushort_as_half((uint16_t) (ds_raw & 0xFFFFu)));
            const u32x4a4 x0 = g_ld_u4a4(x_base, x_off + 4u);
            const u32x4a4 x1 = g_ld_u4a4(x_base, x_off + 20u);
            int s0 = dp4a((int) w0[0], (int) x0[0], 0);
            s0 = dp4a((int) w0[1], (int) x0[1], s0);
            s0 = dp4a((int) w0[2], (int) x0[2], s0);
            s0 = dp4a((int) w0[3], (int) x0[3], s0);
            s0 = dp4a((int) w1[0], (int) x1[0], s0);
            s0 = dp4a((int) w1[1], (int) x1[1], s0);
            s0 = dp4a((int) w1[2], (int) x1[2], s0);
            s0 = dp4a((int) w1[3], (int) x1[3], s0);
            acc[j] = fmaf(wd * xd, (float) s0, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        if (EXACT || j < cn) {
            float v = acc[j];
            v += __shfl_xor(v, 32, 64);
            v += __shfl_xor(v, 16, 64);
            acc[j] = v;
        }
    }
}

__device__ __forceinline__ float wave32_sum_dpp(float v, int l) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, false));
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return (l < 32) ? (r0 + r1) : (r2 + r3);
}
__device__ __forceinline__ float wave32_max_dpp(float v, int l) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xf, 0xf, false)));
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    return (l < 32) ? fmaxf(r0, r1) : fmaxf(r2, r3);
}

// ============================================================================
// Gate+Up + SwiGLU + q8_1 fused kernel (512 threads = 8 waves, KS_SIDE=4, NTC_MAX=4; SH9 single-pass <= 8)
// Grid: (n_ff / 64, SH9 ? (cap_groups + 1) : cap_groups)
// ============================================================================
template <int TG, bool SH9>
__global__ void __launch_bounds__(512, 2)
gfx906_moe_gu_soa64_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq,
    const uint8_t* __restrict__ sh_gate = nullptr, const uint8_t* __restrict__ sh_up = nullptr,
    block_q8_1* __restrict__ sh_hq = nullptr, int sh_ntok_packed = 0) {
    constexpr int NTC_MAX = 4;
    constexpr int KS_SIDE = 4;
    __shared__ union {
        float r[8][NTC_MAX][64];   // 8,192 B (routed path)
        float sh[2][8][64];        // 4,096 B (SH9 single-pass T<=8 path, +0 B LDS)
    } s_part;

    const int tid  = (int) threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int l    = tid & 63;
    const int rt   = (int) blockIdx.x;
    const int hb   = (int) (L.n_ff >> 5);

    if constexpr (SH9) {
        if (blockIdx.y == 0) {
            const int sh_ntok = sh_ntok_packed & 0xFF;
            const int sh_step = (sh_ntok_packed & 0x100) ? 8 : 4;
            const int xb   = (int) (L.n_embd >> 5);
            const int n_kt = xb >> 2;
            const int side = wave >> 2;          // 0 = gate, 1 = up
            const int sub  = wave & 3;           // 0..3 -> 4 x 16 = 64 rows
            const int r    = l & 15;
            const int k4   = l >> 4;
            const int rt16 = rt * 4 + sub;
            GPtr rbase = uniform_gptr((side ? sh_up : sh_gate) + (size_t) rt16 * (size_t) n_kt * 2176u);

            for (int c0 = 0; c0 < sh_ntok; c0 += sh_step) {
                const int cn = min(sh_step, sh_ntok - c0);
                if (c0 > 0) __syncthreads();
                GPtr x_base = uniform_gptr(reinterpret_cast<const uint8_t*>(xq + (size_t) c0 * (size_t) xb));
                auto run_sh = [&](auto ntc_t, auto exact_t) {
                    constexpr int NTC = decltype(ntc_t)::value;
                    constexpr bool EX = decltype(exact_t)::value;
                    float acc[NTC];
                    sh9_soa16_dot_nol<NTC, EX>(rbase, n_kt, x_base, xb, cn, l, k4, acc);
                    if (k4 == 0) {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            if (EX || j < cn) s_part.sh[side][j][(sub << 4) + r] = acc[j];
                        }
                    }
                };
                if (cn == 1)      run_sh(std::integral_constant<int, 1>{}, std::true_type{});
                else if (cn == 2) run_sh(std::integral_constant<int, 2>{}, std::true_type{});
                else if (cn <= 4) run_sh(std::integral_constant<int, 4>{}, std::false_type{});
                else              run_sh(std::integral_constant<int, 8>{}, std::false_type{});
                __syncthreads();
                if (wave < cn) {
                    const float gv = s_part.sh[0][wave][l];
                    const float uv = s_part.sh[1][wave][l];
                    const float xi = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
                    const float amax = wave32_max_dpp(fabsf(xi), l);
                    const float sum  = wave32_sum_dpp(xi, l);
                    const float d = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, d, amax);
                    block_q8_1* dst = sh_hq + (size_t) (c0 + wave) * (size_t) hb + rt * 2 + (l >> 5);
                    dst->qs[l & 31] = q;
                    if ((l & 31) == 0) dst->ds = q8_1_ds(d, sum);
                }
            }
            return;
        }
    } else {
        (void) sh_gate; (void) sh_up; (void) sh_hq; (void) sh_ntok_packed;
    }

    const int g = SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int side = wave >> 2;
    const int ks   = wave & 3;
    const int nb   = (int) (L.n_embd >> 8);
    const int kb0  = (ks * nb) / KS_SIDE;
    const int kb1  = ((ks + 1) * nb) / KS_SIDE;
    constexpr size_t kTileB = (TG == 13) ? 11264u : 13440u;
    const uint8_t* blob = (const uint8_t*) (uintptr_t) grp_ptr[g];
    GPtr tile_base = uniform_gptr(blob + (side ? L.up_off : (size_t) 0) + (size_t) rt * (size_t) nb * kTileB);

    for (int c0 = e0; c0 < e1; c0 += NTC_MAX) {
        const int cn = min(NTC_MAX, e1 - c0);
        if (c0 > e0) __syncthreads();
        auto run = [&](auto ntc_t, auto exact_t) {
            constexpr int NTC = decltype(ntc_t)::value;
            constexpr bool EX = decltype(exact_t)::value;
            float acc[NTC];
#pragma unroll
            for (int j = 0; j < NTC; ++j) acc[j] = 0.0f;
            if constexpr (TG == 13)
                q5k_soa64_dot<NTC, EX>(tile_base, kb0, kb1, nb, xq, nb * 8, ent_tok + c0, cn, l, acc);
            else
                q6k_soa64_dot<NTC, EX>(tile_base, kb0, kb1, nb, xq, nb * 8, ent_tok + c0, cn, l, acc);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                if (EX || j < cn) s_part.r[wave][j][l] = acc[j];
            }
        };
        if (cn == 1)      run(std::integral_constant<int, 1>{}, std::true_type{});
        else if (cn == 2) run(std::integral_constant<int, 2>{}, std::true_type{});
        else              run(std::integral_constant<int, 4>{}, std::false_type{});
        __syncthreads();
        if (wave < cn) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (int k = 0; k < KS_SIDE; ++k) {
                gv += s_part.r[k][wave][l];
                uv += s_part.r[KS_SIDE + k][wave][l];
            }
            const float xi = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
            const float amax = wave32_max_dpp(fabsf(xi), l);
            const float sum  = wave32_sum_dpp(xi, l);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* dst = hq + (size_t) (c0 + wave) * (size_t) hb + rt * 2 + (l >> 5);
            dst->qs[l & 31] = q;
            if ((l & 31) == 0) dst->ds = q8_1_ds(d, sum);
        }
    }
}

// ============================================================================
// Down projection kernel (128 threads = 2 waves, NTC_MAX=4; SH9 single-pass <= 8)
// Grid: (n_embd / 64, SH9 ? (cap_groups + 1) : cap_groups)
// ============================================================================
template <int TD, bool SH9>
__global__ void __launch_bounds__(128, 4)
gfx906_moe_down_soa64_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out,
    const uint8_t* __restrict__ sh_down = nullptr, const block_q8_1* __restrict__ sh_hq = nullptr,
    float* __restrict__ sh_out = nullptr, int sh_ntok_packed = 0) {
    constexpr int NTC_MAX = 4;
    __shared__ float s_part[NTC_MAX][64];

    const int tid  = (int) threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int l    = tid & 63;
    const int rt   = (int) blockIdx.x;
    const int hb   = (int) (L.n_ff >> 5);

    if constexpr (SH9) {
        if (blockIdx.y == 0) {
            const int sh_ntok = sh_ntok_packed & 0xFF;
            const int sh_step = (sh_ntok_packed & 0x100) ? 8 : 4;
            const int n_kt = hb >> 2;
            const int r    = l & 15;
            const int k4   = l >> 4;
            for (int sub = 0; sub < 2; ++sub) {
                const int rt16 = rt * 4 + wave * 2 + sub;
                const int row  = (rt16 << 4) + r;
                GPtr rbase = uniform_gptr(sh_down + (size_t) rt16 * (size_t) n_kt * 2176u);
                for (int c0 = 0; c0 < sh_ntok; c0 += sh_step) {
                    const int cn = min(sh_step, sh_ntok - c0);
                    GPtr x_base = uniform_gptr(reinterpret_cast<const uint8_t*>(sh_hq + (size_t) c0 * (size_t) hb));
                    auto run_sh = [&](auto ntc_t, auto exact_t) {
                        constexpr int NTC = decltype(ntc_t)::value;
                        constexpr bool EX = decltype(exact_t)::value;
                        float acc[NTC];
                        sh9_soa16_dot_nol<NTC, EX>(rbase, n_kt, x_base, hb, cn, l, k4, acc);
                        if (k4 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                if (EX || j < cn) sh_out[(size_t) (c0 + j) * (size_t) L.n_embd + row] = acc[j];
                            }
                        }
                    };
                    if (cn == 1)      run_sh(std::integral_constant<int, 1>{}, std::true_type{});
                    else if (cn == 2) run_sh(std::integral_constant<int, 2>{}, std::true_type{});
                    else if (cn <= 4) run_sh(std::integral_constant<int, 4>{}, std::false_type{});
                    else              run_sh(std::integral_constant<int, 8>{}, std::false_type{});
                }
            }
            return;
        }
    } else {
        (void) sh_down; (void) sh_hq; (void) sh_out; (void) sh_ntok_packed;
    }

    const int g = SH9 ? ((int) blockIdx.y - 1) : (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int row     = (rt << 6) + l;
    const int nb      = (int) (L.n_ff >> 8);
    const int kb_half = (nb + 1) >> 1;
    const int kb0     = (wave == 0) ? 0 : kb_half;
    const int kb1     = (wave == 0) ? kb_half : nb;
    constexpr size_t kTileB = (TD == 13) ? 11264u : 13440u;
    const uint8_t* blob = (const uint8_t*) (uintptr_t) grp_ptr[g];
    GPtr tile_base = uniform_gptr(blob + L.down_off + (size_t) rt * (size_t) nb * kTileB);

    for (int c0 = e0; c0 < e1; c0 += NTC_MAX) {
        const int cn = min(NTC_MAX, e1 - c0);
        if (c0 > e0) __syncthreads();
        auto run = [&](auto ntc_t, auto exact_t) {
            constexpr int NTC = decltype(ntc_t)::value;
            constexpr bool EX = decltype(exact_t)::value;
            float acc[NTC];
#pragma unroll
            for (int j = 0; j < NTC; ++j) acc[j] = 0.0f;
            if constexpr (TD == 13)
                q5k_soa64_dot<NTC, EX>(tile_base, kb0, kb1, nb, hq + (size_t) c0 * (size_t) hb, hb, nullptr, cn, l, acc);
            else
                q6k_soa64_dot<NTC, EX>(tile_base, kb0, kb1, nb, hq + (size_t) c0 * (size_t) hb, hb, nullptr, cn, l, acc);
            if (wave == 1) {
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    if (EX || j < cn) s_part[j][l] = acc[j];
                }
            }
            __syncthreads();
            if (wave == 0) {
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    if (EX || j < cn) out[(size_t) ent_dst[c0 + j] * (size_t) L.n_embd + row] = acc[j] + s_part[j][l];
                }
            }
        };
        if (cn == 1)      run(std::integral_constant<int, 1>{}, std::true_type{});
        else if (cn == 2) run(std::integral_constant<int, 2>{}, std::true_type{});
        else if (cn == 3) run(std::integral_constant<int, 3>{}, std::true_type{});
        else              run(std::integral_constant<int, 4>{}, std::true_type{});
    }
}

// ----------------------------------------------------------------------------
// Prefill i8_expert.cuh SoA64 reader (populates bit-identical r[I8NR<T>])
// ----------------------------------------------------------------------------
template <int T, typename I8Ptr>
__device__ __forceinline__ void i8_load_soa64(I8Ptr mat_base, int row, int nb, int bi, int ib, uint32_t* r) {
    const int rt = row >> 6;
    const int l  = row & 63;
    if constexpr (T == 13) {
        I8Ptr tp  = mat_base + ((size_t) rt * (size_t) nb + (size_t) bi) * 11264u;
        const int p = ib >> 1;
        I8Ptr ql0 = tp + 3072u + (size_t) (2 * p + 0) * 1024u + (size_t) l * 16u;
        I8Ptr ql1 = tp + 3072u + (size_t) (2 * p + 1) * 1024u + (size_t) l * 16u;
        I8Ptr qh0 = tp + 1024u + (size_t) l * 16u;
        I8Ptr qh1 = tp + 2048u + (size_t) l * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            r[k]      = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(ql0 + 4 * k);
            r[4 + k]  = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(ql1 + 4 * k);
            r[12 + k] = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(qh0 + 4 * k);
            r[16 + k] = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(qh1 + 4 * k);
        }
        r[8]  = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(tp + (size_t) l * 4u);
        r[9]  = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(tp + 256u + (size_t) l * 4u);
        r[10] = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(tp + 512u + (size_t) l * 4u);
        r[11] = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(tp + 768u + (size_t) l * 4u);
    } else if constexpr (T == 14) {
        I8Ptr tp = mat_base + ((size_t) rt * (size_t) nb + (size_t) bi) * 13440u;
        const uint32_t h = (uint32_t) ib >> 2;
        const uint32_t pair = (uint32_t) ib & 1u;
        I8Ptr ql0 = tp + 1152u + (size_t) (4u * h + 2u * pair + 0u) * 1024u + (size_t) l * 16u;
        I8Ptr ql1 = tp + 1152u + (size_t) (4u * h + 2u * pair + 1u) * 1024u + (size_t) l * 16u;
        I8Ptr qh0 = tp + 9344u + (size_t) (2u * h + 0u) * 1024u + (size_t) l * 16u;
        I8Ptr qh1 = tp + 9344u + (size_t) (2u * h + 1u) * 1024u + (size_t) l * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            r[k]      = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(ql0 + 4 * k);
            r[4 + k]  = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(ql1 + 4 * k);
            r[8 + k]  = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(qh0 + 4 * k);
            r[12 + k] = *reinterpret_cast<const SOA64_AS_GLOBAL uint32_t*>(qh1 + 4 * k);
        }
        r[16] = *reinterpret_cast<const SOA64_AS_GLOBAL uint16_t*>(
            tp + 128u + (size_t) ((uint32_t) ib >> 1) * 256u + (size_t) l * 4u + (size_t) (ib & 1) * 2u);
        r[17] = *reinterpret_cast<const SOA64_AS_GLOBAL uint16_t*>(tp + (size_t) l * 2u);
    }
}

static inline bool type_supported(int t) noexcept {
    return t == 13 || t == 14;
}

static inline bool layout_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return type_supported(gu_type) && type_supported(d_type) &&
           n_embd > 0 && n_ff > 0 &&
           (n_embd % 256) == 0 && (n_ff % 256) == 0 &&
           (n_embd % 64) == 0 && (n_ff % 64) == 0;
}

static inline bool launch_gu(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                             const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                             const block_q8_1* X, block_q8_1* hq, int64_t cap_groups, cudaStream_t s,
                             const uint8_t* sh_gate = nullptr, const uint8_t* sh_up = nullptr,
                             block_q8_1* sh_hq = nullptr, int sh_ntok = 0) {
    const bool sh9 = (sh_gate != nullptr && sh_up != nullptr && sh_hq != nullptr && sh_ntok > 0);
    const int sh_ntok_packed = (sh_ntok & 0xFF) | (sh9_t8_enabled() ? 0x100 : 0);
    const dim3 g((unsigned) (L.n_ff / 64), (unsigned) (sh9 ? (cap_groups + 1) : cap_groups));
    if (sh9) {
        if (L.gu_type == 13)
            gfx906_moe_gu_soa64_kernel<13, true><<<g, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_gate, sh_up, sh_hq, sh_ntok_packed);
        else if (L.gu_type == 14)
            gfx906_moe_gu_soa64_kernel<14, true><<<g, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_gate, sh_up, sh_hq, sh_ntok_packed);
        else return false;
    } else {
        if (L.gu_type == 13)
            gfx906_moe_gu_soa64_kernel<13, false><<<g, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        else if (L.gu_type == 14)
            gfx906_moe_gu_soa64_kernel<14, false><<<g, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        else return false;
    }
    return true;
}

static inline bool launch_down(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                               const block_q8_1* hq, float* out, int64_t cap_groups, cudaStream_t s,
                               const uint8_t* sh_down = nullptr, const block_q8_1* sh_hq = nullptr,
                               float* sh_out = nullptr, int sh_ntok = 0) {
    const bool sh9 = (sh_down != nullptr && sh_hq != nullptr && sh_out != nullptr && sh_ntok > 0);
    const int sh_ntok_packed = (sh_ntok & 0xFF) | (sh9_t8_enabled() ? 0x100 : 0);
    const dim3 g((unsigned) (L.n_embd / 64), (unsigned) (sh9 ? (cap_groups + 1) : cap_groups));
    if (sh9) {
        if (L.d_type == 13)
            gfx906_moe_down_soa64_kernel<13, true><<<g, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_down, sh_hq, sh_out, sh_ntok_packed);
        else if (L.d_type == 14)
            gfx906_moe_down_soa64_kernel<14, true><<<g, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_down, sh_hq, sh_out, sh_ntok_packed);
        else return false;
    } else {
        if (L.d_type == 13)
            gfx906_moe_down_soa64_kernel<13, false><<<g, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (L.d_type == 14)
            gfx906_moe_down_soa64_kernel<14, false><<<g, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else return false;
    }
    return true;
}

static inline bool repack_one_slot_with_tmp(uint8_t* slot_ptr, uint8_t* tmp_ptr,
                                            int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                            size_t up_off, size_t down_off, size_t blob_bytes,
                                            cudaStream_t s) {
    const int nb_gu = (int) (n_embd / 256);
    const int nb_d  = (int) (n_ff / 256);
    const size_t gu_blk = (gu_type == 13) ? 176u : 210u;
    const size_t d_blk  = (d_type == 13) ? 176u : 210u;
    const size_t gu_bytes = (size_t) n_ff * (size_t) nb_gu * gu_blk;
    const size_t d_bytes  = (size_t) n_embd * (size_t) nb_d * d_blk;
    if (up_off + gu_bytes > blob_bytes || down_off + d_bytes > blob_bytes) return false;

    const unsigned gr_gu = (unsigned) (((size_t) n_ff * (size_t) nb_gu + 255u) / 256u);
    const unsigned gr_d  = (unsigned) (((size_t) n_embd * (size_t) nb_d + 255u) / 256u);
    if (gu_type == 13) {
        gfx906_repack_q5k_soa64_kernel<<<gr_gu, 256, 0, s>>>(slot_ptr, tmp_ptr, (int) n_ff, nb_gu);
        gfx906_repack_q5k_soa64_kernel<<<gr_gu, 256, 0, s>>>(slot_ptr + up_off, tmp_ptr + up_off, (int) n_ff, nb_gu);
    } else if (gu_type == 14) {
        gfx906_repack_q6k_soa64_kernel<<<gr_gu, 256, 0, s>>>(slot_ptr, tmp_ptr, (int) n_ff, nb_gu);
        gfx906_repack_q6k_soa64_kernel<<<gr_gu, 256, 0, s>>>(slot_ptr + up_off, tmp_ptr + up_off, (int) n_ff, nb_gu);
    } else {
        return false;
    }
    if (d_type == 13) {
        gfx906_repack_q5k_soa64_kernel<<<gr_d, 256, 0, s>>>(slot_ptr + down_off, tmp_ptr + down_off, (int) n_embd, nb_d);
    } else if (d_type == 14) {
        gfx906_repack_q6k_soa64_kernel<<<gr_d, 256, 0, s>>>(slot_ptr + down_off, tmp_ptr + down_off, (int) n_embd, nb_d);
    } else {
        return false;
    }
    if (cudaMemcpyAsync(slot_ptr, tmp_ptr, gu_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(slot_ptr + up_off, tmp_ptr + up_off, gu_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
    if (cudaMemcpyAsync(slot_ptr + down_off, tmp_ptr + down_off, d_bytes, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
    return true;
}

}  // namespace moe_soa64

#endif  // STRATA_HIP_GFX906
