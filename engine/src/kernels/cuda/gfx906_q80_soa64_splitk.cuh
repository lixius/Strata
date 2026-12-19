#pragma once
// Stage Q4-9 (OPT-2, gfx906): Split-K 64-row SoA Q8_0 decode GEMV for medium-row projections
// (e.g. GDN ssm_out & QSA attn_output: 2048x4096 on q4_lite, 2560x4096/5120 on flash_next).
//
// Uses the exact same +0 B in-place 64-row x 1-K-block SoA layout as gfx906_q80_soa64_kernel
// (2,176 B/tile = d[64] | qs_lo[64] | qs_hi[64]), so Wave64 SMEM s_load_dwordx4 broadcasts x
// across all 64 lanes with 0 VMEM x-loads, 0 LDS, 0 spills, and nt_load + kb+1 pipelining.
// Splits K into KS slices (default KS=8 -> 256 Wave64s for n_out=2048, or KS=16 -> 512 Wave64s)
// with deterministic fixed-order reduction in the last-arriving wave (self-resetting atomic
// counter, 0 extra kernel launch, 100% HIP Graph safe).
//
// Feature flags:
//   STRATA_Q8_SOA64_OUT=0       opt-out back to soa16 for n_out in [2048, 4096)
//   STRATA_Q8_SOA64_OUT_KS=N    legacy 1-wave Split-K factor: 8 or 16
//   STRATA_Q8_SOA64_OUT_HIER=0  opt-out hierarchical Split-K (KS_BLK=4 NW=2 / KS_BLK=2 NW=4 + AS1/AS4)
//   STRATA_Q8_SOA64_WIDE_NW=0   opt-out NW=2 (128T) in-CTA Split-K + AS1/AS4 for wide matrices (n_out >= 4096)

#if defined(STRATA_HIP_GFX906)

namespace gfx906_soa64_sk {

using GPtr  = const uint8_t __attribute__((address_space(1)))*;
using CU32P = const uint32_t __attribute__((address_space(4)))*;
using U32x4a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using U32x4a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ GPtr u_gptr(const uint8_t* p) {
    const uint64_t v = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<GPtr>(
        (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(int(v >> 32)))) << 32) |
        uint32_t(__builtin_amdgcn_readfirstlane(int(v))));
}
__device__ __forceinline__ CU32P u_cptr(const void* p) {
    const uint64_t v = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<CU32P>(
        (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(int(v >> 32)))) << 32) |
        uint32_t(__builtin_amdgcn_readfirstlane(int(v))));
}
__device__ __forceinline__ U32x4a16 g_nt4(GPtr b, uint32_t o) {
    return __builtin_nontemporal_load(reinterpret_cast<const U32x4a16 __attribute__((address_space(1)))*>(b + o));
}
__device__ __forceinline__ uint16_t g_nt16(GPtr b, uint32_t o) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(b + o));
}

inline bool wide_nw2_enabled() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_Q8_SOA64_WIDE_NW");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool hier_splitk_enabled() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_Q8_SOA64_OUT_HIER");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool hier_ks4_all_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_SOA64_HIER_KS4");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

constexpr int kMaxRows = 3072;
constexpr int kMaxPartFloats = 8 * 8 * kMaxRows;   // covers KS=16 x NCOLS<=4 and KS=8 x NCOLS<=8
constexpr int kSlots = 2;

struct DevScratch {
    float* part[kSlots] = {};
    uint32_t* cnt[kSlots] = {};
    cudaStream_t slot_st[kSlots] = {};
    bool ready = false;
};

inline DevScratch& dev_scratch(int dev) {
    static DevScratch s[64];
    return s[dev];
}

inline std::mutex& scratch_mu() {
    static std::mutex mu;
    return mu;
}

inline bool init_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    DevScratch& ds = dev_scratch(dev);
    if (ds.ready) return true;
    std::lock_guard<std::mutex> lock(scratch_mu());
    if (ds.ready) return true;
    const std::size_t part_bytes = std::size_t(kMaxPartFloats) * sizeof(float);
    const std::size_t cnt_bytes = std::size_t((kMaxRows + 63) / 64) * sizeof(uint32_t);
    for (int i = 0; i < kSlots; ++i) {
        if (cudaMalloc(reinterpret_cast<void**>(&ds.part[i]), part_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&ds.cnt[i]), cnt_bytes) != cudaSuccess ||
            cudaMemset(ds.cnt[i], 0, cnt_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int j = 0; j <= i; ++j) {
                if (ds.part[j]) { (void) cudaFree(ds.part[j]); ds.part[j] = nullptr; }
                if (ds.cnt[j]) { (void) cudaFree(ds.cnt[j]); ds.cnt[j] = nullptr; }
            }
            return false;
        }
        ds.slot_st[i] = nullptr;
    }
    ds.ready = true;
    return true;
}

inline bool get_slot(cudaStream_t st, float*& part_out, uint32_t*& cnt_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    DevScratch& ds = dev_scratch(dev);
    if (!ds.ready && !init_device()) return false;
    if (ds.slot_st[0] == st) {
        part_out = ds.part[0];
        cnt_out = ds.cnt[0];
        return true;
    }
    std::lock_guard<std::mutex> lock(scratch_mu());
    for (int i = 0; i < kSlots; ++i) {
        if (ds.slot_st[i] == st || ds.slot_st[i] == nullptr) {
            ds.slot_st[i] = st;
            part_out = ds.part[i];
            cnt_out = ds.cnt[i];
            return true;
        }
    }
    const std::size_t idx = (reinterpret_cast<std::uintptr_t>(st) >> 6) & std::size_t(kSlots - 1);
    part_out = ds.part[idx];
    cnt_out = ds.cnt[idx];
    return true;
}

inline int splitk_factor_override() {
    static const int ks = [] {
        const char* v = std::getenv("STRATA_Q8_SOA64_OUT_KS");
        const int n = v ? std::atoi(v) : 0;
        return (n == 8 || n == 16) ? n : 0;
    }();
    return ks;
}

}  // namespace gfx906_soa64_sk

template<int NCOLS, int KS>
__launch_bounds__(64, NCOLS <= 4 ? 6 : 4)
__global__ void gfx906_q80_soa64_splitk_kernel(
    const uint8_t* __restrict__ base,
    const Q81Block* __restrict__ x,
    float* __restrict__ part,
    uint32_t* __restrict__ cnt,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int l = int(threadIdx.x);
    const int rt = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int nb = n_in >> 5;
    const int kb0 = (ks * nb) / KS;
    const int kb1 = ((ks + 1) * nb) / KS;

    const uint8_t* const rbase = base + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb0)) * 2176u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    auto eval_kb = [&](uint16_t d_raw, gfx906_u32x4 w0, gfx906_u32x4 w1v, int kb) {
        const float wd = __half2float(__ushort_as_half(d_raw));
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * std::size_t(nb) + kb;
            const q8_u32x4a4 x0 = *reinterpret_cast<const q8_u32x4a4*>(xb->qs);
            const q8_u32x4a4 x1 = *reinterpret_cast<const q8_u32x4a4*>(xb->qs + 16);
            const float xd = __low2float(xb->ds);
            int s0 = STRATA_DP4A(int(w0[0]), int(x0[0]), 0);
            s0 = STRATA_DP4A(int(w0[1]), int(x0[1]), s0);
            s0 = STRATA_DP4A(int(w0[2]), int(x0[2]), s0);
            s0 = STRATA_DP4A(int(w0[3]), int(x0[3]), s0);
            s0 = STRATA_DP4A(int(w1v[0]), int(x1[0]), s0);
            s0 = STRATA_DP4A(int(w1v[1]), int(x1[1]), s0);
            s0 = STRATA_DP4A(int(w1v[2]), int(x1[2]), s0);
            s0 = STRATA_DP4A(int(w1v[3]), int(x1[3]), s0);
            acc[j] = fmaf(wd * xd, float(s0), acc[j]);
        }
    };

    if (kb0 < kb1) {
        const uint8_t* bp = rbase;
        uint16_t d_cur = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp) + l);
        gfx906_u32x4 w0_cur = __builtin_nontemporal_load(reinterpret_cast<const gfx906_u32x4*>(bp + 128u) + l);
        gfx906_u32x4 w1_cur = __builtin_nontemporal_load(reinterpret_cast<const gfx906_u32x4*>(bp + 1152u) + l);
#pragma nounroll
        for (int kb = kb0; kb + 1 < kb1; ++kb) {
            const uint8_t* const bp_nxt = bp + 2176u;
            const uint16_t d_nxt = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp_nxt) + l);
            const gfx906_u32x4 w0_nxt = __builtin_nontemporal_load(reinterpret_cast<const gfx906_u32x4*>(bp_nxt + 128u) + l);
            const gfx906_u32x4 w1_nxt = __builtin_nontemporal_load(reinterpret_cast<const gfx906_u32x4*>(bp_nxt + 1152u) + l);
            __builtin_amdgcn_sched_barrier(0);
            eval_kb(d_cur, w0_cur, w1_cur, kb);
            __builtin_amdgcn_sched_barrier(0);
            bp = bp_nxt;
            d_cur = d_nxt;
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
        eval_kb(d_cur, w0_cur, w1_cur, kb1 - 1);
    }

    const int row = (rt << 6) + l;
    float* const p_my = part + std::size_t(ks) * std::size_t(NCOLS) * std::size_t(n_out) + row;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        p_my[std::size_t(j) * std::size_t(n_out)] = acc[j];
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    int is_last = 0;
    if (l == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(cnt + rt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (prev == uint32_t(KS - 1)) ? 1 : 0;
    }
    if (!__builtin_amdgcn_readfirstlane(is_last)) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

    const float* const p_row = part + row;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < KS; ++s) {
            const uint32_t bits = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(
                    p_row + (std::size_t(s) * std::size_t(NCOLS) + std::size_t(j)) * std::size_t(n_out)),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            sum += __uint_as_float(bits);
        }
        y[std::size_t(j) * std::size_t(n_out) + row] = sum;
    }
    if (l == 0) {
        __hip_atomic_store(cnt + rt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Stage Q4-10 (gfx906): Wide Dense Q8_0 SoA64 In-CTA 2-Wave Split-K (NW=2, 128T) + AS1/AS4.
// Eliminates the 64T SIMD under-occupancy cliff on wide projections (GDN qkv+z 12288x2048 -> 192 CTAs x 2 = 384 waves,
// QSA q 8192x2048 -> 128 CTAs x 2 = 256 waves) with 0 global atomics, 0 extra VRAM, hoisted AS4 s_load for x,
// AS1 global_load_dwordx4 slc for weights, 29-33 VGPRs, 0 B spill (~717-763 GB/s vs ~444-641 GB/s).
template<int NCOLS, bool PAIR>
__launch_bounds__(128, 4)
__global__ void gfx906_q80_soa64_nw2_kernel(
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n_out1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2,
    int rt1, const Q81Block* __restrict__ x, int n_in) {
    static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes (9 uint32s)");
    __shared__ float s_red[NCOLS][64];

    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int kw = __builtin_amdgcn_readfirstlane(tid >> 6);  // 0 or 1 (wave-uniform!)
    const int nb = n_in >> 5;

    int bx = int(blockIdx.x);
    const uint8_t* base = w1;
    float* y = y1;
    int n_out = n_out1;
    if constexpr (PAIR) {
        if (bx >= rt1) {
            bx -= rt1;
            base = w2;
            y = y2;
            n_out = n_out2;
        }
    }

    const int rt = bx;
    const int kb0 = (kw == 0) ? 0 : (nb >> 1);
    const int kb1 = (kw == 0) ? (nb >> 1) : nb;
    const uint32_t l2 = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    gfx906_soa64_sk::GPtr bp = gfx906_soa64_sk::u_gptr(base + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb0)) * 2176u);
    gfx906_soa64_sk::CU32P xbase = gfx906_soa64_sk::u_cptr(x);
    const uint32_t nb_u32 = uint32_t(nb) * 9u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    auto eval_kb = [&](uint16_t d_raw, gfx906_soa64_sk::U32x4a16 w0, gfx906_soa64_sk::U32x4a16 w1v, uint32_t kb_u) {
        const float wd = __half2float(__ushort_as_half(d_raw));
        gfx906_soa64_sk::CU32P xp = xbase + kb_u * 9u;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const uint32_t ds_raw = xp[0];
            const gfx906_soa64_sk::U32x4a4 x0 = *reinterpret_cast<const gfx906_soa64_sk::U32x4a4 __attribute__((address_space(4)))*>(xp + 1);
            const gfx906_soa64_sk::U32x4a4 x1 = *reinterpret_cast<const gfx906_soa64_sk::U32x4a4 __attribute__((address_space(4)))*>(xp + 5);
            xp += nb_u32;
            const float xd = __half2float(__ushort_as_half(uint16_t(ds_raw & 0xFFFFu)));
            int s0 = STRATA_DP4A(int(w0[0]), int(x0[0]), 0);
            s0 = STRATA_DP4A(int(w0[1]), int(x0[1]), s0);
            s0 = STRATA_DP4A(int(w0[2]), int(x0[2]), s0);
            s0 = STRATA_DP4A(int(w0[3]), int(x0[3]), s0);
            s0 = STRATA_DP4A(int(w1v[0]), int(x1[0]), s0);
            s0 = STRATA_DP4A(int(w1v[1]), int(x1[1]), s0);
            s0 = STRATA_DP4A(int(w1v[2]), int(x1[2]), s0);
            s0 = STRATA_DP4A(int(w1v[3]), int(x1[3]), s0);
            acc[j] = fmaf(wd * xd, float(s0), acc[j]);
        }
    };

    if (kb0 < kb1) {
        uint16_t d_cur = gfx906_soa64_sk::g_nt16(bp, l2);
        gfx906_soa64_sk::U32x4a16 w0_cur = gfx906_soa64_sk::g_nt4(bp, 128u + l16);
        gfx906_soa64_sk::U32x4a16 w1_cur = gfx906_soa64_sk::g_nt4(bp, 1152u + l16);
        uint32_t kb_u = uint32_t(__builtin_amdgcn_readfirstlane(kb0));
        const uint32_t kb1_m1 = uint32_t(__builtin_amdgcn_readfirstlane(kb1 - 1));
#pragma nounroll
        for (; kb_u < kb1_m1; ++kb_u) {
            gfx906_soa64_sk::GPtr bn = bp + 2176u;
            const uint16_t d_nxt = gfx906_soa64_sk::g_nt16(bn, l2);
            const gfx906_soa64_sk::U32x4a16 w0_nxt = gfx906_soa64_sk::g_nt4(bn, 128u + l16);
            const gfx906_soa64_sk::U32x4a16 w1_nxt = gfx906_soa64_sk::g_nt4(bn, 1152u + l16);
            __builtin_amdgcn_sched_barrier(0);
            eval_kb(d_cur, w0_cur, w1_cur, kb_u);
            __builtin_amdgcn_sched_barrier(0);
            bp = bn;
            d_cur = d_nxt;
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
        eval_kb(d_cur, w0_cur, w1_cur, kb1_m1);
    }

    if (kw == 1) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s_red[j][l] = acc[j];
    }
    __syncthreads();
    if (kw == 0) {
        const int row = (rt << 6) + l;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            y[std::size_t(j) * std::size_t(n_out) + row] = acc[j] + s_red[j][l];
        }
    }
}

// Stage Q4-10 (gfx906): Hierarchical Split-K Q8_0 SoA64 for medium-row projections (n_out in [2048, 4096)).
// Combines NW in-CTA K-waves (LDS reduce) with KS_BLK inter-CTA splits -> 2x-4x fewer global partials & atomic
// contentions than 1-wave KS=8/16, plus hoisted AS1/AS4 loads (30-34 VGPRs, 0 B spill).
template<int NCOLS, int KS_BLK, int NW>
__launch_bounds__(64 * NW, (NW == 2) ? 4 : 2)
__global__ void gfx906_q80_soa64_hier_splitk_kernel(
    const uint8_t* __restrict__ base,
    const Q81Block* __restrict__ x,
    float* __restrict__ part,
    uint32_t* __restrict__ cnt,
    float* __restrict__ y,
    int n_in, int n_out) {
    static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes (9 uint32s)");
    static_assert(NW >= 2, "hierarchical splitk requires NW >= 2");
    static_assert(KS_BLK * NCOLS <= 64, "hier_splitk exceeds kMaxPartFloats (64 * kMaxRows)");
    __shared__ float s_red[NW - 1][NCOLS][64];
    __shared__ int s_last;

    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int kw = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int rt = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int nb = n_in >> 5;
    constexpr int TOT_KS = KS_BLK * NW;
    const int kb0 = ((ks * NW + kw) * nb) / TOT_KS;
    const int kb1 = ((ks * NW + kw + 1) * nb) / TOT_KS;
    const uint32_t l2 = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    gfx906_soa64_sk::GPtr bp = gfx906_soa64_sk::u_gptr(base + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb0)) * 2176u);
    gfx906_soa64_sk::CU32P xbase = gfx906_soa64_sk::u_cptr(x);
    const uint32_t nb_u32 = uint32_t(nb) * 9u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    auto eval_kb = [&](uint16_t d_raw, gfx906_soa64_sk::U32x4a16 w0, gfx906_soa64_sk::U32x4a16 w1v, uint32_t kb_u) {
        const float wd = __half2float(__ushort_as_half(d_raw));
        gfx906_soa64_sk::CU32P xp = xbase + kb_u * 9u;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const uint32_t ds_raw = xp[0];
            const gfx906_soa64_sk::U32x4a4 x0 = *reinterpret_cast<const gfx906_soa64_sk::U32x4a4 __attribute__((address_space(4)))*>(xp + 1);
            const gfx906_soa64_sk::U32x4a4 x1 = *reinterpret_cast<const gfx906_soa64_sk::U32x4a4 __attribute__((address_space(4)))*>(xp + 5);
            xp += nb_u32;
            const float xd = __half2float(__ushort_as_half(uint16_t(ds_raw & 0xFFFFu)));
            int s0 = STRATA_DP4A(int(w0[0]), int(x0[0]), 0);
            s0 = STRATA_DP4A(int(w0[1]), int(x0[1]), s0);
            s0 = STRATA_DP4A(int(w0[2]), int(x0[2]), s0);
            s0 = STRATA_DP4A(int(w0[3]), int(x0[3]), s0);
            s0 = STRATA_DP4A(int(w1v[0]), int(x1[0]), s0);
            s0 = STRATA_DP4A(int(w1v[1]), int(x1[1]), s0);
            s0 = STRATA_DP4A(int(w1v[2]), int(x1[2]), s0);
            s0 = STRATA_DP4A(int(w1v[3]), int(x1[3]), s0);
            acc[j] = fmaf(wd * xd, float(s0), acc[j]);
        }
    };

    if (kb0 < kb1) {
        uint16_t d_cur = gfx906_soa64_sk::g_nt16(bp, l2);
        gfx906_soa64_sk::U32x4a16 w0_cur = gfx906_soa64_sk::g_nt4(bp, 128u + l16);
        gfx906_soa64_sk::U32x4a16 w1_cur = gfx906_soa64_sk::g_nt4(bp, 1152u + l16);
        uint32_t kb_u = uint32_t(__builtin_amdgcn_readfirstlane(kb0));
        const uint32_t kb1_m1 = uint32_t(__builtin_amdgcn_readfirstlane(kb1 - 1));
#pragma nounroll
        for (; kb_u < kb1_m1; ++kb_u) {
            gfx906_soa64_sk::GPtr bn = bp + 2176u;
            const uint16_t d_nxt = gfx906_soa64_sk::g_nt16(bn, l2);
            const gfx906_soa64_sk::U32x4a16 w0_nxt = gfx906_soa64_sk::g_nt4(bn, 128u + l16);
            const gfx906_soa64_sk::U32x4a16 w1_nxt = gfx906_soa64_sk::g_nt4(bn, 1152u + l16);
            __builtin_amdgcn_sched_barrier(0);
            eval_kb(d_cur, w0_cur, w1_cur, kb_u);
            __builtin_amdgcn_sched_barrier(0);
            bp = bn;
            d_cur = d_nxt;
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }
        eval_kb(d_cur, w0_cur, w1_cur, kb1_m1);
    }

    if (kw > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s_red[kw - 1][j][l] = acc[j];
    }
    __syncthreads();

    const int row = (rt << 6) + l;
    if (kw == 0) {
        float* const p_my = part + std::size_t(ks) * std::size_t(NCOLS) * std::size_t(n_out) + row;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float s = acc[j];
#pragma unroll
            for (int wi = 0; wi < NW - 1; ++wi) s += s_red[wi][j][l];
            p_my[std::size_t(j) * std::size_t(n_out)] = s;
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(cnt + rt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (prev == uint32_t(KS_BLK - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const float* const p_row = part + row;
    for (int j = kw; j < NCOLS; j += NW) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < KS_BLK; ++s) {
            const uint32_t bits = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(
                    p_row + (std::size_t(s) * std::size_t(NCOLS) + std::size_t(j)) * std::size_t(n_out)),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            sum += __uint_as_float(bits);
        }
        y[std::size_t(j) * std::size_t(n_out) + row] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(cnt + rt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template<int NCOLS>
inline void q8_soa64_splitk_gfx906_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const auto* base = reinterpret_cast<const uint8_t*>(w.qs);
    const int n_rt = w.n_out >> 6;
    float* part = nullptr;
    uint32_t* cnt = nullptr;
    if (w.n_out > gfx906_soa64_sk::kMaxRows ||
        !gfx906_soa64_sk::get_slot(s, part, cnt)) {
        gfx906_q80_soa64_kernel<NCOLS, false><<<unsigned(n_rt), 64, 0, s>>>(
            base, y, w.n_out, nullptr, nullptr, 0, n_rt, x, w.n_in);
        return;
    }
    const int ovr = gfx906_soa64_sk::splitk_factor_override();
    if (ovr == 0 && gfx906_soa64_sk::hier_splitk_enabled() && ((w.n_in >> 5) >= 8)) {
        if constexpr (NCOLS <= 4) {
            gfx906_q80_soa64_hier_splitk_kernel<NCOLS, 4, 2><<<dim3(unsigned(n_rt), 4u), 128, 0, s>>>(
                base, x, part, cnt, y, w.n_in, w.n_out);
            return;
        } else if constexpr (NCOLS <= 8) {
            if (gfx906_soa64_sk::hier_ks4_all_enabled()) {
                gfx906_q80_soa64_hier_splitk_kernel<NCOLS, 4, 2><<<dim3(unsigned(n_rt), 4u), 128, 0, s>>>(
                    base, x, part, cnt, y, w.n_in, w.n_out);
            } else {
                gfx906_q80_soa64_hier_splitk_kernel<NCOLS, 2, 4><<<dim3(unsigned(n_rt), 2u), 256, 0, s>>>(
                    base, x, part, cnt, y, w.n_in, w.n_out);
            }
            return;
        } else {
            gfx906_q80_soa64_hier_splitk_kernel<NCOLS, 2, 4><<<dim3(unsigned(n_rt), 2u), 256, 0, s>>>(
                base, x, part, cnt, y, w.n_in, w.n_out);
            return;
        }
    }
    const bool use16 = (ovr == 16 && NCOLS <= 4) || (ovr == 0 && NCOLS <= 2);
    if constexpr (NCOLS <= 4) {
        if (use16) {
            gfx906_q80_soa64_splitk_kernel<NCOLS, 16><<<dim3(unsigned(n_rt), 16u), 64, 0, s>>>(
                base, x, part, cnt, y, w.n_in, w.n_out);
            return;
        }
    }
    gfx906_q80_soa64_splitk_kernel<NCOLS, 8><<<dim3(unsigned(n_rt), 8u), 64, 0, s>>>(
        base, x, part, cnt, y, w.n_in, w.n_out);
}

#endif  // STRATA_HIP_GFX906
