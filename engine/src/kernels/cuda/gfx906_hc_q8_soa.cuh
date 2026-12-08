#pragma once
// Stage Q4-9 (OPT-2B v2, gfx906): 64-row SoA Q8_0 Hyper-Connection read kernels (+0 B weight VRAM).
//
// Key gfx906 microarchitecture features:
//   1. In-place load-time repack (+0 B VRAM) into 2,176 B 64-row x 1-K-block SoA tiles:
//        - q8_down: standard 64-row SoA (rt = row >> 6, lane = row & 63).
//        - q8_up:   4-stream-interleaved 64-row SoA (rt = col >> 4, lane = (sc << 4) | (col & 15)).
//   2. Wave-uniform double-buffered s_load_dwordx16 activation broadcast:
//        - Unpacks 16 signed int8 weights via single-instruction v_cvt_f32_i32_sdwa once, then
//          streams all T tokens using 2x16-SGPR double-buffered s_load_dwordx16 + v_fmac_f32_e32
//          (0 activation LDS, 0 SGPR spills, 0 s_waitcnt stalls, ~50 VGPRs, 0 B local spill).
//        - Explicit __builtin_amdgcn_readfirstlane on wave-uniform kw/cw guarantees SMEM s_load
//          in multi-wave CTAs (fixes LLVM divergent-threadIdx.x VMEM fallback).
//   3. Hierarchical Split-K on gr_down (4 Wave64s/CTA in-LDS reduce -> KS_BLK=16 global partials,
//      with all 4 Wave64s of the last-arriving CTA sharing the 16-way finish across T tokens:
//      16x less atomic-finish load latency than single-wave KS=64).
//
// Feature flags:
//   STRATA_HC_Q8_SOA64=0     opt-out back to raw-GGUF mode=4 (and skip load-time repack)
//   STRATA_HC_Q8_SOA64_KS=N  down block-level Split-K: 16 (default, 64+16 CTAs = 320 waves) or 8
//   STRATA_HC_Q8_SOA64_UP=N  up launch mode: 0 = 64 CTAs x 256t (32 cols, 0 atomics, default),
//                            1 = 128 CTAs x 128t (16 cols, 2 K-waves/CTA + gr_q8_tail_n<2>),
//                            2 = 128 CTAs x 256t (16 cols, 4 K-waves/CTA + gr_q8_tail_n<2>)

#if defined(STRATA_HIP_GFX906)

namespace gfx906_hc_soa {

using f32x16a4 = float __attribute__((ext_vector_type(16), aligned(4)));

constexpr int kMaxKsBlk = 32;
constexpr int kMaxSlots = 4;

struct DevPart {
    float* part[kMaxSlots] = {};
    uint32_t* cnt[kMaxSlots] = {};
    bool ready = false;
};

inline DevPart& dev_part(int dev) {
    static DevPart p[64];
    return p[dev];
}

inline std::mutex& reg_mu() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const void*, bool>& soa_registry() {
    static std::unordered_map<const void*, bool> r;
    return r;
}

inline bool init_dev_part() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    DevPart& dp = dev_part(dev);
    if (dp.ready) return true;
    std::lock_guard<std::mutex> lock(reg_mu());
    if (dp.ready) return true;
    constexpr std::size_t part_floats = std::size_t(kMaxKsBlk) * std::size_t(kFusedGrMaxT) * std::size_t(PR);
    constexpr std::size_t cnt_words = std::size_t((LR / 64) + 2);
    for (int i = 0; i < kMaxSlots; ++i) {
        if (cudaMalloc(reinterpret_cast<void**>(&dp.part[i]), part_floats * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&dp.cnt[i]), cnt_words * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(dp.cnt[i], 0, cnt_words * sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int j = 0; j <= i; ++j) {
                if (dp.part[j]) { (void) cudaFree(dp.part[j]); dp.part[j] = nullptr; }
                if (dp.cnt[j]) { (void) cudaFree(dp.cnt[j]); dp.cnt[j] = nullptr; }
            }
            return false;
        }
    }
    dp.ready = true;
    return true;
}

inline bool get_dev_part(int slot, float*& part_out, uint32_t*& cnt_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    DevPart& dp = dev_part(dev);
    if (!dp.ready && !init_dev_part()) return false;
    const int idx = slot & (kMaxSlots - 1);
    part_out = dp.part[idx];
    cnt_out = dp.cnt[idx];
    return true;
}

inline bool enabled() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_HC_Q8_SOA64");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline int down_ks_override() {
    static const int ks = [] {
        const char* v = std::getenv("STRATA_HC_Q8_SOA64_KS");
        const int n = v ? std::atoi(v) : 0;
        return (n == 16 || n == 32) ? n : 0;
    }();
    return ks;
}

inline int up_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_HC_Q8_SOA64_UP");
        const int n = v ? std::atoi(v) : 2;
        return (n == 0) ? 0 : 2;
    }();
    return m;
}

}  // namespace gfx906_hc_soa

// GPU repack: raw GGUF Q8_0 (34 B/block) -> 64-row SoA (2,176 B/tile = d[64] | qs_lo[64] | qs_hi[64]).
template <bool UP_INTERLEAVED>
__global__ void __launch_bounds__(256) gr_pack_q8_soa64_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, int n_out) {
    const int nb = n_in >> 5;
    const std::size_t idx = std::size_t(blockIdx.x) * 256u + std::size_t(threadIdx.x);
    const std::size_t total = std::size_t(n_out) * std::size_t(nb);
    if (idx >= total) return;
    const int row = int(idx / std::size_t(nb));
    const int kb = int(idx - std::size_t(row) * std::size_t(nb));
    int rt, l;
    if constexpr (UP_INTERLEAVED) {
        const int n_cols = n_out / HC;
        const int sc = row / n_cols;
        const int col = row - sc * n_cols;
        rt = col >> 4;
        l = (sc << 4) | (col & 15);
    } else {
        rt = row >> 6;
        l = row & 63;
    }
    const uint8_t* sp = src + idx * 34u;
    uint8_t* tp = dst + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb)) * 2176u;
    tp[l * 2 + 0] = sp[0];
    tp[l * 2 + 1] = sp[1];
    const uint16_t* sq = reinterpret_cast<const uint16_t*>(sp + 2);
    uint16_t* dq0 = reinterpret_cast<uint16_t*>(tp + 128u + std::size_t(l) * 16u);
    uint16_t* dq1 = reinterpret_cast<uint16_t*>(tp + 1152u + std::size_t(l) * 16u);
#pragma unroll
    for (int i = 0; i < 8; ++i) dq0[i] = sq[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) dq1[i] = sq[8 + i];
}

// GPU dequant: 64-row SoA Q8_0 -> row-major BF16 (bit-for-bit identical to gr_dequant_q8_0_kernel).
template <bool UP_INTERLEAVED>
__global__ void __launch_bounds__(256) gr_dequant_q8_soa64_kernel(
    const uint8_t* __restrict__ src, uint16_t* __restrict__ out, int n_in, int n_out) {
    const int nb = n_in >> 5;
    const std::size_t i = std::size_t(blockIdx.x) * 256u + std::size_t(threadIdx.x);
    const std::size_t total = std::size_t(n_out) * std::size_t(nb) * 4u;
    if (i >= total) return;
    const std::size_t g = i >> 2;
    const int piece = int(i & 3u);
    const int row = int(g / std::size_t(nb));
    const int kb = int(g - std::size_t(row) * std::size_t(nb));
    int rt, l;
    if constexpr (UP_INTERLEAVED) {
        const int n_cols = n_out / HC;
        const int sc = row / n_cols;
        const int col = row - sc * n_cols;
        rt = col >> 4;
        l = (sc << 4) | (col & 15);
    } else {
        rt = row >> 6;
        l = row & 63;
    }
    const uint8_t* tp = src + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb)) * 2176u;
    const float d = __half2float(reinterpret_cast<const __half*>(tp)[l]);
    const uint8_t* qp = tp + ((piece < 2) ? (128u + std::size_t(l) * 16u + std::size_t(piece) * 8u)
                                          : (1152u + std::size_t(l) * 16u + std::size_t(piece - 2) * 8u));
    const int2 qw = *reinterpret_cast<const int2*>(qp);
    uint16_t bf[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        bf[k]     = bf16_from_f32(d * float(int8_t((qw.x >> (8 * k)) & 0xff)));
        bf[k + 4] = bf16_from_f32(d * float(int8_t((qw.y >> (8 * k)) & 0xff)));
    }
    uint16_t* dst = out + g * 32u + std::size_t(piece) * 8u;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(bf);
}

// Half-block (16 weights) evaluator:
// Unpacks 16 signed int8s ONCE into 16 VGPRs via v_cvt_f32_i32_sdwa, then double-buffers
// wave-uniform s_load_dwordx16 across k=0..T-1 (only 32 SGPRs live -> 0 SGPR spills, 0 stalls!).
template <int T, typename XPtrFn>
__device__ __forceinline__ void gr906_soa64_half16(
    gr906_u32x4 w, int x_off16, XPtrFn&& xptr, float (&b_acc)[T]) {
    const float f0  = float(int8_t(w[0] & 0xffu));
    const float f1  = float(int8_t((w[0] >> 8) & 0xffu));
    const float f2  = float(int8_t((w[0] >> 16) & 0xffu));
    const float f3  = float(int8_t(w[0] >> 24));
    const float f4  = float(int8_t(w[1] & 0xffu));
    const float f5  = float(int8_t((w[1] >> 8) & 0xffu));
    const float f6  = float(int8_t((w[1] >> 16) & 0xffu));
    const float f7  = float(int8_t(w[1] >> 24));
    const float f8  = float(int8_t(w[2] & 0xffu));
    const float f9  = float(int8_t((w[2] >> 8) & 0xffu));
    const float f10 = float(int8_t((w[2] >> 16) & 0xffu));
    const float f11 = float(int8_t(w[2] >> 24));
    const float f12 = float(int8_t(w[3] & 0xffu));
    const float f13 = float(int8_t((w[3] >> 8) & 0xffu));
    const float f14 = float(int8_t((w[3] >> 16) & 0xffu));
    const float f15 = float(int8_t(w[3] >> 24));

    auto dot16 = [&](const gfx906_hc_soa::f32x16a4& xv, float a) -> float {
        a = fmaf(f0,  xv[0],  a); a = fmaf(f1,  xv[1],  a);
        a = fmaf(f2,  xv[2],  a); a = fmaf(f3,  xv[3],  a);
        a = fmaf(f4,  xv[4],  a); a = fmaf(f5,  xv[5],  a);
        a = fmaf(f6,  xv[6],  a); a = fmaf(f7,  xv[7],  a);
        a = fmaf(f8,  xv[8],  a); a = fmaf(f9,  xv[9],  a);
        a = fmaf(f10, xv[10], a); a = fmaf(f11, xv[11], a);
        a = fmaf(f12, xv[12], a); a = fmaf(f13, xv[13], a);
        a = fmaf(f14, xv[14], a); a = fmaf(f15, xv[15], a);
        return a;
    };

    gfx906_hc_soa::f32x16a4 x_cur = *reinterpret_cast<const gfx906_hc_soa::f32x16a4*>(xptr(0) + x_off16);
#pragma unroll
    for (int k = 0; k + 1 < T; ++k) {
        const gfx906_hc_soa::f32x16a4 x_nxt = *reinterpret_cast<const gfx906_hc_soa::f32x16a4*>(xptr(k + 1) + x_off16);
        __builtin_amdgcn_sched_barrier(0);
        b_acc[k] = dot16(x_cur, b_acc[k]);
        __builtin_amdgcn_sched_barrier(0);
        x_cur = x_nxt;
    }
    b_acc[T - 1] = dot16(x_cur, b_acc[T - 1]);
}

template <int T, typename XPtrFn>
__device__ __forceinline__ void gr906_soa64_eval_kb(
    uint16_t d_raw, gr906_u32x4 w0, gr906_u32x4 w1v, int kb, XPtrFn&& xptr, float (&acc)[T]) {
    const float wd = __half2float(__ushort_as_half(d_raw));
    float b_acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) b_acc[k] = 0.0f;
    gr906_soa64_half16<T>(w0,  kb * 32,      xptr, b_acc);
    gr906_soa64_half16<T>(w1v, kb * 32 + 16, xptr, b_acc);
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = fmaf(wd, b_acc[k], acc[k]);
}

// 4-Wave64 CTA (256 threads) hierarchical Split-K down kernel:
//   - grid = (LR/64 + has_inj, KS_BLK), KS_BLK=16 -> 80 CTAs = 320 Wave64s (q4_lite) / 96 CTAs (flash_next).
//   - 4 waves reduce in LDS inside the CTA, writing only KS_BLK=16 partials per row.
//   - All 4 waves of the last-arriving CTA share the 16-way finish across T tokens (<= 32 glc loads/wave!).
template <int T, int KS_BLK>
__launch_bounds__(256, (T <= 4) ? 3 : 2)
__global__ void gr_down_q8_soa64_gfx906_kernel(
    GrMulti m, float* __restrict__ part, uint32_t* __restrict__ cnt) {
    constexpr int NB = D / 32;                    // 256 (q4_lite) or 320 (flash_next)
    constexpr int N_RT = LR / 64;                 // 4 or 5
    constexpr int TOT_KS = KS_BLK * 4;            // 64 or 32
    static_assert((D % 32 == 0) && (LR % 64 == 0) && (NB % TOT_KS == 0), "gr_down_q8_soa64 geometry");
    constexpr int KB_PER_WAVE = NB / TOT_KS;      // 4 (q4_lite KS=16) or 5 (flash_next KS=16)

    __shared__ float s_red[3][T][64];
    __shared__ int s_last;

    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int kw = __builtin_amdgcn_readfirstlane(tid >> 6);   // 0..3 (wave-uniform!)
    const int rt = int(blockIdx.x);
    const int ks_b = int(blockIdx.y);                          // 0..KS_BLK-1
    const int kb0 = (ks_b * 4 + kw) * KB_PER_WAVE;
    const int kb1 = kb0 + KB_PER_WAVE;

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;

    if (rt == N_RT) {
        // HC=4 inject rows (either Q8_0 q8_inject or BF16 w_inject): wave kw handles row kw across the CTA's K-slice.
        const int kb_cta0 = ks_b * (4 * KB_PER_WAVE);
        const int kb_cta1 = kb_cta0 + (4 * KB_PER_WAVE);
        if (m.a[0].q8_inject != nullptr) {
            const int blk2 = l >> 5;   // 0 or 1 (2 Q8_0 blocks = 64 elems per step)
            const int elem = l & 31;
            for (int b = kb_cta0; b < kb_cta1; b += 2) {
                const uint8_t* bp = m.a[0].q8_inject + (std::size_t(kw) * std::size_t(NB) + std::size_t(b + blk2)) * 34u;
                const float d = __half2float(__ushort_as_half(uint16_t(bp[0]) | (uint16_t(bp[1]) << 8)));
                const float w = d * float(int8_t(bp[2 + elem]));
                const int xcol = (b + blk2) * 32 + elem;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    acc[k] = fmaf(w, m.xn[std::size_t(k) * std::size_t(D) + std::size_t(xcol)], acc[k]);
                }
            }
        } else {
            const int col0 = kb_cta0 * 32;
            const int n_chunks = (4 * KB_PER_WAVE * 32) >> 7;
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(m.a[0].w_inject + std::size_t(kw) * std::size_t(D) + col0);
            for (int ch = 0; ch < n_chunks; ++ch) {
                const uint32_t w2 = __builtin_nontemporal_load(wr + ch * 64 + l);
                const float w0 = __uint_as_float(w2 << 16);
                const float w1 = __uint_as_float(w2 & 0xffff0000u);
                const int xcol = col0 + ch * 128 + l * 2;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float2 xv = *reinterpret_cast<const float2*>(m.xn + std::size_t(k) * std::size_t(D) + xcol);
                    acc[k] = fmaf(w1, xv.y, fmaf(w0, xv.x, acc[k]));
                }
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = gr906_dpp_sum64(acc[k]);
            if (l == 0) part[(std::size_t(ks_b) * std::size_t(T) + std::size_t(k)) * std::size_t(PR) + LR + kw] = s;
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(cnt + N_RT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = (prev == uint32_t(KS_BLK - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!s_last) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (l == 0) {
            // Wave kw finishes inject row kw for all T tokens in parallel!
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < KS_BLK; ++s) {
                    const uint32_t bits = __hip_atomic_load(
                        reinterpret_cast<const uint32_t*>(
                            part + (std::size_t(s) * std::size_t(T) + std::size_t(k)) * std::size_t(PR) + LR + kw),
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    sum += __uint_as_float(bits);
                }
                m.a[k].inject_out[kw] = sum;
            }
        }
        __syncthreads();
        if (tid == 0) __hip_atomic_store(cnt + N_RT, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }

    const uint8_t* const rbase = m.a[0].q8_down + (std::size_t(rt) * std::size_t(NB) + std::size_t(kb0)) * 2176u;
    auto xptr = [&](int k) -> const float* { return m.xn + std::size_t(k) * std::size_t(D); };

    const uint8_t* bp = rbase;
    uint16_t d_cur = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp) + l);
    gr906_u32x4 w0_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 128u) + l);
    gr906_u32x4 w1_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 1152u) + l);
#pragma nounroll
    for (int kb = kb0; kb + 1 < kb1; ++kb) {
        const uint8_t* const bp_nxt = bp + 2176u;
        const uint16_t d_nxt = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp_nxt) + l);
        const gr906_u32x4 w0_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 128u) + l);
        const gr906_u32x4 w1_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 1152u) + l);
        __builtin_amdgcn_sched_barrier(0);
        gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb, xptr, acc);
        __builtin_amdgcn_sched_barrier(0);
        bp = bp_nxt;
        d_cur = d_nxt;
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }
    gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb1 - 1, xptr, acc);

    // In-CTA 4-wave reduction in LDS -> only 1 partial written per CTA!
    if (kw > 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) s_red[kw - 1][k][l] = acc[k];
    }
    __syncthreads();

    const int row = (rt << 6) + l;
    if (kw == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float sum = (acc[k] + s_red[0][k][l]) + (s_red[1][k][l] + s_red[2][k][l]);
            part[(std::size_t(ks_b) * std::size_t(T) + std::size_t(k)) * std::size_t(PR) + row] = sum;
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
    // All 4 Wave64s cooperate across T tokens -> at T=8 each wave does only 2 x 16 = 32 glc loads!
    const float* const p_row = part + row;
    for (int k = kw; k < T; k += 4) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < KS_BLK; ++s) {
            const uint32_t bits = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(
                    p_row + (std::size_t(s) * std::size_t(T) + std::size_t(k)) * std::size_t(PR)),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            sum += __uint_as_float(bits);
        }
        const float x = sum * (1.0f / float(HC));
        m.a[k].lo[row] = x / (1.0f + __expf(-x));
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(cnt + rt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Up Mode 0: 64 CTAs (q4_lite) / 80 CTAs (flash_next) x 256 threads (2 col-waves x 2 K-waves = 256/320 waves).
// Zero global atomics for q8_mixed!
template <int T>
__launch_bounds__(256, (T <= 4) ? 2 : 1)
__global__ void gr_up_q8_soa64_c32_gfx906_kernel(GrMulti m) {
    constexpr int NB_UP = LR / 32;        // 8 (q4_lite) or 10 (flash_next)
    constexpr int KB_HALF = NB_UP / 2;    // 4 or 5
    static_assert((LR % 64 == 0) && (HC == 4) && (N % 32 == 0), "gr_up_q8_soa64_c32 geometry");

    __shared__ float s_kred[2][T][64];
    __shared__ float s_mix[T][32];

    const int tid = int(threadIdx.x);
    const int w64 = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int l = tid & 63;
    const int cw = w64 & 1;               // wave-uniform!
    const int kw = w64 >> 1;              // wave-uniform!
    const int d0 = int(blockIdx.x) * 32;
    const int rt = (int(blockIdx.x) << 1) + cw;
    const int kb0 = kw * KB_HALF;
    const int kb1 = kb0 + KB_HALF;

    const uint8_t* const rbase = m.a[0].q8_up + (std::size_t(rt) * std::size_t(NB_UP) + std::size_t(kb0)) * 2176u;
    auto xptr = [&](int k) -> const float* { return m.a[k].lo; };

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;

    const uint8_t* bp = rbase;
    uint16_t d_cur = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp) + l);
    gr906_u32x4 w0_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 128u) + l);
    gr906_u32x4 w1_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 1152u) + l);
#pragma nounroll
    for (int kb = kb0; kb + 1 < kb1; ++kb) {
        const uint8_t* const bp_nxt = bp + 2176u;
        const uint16_t d_nxt = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp_nxt) + l);
        const gr906_u32x4 w0_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 128u) + l);
        const gr906_u32x4 w1_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 1152u) + l);
        __builtin_amdgcn_sched_barrier(0);
        gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb, xptr, acc);
        __builtin_amdgcn_sched_barrier(0);
        bp = bp_nxt;
        d_cur = d_nxt;
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }
    gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb1 - 1, xptr, acc);

    if (kw == 1) {
#pragma unroll
        for (int k = 0; k < T; ++k) s_kred[cw][k][l] = acc[k];
    }
    __syncthreads();

    const bool do_q8 = (m.a[0].q8_mixed != nullptr);
    if (kw == 0) {
        const int sc = l >> 4;
        const int c16 = l & 15;
        const int col = d0 + cw * 16 + c16;
        const int xn_idx = sc * N + col;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float dot = acc[k] + s_kred[cw][k][l];
            const float xv = m.xn[std::size_t(k) * std::size_t(D) + std::size_t(xn_idx)];
            float g = xv * sigmoidf_(dot);
            g += __shfl_xor(g, 32, 64);
            g += __shfl_xor(g, 16, 64);
            const float mix = g * (1.0f / float(HC));
            if (l < 16) {
                m.a[k].mixed[col] = mix;
                if (do_q8) s_mix[k][cw * 16 + c16] = mix;
            }
        }
    }

    if (!do_q8) return;
    __syncthreads();

    const int warp32 = tid >> 5;
    const int l32 = tid & 31;
    if (warp32 < T) {
        const float xi = s_mix[warp32][l32];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp32].q8_mixed) + int(blockIdx.x);
        y->qs[l32] = q;
        if (l32 == 0) y->ds = q8_1_ds(d, sum);
    }
}

// Up Mode 1 & 2: 128 CTAs (q4_lite) / 160 CTAs (flash_next) x KWAVES*64 threads (16 cols/CTA, better 60-CU balance).
template <int T, int KWAVES>
__launch_bounds__(KWAVES * 64, (KWAVES == 2) ? ((T <= 4) ? 4 : 2) : ((T <= 4) ? 2 : 1))
__global__ void gr_up_q8_soa64_c16_gfx906_kernel(GrMulti m) {
    constexpr int NB_UP = LR / 32;
    static_assert((LR % 64 == 0) && (HC == 4) && (N % 16 == 0) && (NB_UP % KWAVES == 0), "gr_up_q8_soa64_c16 geometry");
    constexpr int KB_PER_W = NB_UP / KWAVES;

    __shared__ float s_kred[KWAVES - 1][T][64];

    const int tid = int(threadIdx.x);
    const int kw = __builtin_amdgcn_readfirstlane(tid >> 6);   // 0..KWAVES-1 (wave-uniform!)
    const int l = tid & 63;
    const int rt = int(blockIdx.x);
    const int d0 = rt * 16;
    const int kb0 = kw * KB_PER_W;
    const int kb1 = kb0 + KB_PER_W;

    const uint8_t* const rbase = m.a[0].q8_up + (std::size_t(rt) * std::size_t(NB_UP) + std::size_t(kb0)) * 2176u;
    auto xptr = [&](int k) -> const float* { return m.a[k].lo; };

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;

    const uint8_t* bp = rbase;
    uint16_t d_cur = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp) + l);
    gr906_u32x4 w0_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 128u) + l);
    gr906_u32x4 w1_cur = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp + 1152u) + l);
#pragma nounroll
    for (int kb = kb0; kb + 1 < kb1; ++kb) {
        const uint8_t* const bp_nxt = bp + 2176u;
        const uint16_t d_nxt = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(bp_nxt) + l);
        const gr906_u32x4 w0_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 128u) + l);
        const gr906_u32x4 w1_nxt = __builtin_nontemporal_load(reinterpret_cast<const gr906_u32x4*>(bp_nxt + 1152u) + l);
        __builtin_amdgcn_sched_barrier(0);
        gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb, xptr, acc);
        __builtin_amdgcn_sched_barrier(0);
        bp = bp_nxt;
        d_cur = d_nxt;
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }
    gr906_soa64_eval_kb<T>(d_cur, w0_cur, w1_cur, kb1 - 1, xptr, acc);

    if (kw > 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) s_kred[kw - 1][k][l] = acc[k];
    }
    __syncthreads();

    if (kw == 0) {
        const int sc = l >> 4;
        const int c16 = l & 15;
        const int col = d0 + c16;
        const int xn_idx = sc * N + col;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float dot = acc[k];
#pragma unroll
            for (int w = 0; w < KWAVES - 1; ++w) dot += s_kred[w][k][l];
            const float xv = m.xn[std::size_t(k) * std::size_t(D) + std::size_t(xn_idx)];
            float g = xv * sigmoidf_(dot);
            g += __shfl_xor(g, 32, 64);
            g += __shfl_xor(g, 16, 64);
            if (l < 16) m.a[k].mixed[col] = g * (1.0f / float(HC));
        }
    }

    if (m.a[0].q8_mixed == nullptr) return;
    __shared__ int last;
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (tid == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        const uint32_t prev = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last = (prev == 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    constexpr int W32_CNT = KWAVES * 2;
    const int w32 = tid >> 5, l32 = tid & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = w32; k < T; k += W32_CNT) {
        const uint32_t bits = __hip_atomic_load(
            reinterpret_cast<const uint32_t*>(m.a[k].mixed + c0 + l32),
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float xi = __uint_as_float(bits);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[l32] = q;
        if (l32 == 0) y->ds = q8_1_ds(d, sum);
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(m.a[0].q8_cnt + d0 / 32, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int T>
inline bool launch_q8_soa64_gfx906_t(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    if (!gfx906_hc_soa::enabled() ||
        (LR % 64) != 0 || (D % 32) != 0 || HC != 4 || (N % 32) != 0)
        return false;
    {
        std::lock_guard<std::mutex> lock(gfx906_hc_soa::reg_mu());
        const auto& reg = gfx906_hc_soa::soa_registry();
        const auto fd = reg.find(m.a[0].q8_down);
        const auto fu = reg.find(m.a[0].q8_up);
        if (fd == reg.end() || fu == reg.end() || fd->second != false || fu->second != true) return false;
    }
    float* part = nullptr;
    uint32_t* cnt = nullptr;
    if (!gfx906_hc_soa::get_dev_part(m.slot, part, cnt)) return false;

    gr_norm_bf16_hcf_gfx906_kernel<T><<<dim3(unsigned(T), HC), THREADS, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);

    const bool has_inj = (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr);
    const unsigned bx_down = unsigned((LR / 64) + (has_inj ? 1 : 0));
    const int ks_ovr = gfx906_hc_soa::down_ks_override();
    const int ks = (ks_ovr != 0) ? ks_ovr : ((T <= 4) ? 16 : 32);
    if constexpr ((D / 32) % 128 == 0) {
        if (ks == 32) {
            gr_down_q8_soa64_gfx906_kernel<T, 32><<<dim3(bx_down, 32u), 256, 0, st>>>(m, part, cnt);
        } else {
            gr_down_q8_soa64_gfx906_kernel<T, 16><<<dim3(bx_down, 16u), 256, 0, st>>>(m, part, cnt);
        }
    } else {
        gr_down_q8_soa64_gfx906_kernel<T, 16><<<dim3(bx_down, 16u), 256, 0, st>>>(m, part, cnt);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);

    const int um = gfx906_hc_soa::up_mode();
    if constexpr ((LR / 32) % 4 == 0) {
        if (um != 0) {
            gr_up_q8_soa64_c16_gfx906_kernel<T, 4><<<unsigned(N / 16), 256, 0, st>>>(m);
            return true;
        }
    }
    gr_up_q8_soa64_c32_gfx906_kernel<T><<<unsigned(N / 32), 256, 0, st>>>(m);
    return true;
}

#endif  // STRATA_HIP_GFX906
