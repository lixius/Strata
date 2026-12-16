// engine/src/kernels/cuda/gfx906_qsa_topk.cuh
// Stage Q4-11: MI50 (gfx906) Single-Launch Adaptive Wave64 QSA Block Top-K.
//
// Replaces 7-launch `qsa_block_topk_split` (hipMemsetAsync + 4x hist + count + emit =
// 70 launches/step across 10 QSA layers, reading `scores` 6 times from memory) with a
// single-launch, zero-global-scratch, 0-spill, 100% bit-exact Wave64 kernel:
//   - Path 0 (`n_kv <= width`): direct identity write `out[j] = j`, 0 reads of `scores`.
//   - Path 1 (`nb <= 4096`, ctx <= 16K): 1 coalesced 16B read into LDS + 4-way privatized
//     4-pass radix + pure-DPP Wave64 ordered emit (0 global re-reads).
//   - Path 2 (`nb > 4096`, ctx 16K..2M): 2-pass (BF16-precision) strided sampling bound `lb`,
//     then 1 barrier-free 4x-float4 streaming scan with native FP32 `f > lb_f` compare,
//     collecting `k > lb` into LDS (Case 1: exact radix + compact `(b<<1)|is_gt` bitonic +
//     emit; Case 2: exact zero-tie/flat-score `thr == lb` minimal-prefix collect; Case 3:
//     in-kernel exact streaming radix fallback if sampling bound misses).
//
// 100% bit-exact to `qsa_block_topk_ref` (`block_topk_kernel`) on all distributions.
// Opt-out: `STRATA_QSA_TOPK_GFX906=0` (or `STRATA_TOPK_OLD=1`).
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_select.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

typedef float qsa906_tk_f32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));

inline bool qsa_topk_gfx906_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_TOPK_GFX906");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ int qsa906_w64_inc_scan(int x) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, true);  // row_shr:1
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, true);  // row_shr:2
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, true);  // row_shr:4
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, true);  // row_shr:8
    x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xa, 0xf, true);  // row_bcast:15 -> rows 1,3
    x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xc, 0xf, true);  // row_bcast:31 -> rows 2,3
    return x;
}

__device__ __forceinline__ int qsa906_w64_sum(int x) {
    return __builtin_amdgcn_readlane(qsa906_w64_inc_scan(x), 63);
}

template <int NH, int NT>
__device__ __forceinline__ void qsa906_clear_hist(int hist[NH][256], int t) {
    constexpr int TOT = NH * 256;
    int* flat = &hist[0][0];
    for (int i = t; i < TOT; i += NT) flat[i] = 0;
    __syncthreads();
}

template <int NH>
__device__ __forceinline__ void qsa906_reduce_hist_256(
    int hist[NH][256], int target, int above,
    int* __restrict__ s_w4, int& s_digit, int& s_above, int t) {
    if (t < 256) {
        const int d = 255 - t;
        int val = 0;
#pragma unroll
        for (int g = 0; g < NH; ++g) val += hist[g][d];
        const int l = t & 63, w = t >> 6;
        int inc = qsa906_w64_inc_scan(val);
        if (l == 63) s_w4[w] = inc;
        __syncthreads();
        int pref = 0;
        if (w >= 1) pref += s_w4[0];
        if (w >= 2) pref += s_w4[1];
        if (w >= 3) pref += s_w4[2];
        inc += pref;
        const int exc = inc - val;
        if (above + exc < target && above + inc >= target) {
            s_digit = d;
            s_above = above + exc;
        } else if (t == 255 && above + inc < target) {
            s_digit = 0;
            s_above = above + exc;
        }
    } else {
        __syncthreads();
    }
    __syncthreads();
}

template <int NT>
__device__ __forceinline__ int qsa906_cta_exc_scan(int v, int* __restrict__ s_w, int t) {
    constexpr int NW = NT / 64;
    const int l = t & 63, w = t >> 6;
    const int inc = qsa906_w64_inc_scan(v);
    if (l == 63) s_w[w] = inc;
    __syncthreads();
    int base = 0;
#pragma unroll
    for (int i = 0; i < NW; ++i)
        if (i < w) base += s_w[i];
    __syncthreads();
    return base + inc - v;
}

template <int NT>
__global__ void __launch_bounds__(NT) gfx906_qsa_topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ steps,
    int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    constexpr int NW = NT / 64;
    constexpr int NH = 4;             // 4 KB privatized histogram (4x less contention, fast clear/reduce)
    constexpr int TS_CAP = 4096;
    constexpr int PATH1_MAX = 4096;   // <= 16K ctx: 1 coalesced read into LDS, 0 global re-reads
    __shared__ union {
        uint32_t all_keys[8192];
        struct {
            uint32_t key[TS_CAP];
            uint32_t idx[TS_CAP];
        } cand;
    } sm;
    __shared__ int hist[NH][256];
    __shared__ int s_w[NW > 16 ? NW : 16];
    __shared__ int s_gt[NW], s_eq[NW];
    __shared__ int s_digit, s_above, s_cnt, s_gt_cells, s_eq_cells;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (width <= 0) return;
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    const int lane = t & 63;
    const int wave = t >> 6;
    int* my_h = hist[wave & (NH - 1)];

    // ---- Path 0: n_kv <= width -> identity [0..n_kv-1], 0 reads of scores
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += NT) out[j] = (int32_t) j;
        return;
    }

    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int last_w = (int) (n_kv - n_bid * R);
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : last_w; };

    // ---- Path 1: nb <= 4096 -> 1 coalesced 16B load into LDS + direct 4-pass radix + Wave64 emit
    if (nb <= PATH1_MAX) {
        const int nb_i = (int) nb;
        const int nb4 = nb_i >> 2;
        const qsa906_tk_f32x4_a4* sc4 = reinterpret_cast<const qsa906_tk_f32x4_a4*>(sc);
        for (int i = t; i < nb4; i += NT) {
            const qsa906_tk_f32x4_a4 f = sc4[i];
            const int b = i << 2;
            sm.all_keys[b + 0] = order_key(f[0]);
            sm.all_keys[b + 1] = order_key(f[1]);
            sm.all_keys[b + 2] = order_key(f[2]);
            sm.all_keys[b + 3] = order_key(f[3]);
        }
        for (int b = (nb4 << 2) + t; b < nb_i; b += NT) sm.all_keys[b] = order_key(sc[b]);
        __syncthreads();

        uint32_t prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            qsa906_clear_hist<NH, NT>(hist, t);
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int b = t; b < nb_i; b += NT) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = sm.all_keys[b];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], w);
            }
            __syncthreads();
            qsa906_reduce_hist_256<NH>(hist, (int) width, above, s_w, s_digit, s_above, t);
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
        }
        const uint32_t thr = prefix;
        const int eq_budget = (int) (width - above);
        const int chunks_per_wave = ((nb_i + 63) / 64 + NW - 1) / NW;
        const int w0 = wave * chunks_per_wave * 64;
        const int w1 = (w0 + chunks_per_wave * 64 < nb_i) ? (w0 + chunks_per_wave * 64) : nb_i;
        int gt = 0, eq = 0;
        for (int b = w0 + lane; b < w1; b += 64) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = sm.all_keys[b];
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        gt = qsa906_w64_sum(gt);
        eq = qsa906_w64_sum(eq);
        if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
        __syncthreads();
        if (t == 0) {
            int eb = 0, sb = 0;
            for (int ww = 0; ww < NW; ++ww) {
                const int g2 = s_gt[ww], e2 = s_eq[ww];
                const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                s_gt[ww] = sb;
                s_eq[ww] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        __syncthreads();
        int run_sel = s_gt[wave], run_eq = s_eq[wave];
        for (int r0 = w0; r0 < w1; r0 += 64) {
            const int b = r0 + lane;
            const int w = b < w1 ? weight(b) : 0;
            const uint32_t k = w ? sm.all_keys[b] : 0u;
            const int my_gt = (w && k > thr) ? w : 0;
            const int my_eq = (w && k == thr) ? w : 0;
            if (__ballot((my_gt | my_eq) != 0) == 0ull) continue;
            const int pe = qsa906_w64_inc_scan(my_eq);
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            const int ps = qsa906_w64_inc_scan(my_sel);
            int32_t* dst = out + run_sel + ps - my_sel;
            for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
            run_eq += __builtin_amdgcn_readlane(pe, 63);
            run_sel += __builtin_amdgcn_readlane(ps, 63);
        }
        return;
    }

    // ---- Path 2: 2-pass sampling radix -> barrier-free 4x-float4 native FP32 compare scan
    int ts = 32;
    while (ts < 128 && nb > (int64_t) TS_CAP * ts) ts <<= 1;
    const int ns = (int) ((nb + ts - 1) / ts);
    if (ns <= TS_CAP) {
        for (int i = t; i < ns; i += NT) {
            const int64_t b = (int64_t) i * ts;
            sm.cand.key[i] = weight(b) ? order_key(sc[b]) : 0u;
        }
        __syncthreads();
        const int ks_want = (int) (2 * ((width + (int64_t) R * ts - 1) / ((int64_t) R * ts)) + 16);
        int need = ks_want < ns ? ks_want : ns;
        uint32_t prefix = 0;
        for (int shift = 24; shift >= 16; shift -= 8) {
            qsa906_clear_hist<NH, NT>(hist, t);
            const uint32_t hi_mask = shift == 24 ? 0u : 0xff000000u;
            for (int i = t; i < ns; i += NT) {
                const uint32_t k = sm.cand.key[i];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], 1);
            }
            __syncthreads();
            qsa906_reduce_hist_256<NH>(hist, need, 0, s_w, s_digit, s_above, t);
            prefix |= (uint32_t) s_digit << shift;
            need -= s_above;
        }
        uint32_t lb = prefix;
        if (lb > 0u && lb < 0x007fffffu) lb = 0x007fffffu;   // clamp truncated -inf to exact -inf key

        if (t == 0) { s_cnt = 0; s_gt_cells = 0; s_eq_cells = 0; }
        __syncthreads();

        const qsa906_tk_f32x4_a4* sc4 = reinterpret_cast<const qsa906_tk_f32x4_a4*>(sc);
        const int64_t full4 = n_bid >> 2;
        int my_gt_cells = 0, my_eq_cells = 0;

        const bool fast_fp = (lb >= 0x007fffffu && lb <= 0xff800000u);
        const float lb_f = fast_fp
            ? __uint_as_float((lb & 0x80000000u) ? (lb & 0x7fffffffu) : ~lb)
            : 0.0f;

        auto push_quad_fp = [&](int64_t b0, const qsa906_tk_f32x4_a4 f) {
            const bool g0 = f[0] > lb_f, g1 = f[1] > lb_f, g2 = f[2] > lb_f, g3 = f[3] > lb_f;
            if (f[0] == lb_f) my_eq_cells += R;
            if (f[1] == lb_f) my_eq_cells += R;
            if (f[2] == lb_f) my_eq_cells += R;
            if (f[3] == lb_f) my_eq_cells += R;
            const int n_lane = (int) g0 + (int) g1 + (int) g2 + (int) g3;
            if (__ballot(n_lane != 0) != 0ull) {
                my_gt_cells += n_lane * R;
                const int inc = qsa906_w64_inc_scan(n_lane);
                const int tot = __builtin_amdgcn_readlane(inc, 63);
                int base_pos = 0;
                if (lane == 0) base_pos = atomicAdd(&s_cnt, tot);
                base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                int pos = base_pos + inc - n_lane;
                if (g0 && pos < TS_CAP) { sm.cand.key[pos] = order_key(f[0]); sm.cand.idx[pos] = (uint32_t) (b0 + 0); ++pos; }
                if (g1 && pos < TS_CAP) { sm.cand.key[pos] = order_key(f[1]); sm.cand.idx[pos] = (uint32_t) (b0 + 1); ++pos; }
                if (g2 && pos < TS_CAP) { sm.cand.key[pos] = order_key(f[2]); sm.cand.idx[pos] = (uint32_t) (b0 + 2); ++pos; }
                if (g3 && pos < TS_CAP) { sm.cand.key[pos] = order_key(f[3]); sm.cand.idx[pos] = (uint32_t) (b0 + 3); ++pos; }
            }
        };

        if (fast_fp) {
            int64_t base4 = 0;
            for (; base4 + 4 * NT <= full4; base4 += 4 * NT) {
                const qsa906_tk_f32x4_a4 f0 = sc4[base4 + 0 * NT + t];
                const qsa906_tk_f32x4_a4 f1 = sc4[base4 + 1 * NT + t];
                const qsa906_tk_f32x4_a4 f2 = sc4[base4 + 2 * NT + t];
                const qsa906_tk_f32x4_a4 f3 = sc4[base4 + 3 * NT + t];
                const bool any_hit =
                    (f0[0] > lb_f) | (f0[1] > lb_f) | (f0[2] > lb_f) | (f0[3] > lb_f) |
                    (f1[0] > lb_f) | (f1[1] > lb_f) | (f1[2] > lb_f) | (f1[3] > lb_f) |
                    (f2[0] > lb_f) | (f2[1] > lb_f) | (f2[2] > lb_f) | (f2[3] > lb_f) |
                    (f3[0] > lb_f) | (f3[1] > lb_f) | (f3[2] > lb_f) | (f3[3] > lb_f);
                const bool any_eq =
                    (f0[0] == lb_f) | (f0[1] == lb_f) | (f0[2] == lb_f) | (f0[3] == lb_f) |
                    (f1[0] == lb_f) | (f1[1] == lb_f) | (f1[2] == lb_f) | (f1[3] == lb_f) |
                    (f2[0] == lb_f) | (f2[1] == lb_f) | (f2[2] == lb_f) | (f2[3] == lb_f) |
                    (f3[0] == lb_f) | (f3[1] == lb_f) | (f3[2] == lb_f) | (f3[3] == lb_f);
                if (__ballot(any_hit | any_eq) != 0ull) {
                    push_quad_fp((base4 + 0 * NT + t) << 2, f0);
                    push_quad_fp((base4 + 1 * NT + t) << 2, f1);
                    push_quad_fp((base4 + 2 * NT + t) << 2, f2);
                    push_quad_fp((base4 + 3 * NT + t) << 2, f3);
                }
            }
            for (; base4 < full4; base4 += NT) {
                const int64_t i4 = base4 + t;
                const qsa906_tk_f32x4_a4 nan4 = {NAN, NAN, NAN, NAN};
                const qsa906_tk_f32x4_a4 f = i4 < full4 ? sc4[i4] : nan4;
                push_quad_fp(i4 << 2, f);
            }
        } else {
            for (int64_t base4 = 0; base4 < full4; base4 += NT) {
                const int64_t i4 = base4 + t;
                uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                bool g0 = false, g1 = false, g2 = false, g3 = false;
                if (i4 < full4) {
                    const qsa906_tk_f32x4_a4 f = sc4[i4];
                    k0 = order_key(f[0]); k1 = order_key(f[1]);
                    k2 = order_key(f[2]); k3 = order_key(f[3]);
                    g0 = k0 > lb; g1 = k1 > lb; g2 = k2 > lb; g3 = k3 > lb;
                    if (k0 == lb) my_eq_cells += R;
                    if (k1 == lb) my_eq_cells += R;
                    if (k2 == lb) my_eq_cells += R;
                    if (k3 == lb) my_eq_cells += R;
                }
                const int n_lane = (int) g0 + (int) g1 + (int) g2 + (int) g3;
                if (__ballot(n_lane != 0) != 0ull) {
                    my_gt_cells += n_lane * R;
                    const int inc = qsa906_w64_inc_scan(n_lane);
                    const int tot = __builtin_amdgcn_readlane(inc, 63);
                    int base_pos = 0;
                    if (lane == 0) base_pos = atomicAdd(&s_cnt, tot);
                    base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                    int pos = base_pos + inc - n_lane;
                    const int64_t b0 = i4 << 2;
                    if (g0 && pos < TS_CAP) { sm.cand.key[pos] = k0; sm.cand.idx[pos] = (uint32_t) (b0 + 0); ++pos; }
                    if (g1 && pos < TS_CAP) { sm.cand.key[pos] = k1; sm.cand.idx[pos] = (uint32_t) (b0 + 1); ++pos; }
                    if (g2 && pos < TS_CAP) { sm.cand.key[pos] = k2; sm.cand.idx[pos] = (uint32_t) (b0 + 2); ++pos; }
                    if (g3 && pos < TS_CAP) { sm.cand.key[pos] = k3; sm.cand.idx[pos] = (uint32_t) (b0 + 3); ++pos; }
                }
            }
        }
        // Tail blocks [full4 * 4 .. nb - 1]
        const int64_t b_tail = (full4 << 2) + t;
        {
            const int w = b_tail < nb ? weight(b_tail) : 0;
            const uint32_t k = w ? order_key(sc[b_tail]) : 0u;
            const bool g = w > 0 && k > lb;
            if (w > 0 && k == lb) my_eq_cells += w;
            const uint64_t bm = __ballot(g);
            if (bm != 0ull) {
                if (g) my_gt_cells += w;
                const int cnt_w = __popcll(bm);
                const int rank = __mbcnt_hi((unsigned) (bm >> 32), __mbcnt_lo((unsigned) bm, 0u));
                int base_pos = 0;
                if (lane == 0) base_pos = atomicAdd(&s_cnt, cnt_w);
                base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                if (g && base_pos + rank < TS_CAP) {
                    sm.cand.key[base_pos + rank] = k;
                    sm.cand.idx[base_pos + rank] = (uint32_t) b_tail;
                }
            }
        }
        const int gt_w = qsa906_w64_sum(my_gt_cells);
        const int eq_w = qsa906_w64_sum(my_eq_cells);
        if (lane == 0) {
            if (gt_w) atomicAdd(&s_gt_cells, gt_w);
            if (eq_w) atomicAdd(&s_eq_cells, eq_w);
        }
        __syncthreads();

        const int n_gt = s_cnt;
        const int gt_cells = s_gt_cells;
        const int eq_cells = s_eq_cells;

        auto sort_and_emit_packed = [&](int nk, int eq_budget) {
            int n2 = 1;
            while (n2 < nk) n2 <<= 1;
            for (int i = nk + t; i < n2; i += NT) sm.cand.idx[i] = 0xffffffffu;
            __syncthreads();
            for (int kk = 2; kk <= n2; kk <<= 1) {
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    for (int i = t; i < n2; i += NT) {
                        const int p = i ^ j;
                        if (p > i) {
                            const bool up = (i & kk) == 0;
                            const uint32_t a = sm.cand.idx[i], b = sm.cand.idx[p];
                            if ((a > b) == up) {
                                sm.cand.idx[i] = b;
                                sm.cand.idx[p] = a;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            const int per = (nk + NT - 1) / NT;
            const int i0 = t * per;
            const int i1 = (i0 + per < nk) ? (i0 + per) : nk;
            int my_eq = 0, my_gt = 0;
            for (int i = i0; i < i1; ++i) {
                const uint32_t pk = sm.cand.idx[i];
                const int w = weight(pk >> 1);
                if (pk & 1u) my_gt += w;
                else my_eq += w;
            }
            const int eq_before = qsa906_cta_exc_scan<NT>(my_eq, s_w, t);
            int take_eq = eq_budget - eq_before;
            if (take_eq < 0) take_eq = 0;
            if (take_eq > my_eq) take_eq = my_eq;
            int wpos = qsa906_cta_exc_scan<NT>(my_gt + take_eq, s_w, t);
            int eq_left = take_eq;
            for (int i = i0; i < i1; ++i) {
                const uint32_t pk = sm.cand.idx[i];
                const int64_t b = (int64_t) (pk >> 1);
                const int w = weight(b);
                if (pk & 1u) {
                    for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
                } else {
                    for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
                }
            }
        };

        // ---- Case 1 (hot path): thr > lb, all blocks with k >= thr are in sm.cand[0..n_gt-1]
        if (n_gt <= TS_CAP && gt_cells >= (int) width) {
            uint32_t p2 = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                qsa906_clear_hist<NH, NT>(hist, t);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int i = t; i < n_gt; i += NT) {
                    const uint32_t k = sm.cand.key[i];
                    if ((k & hi_mask) == (p2 & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], weight(sm.cand.idx[i]));
                }
                __syncthreads();
                qsa906_reduce_hist_256<NH>(hist, (int) width, above, s_w, s_digit, s_above, t);
                p2 |= (uint32_t) s_digit << shift;
                above = s_above;
            }
            const uint32_t thr = p2;
            const int eq_budget = (int) (width - above);

            constexpr int RMAX = TS_CAP / NT;
            uint32_t my_pack[RMAX];
            int my_n = 0;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                const int i = t + r * NT;
                if (i < n_gt) {
                    const uint32_t k = sm.cand.key[i];
                    if (k >= thr) my_pack[my_n++] = (sm.cand.idx[i] << 1) | (k > thr ? 1u : 0u);
                }
            }
            const int cpos = qsa906_cta_exc_scan<NT>(my_n, s_w, t);
            if (t == NT - 1) s_cnt = cpos + my_n;
            __syncthreads();
            for (int r = 0; r < my_n; ++r) sm.cand.idx[cpos + r] = my_pack[r];
            __syncthreads();
            sort_and_emit_packed(s_cnt, eq_budget);
            return;
        }

        // ---- Case 2 (zero-tie / flat scores): thr == lb, above == gt_cells
        const int max_eq_blk = (int) ((width + R - 1) / R) + 1;
        if (n_gt + max_eq_blk <= TS_CAP && gt_cells < (int) width && gt_cells + eq_cells >= (int) width) {
            const int eq_budget = (int) width - gt_cells;
            for (int i = t; i < n_gt; i += NT) sm.cand.idx[i] = (sm.cand.idx[i] << 1) | 1u;
            if (t == 0) { s_cnt = n_gt; s_eq_cells = 0; }
            __syncthreads();
            for (int64_t base = 0; base < nb; base += NT) {
                const int64_t b = base + t;
                const int w = b < nb ? weight(b) : 0;
                const bool is_eq = w > 0 && order_key(sc[b]) == lb;
                const int pos = qsa906_cta_exc_scan<NT>(is_eq ? 1 : 0, s_w, t);
                const int c_exc = qsa906_cta_exc_scan<NT>(is_eq ? w : 0, s_w, t);
                const int cur_cnt = s_cnt;
                const int cur_cells = s_eq_cells;
                if (is_eq && cur_cells + c_exc < eq_budget && cur_cnt + pos < TS_CAP)
                    sm.cand.idx[cur_cnt + pos] = ((uint32_t) b << 1) | 0u;
                if (t == NT - 1) {
                    const int added_b = pos + (is_eq ? 1 : 0);
                    const int added_c = c_exc + (is_eq ? w : 0);
                    s_eq_cells = cur_cells + added_c;
                    if (cur_cells + added_c < eq_budget) s_cnt = cur_cnt + added_b;
                }
                __syncthreads();
                if (s_eq_cells >= eq_budget) {
                    const bool ins = is_eq && (cur_cells + c_exc < eq_budget) && (cur_cnt + pos < TS_CAP);
                    const int ins_sum = qsa906_cta_exc_scan<NT>(ins ? 1 : 0, s_w, t);
                    if (t == NT - 1) s_cnt = cur_cnt + ins_sum + (ins ? 1 : 0);
                    __syncthreads();
                    break;
                }
            }
            sort_and_emit_packed(s_cnt, eq_budget);
            return;
        }
    }

    // ---- Case 3: In-kernel exact streaming radix fallback (0 extra launches, 100% bit-exact)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        qsa906_clear_hist<NH, NT>(hist, t);
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += NT) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], w);
        }
        __syncthreads();
        qsa906_reduce_hist_256<NH>(hist, (int) width, above, s_w, s_digit, s_above, t);
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    const int64_t chunks_per_wave = ((nb + 63) / 64 + NW - 1) / NW;
    const int64_t w0 = (int64_t) wave * chunks_per_wave * 64;
    const int64_t w1 = (w0 + chunks_per_wave * 64 < nb) ? (w0 + chunks_per_wave * 64) : nb;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w1; b += 64) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    gt = qsa906_w64_sum(gt);
    eq = qsa906_w64_sum(eq);
    if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int ww = 0; ww < NW; ++ww) {
            const int g2 = s_gt[ww], e2 = s_eq[ww];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[ww] = sb;
            s_eq[ww] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[wave], run_eq = s_eq[wave];
    for (int64_t r0 = w0; r0 < w1; r0 += 64) {
        const int64_t b = r0 + lane;
        const int w = b < w1 ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0;
        const int my_eq = (w && k == thr) ? w : 0;
        if (__ballot((my_gt | my_eq) != 0) == 0ull) continue;
        const int pe = qsa906_w64_inc_scan(my_eq);
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        const int ps = qsa906_w64_inc_scan(my_sel);
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __builtin_amdgcn_readlane(pe, 63);
        run_sel += __builtin_amdgcn_readlane(ps, 63);
    }
}
