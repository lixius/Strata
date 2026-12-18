#pragma once
// Stage Q4-10 (gfx906): Fast Wave64 Streaming KV Resolve + Identity Pre-Map (+0 B VRAM).
//
// Two complementary optimizations for streamed QSA KV caches (--max-context 524288 --kv-resident 32768):
//   1. `kv_stream_reset_identity` (STRATA_KV_IDENTITY_PREMAP=1, opt-out =0):
//      On a freshly initialized/zeroed non-elastic streamed QSA state (`qsa_state_init` / `qsa_state_zero`),
//      pre-map blocks `[0, min(n_slots, n_blocks))` 1:1 to VRAM slots `[0, pre)` with `slot_stamp = -1`,
//      `slot_ref = 0`, and `ctl[1] = -1` (identity-intact sentinel, preserved across `copy_residency` since
//      `copy_residency` copies `ctl[0..3]`, and cleared to `0` on `refresh_residency`'s `kv_stream_reset`).
//      Prefill and decode `kv_append` populate VRAM slots in parallel with the host mirror so every context
//      up to `--kv-resident` (32,768 tokens) runs with 0% misses (0 PCIe reads) and hits the O(1) fast path.
//      The instant any query reaches `n_kv > pre * 4`, `ctl[1]` transitions to `>= 0` and full CLOCK eviction
//      takes over seamlessly.
//   2. `gfx906_kv_resolve_body` (STRATA_KV_RESOLVE_FAST=1, opt-out =0):
//      - O(1) identity-intact fast path when `ctl[1] == -1` and `max(n_kv) <= pre * 4` (0 global table touches).
//      - Full-scan path (context > kv-resident or after snapshot restore): parallel `(q, v4)` flattening with
//        power-of-2 bitshifts (0 integer divisions), 4B-aligned `I32x4a4` 16B loads (handles `cap = 2051`),
//        `b0 == b3` collapse, read-before-write `slot_ref` guard, 0-atomic Wave64 DPP `lookups` sum &
//        `block_scan_w64`, early exit on `s_nmiss == 0`, and lean `copy_kernel<<<60, 128>>>` (1 CTA/CU).

#if defined(STRATA_HIP_GFX906)

namespace gfx906_kv_stream {

using I32x4a4 = int32_t __attribute__((ext_vector_type(4), aligned(4)));
using U32x4a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

inline bool resolve_fast_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KV_RESOLVE_FAST");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ int dpp_sum64_i32(int v) {
    v += __builtin_amdgcn_mov_dpp(v, 0xb1, 0xf, 0xf, false);
    v += __builtin_amdgcn_mov_dpp(v, 0x4e, 0xf, 0xf, false);
    v += __builtin_amdgcn_mov_dpp(v, 0x141, 0xf, 0xf, false);
    v += __builtin_amdgcn_mov_dpp(v, 0x140, 0xf, 0xf, false);
    const int r0  = __builtin_amdgcn_readlane(v, 0);
    const int r16 = __builtin_amdgcn_readlane(v, 16);
    const int r32 = __builtin_amdgcn_readlane(v, 32);
    const int r48 = __builtin_amdgcn_readlane(v, 48);
    return (r0 + r16) + (r32 + r48);
}

__device__ __forceinline__ float dpp_sum64_f32(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    return (__builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0)) +
            __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16))) +
           (__builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32)) +
            __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48)));
}

// Block-wide exclusive prefix sum of one int per thread (1024 threads = 16 Wave64s) using Wave64 DPP.
__device__ __forceinline__ int block_scan_w64(int v, int* wave_sums, int& total) {
    const int l = int(threadIdx.x) & 63;
    const int w = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
    int x = v;
    x += __builtin_amdgcn_mov_dpp(x, 0x111, 0xf, 0xf, true);  // row_shr:1
    x += __builtin_amdgcn_mov_dpp(x, 0x112, 0xf, 0xf, true);  // row_shr:2
    x += __builtin_amdgcn_mov_dpp(x, 0x114, 0xf, 0xf, true);  // row_shr:4
    x += __builtin_amdgcn_mov_dpp(x, 0x118, 0xf, 0xf, true);  // row_shr:8
    const int s0 = __builtin_amdgcn_readlane(x, 15);
    const int s1 = __builtin_amdgcn_readlane(x, 31);
    const int s2 = __builtin_amdgcn_readlane(x, 47);
    const int s3 = __builtin_amdgcn_readlane(x, 63);
    const int row = l >> 4;
    if (row == 1) x += s0;
    else if (row == 2) x += (s0 + s1);
    else if (row == 3) x += (s0 + s1 + s2);
    if (l == 63) wave_sums[w] = s0 + s1 + s2 + s3;
    __syncthreads();
    if (w == 0) {
        int t = (l < 16) ? wave_sums[l] : 0;
        t += __builtin_amdgcn_mov_dpp(t, 0x111, 0xf, 0xf, true);
        t += __builtin_amdgcn_mov_dpp(t, 0x112, 0xf, 0xf, true);
        t += __builtin_amdgcn_mov_dpp(t, 0x114, 0xf, 0xf, true);
        t += __builtin_amdgcn_mov_dpp(t, 0x118, 0xf, 0xf, true);
        if (l < 16) wave_sums[l] = t;
    }
    __syncthreads();
    total = wave_sums[15];
    const int excl = x - v + (w > 0 ? wave_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

template <bool is_prefetch>
__device__ __forceinline__ void resolve_body_p4_w64(KvStreamMap m, const int32_t* __restrict__ ids,
                                                    const int32_t* __restrict__ steps,
                                                    const int32_t* __restrict__ step0,
                                                    int n_q, int cap, int max_miss = 0) {
    __shared__ int s_nmiss, s_cut;
    __shared__ int s_widths[16];
    __shared__ int s_nkvs[16];
    __shared__ int s_tail_blk[16];
    __shared__ int wave_sums[16];
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int epoch = m.ctl[0] + 1;
    const int hand_in = m.ctl[1];
    const int pos0_block = is_prefetch
        ? ((step0 != nullptr ? step0[kStepPos] : steps[kStepPos]) >> 2)
        : 0;
    if (tid < n_q) {
        s_widths[tid] = steps[tid * kStepCount + kStepWidth];
        s_nkvs[tid] = steps[tid * kStepCount + kStepNKv];
        if constexpr (is_prefetch) {
            const int qb = steps[tid * kStepCount + kStepPos] >> 2;
            s_tail_blk[tid] = pos0_block < qb ? pos0_block : qb;
        }
    }
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    // O(1) identity-intact fast path: when page_table[0..pre-1] == 0..pre-1 has never been evicted
    // (`hand_in == -1`) and every query's context `n_kv <= pre * 4` (or prefetch `pos0_block <= pre`),
    // every block is guaranteed resident in VRAM with 0 misses and 0 global page_table/slot_stamp traffic.
    if (hand_in == -1) {
        const long long pre = m.n_slots < m.n_blocks ? m.n_slots : m.n_blocks;
        if constexpr (is_prefetch) {
            if ((long long) pos0_block <= pre) {
                if (tid == 0) m.ctl[2] = 0;   // copy_kernel sees 0; keep ctl[1] == -1 sentinel intact
                return;
            }
        } else {
            const long long pre_cells = pre * 4ll;
            bool all_in = true;
            int approx_blocks = 0;
            for (int q = 0; q < n_q; ++q) {
                if ((long long) s_nkvs[q] > pre_cells) {
                    all_in = false;
                    break;
                }
                approx_blocks += (s_widths[q] + 3) >> 2;
            }
            if (all_in) {
                if (tid == 0) {
                    m.ctl[0] = epoch;
                    m.ctl[2] = 0;
                    unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
                    c[1] += (unsigned long long) approx_blocks;
                    c[2] += 1ull;
                }
                return;
            }
        }
    }

    int max_w = 0;
    for (int q = 0; q < n_q; ++q) {
        const int wq = s_widths[q];
        if (wq > max_w) max_w = wq;
    }
    if constexpr (is_prefetch) {
        if (max_w <= 0) {
            if (tid == 0) m.ctl[2] = 0;   // gated off by device-side fast-exit; preserve ctl[1]
            return;
        }
    }

    const int n = int(m.n_slots);
    const int half_n = n > 1 ? (n >> 1) : n;
    const int miss_limit = is_prefetch
        ? ((max_miss > 0 && max_miss < half_n) ? max_miss : half_n)
        : n;

    const int stride_v4 = (max_w + 3) >> 2;
    const int shift = (stride_v4 <= 1) ? 0 : (32 - __clz(stride_v4 - 1));
    const int p2 = 1 << shift;
    const int mask = p2 - 1;
    const int total_slots = n_q << shift;

    int lookups = 0;
    auto touch_block = [&](int b, int tail_blk) {
        if constexpr (is_prefetch) {
            if (b < 0 || b >= tail_blk) return;   // never prefetch incomplete/active tail blocks
        }
        ++lookups;
        const int sl = m.page_table[b];
        if (sl >= 0) {
            if (m.slot_stamp[sl] != epoch) {
                m.slot_stamp[sl] = epoch;
                if constexpr (!is_prefetch) {
                    if (m.slot_ref[sl] == 0) m.slot_ref[sl] = 1;
                }
            }
        } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
            const int miss = atomicAdd(&s_nmiss, 1);
            if (miss < miss_limit) m.miss_block[miss] = b;
            else atomicExch(&m.page_table[b], -1);
        }
    };

    for (int idx = tid; idx < total_slots; idx += 1024) {
        const int q = idx >> shift;
        const int v4 = idx & mask;
        const int width = s_widths[q];
        const int i0 = v4 << 2;
        if (i0 >= width) continue;
        const int tail_blk = is_prefetch ? s_tail_blk[q] : 0;
        const int32_t* qi = ids + (long long) q * cap;
        if (i0 + 4 <= width) {
            const I32x4a4 g = *reinterpret_cast<const I32x4a4*>(qi + i0);
            const int b0 = g[0] >> 2;
            const int b3 = g[3] >> 2;
            if (b0 == b3) {
                if (i0 == 0 || (qi[i0 - 1] >> 2) != b0) touch_block(b0, tail_blk);
            } else {
                int prev = (i0 > 0) ? (qi[i0 - 1] >> 2) : -1;
                if (b0 != prev) { touch_block(b0, tail_blk); prev = b0; }
                const int b1 = g[1] >> 2;
                if (b1 != prev) { touch_block(b1, tail_blk); prev = b1; }
                const int b2 = g[2] >> 2;
                if (b2 != prev) { touch_block(b2, tail_blk); prev = b2; }
                if (b3 != prev) { touch_block(b3, tail_blk); }
            }
        } else {
            int prev = (i0 > 0) ? (qi[i0 - 1] >> 2) : -1;
            for (int i = i0; i < width; ++i) {
                const int b = qi[i] >> 2;
                if (b != prev) { touch_block(b, tail_blk); prev = b; }
            }
        }
    }

    const int ws = dpp_sum64_i32(lookups);
    if (l == 0) wave_sums[w] = ws;
    __syncthreads();

    int total_lookups = 0;
    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) total_lookups += wave_sums[k];
    }

    const int raw_miss = s_nmiss;
    const int need = is_prefetch ? (raw_miss < miss_limit ? raw_miss : miss_limit) : raw_miss;
    if (need == 0) {
        if (tid == 0) {
            m.ctl[0] = epoch;
            if constexpr (!is_prefetch) {
                if (hand_in < 0) m.ctl[1] = 0;
            }
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + (is_prefetch ? 12 : 4));
            c[1] += (unsigned long long) total_lookups;
            c[2] += 1ull;
        }
        return;
    }

    // Ensure tid == 0 has finished reading wave_sums before block_scan_w64 overwrites it.
    __syncthreads();

    const int rec = need < n ? need : n;
    int hand = hand_in < 0 ? 0 : hand_in, got = 0;
    const int step = n < 1024 ? n : 1024;
    for (int scanned = 0; got < rec && scanned < 3 * n; scanned += step) {
        const bool in = tid < step;
        const int j = in ? int(((long long) hand + tid) % n) : 0;
        const bool mine = in && (m.slot_stamp[j] == epoch || (is_prefetch && m.slot_block[j] >= pos0_block));
        const bool cand = in && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan_w64(cand ? 1 : 0, wave_sums, total);
        const int want = rec - got;
        if (tid == 0) s_cut = step;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (tid < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = int(((long long) hand + cut) % n);
        __syncthreads();
    }

    const int placed = got < rec ? got : rec;
    for (int k = tid; k < rec; k += 1024) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = is_prefetch ? 0 : 1;
        m.page_table[b] = sl;
    }

    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if constexpr (!is_prefetch) {
            if (placed < raw_miss) m.ctl[3] += 1;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[0] += (unsigned long long) placed;
            c[1] += (unsigned long long) total_lookups;
            c[2] += 1ull;
        } else {
            unsigned long long* p = reinterpret_cast<unsigned long long*>(m.ctl + 12);
            p[0] += (unsigned long long) placed;
            p[1] += (unsigned long long) total_lookups;
            p[2] += 1ull;
        }
    }
}

template <int NT>
__device__ __forceinline__ void pf_qproj_eval_half(
    uint32_t w01, uint32_t w23, const float4* __restrict__ x4_it, int64_t ldx4, int l2, float (&acc)[NT]) {
    const float f0 = __uint_as_float(w01 << 16);
    const float f1 = __uint_as_float(w01 & 0xffff0000u);
    const float f2 = __uint_as_float(w23 << 16);
    const float f3 = __uint_as_float(w23 & 0xffff0000u);
    constexpr int B = (NT <= 4) ? NT : 4;
    float4 xa[B];
#pragma unroll
    for (int k = 0; k < B; ++k) xa[k] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
#pragma unroll
    for (int k = 0; k < B; ++k) {
        float a = acc[k];
        a = fmaf(f0, xa[k].x, a);
        a = fmaf(f1, xa[k].y, a);
        a = fmaf(f2, xa[k].z, a);
        a = fmaf(f3, xa[k].w, a);
        acc[k] = a;
    }
    if constexpr (NT > 4) {
        float4 xb[NT - 4];
#pragma unroll
        for (int k = 4; k < NT; ++k) xb[k - 4] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
#pragma unroll
        for (int k = 4; k < NT; ++k) {
            float a = acc[k];
            a = fmaf(f0, xb[k - 4].x, a);
            a = fmaf(f1, xb[k - 4].y, a);
            a = fmaf(f2, xb[k - 4].z, a);
            a = fmaf(f3, xb[k - 4].w, a);
            acc[k] = a;
        }
    }
}

}  // namespace gfx906_kv_stream

__global__ void __launch_bounds__(1024, 1) gfx906_kv_resolve_kernel(
    KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap) {
    gfx906_kv_stream::resolve_body_p4_w64<false>(m, ids, steps, steps, n_q, cap);
}

__global__ void __launch_bounds__(1024, 1) gfx906_kv_prefetch_kernel(
    KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    const int32_t* __restrict__ step0, int n_q, int cap, int max_miss) {
    gfx906_kv_stream::resolve_body_p4_w64<true>(m, ids, steps, step0, n_q, cap, max_miss);
}

// Stage Q4-13 (gfx906): Guarded Wave64 BF16 indexer.q_proj GEMV for early KV prefetch.
// Fast-exits in <1.5 us with 0 weight reads when `min_pos > 0 && step0[kStepPos] < min_pos`.
// Supports any `n_in % 512 == 0` (both q4_lite 2048 and flash_next 2560), 2 Wave64s/CTA, 0 B spill.
template <int NT>
__global__ void __launch_bounds__(128, 4) gfx906_kv_pf_qproj_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, const int32_t* __restrict__ step0, int64_t min_pos) {
    const int pos0 = __builtin_amdgcn_readfirstlane(step0[kStepPos]);
    if (min_pos > 0 && (int64_t) pos0 < min_pos) return;
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int row = int(blockIdx.x);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int64_t ldx4 = ldx >> 2;
    const int n_it = n_in >> 9;
    const int l2 = l << 1;
    const gfx906_kv_stream::U32x4a4* w4 =
        reinterpret_cast<const gfx906_kv_stream::U32x4a4*>(w + (size_t) row * (size_t) n_in) + l;
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int it = w_id; it < n_it; it += 2) {
        const gfx906_kv_stream::U32x4a4 wv = __builtin_nontemporal_load(w4 + (size_t) it * 64u);
        const float4* x4_it = x4 + (it << 7);
        gfx906_kv_stream::pf_qproj_eval_half<NT>(wv[0], wv[1], x4_it, ldx4, l2, acc);
        gfx906_kv_stream::pf_qproj_eval_half<NT>(wv[2], wv[3], x4_it + 1, ldx4, l2, acc);
    }
    __shared__ float s_part[2][NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float s = gfx906_kv_stream::dpp_sum64_f32(acc[k]);
        if (l == 0) s_part[w_id][k] = s;
    }
    __syncthreads();
    if (w_id == 0 && l < NT) {
        y[(size_t) l * (size_t) ldy + row] = s_part[0][l] + s_part[1][l];
    }
}

// Stage Q4-13 (gfx906): Guarded fused RMSNorm + NeoX RoPE (+ optional T-row mean into row 0) for speculative
// indexer q_idx (head_dim == 128, n_rot == 64). 128 threads = 2 Wave64s, 0 B spill, 0 LDS WAR hazards.
template <bool DO_MEAN, bool TAB>
__global__ void __launch_bounds__(128, 4) gfx906_kv_pf_norm_rope_mean_kernel(
    float* __restrict__ q_idx, const float* __restrict__ gamma, const int32_t* __restrict__ positions,
    int n_tok, int n_heads, float eps, float theta_scale,
    float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, RopeTab rt,
    const int32_t* __restrict__ step0, int64_t min_pos) {
    const int pos0 = __builtin_amdgcn_readfirstlane(step0[kStepPos]);
    if (min_pos > 0 && (int64_t) pos0 < min_pos) return;
    __shared__ float s_wsum[2];
    __shared__ float s_rot[128];
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const float g = gamma[tid];
    const int pair = tid & 31;
    const bool hi = (tid >= 32);
    const float inv_freq = (tid < 64) ? powf(theta_scale, (float) pair) : 0.0f;

    if constexpr (DO_MEAN) {
        const int h = int(blockIdx.x);
        float acc = 0.0f;
        for (int t = 0; t < n_tok; ++t) {
            const int row = t * n_heads + h;
            const float xv = q_idx[(size_t) row * 128u + tid];
            const float wsum = gfx906_kv_stream::dpp_sum64_f32(xv * xv);
            if (l == 0) s_wsum[w] = wsum;
            __syncthreads();
            const float scale = rsqrtf((s_wsum[0] + s_wsum[1]) * (1.0f / 128.0f) + eps);
            const float y = (scale * xv) * g;
            s_rot[tid] = y;
            __syncthreads();
            float out_v = y;
            if (tid < 64) {
                const float a = s_rot[pair];
                const float b = s_rot[pair + 32];
                float c, s;
                const int mp = mrope_pos(mtab, positions[row], pair);
                if (!(TAB && rope_tab_cs(rt, mp, pair, c, s))) {
                    const float theta_extrap = (float) mp * inv_freq;
                    rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                }
                out_v = hi ? fmaf(b, c, a * s) : fmaf(a, c, -(b * s));
            }
            acc += out_v;
            if (t + 1 < n_tok) __syncthreads();
        }
        q_idx[(size_t) h * 128u + tid] = acc * (1.0f / (float) n_tok);
    } else {
        const int row = int(blockIdx.x);
        float* row_ptr = q_idx + (size_t) row * 128u;
        const float xv = row_ptr[tid];
        const float wsum = gfx906_kv_stream::dpp_sum64_f32(xv * xv);
        if (l == 0) s_wsum[w] = wsum;
        __syncthreads();
        const float scale = rsqrtf((s_wsum[0] + s_wsum[1]) * (1.0f / 128.0f) + eps);
        const float y = (scale * xv) * g;
        s_rot[tid] = y;
        __syncthreads();
        float out_v = y;
        if (tid < 64) {
            const float a = s_rot[pair];
            const float b = s_rot[pair + 32];
            float c, s;
            const int mp = mrope_pos(mtab, positions[row], pair);
            if (!(TAB && rope_tab_cs(rt, mp, pair, c, s))) {
                const float theta_extrap = (float) mp * inv_freq;
                rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
            }
            out_v = hi ? fmaf(b, c, a * s) : fmaf(a, c, -(b * s));
        }
        row_ptr[tid] = out_v;
    }
}

#endif  // STRATA_HIP_GFX906
