// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid || fmt == kKvHybridTurbo) {   // K8V4 / K8T4: int8 K codes, their scales, q4_0 or turbo4 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) (fmt == kKvHybridTurbo ? kv_turbo4_bytes_per_head((int) s.head_dim)
                                                          : kv_q4_bytes_per_head((int) s.head_dim));
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvTurbo4) {
        const int bytes = rows * (int) kv_turbo4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

template <bool is_prefetch>
__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps,
                                             const int32_t* __restrict__ step0,
                                             int n_q, int cap, int page_size, int max_miss = 0) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    const int hand_in = m.ctl[1];
    const int n = (int) m.n_slots;
    const int half_n = n > 1 ? (n >> 1) : n;
    const int miss_limit = is_prefetch ? ((max_miss > 0 && max_miss < half_n) ? max_miss : half_n) : n;
    const int pos0_block = is_prefetch ? ((step0 != nullptr ? step0[kStepPos] : steps[kStepPos]) / page_size) : 0;
    if constexpr (is_prefetch) {
        const long long pre = m.n_slots < m.n_blocks ? m.n_slots : m.n_blocks;
        if (hand_in == -1 && (long long) pos0_block <= pre) {
            if (threadIdx.x == 0) m.ctl[2] = 0;   // preserve ctl[1] == -1 identity-premap sentinel
            return;
        }
        bool any_w = false;
        for (int q = 0; q < n_q; ++q) {
            if (steps[q * kStepCount + kStepWidth] > 0) { any_w = true; break; }
        }
        if (!any_w) {
            if (threadIdx.x == 0) m.ctl[2] = 0;   // gated off by device-side fast-exit; preserve ctl[1]
            return;
        }
    }
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch (and ref bit for exact resolve); missing blocks are claimed once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int q_block = is_prefetch ? (steps[q * kStepCount + kStepPos] / page_size) : 0;
        const int tail_block = is_prefetch ? (pos0_block < q_block ? pos0_block : q_block) : 0;
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (b < 0 || b >= (int) m.n_blocks) continue;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            if constexpr (is_prefetch) {
                if (b < 0 || b >= tail_block) continue;          // never prefetch current/incomplete tail block
            }
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                if (m.slot_stamp[sl] != epoch) {
                    m.slot_stamp[sl] = epoch;
                    if constexpr (!is_prefetch) m.slot_ref[sl] = 1;
                }
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                // #5273: guard miss_block write against overflowing miss_limit (<= m.n_slots)
                const int miss = atomicAdd(&s_nmiss, 1);
                if (miss < miss_limit) m.miss_block[miss] = b;
                else atomicExch(&m.page_table[b], -1);
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int raw_miss = s_nmiss;
    const int need = is_prefetch ? (raw_miss < miss_limit ? raw_miss : miss_limit) : raw_miss;
    if (need == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            if constexpr (!is_prefetch) {
                if (hand_in < 0) m.ctl[1] = 0;
            }
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + (is_prefetch ? 12 : 4));
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;
        }
        return;
    }
    const int rec = need < n ? need : n;
    int hand = hand_in < 0 ? 0 : hand_in, got = 0;
    const int step = n < RT ? n : RT;
    for (int scanned = 0; got < rec && scanned < 3 * n; scanned += step) {
        const bool in = threadIdx.x < step;
        const int j = in ? (int) (((long long) hand + threadIdx.x) % n) : 0;
        const bool mine = in && (m.slot_stamp[j] == epoch || (is_prefetch && m.slot_block[j] >= pos0_block));
        const bool cand = in && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = rec - got;
        if (threadIdx.x == 0) s_cut = step;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < rec ? got : rec;
    for (int k = threadIdx.x; k < rec; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow / cap: leave unmapped
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = is_prefetch ? 0 : 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if constexpr (!is_prefetch) {
            if (placed < raw_miss) m.ctl[3] += 1;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[0] += (unsigned long long) placed;
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;
        } else {
            unsigned long long* p = reinterpret_cast<unsigned long long*>(m.ctl + 12);
            p[0] += (unsigned long long) placed;
            p[1] += (unsigned long long) s_lookups;
            p[2] += 1ull;
        }
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body<false>(m, ids, steps, steps, n_q, cap, page_size);
}

__global__ void __launch_bounds__(RT) prefetch_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps,
                                                      const int32_t* __restrict__ step0, int n_q, int cap,
                                                      int page_size, int max_miss) {
    resolve_body<true>(m, ids, steps, step0, n_q, cap, page_size, max_miss);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    const uint8_t* src[kKvResolveMaxGroups][4];
    uint8_t* dst[kKvResolveMaxGroups][4];
    int len[4];
    int n_runs;
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body<false>(m, ids + (long long) first * cap, steps + (long long) first * kStepCount,
                        steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void __launch_bounds__(128) copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const int nr = cg.n_runs;
    const uint8_t* const s0p = cg.src[g][0]; uint8_t* const d0p = cg.dst[g][0]; const int l0 = cg.len[0];
    const uint8_t* const s1p = cg.src[g][1]; uint8_t* const d1p = cg.dst[g][1]; const int l1 = cg.len[1];
    const uint8_t* const s2p = cg.src[g][2]; uint8_t* const d2p = cg.dst[g][2]; const int l2 = cg.len[2];
    const uint8_t* const s3p = cg.src[g][3]; uint8_t* const d3p = cg.dst[g][3]; const int l3 = cg.len[3];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        if (nr == 2 && l0 == l1) {
            const int n4 = l0 / 16;
            const uint4* s0 = reinterpret_cast<const uint4*>(s0p + b * l0);
            const uint4* s1 = reinterpret_cast<const uint4*>(s1p + b * l1);
            uint4* d0 = reinterpret_cast<uint4*>(d0p + sl * l0);
            uint4* d1 = reinterpret_cast<uint4*>(d1p + sl * l1);
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const uint4 v0 = s0[i], v1 = s1[i];
                d0[i] = v0;
                d1[i] = v1;
            }
        } else {
            if (nr > 0) {
                const uint4* s = reinterpret_cast<const uint4*>(s0p + b * l0);
                uint4* d = reinterpret_cast<uint4*>(d0p + sl * l0);
                for (int i = threadIdx.x; i < l0 / 16; i += blockDim.x) d[i] = s[i];
            }
            if (nr > 1) {
                const uint4* s = reinterpret_cast<const uint4*>(s1p + b * l1);
                uint4* d = reinterpret_cast<uint4*>(d1p + sl * l1);
                for (int i = threadIdx.x; i < l1 / 16; i += blockDim.x) d[i] = s[i];
            }
            if (nr > 2) {
                const uint4* s = reinterpret_cast<const uint4*>(s2p + b * l2);
                uint4* d = reinterpret_cast<uint4*>(d2p + sl * l2);
                for (int i = threadIdx.x; i < l2 / 16; i += blockDim.x) d[i] = s[i];
            }
            if (nr > 3) {
                const uint4* s = reinterpret_cast<const uint4*>(s3p + b * l3);
                uint4* d = reinterpret_cast<uint4*>(d3p + sl * l3);
                for (int i = threadIdx.x; i < l3 / 16; i += blockDim.x) d[i] = s[i];
            }
        }
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        if (r.n == 2 && r.len[0] == r.len[1]) {
            const int n4 = (int) (r.len[0] / 16);
            const uint4* s0 = reinterpret_cast<const uint4*>(r.src[0] + b * r.len[0]);
            const uint4* s1 = reinterpret_cast<const uint4*>(r.src[1] + b * r.len[1]);
            uint4* d0 = reinterpret_cast<uint4*>(r.dst[0] + sl * r.len[0]);
            uint4* d1 = reinterpret_cast<uint4*>(r.dst[1] + sl * r.len[1]);
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const uint4 v0 = s0[i], v1 = s1[i];
                d0[i] = v0;
                d1[i] = v1;
            }
        } else {
            for (int a = 0; a < r.n; ++a) {
                const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
                uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
                for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
            }
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void reset_identity_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    const long long pre = m.n_slots < m.n_blocks ? m.n_slots : m.n_blocks;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = (i < pre) ? (int32_t) i : -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = (i < pre) ? (int32_t) i : -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = (i0 == 1) ? -1 : 0;
}

#if defined(STRATA_HIP_GFX906)
#include "gfx906_kv_stream.cuh"

__global__ void __launch_bounds__(1024, 1) gfx906_kv_resolve_groups_kernel(
    KvResolveMapGroups mg, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    gfx906_kv_stream::resolve_body_p4_w64<false>(
        m, ids + (long long) first * cap, steps + (long long) first * kStepCount,
        steps + (long long) first * kStepCount, n_q, cap);
}
#endif

// Guarded early-prefetch prep: when `min_pos > 0 && step0[kStepPos] < min_pos`, writes sentinel
// `pf_steps_out[r] = {0, 0, -1, 0}` and returns without copying `src`; otherwise copies `src -> dst`
// and clamps `pf_steps_out` to blocks completed before this window (`b < pos0 / page_size`).
__global__ void __launch_bounds__(256) kv_pf_prep_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int64_t n_floats,
    const int32_t* __restrict__ steps_in, const int32_t* __restrict__ step0,
    int32_t* __restrict__ pf_steps_out, int n_score_rows,
    int64_t min_pos, int page_size, int cap) {
    const int pos0 = step0[kStepPos];
    const bool skip = (pos0 < page_size) || (min_pos > 0 && (int64_t) pos0 < min_pos);
    if (blockIdx.x == 0 && (int) threadIdx.x < n_score_rows) {
        const int r = (int) threadIdx.x;
        int32_t* dst_st = pf_steps_out + r * kStepCount;
        if (skip) {
            dst_st[kStepPos]   = 0;
            dst_st[kStepNKv]   = 0;
            dst_st[kStepNBid]  = -1;
            dst_st[kStepWidth] = 0;
        } else {
            const int pos0_blk = pos0 / page_size;
            const int n_kv_done = pos0_blk * page_size;
            const int w_done = n_kv_done < cap ? n_kv_done : cap;
            dst_st[kStepPos]   = steps_in[r * kStepCount + kStepPos];
            dst_st[kStepNKv]   = n_kv_done;
            dst_st[kStepNBid]  = pos0_blk;
            dst_st[kStepWidth] = w_done;
        }
    }
    if (skip || src == nullptr || dst == nullptr) return;
    const int64_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    const int64_t idx0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = idx0; i < n4; i += stride) d4[i] = s4[i];
    const int64_t tail = (n4 << 2) + idx0;
    if (tail < n_floats) dst[tail] = src[tail];
}

__global__ void __launch_bounds__(256) kv_pf_mean_rows_kernel(
    float* __restrict__ data, int n_tok, int row_floats,
    const int32_t* __restrict__ step0, int64_t min_pos) {
    if (min_pos > 0 && (int64_t) step0[kStepPos] < min_pos) return;
    const int idx = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (idx >= row_floats) return;
    float sum = 0.0f;
    for (int t = 0; t < n_tok; ++t) sum += data[(size_t) t * (size_t) row_floats + idx];
    data[idx] = sum * (1.0f / (float) n_tok);
}

#if !defined(STRATA_HIP_GFX906)
template <bool DO_MEAN, bool TAB>
__global__ void __launch_bounds__(128) kv_pf_norm_rope_mean_kernel(
    float* __restrict__ q_idx, const float* __restrict__ gamma, const int32_t* __restrict__ positions,
    int n_tok, int n_heads, float eps, float theta_scale,
    float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, RopeTab rt,
    const int32_t* __restrict__ step0, int64_t min_pos) {
    if (min_pos > 0 && (int64_t) step0[kStepPos] < min_pos) return;
    __shared__ float s_wsum[4];
    __shared__ float s_rot[128];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float g = gamma[tid];
    const int pair = tid & 31;
    const bool hi = (tid >= 32);
    const float inv_freq = (tid < 64) ? powf(theta_scale, (float) pair) : 0.0f;

    auto run_row = [&](int row) -> float {
        const float xv = q_idx[(size_t) row * 128u + tid];
        float v = xv * xv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_wsum[warp] = v;
        __syncthreads();
        const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float scale = rsqrtf(ss * (1.0f / 128.0f) + eps);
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
            out_v = hi ? fmaf(a, s, b * c) : fmaf(a, c, -(b * s));
        }
        return out_v;
    };

    if constexpr (DO_MEAN) {
        const int h = (int) blockIdx.x;
        float acc = 0.0f;
        for (int t = 0; t < n_tok; ++t) {
            acc += run_row(t * n_heads + h);
            if (t + 1 < n_tok) __syncthreads();
        }
        q_idx[(size_t) h * 128u + tid] = acc * (1.0f / (float) n_tok);
    } else {
        const int row = (int) blockIdx.x;
        const float out_v = run_row(row);
        q_idx[(size_t) row * 128u + tid] = out_v;
    }
}
#endif

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid || fmt == kKvHybridTurbo)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * (fmt == kKvHybridTurbo ? kv_turbo4_bytes_per_head((int) s.head_dim)
                                             : kv_q4_bytes_per_head((int) s.head_dim));
    if (fmt == kKvTurbo4) return rows * kv_turbo4_bytes_per_head((int) s.head_dim) * 2;
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_reset_identity(const KvStreamMap& m, void* stream) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KV_IDENTITY_PREMAP");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    if (!on) {
        kv_stream_reset(m, stream);
        return;
    }
    reset_identity_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset identity");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < 1) {
        std::fprintf(stderr, "kv_stream: %lld slots must be >= 1\n", (long long) m.n_slots);
        std::exit(1);
    }
#if defined(STRATA_HIP_GFX906)
    const bool fast = gfx906_kv_stream::resolve_fast_enabled() && s.page_size == 4 && n_q <= 16;
    if (fast) {
        gfx906_kv_resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap);
        check("resolve");
        copy_kernel<<<60, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
        check("copy");
        return;
    }
#endif
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
#if defined(STRATA_HIP_GFX906)
    copy_kernel<<<120, 256, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
#else
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
#endif
    check("copy");
}

void kv_stream_prefetch(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                        const int32_t* ids, const int32_t* steps, const int32_t* step0, int64_t n_q, int64_t cap,
                        int64_t max_miss, const QsaShapes& s, void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    if (m.n_slots < 1) {
        std::fprintf(stderr, "kv_stream: %lld slots must be >= 1\n", (long long) m.n_slots);
        std::exit(1);
    }
    static const unsigned pf_copy_blocks = [] {
        const char* v = std::getenv("STRATA_KV_PF_COPY_BLOCKS");
        int n = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 24;
        if (n < 1) n = 1;
        if (n > 60) n = 60;
        return (unsigned) n;
    }();
    const cudaStream_t cs = (cudaStream_t) stream;
#if defined(STRATA_HIP_GFX906)
    const bool fast = gfx906_kv_stream::resolve_fast_enabled() && s.page_size == 4 && n_q <= 16;
    if (fast) {
        gfx906_kv_prefetch_kernel<<<1, RT, 0, cs>>>(m, ids, steps, step0, (int) n_q, (int) cap, (int) max_miss);
        check("prefetch");
        copy_kernel<<<pf_copy_blocks, 128, 0, cs>>>(m, runs_of(slots, host, fmt, s));
        check("prefetch copy");
        return;
    }
#endif
    prefetch_kernel<<<1, RT, 0, cs>>>(m, ids, steps, step0, (int) n_q, (int) cap, (int) s.page_size, (int) max_miss);
    check("prefetch");
    copy_kernel<<<pf_copy_blocks, 128, 0, cs>>>(m, runs_of(slots, host, fmt, s));
    check("prefetch copy");
}

void kv_stream_pf_prep(const float* src, float* dst, int64_t n_floats, const int32_t* steps_in,
                       const int32_t* step0, int32_t* pf_steps_out, int n_score_rows, int64_t min_pos,
                       int page_size, int64_t cap, void* stream) {
    if (n_score_rows <= 0 || step0 == nullptr || pf_steps_out == nullptr) return;
    const int64_t n4 = n_floats > 0 ? ((n_floats + 3) >> 2) : 1;
    unsigned grid = (unsigned) ((n4 + 255) / 256);
    if (grid < 1u) grid = 1u;
    if (grid > 32u) grid = 32u;
    kv_pf_prep_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        src, dst, n_floats, steps_in, step0, pf_steps_out, n_score_rows, min_pos, page_size, (int) cap);
    check("pf prep");
}

bool kv_stream_pf_qproj(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                        int64_t n_out, int n_tok, const int32_t* step0, int64_t min_pos, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (!x || !w || !y || !step0 || n_tok < 1 || n_out < 1 || n_in < 512 || (n_in % 512) != 0 ||
        (ldx & 3) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0)
        return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    const unsigned grid = (unsigned) n_out;
    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int chunk = (n_tok - t0) < 8 ? (n_tok - t0) : 8;
        const float* x_c = x + (size_t) t0 * (size_t) ldx;
        float* y_c = y + (size_t) t0 * (size_t) ldy;
        switch (chunk) {
            case 1: gfx906_kv_pf_qproj_kernel<1><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 2: gfx906_kv_pf_qproj_kernel<2><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 3: gfx906_kv_pf_qproj_kernel<3><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 4: gfx906_kv_pf_qproj_kernel<4><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 5: gfx906_kv_pf_qproj_kernel<5><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 6: gfx906_kv_pf_qproj_kernel<6><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            case 7: gfx906_kv_pf_qproj_kernel<7><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
            default: gfx906_kv_pf_qproj_kernel<8><<<grid, 128, 0, cs>>>(x_c, ldx, w, y_c, ldy, (int) n_in, step0, min_pos); break;
        }
    }
    check("pf qproj");
    return true;
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out;
    (void) n_tok; (void) step0; (void) min_pos; (void) stream;
    return false;
#endif
}

bool kv_stream_pf_norm_rope_mean(float* q_idx, const float* gamma, const int32_t* positions, int n_tok, int n_heads,
                                 int head_dim, int n_rot, float eps, const RopeScaling& scaling,
                                 const int32_t* step0, int64_t min_pos, bool do_mean, void* stream) {
    if (!q_idx || !gamma || !positions || !step0 || n_tok < 1 || n_heads < 1 || head_dim != 128 || n_rot != 64 ||
        rope_scaling_invalid(scaling) != nullptr)
        return false;
    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / (float) n_rot);
    const RopeKernelArgs k = scaling.kernel_args(n_rot);
    const RopeTab rt = rope_table_for(scaling);
    const int32_t* mtab = mrope_table();
    const cudaStream_t cs = (cudaStream_t) stream;
    const unsigned grid = (unsigned) (do_mean ? n_heads : (n_tok * n_heads));
#if defined(STRATA_HIP_GFX906)
    if (do_mean) {
        if (rt.cos != nullptr)
            gfx906_kv_pf_norm_rope_mean_kernel<true, true><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
        else
            gfx906_kv_pf_norm_rope_mean_kernel<true, false><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
    } else {
        if (rt.cos != nullptr)
            gfx906_kv_pf_norm_rope_mean_kernel<false, true><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
        else
            gfx906_kv_pf_norm_rope_mean_kernel<false, false><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
    }
#else
    if (do_mean) {
        if (rt.cos != nullptr)
            kv_pf_norm_rope_mean_kernel<true, true><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
        else
            kv_pf_norm_rope_mean_kernel<true, false><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
    } else {
        if (rt.cos != nullptr)
            kv_pf_norm_rope_mean_kernel<false, true><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
        else
            kv_pf_norm_rope_mean_kernel<false, false><<<grid, 128, 0, cs>>>(
                q_idx, gamma, positions, n_tok, n_heads, eps, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, step0, min_pos);
    }
#endif
    check("pf norm rope mean");
    return true;
}

void kv_stream_pf_mean_rows(float* data, int n_tok, int row_floats, const int32_t* step0, int64_t min_pos,
                            void* stream) {
    if (!data || !step0 || n_tok <= 1 || row_floats <= 0) return;
    const unsigned grid = (unsigned) ((row_floats + 255) / 256);
    kv_pf_mean_rows_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(data, n_tok, row_floats, step0, min_pos);
    check("pf mean rows");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < 1 || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        const Runs r = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
        if (i == 0) {
            cg.n_runs = r.n;
            for (int a = 0; a < 4; ++a) cg.len[a] = r.len[a];
        } else if (r.n != cg.n_runs) {
            std::fprintf(stderr, "kv_stream_resolve_groups: mixed KV formats across groups\n");
            std::exit(1);
        }
        for (int a = 0; a < 4; ++a) {
            cg.src[i][a] = r.src[a];
            cg.dst[i][a] = r.dst[a];
        }
    }
    const cudaStream_t cs = (cudaStream_t) stream;
#if defined(STRATA_HIP_GFX906)
    bool fast_g = gfx906_kv_stream::resolve_fast_enabled() && s.page_size == 4;
    for (int i = 0; i < g.ng && fast_g; ++i)
        if (g.ntok[i] > 16) fast_g = false;
    if (fast_g) {
        gfx906_kv_resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap);
        check("resolve groups");
    } else {
        resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
        check("resolve groups");
    }
#else
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
#endif
#if defined(STRATA_HIP_GFX906)
    const unsigned copy_x = g.ng <= 1 ? 60u : (g.ng == 2 ? 32u : 24u);
#else
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
#endif
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    const unsigned long long* p = reinterpret_cast<const unsigned long long*>(c + 12);
    r.pf_misses = p[0];
    r.pf_lookups = p[1];
    r.pf_calls = p[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
