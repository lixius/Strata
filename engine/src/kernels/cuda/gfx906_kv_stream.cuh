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

// Block-wide exclusive prefix sum of one int per thread (1024 threads = 16 Wave64s) using Wave64 DPP.
__device__ __forceinline__ int block_scan_w64(int v, int* wave_sums, int& total) {
    const int l = int(threadIdx.x) & 63;
    const int w = int(threadIdx.x) >> 6;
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

__device__ __forceinline__ void resolve_body_p4_w64(KvStreamMap m, const int32_t* __restrict__ ids,
                                                    const int32_t* __restrict__ steps, int n_q, int cap) {
    __shared__ int s_nmiss, s_cut;
    __shared__ int s_widths[16];
    __shared__ int s_nkvs[16];
    __shared__ int wave_sums[16];
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w = tid >> 6;
    const int epoch = m.ctl[0] + 1;
    const int hand_in = m.ctl[1];
    if (tid < n_q) {
        s_widths[tid] = steps[tid * kStepCount + kStepWidth];
        s_nkvs[tid] = steps[tid * kStepCount + kStepNKv];
    }
    if (tid == 0) s_nmiss = 0;
    __syncthreads();

    // O(1) identity-intact fast path: when page_table[0..pre-1] == 0..pre-1 has never been evicted
    // (`hand_in == -1`) and every query's context `n_kv <= pre * 4`, every selected block is guaranteed
    // resident in VRAM with 0 misses and 0 global page_table/slot_stamp traffic.
    if (hand_in == -1) {
        const long long pre_cells = (m.n_slots < m.n_blocks ? m.n_slots : m.n_blocks) * 4ll;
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

    int max_w = 0;
    for (int q = 0; q < n_q; ++q) {
        const int wq = s_widths[q];
        if (wq > max_w) max_w = wq;
    }
    const int stride_v4 = (max_w + 3) >> 2;
    const int shift = (stride_v4 <= 1) ? 0 : (32 - __clz(stride_v4 - 1));
    const int p2 = 1 << shift;
    const int mask = p2 - 1;
    const int total_slots = n_q << shift;

    int lookups = 0;
    auto touch_block = [&](int b) {
        ++lookups;
        const int sl = m.page_table[b];
        if (sl >= 0) {
            if (m.slot_stamp[sl] != epoch) {
                m.slot_stamp[sl] = epoch;
                if (m.slot_ref[sl] == 0) m.slot_ref[sl] = 1;
            }
        } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
            const int miss = atomicAdd(&s_nmiss, 1);
            if (miss < int(m.n_slots)) m.miss_block[miss] = b;
            else m.page_table[b] = -1;
        }
    };

    for (int idx = tid; idx < total_slots; idx += 1024) {
        const int q = idx >> shift;
        const int v4 = idx & mask;
        const int width = s_widths[q];
        const int i0 = v4 << 2;
        if (i0 >= width) continue;
        const int32_t* qi = ids + (long long) q * cap;
        if (i0 + 4 <= width) {
            const I32x4a4 g = *reinterpret_cast<const I32x4a4*>(qi + i0);
            const int b0 = g[0] >> 2;
            const int b3 = g[3] >> 2;
            if (b0 == b3) {
                if (i0 == 0 || (qi[i0 - 1] >> 2) != b0) touch_block(b0);
            } else {
                int prev = (i0 > 0) ? (qi[i0 - 1] >> 2) : -1;
                if (b0 != prev) { touch_block(b0); prev = b0; }
                const int b1 = g[1] >> 2;
                if (b1 != prev) { touch_block(b1); prev = b1; }
                const int b2 = g[2] >> 2;
                if (b2 != prev) { touch_block(b2); prev = b2; }
                if (b3 != prev) { touch_block(b3); }
            }
        } else {
            int prev = (i0 > 0) ? (qi[i0 - 1] >> 2) : -1;
            for (int i = i0; i < width; ++i) {
                const int b = qi[i] >> 2;
                if (b != prev) { touch_block(b); prev = b; }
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

    const int need = s_nmiss;
    if (need == 0) {
        if (tid == 0) {
            m.ctl[0] = epoch;
            if (hand_in < 0) m.ctl[1] = 0;
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) total_lookups;
            c[2] += 1ull;
        }
        return;
    }

    // Ensure tid == 0 has finished reading wave_sums before block_scan_w64 overwrites it.
    __syncthreads();

    const int n = int(m.n_slots);
    const int rec = need < n ? need : n;
    int hand = hand_in < 0 ? 0 : hand_in, got = 0;
    const int step = n < 1024 ? n : 1024;
    for (int scanned = 0; got < rec && scanned < 3 * n; scanned += step) {
        const bool in = tid < step;
        const int j = in ? int(((long long) hand + tid) % n) : 0;
        const bool mine = in && m.slot_stamp[j] == epoch;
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
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }

    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) total_lookups;
        c[2] += 1ull;
    }
}

}  // namespace gfx906_kv_stream

__global__ void __launch_bounds__(1024, 1) gfx906_kv_resolve_kernel(
    KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap) {
    gfx906_kv_stream::resolve_body_p4_w64(m, ids, steps, n_q, cap);
}

#endif  // STRATA_HIP_GFX906
