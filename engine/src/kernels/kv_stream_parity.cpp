// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
    return bad == 0;
}

// [Q4-13 P1: Early KV Prefetch]
// Parity & invariant suite for `kv_stream_prefetch` + Stage Q4-10 identity-premap (`ctl[1] == -1`) across all formats:
//   - <= kv-resident (pos0 < n_slots * page_size): preserves ctl[1] == -1, 0 pf_calls, 0 pf_misses, identity map intact;
//   - exact boundary (pos0 == n_slots * page_size) & crossing past pre while ctl[1] == -1: clean transition to ctl[1] >= 0;
//   - speculative prefetch: slot_ref == 0 on prefetched slots, never prefetches tail blocks (b >= pos0_block),
//     never evicts resident tail blocks (slot_block >= pos0_block), respects max_miss, never sets overflow;
//   - sentinel pf_step {0, 0, -1, 0} fast-exit: ctl[2] == 0, pf_calls unchanged;
//   - bitwise-identical decode attention vs fully resident pool after prefetch + demand resolve.
bool run_prefetch_parity(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 12000, n_blocks = (N + 3) / 4, n_slots = 2000;   // pre = 2000 blocks = 8000 cells
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 4;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t max_miss = 256;
    std::mt19937 rng(101 + 13 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "pf ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset_identity(m, nullptr);
    ck(cudaDeviceSynchronize(), "pf reset_identity");
    int32_t ctl_init[k::kKvCtlInts] = {};
    ck(cudaMemcpy(ctl_init, m.ctl, sizeof(ctl_init), cudaMemcpyDeviceToHost), "pf ctl_init");
    const bool id_premap = (ctl_init[1] == -1);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* pf_steps = dalloc<int32_t>(2 * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    int32_t* pf_ids = dalloc<int32_t>(2 * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);

    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt_pre(n_blocks), pt(n_blocks), sb(n_slots), sref(n_slots), mb(n_slots), ms(n_slots);
    int32_t ctl[k::kKvCtlInts] = {};

    int bad = 0, pf_checks = 0;
    auto check_map = [&](const char* tag) {
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pf pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "pf sb");
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 8) std::fprintf(stderr, "  %s (%s): map broken at block %lld (pt=%d)\n", name, tag, (long long) bk, pt[bk]);
                return;
            }
        }
        for (int64_t sl = 0; sl < n_slots; ++sl) {
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) {
                if (bad++ < 8) std::fprintf(stderr, "  %s (%s): slot %lld -> block %d not in table\n", name, tag, (long long) sl, sb[sl]);
                return;
            }
        }
    };

    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 19 == 0) ? 20.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "pf k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "pf v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "pf step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);

        const bool is_pre_chk = (pos == 1000 || pos == 7999 || pos == 8000);
        const bool is_post_chk = (pos == 8004) || (pos >= 8012 && (pos % 131 == 0 || pos == N - 1));
        if (!is_pre_chk && !is_post_chk) continue;

        const int64_t pos0_blk = pos / 4;
        if (is_pre_chk) {
            // Identity-premap regime: pos0_blk <= n_slots (includes exact boundary pos == 8000 -> pos0_blk == 2000).
            const int64_t pf_nkv = pos0_blk * 4;
            const int64_t pf_w = std::min<int64_t>(pf_nkv, cap);
            const std::vector<int32_t> psel = selection(pf_nkv, pf_w, rng);
            std::vector<int32_t> hpids((size_t) cap, 0);
            std::copy(psel.begin(), psel.end(), hpids.begin());
            const int32_t pst[4] = {(int32_t) pos, (int32_t) pf_nkv, (int32_t) pos0_blk, (int32_t) pf_w};
            ck(cudaMemcpy(pf_ids, hpids.data(), hpids.size() * 4, cudaMemcpyHostToDevice), "pf_ids pre");
            ck(cudaMemcpy(pf_steps, pst, sizeof(pst), cudaMemcpyHostToDevice), "pf_steps pre");
            k::kv_stream_prefetch(m, slots.attn(m.page_table), host.p, fmt, pf_ids, pf_steps, step, 1, cap, max_miss, s, nullptr);
            ck(cudaDeviceSynchronize(), "pf pre sync");
            ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "pf pre ctl");
            const k::KvStreamCounters c = k::kv_stream_counters(m);
            if (id_premap && (ctl[1] != -1 || ctl[2] != 0 || c.pf_calls != 0 || c.pf_misses != 0 || c.overflow)) {
                if (bad++ < 8)
                    std::fprintf(stderr, "  %s pre-check pos %lld: expected identity fast-exit (ctl1=%d ctl2=%d pf_calls=%llu)\n",
                                 name, (long long) pos, ctl[1], ctl[2], (unsigned long long) c.pf_calls);
            }
            check_map("pre");
            if (pos < 8000) {
                // Verify resolve + attention bitwise parity while identity-mapped (keep pos == 8000 untouched so pos == 8004
                // tests the direct ctl[1] == -1 -> >= 0 transition inside kv_stream_prefetch!).
                const int64_t n_kv = pos + 1, width = std::min<int64_t>(n_kv, cap);
                const std::vector<int32_t> sel = selection(n_kv, width, rng);
                std::vector<int32_t> hids((size_t) cap, 0);
                std::copy(sel.begin(), sel.end(), hids.begin());
                const int32_t r_st[4] = {(int32_t) pos, (int32_t) n_kv, (int32_t) (n_kv / 4), (int32_t) width};
                for (auto& x : hq) x = nd(rng);
                ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "pf pre ids");
                ck(cudaMemcpy(steps, r_st, sizeof(r_st), cudaMemcpyHostToDevice), "pf pre steps");
                ck(cudaMemcpy(q, hq.data(), (size_t) NH * D * 4, cudaMemcpyHostToDevice), "pf pre q");
                k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
                k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, 1, cap, s, nullptr);
                k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, 1, nullptr);
                ck(cudaDeviceSynchronize(), "pf pre attn");
                ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "pf pre a");
                ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "pf pre b");
                if (std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) != 0) {
                    if (bad++ < 8) std::fprintf(stderr, "  %s pre-check pos %lld: attention differs\n", name, (long long) pos);
                }
            }
            continue;
        }

        // Eviction regime (pos >= 8004, pos0_blk > n_slots). At pos == 8004, ctl[1] is still -1 when id_premap is true!
        const int n_q = (pos == 8004) ? 1 : (1 + (int) (rng() % NQ));
        const int64_t win_pos0 = std::max<int64_t>(0, pos - (n_q - 1));
        const int64_t win_pos0_blk = win_pos0 / 4;
        const int32_t win_st0[4] = {(int32_t) win_pos0, (int32_t) (win_pos0 + 1), (int32_t) ((win_pos0 + 1) / 4), 0};
        ck(cudaMemcpy(step, win_st0, sizeof(win_st0), cudaMemcpyHostToDevice), "pf win_st0");

        // Snapshot residency before prefetch to check resident tail-block protection.
        ck(cudaMemcpy(pt_pre.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pf pt_pre");
        std::vector<int64_t> resident_tails;
        for (int64_t bk = win_pos0_blk; bk < n_blocks; ++bk)
            if (pt_pre[bk] >= 0) resident_tails.push_back(bk);

        // Build speculative selection that deliberately includes cells from [win_pos0_blk*4, pos] (must be skipped!).
        // At pos == 8004, guarantee block 2000 (first unmapped block < win_pos0_blk=2001) is selected so we always
        // exercise the ctl[1] == -1 -> >= 0 transition inside kv_stream_prefetch.
        const int n_pf = (pos == 8004) ? 1 : (1 + (int) (rng() % 2));
        std::vector<int32_t> hpids((size_t) n_pf * cap, 0), hpst((size_t) n_pf * 4, 0);
        std::vector<int32_t> pf_row0_sel;
        for (int r = 0; r < n_pf; ++r) {
            const int64_t p = win_pos0 + r, n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            std::vector<int32_t> psel;
            if (pos == 8004) {
                // Recent cells [n_kv - width, n_kv) include block 2000 (cells 8000..8003) and tail cell 8004.
                psel.resize((size_t) width);
                for (int64_t i = 0; i < width; ++i) psel[(size_t) i] = (int32_t) (n_kv - width + i);
            } else {
                psel = selection(n_kv, width, rng);
            }
            if (r == 0) pf_row0_sel = psel;
            std::copy(psel.begin(), psel.end(), hpids.begin() + (size_t) r * cap);
            hpst[r * 4 + 0] = (int32_t) p; hpst[r * 4 + 1] = (int32_t) n_kv;
            hpst[r * 4 + 2] = (int32_t) (n_kv / 4); hpst[r * 4 + 3] = (int32_t) width;
        }
        ck(cudaMemcpy(pf_ids, hpids.data(), hpids.size() * 4, cudaMemcpyHostToDevice), "pf ids");
        ck(cudaMemcpy(pf_steps, hpst.data(), hpst.size() * 4, cudaMemcpyHostToDevice), "pf steps");
        k::kv_stream_prefetch(m, slots.attn(m.page_table), host.p, fmt, pf_ids, pf_steps, step, n_pf, cap, max_miss, s, nullptr);
        ck(cudaDeviceSynchronize(), "pf post sync");
        ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "pf post ctl");
        ck(cudaMemcpy(sref.data(), m.slot_ref, n_slots * 4, cudaMemcpyDeviceToHost), "pf sref");
        ck(cudaMemcpy(mb.data(), m.miss_block, n_slots * 4, cudaMemcpyDeviceToHost), "pf mb");
        ck(cudaMemcpy(ms.data(), m.miss_slot, n_slots * 4, cudaMemcpyDeviceToHost), "pf ms");
        check_map("post-pf");

        const int placed = ctl[2];
        if ((placed > 0 && ctl[1] < 0) || placed < 0 || placed > max_miss || ctl[3] != 0 ||
            (pos == 8004 && (placed < 1 || ctl[1] < 0))) {
            if (bad++ < 8)
                std::fprintf(stderr, "  %s pos %lld: bad prefetch ctl (hand=%d placed=%d ovf=%d)\n",
                             name, (long long) pos, ctl[1], placed, ctl[3]);
        }
        for (int j = 0; j < placed; ++j) {
            if (mb[j] < 0 || mb[j] >= win_pos0_blk) {
                if (bad++ < 8)
                    std::fprintf(stderr, "  %s pos %lld: prefetched tail/invalid block %d >= pos0_blk %lld\n",
                                 name, (long long) pos, mb[j], (long long) win_pos0_blk);
                break;
            }
            if (ms[j] < 0 || ms[j] >= n_slots || sref[ms[j]] != 0) {
                if (bad++ < 8)
                    std::fprintf(stderr, "  %s pos %lld: prefetched slot %d has slot_ref=%d (expected 0)\n",
                                 name, (long long) pos, ms[j], (ms[j] >= 0 && ms[j] < n_slots) ? sref[ms[j]] : -99);
                break;
            }
        }
        for (int64_t tbk : resident_tails) {
            if (pt[tbk] < 0) {
                if (bad++ < 8)
                    std::fprintf(stderr, "  %s pos %lld: prefetch evicted active tail block %lld\n",
                                 name, (long long) pos, (long long) tbk);
                break;
            }
        }

        // Check sentinel pf_steps = {0, 0, -1, 0} fast-exit inside kv_stream_prefetch.
        const k::KvStreamCounters c_before = k::kv_stream_counters(m);
        const int32_t sent[4] = {0, 0, -1, 0};
        ck(cudaMemcpy(pf_steps, sent, sizeof(sent), cudaMemcpyHostToDevice), "pf sentinel");
        k::kv_stream_prefetch(m, slots.attn(m.page_table), host.p, fmt, pf_ids, pf_steps, step, 1, cap, max_miss, s, nullptr);
        ck(cudaDeviceSynchronize(), "pf sent sync");
        ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "pf sent ctl");
        const k::KvStreamCounters c_after = k::kv_stream_counters(m);
        if (ctl[2] != 0 || c_after.pf_calls != c_before.pf_calls || c_after.overflow) {
            if (bad++ < 8)
                std::fprintf(stderr, "  %s pos %lld: sentinel fast-exit failed (ctl2=%d calls %llu->%llu)\n",
                             name, (long long) pos, ctl[2], (unsigned long long) c_before.pf_calls,
                             (unsigned long long) c_after.pf_calls);
        }

        // Demand resolve + bitwise attention parity on a batch overlapping ~50% with prefetched blocks.
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = win_pos0 + t, n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            std::vector<int32_t> sel = (t == 0 && (int64_t) pf_row0_sel.size() == width) ? pf_row0_sel : selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv;
            hst[t * 4 + 2] = (int32_t) (n_kv / 4); hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "pf r ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "pf r steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "pf r q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "pf r attn");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "pf r a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "pf r b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 8) std::fprintf(stderr, "  %s pos %lld n_q %d: post-prefetch attention differs\n", name, (long long) pos, n_q);
        }
        check_map("post-resolve");
        ++pf_checks;
    }

    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s prefetch: %d steps, pf %llu/%llu misses (%llu calls), demand %llu/%llu misses, ovf %d, %d failures\n",
                name, pf_checks, (unsigned long long) c.pf_misses, (unsigned long long) c.pf_lookups,
                (unsigned long long) c.pf_calls, (unsigned long long) c.misses, (unsigned long long) c.lookups,
                (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.pf_calls == 0 || c.pf_misses == 0 || c.pf_lookups == 0) ++bad;
    return bad == 0;
}

// Parity & device-side fast-exit checks for early-prefetch helper kernels:
//   kv_stream_pf_prep, kv_stream_pf_qproj (2048 & 2560, T=1/5/8/12), kv_stream_pf_norm_rope_mean (do_mean=false/true),
//   kv_stream_pf_mean_rows, and sentinel {0, 0, -1, 0} fast-exit through qsa_block_scores + qsa_block_topk.
bool run_early_pf_kernels_parity() {
    int bad = 0;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    const k::QsaShapes s = k::qsa_real_shapes();
    const int IQ = (int) s.idx_n_head, ID = (int) s.idx_dim, N_ROT = (int) s.n_rot;
    const int n_out = IQ * ID;   // 512
    const float eps = 1e-6f;
    const k::RopeScaling scaling{};
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t min_pos = 1000;

    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        return (uint16_t) (bits >> 16);
    };
    auto bf16_to_f32 = [](uint16_t u) -> float {
        const uint32_t bits = (uint32_t) u << 16;
        float f = 0.f;
        std::memcpy(&f, &bits, 4);
        return f;
    };

    const int n_ins[2] = {2048, 2560};   // q4_lite & flash_next
    const int n_toks[4] = {1, 5, 8, 12};

    for (int n_in : n_ins) {
        std::vector<uint16_t> hw((size_t) n_out * n_in);
        for (auto& u : hw) u = f32_to_bf16(nd(rng) * 0.25f);
        uint16_t* dw = dalloc<uint16_t>(hw.size());
        ck(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "pfk w");

        std::vector<float> hgamma(ID);
        for (auto& g : hgamma) g = 0.5f + 0.5f * nd(rng);
        float* dgamma = dalloc<float>(ID);
        ck(cudaMemcpy(dgamma, hgamma.data(), hgamma.size() * 4, cudaMemcpyHostToDevice), "pfk gamma");

        for (int n_tok : n_toks) {
            const int64_t n_floats = (int64_t) n_tok * n_in;
            std::vector<float> hx(n_floats);
            for (auto& v : hx) v = nd(rng);
            float* dsrc = dalloc<float>(n_floats);
            float* ddst = dalloc<float>(n_floats);
            float* dq = dalloc<float>((size_t) n_tok * n_out);
            int32_t* dsteps_in = dalloc<int32_t>(n_tok * k::kStepCount);
            int32_t* dpf_steps = dalloc<int32_t>(n_tok * k::kStepCount);
            int32_t* dpos = dalloc<int32_t>(n_tok * IQ);
            ck(cudaMemcpy(dsrc, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "pfk src");

            // 1. Fast-exit check: pos0 = 500 < min_pos = 1000 -> sentinel {0, 0, -1, 0}, canaries untouched.
            {
                std::vector<int32_t> hst(n_tok * 4, 0), hpos(n_tok * IQ, 0);
                for (int t = 0; t < n_tok; ++t) {
                    const int p = 500 + t;
                    hst[t * 4 + 0] = p; hst[t * 4 + 1] = p + 1; hst[t * 4 + 2] = (p + 1) / 4; hst[t * 4 + 3] = p + 1;
                    for (int h = 0; h < IQ; ++h) hpos[t * IQ + h] = p;
                }
                const float canary = 1234.5f;
                std::vector<float> hcan_dst(n_floats, canary), hcan_q((size_t) n_tok * n_out, canary);
                ck(cudaMemcpy(dsteps_in, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "pfk skip st");
                ck(cudaMemcpy(dpos, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice), "pfk skip pos");
                ck(cudaMemcpy(ddst, hcan_dst.data(), hcan_dst.size() * 4, cudaMemcpyHostToDevice), "pfk skip dst");
                ck(cudaMemcpy(dq, hcan_q.data(), hcan_q.size() * 4, cudaMemcpyHostToDevice), "pfk skip q");

                k::kv_stream_pf_prep(dsrc, ddst, n_floats, dsteps_in, dsteps_in, dpf_steps, n_tok, min_pos, 4, cap, nullptr);
                const bool qp_ok = k::kv_stream_pf_qproj(ddst, n_in, dw, dq, n_out, n_in, n_out, n_tok, dsteps_in, min_pos, nullptr);
                const bool nr0_ok = k::kv_stream_pf_norm_rope_mean(dq, dgamma, dpos, n_tok, IQ, ID, N_ROT, eps, scaling, dsteps_in, min_pos, false, nullptr);
                const bool nr1_ok = k::kv_stream_pf_norm_rope_mean(dq, dgamma, dpos, n_tok, IQ, ID, N_ROT, eps, scaling, dsteps_in, min_pos, true, nullptr);
                k::kv_stream_pf_mean_rows(dq, n_tok, n_out, dsteps_in, min_pos, nullptr);
                ck(cudaDeviceSynchronize(), "pfk skip sync");

                std::vector<int32_t> hpf_st(n_tok * 4, 99);
                std::vector<float> hgot_dst(n_floats), hgot_q((size_t) n_tok * n_out);
                ck(cudaMemcpy(hpf_st.data(), dpf_steps, hpf_st.size() * 4, cudaMemcpyDeviceToHost), "pfk skip st out");
                ck(cudaMemcpy(hgot_dst.data(), ddst, hgot_dst.size() * 4, cudaMemcpyDeviceToHost), "pfk skip dst out");
                ck(cudaMemcpy(hgot_q.data(), dq, hgot_q.size() * 4, cudaMemcpyDeviceToHost), "pfk skip q out");
                for (int t = 0; t < n_tok; ++t) {
                    if (hpf_st[t * 4 + 0] != 0 || hpf_st[t * 4 + 1] != 0 || hpf_st[t * 4 + 2] != -1 || hpf_st[t * 4 + 3] != 0) {
                        if (bad++ < 8) std::fprintf(stderr, "  pf_prep skip bad sentinel n_in=%d T=%d t=%d\n", n_in, n_tok, t);
                    }
                }
                if (hgot_dst[0] != canary || hgot_dst.back() != canary) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_prep skip overwrote dst n_in=%d T=%d\n", n_in, n_tok);
                }
                if ((qp_ok || nr0_ok || nr1_ok) && (hgot_q[0] != canary || hgot_q.back() != canary)) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf skip overwrote q_idx n_in=%d T=%d\n", n_in, n_tok);
                }

                // Sentinel {0, 0, -1, 0} fast-exit through qsa_block_scores + qsa_block_topk (0 writes to scores/sel).
                if (n_in == 2048 && (n_tok == 1 || n_tok == 8)) {
                    const int64_t mb_test = 64;
                    float* dpooled = dalloc<float>((size_t) mb_test * ID);
                    float* ddead = dalloc<float>(ID);
                    float* dscores = dalloc<float>((size_t) n_tok * mb_test);
                    int32_t* dsel = dalloc<int32_t>((size_t) n_tok * cap);
                    std::vector<float> hsc_can((size_t) n_tok * mb_test, -77.5f), hsc_got((size_t) n_tok * mb_test);
                    std::vector<int32_t> hsel_can((size_t) n_tok * cap, -99), hsel_got((size_t) n_tok * cap);
                    ck(cudaMemcpy(dscores, hsc_can.data(), hsc_can.size() * 4, cudaMemcpyHostToDevice), "pfk sc can");
                    ck(cudaMemcpy(dsel, hsel_can.data(), hsel_can.size() * 4, cudaMemcpyHostToDevice), "pfk sel can");
                    k::qsa_block_scores(dpooled, ddead, dq, dpf_steps, n_tok, mb_test, s, dscores, nullptr);
                    k::qsa_block_topk(dscores, dpf_steps, n_tok, mb_test, cap, s, dsel, nullptr);
                    ck(cudaDeviceSynchronize(), "pfk sent select");
                    ck(cudaMemcpy(hsc_got.data(), dscores, hsc_got.size() * 4, cudaMemcpyDeviceToHost), "pfk sc got");
                    ck(cudaMemcpy(hsel_got.data(), dsel, hsel_got.size() * 4, cudaMemcpyDeviceToHost), "pfk sel got");
                    if (hsc_got[0] != -77.5f || hsc_got.back() != -77.5f || hsel_got[0] != -99 || hsel_got.back() != -99) {
                        if (bad++ < 8) std::fprintf(stderr, "  sentinel {0,0,-1,0} touched scores/sel (T=%d)\n", n_tok);
                    }
                    cudaFree(dpooled); cudaFree(ddead); cudaFree(dscores); cudaFree(dsel);
                }
            }

            // 2. Active check: pos0 = 1003 >= min_pos = 1000 -> pos0_blk = 250, n_kv_done = 1000.
            {
                std::vector<int32_t> hst(n_tok * 4, 0), hpos(n_tok * IQ, 0);
                for (int t = 0; t < n_tok; ++t) {
                    const int p = 1003 + t;
                    hst[t * 4 + 0] = p; hst[t * 4 + 1] = p + 1; hst[t * 4 + 2] = (p + 1) / 4; hst[t * 4 + 3] = p + 1;
                    for (int h = 0; h < IQ; ++h) hpos[t * IQ + h] = p;
                }
                ck(cudaMemcpy(dsteps_in, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "pfk act st");
                ck(cudaMemcpy(dpos, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice), "pfk act pos");

                k::kv_stream_pf_prep(dsrc, ddst, n_floats, dsteps_in, dsteps_in, dpf_steps, n_tok, min_pos, 4, cap, nullptr);
                ck(cudaDeviceSynchronize(), "pfk act prep");
                std::vector<int32_t> hpf_st(n_tok * 4, 0);
                std::vector<float> hgot_dst(n_floats);
                ck(cudaMemcpy(hpf_st.data(), dpf_steps, hpf_st.size() * 4, cudaMemcpyDeviceToHost), "pfk act st out");
                ck(cudaMemcpy(hgot_dst.data(), ddst, hgot_dst.size() * 4, cudaMemcpyDeviceToHost), "pfk act dst out");
                for (int t = 0; t < n_tok; ++t) {
                    if (hpf_st[t * 4 + 0] != 1003 + t || hpf_st[t * 4 + 1] != 1000 || hpf_st[t * 4 + 2] != 250 ||
                        hpf_st[t * 4 + 3] != 1000) {
                        if (bad++ < 8) std::fprintf(stderr, "  pf_prep active mismatch n_in=%d T=%d t=%d\n", n_in, n_tok, t);
                    }
                }
                if (std::memcmp(hgot_dst.data(), hx.data(), hx.size() * 4) != 0) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_prep active copy mismatch n_in=%d T=%d\n", n_in, n_tok);
                }

                // CPU reference q_proj (exact BF16 weight -> FP32 dot product).
                std::vector<float> href_q((size_t) n_tok * n_out, 0.f);
                for (int t = 0; t < n_tok; ++t) {
                    for (int r = 0; r < n_out; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < n_in; ++c) acc += (double) bf16_to_f32(hw[(size_t) r * n_in + c]) * (double) hx[(size_t) t * n_in + c];
                        href_q[(size_t) t * n_out + r] = (float) acc;
                    }
                }
                const bool qp_ok = k::kv_stream_pf_qproj(ddst, n_in, dw, dq, n_out, n_in, n_out, n_tok, dsteps_in, min_pos, nullptr);
                ck(cudaDeviceSynchronize(), "pfk act qproj");
                if (qp_ok) {
                    std::vector<float> hgot_q((size_t) n_tok * n_out);
                    ck(cudaMemcpy(hgot_q.data(), dq, hgot_q.size() * 4, cudaMemcpyDeviceToHost), "pfk act q out");
                    float max_err = 0.f;
                    for (size_t i = 0; i < href_q.size(); ++i) max_err = std::max(max_err, std::fabs(hgot_q[i] - href_q[i]));
                    if (max_err > 5e-4f) {
                        if (bad++ < 8) std::fprintf(stderr, "  pf_qproj n_in=%d T=%d max_err=%.6g\n", n_in, n_tok, max_err);
                    }
                }

                // CPU reference RMSNorm + NeoX RoPE (do_mean=false and do_mean=true).
                std::vector<float> href_nr((size_t) n_tok * n_out, 0.f);
                const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / (float) N_ROT);
                for (int t = 0; t < n_tok; ++t) {
                    for (int h = 0; h < IQ; ++h) {
                        const float* in = href_q.data() + ((size_t) t * IQ + h) * ID;
                        float* out = href_nr.data() + ((size_t) t * IQ + h) * ID;
                        double ss = 0.0;
                        for (int i = 0; i < ID; ++i) ss += (double) in[i] * (double) in[i];
                        const float scale = 1.0f / std::sqrt((float) (ss / (double) ID) + eps);
                        for (int i = 0; i < ID; ++i) out[i] = (scale * in[i]) * hgamma[i];
                        const int pos_v = hpos[t * IQ + h];
                        for (int pair = 0; pair < N_ROT / 2; ++pair) {
                            const float ang = (float) pos_v * std::pow(theta_scale, (float) pair);
                            const float c = std::cos(ang), sn = std::sin(ang);
                            const float a0 = out[pair], b0 = out[pair + N_ROT / 2];
                            out[pair] = a0 * c - b0 * sn;
                            out[pair + N_ROT / 2] = a0 * sn + b0 * c;
                        }
                    }
                }
                std::vector<float> href_mean(n_out, 0.f);
                for (int i = 0; i < n_out; ++i) {
                    double acc = 0.0;
                    for (int t = 0; t < n_tok; ++t) acc += (double) href_nr[(size_t) t * n_out + i];
                    href_mean[i] = (float) (acc / (double) n_tok);
                }

                // Test do_mean = false
                ck(cudaMemcpy(dq, href_q.data(), href_q.size() * 4, cudaMemcpyHostToDevice), "pfk nr0 in");
                if (!k::kv_stream_pf_norm_rope_mean(dq, dgamma, dpos, n_tok, IQ, ID, N_ROT, eps, scaling, dsteps_in, min_pos, false, nullptr)) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_norm_rope_mean(false) returned false\n");
                }
                ck(cudaDeviceSynchronize(), "pfk nr0 sync");
                std::vector<float> hgot_nr((size_t) n_tok * n_out);
                ck(cudaMemcpy(hgot_nr.data(), dq, hgot_nr.size() * 4, cudaMemcpyDeviceToHost), "pfk nr0 out");
                float max_err0 = 0.f;
                for (size_t i = 0; i < href_nr.size(); ++i) max_err0 = std::max(max_err0, std::fabs(hgot_nr[i] - href_nr[i]));
                if (max_err0 > 2e-4f) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_norm_rope_mean(false) n_in=%d T=%d max_err=%.6g\n", n_in, n_tok, max_err0);
                }

                // Test kv_stream_pf_mean_rows on the normed+rotated buffer
                if (n_tok > 1) {
                    k::kv_stream_pf_mean_rows(dq, n_tok, n_out, dsteps_in, min_pos, nullptr);
                    ck(cudaDeviceSynchronize(), "pfk mean sync");
                    std::vector<float> hgot_m(n_out);
                    ck(cudaMemcpy(hgot_m.data(), dq, hgot_m.size() * 4, cudaMemcpyDeviceToHost), "pfk mean out");
                    float max_errm = 0.f;
                    for (int i = 0; i < n_out; ++i) max_errm = std::max(max_errm, std::fabs(hgot_m[i] - href_mean[i]));
                    if (max_errm > 2e-4f) {
                        if (bad++ < 8) std::fprintf(stderr, "  pf_mean_rows n_in=%d T=%d max_err=%.6g\n", n_in, n_tok, max_errm);
                    }
                }

                // Test do_mean = true (fused norm + rope + mean in one kernel)
                ck(cudaMemcpy(dq, href_q.data(), href_q.size() * 4, cudaMemcpyHostToDevice), "pfk nr1 in");
                if (!k::kv_stream_pf_norm_rope_mean(dq, dgamma, dpos, n_tok, IQ, ID, N_ROT, eps, scaling, dsteps_in, min_pos, true, nullptr)) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_norm_rope_mean(true) returned false\n");
                }
                ck(cudaDeviceSynchronize(), "pfk nr1 sync");
                std::vector<float> hgot_nr1(n_out);
                ck(cudaMemcpy(hgot_nr1.data(), dq, hgot_nr1.size() * 4, cudaMemcpyDeviceToHost), "pfk nr1 out");
                float max_err1 = 0.f;
                for (int i = 0; i < n_out; ++i) max_err1 = std::max(max_err1, std::fabs(hgot_nr1[i] - href_mean[i]));
                if (max_err1 > 2e-4f) {
                    if (bad++ < 8) std::fprintf(stderr, "  pf_norm_rope_mean(true) n_in=%d T=%d max_err=%.6g\n", n_in, n_tok, max_err1);
                }
            }

            cudaFree(dsrc); cudaFree(ddst); cudaFree(dq);
            cudaFree(dsteps_in); cudaFree(dpf_steps); cudaFree(dpos);
        }
        cudaFree(dw); cudaFree(dgamma);
    }
    std::printf("  early_pf_kernels (prep/qproj/norm_rope_mean/mean_rows/sentinel): %d failures\n", bad);
    return bad == 0;
}
// [/Q4-13 P1: Early KV Prefetch]
}  // namespace

int main() {
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
    const bool pa = run_prefetch_parity(k::kKvInt8), pb = run_prefetch_parity(k::kKvF16),
               pc = run_prefetch_parity(k::kKvQ4), pd = run_prefetch_parity(k::kKvHybrid);
    if (!pa || !pb || !pc || !pd) ++g_fail;
    if (!run_early_pf_kernels_parity()) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
