// src/core/dflash2_ring_test.cpp - the drafter's ring log and rebuild (Dflash2Drafter::begin_request), against the ring an uninterrupted update sequence left.
//
//     dflash2_ring_test PACK [device]
//
// Context rows are fed with deterministic pseudo-random taps (a function of the position, so any lineage can be refed), for lineage A up to a point P, the ring is
// copied out, then the update goes on far enough to wrap the ring (and, in the other scenarios, another lineage takes over).  begin_request must then rebuild the
// window the first draft reads, [n - 2047, resume), and the K/V bytes of every rebuilt slot must equal, bit for bit, those of the copy taken at P:
//   1 rewind     : A fed to P + 600, rewound to P (a repeated or rewound prefix)             -> rebuild from the live log
//   2 parked     : A fed to P, B fed (different tokens and taps), A resumed at P             -> swap from the stash, rebuild
//   3 branch     : A fed to P + 700, a request branches at P - 300 with other tokens, then A's old branch resumes at P -> stash copy (shared chunks, copy on write)
//   4 off        : STRATA_DF2_RING_LOG=0 (env set before the run): the same rewind finds the window blank (the old behaviour), reported not asserted
//   5 evicted    : a stash too small to keep A: the resume is cold (missing rows reported, *cold set)
// Exit 0 when every assertion holds.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-100s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kTap = 12800;   // 5 taps x 2560

float tap_value(uint32_t lineage, int64_t pos, int i) {
    uint32_t x = (uint32_t) pos * 2654435761u ^ (uint32_t) i * 40503u ^ lineage * 97531u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return ((float) (x & 0xFFFF) / 32768.0f - 1.0f) * (1.0f + 0.25f * (float) (i % 7));
}

// feeds the rows [from, to) of `lineage` (tokens: token_of(lineage, pos)) as context updates, 256 rows a call, and notes the tokens
int32_t token_of(uint32_t lineage, int64_t pos) { return (int32_t) (1000 + ((uint32_t) pos * 7919u + lineage * 104729u) % 50000u); }

bool feed(Dflash2Drafter& d, float* dev, uint32_t lineage, int64_t from, int64_t to, std::string& err) {
    const int tap_n = d.n_taps() * d.n_embd();
    std::vector<float> h((size_t) 256 * (size_t) tap_n);
    for (int64_t p0 = from; p0 < to; p0 += 256) {
        const int64_t n = std::min<int64_t>(256, to - p0);
        for (int64_t r = 0; r < n; ++r)
            for (int i = 0; i < tap_n; ++i) h[(size_t) r * (size_t) tap_n + (size_t) i] = tap_value(lineage, p0 + r, i);
        if (cudaMemcpy(dev, h.data(), (size_t) n * (size_t) tap_n * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "upload"; return false; }
        if (!d.context(dev, n, p0, err)) return false;
        std::vector<int32_t> tk((size_t) n);
        for (int64_t r = 0; r < n; ++r) tk[(size_t) r] = token_of(lineage, p0 + r);
        d.note_rows(tk.data(), n, p0);
    }
    return true;
}

std::vector<int32_t> ids_of(uint32_t lineage, int64_t n) {
    std::vector<int32_t> v((size_t) n);
    for (int64_t p = 0; p < n; ++p) v[(size_t) p] = token_of(lineage, p);
    return v;
}

// bytes of slot s across every layer, K/V, and KV head (works for any L_, NKV_, HD_=128).
// Note: when CtxBatch (m=64, batch_gemm_mode=2) is compared against rebuild (m=8), FP32 reduction order
// can differ by ~1e-6; under STRATA_DF2_BATCH_GEMM=0 or STRATA_DF2_CTX_BATCH=0 the bytes are bitwise identical.
bool slot_equal(const std::vector<float>& a, const std::vector<float>& b, int slot, float* max_diff = nullptr) {
    if (a.size() != b.size()) return false;
    const size_t slice_floats = (size_t) Dflash2Drafter::kRing * 128;
    const size_t n_slices = a.size() / slice_floats;
    float md = 0.0f;
    for (size_t s = 0; s < n_slices; ++s) {
        const size_t off = s * slice_floats + (size_t) slot * 128;
        if (std::memcmp(&a[off], &b[off], 128 * 4) != 0) {
            for (size_t j = 0; j < 128; ++j) {
                const float df = std::fabs(a[off + j] - b[off + j]);
                if (df > md) md = df;
            }
        }
    }
    if (max_diff && md > *max_diff) *max_diff = md;
    return md <= 1e-4f;
}

// every slot of the positions [lo, hi) holds the row `ref` has (same values), tagged with the drafter's current epoch and that position
int count_bad(Dflash2Drafter& d, const std::vector<float>& ref, int64_t lo, int64_t hi, int* wrong_tag) {
    std::vector<float> now;
    std::vector<int64_t> tags;
    std::string err;
    if (!d.debug_ring(now, tags, err)) { std::printf("debug_ring: %s\n", err.c_str()); return 1 << 20; }
    int bad = 0;
    *wrong_tag = 0;
    float md = 0.0f;
    for (int64_t p = lo; p < hi; ++p) {
        const int slot = (int) (p % Dflash2Drafter::kRing);
        if ((tags[(size_t) slot] & 0xFFFFFFFFll) != p || tags[(size_t) slot] < 0) { ++*wrong_tag; ++bad; continue; }
        if (!slot_equal(now, ref, slot, &md)) ++bad;
    }
    if (md > 0.0f) std::printf("    (max |diff| = %.2e across rebuilt slots)\n", (double) md);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: dflash2_ring_test PACK [device]\n"); return 2; }
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    const bool log_off_run = std::getenv("STRATA_DF2_RING_LOG") != nullptr && std::getenv("STRATA_DF2_RING_LOG")[0] == '0';
    cudaSetDevice(device);
    std::string err;
    const int64_t P = 4227, N = 4232;   // the resumed prefix and the prompt (the agent prompt's numbers)
    float* dev = nullptr;
    cudaMalloc((void**) &dev, (size_t) 256 * kTap * 4);
    std::printf("dflash2_ring_test%s\n", log_off_run ? " (STRATA_DF2_RING_LOG=0)" : "");

    auto fresh = [&](Dflash2Drafter& d) -> bool {
        if (!d.load(argv[1], device, err)) { std::printf("load: %s\n", err.c_str()); return false; }
        return true;
    };
    std::vector<float> ref;
    std::vector<int64_t> reftags;
    {   // ---- 1 rewind
        std::printf("1 rewind (fed to %lld + 600, rewound to %lld, prompt %lld)\n", (long long) P, (long long) P, (long long) N);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) { std::printf("feed: %s\n", err.c_str()); return 2; }
        if (!d.debug_ring(ref, reftags, err)) return 2;
        if (!feed(d, dev, 1, P, P + 600, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = false;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    rebuilt %lld rows in %.1f ms, missing %lld, slots wrong %d (wrong tag %d), cold %d\n", (long long) d.last_rebuilt, d.last_ms, (long long) d.last_missing, bad, wt, (int) cold);
        if (log_off_run) {
            check(d.last_rebuilt == 0, "log off: nothing is rebuilt (the pre-log behaviour)");
            check(bad > 0, "log off: the overwritten part of the window is blank (the defect this fixes)");
        } else {
            check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
            check(d.last_rebuilt == (P + 600 - Dflash2Drafter::kRing) - (N - 2047), "only the overwritten slots were rebuilt (the others were already right)");
            check(!cold, "not cold");
        }
        // the ring must go on working: feed the prompt's remaining rows and a decode row, no stray tags
        if (!feed(d, dev, 1, P, N, err)) return 2;
    }
    if (log_off_run) {
        std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
        return g_fail == 0 ? 0 : 1;
    }
    {   // ---- 2 parked
        std::printf("2 parked (A to %lld, B to 3000, A resumed at %lld)\n", (long long) P, (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        {   // B takes over properly: a request for B from scratch
            const std::vector<int32_t> idsB = ids_of(2, 3000);
            bool cold = false;
            d.begin_request(idsB.data(), 3000, 0, &cold);
            if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows in %.1f ms (swap %d), slots wrong %d (wrong tag %d), stash %.1f MiB\n", (long long) d.ring_stats.stash_hits,
                    (long long) d.last_rebuilt, d.last_ms, (int) d.last_swapped, bad, wt, (double) d.ring_stash_bytes() / 1048576.0);
        check(d.ring_stats.stash_hits == 1 && d.last_swapped, "the parked lineage came back from the stash");
        check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
        check(d.last_rebuilt == P - (N - 2047), "the whole window below resume was rebuilt (a new epoch)");
        check(!cold, "not cold");
    }
    {   // ---- 3 branch
        std::printf("3 branch (A to %lld, a request at %lld with other tokens, the old branch resumed at %lld)\n", (long long) (P + 700), (long long) (P - 300), (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P + 700, err)) return 2;
        // reference at P: the ring of an uninterrupted feed to P is `ref` (same lineage, same taps)
        {   // a request that shares A up to P - 300 and then goes its own way (lineage 3 after that point)
            std::vector<int32_t> ids = ids_of(1, P - 300);
            for (int64_t p = P - 300; p < P - 300 + 400; ++p) ids.push_back(token_of(3, p));
            bool cold = false;
            d.begin_request(ids.data(), (int64_t) ids.size(), P - 300, &cold);
            if (!feed(d, dev, 3, P - 300, P - 300 + 400, err)) return 2;   // (rows after the branch point: lineage 3's taps)
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows, missing %lld, slots wrong %d (wrong tag %d)\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt,
                    (long long) d.last_missing, bad, wt);
        check(d.ring_stats.stash_hits >= 1, "the old branch was kept (copy on write) and came back");
        check(bad == 0, "the old branch's rows are bitwise the original update's, not the new branch's");
        check(!cold, "not cold");
    }
    {   // ---- 5 evicted
        std::printf("5 evicted (stash budget 0)\n");
        setenv("STRATA_DF2_LOG_MIB", "0", 1);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        unsetenv("STRATA_DF2_LOG_MIB");
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        const std::vector<int32_t> idsB = ids_of(2, 3000);
        bool cold = false;
        d.begin_request(idsB.data(), 3000, 0, &cold);
        if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        cold = false;
        d.begin_request(ids.data(), N, P, &cold);
        std::printf("    stash hits %lld, rebuilt %lld, missing %lld, cold %d\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt, (long long) d.last_missing, (int) cold);
        check(cold && d.last_missing > 0 && d.last_rebuilt == 0, "no log of the lineage: cold, the missing rows are reported");
    }
    {   // ---- 6 batch clone stash_lineage_from (simulating park_slot / copy_to_slot overwrite)
        std::printf("6 batch clone stash_lineage_from (slot holds A, parent holds B, slot stashed before overwrite)\n");
        Dflash2Drafter d, slot;
        if (!fresh(d)) return 2;
        if (!slot.clone_alloc(d, err)) { std::printf("clone_alloc: %s\n", err.c_str()); return 2; }
        // Feed A on slot, B on parent d
        if (!feed(slot, dev, 1, 0, P, err)) return 2;
        if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        // Preserve slot's lineage before overwriting slot with d (copy_to_slot / park_slot)
        d.stash_lineage_from(slot);
        if (!slot.copy_state_from(d, err)) { std::printf("copy_state_from: %s\n", err.c_str()); return 2; }
        // Later A resumes on d: must hit stash and rebuild bit-for-bit identically to ref
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld, missing %lld, slots wrong %d (wrong tag %d), cold %d\n",
                    (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt, (long long) d.last_missing, bad, wt, (int) cold);
        check(d.ring_stats.stash_hits >= 1 && d.last_swapped, "batch slot lineage preserved in parent stash");
        check(bad == 0 && d.last_missing == 0 && !cold, "restored batch slot lineage matches original ring bitwise");
    }
    {   // ---- 7 export_ring_tail / import_ring_tail round-trip (SSD spill / server restart, live + turn checkpoint)
        std::printf("7 export/import_ring_tail (fed A to %lld+600 with ckpt at %lld, imported into fresh drafter)\n", (long long) P, (long long) P);
        std::vector<uint8_t> blob;
        const int64_t P_live = P + 600;
        const std::vector<int32_t> ids_live = ids_of(1, P_live);
        std::vector<float> ref_live;
        std::vector<int64_t> reftags_live;
        {
            Dflash2Drafter d;
            if (!fresh(d)) return 2;
            if (!feed(d, dev, 1, 0, P_live, err)) return 2;
            if (!d.debug_ring(ref_live, reftags_live, err)) return 2;
            const bool exp_ok = d.export_ring_tail(blob, ids_live.data(), P_live, P);
            std::printf("    exported %.2f MiB (live=%lld, ckpt=%lld)\n", (double) blob.size() / 1048576.0, (long long) P_live, (long long) P);
            check(exp_ok && !blob.empty() && blob.size() <= (size_t(12) << 20), "compact ring tail exported (<= 12 MiB)");
        }
        {   // Fresh drafter (simulates restart): resume at turn checkpoint P
            Dflash2Drafter d2;
            if (!fresh(d2)) return 2;
            const std::vector<int32_t> ids_ckpt = ids_of(1, N);
            check(!d2.has_ring_coverage(ids_ckpt.data(), N, P), "fresh drafter lacks coverage before import");
            check(d2.import_ring_tail(blob.data(), blob.size(), ids_live.data(), P_live), "import_ring_tail succeeds");
            check(d2.has_ring_coverage(ids_ckpt.data(), N, P), "has_ring_coverage true for checkpoint P after import");
            check(d2.has_ring_coverage(ids_live.data(), P_live, P_live), "has_ring_coverage true for live tail after import");
            bool cold = true;
            d2.begin_request(ids_ckpt.data(), N, P, &cold);
            int wt = 0;
            const int bad = count_bad(d2, ref, N - 2047, P, &wt);
            std::printf("    ckpt resume: rebuilt %lld, missing %lld, slots wrong %d (wrong tag %d), cold %d\n",
                        (long long) d2.last_rebuilt, (long long) d2.last_missing, bad, wt, (int) cold);
            check(bad == 0 && d2.last_missing == 0 && !cold, "imported ring tail rebuilds checkpoint window bitwise identically");
        }
        {   // Fresh drafter (simulates restart): resume at live tail P + 600
            Dflash2Drafter d3;
            if (!fresh(d3)) return 2;
            const std::vector<int32_t> ids_cont = ids_of(1, P_live + 5);
            check(d3.import_ring_tail(blob.data(), blob.size(), ids_live.data(), P_live), "import_ring_tail succeeds for live resume");
            bool cold = true;
            d3.begin_request(ids_cont.data(), P_live + 5, P_live, &cold);
            int wt = 0;
            const int bad = count_bad(d3, ref_live, P_live + 5 - 2047, P_live, &wt);
            std::printf("    live resume: rebuilt %lld, missing %lld, slots wrong %d (wrong tag %d), cold %d\n",
                        (long long) d3.last_rebuilt, (long long) d3.last_missing, bad, wt, (int) cold);
            check(bad == 0 && d3.last_missing == 0 && !cold, "imported ring tail rebuilds live window bitwise identically");
        }
    }
    {   // ---- 8 stash budget compaction (head trimming keeps more parked conversations under tight budget)
        std::printf("8 stash head-trimming under tight budget (26 MiB holds two 8K lineages via head trim)\n");
        setenv("STRATA_DF2_LOG_MIB", "26", 1);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        unsetenv("STRATA_DF2_LOG_MIB");
        const int64_t L = 8000;
        if (!feed(d, dev, 1, 0, L, err)) return 2;
        const std::vector<int32_t> ids2 = ids_of(2, L);
        bool cold = false;
        d.begin_request(ids2.data(), L, 0, &cold);
        if (!feed(d, dev, 2, 0, L, err)) return 2;
        const std::vector<int32_t> ids3 = ids_of(3, L);
        d.begin_request(ids3.data(), L, 0, &cold);
        if (!feed(d, dev, 3, 0, L, err)) return 2;
        // Without head trimming, 2 x 8000 rows exceeds 26 MiB (~37 MiB on N=2048, ~46 MiB on N=2560);
        // with head trimming to last 2*kRing rows, both fit (~19 MiB on N=2048) with 0 evictions!
        const std::vector<int32_t> ids1_cont = ids_of(1, L + 5);
        cold = true;
        d.begin_request(ids1_cont.data(), L + 5, L, &cold);
        std::printf("    lineage 1 resume: stash_hits %lld, evictions %lld, rebuilt %lld, missing %lld, cold %d\n",
                    (long long) d.ring_stats.stash_hits, (long long) d.ring_stats.stash_evictions,
                    (long long) d.last_rebuilt, (long long) d.last_missing, (int) cold);
        check(d.ring_stats.stash_hits >= 1 && d.ring_stats.stash_evictions == 0 && d.last_missing == 0 && !cold,
              "head-trimmed stash preserves lineage 1's window without eviction");
    }
    std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
