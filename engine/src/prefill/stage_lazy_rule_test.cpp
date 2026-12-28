// src/prefill/stage_lazy_rule_test.cpp - CPU unit tests for lazy KV staging & short-prompt own scratch rules.
#include "strata/prefill/stage_lazy_rule.hpp"

#include <cstdint>
#include <cstdio>

namespace {

int g_fails = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_env_parsing() {
    using namespace strata::prefill::stage_lazy;

    // STRATA_PF_STAGE_LAZY default ON, opt-out, BIT_EXACT override
    check(stage_lazy_enabled(nullptr, nullptr), "lazy unset -> ON");
    check(stage_lazy_enabled("", nullptr), "lazy empty -> ON");
    check(stage_lazy_enabled("1", nullptr), "lazy=1 -> ON");
    check(stage_lazy_enabled("true", nullptr), "lazy=true -> ON");
    check(stage_lazy_enabled("on", nullptr), "lazy=on -> ON");
    check(!stage_lazy_enabled("0", nullptr), "lazy=0 -> OFF");
    check(!stage_lazy_enabled("false", nullptr), "lazy=false -> OFF");
    check(!stage_lazy_enabled("off", nullptr), "lazy=off -> OFF");
    check(!stage_lazy_enabled("no", nullptr), "lazy=no -> OFF");
    check(!stage_lazy_enabled("1", "1"), "BIT_EXACT=1 forces lazy OFF");
    check(!stage_lazy_enabled(nullptr, "2"), "BIT_EXACT=2 forces lazy OFF");
    check(stage_lazy_enabled(nullptr, "0"), "BIT_EXACT=0 keeps lazy ON");

    // STRATA_KV_IDENTITY_PREMAP
    check(kv_identity_premap_enabled(nullptr), "premap unset -> ON");
    check(kv_identity_premap_enabled(""), "premap empty -> ON");
    check(kv_identity_premap_enabled("1"), "premap=1 -> ON");
    check(!kv_identity_premap_enabled("0"), "premap=0 -> OFF");

    // STRATA_PF_SHORT_OWN defaults & overrides
    check(short_own_cap_tokens(nullptr, nullptr, true) == 2048, "short_own gfx906 default -> 2048");
    check(short_own_cap_tokens("", nullptr, true) == 2048, "short_own gfx906 empty -> 2048");
    check(short_own_cap_tokens(nullptr, nullptr, false) == 0, "short_own non-gfx906 default -> 0");
    check(short_own_cap_tokens("0", nullptr, true) == 0, "short_own=0 -> 0");
    check(short_own_cap_tokens("off", nullptr, true) == 0, "short_own=off -> 0");
    check(short_own_cap_tokens("false", nullptr, true) == 0, "short_own=false -> 0");
    check(short_own_cap_tokens("auto", nullptr, false) == 2048, "short_own=auto explicit -> 2048");
    check(short_own_cap_tokens("1", nullptr, false) == 2048, "short_own=1 explicit -> 2048");
    check(short_own_cap_tokens("1024", nullptr, false) == 1024, "short_own=1024 -> 1024");
    check(short_own_cap_tokens("1792", nullptr, false) == 1792, "short_own=1792 -> 1792");
    check(short_own_cap_tokens("1900", nullptr, true) == 1792, "short_own=1900 rounds down to 1792");
    check(short_own_cap_tokens("128", nullptr, true) == 256, "short_own=128 clamps up to min 256");
    check(short_own_cap_tokens("16384", nullptr, true) == 8192, "short_own=16384 clamps to max 8192");
    check(short_own_cap_tokens("bad", nullptr, true) == 0, "short_own=bad -> 0");
    check(short_own_cap_tokens("2048", "1", true) == 0, "BIT_EXACT=1 forces short_own OFF");
    check(short_own_cap_tokens(nullptr, "1", true) == 0, "BIT_EXACT=1 forces default short_own OFF");
}

void test_stage_pages_presets() {
    using namespace strata::prefill::stage_lazy;
    constexpr int64_t kPages512K = 131072;   // 524,288 / 4
    constexpr int64_t kPageSize = 4;

    // 1. q6-512k: CTX=512K (131072 pages), KV_RESIDENT=98304 (24576 slots), kv_mode=1, non-elastic (-1)
    constexpr int64_t kSlots96K = 24576;
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 440, true, true, false, false) == 0,
          "q6-512k 440 tok -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 1651, true, true, false, false) == 0,
          "q6-512k 1651 tok -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 20264, true, true, false, false) == 0,
          "q6-512k 20K Agent -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 98304, true, true, false, false) == 0,
          "q6-512k exact 98304 tok boundary -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 98305, true, true, false, false) == 28672,
          "q6-512k 98305 tok (24577 pages) -> rounds up to 28672 pages (7*4096)");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 200000, true, true, false, false) == 53248,
          "q6-512k 200K tok (50000 pages) -> rounds up to 53248 pages (13*4096)");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 524288, true, true, false, false) == kPages512K,
          "q6-512k 512K tok -> full 131072 pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 600000, true, true, false, false) == kPages512K,
          "q6-512k >512K clamped to n_pages");

    // 2. q5-prod (P=2): CTX=512K, KV_RESIDENT=49152 (12288 slots)
    constexpr int64_t kSlots48K = 12288;
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots48K, kPageSize, 49152, true, true, false, false) == 0,
          "q5-prod 49152 tok exact boundary -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots48K, kPageSize, 49153, true, true, false, false) == 16384,
          "q5-prod 49153 tok (12289 pages) -> 16384 pages (4*4096)");

    // 3. q6-512k-i8: KV_RESIDENT=196608 (49152 slots)
    constexpr int64_t kSlots192K = 49152;
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots192K, kPageSize, 196608, true, true, false, false) == 0,
          "q6-512k-i8 192K tok -> 0 stage pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots192K, kPageSize, 200000, true, true, false, false) == 53248,
          "q6-512k-i8 200K tok -> 53248 pages");

    // 4. q6-p2-512k: KV_RESIDENT=49152 (12288 slots)
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots48K, kPageSize, 20000, true, true, false, false) == 0,
          "q6-p2-512k 20K tok -> 0 stage pages");

    // 5. Non-streamed (kv_mode=0 or kv_mode=2 ring) -> always 0
    check(stage_pages_for_segment(0, -1, kPages512K, kPages512K, kPageSize, 200000, true, true, false, false) == 0,
          "kv_mode=0 -> 0 stage pages");
    check(stage_pages_for_segment(2, -1, kPages512K, kSlots48K, kPageSize, 200000, true, true, false, false) == 0,
          "kv_mode=2 -> 0 stage pages");

    // 6. Opt-out / ineligible fallbacks -> full n_pages
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 440, false, true, false, false) == kPages512K,
          "lazy OFF -> full n_pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 440, true, false, false, false) == kPages512K,
          "premap OFF -> full n_pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 440, true, true, true, false) == kPages512K,
          "stage_own ON -> full n_pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 440, true, true, false, true) == kPages512K,
          "head_alias ON -> full n_pages");
    check(stage_pages_for_segment(1, 0, kPages512K, kSlots96K, kPageSize, 440, true, true, false, false) == kPages512K,
          "kv_elastic >= 0 -> full n_pages");
    check(stage_pages_for_segment(1, -1, kPages512K, kSlots96K, kPageSize, 0, true, true, false, false) == 0,
          "seg_end <= 0 -> 0 stage pages");
}

void test_reuse_and_relayout_hazards() {
    using namespace strata::prefill::stage_lazy;

    // Verifier fix #1: Segment 1 (0..20K, cap=0) -> Segment 2 (20K..120K, want=32768) MUST NOT reuse
    check(!stage_reuse_ok(32768, 0, false), "growing stage_pages (0 -> 32768) cannot reuse");
    check(stage_reuse_ok(0, 0, false), "direct-resident (0 -> 0) with ring can reuse");
    check(stage_reuse_ok(0, 53248, false), "smaller stage_pages (53248 -> 0) can reuse");
    check(stage_reuse_ok(53248, 53248, false), "equal stage_pages can reuse");
    check(!stage_reuse_ok(0, 0, true), "no_ring layout must never be reused as borrowed loan");

    // Verifier fix #2: short_own <-> borrowed or stage_pages/no_ring changes at identical chunk/first
    check(!relayout_needed(1792, 1792, -1, -1, -1, -1, 0, 0, true, true, true, true),
          "identical short_own layout skips relayout");
    check(relayout_needed(1792, 1792, -1, -1, -1, -1, 0, 0, false, true, false, true),
          "short_own -> borrowed at identical chunk/first forces relayout");
    check(relayout_needed(1792, 1792, -1, -1, -1, -1, 0, 0, true, false, true, false),
          "borrowed -> short_own at identical chunk/first forces relayout");
    check(relayout_needed(4096, 4096, 1000, 1000, -1, -1, 53248, 0, false, false, false, false),
          "stage_pages change (0 -> 53248) at identical chunk/first forces relayout");
    check(relayout_needed(4096, 4096, 1000, 1000, -1, -1, 0, 131072, false, false, false, false),
          "stage_pages shrink (131072 -> 0) at identical chunk/first forces relayout");
    check(!relayout_needed(4096, 4096, 1000, 1000, -1, -1, 0, 0, false, false, false, false),
          "identical borrowed layout skips relayout");
}

void test_short_own_vram_guardrails() {
    using namespace strata::prefill::stage_lazy;
    constexpr uint64_t kMiB = 1ull << 20;

    check(short_own_keep_mib(0) == 932, "P=0 keep = 932 MiB (900 + 32 graph headroom)");
    check(short_own_keep_mib(1) == 932, "P=1 keep = 932 MiB");
    check(short_own_keep_mib(2) == 832, "P=2 keep = 832 MiB (800 + 32 graph headroom)");

    // Realistic Qwen4 no-ring stage_pages=0 sizing model (~235 MiB base + ~0.195 MiB/tok -> ~335 MiB@512, ~585 MiB@1792, ~635 MiB@2048)
    auto bytes_fn = [](int64_t c) -> uint64_t {
        return (235ull * kMiB) + (uint64_t) c * (200ull * 1024ull);
    };

    // q6-512k: 1553 MiB free after load, P=1 keep=932 MiB -> budget 621 MiB -> picks 1792 (585 MiB), leaving 968 MiB (>=932)
    const int64_t c_q6 = short_own_pick_chunk(1553ull * kMiB, (uint64_t) short_own_keep_mib(1) * kMiB, 2048, 32768, bytes_fn);
    check(c_q6 == 1792, "q6-512k 1553 MiB free picks 1792-tok short_own");
    check((1553ull * kMiB - bytes_fn(c_q6)) >= 932ull * kMiB, "q6-512k retains >= 932 MiB before graph capture");

    // q5-prod (P=2): 2500 MiB free after load, P=2 keep=832 MiB -> budget 1668 MiB -> picks full 2048 cap
    const int64_t c_q5 = short_own_pick_chunk(2500ull * kMiB, (uint64_t) short_own_keep_mib(2) * kMiB, 2048, 32768, bytes_fn);
    check(c_q5 == 2048, "q5-prod 2500 MiB free picks 2048-tok short_own");

    // Tight card (e.g. flash_next / constrained VRAM): 1050 MiB free, P=1 keep=932 -> budget 118 MiB -> picks 0 (0 B allocated)
    const int64_t c_tight = short_own_pick_chunk(1050ull * kMiB, (uint64_t) short_own_keep_mib(1) * kMiB, 2048, 32768, bytes_fn);
    check(c_tight == 0, "tight card (1050 MiB free) allocates 0 B");

    // Respects max_prefill_chunk cap (e.g. --prefill 1024)
    const int64_t c_cap = short_own_pick_chunk(2500ull * kMiB, (uint64_t) short_own_keep_mib(1) * kMiB, 2048, 1024, bytes_fn);
    check(c_cap == 1024, "short_own respects max_prefill_chunk=1024");
}

}  // namespace

int main() {
    test_env_parsing();
    test_stage_pages_presets();
    test_reuse_and_relayout_hazards();
    test_short_own_vram_guardrails();
    if (g_fails != 0) {
        std::fprintf(stderr, "stage_lazy_rule_test: %d/%d checks FAILED\n", g_fails, g_checks);
        return 1;
    }
    std::printf("stage_lazy_rule_test: PASS (%d checks)\n", g_checks);
    return 0;
}
