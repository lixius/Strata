// src/program/root_boundary_test.cpp - unit tests for Qwen4 multi-system root checkpointing and
// promotion of `root_at` to `checks[0]` under conv_cache retention (CPU-only, header-only).
#undef NDEBUG
#include "strata/program/conv_cache.hpp"
#include "strata/program/root_boundary.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using strata::program::root_boundary_multi_sys_parse;
using strata::program::root_checkpoint_boundary;
using strata::program::should_prune_pre_root_checkpoint;

namespace {

// Real Qwen4-35B-A3B token IDs verified against sc117_qwen4_q6kxl/tokenizer:
constexpr int64_t IM_START = 248045;
constexpr int64_t IM_END   = 248046;
constexpr int64_t SYS      = 8678;    // "system" (both system and developer render as <|im_start|>system\n)
constexpr int64_t USER     = 846;     // "user"
constexpr int64_t ASSIST   = 74455;   // "assistant"
constexpr int64_t NL       = 198;     // "\n"
constexpr int64_t FILL     = 42;
constexpr int64_t MIN_ROOT = 2048;

int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::fflush(stderr);
        assert(ok);
    }
}

void append_turn(std::vector<int64_t>& ids, int64_t role, int64_t total_len, int64_t body_tok = FILL) {
    assert(total_len >= 4);
    ids.push_back(IM_START);
    ids.push_back(role);
    ids.push_back(NL);
    for (int64_t i = 3; i < total_len - 1; ++i) ids.push_back(body_tok);
    ids.push_back(IM_END);
}

int64_t append_gen_header(std::vector<int64_t>& ids) {
    const int64_t last_turn = static_cast<int64_t>(ids.size());
    ids.push_back(IM_START);
    ids.push_back(ASSIST);
    ids.push_back(NL);
    ids.push_back(FILL);
    return last_turn;
}

}  // namespace

int main() {
    // 1. Env flag parsing (default ON; =0 / false / off disables; unset / empty / 1 enables)
    check(root_boundary_multi_sys_parse(nullptr) == true, "env nullptr -> ON");
    check(root_boundary_multi_sys_parse("") == true, "env empty -> ON");
    check(root_boundary_multi_sys_parse("1") == true, "env '1' -> ON");
    check(root_boundary_multi_sys_parse("2") == true, "env '2' -> ON");
    check(root_boundary_multi_sys_parse("0") == false, "env '0' -> OFF");
    check(root_boundary_multi_sys_parse("false") == false, "env 'false' -> OFF");
    check(root_boundary_multi_sys_parse("off") == false, "env 'off' -> OFF");

    // 2. Qwen4 with tools (prefill.py 20K agent): Turn 0 = effort+tools (3700), Turn 1 = system (16230), Turn 2 = user (215)
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 3700);
        append_turn(ids, SYS, 16230);
        const int64_t user_at = static_cast<int64_t>(ids.size());   // 19930
        append_turn(ids, USER, 215);
        const int64_t last_turn = append_gen_header(ids);           // 20145

        check(user_at == 19930, "qwen4 tools fixture user_at == 19930");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == 19930,
              "qwen4 tools: multi_sys=true cuts after both system turns (19930)");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == 3700,
              "qwen4 tools: multi_sys=false (opt-out) reproduces legacy cut at 3700");
    }

    // 3. Qwen4 without tools: Turn 0 = effort only (13 tok < 2048), Turn 1 = system (5000 tok), Turn 2 = user
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 13);
        append_turn(ids, SYS, 5000);
        const int64_t user_at = static_cast<int64_t>(ids.size());   // 5013
        append_turn(ids, USER, 120);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == user_at,
              "qwen4 no-tools: multi_sys=true rescues root checkpoint at 5013");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == -1,
              "qwen4 no-tools: multi_sys=false reproduces legacy dead root (-1)");
    }

    // 4. Qwen4 with 3 consecutive system/developer turns (each < 2048, combined >= 2048)
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 13);     // Turn 0: effort
        append_turn(ids, SYS, 1200);   // Turn 1: system
        append_turn(ids, SYS, 1200);   // Turn 2: developer (rendered as system)
        const int64_t user_at = static_cast<int64_t>(ids.size());   // 2413
        append_turn(ids, USER, 80);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == user_at,
              "3 leading system/developer turns: combined >= min_root returns 2413");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == -1,
              "3 leading system/developer turns: opt-out returns -1");
    }

    // 5. Qwen4 system content starting with extra newlines (token after role differs from NL, role token still SYS)
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 13);
        ids.push_back(IM_START);
        ids.push_back(SYS);
        ids.push_back(1358);   // merged "\n\n\n" token verified on Qwen4 tokenizer
        ids.insert(ids.end(), 3000, FILL);
        ids.push_back(IM_END);
        const int64_t user_at = static_cast<int64_t>(ids.size());
        append_turn(ids, USER, 40);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == user_at,
              "leading newline merge in system turn 1 still matches SYS role token");
    }

    // 6. Single system turn (Qwen3.8 / flash_next style): identical under multi_sys=true and false
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 4096);
        append_turn(ids, USER, 200);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == 4096,
              "single system turn >= min_root returns 4096 (multi_sys=true)");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == 4096,
              "single system turn >= min_root returns 4096 (multi_sys=false)");
    }

    // 7. Combined system prompt < min_root followed by long user/assistant multi-turn history: MUST NOT cross user!
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 13);
        append_turn(ids, SYS, 500);    // combined = 513 < 2048
        append_turn(ids, USER, 3000);  // first user turn ends at 3513 >= 2048
        append_turn(ids, ASSIST, 200);
        append_turn(ids, USER, 100);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == -1,
              "combined system < min_root stops at first user turn and returns -1");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == -1,
              "combined system < min_root opt-out returns -1");
    }

    // 8. Mid-conversation injected system turn after a user turn: MUST stop at first user turn, never merge later system!
    {
        std::vector<int64_t> ids;
        append_turn(ids, SYS, 13);
        append_turn(ids, SYS, 3000);
        const int64_t user_at = static_cast<int64_t>(ids.size());   // 3013
        append_turn(ids, USER, 500);
        append_turn(ids, SYS, 400);    // mid-conversation system reminder
        append_turn(ids, USER, 200);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == user_at,
              "mid-conversation system turn after user is NOT merged into root");
    }

    // 9. Exact min_root boundary: i == min_root qualifies, i == min_root - 1 does not
    {
        std::vector<int64_t> eq;
        append_turn(eq, SYS, 13);
        append_turn(eq, SYS, MIN_ROOT - 13);
        append_turn(eq, USER, 50);
        const int64_t lt_eq = append_gen_header(eq);
        check(root_checkpoint_boundary(eq, lt_eq, IM_START, MIN_ROOT, true) == MIN_ROOT,
              "exact min_root boundary (== min_root) returns min_root");

        std::vector<int64_t> under;
        append_turn(under, SYS, 13);
        append_turn(under, SYS, MIN_ROOT - 14);
        append_turn(under, USER, 50);
        const int64_t lt_under = append_gen_header(under);
        check(root_checkpoint_boundary(under, lt_under, IM_START, MIN_ROOT, true) == -1,
              "one token under min_root (min_root - 1) returns -1");
    }

    // 10. Non-system Turn 0:
    // 10a. Raw text / BOS before first <|im_start|> (ids[0] != IM_START) -> legacy single-turn behavior
    {
        std::vector<int64_t> ids(3000, FILL);   // raw prefix, ids[0] != IM_START
        append_turn(ids, SYS, 100);
        append_turn(ids, SYS, 100);
        append_turn(ids, USER, 50);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == 3000,
              "non-turn-token ids[0] falls back to first turn_token (3000)");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == 3000,
              "non-turn-token ids[0] opt-out matches (3000)");
    }
    // 10b. BOS followed immediately by <|im_start|>system at index 1 (< min_root) -> -1
    {
        std::vector<int64_t> ids = {1};         // BOS token
        append_turn(ids, SYS, 3000);
        append_turn(ids, USER, 50);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == -1,
              "BOS before IM_START hits i=1 < min_root -> -1 (no spurious merge)");
    }
    // 10c. Chat starting with <|im_start|>user (no system prompt), followed by assistant
    {
        std::vector<int64_t> ids;
        append_turn(ids, USER, 3000);
        append_turn(ids, ASSIST, 200);
        append_turn(ids, USER, 50);
        const int64_t last_turn = append_gen_header(ids);

        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, true) == 3000,
              "turn 0 = user, turn 1 = assistant stops at 3000 (identical to legacy)");
        check(root_checkpoint_boundary(ids, last_turn, IM_START, MIN_ROOT, false) == 3000,
              "turn 0 = user, turn 1 = assistant opt-out stops at 3000");
    }

    // 11. Empty & edge cases: empty ids, invalid args, no user turn (only system turns before last_turn),
    //     turn_token at last_turn - 1, degenerate ids[0] == ids[1] == turn_token, last_turn > ids.size()
    {
        check(root_checkpoint_boundary({}, 100, IM_START, MIN_ROOT, true) == -1, "empty ids -> -1");

        std::vector<int64_t> only_sys;
        append_turn(only_sys, SYS, 13);
        append_turn(only_sys, SYS, 4000);
        const int64_t last_turn = append_gen_header(only_sys);
        check(root_checkpoint_boundary(only_sys, last_turn, IM_START, MIN_ROOT, true) == -1,
              "only system turns before last_turn -> -1 (turn_at handles last_turn)");
        check(root_checkpoint_boundary(only_sys, -1, IM_START, MIN_ROOT, true) == -1, "last_turn == -1 -> -1");
        check(root_checkpoint_boundary(only_sys, 0, IM_START, MIN_ROOT, true) == -1, "last_turn == 0 -> -1");
        check(root_checkpoint_boundary(only_sys, 1, IM_START, MIN_ROOT, true) == -1, "last_turn == 1 -> -1");
        check(root_checkpoint_boundary(only_sys, last_turn, -1, MIN_ROOT, true) == -1, "turn_token < 0 -> -1");
        check(root_checkpoint_boundary(only_sys, last_turn, IM_START, 0, true) == -1, "min_root == 0 -> -1");
        check(root_checkpoint_boundary(only_sys, last_turn, IM_START, -10, true) == -1, "min_root < 0 -> -1");

        // turn_token at last_turn - 1: must NOT read ids[last_turn]
        std::vector<int64_t> tail_tok(3000, FILL);
        tail_tok[0] = IM_START;
        tail_tok[1] = SYS;
        tail_tok[2999] = IM_START;
        check(root_checkpoint_boundary(tail_tok, 3000, IM_START, MIN_ROOT, true) == 2999,
              "turn_token at last_turn - 1 does not read OOB and returns 2999");
        // last_turn > ids.size() is clamped safely
        check(root_checkpoint_boundary(tail_tok, 99999, IM_START, MIN_ROOT, true) == 2999,
              "last_turn > ids.size() clamped safely");

        // Degenerate ids[0] == ids[1] == turn_token
        std::vector<int64_t> deg(3000, FILL);
        deg[0] = IM_START;
        deg[1] = IM_START;
        deg[2500] = IM_START;
        deg[2501] = USER;
        check(root_checkpoint_boundary(deg, 2900, IM_START, MIN_ROOT, true) == -1,
              "degenerate ids[0] == ids[1] == turn_token disables merge and breaks at i=1 (-1)");
    }

    // 12. Retention audit: when root_at (19930) > prompt_cache_every (16384), pruning unpinned pre-root
    //     periodic checkpoints promotes root_at to checks[0] so conv_cache pins 19930 across 20+ turns!
    {
        check(should_prune_pre_root_checkpoint(16384, false, 19930, true) == true,
              "unpinned periodic checkpoint < root_at is pruned");
        check(should_prune_pre_root_checkpoint(8192, true, 19930, true) == false,
              "explicitly pinned checkpoint < root_at is preserved");
        check(should_prune_pre_root_checkpoint(19930, false, 19930, true) == false,
              "root_at itself is never pruned");
        check(should_prune_pre_root_checkpoint(20145, false, 19930, true) == false,
              "post-root checkpoint is never pruned");
        check(should_prune_pre_root_checkpoint(16384, false, 19930, false) == false,
              "opt-out multi_sys=false never prunes pre-root checkpoints");
        check(should_prune_pre_root_checkpoint(16384, false, -1, true) == false,
              "no root_at (-1) never prunes");

        // Simulate a 20-turn coding-agent conversation starting with periodic checkpoint 16384 + root_at 19930
        // under BOTH default LRU eviction_victim AND spread_victim with cap = 6 (--prompt-cache 6):
        for (bool spread : {false, true}) {
            struct Ck { int64_t len; uint64_t stamp; bool pinned; };
            std::vector<Ck> chain = {
                {16384, 1, false},   // periodic checkpoint fired during read_part(0, 19930)
                {19930, 2, false},   // root_at just saved
            };
            chain.erase(std::remove_if(chain.begin(), chain.end(), [](const Ck& k) {
                return should_prune_pre_root_checkpoint(k.len, k.pinned, 19930, true);
            }), chain.end());
            check(chain.size() == 1 && chain[0].len == 19930,
                  "after pre-root prune, root_at (19930) sits at checks[0]");

            uint64_t clock = 2;
            constexpr int64_t cap = 6;
            for (int turn = 1; turn <= 20; ++turn) {
                chain.push_back({19930 + turn * 250, ++clock, false});
                while (static_cast<int64_t>(chain.size()) > cap) {
                    std::vector<int64_t> lens;
                    std::vector<uint64_t> stamps;
                    for (const auto& k : chain) { lens.push_back(k.len); stamps.push_back(k.stamp); }
                    const size_t v = spread
                        ? strata::program::conv_cache::spread_victim(lens.data(), stamps.data(), chain.size(), cap, nullptr, nullptr)
                        : strata::program::conv_cache::eviction_victim(stamps.data(), chain.size(), cap, nullptr, nullptr);
                    chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(v));
                }
            }
            check(chain[0].len == 19930,
                  spread ? "spread_victim keeps root_at=19930 pinned at checks[0] after 20 turns"
                         : "eviction_victim keeps root_at=19930 pinned at checks[0] after 20 turns");
        }
    }

    std::printf("root_boundary_test OK (%d checks)\n", g_checks);
    return 0;
}
