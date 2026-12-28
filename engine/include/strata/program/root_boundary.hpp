// include/strata/program/root_boundary.hpp - where the prompt-cache root checkpoint sits: the end of the
// leading system prompt (and tools) shared by every new conversation of the same client.
//
// Qwen4's chat template emits two (or more, with developer messages) consecutive leading `<|im_start|>system`
// turns before the first `<|im_start|>user` turn: Turn 0 holds reasoning effort (+ tools when present), and
// Turn 1+ hold the client's system / developer prompt(s).  Stopping on the FIRST `turn_token` either cut after
// tools alone (discarding the system prompt) or cut after ~13 tokens (< `--prompt-cache-root` = 2048) and
// disabled root caching completely.
//
// With `STRATA_PROMPT_CACHE_MULTI_SYS=1` (default ON; `=0` restores legacy single-turn scanning), when the
// prompt opens with `turn_token` followed by a role token (`lead_role = ids[1]`), consecutive leading turns
// that open with the exact same role token are merged into the root prefix until the first turn with a
// different role (e.g. `user`).
//
// Pure header-only (no GPU); tested by src/program/root_boundary_test.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program {

/// Parse `STRATA_PROMPT_CACHE_MULTI_SYS`: default ON (unset or empty -> true); "0" (or non-numeric false/off) -> false.
inline bool root_boundary_multi_sys_parse(const char* value) {
    return value == nullptr || value[0] == '\0' || std::atoi(value) != 0;
}

inline bool root_boundary_multi_sys_env() {
    static const bool on = root_boundary_multi_sys_parse(std::getenv("STRATA_PROMPT_CACHE_MULTI_SYS"));
    return on;
}

/// Find the token offset `root_at` (in `[min_root, last_turn)`) where the system-prompt root checkpoint should
/// be placed, or `-1` when no qualifying boundary exists.
///
/// - `multi_sys == false`: legacy behavior — breaks on the first `turn_token` in `[1, last_turn)`.
/// - `multi_sys == true`: when `ids[0] == turn_token` and `ids[1] != turn_token`, advances past any consecutive
///   leading turns whose role token (`ids[i + 1]`) matches `ids[1]`, stopping at the first `turn_token` whose
///   role differs (or that has no following token before `last_turn`).  When `ids[0] != turn_token`, falls back
///   to breaking on the first `turn_token` in `[1, last_turn)`.
inline int64_t root_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t last_turn,
                                        int64_t turn_token, int64_t min_root, bool multi_sys = true) {
    if (turn_token < 0 || min_root <= 0 || last_turn <= 1 || ids.empty()) return -1;
    const int64_t limit = std::min<int64_t>(last_turn, static_cast<int64_t>(ids.size()));
    if (limit <= min_root) return -1;
    const bool merge_lead = multi_sys && ids[0] == turn_token && ids[1] != turn_token;
    const int64_t lead_role = merge_lead ? ids[1] : -1;
    for (int64_t i = 1; i < limit; ++i) {
        if (ids[static_cast<std::size_t>(i)] != turn_token) continue;
        if (merge_lead && i + 1 < limit && ids[static_cast<std::size_t>(i + 1)] == lead_role) continue;
        return i >= min_root ? i : -1;
    }
    return -1;
}

/// When `root_at` spans past `--prompt-cache-every` (e.g. a 20K system prompt with periodic checkpoints every
/// 16K), a periodic checkpoint lands inside `[0, root_at)` BEFORE `root_at` is saved.  Because `conv_cache.hpp`
/// pins `checks[0]` as the chain's root, keeping that mid-system periodic checkpoint at index 0 would leave it
/// pinned while evicting the real `root_at` after a few turns.  Once `root_at` is saved, any unpinned earlier
/// checkpoint strictly shorter than `root_at` should be pruned so `root_at` sits at `checks[0]`.
inline bool should_prune_pre_root_checkpoint(int64_t ckpt_len, bool ckpt_pinned, int64_t root_at,
                                             bool multi_sys = true) {
    return multi_sys && root_at > 0 && !ckpt_pinned && ckpt_len < root_at;
}

}  // namespace strata::program
