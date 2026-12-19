// src/program/prefill_yield.hpp - Prefill yielding beside actively decoding batch slots:
//
// Two modes, both opt-in and zero-overhead when off or when no other slot is decoding (P=1):
//   1. Legacy token-budgeted mode (`STRATA_PREFILL_YIELD_TOKENS=N` / `--prefill-yield-tokens N`, or
//      `STRATA_PREFILL_YIELD_MODE=tokens`): a prompt read beside decoding writer slots goes in sub-pieces of N tokens
//      (rounded onto the chunk grid), and between two sub-pieces every active writer runs one decode step
//      (token-budgeted, not timed).  `STRATA_PREFILL_YIELD_TOKENS_EXACT=1` keeps whole grid chunks only and stays off
//      where the read lends expert slots.
//   2. Whole-chunk boundary / wait-aware mode (`STRATA_PREFILL_YIELD_MODE=chunk`):
//      - Keeps prefill at full native chunks (no sub-chunk slicing inside a borrowed chunk, preserving MoE expert
//        grouping and preventing repeated PCIe re-streaming of lent experts).
//      - When borrowing expert slots beside active decoding writers, caps the concurrent-writer prefill loan chunk to
//        `STRATA_PREFILL_YIELD_CHUNK` (default 4096 tokens, 0 = uncapped native chunk; P=1 / idle P=2 stays uncapped).
//        On GPUs where `--prefill auto` picks 16K–32K chunks (e.g. MI50 gfx906 32K = ~14.5 s chunk, ~9.8 GiB loan),
//        capping concurrent-writer chunks to 4096 keeps each chunk ~1.8–2.0 s, cuts lent experts ~5x so yielded decode
//        steps keep >90% VRAM hits, and cuts end-of-prefill refill time ~5x.
//      - Yields only at completed chunk boundaries when at least one active writer slot is waiting and elapsed time
//        since the start of prefill / previous yield reaches `STRATA_PREFILL_YIELD_MIN_WAIT_MS` (default 0 ms), or
//        immediately when a waiting slot has received `BSTOP` so cancellation settles without delay.
//      - Runs `STRATA_PREFILL_YIELD_STEPS` decode rounds per yield (default 2 in chunk mode so buffered special/UTF-8
//        tokens cannot suppress SSE emission for a full extra chunk; 1 in legacy token mode; clamped to [1, 64]).
//      - At segment end (`q == b0`) in chunk mode, yields once before checkpoint/refill/admission if waiting elapsed
//        >= max(min_wait_ms, kEndYieldMinWaitMs), avoiding stacking refill latency onto the last chunk's ITL.
//   - `STRATA_PREFILL_YIELD_MODE=off` (or `0`/`none`/`false`): explicit opt-out kill switch overriding all yield flags.
//
// Header-only: all policy rules are pure arithmetic, wired in `engine/src/program/generate.cpp`.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program::prefill_yield {

inline constexpr int64_t kDefaultChunkCap = 4096;
inline constexpr int64_t kMinChunkCap = 256;
inline constexpr int kDefaultChunkSteps = 2;
inline constexpr int kMaxDecodeSteps = 64;
inline constexpr double kEndYieldMinWaitMs = 250.0;

enum class Mode {
    Auto = 0,    ///< Unset: backward-compatible default (legacy token mode iff tokens > 0, else off)
    Off = 1,     ///< Explicit opt-out kill switch (disables both chunk and token modes)
    Tokens = 2,  ///< Legacy sub-chunk token-budgeted mode
    Chunk = 3,   ///< Whole-chunk boundary / wait-aware mode (no sub-chunk slicing)
};

namespace detail {

inline bool ascii_ieq(const char* a, const char* b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = (unsigned char) *a++;
        const unsigned char cb = (unsigned char) *b++;
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return *a == '\0' && *b == '\0';
}

inline int64_t align_chunk_cap(int64_t v) {
    if (v <= 0) return 0;
    const int64_t aligned = (v / kMinChunkCap) * kMinChunkCap;
    return aligned >= kMinChunkCap ? aligned : kMinChunkCap;
}

}  // namespace detail

/// Parse `STRATA_PREFILL_YIELD_MODE`:
///   unset / "" -> Auto (legacy behavior); "off"/"0"/"none"/"false" -> Off;
///   "tokens"/"token"/"subchunk" -> Tokens; "chunk"/"chunks"/"whole"/"1" -> Chunk;
///   unrecognized strings -> Auto (safe fallback).
inline Mode mode_setting(const char* env) {
    if (env == nullptr || env[0] == '\0') return Mode::Auto;
    if (detail::ascii_ieq(env, "0") || detail::ascii_ieq(env, "off") || detail::ascii_ieq(env, "none") ||
        detail::ascii_ieq(env, "false"))
        return Mode::Off;
    if (detail::ascii_ieq(env, "chunk") || detail::ascii_ieq(env, "chunks") || detail::ascii_ieq(env, "whole") ||
        detail::ascii_ieq(env, "1"))
        return Mode::Chunk;
    if (detail::ascii_ieq(env, "tokens") || detail::ascii_ieq(env, "token") || detail::ascii_ieq(env, "subchunk"))
        return Mode::Tokens;
    return Mode::Auto;
}

/// Resolve the active runtime mode from the configured mode and legacy token budget.
inline Mode effective_mode(Mode configured, int64_t tokens) {
    switch (configured) {
        case Mode::Off: return Mode::Off;
        case Mode::Chunk: return Mode::Chunk;
        case Mode::Tokens:
        case Mode::Auto: return tokens > 0 ? Mode::Tokens : Mode::Off;
    }
    return Mode::Off;
}

/// The effective N: `--prefill-yield-tokens` when given (cli >= 0), else STRATA_PREFILL_YIELD_TOKENS when set, else 512
/// when STRATA_Q4_ARCH=1 (arch_env non-zero), else 0 (off).  Anything below 0 (or not a number) is 0.
inline int64_t tokens_setting(int64_t cli, const char* env, const char* arch_env = nullptr) {
    if (cli >= 0) return cli;
    if (env != nullptr && env[0] != '\0') {
        const long long v = std::atoll(env);
        return v > 0 ? (int64_t) v : 0;
    }
    if (arch_env != nullptr && arch_env[0] != '\0' && std::atoi(arch_env) != 0) return 512;
    return 0;
}

/// STRATA_PREFILL_YIELD_TOKENS_EXACT=1 (any non-zero number): the exact form.
inline bool exact_setting(const char* env) { return env != nullptr && std::atoi(env) != 0; }

/// Parse `STRATA_PREFILL_YIELD_CHUNK`: max native chunk cap in Mode::Chunk beside active writers.
///   unset / "" / invalid -> kDefaultChunkCap (4096);
///   "0" / negative / "off" / "none" / "full" -> 0 (uncapped: keep full native prefill chunk);
///   positive integer -> rounded down to a multiple of 256 (at least 256).
inline int64_t chunk_cap_setting(const char* env) {
    if (env == nullptr || env[0] == '\0') return kDefaultChunkCap;
    if (detail::ascii_ieq(env, "off") || detail::ascii_ieq(env, "none") || detail::ascii_ieq(env, "full")) return 0;
    char* end = nullptr;
    const long long v = std::strtoll(env, &end, 10);
    if (end == env || *end != '\0') return kDefaultChunkCap;
    return v <= 0 ? 0 : detail::align_chunk_cap((int64_t) v);
}

/// Parse `STRATA_PREFILL_YIELD_MIN_WAIT_MS`: minimum elapsed ms since segment start / previous yield before yielding
/// at a completed chunk boundary in Mode::Chunk (unset / <= 0 / invalid -> 0.0).
inline double min_wait_ms_setting(const char* env) {
    if (env == nullptr || env[0] == '\0') return 0.0;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (end == env || *end != '\0' || !std::isfinite(v) || v <= 0.0) return 0.0;
    return v;
}

/// Parse `STRATA_PREFILL_YIELD_STEPS`: decode rounds executed per yield.
/// Defaults to kDefaultChunkSteps (2) in Mode::Chunk and 1 otherwise; clamped to [1, kMaxDecodeSteps].
inline int decode_steps_setting(const char* env, Mode eff_mode) {
    const int def = eff_mode == Mode::Chunk ? kDefaultChunkSteps : 1;
    if (env == nullptr || env[0] == '\0') return def;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v <= 0) return def;
    return (int) std::min<long>(v, kMaxDecodeSteps);
}

/// The largest divisor of `grid` that is at most `n` (at least 1).
inline int64_t grid_divisor_at_most(int64_t grid, int64_t n) {
    grid = std::max<int64_t>(grid, 1);
    n = std::max<int64_t>(n, 1);
    if (n >= grid) return grid;
    for (int64_t d = n; d > 1; --d)
        if (grid % d == 0) return d;
    return 1;
}

/// What the read looks like when it starts (or after a sub-piece).
struct ReadState {
    int64_t tokens = 0;                     ///< N (tokens_setting); <= 0: off
    bool exact = false;                     ///< STRATA_PREFILL_YIELD_TOKENS_EXACT
    bool writers = false;                   ///< at least one slot is decoding beside this read
    bool text_only = true;                  ///< no picture in the request (pictures are read the usual way)
    bool other_concurrent = false;          ///< a concurrent-read mode runs this read instead (STRATA_BATCH_CONCURRENT_READ)
    bool lends_experts = false;             ///< the read borrows expert cache slots (no --no-prefill-borrow): the windows
                                            ///< between sub-pieces compute those experts on the CPU
    int64_t grid = 1;                       ///< the read's chunk: the plan's chunk, else the buffers' chunk
    Mode mode = Mode::Auto;                 ///< STRATA_PREFILL_YIELD_MODE (Auto keeps legacy token-budget behavior)
    int64_t chunk_cap = kDefaultChunkCap;   ///< Mode::Chunk max chunk cap (0 = uncapped native grid)
};

/// Concurrent-writer loan chunk cap for `lend()` in Mode::Chunk (0 = no cap, keep full native chunk).
/// Guarantees 0 change for single-stream (writers == false), non-text reads, concurrent-read modes, and legacy modes.
inline int64_t loan_cap(const ReadState& s, int64_t max_chunk) {
    if (effective_mode(s.mode, s.tokens) != Mode::Chunk) return 0;
    if (!s.writers || !s.text_only || s.other_concurrent) return 0;
    if (s.chunk_cap <= 0 || max_chunk <= 0) return 0;
    return std::min(max_chunk, detail::align_chunk_cap(s.chunk_cap));
}

/// Tokens of each piece, or 0 for "not this read: the usual path".
/// - Mode::Chunk: keeps whole native chunks (`grid`) when borrowing experts (no sub-chunk slicing); on owned buffers
///   (`!lends_experts`) with an explicit smaller `chunk_cap`, uses the largest divisor of `grid` <= `chunk_cap`.
/// - Mode::Tokens (legacy): sub-pieces of N tokens on the grid; exact stays off where lent experts would be seen.
inline int64_t sub_piece(const ReadState& s) {
    const Mode eff = effective_mode(s.mode, s.tokens);
    if (eff == Mode::Off || !s.writers || !s.text_only || s.other_concurrent) return 0;
    const int64_t g = std::max<int64_t>(s.grid, 1);
    if (eff == Mode::Chunk) {
        if (!s.lends_experts && s.chunk_cap > 0 && s.chunk_cap < g) return grid_divisor_at_most(g, s.chunk_cap);
        return g;
    }
    if (s.tokens <= 0) return 0;
    if (s.exact && s.lends_experts) return 0;
    if (s.tokens >= g) return s.tokens / g * g;   // whole grid chunks (rounded down)
    return s.exact ? g : grid_divisor_at_most(g, s.tokens);
}

/// Whether a completed piece boundary should yield to decoding writer slots right now.
///   eff_mode: effective_mode(...)
///   writers:  at least one slot is still actively decoding (`batch_on()`)
///   at_end:   this piece reached the end of the segment (`q >= b0`)
///   wait_ms:  elapsed ms since the start of the read or the previous yield
///   min_wait_ms: STRATA_PREFILL_YIELD_MIN_WAIT_MS
///   stopping: at least one active writer slot received `BSTOP` and is waiting to finish/cancel
inline bool should_yield(Mode eff_mode, bool writers, bool at_end, double wait_ms, double min_wait_ms,
                         bool stopping = false) {
    if (!writers || eff_mode == Mode::Off) return false;
    if (eff_mode == Mode::Tokens) return !at_end;
    if (stopping) return true;
    const double floor_ms = std::max(0.0, min_wait_ms);
    if (!at_end) return wait_ms >= floor_ms;
    return wait_ms >= std::max(floor_ms, kEndYieldMinWaitMs);
}

/// Whether `q` (a sub-piece end) is on the grid of a segment that starts at `a0` (a BYIELD is looked at only there).
inline bool on_grid(int64_t a0, int64_t q, int64_t grid) {
    grid = std::max<int64_t>(grid, 1);
    return q >= a0 && (q - a0) % grid == 0;
}

/// The end of the next sub-piece of [q, b0) (piece > 0).
inline int64_t piece_end(int64_t q, int64_t b0, int64_t piece) { return std::min(b0, q + std::max<int64_t>(piece, 1)); }

/// One decode round on the pipelined slot groups: every group active at the start owes one window; the round is over
/// when each of them was seen in flight (started) or went idle.  The caller pumps (may start) until done(), then
/// drains the pipeline.  A guard ends a round that cannot finish (nothing in flight for kIdleLimit pumps in a row: no
/// owing group can start), so the read never waits forever.
struct PipedRound {
    static constexpr int kIdleLimit = 64;
    std::vector<char> owe;
    int idle = 0;
    bool stuck = false;

    explicit PipedRound(size_t groups) : owe(groups, 0) {}

    /// Mark the groups that owe a window (active: group_active(gi)).
    template <class Active>
    void start(Active active) {
        for (size_t g = 0; g < owe.size(); ++g) owe[g] = active((int) g) ? 1 : 0;
    }

    /// After one pump: settle what it started.  Returns true when the round is over.
    template <class Inflight, class Active>
    bool after_pump(Inflight inflight, Active active, bool any_inflight) {
        bool left = false;
        for (size_t g = 0; g < owe.size(); ++g) {
            if (!owe[g]) continue;
            if (inflight((int) g) || !active((int) g)) owe[g] = 0;
            else left = true;
        }
        if (!left) return true;
        idle = any_inflight ? 0 : idle + 1;
        if (idle >= kIdleLimit) {
            stuck = true;
            return true;
        }
        return false;
    }

    bool owes_any() const {
        for (char c : owe)
            if (c) return true;
        return false;
    }
};

/// strata-q4-lite: the tokens of one prompt pass (its buffers hold cfg.chunk rows) - `chunk` when the switch is off,
/// no slot decodes, or N is not below the chunk; else the sub-piece (the exact form keeps the chunk).
inline int q4_pass_tokens(int chunk, int64_t tokens, bool exact, bool writers) {
    chunk = std::max(chunk, 1);
    ReadState s;
    s.tokens = tokens;
    s.exact = exact;
    s.writers = writers;
    s.grid = chunk;
    const int64_t p = sub_piece(s);
    return p > 0 && p < chunk ? (int) p : chunk;
}

}  // namespace strata::program::prefill_yield
