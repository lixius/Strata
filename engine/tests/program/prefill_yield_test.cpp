// tests/program/prefill_yield_test.cpp - the rules of STRATA_PREFILL_YIELD_TOKENS (src/program/prefill_yield.hpp).
// Plain asserts-style checks; builds with MSVC and GCC, no other dependency.
#include "../../src/program/prefill_yield.hpp"

#include <cstdio>
#include <vector>

namespace py = strata::program::prefill_yield;

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

static py::ReadState st(int64_t tokens, bool writers, int64_t grid, bool exact = false) {
    py::ReadState s;
    s.tokens = tokens;
    s.writers = writers;
    s.grid = grid;
    s.exact = exact;
    return s;
}

int main() {
    // the setting: the CLI wins when given, else the env, else off; junk and negatives are off
    CHECK(py::tokens_setting(-1, nullptr) == 0);
    CHECK(py::tokens_setting(-1, "") == 0);
    CHECK(py::tokens_setting(-1, "512") == 512);
    CHECK(py::tokens_setting(-1, "-3") == 0);
    CHECK(py::tokens_setting(-1, "abc") == 0);
    CHECK(py::tokens_setting(0, "512") == 0);     // --prefill-yield-tokens 0 turns an env setting off
    CHECK(py::tokens_setting(256, "512") == 256);
    CHECK(py::tokens_setting(-1, nullptr, nullptr) == 0);
    CHECK(py::tokens_setting(-1, nullptr, "0") == 0);
    CHECK(py::tokens_setting(-1, nullptr, "1") == 512);   // STRATA_Q4_ARCH=1 defaults to 512
    CHECK(py::tokens_setting(-1, "0", "1") == 0);         // explicit STRATA_PREFILL_YIELD_TOKENS=0 overrides STRATA_Q4_ARCH=1
    CHECK(py::tokens_setting(0, nullptr, "1") == 0);      // explicit CLI 0 overrides STRATA_Q4_ARCH=1
    CHECK(!py::exact_setting(nullptr));
    CHECK(!py::exact_setting("0"));
    CHECK(py::exact_setting("1"));

    // off: unset / 0, no writer, a picture, another concurrent read -> the usual path (0)
    CHECK(py::sub_piece(st(0, true, 2048)) == 0);
    CHECK(py::sub_piece(st(-5, true, 2048)) == 0);
    CHECK(py::sub_piece(st(512, false, 2048)) == 0);   // no writer beside the read: exactly as today
    {
        py::ReadState s = st(512, true, 2048);
        s.text_only = false;
        CHECK(py::sub_piece(s) == 0);
        s = st(512, true, 2048);
        s.other_concurrent = true;
        CHECK(py::sub_piece(s) == 0);
    }
    // whole grid chunks: rounded down, the same chunks as one run (both forms)
    CHECK(py::sub_piece(st(512, true, 512)) == 512);
    CHECK(py::sub_piece(st(1000, true, 512)) == 512);
    CHECK(py::sub_piece(st(4096, true, 2048)) == 4096);
    CHECK(py::sub_piece(st(5000, true, 2048, true)) == 4096);
    CHECK(py::sub_piece(st(512, true, 512, true)) == 512);
    // below one grid chunk: exact keeps the chunk, fast takes the largest divisor <= N
    CHECK(py::sub_piece(st(512, true, 2048, true)) == 2048);
    CHECK(py::sub_piece(st(512, true, 2048)) == 512);
    CHECK(py::sub_piece(st(600, true, 2048)) == 512);
    CHECK(py::sub_piece(st(100, true, 2048)) == 64);
    CHECK(py::sub_piece(st(1000, true, 3072)) == 768);
    CHECK(py::sub_piece(st(7, true, 4096)) == 4);
    CHECK(py::sub_piece(st(1, true, 4096)) == 1);
    CHECK(py::sub_piece(st(512, true, 0)) == 512);   // grid 0 is taken as 1
    // the exact form stays off where the windows between pieces would see lent experts; the fast form does not
    {
        py::ReadState s = st(512, true, 512, true);
        s.lends_experts = true;
        CHECK(py::sub_piece(s) == 0);
        s.exact = false;
        CHECK(py::sub_piece(s) == 512);
    }
    // every piece of every setting tiles the grid: each grid boundary is a piece boundary
    for (int64_t g : {256, 512, 1024, 2048, 3072, 4096})
        for (int64_t n : {1, 16, 100, 333, 512, 600, 2048, 5000})
            for (bool ex : {false, true}) {
                const int64_t p = py::sub_piece(st(n, true, g, ex));
                CHECK(p > 0);
                CHECK(p % g == 0 || g % p == 0);
                if (n >= g) CHECK(p % g == 0 && p <= n);
                if (ex) CHECK(p % g == 0);
                if (!ex && n < g) CHECK(p <= n);
            }

    CHECK(py::grid_divisor_at_most(2048, 5000) == 2048);
    CHECK(py::grid_divisor_at_most(2048, 1000) == 512);
    CHECK(py::grid_divisor_at_most(2047, 1000) == 89);   // 2047 = 23 * 89
    CHECK(py::grid_divisor_at_most(97, 50) == 1);        // a prime
    CHECK(py::grid_divisor_at_most(0, 0) == 1);

    CHECK(py::on_grid(0, 0, 512));
    CHECK(py::on_grid(100, 612, 512));
    CHECK(!py::on_grid(100, 600, 512));
    CHECK(!py::on_grid(100, 50, 512));
    CHECK(py::piece_end(0, 45000, 512) == 512);
    CHECK(py::piece_end(44800, 45000, 512) == 45000);

    // a 45K read in 512-token pieces from 0: 88 pieces, 87 decode rounds between them
    {
        int pieces = 0, rounds = 0;
        for (int64_t q = 0, b0 = 45000; q < b0;) {
            q = py::piece_end(q, b0, 512);
            ++pieces;
            if (q < b0) ++rounds;
        }
        CHECK(pieces == 88);
        CHECK(rounds == 87);
    }

    // the pipelined round: 3 groups, groups 0 and 2 active; each starts once, then the round is over
    {
        py::PipedRound r(3);
        std::vector<bool> active = {true, false, true}, inflight = {false, false, false};
        auto act = [&](int g) { return (bool) active[(size_t) g]; };
        auto fly = [&](int g) { return (bool) inflight[(size_t) g]; };
        r.start(act);
        CHECK(r.owes_any());
        CHECK(!r.owe[1]);
        inflight[0] = true;   // the first pump starts group 0
        CHECK(!r.after_pump(fly, act, true));
        inflight[0] = false;  // group 0 finished; group 2 not started yet
        CHECK(!r.after_pump(fly, act, false));
        inflight[2] = true;   // group 2 starts
        CHECK(r.after_pump(fly, act, true));
        CHECK(!r.stuck);
        CHECK(!r.owes_any());
    }
    // a group that goes idle (its slots finished) owes nothing
    {
        py::PipedRound r(2);
        std::vector<bool> active = {true, true}, inflight = {false, false};
        auto act = [&](int g) { return (bool) active[(size_t) g]; };
        auto fly = [&](int g) { return (bool) inflight[(size_t) g]; };
        r.start(act);
        inflight[0] = true;
        CHECK(!r.after_pump(fly, act, true));
        active[1] = false;
        CHECK(r.after_pump(fly, act, true));
        CHECK(!r.stuck);
    }
    // no group active: the round is over at once (no extra window)
    {
        py::PipedRound r(2);
        auto act = [](int) { return false; };
        auto fly = [](int) { return false; };
        r.start(act);
        CHECK(!r.owes_any());
        CHECK(r.after_pump(fly, act, false));
    }
    // a group that cannot start: the guard ends the round after kIdleLimit idle pumps
    {
        py::PipedRound r(1);
        auto act = [](int) { return true; };
        auto fly = [](int) { return false; };
        r.start(act);
        int pumps = 0;
        while (!r.after_pump(fly, act, false)) ++pumps;
        CHECK(r.stuck);
        CHECK(pumps == py::PipedRound::kIdleLimit - 1);
    }

    // strata-q4-lite: a pass never holds more than the chunk; off / no writer / exact keep the chunk
    CHECK(py::q4_pass_tokens(2048, 0, false, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, false, false) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, true, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 512, false, true) == 512);
    CHECK(py::q4_pass_tokens(2048, 4096, false, true) == 2048);
    CHECK(py::q4_pass_tokens(2048, 600, false, true) == 512);
    CHECK(py::q4_pass_tokens(0, 512, false, true) == 1);

    // ---- Stage Q4-14: STRATA_PREFILL_YIELD_MODE=chunk (whole-chunk boundary / wait-aware yield) ----
    // mode_setting & effective_mode: backward-compatible Auto, explicit Off kill switch, Tokens, Chunk
    CHECK(py::mode_setting(nullptr) == py::Mode::Auto);
    CHECK(py::mode_setting("") == py::Mode::Auto);
    CHECK(py::mode_setting("0") == py::Mode::Off);
    CHECK(py::mode_setting("off") == py::Mode::Off);
    CHECK(py::mode_setting("OFF") == py::Mode::Off);
    CHECK(py::mode_setting("none") == py::Mode::Off);
    CHECK(py::mode_setting("false") == py::Mode::Off);
    CHECK(py::mode_setting("chunk") == py::Mode::Chunk);
    CHECK(py::mode_setting("CHUNK") == py::Mode::Chunk);
    CHECK(py::mode_setting("chunks") == py::Mode::Chunk);
    CHECK(py::mode_setting("whole") == py::Mode::Chunk);
    CHECK(py::mode_setting("1") == py::Mode::Chunk);
    CHECK(py::mode_setting("tokens") == py::Mode::Tokens);
    CHECK(py::mode_setting("token") == py::Mode::Tokens);
    CHECK(py::mode_setting("subchunk") == py::Mode::Tokens);
    CHECK(py::mode_setting("unknown_val") == py::Mode::Auto);

    CHECK(py::effective_mode(py::Mode::Auto, 0) == py::Mode::Off);
    CHECK(py::effective_mode(py::Mode::Auto, 512) == py::Mode::Tokens);
    CHECK(py::effective_mode(py::Mode::Off, 512) == py::Mode::Off);      // explicit Off overrides tokens/STRATA_Q4_ARCH
    CHECK(py::effective_mode(py::Mode::Tokens, 0) == py::Mode::Off);
    CHECK(py::effective_mode(py::Mode::Tokens, 1024) == py::Mode::Tokens);
    CHECK(py::effective_mode(py::Mode::Chunk, 0) == py::Mode::Chunk);
    CHECK(py::effective_mode(py::Mode::Chunk, 512) == py::Mode::Chunk);  // chunk mode ignores legacy token budget

    // chunk_cap_setting: default 4096, explicit 0/off/none/full disables cap, positive rounds down to 256 grid
    CHECK(py::chunk_cap_setting(nullptr) == py::kDefaultChunkCap);
    CHECK(py::chunk_cap_setting("") == py::kDefaultChunkCap);
    CHECK(py::chunk_cap_setting("abc") == py::kDefaultChunkCap);
    CHECK(py::chunk_cap_setting("4096x") == py::kDefaultChunkCap);
    CHECK(py::chunk_cap_setting("0") == 0);
    CHECK(py::chunk_cap_setting("-1") == 0);
    CHECK(py::chunk_cap_setting("off") == 0);
    CHECK(py::chunk_cap_setting("none") == 0);
    CHECK(py::chunk_cap_setting("FULL") == 0);
    CHECK(py::chunk_cap_setting("2048") == 2048);
    CHECK(py::chunk_cap_setting("4096") == 4096);
    CHECK(py::chunk_cap_setting("3000") == 2816);   // 11 * 256
    CHECK(py::chunk_cap_setting("100") == 256);     // floored to kMinChunkCap

    // min_wait_ms_setting: unset / <=0 / non-finite -> 0.0
    CHECK(py::min_wait_ms_setting(nullptr) == 0.0);
    CHECK(py::min_wait_ms_setting("") == 0.0);
    CHECK(py::min_wait_ms_setting("0") == 0.0);
    CHECK(py::min_wait_ms_setting("-50") == 0.0);
    CHECK(py::min_wait_ms_setting("abc") == 0.0);
    CHECK(py::min_wait_ms_setting("100ms") == 0.0);
    CHECK(py::min_wait_ms_setting("nan") == 0.0);
    CHECK(py::min_wait_ms_setting("inf") == 0.0);
    CHECK(py::min_wait_ms_setting("500") == 500.0);
    CHECK(py::min_wait_ms_setting("125.5") == 125.5);

    // decode_steps_setting: defaults to 2 in Chunk mode, 1 in Tokens/Off, clamped to [1, kMaxDecodeSteps]
    CHECK(py::decode_steps_setting(nullptr, py::Mode::Chunk) == py::kDefaultChunkSteps);
    CHECK(py::decode_steps_setting(nullptr, py::Mode::Tokens) == 1);
    CHECK(py::decode_steps_setting(nullptr, py::Mode::Off) == 1);
    CHECK(py::decode_steps_setting("", py::Mode::Chunk) == py::kDefaultChunkSteps);
    CHECK(py::decode_steps_setting("0", py::Mode::Chunk) == py::kDefaultChunkSteps);
    CHECK(py::decode_steps_setting("-3", py::Mode::Chunk) == py::kDefaultChunkSteps);
    CHECK(py::decode_steps_setting("bad", py::Mode::Chunk) == py::kDefaultChunkSteps);
    CHECK(py::decode_steps_setting("1", py::Mode::Chunk) == 1);
    CHECK(py::decode_steps_setting("4", py::Mode::Chunk) == 4);
    CHECK(py::decode_steps_setting("999", py::Mode::Chunk) == py::kMaxDecodeSteps);
    CHECK(py::decode_steps_setting("3", py::Mode::Tokens) == 3);

    // loan_cap: single-stream P=1 (writers=false) gets 0 (zero overhead / unchanged chunk); active writers cap 32K -> 4096
    {
        py::ReadState s;
        s.mode = py::Mode::Chunk;
        s.writers = false;
        s.lends_experts = true;
        s.chunk_cap = 4096;
        CHECK(py::loan_cap(s, 32768) == 0);   // P=1 / no active writers: keep full 32K chunk

        s.writers = true;
        CHECK(py::loan_cap(s, 32768) == 4096);
        CHECK(py::loan_cap(s, 2048) == 2048); // never inflates past max_chunk
        CHECK(py::loan_cap(s, 128) == 128);
        s.chunk_cap = 2048;
        CHECK(py::loan_cap(s, 32768) == 2048);
        s.chunk_cap = 0;
        CHECK(py::loan_cap(s, 32768) == 0);   // explicit uncapped chunk mode
        s.chunk_cap = 4096;
        s.text_only = false;
        CHECK(py::loan_cap(s, 32768) == 0);
        s.text_only = true;
        s.other_concurrent = true;
        CHECK(py::loan_cap(s, 32768) == 0);
        s.other_concurrent = false;
        s.mode = py::Mode::Auto;
        s.tokens = 512;
        CHECK(py::loan_cap(s, 32768) == 0);   // legacy token mode does not change loan sizing
        s.mode = py::Mode::Off;
        CHECK(py::loan_cap(s, 32768) == 0);
    }

    // sub_piece in Mode::Chunk: whole native chunks intact (no sub-chunk slicing on borrowed buffers), 0 on P=1 / Off
    {
        py::ReadState s;
        s.mode = py::Mode::Chunk;
        s.writers = false;
        s.lends_experts = true;
        s.grid = 4096;
        CHECK(py::sub_piece(s) == 0);         // P=1: zero overhead, usual path

        s.writers = true;
        CHECK(py::sub_piece(s) == 4096);      // exact native chunk
        s.grid = 2048;
        CHECK(py::sub_piece(s) == 2048);
        s.tokens = 512;                       // legacy token value does NOT sub-slice chunk mode!
        s.grid = 4096;
        CHECK(py::sub_piece(s) == 4096);
        s.chunk_cap = 1024;                   // borrowed buffers: still keeps full native grid (no sub-slicing!)
        CHECK(py::sub_piece(s) == 4096);

        // owned buffers (!lends_experts): honors chunk_cap cleanly on grid divisors, keeps full grid when uncapped
        s.lends_experts = false;
        s.grid = 8192;
        s.chunk_cap = 4096;
        CHECK(py::sub_piece(s) == 4096);
        CHECK(8192 % py::sub_piece(s) == 0);
        s.chunk_cap = 0;
        CHECK(py::sub_piece(s) == 8192);
        s.chunk_cap = 4096;
        s.grid = 2048;
        CHECK(py::sub_piece(s) == 2048);

        // non-text, other concurrent, explicit Off -> 0
        s.text_only = false;
        CHECK(py::sub_piece(s) == 0);
        s.text_only = true;
        s.other_concurrent = true;
        CHECK(py::sub_piece(s) == 0);
        s.other_concurrent = false;
        s.mode = py::Mode::Off;
        s.tokens = 512;
        CHECK(py::sub_piece(s) == 0);
    }

    // should_yield: wait-aware gating, end-of-segment refill protection, BSTOP immediate wakeup, legacy Tokens compat
    CHECK(!py::should_yield(py::Mode::Off, true, false, 5000.0, 0.0));
    CHECK(!py::should_yield(py::Mode::Chunk, false, false, 5000.0, 0.0));
    CHECK(!py::should_yield(py::Mode::Chunk, false, false, 5000.0, 0.0, true));
    // legacy Tokens: strictly token-budgeted (!at_end), never yields at segment end
    CHECK(py::should_yield(py::Mode::Tokens, true, false, 0.0, 10000.0));
    CHECK(!py::should_yield(py::Mode::Tokens, true, true, 10000.0, 0.0));
    // Chunk mode with min_wait_ms = 0: always yields at intermediate boundaries; at end requires >= kEndYieldMinWaitMs
    CHECK(py::should_yield(py::Mode::Chunk, true, false, 0.0, 0.0));
    CHECK(py::should_yield(py::Mode::Chunk, true, false, 1800.0, 0.0));
    CHECK(!py::should_yield(py::Mode::Chunk, true, true, 150.0, 0.0));                  // short tail skips redundant end yield
    CHECK(py::should_yield(py::Mode::Chunk, true, true, py::kEndYieldMinWaitMs, 0.0)); // full final chunk yields before refill
    // Chunk mode with min_wait_ms = 1000: gates intermediate & end yields until elapsed >= 1000 ms
    CHECK(!py::should_yield(py::Mode::Chunk, true, false, 550.0, 1000.0));
    CHECK(!py::should_yield(py::Mode::Chunk, true, false, 999.9, 1000.0));
    CHECK(py::should_yield(py::Mode::Chunk, true, false, 1000.0, 1000.0));
    CHECK(!py::should_yield(py::Mode::Chunk, true, true, 500.0, 1000.0));
    CHECK(py::should_yield(py::Mode::Chunk, true, true, 1200.0, 1000.0));
    // BSTOP pending (stopping=true): bypasses min_wait_ms and end floor so cancelled writer settles immediately
    CHECK(py::should_yield(py::Mode::Chunk, true, false, 10.0, 5000.0, true));
    CHECK(py::should_yield(py::Mode::Chunk, true, true, 10.0, 5000.0, true));

    // Simulated chunk-mode schedule: 33,000-token prompt on 32K-capable GPU with 4096 cap (8 full chunks + 232-tok tail)
    {
        py::ReadState s;
        s.mode = py::Mode::Chunk;
        s.writers = true;
        s.lends_experts = true;
        s.chunk_cap = 4096;
        const int64_t capped = py::loan_cap(s, 32768);
        CHECK(capped == 4096);
        s.grid = capped;
        const int64_t piece = py::sub_piece(s);
        CHECK(piece == 4096);
        int pieces = 0, yields = 0;
        for (int64_t q = 0, b0 = 33000; q < b0;) {
            const int64_t r = py::piece_end(q, b0, piece);
            const double chunk_ms = (double) (r - q) * 0.46;   // ~1884 ms per 4096 chunk, ~107 ms for 232-tok tail
            ++pieces;
            q = r;
            const bool at_end = q >= b0;
            if (!at_end) CHECK(py::on_grid(0, q, s.grid));
            if (py::should_yield(py::Mode::Chunk, true, at_end, chunk_ms, 0.0)) ++yields;
        }
        CHECK(pieces == 9);
        CHECK(yields == 8);   // 8 full chunks yielded; tiny 232-tok tail (~107 ms < 250 ms) skipped redundant end yield
    }

    // Exact-multiple 32,768-token prompt (8 x 4096): yields after all 8 chunks (including end yield before refill)
    {
        int pieces = 0, yields = 0;
        for (int64_t q = 0, b0 = 32768; q < b0;) {
            const int64_t r = py::piece_end(q, b0, 4096);
            ++pieces;
            q = r;
            if (py::should_yield(py::Mode::Chunk, true, q >= b0, 1900.0, 0.0)) ++yields;
        }
        CHECK(pieces == 8);
        CHECK(yields == 8);
    }

    // MIN_WAIT_MS gating with 1024-token chunks (~550 ms each) and min_wait_ms = 1500 ms: yields every 3rd chunk
    {
        int pieces = 0, yields = 0;
        double wait_ms = 0.0;
        for (int64_t q = 0, b0 = 8192; q < b0;) {
            const int64_t r = py::piece_end(q, b0, 1024);
            ++pieces;
            q = r;
            wait_ms += 550.0;
            if (py::should_yield(py::Mode::Chunk, true, q >= b0, wait_ms, 1500.0)) {
                ++yields;
                wait_ms = 0.0;
            }
        }
        CHECK(pieces == 8);
        CHECK(yields == 2);   // chunks 3 (1650 ms) and 6 (1650 ms); chunks 7-8 accumulate 1100 ms < 1500 ms
    }

    if (fails == 0) std::printf("prefill_yield_test: ok\n");
    return fails == 0 ? 0 : 1;
}
