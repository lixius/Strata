#include "strata/program/decode_ckpt.hpp"

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

struct FakeCkpt {
    std::vector<int32_t> ids;
    uint64_t used = 0;
    bool pinned = false;
    bool mid_decode = false;
};

FakeCkpt make_ck(int64_t len, uint64_t used, bool mid = false, bool pin = false) {
    FakeCkpt c;
    c.ids.resize(static_cast<size_t>(len));
    std::iota(c.ids.begin(), c.ids.end(), 1);
    c.used = used;
    c.mid_decode = mid;
    c.pinned = pin;
    return c;
}

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace strata::program::decode_ckpt;

    // 1. Env parsing defaults & opt-out switches.
    {
        const Config d = parse_config(nullptr, nullptr, nullptr);
        require(d.enabled(), "default enabled");
        require(d.interval == 16384 && d.keep == 3 && d.log, "default 16384 / 3 / log=true");

        require(!parse_config("0", nullptr, nullptr).enabled(), "interval=0 disables");
        require(!parse_config("off", nullptr, nullptr).enabled(), "interval=off disables");
        require(!parse_config("-100", nullptr, nullptr).enabled(), "negative interval disables");
        require(!parse_config("8192", "0", nullptr).enabled(), "keep=0 disables");

        const Config c = parse_config("2048", "99", "0");
        require(c.enabled() && c.interval == 2048 && c.keep == kMaxKeep && !c.log, "custom interval/keep clamp");
    }

    // 2. Threshold firing across long decode runs.
    {
        const Config cfg = parse_config("16384", "3", "0");
        require(!should_save(cfg, true, 6, 16383, 0), "below first interval");
        require(should_save(cfg, true, 6, 16384, 0), "at first interval");
        require(!should_save(cfg, false, 6, 20000, 0), "ckpt=0 suppresses save");
        require(!should_save(cfg, true, 0, 20000, 0), "prompt_cache=0 suppresses save");
        require(!should_save(cfg, true, 6, 32760, 16384), "below second interval");
        require(should_save(cfg, true, 6, 32770, 16384), "past second interval (speculative window jump)");
    }

    // 3. Rolling cap protects root_at, periodic prompt checkpoints, and turn_at while evicting oldest mid-decode.
    {
        std::vector<FakeCkpt> checks;
        checks.push_back(make_ck(512, 1, false));     // root_at
        checks.push_back(make_ck(8192, 2, false));    // periodic 1
        checks.push_back(make_ck(16384, 3, false));   // periodic 2
        checks.push_back(make_ck(20000, 4, false));   // turn_at

        std::vector<int64_t> recycled;
        auto recycle = [&](FakeCkpt&& c) { recycled.push_back(static_cast<int64_t>(c.ids.size())); };

        checks.push_back(make_ck(36384, 5, true));
        checks.push_back(make_ck(52768, 6, true));
        checks.push_back(make_ck(69152, 7, true));
        require(enforce_mid_decode_cap(checks, 3, recycle) == 0, "3 mid-decode fits keep=3");
        require(count_normal(checks) == 4 && count_mid_decode(checks) == 3, "4 normal + 3 mid-decode");

        // 4th mid-decode anchor evicts 36384 (oldest mid-decode), never root_at (512) or turn_at (20000).
        checks.push_back(make_ck(85536, 8, true));
        require(enforce_mid_decode_cap(checks, 3, recycle) == 1, "4th mid-decode evicts 1");
        require(recycled.size() == 1 && recycled[0] == 36384, "oldest mid-decode 36384 evicted");
        require(count_normal(checks) == 4 && count_mid_decode(checks) == 3, "normal untouched");
        require(checks[0].ids.size() == 512 && checks[3].ids.size() == 20000, "root_at & turn_at intact");

        // Same-turn retry (no new normal checkpoint > 20000) keeps active mid-decode checkpoints.
        require(retire_superseded_mid_decode(checks, recycle) == 0, "no retirement within same turn");

        // Next turn saves new turn_at at 88000 -> all 3 previous mid-decode checkpoints (52768, 69152, 85536) retire!
        checks.push_back(make_ck(88000, 9, false));
        const size_t ret = retire_superseded_mid_decode(checks, recycle);
        require(ret == 3, "all 3 previous-turn mid-decode checkpoints retired");
        require(count_mid_decode(checks) == 0 && count_normal(checks) == 5, "only normal checkpoints remain");
    }

    // 4. Snapshot trim for `.session` max_checkpoints compatibility.
    {
        std::vector<FakeCkpt> checks;
        for (int i = 1; i <= 5; ++i) checks.push_back(make_ck(i * 4000, static_cast<uint64_t>(i), false));
        checks.push_back(make_ck(36000, 6, true));
        checks.push_back(make_ck(52000, 7, true));
        std::vector<int64_t> trimmed;
        const size_t n = trim_mid_decode_for_total_cap(
            checks, 6, [&](FakeCkpt&& c) { trimmed.push_back(static_cast<int64_t>(c.ids.size())); });
        require(n == 1 && checks.size() == 6, "trimmed down to prompt_cache=6");
        require(trimmed[0] == 36000 && checks.back().ids.size() == 52000, "newest mid-decode kept inside cap");
    }

    // 5. Replaced-tail detection for mid-decode in-place rewind.
    {
        const int64_t turn_tok = 999;
        std::vector<int32_t> live = {999, 10, 1, 2, 999, 20, 3, 4, 5, 6, 7, 8};
        std::vector<int64_t> edited = {999, 10, 1, 2, 999, 20, 3, 4, 5, 42, 43};
        require(is_mid_decode_replaced_tail(live, edited, 9, turn_tok), "mid-decode tail without later turn");
        require(!is_mid_decode_replaced_tail(live, edited, 3, turn_tok), "turn_token after resume is not single reply tail");
        require(!is_mid_decode_replaced_tail(live, edited, 9, turn_tok, {10}), "picture past resume forces park");
    }

    std::printf("decode_ckpt_test: all checks passed\n");
    return 0;
}
