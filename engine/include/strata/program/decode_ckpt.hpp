// include/strata/program/decode_ckpt.hpp - rolling mid-decode GDN/PLE/QSA-tail checkpoints.
//
// Long agent thinking / code generation turns frequently decode 20K-60K tokens in a single reply.
// Without mid-decode checkpoints, any mid-reply divergence (client edit/truncation, max_tokens
// continuation edit, or ToolMarkupHold tail retry) forces GDN to rewind all the way back to the
// turn-start checkpoint (`turn_at`).
//
// Rolling mid-decode checkpoints (`STRATA_DECODE_CKPT_INTERVAL`, default 16384 tokens; `0` disables)
// keep up to `STRATA_DECODE_CKPT_KEEP` (default 3) lightweight running-state anchors (`mid_decode=true`)
// in a separate rolling ring so:
//   1. `root_at`, periodic prompt checkpoints, `pinned` prefixes, and `turn_at` are NEVER evicted by
//      mid-decode saves;
//   2. Once a subsequent turn advances past a new normal checkpoint (`turn_at` of Turn N+1), old
//      mid-decode checkpoints below that normal checkpoint are retired back to `CheckpointPool`;
//   3. Before parking/spilling a conversation snapshot, excess `mid_decode` checkpoints above
//      `prompt_cache` are trimmed oldest-first so serialized `.session` files stay 100% compatible
//      with `max_checkpoints = prompt_cache`.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::program::decode_ckpt {

inline constexpr int64_t kDefaultInterval = 16384;
inline constexpr int kDefaultKeep = 3;
inline constexpr int kMaxKeep = 16;

struct Config {
    int64_t interval = kDefaultInterval;   ///< decoded tokens between rolling checkpoints (<= 0: disabled)
    int keep = kDefaultKeep;               ///< max rolling mid-decode checkpoints kept per active reply
    bool log = true;                       ///< log mid-decode checkpoint saves to stderr

    constexpr bool enabled() const noexcept { return interval > 0 && keep > 0; }
};

inline bool env_is_false_word(const char* s) noexcept {
    if (s == nullptr) return false;
    while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) ++s;
    if (*s == '\0') return false;
    auto eq_ci = [](const char* a, const char* lit) noexcept {
        while (*lit != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) != *lit) return false;
            ++a;
            ++lit;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) ++a;
        return *a == '\0';
    };
    return eq_ci(s, "off") || eq_ci(s, "false") || eq_ci(s, "no");
}

inline Config parse_config(const char* interval_env, const char* keep_env, const char* log_env) noexcept {
    Config cfg{};
    if (interval_env != nullptr && interval_env[0] != '\0') {
        if (env_is_false_word(interval_env)) {
            cfg.interval = 0;
        } else {
            char* end = nullptr;
            const long long v = std::strtoll(interval_env, &end, 10);
            if (end != interval_env) cfg.interval = v > 0 ? static_cast<int64_t>(v) : 0;
        }
    }
    if (keep_env != nullptr && keep_env[0] != '\0') {
        if (env_is_false_word(keep_env)) {
            cfg.keep = 0;
            cfg.interval = 0;
        } else {
            char* end = nullptr;
            const long v = std::strtol(keep_env, &end, 10);
            if (end != keep_env) {
                if (v <= 0) {
                    cfg.keep = 0;
                    cfg.interval = 0;
                } else {
                    cfg.keep = static_cast<int>(std::min<long>(v, kMaxKeep));
                }
            }
        }
    }
    if (log_env != nullptr && log_env[0] != '\0') {
        cfg.log = !(env_is_false_word(log_env) || (log_env[0] == '0' && log_env[1] == '\0'));
    }
    return cfg;
}

inline Config config_from_env() noexcept {
    return parse_config(std::getenv("STRATA_DECODE_CKPT_INTERVAL"),
                        std::getenv("STRATA_DECODE_CKPT_KEEP"),
                        std::getenv("STRATA_DECODE_CKPT_LOG"));
}

inline constexpr bool should_save(const Config& cfg, bool req_ckpt, int prompt_cache,
                                  int64_t produced_n, int64_t last_saved_produced) noexcept {
    return cfg.enabled() && req_ckpt && prompt_cache > 0 &&
           produced_n > last_saved_produced &&
           (produced_n - last_saved_produced) >= cfg.interval;
}

template <class Ckpt>
inline size_t count_normal(const std::vector<Ckpt>& checks) noexcept {
    size_t n = 0;
    for (const Ckpt& c : checks)
        if (!c.mid_decode) ++n;
    return n;
}

template <class Ckpt>
inline size_t count_mid_decode(const std::vector<Ckpt>& checks) noexcept {
    size_t n = 0;
    for (const Ckpt& c : checks)
        if (c.mid_decode) ++n;
    return n;
}

/// Retires old mid-decode checkpoints that lie at or below the deepest normal (`!mid_decode`)
/// checkpoint (e.g. once Turn N+1 saves its new `turn_at` checkpoint).
template <class Ckpt, class RecycleFn>
inline size_t retire_superseded_mid_decode(std::vector<Ckpt>& checks, RecycleFn&& recycle) {
    int64_t max_normal_len = -1;
    for (const Ckpt& c : checks)
        if (!c.mid_decode)
            max_normal_len = std::max<int64_t>(max_normal_len, static_cast<int64_t>(c.ids.size()));
    if (max_normal_len < 0) return 0;
    size_t retired = 0, w = 0;
    for (size_t i = 0; i < checks.size(); ++i) {
        if (checks[i].mid_decode && !checks[i].pinned &&
            static_cast<int64_t>(checks[i].ids.size()) <= max_normal_len) {
            recycle(std::move(checks[i]));
            ++retired;
            continue;
        }
        if (w != i) checks[w] = std::move(checks[i]);
        ++w;
    }
    checks.erase(checks.begin() + static_cast<std::ptrdiff_t>(w), checks.end());
    return retired;
}

/// Enforces `count_mid_decode(checks) <= max_keep` by evicting the oldest `mid_decode` checkpoint
/// (smallest `used`, tie-broken by smallest `ids.size()`), never touching normal or pinned checkpoints.
template <class Ckpt, class RecycleFn>
inline size_t enforce_mid_decode_cap(std::vector<Ckpt>& checks, int max_keep, RecycleFn&& recycle) {
    const size_t cap = max_keep > 0 ? static_cast<size_t>(max_keep) : 0;
    size_t evicted = 0;
    while (count_mid_decode(checks) > cap) {
        size_t victim = checks.size();
        for (size_t i = 0; i < checks.size(); ++i) {
            if (!checks[i].mid_decode || checks[i].pinned) continue;
            if (victim == checks.size() ||
                checks[i].used < checks[victim].used ||
                (checks[i].used == checks[victim].used && checks[i].ids.size() < checks[victim].ids.size())) {
                victim = i;
            }
        }
        if (victim == checks.size()) break;
        recycle(std::move(checks[victim]));
        checks.erase(checks.begin() + static_cast<std::ptrdiff_t>(victim));
        ++evicted;
    }
    return evicted;
}

/// Trims only `mid_decode` checkpoints (oldest first) when `checks.size() > max_total`, used right
/// before snapshot parking/spilling so serialized `.session` files stay within `prompt_cache`.
template <class Ckpt, class RecycleFn>
inline size_t trim_mid_decode_for_total_cap(std::vector<Ckpt>& checks, size_t max_total, RecycleFn&& recycle) {
    size_t trimmed = 0;
    while (checks.size() > max_total) {
        size_t victim = checks.size();
        for (size_t i = 0; i < checks.size(); ++i) {
            if (!checks[i].mid_decode || checks[i].pinned) continue;
            if (victim == checks.size() ||
                checks[i].used < checks[victim].used ||
                (checks[i].used == checks[victim].used && checks[i].ids.size() < checks[victim].ids.size())) {
                victim = i;
            }
        }
        if (victim == checks.size()) break;
        recycle(std::move(checks[victim]));
        checks.erase(checks.begin() + static_cast<std::ptrdiff_t>(victim));
        ++trimmed;
    }
    return trimmed;
}

/// True when rewinding to a `mid_decode` checkpoint at `resume` discards only the trailing uncompleted
/// or edited tail of the active assistant reply (no `turn_token` and no picture at or after `resume`),
/// so parking the discarded reply tail before in-place rewind is unnecessary.
template <class LiveTok, class PromptTok>
inline bool is_mid_decode_replaced_tail(const std::vector<LiveTok>& live,
                                        const std::vector<PromptTok>& ids,
                                        int64_t resume,
                                        int64_t turn_token,
                                        const std::vector<int64_t>& live_pictures = {}) noexcept {
    if (resume < 1) return false;
    const size_t r = static_cast<size_t>(resume);
    if (live.size() <= r || ids.size() < r) return false;
    for (const int64_t at : live_pictures)
        if (at >= resume) return false;
    if (turn_token >= 0) {
        for (size_t i = r; i < live.size(); ++i)
            if (static_cast<int64_t>(live[i]) == turn_token) return false;
    }
    for (size_t i = 0; i < r; ++i)
        if (static_cast<int64_t>(live[i]) != static_cast<int64_t>(ids[i])) return false;
    return true;
}

} // namespace strata::program::decode_ckpt
