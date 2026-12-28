// include/strata/prefill/stage_lazy_rule.hpp - pure rules for lazy streamed-KV staging & short-prompt own scratch.
//
// Two cooperating, opt-out levers to eliminate short-prompt prefill fixed tax on streamed-KV (kv_mode == 1) presets:
//   1. STRATA_PF_STAGE_LAZY (default ON; =0 legacy; auto-OFF under STRATA_BIT_EXACT!=0):
//      - When a segment's end fits inside the resident VRAM KV window (`ceil(seg_end / page_size) <= n_slots`,
//        non-elastic, STRATA_KV_IDENTITY_PREMAP!=0, !STRATA_KV_STAGE_OWN, !prefill_head_alias), omit `m.stage`
//        (`stage_pages = 0`, saving e.g. 1,024 MiB / 426 Q6_K slots on 512K FP16 KV) and run QSA directly against
//        the resident VRAM pools (with `ctl[1] == -1` identity check + host re-warm guard).
//      - When `seg_end > n_slots * page_size`, size `m.stage` to `ceil(need_pages / 4096) * 4096` capped at `n_pages`
//        (e.g. 416 MiB instead of 1,024 MiB at 200K context).
//   2. STRATA_PF_SHORT_OWN (default ON = auto up to 2048 tokens on Linux gfx906; OFF elsewhere unless explicit;
//      =0 disables; auto-OFF under STRATA_BIT_EXACT!=0):
//      - On single-GPU all-resident runs (`xcache.slots() >= n_layers * n_expert`, runtime all-resident, !kv_elastic,
//        !prefill_head_alias), carve a dedicated no-ring, stage_pages=0 scratch buffer from post-load free VRAM while
//        strictly preserving VRAM guardrails (>= 900 MiB P=1, >= 800 MiB P>=2, plus 32 MiB verify-graph headroom).
//      - Short prompts (`tokens <= short_own_chunk`, `stage_pages == 0`, `lent.empty()`) bind directly to `short_own`,
//        borrowing 0 expert-cache slots (0 ms refill, 0 ms SoA64 repack, 0 streamed experts).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::stage_lazy {

constexpr int64_t kStagePageGranule = 4096;          ///< 4096 pages = 16,384 tokens at page_size=4
constexpr int64_t kShortOwnDefaultCapTokens = 2048;  ///< default auto cap for dedicated short-prompt scratch
constexpr int64_t kShortOwnMinChunk = 256;           ///< minimum chunk size (aligned to loan_chunk 256-token grid)
constexpr int64_t kShortOwnMaxChunk = 8192;          ///< safety ceiling for explicit STRATA_PF_SHORT_OWN=N
constexpr int64_t kShortOwnVramKeepSingleMib = 900;  ///< P<=1 post-graph free VRAM guardrail (MiB)
constexpr int64_t kShortOwnVramKeepBatchMib = 800;   ///< P>=2 post-graph free VRAM guardrail (MiB)
constexpr int64_t kShortOwnGraphHeadroomMib = 32;    ///< headroom above guardrail for verify-graph capture (~18 MiB)

/// True when STRATA_BIT_EXACT is set to a non-zero integer.
inline bool bit_exact_active(const char* bit_exact_env) {
    return bit_exact_env != nullptr && bit_exact_env[0] != '\0' && std::atoi(bit_exact_env) != 0;
}

/// True when lazy KV staging (STRATA_PF_STAGE_LAZY) is enabled. Default ON; disabled by "0"/"false"/"off"/"no" or
/// STRATA_BIT_EXACT!=0.
inline bool stage_lazy_enabled(const char* env_val, const char* bit_exact_env) {
    if (bit_exact_active(bit_exact_env)) return false;
    if (env_val == nullptr || env_val[0] == '\0') return true;
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "false") == 0 ||
        std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "no") == 0 ||
        std::strcmp(env_val, "FALSE") == 0 || std::strcmp(env_val, "OFF") == 0) {
        return false;
    }
    if (std::strcmp(env_val, "1") == 0 || std::strcmp(env_val, "true") == 0 ||
        std::strcmp(env_val, "on") == 0 || std::strcmp(env_val, "yes") == 0 ||
        std::strcmp(env_val, "TRUE") == 0 || std::strcmp(env_val, "ON") == 0) {
        return true;
    }
    return std::atoi(env_val) != 0;
}

inline bool stage_lazy_enabled_env() {
    return stage_lazy_enabled(std::getenv("STRATA_PF_STAGE_LAZY"), std::getenv("STRATA_BIT_EXACT"));
}

/// Matches kv_stream.cu / conversation_snapshot.cpp: identity premap is ON unless explicitly "0".
inline bool kv_identity_premap_enabled(const char* premap_env) {
    return premap_env == nullptr || premap_env[0] == '\0' || premap_env[0] != '0';
}

inline bool kv_identity_premap_env() {
    return kv_identity_premap_enabled(std::getenv("STRATA_KV_IDENTITY_PREMAP"));
}

/// Compute the required KV staging pool capacity (in pages) for a prompt reaching `seg_end_tokens`.
///   - Returns 0 when `kv_mode != 1` (no staging pool exists) or when direct-resident VRAM QSA applies
///     (`ceil(seg_end_tokens / page_size) <= n_slots`).
///   - Returns `n_pages` (legacy full staging) whenever lazy staging is disabled or ineligible.
///   - Otherwise returns `min(n_pages, ceil_to_4096(ceil(seg_end_tokens / page_size)))`.
inline int64_t stage_pages_for_segment(int kv_mode, int kv_elastic, int64_t n_pages, int64_t n_slots,
                                       int64_t page_size, int64_t seg_end_tokens, bool lazy_on, bool premap_on,
                                       bool stage_own_env, bool head_alias) {
    if (kv_mode != 1 || n_pages <= 0 || page_size <= 0) return 0;
    if (!lazy_on || !premap_on || stage_own_env || head_alias || kv_elastic >= 0 || n_slots <= 0) {
        return n_pages;
    }
    if (seg_end_tokens <= 0) return 0;
    const int64_t need_pages = (seg_end_tokens + page_size - 1) / page_size;
    if (need_pages <= n_slots) return 0;
    const int64_t rounded = ((need_pages + kStagePageGranule - 1) / kStagePageGranule) * kStagePageGranule;
    return std::min(rounded, n_pages);
}

/// True when an existing borrowed layout (`!p.lent.empty()`) has enough KV staging capacity and a valid ring to
/// serve a new segment needing `want_stage_pages`.
inline bool stage_reuse_ok(int64_t want_stage_pages, int64_t cur_stage_pages_cap, bool cur_no_ring) {
    return !cur_no_ring && want_stage_pages <= cur_stage_pages_cap;
}

/// True when `relayout_sized` must run before launching a segment. Guarantees that switching between `short_own`
/// and borrowed `xcache`, or changing `stage_pages` / `no_ring` at identical chunk/first, can never skip relayout.
inline bool relayout_needed(int64_t want_chunk, int64_t cur_chunk, int32_t want_first, int32_t cur_first,
                            int64_t want_tail, int64_t cur_tail, int64_t want_stage_pages,
                            int64_t cur_stage_pages_cap, bool want_no_ring, bool cur_no_ring,
                            bool want_short_own, bool cur_short_own) {
    return want_chunk != cur_chunk || want_first != cur_first ||
           (want_tail >= 0 && want_tail != cur_tail) ||
           want_stage_pages != cur_stage_pages_cap ||
           want_no_ring != cur_no_ring ||
           want_short_own != cur_short_own;
}

/// Resolve the maximum token cap for `short_own` scratch (0 = disabled).
/// `default_on` is true only on Linux `STRATA_HIP_GFX906`; other targets / WDDM default OFF unless explicitly set.
inline int64_t short_own_cap_tokens(const char* env_val, const char* bit_exact_env, bool default_on) {
    if (bit_exact_active(bit_exact_env)) return 0;
    if (env_val == nullptr || env_val[0] == '\0') {
        return default_on ? kShortOwnDefaultCapTokens : 0;
    }
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "off") == 0 ||
        std::strcmp(env_val, "false") == 0 || std::strcmp(env_val, "no") == 0 ||
        std::strcmp(env_val, "OFF") == 0 || std::strcmp(env_val, "FALSE") == 0) {
        return 0;
    }
    if (std::strcmp(env_val, "auto") == 0 || std::strcmp(env_val, "on") == 0 ||
        std::strcmp(env_val, "true") == 0 || std::strcmp(env_val, "yes") == 0 ||
        std::strcmp(env_val, "AUTO") == 0 || std::strcmp(env_val, "ON") == 0 ||
        std::strcmp(env_val, "TRUE") == 0) {
        return kShortOwnDefaultCapTokens;
    }
    char* end = nullptr;
    const long long v = std::strtoll(env_val, &end, 10);
    if (end == env_val || *end != '\0' || v <= 0) return 0;
    if (v == 1) return kShortOwnDefaultCapTokens;
    if (v < kShortOwnMinChunk) return kShortOwnMinChunk;
    const int64_t clamped = std::min<int64_t>((int64_t) v, kShortOwnMaxChunk);
    return (clamped / kShortOwnMinChunk) * kShortOwnMinChunk;
}

inline int64_t short_own_cap_tokens_env() {
#if defined(STRATA_HIP_GFX906) && !defined(_WIN32)
    constexpr bool kDefaultOn = true;
#else
    constexpr bool kDefaultOn = false;
#endif
    return short_own_cap_tokens(std::getenv("STRATA_PF_SHORT_OWN"), std::getenv("STRATA_BIT_EXACT"), kDefaultOn);
}

/// Minimum free VRAM (MiB) to retain after allocating `short_own_buf` (before verify-graph capture).
inline int64_t short_own_keep_mib(int batch) {
    return (batch >= 2 ? kShortOwnVramKeepBatchMib : kShortOwnVramKeepSingleMib) + kShortOwnGraphHeadroomMib;
}

/// Pick the largest 256-aligned chunk <= min(cap_tokens, max_prefill_chunk) whose no-ring, stage_pages=0 buffer fits
/// inside `free_bytes - keep_bytes`. Returns 0 if nothing fits (0 B allocated; graceful fallback to lazy loan).
template <class BytesFn>
inline int64_t short_own_pick_chunk(uint64_t free_bytes, uint64_t keep_bytes, int64_t cap_tokens,
                                    int64_t max_prefill_chunk, BytesFn&& bytes_for_chunk) {
    if (free_bytes <= keep_bytes || cap_tokens < kShortOwnMinChunk || max_prefill_chunk < kShortOwnMinChunk) {
        return 0;
    }
    const uint64_t budget = free_bytes - keep_bytes;
    const int64_t top = (std::min(cap_tokens, max_prefill_chunk) / kShortOwnMinChunk) * kShortOwnMinChunk;
    for (int64_t c = top; c >= kShortOwnMinChunk; c -= kShortOwnMinChunk) {
        const uint64_t need = bytes_for_chunk(c);
        if (need > 0 && need <= budget) return c;
    }
    return 0;
}

}  // namespace strata::prefill::stage_lazy
