// include/strata/spec/window_rule.hpp - which rule picks a round's verify window, by the round's ACTIVE draft source.
//
// `use_mtp` means "the MTP layer is loaded"; with DFlash2 it stays true because the MTP is the fallback.  The decisions below
// read what the MTP chain just produced (the cost-aware rule's `chain_rows`, the draft probabilities), so they apply only when
// the MTP chain is the source of this round's candidates.  With DFlash2 as the source, `chain_rows` is never written (the chain
// callback does not run) and would pin the window at one row.  Header only, no device types: the CLI loop and the serve loop of
// every backend call it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

struct WindowRuleIn {
    bool use_mtp = false;        ///< the MTP layer is loaded (a fallback beside DFlash2 counts)
    bool draft_on = false;       ///< some drafter proposes (the MTP, or DFlash2 alone with no MTP loaded)
    bool df2_active = false;     ///< DFlash2 drew this round's candidates (CLI: use_df2; serve: this request's drafter)
    bool spec_cost = false;      ///< STRATA_SPEC_COST=1: the cost-aware MTP window
    bool first_window = false;   ///< the prompt's last token alone: the caller sets its own width afterwards
    bool force_min_t2 = false;   ///< DFlash2 bypass probe: test at least 1 draft (T >= 2) regardless of draft_conf (lossless: independent of draw)
    int chain_rows = 1;          ///< the window the cost rule kept in the MTP chain just drafted (MTP only)
    int cap = 1;                 ///< S_mtp: the widest window of this source
    int start = 1;               ///< the width before any rule (CLI: cap; serve: cap with the MTP, 1 without)
    double spec_min_p = 0.0;     ///< --spec-min-p: stop at the first draft whose probability is below it (0: off)
    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)
    const float* dprob = nullptr;   ///< the drafts' probabilities, dprob[j] for draft j (the row j + 1 of the window)
};

/// The cost-aware MTP window applies only to the MTP chain's own candidates.
inline bool cost_window_applies(bool use_mtp, bool spec_cost, bool df2_active, bool first_window) {
    return use_mtp && spec_cost && !df2_active && !first_window;
}

/// The MTP's q lists (STRATA_SPEC_PROB) are the proposal law only for candidates the MTP drew.
inline bool mtp_q_applies(bool use_mtp, bool df2_active, bool mtp_prob, bool from_lookup, bool first_window, int mtp_rows) {
    return use_mtp && !df2_active && mtp_prob && !from_lookup && !first_window && mtp_rows > 1;
}

/// DFlash2's selector q lists (STRATA_DF2_PROB) are the proposal law for candidates DFlash2 drew.
inline bool df2_q_applies(bool df2_active, bool df2_prob, bool from_lookup, bool first_window, int df2_rows) {
    return df2_active && df2_prob && !from_lookup && !first_window && df2_rows > 1;
}

/// DFlash2 with a LONG suffix match: the lookup window is taken without a DFlash2 draft round.  The choice "lookup or DFlash2" needs the draft only to
/// test that its first token agrees; when the match is long the lookup is the likelier winner and the draft (2.4 ms on Metal, 1.2 ms on the RTX PRO
/// 5000) would be thrown away.  The round's draft is then DEFERRED to the start of the next iteration, where the policy decides (lookup: the committed
/// rows only update the drafter's ring; otherwise the draft is made then, from the same taps).  min_match 0 = off.
inline bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// STRATA_DF2_LOOKUP_SKIP=N (match length in tokens; 0 = off).  `build_default`: what a build without the variable uses (Metal 8, others 0 until measured).
inline int df2_lookup_skip_min(int build_default) {
    static const int v = [build_default] {
        const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
    }();
    return v;
}

/// STRATA_DF2_SHADOW_SKIP=N (match length in tokens for ShadowSam json/diff matches; 0 = off, >0 = source >= 3
/// [json+diff shadow], <0 = source == 3 [json shadow only] at threshold -N). Default 8 so transformed shadow copies
/// skip the redundant DFlash2 draft without removing DFlash2's veto on raw code edits (last_source == 1).
inline int df2_shadow_skip_min(int build_default) {
    const char* e = std::getenv("STRATA_DF2_SHADOW_SKIP");
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
}

inline bool skip_draft_for_shadow_lookup(bool df2_active, int global_min_match, int shadow_min_match,
                                         int lookup_k, int match, int source) {
    if (skip_draft_for_lookup(df2_active, global_min_match, lookup_k, match)) return true;
    if (shadow_min_match > 0) return source >= 3 && skip_draft_for_lookup(df2_active, shadow_min_match, lookup_k, match);
    if (shadow_min_match < 0) return source == 3 && skip_draft_for_lookup(df2_active, -shadow_min_match, lookup_k, match);
    return false;
}

inline int choose_window(const WindowRuleIn& in) {
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0 && in.dprob != nullptr) {   // DFlash2's own confidence: every draft so far holds
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
        // STRATA_DF2_MIN_T=N: minimum verify window width when DFlash2 drafts (on cards like MI50 where T=2 costs 0 ms over T=1,
        // keeping T >= 2 never throws away the free first draft; independent of drawn token -> lossless).
        static const int df2_min_t = [] {
            const char* e = std::getenv("STRATA_DF2_MIN_T");
            return e != nullptr && e[0] != '\0' ? std::atoi(e) : 1;
        }();
        const int eff_min_t = in.force_min_t2 ? std::max(df2_min_t, 2) : df2_min_t;
        if (eff_min_t > T) T = std::min(eff_min_t, in.cap);
    }
    return T;
}

/// STRATA_DF2_BYPASS=1: Lossless EWMA auto-bypass for DFlash2 speculative decoding.
/// When recent tokens/round drops below the card's break-even threshold (empirically ~1.22 on MI50
/// UD-Q5_K_XL where T=1 verify is ~10.5 ms and T=2 DFlash2 round is ~12.85 ms), skip DFlash2 drafting
/// and verify T=1 (pure target sampling, 100% lossless) while keeping the DFlash2 ring continuous
/// via deferred taps + catch-up. Periodically probes (every `probe_every`, backing off up to
/// `probe_max` on consecutive failed probes) to instantly resume drafting when low-entropy
/// code/reasoning returns.
struct Df2BypassConfig {
    bool enabled = false;
    double min_tpr = 1.22;      ///< EWMA tokens/round enter threshold (MI50 Q5 break-even ~1.22)
    int consec = 4;             ///< consecutive low-EWMA speculative rounds before bypass
    int probe_every = 16;       ///< bypassed T=1 rounds before first probe
    int probe_max = 48;         ///< backoff cap on bypassed T=1 rounds between probes
    double alpha = 0.25;        ///< EWMA smoothing factor (0 < alpha <= 1)
    int warmup_rounds = 3;      ///< minimum speculative rounds before entering bypass
    bool log = false;           ///< STRATA_DF2_BYPASS_LOG=1: print per-request bypass stats
};

inline Df2BypassConfig df2_bypass_config_from_env() {
    Df2BypassConfig c;
    const char* en = std::getenv("STRATA_DF2_BYPASS");
    c.enabled = en != nullptr && en[0] != '\0' && en[0] != '0';
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_MIN_TPR"); e != nullptr && e[0] != '\0') {
        const double v = std::atof(e);
        if (v >= 1.0 && v <= 8.0) c.min_tpr = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_CONSEC"); e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 64) c.consec = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_PROBE"); e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 256) {
            c.probe_every = v;
            c.probe_max = std::min(256, v * 3);
        }
    }
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_PROBE_MAX"); e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= c.probe_every && v <= 256) c.probe_max = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_ALPHA"); e != nullptr && e[0] != '\0') {
        const double v = std::atof(e);
        if (v > 0.0 && v <= 1.0) c.alpha = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_BYPASS_WARMUP"); e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 64) c.warmup_rounds = v;
    }
    const char* lg = std::getenv("STRATA_DF2_BYPASS_LOG");
    c.log = lg != nullptr && lg[0] != '\0' && lg[0] != '0';
    return c;
}

struct Df2BypassState {
    Df2BypassConfig cfg;
    double ewma_tpr = 2.5;
    int spec_rounds = 0;
    int consec_low = 0;
    bool bypassed = false;
    int bypass_since_probe = 0;
    int consec_probe_fails = 0;
    int cur_probe_every = 12;
    bool cur_bypassed = false;   ///< current verify round has no DFlash2 draft (run T=1)
    bool cur_probe = false;      ///< current verify round is a single-round probe out of bypass
    int64_t total_bypassed = 0;
    int64_t total_probes = 0;
    int64_t total_probe_hits = 0;
    int64_t total_entries = 0;

    void reset(const Df2BypassConfig& c) {
        cfg = c;
        ewma_tpr = 2.5;
        spec_rounds = 0;
        consec_low = 0;
        bypassed = false;
        bypass_since_probe = 0;
        consec_probe_fails = 0;
        cur_probe_every = std::max(1, c.probe_every);
        cur_bypassed = false;
        cur_probe = false;
        total_bypassed = total_probes = total_probe_hits = total_entries = 0;
    }

    bool enabled() const { return cfg.enabled; }
    bool skip_verify_drafts() const { return cfg.enabled && cur_bypassed; }
    bool is_probe() const { return cfg.enabled && cur_probe; }

    /// Multi-slot batch mode (nact >= 2) uses fixed batch graphs: leave bypass cleanly.
    void on_multi_slot() {
        bypassed = false;
        cur_bypassed = false;
        cur_probe = false;
        consec_low = 0;
        bypass_since_probe = 0;
        consec_probe_fails = 0;
        cur_probe_every = std::max(1, cfg.probe_every);
        ewma_tpr = 2.5;
        spec_rounds = 0;
    }

    /// Observe the committed round and decide whether the NEXT round skips DFlash2 drafting.
    /// Decision depends strictly on past committed outcomes (never on the upcoming draw) -> 100% lossless.
    bool on_round_committed(bool is_df2_spec, int accepted) {
        if (!cfg.enabled) {
            cur_bypassed = false;
            cur_probe = false;
            return false;
        }
        const bool was_bypassed = cur_bypassed;
        const bool was_probe = cur_probe;
        cur_bypassed = false;
        cur_probe = false;

        if (was_bypassed) {
            ++total_bypassed;
            ++bypass_since_probe;
            if (bypass_since_probe >= cur_probe_every) {
                bypass_since_probe = 0;
                cur_probe = true;
                return false;   // run a single DFlash2 probe draft
            }
            cur_bypassed = true;
            return true;        // stay bypassed (defer taps, T=1 next round)
        }

        if (was_probe) {
            ++total_probes;
            if (is_df2_spec && accepted >= 1) {
                ++total_probe_hits;
                bypassed = false;
                consec_low = 0;
                bypass_since_probe = 0;
                consec_probe_fails = 0;
                cur_probe_every = std::max(1, cfg.probe_every);
                // Strong hit (accepted >= 2): clear signal of low-entropy code/thinking.
                // Weak hit (accepted == 1): resume cautiously so a lucky prose hit re-enters bypass quickly.
                ewma_tpr = accepted >= 2 ? std::max(cfg.min_tpr + 0.40, (double) (accepted + 1))
                                         : (cfg.min_tpr + 0.08);
                return false;
            }
            bypassed = true;
            bypass_since_probe = 0;
            ++consec_probe_fails;
            if (consec_probe_fails >= 2)
                cur_probe_every = std::min(std::max(cfg.probe_max, cfg.probe_every), std::max(1, cur_probe_every) * 2);
            cur_bypassed = true;
            return true;
        }

        if (!is_df2_spec) return false;

        const double tpr = (double) (std::max(0, accepted) + 1);
        ++spec_rounds;
        ewma_tpr = (spec_rounds == 1) ? tpr : (cfg.alpha * tpr + (1.0 - cfg.alpha) * ewma_tpr);
        if (spec_rounds >= cfg.warmup_rounds && ewma_tpr < cfg.min_tpr) {
            ++consec_low;
            if (consec_low >= cfg.consec) {
                bypassed = true;
                bypass_since_probe = 0;
                consec_low = 0;
                consec_probe_fails = 0;
                cur_probe_every = std::max(1, cfg.probe_every);
                ++total_entries;
                cur_bypassed = true;
                return true;
            }
        } else {
            consec_low = 0;
        }
        return false;
    }
};

// (An opt-in calibrated DFlash2 window gate, STRATA_DF2_GATE / STRATA_DF2_ROW_MS, was removed in 0.2.13: it measured 2.7-4.9% slower.)

}  // namespace strata::spec
