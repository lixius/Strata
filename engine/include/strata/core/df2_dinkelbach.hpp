// include/strata/core/df2_dinkelbach.hpp - Online empirical Dinkelbach (renewal-reward) window optimizer
// for DFlash2 speculative decoding (STRATA_DF2_DINKELBACH=1, default 0 opt-in for A/B).
//
// Mathematical formulation (100% lossless for greedy, STRATA_DF2_PROB=1, and STRATA_DF2_BLOCK_VERIFY=1):
//   We maximize expected throughput rate (tokens/ms):
//       R(w) = E[tok(w)] / (T_draft + T_verify(w)),   w in [1 .. cap]  (cap <= kMaxW = 8 on gfx906)
//   where:
//     - T_verify(w) and T_draft are learned online per context-length bucket (<8K, 8K..40K, >=40K)
//       via EMA with MI50 UD-Q5_K_XL Stage Q4-11 priors and shift/linear interpolation across
//       unobserved widths (adapts automatically to any GPU, quant, or long-context streaming KV).
//     - E[tok(w)] = 1 + sum_{k=0..w-2} prod_{j=0..k} h_hat(j, dprob[j]), where h_hat(j, s)
//       calibrates raw selector top-1 confidence s = dprob[j] against per-depth empirical conditional
//       acceptance rates in log-odds space, maintaining SEPARATE calibration profiles for greedy
//       (temp=0, beta=1.0) and probabilistic sampling (STRATA_DF2_PROB=1, DT=0.75, BV=1, beta=0.35).
//
// RNG INDEPENDENCE / LOSSLESSNESS UNDER STRATA_DF2_PROB=1 + STRATA_DF2_BLOCK_VERIFY=1:
//   In dflash2.cu (`select_kernel`), `dprob[k]` is the raw T=1.0 top-1 selector probability computed
//   BEFORE drawing draft token `d_k` (F_k-measurable: depends on anchor and d_0..d_{k-1}, NEVER on d_k).
//   A global argmax over `dprob[0..cap-2]` would peek at `dprob[k+1]` (which depends on `d_k`) when
//   deciding whether to include `d_k` in the verify window, conditioning `d_k` away from q_k and causing
//   distributional bias under probabilistic sampling.  Therefore:
//     - Under `prob_mode == true` (`STRATA_DF2_PROB=1`, BOTH `BV=0` and `BV=1`): `choose_T` executes a
//       STRICT CAUSAL STOPPING TIME: deciding whether to extend from width w = k+1 to w+1 inspects
//       ONLY `dprob[0..k]` and past-round EMA statistics (using past-round empirical depth rates
//       for future horizons m > w+1), and stops immediately (`break`) once stopping beats continuing.
//       By backward induction, {W >= k+2} is F_k-measurable for every k, preserving the exact joint
//       target distribution P under both independent verification (BV=0) and Block Verification (BV=1).
//     - Under `prob_mode == false` (greedy, deterministic target argmax): `choose_T` evaluates the
//       exact full-horizon argmax_{w in [min_t..cap]} E[tok(w)] / (T_draft + T_verify(w)).
//
// Header-only, zero GPU/CUDA/HIP dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core {

struct Df2DinkelbachConfig {
    bool enabled = false;        ///< STRATA_DF2_DINKELBACH=1 (default 0: opt-in)
    int min_t = 1;               ///< STRATA_DF2_DINKELBACH_MIN_T (default 1, clamped 1..8)
    double greedy_beta = 1.0;    ///< confidence exponent under greedy (default 1.0)
    double prob_beta = 0.35;     ///< confidence exponent under STRATA_DF2_PROB=1 (default 0.35)
    bool log = false;            ///< STRATA_DF2_DINKELBACH_LOG=1: per-request diagnostic summary
};

inline Df2DinkelbachConfig df2_dinkelbach_config_from_env() {
    Df2DinkelbachConfig c;
    if (const char* e = std::getenv("STRATA_DF2_DINKELBACH"); e != nullptr && e[0] != '\0')
        c.enabled = std::strcmp(e, "0") != 0;
    if (const char* e = std::getenv("STRATA_DF2_DINKELBACH_MIN_T"); e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 8) c.min_t = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_DINKELBACH_BETA"); e != nullptr && e[0] != '\0') {
        const double v = std::atof(e);
        if (std::isfinite(v) && v >= 0.05 && v <= 2.0) c.prob_beta = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_DINKELBACH_GREEDY_BETA"); e != nullptr && e[0] != '\0') {
        const double v = std::atof(e);
        if (std::isfinite(v) && v >= 0.05 && v <= 2.0) c.greedy_beta = v;
    }
    if (const char* e = std::getenv("STRATA_DF2_DINKELBACH_LOG"); e != nullptr && e[0] != '\0')
        c.log = std::strcmp(e, "0") != 0;
    return c;
}

class Df2Dinkelbach {
public:
    static constexpr int kMaxW = 8;
    static constexpr int kMaxDrafts = kMaxW - 1;
    static constexpr int kCtxBuckets = 3;
    static constexpr double kPriorWeight = 4.0;
    static constexpr double kAccDecay = 0.985;

    // MI50 UD-Q5_K_XL Stage Q4-11/Q4-12 measured GPU verify+commit priors (ms) per context bucket:
    //   bucket 0 (< 8K):    T1=9.50 .. T4=12.42 .. T8=16.94 ms
    //   bucket 1 (8K..40K): T1=10.02 .. T4=13.08 .. T8=17.90 ms (32K)
    //   bucket 2 (>= 40K):  T1=10.66 .. T4=14.66 .. T8=20.52 ms (150K streaming KV)
    static constexpr double kPriorVerify[kCtxBuckets][kMaxW + 1] = {
        {9.00, 9.50, 10.47, 11.45, 12.42, 13.55, 14.68, 15.81, 16.94},
        {9.50, 10.02, 11.04, 12.06, 13.08, 14.28, 15.49, 16.70, 17.90},
        {10.00, 10.66, 11.99, 13.33, 14.66, 16.12, 17.59, 19.06, 20.52},
    };
    static constexpr double kPriorDraft[kCtxBuckets] = {1.55, 1.60, 1.65};
    static constexpr double kPriorDepthH[2][kMaxDrafts] = {
        {0.76, 0.72, 0.68, 0.64, 0.60, 0.56, 0.52},   // greedy
        {0.78, 0.74, 0.70, 0.66, 0.63, 0.60, 0.57},   // probabilistic (PROB=1 + DT=0.75 + BV=1)
    };

    Df2Dinkelbach() { reset(Df2DinkelbachConfig{}); }

    void reset(const Df2DinkelbachConfig& cfg) {
        cfg_ = cfg;
        cfg_.min_t = std::clamp(cfg_.min_t, 1, kMaxW);
        cfg_.greedy_beta = std::clamp(cfg_.greedy_beta, 0.05, 2.0);
        cfg_.prob_beta = std::clamp(cfg_.prob_beta, 0.05, 2.0);
        for (int b = 0; b < kCtxBuckets; ++b) {
            t_draft_[b] = kPriorDraft[b];
            obs_draft_[b] = 0;
            for (int w = 0; w <= kMaxW; ++w) {
                t_verify_[b][w] = kPriorVerify[b][w];
                obs_verify_[b][w] = 0;
            }
        }
        for (int m = 0; m < 2; ++m) {
            for (int j = 0; j < kMaxDrafts; ++j) {
                acc_[m].acc_num[j] = 0.0;
                acc_[m].acc_den[j] = 0.0;
                acc_[m].pred_num[j] = 0.0;
                acc_[m].obs[j] = 0;
            }
        }
    }

    const Df2DinkelbachConfig& cfg() const { return cfg_; }
    bool enabled() const { return cfg_.enabled; }

    static int ctx_bucket(int64_t pos) {
        if (pos < 8192) return 0;
        if (pos < 40960) return 1;
        return 2;
    }

    /// Observe one clean DFlash2 round's timing: verify+commit latency for width `T`, and optional
    /// DFlash2 draft latency (`draft_ms > 0` when a DFlash2 draft actually ran after this window).
    void observe_latency(int64_t pos, int T, double verify_ms, double draft_ms = 0.0) {
        const int b = ctx_bucket(pos);
        if (T >= 1 && T <= kMaxW && std::isfinite(verify_ms) && verify_ms >= 0.5 && verify_ms <= 250.0) {
            const int n = obs_verify_[b][T];
            const double alpha = (n < 4) ? 0.35 : 0.12;
            t_verify_[b][T] = (n == 0) ? verify_ms : ((1.0 - alpha) * t_verify_[b][T] + alpha * verify_ms);
            obs_verify_[b][T] = n + 1;
        }
        if (std::isfinite(draft_ms) && draft_ms >= 0.05 && draft_ms <= 50.0) {
            const int n = obs_draft_[b];
            const double alpha = (n < 4) ? 0.35 : 0.12;
            t_draft_[b] = (n == 0) ? draft_ms : ((1.0 - alpha) * t_draft_[b] + alpha * draft_ms);
            obs_draft_[b] = n + 1;
        }
    }

    /// Observe one clean DFlash2 round's verification outcome: window width `T` (T-1 drafts proposed),
    /// `accepted` drafts accepted (`0 <= accepted <= T-1`), and the round's `dwin[0..T-2]` scores.
    /// Do NOT call on rounds truncated by EOS / max_new so right-censoring stays unbiased.
    void observe_outcome(int T, int accepted, const float* dwin, bool prob_mode) {
        if (T < 2 || dwin == nullptr) return;
        const int lim = std::min(T - 1, kMaxDrafts);
        const int acc = std::clamp(accepted, 0, lim);
        const int reached = std::min(acc + 1, lim);
        AcceptProfile& prof = acc_[prob_mode ? 1 : 0];
        for (int j = 0; j < reached; ++j) {
            const double y = (j < acc) ? 1.0 : 0.0;
            const double f = base_conf(dwin[j], prob_mode);
            prof.acc_num[j] = prof.acc_num[j] * kAccDecay + y;
            prof.acc_den[j] = prof.acc_den[j] * kAccDecay + 1.0;
            prof.pred_num[j] = prof.pred_num[j] * kAccDecay + f;
            ++prof.obs[j];
        }
    }

    /// Estimated verify+commit latency (ms) for bucket `b` and width `w in [1..kMaxW]`.
    /// Interpolates smoothly between observed anchor widths and shifts unobserved tails using
    /// the prior shape so unobserved widths never diverge when hardware/context latency shifts.
    double est_verify_ms(int b, int w) const {
        b = std::clamp(b, 0, kCtxBuckets - 1);
        w = std::clamp(w, 1, kMaxW);
        double curve[kMaxW + 1];
        build_verify_curve(b, curve);
        return curve[w];
    }

    double est_draft_ms(int b) const {
        b = std::clamp(b, 0, kCtxBuckets - 1);
        return t_draft_[b];
    }

    double est_round_ms(int b, int w) const { return est_draft_ms(b) + est_verify_ms(b, w); }

    /// Posterior mean conditional acceptance probability at depth `j` (independent of current round's draws).
    double empirical_depth_rate(int j, bool prob_mode) const {
        j = std::clamp(j, 0, kMaxDrafts - 1);
        const int m = prob_mode ? 1 : 0;
        const AcceptProfile& prof = acc_[m];
        const double p = (kPriorWeight * kPriorDepthH[m][j] + prof.acc_num[j]) / (kPriorWeight + prof.acc_den[j]);
        return std::clamp(p, 0.05, 0.99);
    }

    /// Log-odds calibrated conditional acceptance probability for depth `j` given raw top-1 selector score `raw_p`.
    double calibrated_accept(int j, float raw_p, bool prob_mode) const {
        j = std::clamp(j, 0, kMaxDrafts - 1);
        const int m = prob_mode ? 1 : 0;
        const AcceptProfile& prof = acc_[m];
        const double f = base_conf(raw_p, prob_mode);
        const double h_bar = empirical_depth_rate(j, prob_mode);
        const double q_bar = std::clamp(
            (kPriorWeight * kPriorDepthH[m][j] + prof.pred_num[j]) / (kPriorWeight + prof.acc_den[j]), 0.05, 0.99);
        const double delta = std::clamp(logit(h_bar) - logit(q_bar), -2.5, 2.5);
        return std::clamp(sigmoid(logit(f) + delta), 0.01, 0.995);
    }

    /// Optimal window width w* in [floor_t .. min(cap, kMaxW)].
    ///   - `prob_mode == true`: strict causal stopping time (100% lossless for BV=0 and BV=1).
    ///   - `prob_mode == false`: full-horizon greedy Dinkelbach argmax.
    int choose_T(int64_t pos, const float* dprob, int cap, bool prob_mode, bool force_min_t2 = false) const {
        const int lim = std::clamp(cap, 1, kMaxW);
        const int floor_t = std::min(lim, std::max(cfg_.min_t, force_min_t2 ? 2 : 1));
        if (lim <= 1 || dprob == nullptr) return floor_t;
        const int b = ctx_bucket(pos);
        double v_curve[kMaxW + 1];
        build_verify_curve(b, v_curve);
        const double td = t_draft_[b];

        if (prob_mode) {
            // Strict causal stopping rule: deciding whether to extend from w = k+1 to w+1 inspects
            // ONLY dprob[0..k] (F_k-measurable) and past-round empirical statistics.
            double surv = 1.0;
            double ec = 1.0;
            int w = 1;
            for (int k = 0; k < lim - 1; ++k) {
                const double h_k = calibrated_accept(k, dprob[k], true);
                const double next_surv = surv * h_k;
                if (w < floor_t) {
                    surv = next_surv;
                    ec += surv;
                    ++w;
                    continue;
                }
                const double rate_now = ec / std::max(td + v_curve[w], 0.5);
                double fut_surv = next_surv;
                double fut_ec = ec + fut_surv;
                double best_fut_rate = fut_ec / std::max(td + v_curve[w + 1], 0.5);
                for (int m = w + 2; m <= lim; ++m) {
                    fut_surv *= empirical_depth_rate(m - 2, true);
                    fut_ec += fut_surv;
                    const double r_m = fut_ec / std::max(td + v_curve[m], 0.5);
                    if (r_m > best_fut_rate) best_fut_rate = r_m;
                }
                if (best_fut_rate >= rate_now) {
                    surv = next_surv;
                    ec += surv;
                    ++w;
                } else {
                    break;   // strict causal stop: NEVER inspect dprob[k+1..]
                }
            }
            return w;
        }

        // Greedy mode (deterministic target argmax): exact full-horizon argmax_{w in [floor_t..lim]}.
        double surv = 1.0;
        double ec = 1.0;
        int best_w = floor_t;
        double best_rate = (floor_t == 1) ? (1.0 / std::max(td + v_curve[1], 0.5)) : 0.0;
        for (int w = 2; w <= lim; ++w) {
            const double h_k = calibrated_accept(w - 2, dprob[w - 2], false);
            surv *= h_k;
            ec += surv;
            if (w < floor_t) continue;
            const double rate = ec / std::max(td + v_curve[w], 0.5);
            if (rate >= best_rate) {
                best_rate = rate;
                best_w = w;
            }
            if (surv < 0.01) break;
        }
        return best_w;
    }

    /// Compact single-line diagnostic summary for STRATA_DF2_DINKELBACH_LOG=1.
    std::string summary(int64_t pos, bool prob_mode, const int64_t* hist = nullptr) const {
        const int b = ctx_bucket(pos);
        double v_curve[kMaxW + 1];
        build_verify_curve(b, v_curve);
        char buf[512];
        int off = std::snprintf(buf, sizeof(buf), "b=%d mode=%s Td=%.2f Tv=[", b, prob_mode ? "prob" : "greedy",
                                t_draft_[b]);
        for (int w = 1; w <= kMaxW && off < (int) sizeof(buf) - 16; ++w)
            off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "%s%.2f", w == 1 ? "" : ",", v_curve[w]);
        off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "] h=[");
        for (int j = 0; j < kMaxDrafts && off < (int) sizeof(buf) - 16; ++j)
            off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "%s%.2f", j == 0 ? "" : ",",
                                 empirical_depth_rate(j, prob_mode));
        off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "]");
        if (hist != nullptr) {
            off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, " hist=[");
            for (int w = 1; w <= kMaxW && off < (int) sizeof(buf) - 16; ++w)
                off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "%sT%d:%lld", w == 1 ? "" : " ", w,
                                     (long long) hist[w]);
            off += std::snprintf(buf + off, sizeof(buf) - (size_t) off, "]");
        }
        return std::string(buf);
    }

private:
    struct AcceptProfile {
        double acc_num[kMaxDrafts] = {};
        double acc_den[kMaxDrafts] = {};
        double pred_num[kMaxDrafts] = {};
        int obs[kMaxDrafts] = {};
    };

    double base_conf(float raw_p, bool prob_mode) const {
        const double s = std::isfinite(raw_p) ? std::clamp((double) raw_p, 1e-4, 0.9999) : 0.5;
        const double beta = prob_mode ? cfg_.prob_beta : cfg_.greedy_beta;
        return std::clamp(std::pow(s, beta), 0.02, 0.995);
    }

    static double logit(double p) {
        p = std::clamp(p, 1e-4, 1.0 - 1e-4);
        return std::log(p / (1.0 - p));
    }

    static double sigmoid(double x) {
        if (x >= 0.0) {
            const double e = std::exp(-x);
            return 1.0 / (1.0 + e);
        }
        const double e = std::exp(x);
        return e / (1.0 + e);
    }

    void build_verify_curve(int b, double out[kMaxW + 1]) const {
        out[0] = kPriorVerify[b][0];
        int first_obs = 0, last_obs = 0;
        for (int w = 1; w <= kMaxW; ++w) {
            if (obs_verify_[b][w] > 0) {
                if (first_obs == 0) first_obs = w;
                last_obs = w;
            }
        }
        if (first_obs == 0) {
            for (int w = 1; w <= kMaxW; ++w) out[w] = kPriorVerify[b][w];
            return;
        }
        // Populate observed widths and linearly interpolate between observed anchors;
        // extrapolate unobserved tails by preserving the prior shape from the nearest observed anchor.
        for (int w = 1; w <= kMaxW; ++w) {
            if (obs_verify_[b][w] > 0) {
                out[w] = t_verify_[b][w];
            } else if (w < first_obs) {
                const double shift = t_verify_[b][first_obs] - kPriorVerify[b][first_obs];
                out[w] = std::max(0.5, kPriorVerify[b][w] + shift);
            } else if (w > last_obs) {
                const double shift = t_verify_[b][last_obs] - kPriorVerify[b][last_obs];
                out[w] = std::max(0.5, kPriorVerify[b][w] + shift);
            } else {
                int lo = w - 1;
                while (lo > 1 && obs_verify_[b][lo] == 0) --lo;
                int hi = w + 1;
                while (hi < kMaxW && obs_verify_[b][hi] == 0) ++hi;
                const double frac = (double) (w - lo) / (double) (hi - lo);
                out[w] = t_verify_[b][lo] + frac * (t_verify_[b][hi] - t_verify_[b][lo]);
            }
        }
        // Enforce gentle monotonicity (non-decreasing verify time with width) to suppress timing jitter.
        for (int w = 2; w <= kMaxW; ++w) {
            if (out[w] < out[w - 1] + 0.05) out[w] = out[w - 1] + 0.05;
        }
    }

    Df2DinkelbachConfig cfg_{};
    double t_verify_[kCtxBuckets][kMaxW + 1] = {};
    int obs_verify_[kCtxBuckets][kMaxW + 1] = {};
    double t_draft_[kCtxBuckets] = {};
    int obs_draft_[kCtxBuckets] = {};
    AcceptProfile acc_[2]{};
};

}  // namespace strata::core
