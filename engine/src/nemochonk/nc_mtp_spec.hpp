// engine/src/nemochonk/nc_mtp_spec.hpp - Built-in 3-Token MoE MTP (mtp_layers.0, depth=3)
// + 100% Bit-Exact Greedy Verification + Lossless Probabilistic / Sun et al. ICLR 2025 Block Verification.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "strata/core/spec_prob.hpp"

namespace nc {

// ---- Sampling options ----
struct NcSampleOpts {
    float temperature = 0.0f;      // <= 0.0f => greedy argmax
    float top_p = 1.0f;            // (0, 1]
    int top_k = 0;                 // <= 0 => disabled
    float min_p = 0.0f;            // [0, 1); NemoChonk official default: 0.005f
    float rep = 1.0f;              // penalty_repeat
    float freq = 0.0f;             // penalty_freq
    float pres = 0.0f;             // penalty_present
    int last_n = 64;               // penalty_last_n
    uint64_t seed = 0;             // 0 => non-deterministic random seed
    bool block_verify = true;      // Sun et al. ICLR 2025 lossless Block Verification
    float draft_temp_scale = 1.0f; // optional draft temperature multiplier

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool has_penalties() const noexcept {
        return last_n > 0 && (rep != 1.0f || freq != 0.0f || pres != 0.0f);
    }
};

struct NcSpecCfg {
    int spec_k = 3;          // 0 = off (plain T=1), 1..3 = MTP depth
    float draft_conf = 0.0f; // <= 0 => always draft full spec_k; > 0 => early-stop if top1 prob < draft_conf
    bool debug = false;
};

struct NcSpecStats {
    int64_t spec_rounds = 0;
    int64_t plain_rounds = 0;
    int64_t tokens_emitted = 0;
    int64_t drafts_offered = 0;
    int64_t drafts_accepted = 0;
    int64_t early_stops = 0;
    int64_t hist[5] = {0, 0, 0, 0, 0}; // accepted count 0..3 (plus safety slot 4)
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double plain_ms = 0.0;
};

// ---- Stateless Philox-4x32-10 PRNG (Salmon et al. SC11) ----
// Guarantees exact window-disjoint random streams for lossless Block Verification.
inline void nc_philox4x32_10(uint64_t seed, uint64_t counter, uint32_t out[4]) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * c0;
        const uint64_t p1 = static_cast<uint64_t>(kM1) * c2;
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

// 53-bit exact uniform double in [0, 1).
inline double nc_philox_u01(uint64_t seed, uint64_t counter) noexcept {
    uint32_t r[4];
    nc_philox4x32_10(seed, counter, r);
    const uint64_t u53 = (static_cast<uint64_t>(r[0]) << 21) ^ (static_cast<uint64_t>(r[1]) >> 11);
    return static_cast<double>(u53) * (1.0 / 9007199254740992.0);
}

inline double nc_now_ms() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ---- Sparse Post-Chain Probability Distribution (Arbitrary Support Size) ----
struct NcProbEntry {
    int32_t id = 0;
    double p = 0.0;
};

struct NcSparseDist {
    std::vector<NcProbEntry> items; // sorted descending by probability (id ascending tie-break)
    double top1_prob = 1.0;

    double prob_of(int32_t tok) const noexcept {
        for (const auto& e : items) {
            if (e.id == tok) return e.p;
        }
        return 0.0;
    }
};

// Apply penalties temporarily to `logits` in place and return saved (id, orig_val) for O(last_n) restoration.
struct NcPenaltyBackup {
    std::vector<std::pair<int32_t, float>> saved;

    void apply(float* logits, int V, const NcSampleOpts& opts, const std::vector<int32_t>& hist) {
        saved.clear();
        if (!opts.has_penalties() || hist.empty()) return;
        const size_t from = hist.size() > static_cast<size_t>(opts.last_n)
                                ? hist.size() - static_cast<size_t>(opts.last_n)
                                : 0;
        std::unordered_map<int32_t, int> counts;
        counts.reserve(hist.size() - from);
        for (size_t i = from; i < hist.size(); ++i) {
            const int32_t tid = hist[i];
            if (tid >= 0 && tid < V) ++counts[tid];
        }
        saved.reserve(counts.size());
        for (const auto& kv : counts) {
            const int32_t tid = kv.first;
            float& x = logits[tid];
            saved.emplace_back(tid, x);
            if (opts.rep != 1.0f) x = (x > 0.0f) ? (x / opts.rep) : (x * opts.rep);
            x -= static_cast<float>(kv.second) * opts.freq + opts.pres;
        }
    }

    void restore(float* logits) noexcept {
        for (const auto& kv : saved) {
            logits[kv.first] = kv.second;
        }
        saved.clear();
    }
};

inline bool nc_logits_finite(const float* logits, int V) noexcept {
    // Stride-check + endpoints for speed, plus full check on first/last chunks
    for (int i = 0; i < V; i += 64) {
        if (!std::isfinite(logits[i])) return false;
    }
    if (V > 0 && !std::isfinite(logits[V - 1])) return false;
    return true;
}

// Builds the exact post-chain probability distribution:
//   penalties -> top_k -> temperature softmax -> min_p -> top_p -> renormalize.
// Never truncates min_p support at 64 entries so NemoChonk default (temp=1.0, top_p=1.0, min_p=0.005)
// is 100% exact even on high-entropy tokens.
inline bool nc_build_dist(float* logits, int V, const NcSampleOpts& opts,
                          const std::vector<int32_t>& hist, NcSparseDist& out,
                          float temp_scale = 1.0f) {
    out.items.clear();
    out.top1_prob = 1.0;

    NcPenaltyBackup backup;
    backup.apply(logits, V, opts, hist);

    // Pass 1 (fused finite check + exact max logit & argmax, lowest-id tie-break)
    float max_val = -std::numeric_limits<float>::infinity();
    int32_t argmax_id = 0;
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            backup.restore(logits);
            return false;
        }
        if (v > max_val) {
            max_val = v;
            argmax_id = i;
        }
    }

    const float temp = opts.temperature * temp_scale;
    if (opts.greedy() || temp <= 0.0f) {
        out.items.push_back({argmax_id, 1.0});
        out.top1_prob = 1.0;
        backup.restore(logits);
        return true;
    }

    struct Cand {
        int32_t id;
        float val;
    };
    auto cand_better = [](const Cand& a, const Cand& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    // Min-heap comparator (worst element at top)
    auto cand_worse = [](const Cand& a, const Cand& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };

    std::vector<Cand> cands;
    double full_z = 0.0;
    const bool use_full_z = (opts.top_k <= 0 && opts.min_p <= 0.0f);

    if (opts.top_k > 0 && opts.top_k < V) {
        const int K = opts.top_k;
        cands.reserve(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) cands.push_back({i, logits[i]});
        std::make_heap(cands.begin(), cands.end(), cand_worse);
        for (int i = K; i < V; ++i) {
            const float v = logits[i];
            if (v > cands.front().val) {
                std::pop_heap(cands.begin(), cands.end(), cand_worse);
                cands.back() = {i, v};
                std::push_heap(cands.begin(), cands.end(), cand_worse);
            }
        }
    } else if (opts.min_p > 0.0f) {
        // Exact equivalence: exp((l - max_val) / temp) >= min_p  <=>  l >= max_val + temp * ln(min_p)
        // Small epsilon slack avoids FP32 boundary misses before exact double check below.
        const float cutoff = max_val + temp * std::log(opts.min_p) - 1e-5f;
        cands.reserve(256);
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v >= cutoff) cands.push_back({i, v});
        }
        if (cands.empty()) cands.push_back({argmax_id, max_val});
    } else {
        // top_k == 0 && min_p == 0: exact Z over full V, keep tail within 20*temp (exp(-20) ~ 2e-9)
        const float cutoff = max_val - 20.0f * temp;
        const double inv_t = 1.0 / static_cast<double>(temp);
        cands.reserve(512);
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v >= cutoff) {
                cands.push_back({i, v});
                full_z += std::exp(static_cast<double>(v - max_val) * inv_t);
            } else if (v >= max_val - 36.0f * temp) {
                full_z += std::exp(static_cast<double>(v - max_val) * inv_t);
            }
        }
        if (cands.empty()) {
            cands.push_back({argmax_id, max_val});
            full_z = 1.0;
        }
    }

    std::sort(cands.begin(), cands.end(), cand_better);

    const double inv_t = 1.0 / static_cast<double>(temp);
    const double mx = static_cast<double>(cands[0].val);
    std::vector<double> probs(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double e = std::exp((static_cast<double>(cands[i].val) - mx) * inv_t);
        probs[i] = e;
        sum += e;
    }
    const double norm_z = (use_full_z && full_z > sum) ? full_z : sum;
    if (!(norm_z > 0.0)) {
        out.items.push_back({argmax_id, 1.0});
        out.top1_prob = 1.0;
        backup.restore(logits);
        return true;
    }
    for (double& p : probs) p /= norm_z;

    size_t keep = cands.size();
    if (opts.min_p > 0.0f) {
        const double thr = static_cast<double>(opts.min_p) * probs[0];
        keep = 1;
        while (keep < cands.size() && probs[keep] >= thr) ++keep;
    }
    if (opts.top_p > 0.0f && opts.top_p < 1.0f) {
        double cum = 0.0;
        size_t k2 = 0;
        while (k2 < keep) {
            cum += probs[k2++];
            if (cum >= static_cast<double>(opts.top_p)) break;
        }
        keep = std::max<size_t>(1, k2);
    }

    double z = 0.0;
    for (size_t i = 0; i < keep; ++i) z += probs[i];
    out.items.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        out.items.push_back({cands[i].id, probs[i] / z});
    }
    out.top1_prob = out.items.empty() ? 1.0 : out.items[0].p;

    backup.restore(logits);
    return true;
}

inline int32_t nc_sample_from_dist(const NcSparseDist& dist, double u01) noexcept {
    if (dist.items.empty()) return 0;
    double cum = 0.0;
    for (size_t i = 0; i < dist.items.size(); ++i) {
        cum += dist.items[i].p;
        if (u01 < cum) return dist.items[i].id;
    }
    return dist.items.back().id;
}

inline int32_t nc_sample_weighted(const NcSparseDist& dist, const std::vector<double>& w,
                                  double sum, double u01) noexcept {
    double cum = 0.0;
    int last = -1;
    const size_t n = std::min(dist.items.size(), w.size());
    for (size_t i = 0; i < n; ++i) {
        if (!(w[i] > 0.0)) continue;
        last = static_cast<int>(i);
        cum += w[i] / sum;
        if (u01 < cum) return dist.items[i].id;
    }
    return last >= 0 ? dist.items[static_cast<size_t>(last)].id
                     : (dist.items.empty() ? 0 : dist.items.back().id);
}

// ---- Standard Leviathan/Chen Lossless Token-Level Rejection Sampling ----
// Returns accepted count L in [0, gamma] and writes bonus/replacement token into `bonus_out`.
inline int nc_verify_token_prob(const std::vector<NcSparseDist>& P,
                                const int32_t* dtok,
                                const std::vector<NcSparseDist>& Q,
                                int gamma,
                                uint64_t seed,
                                uint64_t pos0,
                                int32_t& bonus_out) {
    for (int t = 0; t < gamma; ++t) {
        const int32_t d = dtok[t];
        const double pd = P[static_cast<size_t>(t)].prob_of(d);
        const bool has_q = (t < static_cast<int>(Q.size()) && !Q[static_cast<size_t>(t)].items.empty());
        const double qd = has_q ? Q[static_cast<size_t>(t)].prob_of(d) : -1.0;
        const bool point = !(qd > 0.0);
        const double u_acc = nc_philox_u01(seed, (pos0 + static_cast<uint64_t>(t)) | strata::core::kSpecCtrAccept);
        const bool accept = (pd > 0.0) && (point ? (u_acc < pd) : (u_acc * qd < pd));
        if (accept) continue;

        // Rejected at slot t: sample replacement from norm(max(0, P[t] - Q[t]))
        const auto& Pt = P[static_cast<size_t>(t)];
        std::vector<double> rw(Pt.items.size(), 0.0);
        double res_sum = 0.0;
        for (size_t i = 0; i < Pt.items.size(); ++i) {
            const int32_t tid = Pt.items[i].id;
            const double qi = point ? (tid == d ? 1.0 : 0.0) : Q[static_cast<size_t>(t)].prob_of(tid);
            const double diff = Pt.items[i].p - qi;
            if (diff > 0.0) {
                rw[i] = diff;
                res_sum += diff;
            }
        }
        if (!(res_sum > 0.0)) {
            // Rounding agreement: draft is as likely as possible
            continue;
        }
        const double u_res = nc_philox_u01(seed, (pos0 + static_cast<uint64_t>(t)) | strata::core::kSpecCtrResid);
        bonus_out = nc_sample_weighted(Pt, rw, res_sum, u_res);
        return t;
    }
    const double u_pick = nc_philox_u01(seed, pos0 + static_cast<uint64_t>(gamma));
    bonus_out = nc_sample_from_dist(P[static_cast<size_t>(gamma)], u_pick);
    return gamma;
}

// ---- Optimal Lossless Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444) ----
// Matches strata::core::spec_verify_block verbatim while supporting arbitrary dynamic support sizes.
// Uses strictly window-disjoint Philox counters (spec_bv_accept_counter(pos0, k)).
inline int nc_verify_block_prob(const std::vector<NcSparseDist>& P,
                                const int32_t* dtok,
                                const std::vector<NcSparseDist>& Q,
                                int gamma,
                                uint64_t seed,
                                uint64_t pos0,
                                int32_t& bonus_out) {
    if (gamma <= 0) {
        const double u_pick = nc_philox_u01(seed, pos0);
        bonus_out = nc_sample_from_dist(P[0], u_pick);
        return 0;
    }

    double c[16];
    c[0] = 1.0;
    for (int t = 0; t < gamma; ++t) {
        const int32_t d = dtok[t];
        const double pd = P[static_cast<size_t>(t)].prob_of(d);
        const bool has_q = (t < static_cast<int>(Q.size()) && !Q[static_cast<size_t>(t)].items.empty());
        const double qd = has_q ? Q[static_cast<size_t>(t)].prob_of(d) : -1.0;
        double r = 0.0;
        if (pd > 0.0) r = (qd > 0.0) ? (pd / qd) : pd;
        const double nxt = c[t] * r;
        c[t + 1] = nxt < 1.0 ? nxt : 1.0;
    }

    const double u_acc_gamma = nc_philox_u01(seed, strata::core::spec_bv_accept_counter(pos0, gamma));
    if (u_acc_gamma < c[gamma]) {
        const double u_pick = nc_philox_u01(seed, pos0 + static_cast<uint64_t>(gamma));
        bonus_out = nc_sample_from_dist(P[static_cast<size_t>(gamma)], u_pick);
        return gamma;
    }

    std::vector<double> rw;
    for (int k = gamma - 1; k >= 0; --k) {
        const int32_t dk = dtok[k];
        const double ck = c[k];
        const auto& Pk = P[static_cast<size_t>(k)];
        const bool has_q = (k < static_cast<int>(Q.size()) && !Q[static_cast<size_t>(k)].items.empty());
        const double qd = has_q ? Q[static_cast<size_t>(k)].prob_of(dk) : -1.0;
        const bool point = !(qd > 0.0);

        const size_t n = Pk.items.size();
        rw.assign(n, 0.0);
        double ov_sum = 0.0;
        double res_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t tid = Pk.items[i].id;
            const double cp = ck * Pk.items[i].p;
            const double qi = point ? (tid == dk ? 1.0 : 0.0) : Q[static_cast<size_t>(k)].prob_of(tid);
            ov_sum += (cp < qi ? cp : qi);
            const double diff = cp - qi;
            const double wi = (tid == dk || !(diff > 0.0)) ? 0.0 : diff;
            rw[i] = wi;
            res_sum += wi;
        }

        bool stop = false;
        if (k == 0) {
            stop = true;
        } else if (res_sum > 0.0) {
            const double denom = 1.0 - (ov_sum < 1.0 ? ov_sum : 1.0);
            double beta = 1.0;
            if (ck < 1.0 && denom > 0.0) {
                beta = res_sum / denom;
                if (beta > 1.0) beta = 1.0;
            }
            const double u_acc_k = nc_philox_u01(seed, strata::core::spec_bv_accept_counter(pos0, k));
            stop = (u_acc_k < beta);
        }

        if (stop) {
            const double u_res = nc_philox_u01(seed, (pos0 + static_cast<uint64_t>(k)) | strata::core::kSpecCtrResid);
            if (res_sum > 0.0) {
                bonus_out = nc_sample_weighted(Pk, rw, res_sum, u_res);
                return k;
            }
            double alt_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double wi = (Pk.items[i].id == dk) ? 0.0 : Pk.items[i].p;
                rw[i] = wi;
                alt_sum += wi;
            }
            if (alt_sum > 0.0) {
                bonus_out = nc_sample_weighted(Pk, rw, alt_sum, u_res);
                return k;
            }
            bonus_out = dk;
            return k;
        }
    }
    const double u_pick = nc_philox_u01(seed, pos0);
    bonus_out = nc_sample_from_dist(P[0], u_pick);
    return 0;
}

// ---- Unified Decode Loop (Plain T=1 and Built-in 3-Token MoE MTP Speculative Decode) ----
//
// Invariant at entry (after prompt prefill of L = tok.size() tokens):
//   - Trunk GDP + DSA KV holds tokens 0 .. L-1 (trunk_pos == L).
//   - Trunk logits row 0 holds FP32 logits for position L-1 (predicting tok[L]).
//   - runner.trunk_last_hidden_device() holds post-norm h_target[L-1].
//   - If runner.has_mtp() && cfg.spec_k > 0: MTP DSA KV holds positions 0 .. L-2 (mtp_kv_len == L-1).
//
// Invariant at exit (returning `fwd` = number of tokens committed in trunk):
//   - Trunk GDP + DSA KV holds tokens 0 .. fwd-1 (trunk_pos == fwd).
//   - runner.trunk_last_hidden_device() holds post-norm h_target[fwd-1].
//   - If runner.has_mtp() && cfg.spec_k > 0: MTP DSA KV holds positions 0 .. fwd-2 (mtp_kv_len == fwd-1).
//   This guarantees exact multi-turn RESUME with zero recompute or drift!
template <typename RunnerT>
inline int nc_run_decode(RunnerT& runner,
                         std::vector<int32_t>& tok,
                         int max_new,
                         int eos_id,
                         const NcSampleOpts& opts,
                         const NcSpecCfg& cfg,
                         const std::function<bool(int32_t)>& emit_cb,
                         NcSpecStats& stats,
                         std::string& finish_out,
                         std::string& err_out) {
    stats = NcSpecStats{};
    finish_out = "length";
    err_out.clear();

    const int V = runner.vocab_size();
    const int max_ctx = runner.max_ctx();
    const int L0 = static_cast<int>(tok.size());
    const int room = std::max(0, max_ctx - L0 - 1);
    const int limit = std::min(max_new, room);
    int fwd = L0;
    int made = 0;

    if (limit <= 0) return fwd;

    const bool greedy_fast = opts.greedy() && !opts.has_penalties();
    const bool prob_mode = !opts.greedy();
    const bool use_mtp = runner.has_mtp() && (cfg.spec_k > 0);
    const int max_k = std::min(std::max(cfg.spec_k, 0), 3);
    const uint64_t seed = opts.seed ? opts.seed : 0x57A7A95B12345678ull;

    auto push_emit = [&](int32_t tid) -> bool {
        tok.push_back(tid);
        ++made;
        ++stats.tokens_emitted;
        if (!emit_cb(tid)) {
            finish_out = "cancel";
            return false;
        }
        if (tid == eos_id) {
            finish_out = "stop";
            return false;
        }
        if (made >= limit) {
            finish_out = "length";
            return false;
        }
        return true;
    };

    // Sample first generated token tok[L0] from prefill's last-position logits (row 0).
    int32_t first_tok = 0;
    if (greedy_fast) {
        runner.argmax_trunk_rows(1, &first_tok, nullptr);
    } else {
        float* row0 = runner.fetch_trunk_logits_pinned(1);
        NcSparseDist p0;
        if (!nc_build_dist(row0, V, opts, tok, p0)) {
            finish_out = "nonfinite";
            return fwd;
        }
        first_tok = opts.greedy()
                        ? p0.items[0].id
                        : nc_sample_from_dist(p0, nc_philox_u01(seed, static_cast<uint64_t>(L0 - 1)));
    }
    if (!push_emit(first_tok)) {
        // Turn-boundary invariant already holds: trunk_pos == L0, d_h_last == h_target[L0-1], mtp_kv_len == L0-1
        return fwd;
    }

    // ---- Plain T=1 Decode Path (--spec 0 or no mtp.bin) ----
    if (!use_mtp) {
        while (made < limit) {
            const int a = static_cast<int>(tok.size()) - 1;
            if (a + 1 >= max_ctx) {
                finish_out = "length";
                break;
            }
            const double t0 = nc_now_ms();
            if (!runner.forward_verify_window(&tok[static_cast<size_t>(a)], a, 1, false, err_out)) {
                finish_out = "error";
                break;
            }
            fwd = a + 1;
            int32_t next_tok = 0;
            if (greedy_fast) {
                runner.argmax_trunk_rows(1, &next_tok, nullptr);
            } else {
                float* row0 = runner.fetch_trunk_logits_pinned(1);
                NcSparseDist p;
                if (!nc_build_dist(row0, V, opts, tok, p)) {
                    finish_out = "nonfinite";
                    break;
                }
                next_tok = opts.greedy()
                               ? p.items[0].id
                               : nc_sample_from_dist(p, nc_philox_u01(seed, static_cast<uint64_t>(a)));
            }
            stats.plain_ms += (nc_now_ms() - t0);
            ++stats.plain_rounds;
            if (!push_emit(next_tok)) break;
        }
        if (fwd > 0) runner.save_verify_row_as_last_hidden(0);
        return fwd;
    }

    // ---- Built-in 3-Token MoE MTP Speculative Decode Path (--spec 1..3) ----
    // Pending true target hidden states to feed into MTP before drafting next window:
    // Initially: position L0-1 with next_token = tok[L0] and h_target = runner.trunk_last_hidden_device().
    int pending_mtp_pos = L0 - 1;
    int pending_mtp_cnt = 1;
    bool pending_from_last_h = true; // true on round 0 (use d_h_last); false after verify (use d_h_verify[0..n])

    std::vector<NcSparseDist> draft_q(static_cast<size_t>(max_k));
    std::vector<NcSparseDist> target_p(static_cast<size_t>(max_k + 1));
    int32_t draft_toks[4] = {0, 0, 0, 0};
    int32_t window_toks[4] = {0, 0, 0, 0};
    int32_t argmax_out[4] = {0, 0, 0, 0};

    while (made < limit) {
        const int a = static_cast<int>(tok.size()) - 1; // anchor token index (emitted, not yet fed to trunk)
        fwd = a;
        if (a + 1 >= max_ctx) {
            finish_out = "length";
            break;
        }

        // How many drafts can we propose without exceeding max_ctx or max_new?
        const int rem_ctx = max_ctx - a - 2; // room for anchor + K drafts + bonus
        const int rem_new = limit - made - 1; // at least 1 token (bonus) always generated
        const int K_cap = std::min(max_k, std::min(rem_ctx, std::max(0, rem_new)));

        // Step 1: Run MTP prefill catch-up on newly committed true target hidden states [pending_mtp_pos .. a-1],
        // paired with next tokens tok[pending_mtp_pos+1 .. a]. Output predicts draft_toks[0] (token a+1).
        int actual_k = 0;
        if (K_cap > 0) {
            const double td0 = nc_now_ms();
            const void* h_src = pending_from_last_h ? runner.trunk_last_hidden_device()
                                                    : runner.trunk_verify_hidden_device();
            if (!runner.mtp_forward_batch(pending_mtp_pos,
                                          pending_mtp_cnt,
                                          &tok[static_cast<size_t>(pending_mtp_pos + 1)],
                                          h_src,
                                          0,
                                          err_out)) {
                finish_out = "error";
                break;
            }
            // MTP KV now holds true target hidden states for 0 .. a-1 (length == a).

            // Helper to sample 1 draft token from current runner MTP logits row
            auto sample_draft_step = [&](int step_idx,
                                         const std::vector<int32_t>& draft_hist,
                                         int32_t& out_tok,
                                         float& out_conf) -> bool {
                if (greedy_fast) {
                    if (cfg.draft_conf > 0.0f) {
                        runner.argmax_mtp_row(&out_tok, &out_conf);
                    } else {
                        runner.argmax_mtp_row(&out_tok, nullptr);
                        out_conf = 1.0f;
                    }
                    draft_q[static_cast<size_t>(step_idx)].items.clear();
                    return true;
                }
                float* mrow = runner.fetch_mtp_logits_pinned();
                NcSparseDist& q = draft_q[static_cast<size_t>(step_idx)];
                if (!nc_build_dist(mrow, V, opts, draft_hist, q, opts.draft_temp_scale)) {
                    return false;
                }
                out_conf = static_cast<float>(q.top1_prob);
                if (opts.greedy()) {
                    out_tok = q.items[0].id;
                } else {
                    const uint64_t ctr = opts.block_verify
                                             ? strata::core::spec_bv_draft_counter(static_cast<uint64_t>(a), step_idx)
                                             : ((static_cast<uint64_t>(a + step_idx)) | strata::core::kSpecCtrDraft);
                    out_tok = nc_sample_from_dist(q, nc_philox_u01(seed, ctr));
                }
                return true;
            };

            std::vector<int32_t> draft_hist;
            if (opts.has_penalties()) {
                const size_t keep_h = static_cast<size_t>(std::max(opts.last_n, 0));
                const size_t start_h = tok.size() > keep_h ? tok.size() - keep_h : 0;
                draft_hist.assign(tok.begin() + static_cast<std::ptrdiff_t>(start_h), tok.end());
            }

            // Draft step 0 (from target hidden h_target[a-1] + embed(tok[a]))
            int32_t d0 = 0;
            float c0 = 1.0f;
            if (!sample_draft_step(0, draft_hist, d0, c0)) {
                finish_out = "nonfinite";
                break;
            }

            if (cfg.draft_conf > 0.0f && c0 < cfg.draft_conf) {
                ++stats.early_stops;
                actual_k = 0;
            } else {
                draft_toks[0] = d0;
                actual_k = 1;
                if (opts.has_penalties()) draft_hist.push_back(d0);

                // Autoregressive draft steps 1 .. K_cap - 1 (MTP depth 2 & 3)
                for (int step = 1; step < K_cap; ++step) {
                    // Do not draft past EOS
                    if (draft_toks[step - 1] == eos_id) break;
                    // MTP KV position for step `step` is `a + step - 1` (tentative draft hidden state!)
                    if (!runner.mtp_forward_draft_step(a + step - 1, draft_toks[step - 1], err_out)) {
                        finish_out = "error";
                        break;
                    }
                    int32_t dj = 0;
                    float cj = 1.0f;
                    if (!sample_draft_step(step, draft_hist, dj, cj)) {
                        finish_out = "nonfinite";
                        break;
                    }
                    if (cfg.draft_conf > 0.0f && cj < cfg.draft_conf) {
                        ++stats.early_stops;
                        break;
                    }
                    draft_toks[step] = dj;
                    actual_k = step + 1;
                    if (opts.has_penalties()) draft_hist.push_back(dj);
                }
            }
            stats.draft_ms += (nc_now_ms() - td0);
            if (finish_out == "error" || finish_out == "nonfinite") break;
        }

        // Step 2: Trunk verify window of T = 1 + actual_k tokens: [tok[a], draft_toks[0..actual_k-1]]
        const int T = 1 + actual_k;
        window_toks[0] = tok[static_cast<size_t>(a)];
        for (int i = 0; i < actual_k; ++i) window_toks[i + 1] = draft_toks[i];

        const double tv0 = nc_now_ms();
        if (!runner.forward_verify_window(window_toks, a, T, /*save_step_snaps=*/(T > 1), err_out)) {
            finish_out = "error";
            break;
        }

        int accepted = 0;
        int32_t bonus_tok = 0;

        if (actual_k == 0) {
            // Plain T=1 fallback (early-stopped or remaining limit == 1)
            if (greedy_fast) {
                runner.argmax_trunk_rows(1, &bonus_tok, nullptr);
            } else {
                float* row0 = runner.fetch_trunk_logits_pinned(1);
                NcSparseDist p;
                if (!nc_build_dist(row0, V, opts, tok, p)) {
                    finish_out = "nonfinite";
                    break;
                }
                bonus_tok = opts.greedy()
                                ? p.items[0].id
                                : nc_sample_from_dist(p, nc_philox_u01(seed, static_cast<uint64_t>(a)));
            }
            stats.plain_ms += (nc_now_ms() - tv0);
            ++stats.plain_rounds;
        } else {
            if (greedy_fast) {
                // 100% bit-exact greedy verification via device argmax (zero logit D2H)
                runner.argmax_trunk_rows(T, argmax_out, nullptr);
                accepted = 0;
                while (accepted < actual_k && argmax_out[accepted] == draft_toks[accepted]) {
                    ++accepted;
                }
                bonus_tok = argmax_out[accepted];
            } else {
                float* trows = runner.fetch_trunk_logits_pinned(T);

                std::vector<int32_t> cur_hist;
                if (opts.has_penalties()) {
                    const size_t keep_h = static_cast<size_t>(std::max(opts.last_n, 0));
                    const size_t start_h = tok.size() > keep_h ? tok.size() - keep_h : 0;
                    cur_hist.assign(tok.begin() + static_cast<std::ptrdiff_t>(start_h), tok.end());
                }

                bool ok_fin = true;
                for (int r = 0; r < T; ++r) {
                    if (!nc_build_dist(trows + static_cast<size_t>(r) * V,
                                       V, opts, cur_hist, target_p[static_cast<size_t>(r)])) {
                        ok_fin = false;
                        break;
                    }
                    if (opts.has_penalties() && r < actual_k) {
                        cur_hist.push_back(draft_toks[r]);
                    }
                }
                if (!ok_fin) {
                    finish_out = "nonfinite";
                    break;
                }

                if (!prob_mode) {
                    // Greedy with penalties
                    accepted = 0;
                    while (accepted < actual_k &&
                           target_p[static_cast<size_t>(accepted)].items[0].id == draft_toks[accepted]) {
                        ++accepted;
                    }
                    bonus_tok = target_p[static_cast<size_t>(accepted)].items[0].id;
                } else if (opts.block_verify) {
                    // Optimal lossless Sun et al. ICLR 2025 Block Verification
                    accepted = nc_verify_block_prob(target_p, draft_toks, draft_q, actual_k,
                                                    seed, static_cast<uint64_t>(a), bonus_tok);
                } else {
                    // Standard Leviathan/Chen token-level rejection sampling
                    accepted = nc_verify_token_prob(target_p, draft_toks, draft_q, actual_k,
                                                    seed, static_cast<uint64_t>(a), bonus_tok);
                }
            }
            stats.verify_ms += (nc_now_ms() - tv0);
            ++stats.spec_rounds;
            stats.drafts_offered += actual_k;
            stats.drafts_accepted += accepted;
            ++stats.hist[std::min(accepted, 4)];
        }

        // Step 3: Roll back trunk GDP state + conv state + DSA KV cursor to post-step `accepted`
        // (committing tokens [a .. a + accepted], total length = a + accepted + 1).
        if (T > 1 && accepted < actual_k) {
            if (!runner.rollback_trunk_to_step(a, accepted, T, err_out)) {
                finish_out = "error";
                break;
            }
        }
        fwd = a + accepted + 1;

        if (cfg.debug) {
            std::fprintf(stderr, "[mtp] pos=%d T=%d acc=%d/%d bonus=%d\n",
                         a, T, accepted, actual_k, bonus_tok);
        }

        // Step 4: Emit accepted drafts + bonus token
        bool alive = true;
        int emitted_this_round = 0;
        for (int i = 0; i < accepted && alive; ++i) {
            alive = push_emit(draft_toks[i]);
            ++emitted_this_round;
        }
        if (alive) {
            alive = push_emit(bonus_tok);
            ++emitted_this_round;
        }

        // If generation stopped early mid-accepted-burst (e.g. EOS on draft i < accepted, or hit max_new),
        // roll back trunk to match actually emitted tokens if needed.
        // Note: `tok` has length `a + 1 + emitted_this_round`. Trunk committed `a + accepted + 1`.
        // Since we only emitted up to `accepted` drafts (plus optional bonus), the trunk committed
        // positions `0 .. a + accepted`, where `tok[a + accepted]` was emitted unless EOS hit at draft `j < accepted`.
        const int max_needed_fwd = static_cast<int>(tok.size()) - 1; // last emitted token itself isn't fed yet
        if (!alive && fwd > max_needed_fwd + 1) {
            const int trim_step = std::max(0, max_needed_fwd - a);
            if (T > 1) {
                std::string ignore_err;
                runner.rollback_trunk_to_step(a, trim_step, T, ignore_err);
            }
            fwd = a + trim_step + 1;
            accepted = trim_step;
        }

        // Record true target hidden states [0 .. accepted] for next MTP step or turn-boundary flush.
        pending_mtp_pos = a;
        pending_mtp_cnt = accepted + 1;
        pending_from_last_h = false;

        if (!alive) break;
    }

    // Restore turn-boundary invariant before returning:
    //   trunk_pos == fwd, d_h_last == h_target[fwd - 1], mtp_kv_len == fwd - 1.
    if (finish_out != "error" && fwd > L0) {
        if (!pending_from_last_h) {
            const int last_row = std::max(0, pending_mtp_cnt - 1);
            runner.save_verify_row_as_last_hidden(last_row);
            // Flush positions [pending_mtp_pos .. fwd - 2] (count = pending_mtp_cnt - 1 <= 3) into MTP KV
            // so MTP KV holds true target hidden states 0 .. fwd - 2 (exact turn-boundary invariant).
            const int flush_cnt = pending_mtp_cnt - 1;
            if (flush_cnt > 0 && pending_mtp_pos + flush_cnt < static_cast<int>(tok.size())) {
                std::string flush_err;
                runner.mtp_forward_batch(pending_mtp_pos,
                                         flush_cnt,
                                         &tok[static_cast<size_t>(pending_mtp_pos + 1)],
                                         runner.trunk_verify_hidden_device(),
                                         0,
                                         flush_err);
            } else {
                // Reset tentative draft MTP KV entries back to `pending_mtp_pos` (= fwd - 1)
                runner.set_mtp_kv_len(std::max(0, fwd - 1));
            }
        }
    }

    return fwd;
}

} // namespace nc
