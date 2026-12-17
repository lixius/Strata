// engine/src/nemochonk/nc_main.cpp - Standalone CLI, --serve text pipe server,
// Turn-Boundary Prefix State Cache (Resident + RAM LRU + Optional SSD Spill),
// --bench, and --verify-oracle for NemoChonk-Nano-95B-A7B on MI50 (gfx906).
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "nc_format.h"
#include "nc_model.hpp"
#include "nc_mtp_spec.hpp"

namespace nc {

// ============================================================================
// Protocol Output & Async Stdin Line Reader (STOP works mid-request)
// ============================================================================

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fputs(buf, stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = st_->stop;

    void start() {
        std::thread([st = st_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                    line.pop_back();
                }
                if (line == "STOP") {
                    st->stop.store(true, std::memory_order_release);
                    continue;
                }
                const bool quit = (line == "QUIT");
                {
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->lines.push_back(std::move(line));
                }
                st->cv.notify_one();
                if (quit) break;
            }
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->eof = true;
            }
            st->cv.notify_all();
        }).detach();
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->cv.wait(lk, [this] { return !st_->lines.empty() || st_->eof; });
        if (st_->lines.empty()) return false;
        out = std::move(st_->lines.front());
        st_->lines.pop_front();
        return true;
    }
};

// ============================================================================
// GEN Line Parser & Token ID List Parser
// ============================================================================

inline bool parse_id_list(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        while (p < s.size() && (s[p] == ',' || s[p] == ' ')) ++p;
        if (p >= s.size()) break;
        char* end = nullptr;
        long v = std::strtol(s.c_str() + p, &end, 10);
        if (end == s.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(end - s.c_str());
        if (p < s.size() && s[p] == ',') ++p;
    }
    return !out.empty();
}

struct GenReq {
    int max_new = 0;
    NcSampleOpts s{};
    int spec_override = -1;       // <0 => use server default
    float draft_conf_override = -1.0f; // <0 => use server default
    std::vector<int32_t> ids;
};

inline bool parse_gen_line(const std::string& line, const NcSampleOpts& def_s,
                           GenReq& r, std::string& err) {
    r = GenReq{};
    r.s = def_s;

    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] <id,id,...>";
        return false;
    }
    char* e = nullptr;
    long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e != '\0' || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = static_cast<int>(mn);

    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        const std::string key = w[k].substr(0, eq);
        const std::string val = w[k].substr(eq + 1);
        const double d = std::atof(val.c_str());
        if (key == "temperature") r.s.temperature = static_cast<float>(d);
        else if (key == "top_p") r.s.top_p = static_cast<float>(d);
        else if (key == "top_k") r.s.top_k = static_cast<int>(d);
        else if (key == "min_p") r.s.min_p = static_cast<float>(d);
        else if (key == "penalty_repeat") r.s.rep = static_cast<float>(d);
        else if (key == "penalty_freq") r.s.freq = static_cast<float>(d);
        else if (key == "penalty_present") r.s.pres = static_cast<float>(d);
        else if (key == "penalty_last_n") r.s.last_n = static_cast<int>(d);
        else if (key == "seed") r.s.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "spec") r.spec_override = static_cast<int>(d);
        else if (key == "draft_conf") r.draft_conf_override = static_cast<float>(d);
        else if (key == "block_verify") r.s.block_verify = (d != 0.0);
        else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe" || key == "prefill") {
            continue;
        } else {
            // Gracefully ignore unknown optional serve keys rather than failing requests
            continue;
        }
    }

    if (!parse_id_list(w.back(), r.ids, err)) {
        return false;
    }
    return true;
}

// ============================================================================
// Turn-Boundary Prefix State Cache (Resident Dual-Checkpoint + RAM LRU + Optional SSD Spill)
// ============================================================================
//
// Because NemoChonk has 32 recurrent GDP layers, resumption is exact at saved turn-boundary
// checkpoints (prompt-end checkpoint `ckpt_prompt` + turn-end `live_fwd`), plus append-only
// 8+1 DSA KV/Indexer states.
// - Resident live extension (Turn N+1 extends Turn N): 0 ms restore!
// - Resident prompt-end rewind (e.g. client strips [THINK]...[/THINK]): ~1 ms GDP restore, 0 KV copy!
// - Multi-conversation RAM LRU: <25 ms restore!
// - Optional SSD spill (disabled when --conversation-spill-mib 0): <100 ms NVMe restore!

struct NcConvDiskHeader {
    char     magic[8];          // "NCCC0001"
    uint32_t hdr_bytes;         // 512
    uint32_t has_mtp;           // 0 or 1
    uint64_t pack_fingerprint;  // must match runner.info().pack_fingerprint
    uint64_t gdp_bytes;         // exact gdp_state_bytes()
    uint64_t kv_row_bytes;      // exact dsa_kv_row_bytes()
    int32_t  live_pos;          // tokens [0..live_pos-1]
    int32_t  prompt_pos;        // <= 0 if absent, else < live_pos
    uint8_t  pad[512 - 8 - 8 - 24 - 8];
};
static_assert(sizeof(NcConvDiskHeader) == 512, "NcConvDiskHeader must be 512 bytes");

struct NcConvRamEntry {
    uint64_t key = 0;
    double last_used = 0.0;
    std::vector<int32_t> toks; // length == live_pos
    int live_pos = 0;
    int prompt_pos = -1;
    std::vector<uint8_t> gdp_live;
    std::vector<uint8_t> gdp_prompt;
    std::vector<uint8_t> dsa_kv; // live_pos * kv_row_bytes
    size_t bytes() const noexcept {
        return toks.size() * 4 + gdp_live.size() + gdp_prompt.size() + dsa_kv.size();
    }
};

struct NcConvDiskMeta {
    std::string path;
    uint64_t key = 0;
    double last_used = 0.0;
    uint64_t file_bytes = 0;
    int live_pos = 0;
    int prompt_pos = -1;
    std::vector<int32_t> toks;
};

struct NcConvCacheOpts {
    size_t ram_mib = 4096;
    int ram_slots = 8;
    std::string spill_dir;
    size_t spill_mib = 0;      // 0 => SSD spill completely disabled
    bool spill_persist = false;
    int min_tokens = 512;
};

class NcConvCache {
public:
    // Resident live sequence tracking
    std::vector<int32_t> live_toks;
    int live_fwd = 0;
    int ckpt_prompt_pos = -1;
    std::vector<uint8_t> ckpt_prompt_gdp;
    bool dirty = false;

    void init(const NcRunner& r, const NcConvCacheOpts& o) {
        opts_ = o;
        pack_fp_ = r.info().pack_fingerprint;
        has_mtp_ = r.has_mtp();
        gdp_bytes_ = r.gdp_state_bytes();
        kv_row_bytes_ = r.dsa_kv_row_bytes();
        ram_budget_ = opts_.ram_mib << 20;
        ssd_budget_ = opts_.spill_mib << 20;
        ssd_on_ = (!opts_.spill_dir.empty() && ssd_budget_ > 0);
        if (ssd_on_) {
            std::error_code ec;
            std::filesystem::create_directories(opts_.spill_dir, ec);
            if (ec) {
                std::fprintf(stderr, "[convcache] cannot create spill dir %s (%s); SSD tier disabled\n",
                             opts_.spill_dir.c_str(), ec.message().c_str());
                ssd_on_ = false;
            } else if (opts_.spill_persist) {
                scan_ssd();
            } else {
                // Non-persistent spill mode: clean stale temp files only; do not adopt old conversations
                clean_tmp_ssd();
            }
        }
        std::fprintf(stderr,
                     "[convcache] RAM tier: %zu MiB (%d slots) | SSD tier: %s%s (%zu MiB, %zu adopted, min_tok=%d)\n",
                     opts_.ram_mib, opts_.ram_slots,
                     ssd_on_ ? opts_.spill_dir.c_str() : "OFF",
                     (ssd_on_ && opts_.spill_persist) ? " [persist]" : "",
                     opts_.spill_mib, disk_.size(), opts_.min_tokens);
    }

    size_t ram_mib() const noexcept { return opts_.ram_mib; }
    size_t ssd_mib() const noexcept { return ssd_on_ ? opts_.spill_mib : 0; }

    static int common_prefix(const int32_t* a, int na, const std::vector<int32_t>& b) noexcept {
        const int n = std::min(na, static_cast<int>(b.size()));
        int i = 0;
        while (i < n && a[i] == b[static_cast<size_t>(i)]) ++i;
        return i;
    }

    void save_prompt_checkpoint(const NcRunner& r, int pos) {
        if (pos <= 0 || gdp_bytes_ == 0) {
            ckpt_prompt_pos = -1;
            return;
        }
        ckpt_prompt_gdp.resize(gdp_bytes_);
        std::string err;
        if (r.export_gdp_state(ckpt_prompt_gdp.data(), gdp_bytes_, err)) {
            ckpt_prompt_pos = pos;
        } else {
            ckpt_prompt_pos = -1;
        }
    }

    // Attempt to resume `q_ids` from Resident Live / Resident Prompt-End / RAM LRU / SSD Spill.
    // Returns resumed prefix length `start` in [0, T0 - 1]. Leaves GPU state ready at `start`.
    int prepare_for_prompt(NcRunner& r, const std::vector<int32_t>& q_ids) {
        const int T0 = static_cast<int>(q_ids.size());
        if (T0 <= 1) {
            maybe_park_live(r);
            r.reset_states();
            live_fwd = 0;
            ckpt_prompt_pos = -1;
            return 0;
        }

        // 1. Check resident GPU live sequence & prompt-end checkpoint first (0..1 ms!)
        int best_res_start = 0;
        bool best_res_from_ckpt = false;
        if (live_fwd > 0 && static_cast<int>(live_toks.size()) >= live_fwd) {
            const int c = common_prefix(live_toks.data(), live_fwd, q_ids);
            if (c >= live_fwd && live_fwd < T0) {
                best_res_start = live_fwd;
                best_res_from_ckpt = false;
            } else if (ckpt_prompt_pos > 0 && ckpt_prompt_pos <= live_fwd &&
                       c >= ckpt_prompt_pos && ckpt_prompt_pos < T0) {
                best_res_start = ckpt_prompt_pos;
                best_res_from_ckpt = true;
            }
        }

        // 2. Check RAM LRU & SSD Spill for any strictly better match
        int best_ram_idx = -1, best_ram_start = best_res_start;
        bool best_ram_prompt = false;
        for (size_t i = 0; i < ram_.size(); ++i) {
            const auto& e = ram_[i];
            const int c = common_prefix(e.toks.data(), e.live_pos, q_ids);
            if (c >= e.live_pos && e.live_pos < T0 && e.live_pos > best_ram_start) {
                best_ram_idx = static_cast<int>(i);
                best_ram_start = e.live_pos;
                best_ram_prompt = false;
            } else if (e.prompt_pos > 0 && c >= e.prompt_pos && e.prompt_pos < T0 && e.prompt_pos > best_ram_start) {
                best_ram_idx = static_cast<int>(i);
                best_ram_start = e.prompt_pos;
                best_ram_prompt = true;
            }
        }

        int best_ssd_idx = -1, best_ssd_start = best_ram_start;
        bool best_ssd_prompt = false;
        if (ssd_on_) {
            for (size_t i = 0; i < disk_.size(); ++i) {
                const auto& e = disk_[i];
                const int c = common_prefix(e.toks.data(), e.live_pos, q_ids);
                if (c >= e.live_pos && e.live_pos < T0 && e.live_pos > best_ssd_start) {
                    best_ssd_idx = static_cast<int>(i);
                    best_ssd_start = e.live_pos;
                    best_ssd_prompt = false;
                } else if (e.prompt_pos > 0 && c >= e.prompt_pos && e.prompt_pos < T0 && e.prompt_pos > best_ssd_start) {
                    best_ssd_idx = static_cast<int>(i);
                    best_ssd_start = e.prompt_pos;
                    best_ssd_prompt = true;
                }
            }
        }

        // Case A: Restore from SSD
        if (best_ssd_idx >= 0) {
            const uint64_t target_key = disk_[static_cast<size_t>(best_ssd_idx)].key;
            maybe_park_live(r);
            size_t idx = disk_.size();
            for (size_t i = 0; i < disk_.size(); ++i) {
                if (disk_[i].key == target_key) { idx = i; break; }
            }
            if (idx < disk_.size()) {
                std::string err;
                const double t0 = nc_now_ms();
                if (restore_from_ssd(r, idx, best_ssd_prompt, err)) {
                    std::fprintf(stderr, "[convcache] restored %d tok from SSD in %.1f ms\n",
                                 best_ssd_start, nc_now_ms() - t0);
                    live_toks.assign(q_ids.begin(), q_ids.begin() + best_ssd_start);
                    live_fwd = best_ssd_start;
                    ckpt_prompt_pos = -1;
                    dirty = false;
                    return best_ssd_start;
                }
                std::fprintf(stderr, "[convcache] SSD restore failed (%s); falling back to cold prefill\n", err.c_str());
            }
            r.reset_states();
            live_fwd = 0;
            ckpt_prompt_pos = -1;
            return 0;
        }

        // Case B: Restore from RAM LRU
        if (best_ram_idx >= 0) {
            const uint64_t target_key = ram_[static_cast<size_t>(best_ram_idx)].key;
            maybe_park_live(r);
            size_t idx = ram_.size();
            for (size_t i = 0; i < ram_.size(); ++i) {
                if (ram_[i].key == target_key) { idx = i; break; }
            }
            if (idx < ram_.size()) {
                std::string err;
                const double t0 = nc_now_ms();
                if (restore_from_ram(r, ram_[idx], best_ram_prompt, err)) {
                    ram_[idx].last_used = now_wall();
                    std::fprintf(stderr, "[convcache] restored %d tok from RAM in %.1f ms\n",
                                 best_ram_start, nc_now_ms() - t0);
                    live_toks.assign(q_ids.begin(), q_ids.begin() + best_ram_start);
                    live_fwd = best_ram_start;
                    ckpt_prompt_pos = -1;
                    dirty = false;
                    return best_ram_start;
                }
                std::fprintf(stderr, "[convcache] RAM restore failed (%s)\n", err.c_str());
            }
            r.reset_states();
            live_fwd = 0;
            ckpt_prompt_pos = -1;
            return 0;
        }

        // Case C: Resident GPU hit (either exact live extension or prompt-end rewind!)
        if (best_res_start > 0) {
            if (best_res_from_ckpt) {
                std::string err;
                const double t0 = nc_now_ms();
                if (r.import_gdp_state(ckpt_prompt_gdp.data(), gdp_bytes_, err)) {
                    r.set_kv_cursors(best_res_start, std::max(0, best_res_start - 1));
                    std::fprintf(stderr, "[convcache] resident prompt-end rewind to %d tok in %.2f ms\n",
                                 best_res_start, nc_now_ms() - t0);
                    live_fwd = best_res_start;
                    return best_res_start;
                }
                r.reset_states();
                live_fwd = 0;
                ckpt_prompt_pos = -1;
                return 0;
            }
            // Exact live extension: GPU already holds exact GDP + DSA KV + MTP KV(live_fwd-1) + d_h_last!
            r.set_kv_cursors(best_res_start, std::max(0, best_res_start - 1));
            return best_res_start;
        }

        // Case D: Cache miss -> park current live conversation if worthy, then cold start
        maybe_park_live(r);
        r.reset_states();
        live_fwd = 0;
        ckpt_prompt_pos = -1;
        dirty = false;
        return 0;
    }

    void maybe_park_live(const NcRunner& r) {
        if (!dirty || live_fwd < opts_.min_tokens || static_cast<int>(live_toks.size()) < live_fwd) {
            return;
        }
        if (ram_budget_ == 0 && !ssd_on_) return;
        const double t0 = nc_now_ms();
        NcConvRamEntry e;
        e.live_pos = live_fwd;
        e.prompt_pos = (ckpt_prompt_pos > 0 && ckpt_prompt_pos < live_fwd && ckpt_prompt_gdp.size() == gdp_bytes_)
                           ? ckpt_prompt_pos
                           : -1;
        e.toks.assign(live_toks.begin(), live_toks.begin() + live_fwd);
        e.key = hash_toks(e.toks);
        e.last_used = now_wall();
        e.gdp_live.resize(gdp_bytes_);
        e.dsa_kv.resize(static_cast<size_t>(live_fwd) * kv_row_bytes_);
        std::string err;
        if (!r.export_gdp_state(e.gdp_live.data(), gdp_bytes_, err) ||
            !r.export_dsa_kv_range(0, live_fwd, e.dsa_kv.data(), e.dsa_kv.size(), err)) {
            std::fprintf(stderr, "[convcache] park export failed: %s\n", err.c_str());
            return;
        }
        if (e.prompt_pos > 0) e.gdp_prompt = ckpt_prompt_gdp;

        // Deduplicate superseded prefixes in RAM
        for (size_t i = 0; i < ram_.size();) {
            if (ram_[i].key == e.key ||
                (ram_[i].live_pos <= e.live_pos &&
                 common_prefix(ram_[i].toks.data(), ram_[i].live_pos, e.toks) == ram_[i].live_pos)) {
                ram_.erase(ram_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }

        if (ssd_on_) {
            write_to_ssd(e);
        }

        if (ram_budget_ > 0 && opts_.ram_slots > 0 && e.bytes() <= ram_budget_) {
            ram_.push_back(std::move(e));
            evict_ram();
        }
        dirty = false;
        std::fprintf(stderr, "[convcache] parked %d tok (%.1f MiB) in %.1f ms\n",
                     live_fwd,
                     (static_cast<double>(live_fwd) * kv_row_bytes_ + gdp_bytes_) / (1024.0 * 1024.0),
                     nc_now_ms() - t0);
    }

private:
    NcConvCacheOpts opts_{};
    uint64_t pack_fp_ = 0;
    bool has_mtp_ = false;
    size_t gdp_bytes_ = 0;
    size_t kv_row_bytes_ = 0;
    size_t ram_budget_ = 0;
    size_t ssd_budget_ = 0;
    bool ssd_on_ = false;
    std::vector<NcConvRamEntry> ram_;
    std::vector<NcConvDiskMeta> disk_;

    static double now_wall() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static uint64_t hash_toks(const std::vector<int32_t>& t) {
        uint64_t h = 1469598103934665603ull;
        for (int32_t v : t) h = (h ^ static_cast<uint32_t>(v)) * 1099511628211ull;
        return h;
    }

    size_t ram_total() const {
        size_t s = 0;
        for (const auto& e : ram_) s += e.bytes();
        return s;
    }

    void evict_ram() {
        while ((!ram_.empty() && ram_total() > ram_budget_) ||
               static_cast<int>(ram_.size()) > opts_.ram_slots) {
            size_t lo = 0;
            for (size_t i = 1; i < ram_.size(); ++i) {
                if (ram_[i].last_used < ram_[lo].last_used) lo = i;
            }
            ram_.erase(ram_.begin() + static_cast<std::ptrdiff_t>(lo));
        }
    }

    bool restore_from_ram(NcRunner& r, const NcConvRamEntry& e, bool use_prompt, std::string& err) {
        const int pos = use_prompt ? e.prompt_pos : e.live_pos;
        const auto& gdp = use_prompt ? e.gdp_prompt : e.gdp_live;
        if (pos <= 0 || gdp.size() != gdp_bytes_) {
            err = "invalid RAM cache entry";
            return false;
        }
        const size_t kv_bytes = static_cast<size_t>(pos) * kv_row_bytes_;
        if (!r.import_gdp_state(gdp.data(), gdp_bytes_, err)) return false;
        if (!r.import_dsa_kv_range(0, pos, e.dsa_kv.data(), kv_bytes, err)) return false;
        r.set_kv_cursors(pos, std::max(0, pos - 1));
        return true;
    }

    static bool wr_all(int fd, const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        while (n > 0) {
            ssize_t w = ::write(fd, b, n);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            b += w;
            n -= static_cast<size_t>(w);
        }
        return true;
    }

    static bool rd_all(int fd, uint64_t off, void* p, size_t n) {
        uint8_t* b = static_cast<uint8_t*>(p);
        while (n > 0) {
            ssize_t g = ::pread(fd, b, n, static_cast<off_t>(off));
            if (g <= 0) {
                if (g < 0 && errno == EINTR) continue;
                return false;
            }
            b += g;
            off += static_cast<uint64_t>(g);
            n -= static_cast<size_t>(g);
        }
        return true;
    }

    uint64_t disk_file_bytes(const NcConvDiskHeader& h) const {
        const uint64_t n_gdp = (h.prompt_pos > 0) ? 2ull : 1ull;
        return sizeof(NcConvDiskHeader) + static_cast<uint64_t>(h.live_pos) * 4ull +
               n_gdp * h.gdp_bytes + static_cast<uint64_t>(h.live_pos) * h.kv_row_bytes;
    }

    void write_to_ssd(const NcConvRamEntry& e) {
        NcConvDiskHeader h{};
        std::memcpy(h.magic, "NCCC0001", 8);
        h.hdr_bytes = sizeof(NcConvDiskHeader);
        h.has_mtp = has_mtp_ ? 1u : 0u;
        h.pack_fingerprint = pack_fp_;
        h.gdp_bytes = gdp_bytes_;
        h.kv_row_bytes = kv_row_bytes_;
        h.live_pos = e.live_pos;
        h.prompt_pos = e.prompt_pos;

        char fname[64];
        std::snprintf(fname, sizeof(fname), "%016llx.nccc", static_cast<unsigned long long>(e.key));
        const std::string path = opts_.spill_dir + "/" + fname;
        const std::string tmp = path + ".tmp";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;

        bool ok = wr_all(fd, &h, sizeof(h)) &&
                  wr_all(fd, e.toks.data(), e.toks.size() * 4) &&
                  wr_all(fd, e.gdp_live.data(), e.gdp_live.size());
        if (ok && e.prompt_pos > 0) {
            ok = wr_all(fd, e.gdp_prompt.data(), e.gdp_prompt.size());
        }
        if (ok) ok = wr_all(fd, e.dsa_kv.data(), e.dsa_kv.size());
        ok = (::close(fd) == 0) && ok;

        std::error_code ec;
        if (ok) {
            std::filesystem::remove(path, ec);
            ec.clear();
            std::filesystem::rename(tmp, path, ec);
            if (ec) ok = false;
        }
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            return;
        }

        NcConvDiskMeta m;
        m.path = path;
        m.key = e.key;
        m.last_used = now_wall();
        m.file_bytes = disk_file_bytes(h);
        m.live_pos = e.live_pos;
        m.prompt_pos = e.prompt_pos;
        m.toks = e.toks;

        for (size_t i = 0; i < disk_.size();) {
            if (disk_[i].path == m.path ||
                (disk_[i].live_pos <= m.live_pos &&
                 common_prefix(disk_[i].toks.data(), disk_[i].live_pos, m.toks) == disk_[i].live_pos)) {
                if (disk_[i].path != m.path) std::filesystem::remove(disk_[i].path, ec);
                disk_.erase(disk_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        disk_.push_back(std::move(m));
        evict_ssd();
    }

    bool restore_from_ssd(NcRunner& r, size_t idx, bool use_prompt, std::string& err) {
        auto& m = disk_[idx];
        const int pos = use_prompt ? m.prompt_pos : m.live_pos;
        if (pos <= 0) {
            err = "bad SSD pos";
            return false;
        }
        int fd = ::open(m.path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + m.path;
            return false;
        }
        const uint64_t tok_bytes = static_cast<uint64_t>(m.live_pos) * 4ull;
        const uint64_t gdp_off = sizeof(NcConvDiskHeader) + tok_bytes + (use_prompt ? gdp_bytes_ : 0ull);
        const uint64_t kv_off = sizeof(NcConvDiskHeader) + tok_bytes + ((m.prompt_pos > 0) ? 2ull : 1ull) * gdp_bytes_;
        const size_t kv_bytes = static_cast<size_t>(pos) * kv_row_bytes_;

        std::vector<uint8_t> gdp_buf(gdp_bytes_);
        std::vector<uint8_t> kv_buf(kv_bytes);
        bool ok = rd_all(fd, gdp_off, gdp_buf.data(), gdp_bytes_) &&
                  rd_all(fd, kv_off, kv_buf.data(), kv_bytes);
        ::close(fd);
        if (!ok) {
            err = "read failed on " + m.path;
            return false;
        }
        if (!r.import_gdp_state(gdp_buf.data(), gdp_bytes_, err)) return false;
        if (!r.import_dsa_kv_range(0, pos, kv_buf.data(), kv_bytes, err)) return false;
        r.set_kv_cursors(pos, std::max(0, pos - 1));
        m.last_used = now_wall();
        std::error_code ec;
        std::filesystem::last_write_time(m.path, std::filesystem::file_time_type::clock::now(), ec);
        return true;
    }

    uint64_t ssd_total() const {
        uint64_t s = 0;
        for (const auto& m : disk_) s += m.file_bytes;
        return s;
    }

    void evict_ssd() {
        std::error_code ec;
        while (ssd_total() > ssd_budget_ && !disk_.empty()) {
            size_t lo = 0;
            for (size_t i = 1; i < disk_.size(); ++i) {
                if (disk_[i].last_used < disk_[lo].last_used) lo = i;
            }
            std::filesystem::remove(disk_[lo].path, ec);
            disk_.erase(disk_.begin() + static_cast<std::ptrdiff_t>(lo));
        }
    }

    void clean_tmp_ssd() {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(opts_.spill_dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string n = de.path().filename().string();
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
                std::filesystem::remove(de.path(), ec);
            }
        }
    }

    void scan_ssd() {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(opts_.spill_dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string n = de.path().filename().string();
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            if (n.size() < 6 || n.compare(n.size() - 5, 5, ".nccc") != 0) continue;
            int fd = ::open(de.path().c_str(), O_RDONLY);
            if (fd < 0) continue;
            NcConvDiskHeader h{};
            bool ok = rd_all(fd, 0, &h, sizeof(h));
            ok = ok && std::memcmp(h.magic, "NCCC0001", 8) == 0 &&
                 h.hdr_bytes == sizeof(NcConvDiskHeader) &&
                 h.pack_fingerprint == pack_fp_ &&
                 h.has_mtp == (has_mtp_ ? 1u : 0u) &&
                 h.gdp_bytes == gdp_bytes_ &&
                 h.kv_row_bytes == kv_row_bytes_ &&
                 h.live_pos > 0;
            const auto fsz = std::filesystem::file_size(de.path(), ec);
            ok = ok && !ec && static_cast<uint64_t>(fsz) == disk_file_bytes(h);
            NcConvDiskMeta m;
            if (ok) {
                m.path = de.path().string();
                m.live_pos = h.live_pos;
                m.prompt_pos = h.prompt_pos;
                m.file_bytes = static_cast<uint64_t>(fsz);
                m.toks.resize(static_cast<size_t>(h.live_pos));
                ok = rd_all(fd, sizeof(NcConvDiskHeader), m.toks.data(), m.toks.size() * 4);
                m.key = hash_toks(m.toks);
                auto ft = std::filesystem::last_write_time(de.path(), ec);
                m.last_used = ec ? now_wall() : std::chrono::duration<double>(ft.time_since_epoch()).count();
            }
            ::close(fd);
            if (ok) disk_.push_back(std::move(m));
        }
        evict_ssd();
    }
};

// ============================================================================
// Chunked Prefill Helper (with exact MTP KV catch-up & RESUME support)
// ============================================================================

inline bool nc_prefill_prompt(NcRunner& r,
                              const std::vector<int32_t>& ids,
                              int start,
                              bool use_mtp,
                              std::atomic<bool>* stop_flag,
                              bool emit_pp,
                              double& prompt_ms_out,
                              bool& cancelled_out,
                              std::string& err) {
    cancelled_out = false;
    const int T0 = static_cast<int>(ids.size());
    const int chunk = std::max(1, r.chunk_size());
    const double t0 = nc_now_ms();

    // If resuming from start > 0 and MTP is active, MTP KV holds 0..start-2 while d_h_last holds h_target[start-1].
    // Feed (ids[start], d_h_last) at MTP position start-1 so MTP KV catches up to 0..start-1 in <0.5 ms!
    if (start > 0 && use_mtp && r.has_mtp()) {
        if (!r.catchup_mtp_single(start - 1, ids[static_cast<size_t>(start)], err)) {
            return false;
        }
    }

    int done = start;
    while (done < T0) {
        const int T = std::min(chunk, T0 - done);
        const bool last = (done + T == T0);
        const int32_t* mtp_next = nullptr;
        int mtp_cnt = 0;
        if (use_mtp && r.has_mtp()) {
            if (!last) {
                mtp_next = &ids[static_cast<size_t>(done + 1)];
                mtp_cnt = T;
            } else if (T > 1) {
                mtp_next = &ids[static_cast<size_t>(done + 1)];
                mtp_cnt = T - 1;
            }
        }
        if (!r.prefill_chunk(&ids[static_cast<size_t>(done)], done, T, last, mtp_next, mtp_cnt, err)) {
            return false;
        }
        done += T;
        const double ms = nc_now_ms() - t0;
        if (emit_pp) {
            const double tps = (done - start) / std::max(1e-9, ms / 1000.0);
            proto("PP %d %d %.0f %.1f", done, T0, ms, tps);
        }
        if (!last && stop_flag && stop_flag->load(std::memory_order_acquire)) {
            cancelled_out = true;
            prompt_ms_out = ms;
            return true;
        }
    }
    prompt_ms_out = nc_now_ms() - t0;
    return true;
}

// ============================================================================
// Oracle Verification (--verify-oracle real_golden.bin)
// ============================================================================

inline double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

inline int run_verify_oracle(NcRunner& r, const std::string& golden_path) {
    NcGoldenFile gf;
    if (!gf.load(golden_path)) {
        std::fprintf(stderr, "[oracle] failed to load %s\n", golden_path.c_str());
        return 1;
    }
    std::fprintf(stderr, "[oracle] loaded %s (%u tensors)\n", golden_path.c_str(), gf.header.num_tensors);
    for (const auto& e : gf.entries) {
        std::fprintf(stderr, "  - %-32s dtype=%u ndim=%u shape=[%lld,%lld,%lld,%lld]\n",
                     e.name, e.dtype, e.ndim,
                     static_cast<long long>(e.shape[0]), static_cast<long long>(e.shape[1]),
                     static_cast<long long>(e.shape[2]), static_cast<long long>(e.shape[3]));
    }

    const NcGoldenEntry* e_ids = gf.find("prompt_ids");
    if (!e_ids) e_ids = gf.find("input_ids");
    if (!e_ids) {
        std::fprintf(stderr, "[oracle] missing prompt_ids / input_ids tensor\n");
        return 1;
    }
    const int T = static_cast<int>(e_ids->shape[0]);
    std::vector<int32_t> prompt_ids(static_cast<size_t>(T));
    if (e_ids->dtype == NC_DTYPE_I32) {
        std::memcpy(prompt_ids.data(), gf.data(e_ids), static_cast<size_t>(T) * 4);
    } else if (e_ids->dtype == NC_DTYPE_I64) {
        const int64_t* src = reinterpret_cast<const int64_t*>(gf.data(e_ids));
        for (int i = 0; i < T; ++i) prompt_ids[static_cast<size_t>(i)] = static_cast<int32_t>(src[i]);
    } else {
        std::fprintf(stderr, "[oracle] unsupported prompt_ids dtype %u\n", e_ids->dtype);
        return 1;
    }

    // Optional forced MTP input tokens from golden file for teacher-forced 3-step MTP comparison
    int32_t forced_mtp[3] = {0, 0, 0};
    const int32_t* forced_ptr = nullptr;
    const NcGoldenEntry* em_in = gf.find("mtp_input_tokens");
    if (!em_in) em_in = gf.find("mtp_input_ids");
    if (em_in && em_in->dtype == NC_DTYPE_I32 && em_in->shape[0] >= 3) {
        std::memcpy(forced_mtp, gf.data(em_in), 12);
        forced_ptr = forced_mtp;
    }

    std::vector<float> final_h, trunk_logits;
    std::vector<std::vector<float>> block_streams, mtp_hidden, mtp_logits;
    std::vector<int32_t> mtp_top1;
    std::string err;
    if (!r.run_oracle_trace(prompt_ids.data(), T, forced_ptr,
                            final_h, trunk_logits, block_streams, mtp_hidden, mtp_logits, mtp_top1, err)) {
        std::fprintf(stderr, "[oracle] run_oracle_trace failed: %s\n", err.c_str());
        return 1;
    }

    bool all_ok = true;
    const int V = r.vocab_size();

    // Check per-block 3-stream wide residual (`block_streams`: [40, T, 3, 3072])
    if (const NcGoldenEntry* ebs = gf.find("block_streams"); ebs && ebs->dtype == NC_DTYPE_F32) {
        const float* ref = reinterpret_cast<const float*>(gf.data(ebs));
        const size_t per_tok = static_cast<size_t>(NC_NUM_RESIDUALS) * NC_DIM; // 9216
        const size_t per_blk = static_cast<size_t>(T) * per_tok;
        for (int b = 0; b < NC_NUM_BLOCKS; ++b) {
            if (b >= static_cast<int>(block_streams.size()) || block_streams[static_cast<size_t>(b)].size() != per_tok) continue;
            const float* ref_last = ref + static_cast<size_t>(b) * per_blk + static_cast<size_t>(T - 1) * per_tok;
            const auto& got = block_streams[static_cast<size_t>(b)];
            const double cos = cosine_sim(got.data(), ref_last, per_tok);
            float max_abs = 0.0f;
            for (size_t i = 0; i < per_tok; ++i) max_abs = std::max(max_abs, std::fabs(got[i] - ref_last[i]));
            if (b % 5 == 0 || b == NC_NUM_BLOCKS - 1 || cos < 0.995) {
                std::fprintf(stderr, "[oracle] block %02d streams(last_tok): cos=%.6f max_abs=%.5f\n", b, cos, max_abs);
            }
            if (cos < 0.99) all_ok = false;
        }
    }

    // Check final post-norm hidden state (`final_hidden`: [T, 3072])
    const NcGoldenEntry* efh = gf.find("final_hidden");
    if (!efh) efh = gf.find("trunk_hidden");
    if (efh && efh->dtype == NC_DTYPE_F32) {
        const float* ref = reinterpret_cast<const float*>(gf.data(efh));
        const size_t n = std::min(final_h.size(), static_cast<size_t>(efh->nbytes / 4));
        const double cos_all = cosine_sim(final_h.data(), ref, n);
        const size_t last_off = (n >= static_cast<size_t>(T) * NC_DIM) ? static_cast<size_t>(T - 1) * NC_DIM : 0;
        const double cos_last = cosine_sim(final_h.data() + last_off, ref + last_off, NC_DIM);
        std::fprintf(stderr, "[oracle] final_hidden: cos_all=%.6f cos_last=%.6f\n", cos_all, cos_last);
        if (cos_last < 0.995) all_ok = false;
    }

    // Check trunk logits (`trunk_logits_last`: [262144])
    const NcGoldenEntry* etl = gf.find("trunk_logits_last");
    if (!etl) etl = gf.find("trunk_logits");
    if (!etl) etl = gf.find("logits");
    if (etl && etl->dtype == NC_DTYPE_F32) {
        const float* ref = reinterpret_cast<const float*>(gf.data(etl));
        const size_t ref_elems = static_cast<size_t>(etl->nbytes / 4);
        const size_t ref_off = (ref_elems >= static_cast<size_t>(T) * V) ? static_cast<size_t>(T - 1) * V : 0;
        const double cos = cosine_sim(trunk_logits.data(), ref + ref_off, static_cast<size_t>(V));
        int top_got = static_cast<int>(std::max_element(trunk_logits.begin(), trunk_logits.end()) - trunk_logits.begin());
        int top_ref = static_cast<int>(std::max_element(ref + ref_off, ref + ref_off + V) - (ref + ref_off));
        float max_abs = 0.0f;
        for (int i = 0; i < V; ++i) max_abs = std::max(max_abs, std::fabs(trunk_logits[static_cast<size_t>(i)] - ref[ref_off + i]));
        std::fprintf(stderr, "[oracle] trunk_logits_last: cos=%.6f max_abs=%.4f top1 got=%d ref=%d (%s)\n",
                     cos, max_abs, top_got, top_ref, top_got == top_ref ? "MATCH" : "MISMATCH");
        if (cos < 0.995 || top_got != top_ref) all_ok = false;
    }

    // Check 3 MTP step hidden states (`mtp_hidden_steps`: [3, 3072])
    if (const NcGoldenEntry* emh = gf.find("mtp_hidden_steps"); emh && emh->dtype == NC_DTYPE_F32) {
        const float* ref = reinterpret_cast<const float*>(gf.data(emh));
        for (int s = 0; s < 3; ++s) {
            if (s < static_cast<int>(mtp_hidden.size()) && mtp_hidden[static_cast<size_t>(s)].size() == NC_DIM) {
                const double cos = cosine_sim(mtp_hidden[static_cast<size_t>(s)].data(),
                                              ref + static_cast<size_t>(s) * NC_DIM, NC_DIM);
                std::fprintf(stderr, "[oracle] mtp_hidden_step_%d: cos=%.6f\n", s, cos);
                if (cos < 0.99) all_ok = false;
            }
        }
    }

    // Check 3 MTP step logits (`mtp_logits_steps`: [3, 262144])
    if (const NcGoldenEntry* eml = gf.find("mtp_logits_steps"); eml && eml->dtype == NC_DTYPE_F32) {
        const float* ref = reinterpret_cast<const float*>(gf.data(eml));
        for (int s = 0; s < 3; ++s) {
            if (s < static_cast<int>(mtp_logits.size()) && mtp_logits[static_cast<size_t>(s)].size() == static_cast<size_t>(V)) {
                const auto& got = mtp_logits[static_cast<size_t>(s)];
                const float* ref_s = ref + static_cast<size_t>(s) * V;
                const double cos = cosine_sim(got.data(), ref_s, static_cast<size_t>(V));
                int top_got = static_cast<int>(std::max_element(got.begin(), got.end()) - got.begin());
                int top_ref = static_cast<int>(std::max_element(ref_s, ref_s + V) - ref_s);
                std::fprintf(stderr, "[oracle] mtp_logits_step_%d: cos=%.6f top1 got=%d ref=%d (%s)\n",
                             s, cos, top_got, top_ref, top_got == top_ref ? "MATCH" : "MISMATCH");
                if (cos < 0.99) all_ok = false;
            }
        }
    }

    std::fprintf(stderr, "[oracle] OVERALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 2;
}

// ============================================================================
// CLI Options & Main Entrypoint
// ============================================================================

struct CliOpts {
    NcRunnerOpts runner{};
    NcConvCacheOpts cache{};
    NcSampleOpts sample{};
    NcSpecCfg spec{};
    bool spec_explicit = false;
    bool serve = false;
    bool bench = false;
    int bench_pp = 512;
    int bench_tg = 128;
    std::string prompt_ids_str;
    int max_new = 128;
    int eos_id = 2; // Tekken v15 </s>
    std::string verify_oracle_path;
};

static void print_usage(const char* argv0) {
    std::fprintf(
        stderr,
        "Usage: %s --pack <dir> [options]\n"
        "Modes:\n"
        "  --serve                         Strata text pipe server mode\n"
        "  --prompt-ids <id,id,...>        Direct CLI token generation\n"
        "  --bench [--bench-pp N --bench-tg N]  Prefill + Decode benchmark\n"
        "  --verify-oracle <real_golden.bin>    40-block + 3-step MTP oracle parity check\n"
        "Options:\n"
        "  --max-new <N>                   Max generated tokens (default 128)\n"
        "  --ctx <N> / --max-ctx <N>       Max context length (default 65536)\n"
        "  --kv-resident <N>               GPU resident KV window (0=all VRAM, >0=streaming)\n"
        "  --chunk <N>                     Prefill chunk size (default 512)\n"
        "  --spec <0..3>                   MTP depth (default 3 if mtp.bin present)\n"
        "  --draft-conf <F>                MTP confidence early-stop (default 0.0)\n"
        "  --block-verify <0|1>            Sun et al. lossless Block Verification (default 1)\n"
        "  --vram-experts-gib <F>          VRAM expert cache budget GiB (<=0 auto)\n"
        "  --vram-reserve-mib <N>          VRAM reserve headroom MiB (default 1024)\n"
        "  --pool-workers <N>              Xeon AVX2 host expert threads (default 18)\n"
        "  --mlock-experts [0|1]           mlock2(MLOCK_ONFAULT) experts.bin\n"
        "  --expert-profile <path>         Save/load expert hotness profile\n"
        "  --conversation-cache-mib <N>    RAM prefix-state cache budget MiB (default 4096)\n"
        "  --conversation-cache-slots <N>  Max RAM cached conversations (default 8)\n"
        "  --conversation-spill-dir <dir>  SSD prefix-state spill directory\n"
        "  --conversation-spill-mib <N>    SSD spill budget MiB (0=disabled)\n"
        "  --conversation-spill-persist [0|1] Adopt existing SSD cache files\n"
        "  --conversation-cache-min-tokens <N> Min tokens before parking (default 512)\n"
        "  --eos <id>                      EOS token ID (default 2)\n"
        "  --temperature <F> --top-p <F> --top-k <N> --min-p <F> --seed <N>\n"
        "  --debug-spec                    Verbose per-round MTP diagnostics\n",
        argv0);
}

static bool parse_cli(int argc, char** argv, CliOpts& o) {
    if (const char* e = std::getenv("STRATA_VERIFY_PROFILE"); e && e[0] && std::strcmp(e, "0") != 0) {
        o.runner.profile_stages = true;
    }
    if (const char* e = std::getenv("STRATA_NC_PROFILE"); e && e[0] && std::strcmp(e, "0") != 0) {
        o.runner.profile_stages = true;
    }
    if (const char* e = std::getenv("STRATA_NC_BLOCK_VERIFY"); e && e[0]) {
        o.sample.block_verify = (std::strcmp(e, "0") != 0);
    }
    if (const char* e = std::getenv("STRATA_NC_DRAFT_DT"); e && e[0]) {
        const float v = static_cast<float>(std::atof(e));
        if (v > 0.0f) o.sample.draft_temp_scale = v;
    }

    auto need_val = [&](int& idx, const char* flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %s\n", flag);
            return nullptr;
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--pack" || a == "--pack-dir") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.pack_dir = v;
        } else if (a == "--serve") {
            o.serve = true;
        } else if (a == "--bench") {
            o.bench = true;
        } else if (a == "--bench-pp") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.bench_pp = std::atoi(v);
        } else if (a == "--bench-tg") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.bench_tg = std::atoi(v);
        } else if (a == "--verify-oracle") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.verify_oracle_path = v;
        } else if (a == "--prompt-ids") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.prompt_ids_str = v;
        } else if (a == "--max-new") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.max_new = std::atoi(v);
        } else if (a == "--ctx" || a == "--max-ctx") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.max_ctx = std::atoi(v);
        } else if (a == "--kv-resident") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.kv_resident = std::atoi(v);
        } else if (a == "--chunk") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.chunk_size = std::atoi(v);
        } else if (a == "--spec") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.spec.spec_k = std::atoi(v);
            o.spec_explicit = true;
        } else if (a == "--draft-conf") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.spec.draft_conf = static_cast<float>(std::atof(v));
        } else if (a == "--block-verify") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.block_verify = (std::atoi(v) != 0);
        } else if (a == "--vram-experts-gib") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.vram_experts_gib = std::atof(v);
        } else if (a == "--vram-reserve-mib") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.vram_reserve_mib = std::atoi(v);
        } else if (a == "--pool-workers") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.pool_workers = std::atoi(v);
        } else if (a == "--mlock-experts") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                o.runner.mlock_experts = (std::atoi(argv[++i]) != 0);
            } else {
                o.runner.mlock_experts = true;
            }
        } else if (a == "--expert-profile") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.expert_profile_path = v;
        } else if (a == "--conversation-cache-mib") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.cache.ram_mib = static_cast<size_t>(std::max(0L, std::atol(v)));
        } else if (a == "--conversation-cache-slots") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.cache.ram_slots = std::atoi(v);
        } else if (a == "--conversation-spill-dir") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.cache.spill_dir = v;
        } else if (a == "--conversation-spill-mib") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.cache.spill_mib = static_cast<size_t>(std::max(0L, std::atol(v)));
        } else if (a == "--conversation-spill-persist") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                o.cache.spill_persist = (std::atoi(argv[++i]) != 0);
            } else {
                o.cache.spill_persist = true;
            }
        } else if (a == "--conversation-cache-min-tokens") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.cache.min_tokens = std::atoi(v);
        } else if (a == "--eos") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.eos_id = std::atoi(v);
        } else if (a == "--temperature") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.temperature = static_cast<float>(std::atof(v));
        } else if (a == "--top-p") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.top_p = static_cast<float>(std::atof(v));
        } else if (a == "--top-k") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.top_k = std::atoi(v);
        } else if (a == "--min-p") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.min_p = static_cast<float>(std::atof(v));
        } else if (a == "--seed") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.sample.seed = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--debug-spec") {
            o.spec.debug = true;
        } else if (a == "--device") {
            const char* v = need_val(i, a.c_str()); if (!v) return false;
            o.runner.device_id = std::atoi(v);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }
    if (o.runner.pack_dir.empty()) {
        std::fprintf(stderr, "Error: --pack <dir> is required.\n");
        return false;
    }
    return true;
}

static int run_serve_loop(NcRunner& r, const CliOpts& cli) {
    NcConvCache cc;
    cc.init(r, cli.cache);

    const auto& inf = r.info();
    const int eff_spec = r.has_mtp() ? std::min(std::max(cli.spec.spec_k, 0), 3) : 0;

    proto("INFO engine=strata-nemochonk-0.1 arch=nemochonk95b backend=hip-gfx906 "
          "ctx=%d kv_resident=%d chunk=%d spec=%d draft_conf=%.3f "
          "vram_slots=%d/%d pool_workers=%d conv_cache=%zu conv_spill=%zu",
          inf.max_ctx, inf.kv_resident, inf.chunk_size, eff_spec, cli.spec.draft_conf,
          inf.vram_expert_slots, inf.total_expert_slots, inf.pool_workers,
          cc.ram_mib(), cc.ssd_mib());
    proto("READY %d stop", inf.max_ctx);

    LineInput in;
    in.start();
    std::string line;
    std::vector<int32_t> tok;
    tok.reserve(static_cast<size_t>(inf.max_ctx) + 16);

    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;

        GenReq q;
        std::string perr;
        if (!parse_gen_line(line, cli.sample, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false, std::memory_order_release);

        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) {
            proto("ERR empty prompt");
            continue;
        }
        if (T0 >= inf.max_ctx) {
            proto("ERR prompt exceeds context (%d >= %d)", T0, inf.max_ctx);
            continue;
        }

        NcSpecCfg req_spec = cli.spec;
        if (q.spec_override >= 0) req_spec.spec_k = std::min(q.spec_override, 3);
        if (q.draft_conf_override >= 0.0f) req_spec.draft_conf = q.draft_conf_override;
        if (!r.has_mtp()) req_spec.spec_k = 0;

        r.reset_cache_stats();
        r.reset_profiles();

        const int start = cc.prepare_for_prompt(r, q.ids);
        if (start > 0) proto("RESUME %d", start);

        tok.assign(q.ids.begin(), q.ids.end());

        double prompt_ms = 0.0;
        bool cancelled = false;
        std::string err;
        if (!nc_prefill_prompt(r, tok, start, req_spec.spec_k > 0, &in.stop, /*emit_pp=*/true,
                               prompt_ms, cancelled, err)) {
            proto("ERR prefill: %s", err.c_str());
            cc.live_fwd = 0;
            cc.ckpt_prompt_pos = -1;
            continue;
        }
        if (cancelled) {
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            cc.live_fwd = 0;
            cc.ckpt_prompt_pos = -1;
            continue;
        }

        // Save fast prompt-end GDP checkpoint (enables 1 ms rewind if Turn 2 strips [THINK]...[/THINK])
        cc.live_toks = tok;
        cc.live_fwd = T0;
        cc.save_prompt_checkpoint(r, T0);
        if (T0 > start) cc.dirty = true;

        const double td0 = nc_now_ms();
        NcSpecStats st;
        std::string finish;
        const int fwd = nc_run_decode(
            r, tok, q.max_new, cli.eos_id, q.s, req_spec,
            [&](int32_t tid) -> bool {
                proto("T %d", tid);
                return !in.stop.load(std::memory_order_acquire);
            },
            st, finish, err);
        const double decode_ms = nc_now_ms() - td0;

        if (finish == "error") {
            proto("ERR decode: %s", err.c_str());
            cc.live_fwd = 0;
            cc.ckpt_prompt_pos = -1;
            continue;
        }

        cc.live_toks = tok;
        cc.live_fwd = fwd;
        if (fwd > start) cc.dirty = true;

        const NcCacheStats cs = r.cache_stats();
        proto("DONE %lld %d %.1f %.1f %s %lld %lld %d %llu %llu",
              static_cast<long long>(st.tokens_emitted), T0, prompt_ms, decode_ms,
              finish.c_str(),
              static_cast<long long>(st.drafts_accepted),
              static_cast<long long>(st.drafts_offered),
              start,
              static_cast<unsigned long long>(cs.vram_hits),
              static_cast<unsigned long long>(cs.vram_lookups));

        const double dec_tps = st.tokens_emitted / std::max(1e-9, decode_ms / 1000.0);
        const double pp_tps = (T0 - start) / std::max(1e-9, prompt_ms / 1000.0);
        std::fprintf(stderr,
                     "[serve] prompt %d (resumed %d, read %d) in %.1f ms (%.1f tok/s) | "
                     "gen %lld in %.1f ms (%.2f tok/s) | drafts %lld/%lld (%.1f%%) | "
                     "vram_hit %llu/%llu (%.1f%%)\n",
                     T0, start, T0 - start, prompt_ms, pp_tps,
                     static_cast<long long>(st.tokens_emitted), decode_ms, dec_tps,
                     static_cast<long long>(st.drafts_accepted),
                     static_cast<long long>(st.drafts_offered),
                     st.drafts_offered ? 100.0 * st.drafts_accepted / st.drafts_offered : 0.0,
                     static_cast<unsigned long long>(cs.vram_hits),
                     static_cast<unsigned long long>(cs.vram_lookups),
                     cs.vram_lookups ? 100.0 * cs.vram_hits / cs.vram_lookups : 0.0);
        if (cli.runner.profile_stages) {
            r.prefill_profile().print(stderr, "prefill");
            r.verify_profile().print(stderr, "decode");
        }
    }

    cc.maybe_park_live(r);
    r.save_expert_profile_if_configured();
    return 0;
}

static int run_direct_cli(NcRunner& r, const CliOpts& cli) {
    std::vector<int32_t> tok;
    std::string err;
    if (cli.bench) {
        tok.resize(static_cast<size_t>(std::max(1, cli.bench_pp)));
        tok[0] = 1; // <s>
        for (size_t i = 1; i < tok.size(); ++i) {
            tok[i] = static_cast<int32_t>(1000 + ((i * 7919) % 50000));
        }
    } else if (!cli.prompt_ids_str.empty()) {
        if (!parse_id_list(cli.prompt_ids_str, tok, err)) {
            std::fprintf(stderr, "Invalid --prompt-ids: %s\n", err.c_str());
            return 1;
        }
    } else {
        tok = {1, 3, 22177, 1032, 4}; // minimal default prompt
    }

    const int max_new = cli.bench ? cli.bench_tg : cli.max_new;
    NcSpecCfg spec = cli.spec;
    if (!r.has_mtp()) spec.spec_k = 0;

    r.reset_states();
    r.reset_cache_stats();
    r.reset_profiles();

    double prompt_ms = 0.0;
    bool cancelled = false;
    if (!nc_prefill_prompt(r, tok, 0, spec.spec_k > 0, nullptr, /*emit_pp=*/false,
                           prompt_ms, cancelled, err)) {
        std::fprintf(stderr, "[cli] prefill failed: %s\n", err.c_str());
        return 1;
    }

    const int prompt_len = static_cast<int>(tok.size());
    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_new));

    const double td0 = nc_now_ms();
    NcSpecStats st;
    std::string finish;
    nc_run_decode(
        r, tok, max_new, cli.eos_id, cli.sample, spec,
        [&](int32_t tid) -> bool {
            generated.push_back(tid);
            return true;
        },
        st, finish, err);
    const double decode_ms = nc_now_ms() - td0;

    if (finish == "error") {
        std::fprintf(stderr, "[cli] decode failed: %s\n", err.c_str());
        return 1;
    }

    // Print generated token IDs cleanly on stdout (for greedy parity diffing!)
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) std::fputc(',', stdout);
        std::fprintf(stdout, "%d", generated[i]);
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);

    const NcCacheStats cs = r.cache_stats();
    const double pp_tps = prompt_len / std::max(1e-9, prompt_ms / 1000.0);
    const double dec_tps = st.tokens_emitted / std::max(1e-9, decode_ms / 1000.0);
    const int64_t rounds = st.spec_rounds + st.plain_rounds;
    const double ms_per_rnd = rounds > 0 ? (decode_ms / static_cast<double>(rounds)) : 0.0;
    std::fprintf(stderr,
                 "[cli] pp=%d in %.1f ms (%.1f tok/s) | tg=%lld in %.1f ms (%.2f tok/s, %.2f ms/rnd, %.2f tok/rnd) | "
                 "spec=%d conf=%.2f acc=%lld/%lld (%.1f%%) hist=[%lld,%lld,%lld,%lld] | "
                 "vram_hit=%llu/%llu (%.1f%%) finish=%s\n",
                 prompt_len, prompt_ms, pp_tps,
                 static_cast<long long>(st.tokens_emitted), decode_ms, dec_tps, ms_per_rnd,
                 rounds > 0 ? static_cast<double>(st.tokens_emitted) / rounds : 0.0,
                 spec.spec_k, spec.draft_conf,
                 static_cast<long long>(st.drafts_accepted),
                 static_cast<long long>(st.drafts_offered),
                 st.drafts_offered ? 100.0 * st.drafts_accepted / st.drafts_offered : 0.0,
                 static_cast<long long>(st.hist[0]), static_cast<long long>(st.hist[1]),
                 static_cast<long long>(st.hist[2]), static_cast<long long>(st.hist[3]),
                 static_cast<unsigned long long>(cs.vram_hits),
                 static_cast<unsigned long long>(cs.vram_lookups),
                 cs.vram_lookups ? 100.0 * cs.vram_hits / cs.vram_lookups : 0.0,
                 finish.c_str());
    if (cli.runner.profile_stages) {
        r.prefill_profile().print(stderr, "prefill");
        r.verify_profile().print(stderr, "decode");
    }
    r.save_expert_profile_if_configured();
    return 0;
}

} // namespace nc

int main(int argc, char** argv) {
    nc::CliOpts cli;
    if (!nc::parse_cli(argc, argv, cli)) {
        return 2;
    }

    // Only skip loading mtp.bin if user explicitly passed --spec 0 AND not running --verify-oracle
    if (cli.spec_explicit && cli.spec.spec_k == 0 && cli.verify_oracle_path.empty()) {
        cli.runner.load_mtp = false;
    }

    nc::NcRunner runner;
    std::string err;
    const double t_init0 = nc::nc_now_ms();
    if (!runner.init(cli.runner, err)) {
        if (cli.serve) nc::proto("ERR init: %s", err.c_str());
        std::fprintf(stderr, "[init] FAILED: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[init] ready in %.2f s (has_mtp=%d, vram_slots=%d/%d, free=%.2f GiB)\n",
                 (nc::nc_now_ms() - t_init0) / 1000.0,
                 runner.has_mtp() ? 1 : 0,
                 runner.info().vram_expert_slots,
                 runner.info().total_expert_slots,
                 runner.info().vram_free_after_load / (1024.0 * 1024.0 * 1024.0));

    if (!cli.spec_explicit) {
        cli.spec.spec_k = runner.has_mtp() ? 3 : 0;
    }

    if (!cli.verify_oracle_path.empty()) {
        return nc::run_verify_oracle(runner, cli.verify_oracle_path);
    }
    if (cli.serve) {
        return nc::run_serve_loop(runner, cli);
    }
    return nc::run_direct_cli(runner, cli);
}
