// engine/src/nemochonk/nc_model.hpp - Model metadata, runner options, profiling counters,
// and PImpl NcRunner interface for standalone MI50 (gfx906) NemoChonk-Nano-95B-A7B engine.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "nc_format.h"

namespace nc {

struct NcRunnerOpts {
    std::string pack_dir;
    int max_ctx = 65536;            // 65536..1048576
    int kv_resident = 0;            // 0 = full VRAM up to max_ctx; >0 = streaming pinned-host KV window
    int chunk_size = 512;           // prefill chunk size
    double vram_experts_gib = 0.0;  // <= 0 => auto (use free VRAM minus vram_reserve_mib)
    int vram_reserve_mib = 1024;    // VRAM headroom to preserve
    int pool_workers = 18;          // Xeon AVX2 host expert pool worker count
    bool mlock_experts = false;     // mlock2(MLOCK_ONFAULT) host experts.bin
    bool load_mtp = true;           // load mtp.bin if present
    std::string expert_profile_path;
    bool profile_stages = false;    // STRATA_VERIFY_PROFILE=1 microsecond stage timing
    int device_id = 0;
};

struct NcModelInfo {
    NcConfig cfg{};
    NcBlockSpec blocks[NC_NUM_BLOCKS]{};
    bool has_mtp = false;
    uint64_t trunk_file_bytes = 0;
    uint64_t experts_file_bytes = 0;
    uint64_t mtp_file_bytes = 0;
    uint64_t pack_fingerprint = 0;  // FNV-1a identity of trunk+experts+mtp headers for convcache safety
    int vram_expert_slots = 0;
    int total_expert_slots = 0;     // 28*512 (+ 512 if MTP)
    size_t vram_free_after_load = 0;
    size_t vram_total = 0;
    int max_ctx = 65536;
    int kv_resident = 0;
    int chunk_size = 512;
    int pool_workers = 18;
};

struct NcCacheStats {
    uint64_t vram_hits = 0;
    uint64_t vram_lookups = 0;
    uint64_t cpu_experts = 0;
    uint64_t promotions = 0;
};

struct NcVerifyProfile {
    int64_t calls = 0;
    int64_t tokens = 0;
    double embed_us = 0.0;
    double wide_res_us = 0.0;
    double gdp_proj_us = 0.0;
    double gdp_conv_scan_us = 0.0;
    double gdp_out_us = 0.0;
    double dsa_proj_us = 0.0;
    double dsa_idx_us = 0.0;
    double dsa_attn_us = 0.0;
    double dsa_out_us = 0.0;
    double dense_ffn_us = 0.0;
    double moe_route_down_us = 0.0;
    double moe_exec_us = 0.0;
    double moe_up_shared_us = 0.0;
    double lm_head_us = 0.0;
    double mtp_us = 0.0;
    double rollback_us = 0.0;
    double total_us = 0.0;

    void reset() noexcept { *this = NcVerifyProfile{}; }

    void print(FILE* f, const char* tag = "verify") const {
        if (calls <= 0) return;
        const double inv = 1.0 / static_cast<double>(calls);
        std::fprintf(
            f,
            "[profile:%s] calls=%lld tok=%lld avg_total=%.2f ms | "
            "embed=%.0fus wide=%.0fus | "
            "gdp(proj=%.0f scan=%.0f out=%.0f) | "
            "dsa(proj=%.0f idx=%.0f attn=%.0f out=%.0f) | "
            "dense=%.0fus | "
            "moe(route+down=%.0f exec=%.0f up+sh=%.0f) | "
            "lm_head=%.0fus mtp=%.0fus rb=%.0fus\n",
            tag,
            static_cast<long long>(calls),
            static_cast<long long>(tokens),
            total_us * inv / 1000.0,
            embed_us * inv, wide_res_us * inv,
            gdp_proj_us * inv, gdp_conv_scan_us * inv, gdp_out_us * inv,
            dsa_proj_us * inv, dsa_idx_us * inv, dsa_attn_us * inv, dsa_out_us * inv,
            dense_ffn_us * inv,
            moe_route_down_us * inv, moe_exec_us * inv, moe_up_shared_us * inv,
            lm_head_us * inv, mtp_us * inv, rollback_us * inv);
    }
};

// Main standalone NemoChonk-95B gfx906 runner (HIP implementation lives in nc_runner.hip.cpp).
class NcRunner {
public:
    NcRunner();
    ~NcRunner();
    NcRunner(const NcRunner&) = delete;
    NcRunner& operator=(const NcRunner&) = delete;

    // Load trunk.bin (GPU upload + 64-row SoA Q8_0 repack + POSIX_FADV_DONTNEED + host mmap tok_embeddings),
    // experts.bin (44.6 GiB mmap MADV_HUGEPAGE + ~21.5 GiB HBM2 adaptive cache + 18T AVX2 Xeon pool),
    // and optional mtp.bin (GPU trunk + 29th MoE layer).
    bool init(const NcRunnerOpts& opts, std::string& err);

    const NcModelInfo& info() const noexcept;
    int vocab_size() const noexcept { return info().cfg.vocab_size; }
    int max_ctx() const noexcept { return info().max_ctx; }
    int chunk_size() const noexcept { return info().chunk_size; }
    bool has_mtp() const noexcept { return info().has_mtp; }

    // Reset all recurrent GDP states, conv states, and DSA KV/Indexer cursors for a fresh sequence.
    void reset_states();

    // Chunked Prefill: processes T tokens at positions [pos0, pos0 + T).
    // Saves post-norm h_target[T - 1] in d_h_last.
    // If compute_last_logits == true, projects row T - 1 through output.weight -> d_logits[0].
    // If has_mtp() && mtp_next_ids != nullptr && mtp_count > 0, simultaneously prefills MTP KV
    // positions [pos0, pos0 + mtp_count) using (mtp_next_ids[i], h_target[i]).
    bool prefill_chunk(const int32_t* tok_ids,
                       int pos0,
                       int T,
                       bool compute_last_logits,
                       const int32_t* mtp_next_ids,
                       int mtp_count,
                       std::string& err);

    // Batched Decode / Speculative Verify Window: processes T in [1..8] tokens at [pos0, pos0 + T).
    // Computes post-norm h_target[0..T-1] in d_h_verify and FP32 logits[0..T-1] in d_logits.
    // When save_step_snaps && T > 1, snapshots GDP state + conv state after each step t in [0..T-1]
    // so rollback_trunk_to_step() is an O(1) ~30 us D2D copy with zero GDP recomputation.
    bool forward_verify_window(const int32_t* tok_ids,
                               int pos0,
                               int T,
                               bool save_step_snaps,
                               std::string& err);

    // Exact speculative draft-rejection rollback: restores trunk GDP state + conv state to post-step
    // `accepted_step` (0 <= accepted_step < T) and resets trunk DSA KV/Indexer cursors to `pos0 + accepted_step + 1`.
    bool rollback_trunk_to_step(int pos0, int accepted_step, int T, std::string& err);

    // ---- Built-in 3-Token MoE MTP (mtp_layers.0, depth=3) methods ----
    // Feeds `count` true target hidden states (starting at row `h_row_offset` of `d_h_target_src`)
    // paired with `next_tok_ids[0..count-1]` into MTP at KV positions [pos0, pos0 + count).
    // Saves final post-mtp_norm hidden state into d_h_mtp_cur and computes d_mtp_logits (1 row).
    bool mtp_forward_batch(int pos0,
                           int count,
                           const int32_t* next_tok_ids,
                           const void* d_h_target_src,
                           int h_row_offset,
                           std::string& err);

    // Advances MTP by 1 autoregressive draft step at MTP KV position `pos`, pairing `draft_tok_id`
    // with d_h_mtp_cur, updating d_h_mtp_cur in place, and computing d_mtp_logits (1 row).
    bool mtp_forward_draft_step(int pos, int32_t draft_tok_id, std::string& err);

    // Single-token MTP catch-up after prefix RESUME N: feeds (next_tok_id, d_h_last) at MTP pos N-1.
    bool catchup_mtp_single(int pos, int32_t next_tok_id, std::string& err);

    void set_mtp_kv_len(int mtp_len);
    void save_verify_row_as_last_hidden(int row);
    const void* trunk_verify_hidden_device() const noexcept;
    const void* trunk_last_hidden_device() const noexcept;

    // ---- Logits / Argmax D2H helpers ----
    void argmax_trunk_rows(int T, int32_t* h_out_ids, float* h_out_probs_opt = nullptr);
    void argmax_mtp_row(int32_t* h_out_id, float* h_out_prob);
    void copy_trunk_logits_d2h(int T, float* h_dst);
    void copy_mtp_logits_d2h(float* h_dst);
    // Zero-bounce pinned-host D2H (full PCIe DMA speed for probabilistic sampling!)
    float* fetch_trunk_logits_pinned(int T);
    float* fetch_mtp_logits_pinned();

    // ---- Turn-Boundary Prefix State Cache Export / Import ----
    size_t gdp_state_bytes() const noexcept;   // 32-layer GDP S + conv + last_h_target (12 KB)
    size_t dsa_kv_row_bytes() const noexcept;  // per-token bytes across 8 trunk + (1 MTP if loaded) DSA layers
    bool export_gdp_state(void* h_dst, size_t bytes, std::string& err) const;
    bool import_gdp_state(const void* h_src, size_t bytes, std::string& err);
    bool export_dsa_kv_range(int start_pos, int count, void* h_dst, size_t bytes, std::string& err) const;
    bool import_dsa_kv_range(int start_pos, int count, const void* h_src, size_t bytes, std::string& err);
    void set_kv_cursors(int trunk_pos, int mtp_pos);

    // ---- Oracle Parity Trace (--verify-oracle real_golden.bin) ----
    // Runs exact forward on `tok_ids[0..T-1]`, capturing:
    //   - `out_block_streams`: [40][3 * 3072] last-token 3-stream wide residual after each block
    //   - `out_final_h`:       [T * 3072] final post-norm hidden states
    //   - `out_trunk_logits`:  [V] last-position trunk logits
    //   - `out_mtp_hidden`:    [3][3072] post-mtp_norm hidden states for 3 autoregressive MTP steps
    //   - `out_mtp_logits`:    [3][V] logits for 3 autoregressive MTP steps
    //   - `out_mtp_top1`:      [3] argmax token IDs for 3 MTP steps
    bool run_oracle_trace(const int32_t* tok_ids,
                          int T,
                          const int32_t* forced_mtp_toks, // nullable: if non-null, feeds exact golden tokens [3]
                          std::vector<float>& out_final_h,
                          std::vector<float>& out_trunk_logits,
                          std::vector<std::vector<float>>& out_block_streams,
                          std::vector<std::vector<float>>& out_mtp_hidden,
                          std::vector<std::vector<float>>& out_mtp_logits,
                          std::vector<int32_t>& out_mtp_top1,
                          std::string& err);

    // ---- Stats & Profiling ----
    NcCacheStats cache_stats() const noexcept;
    void reset_cache_stats() noexcept;
    const NcVerifyProfile& verify_profile() const noexcept;
    const NcVerifyProfile& prefill_profile() const noexcept;
    void reset_profiles() noexcept;
    void save_expert_profile_if_configured() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nc
