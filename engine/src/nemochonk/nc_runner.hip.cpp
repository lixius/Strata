// engine/src/nemochonk/nc_runner.hip.cpp - Full 40-block + Built-in 3-Token MoE MTP
// standalone MI50 (gfx906) runner for NemoChonk-Nano-95B-A7B-Preview.
//
// Integrates:
//   - nc_format.h (trunk.bin, experts.bin, mtp.bin pack contract)
//   - gfx906_nc_{common,wide_res,q8_mmvq,gdp}.cuh (3-stream WideRes, Q8_0 SoA64, BF16, 3-step GDP)
//   - gfx906_nc_{dsa,moe}.cuh + nc_expert_cache.hpp (NoPE DSA 16:1 MQA, Shortcut Latent MXFP4 MoE)
//
// Key MI50 optimizations:
//   - Single-slice GPU upload of trunk.bin (4.45 GiB) + mtp.bin (0.08 GiB) + in-place 64-row SoA Q8_0
//     repack (+0 B VRAM) + POSIX_FADV_DONTNEED to drop host file page cache.
//   - Zero-bubble shortcut_moe_pos1 GPU/CPU overlap: on every MoE block (28 trunk + 1 MTP), router +
//     down_proj + 3 KB D2H run BEFORE the mixer, hipEventRecord triggers Xeon AVX2 18-thread CPU
//     miss execution WHILE GPU runs the entire GDP/DSA mixer + shared_experts + VRAM-hit experts!
//   - Fused cross-block Wide Residual write + next-block (mixer + shortcut) read + RMSNorm + Q8Act.
//   - Single-launch 32-layer GDP rollback kernel (~30 us) on speculative draft rejection.
//   - Every helper kernel in this TU is Wave64 native with 0 B VGPR/SGPR spill and 0 B scratch.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "nc_format.h"
#include "nc_model.hpp"
#include "gfx906_nc_common.cuh"
#include "gfx906_nc_wide_res.cuh"
#include "gfx906_nc_q8_mmvq.cuh"
#include "gfx906_nc_gdp.cuh"
#include "gfx906_nc_dsa.cuh"
#include "gfx906_nc_moe.cuh"
#include "nc_expert_cache.hpp"

namespace nc {

// ============================================================================
// Standalone 0-Spill Wave64 Helper Kernels (all verified 0 B spill / 0 B scratch)
// ============================================================================

// Convert staged BF16 embeddings [T, 3072] -> FP32 [T, num_streams, 3072] (broadcast if num_streams == 3).
__launch_bounds__(256, 4)
__global__ void nc_bf16_staged_to_f32_streams_kernel(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int T, int dim, int num_streams) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const uint16_t* srow = src_bf16 + std::size_t(t) * std::size_t(dim);
    float* drow = dst_f32 + std::size_t(t) * std::size_t(num_streams) * std::size_t(dim);
    for (int c = tid; c < dim; c += 256) {
        const float v = nc_bf16_to_f32(srow[c]);
        for (int s = 0; s < num_streams; ++s) {
            drow[std::size_t(s) * std::size_t(dim) + c] = v;
        }
    }
}

// Fused MTP Megatron input norm + concat + Q8Act quantize:
//   out_q8[t, 0..95]   = Q8Act(RMSNorm(embed[t], norm_e, eps))
//   out_q8[t, 96..191] = Q8Act(RMSNorm(h_in[t],  norm_h, eps))
// Feeds mtp.linear [3072, 6144] directly in ONE launch, 32 B LDS, 0 B spill!
__launch_bounds__(256, 4)
__global__ void nc_mtp_norm_concat_q8_kernel(
    const float* __restrict__ embed_f32, // [T, 3072]
    const float* __restrict__ h_in_f32,  // [T, 3072]
    const float* __restrict__ norm_e_w,  // [3072]
    const float* __restrict__ norm_h_w,  // [3072]
    NcQ8Act*     __restrict__ out_q8,    // [T, 192] (6144 / 32 = 192 blocks per row)
    float eps, int T) {
    constexpr int DIM = 3072;
    constexpr int NB  = 96; // 3072 / 32
    __shared__ float s_wsum_e[4];
    __shared__ float s_wsum_h[4];

    const int t = int(blockIdx.x);
    if (t >= T) return;

    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int wave   = nc_readfirstlane_i32(tid >> 6);
    const int hwave  = tid >> 5; // 0..7
    const int l32    = tid & 31;

    const float* erow = embed_f32 + std::size_t(t) * std::size_t(DIM);
    const float* hrow = h_in_f32  + std::size_t(t) * std::size_t(DIM);

    float sse = 0.0f;
    float ssh = 0.0f;
    for (int blk = hwave; blk < NB; blk += 8) {
        const int c = blk * 32 + l32;
        const float ve = erow[c];
        const float vh = hrow[c];
        sse = fmaf(ve, ve, sse);
        ssh = fmaf(vh, vh, ssh);
    }

    const float wse = nc_wave_sum64_dpp(sse);
    const float wsh = nc_wave_sum64_dpp(ssh);
    if (lane64 == 0) {
        s_wsum_e[wave] = wse;
        s_wsum_h[wave] = wsh;
    }
    __syncthreads();

    const float inv_e = rsqrtf(((s_wsum_e[0] + s_wsum_e[1]) + (s_wsum_e[2] + s_wsum_e[3])) * (1.0f / float(DIM)) + eps);
    const float inv_h = rsqrtf(((s_wsum_h[0] + s_wsum_h[1]) + (s_wsum_h[2] + s_wsum_h[3])) * (1.0f / float(DIM)) + eps);

    NcQ8Act* dst_e = out_q8 + std::size_t(t) * std::size_t(2 * NB);
    NcQ8Act* dst_h = dst_e + NB;

    for (int blk = hwave; blk < NB; blk += 8) {
        const int c = blk * 32 + l32;
        const float ye = erow[c] * inv_e * norm_e_w[c];
        nc_quant32_to_q8act_and_q80(ye, lane64, dst_e + blk, nullptr);
    }
    for (int blk = hwave; blk < NB; blk += 8) {
        const int c = blk * 32 + l32;
        const float yh = hrow[c] * inv_h * norm_h_w[c];
        nc_quant32_to_q8act_and_q80(yh, lane64, dst_h + blk, nullptr);
    }
}

// Fused single-stream residual add + RMSNorm (+ optional Q8Act quantize) for MTP layer 0.
//   res[t, c] += upd[t, c] (+ extra[t, c] if HAS_EXTRA)
//   y[t, c]    = RMSNorm(res[t, c], norm_w[c], eps)
template <bool HAS_EXTRA>
__launch_bounds__(256, 4)
__global__ void nc_res_add_rmsnorm_3072_kernel(
    float*       __restrict__ res,        // [T, 3072] updated in-place
    const float* __restrict__ upd,        // [T, 3072]
    const float* __restrict__ extra,      // [T, 3072] or nullptr
    const float* __restrict__ norm_w,     // [3072]
    float*       __restrict__ out_f32,    // [T, 3072] or nullptr
    NcQ8Act*     __restrict__ out_q8act,  // [T, 96]   or nullptr
    float eps, int T) {
    constexpr int DIM = 3072;
    constexpr int NB  = 96;
    __shared__ float s_wsum[4];

    const int t = int(blockIdx.x);
    if (t >= T) return;

    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int wave   = nc_readfirstlane_i32(tid >> 6);
    const int hwave  = tid >> 5;
    const int l32    = tid & 31;

    const std::size_t off = std::size_t(t) * std::size_t(DIM);
    float* rrow = res + off;
    const float* urow = upd + off;
    const float* erow = HAS_EXTRA ? (extra + off) : nullptr;

    float ss = 0.0f;
    for (int blk = hwave; blk < NB; blk += 8) {
        const int c = blk * 32 + l32;
        float v = rrow[c] + urow[c];
        if constexpr (HAS_EXTRA) v += erow[c];
        rrow[c] = v;
        ss = fmaf(v, v, ss);
    }
    const float ws = nc_wave_sum64_dpp(ss);
    if (lane64 == 0) s_wsum[wave] = ws;
    __syncthreads();

    const float inv_rms = rsqrtf(((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) * (1.0f / float(DIM)) + eps);
    float* yrow = out_f32 ? (out_f32 + off) : nullptr;
    NcQ8Act* qrow = out_q8act ? (out_q8act + std::size_t(t) * std::size_t(NB)) : nullptr;

    for (int blk = hwave; blk < NB; blk += 8) {
        const int c = blk * 32 + l32;
        const float y = rrow[c] * inv_rms * norm_w[c];
        if (yrow) yrow[c] = y;
        if (qrow) nc_quant32_to_q8act_and_q80(y, lane64, qrow + blk, nullptr);
    }
}

// 2-stage 0-spill Wave64 top-1 softmax probability for 1 row (avoids 1 MiB D2H on greedy MTP --draft-conf!)
// Given `d_max_val[0]` already computed by nc_argmax_f32_batch:
//   stage1 sums expf(logits[i] - max_val) per block -> block_sums[256]
//   stage2 sums block_sums[256] -> out_prob[0] = 1.0f / total_sum
__launch_bounds__(256, 4)
__global__ void nc_top1_prob_stage1_kernel(
    const float* __restrict__ logits, int vocab_size,
    const float* __restrict__ d_max_val, float* __restrict__ block_sums) {
    __shared__ float s_wsum[4];
    const int bid = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);
    const float m = d_max_val[0];
    const int stride = 256 * 256;
    float s = 0.0f;
    for (int i = bid * 256 + tid; i < vocab_size; i += stride) {
        s += expf(logits[i] - m);
    }
    const float ws = nc_wave_sum64_dpp(s);
    if (l == 0) s_wsum[w] = ws;
    __syncthreads();
    if (tid == 0) {
        block_sums[bid] = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    }
}

__launch_bounds__(256, 4)
__global__ void nc_top1_prob_stage2_kernel(
    const float* __restrict__ block_sums, float* __restrict__ out_prob) {
    __shared__ float s_wsum[4];
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);
    const float ws = nc_wave_sum64_dpp(block_sums[tid]);
    if (l == 0) s_wsum[w] = ws;
    __syncthreads();
    if (tid == 0) {
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        out_prob[0] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

// ============================================================================
// Resolved Per-Block & MTP GPU Weight Pointer Tables
// ============================================================================

struct NcBlockWeights {
    // Wide-residual attention connection + norm
    const float* attn_read_logit = nullptr;
    const float* attn_write_logit = nullptr;
    const float* attn_ret_logit = nullptr;
    const float* attn_norm = nullptr;

    // GDP mixer weights (valid when mixer_type == NC_MIXER_GDP)
    const void*     gdp_wqkv = nullptr;        // Q8_0 SoA64 [16896, 3072]
    const void*     gdp_wo = nullptr;          // Q8_0 SoA64 [3072, 1536]
    const uint16_t* gdp_wo_gate = nullptr;     // BF16 [1536, 3072]
    const uint16_t* gdp_w_decay_beta = nullptr;// BF16 [96, 3072]
    const float*    gdp_conv1d = nullptr;      // F32  [16896, 4]
    const float*    gdp_A_log = nullptr;       // F32  [24]
    const float*    gdp_dt_bias = nullptr;     // F32  [24]
    const float*    gdp_o_norm = nullptr;      // F32  [1536]

    // DSA mixer weights (valid when mixer_type == NC_MIXER_DSA)
    const void*     dsa_qkv = nullptr;           // Q8_0 SoA64 [4608, 3072]
    const void*     dsa_wo = nullptr;            // Q8_0 SoA64 [3072, 4096]
    const float*    dsa_idx_q_norm_w = nullptr;  // F32  [3072]
    const float*    dsa_idx_q_norm_b = nullptr;  // F32  [3072]
    const void*     dsa_idx_wq_b = nullptr;      // Q8_0 SoA64 OR BF16 [512, 3072]
    bool            dsa_idx_wq_b_is_bf16 = false;
    const uint16_t* dsa_idx_wk = nullptr;        // BF16 [128, 3072]
    const uint16_t* dsa_idx_wproj = nullptr;     // BF16 [4, 3072]
    const float*    dsa_idx_k_norm_w = nullptr;  // F32  [128]
    const float*    dsa_idx_k_norm_b = nullptr;  // F32  [128]

    // FFN connection + norm (valid when ffn_type != NC_FFN_NONE)
    const float* ffn_read_logit = nullptr;
    const float* ffn_write_logit = nullptr;
    const float* ffn_ret_logit = nullptr;
    const float* ffn_norm = nullptr;

    // Dense FFN (valid when ffn_type == NC_FFN_DENSE)
    const void* dense_w1 = nullptr; // Q8_0 SoA64 [12288, 3072]
    const void* dense_w2 = nullptr; // Q8_0 SoA64 [3072, 12288]

    // Shortcut Latent MoE (valid when ffn_type == NC_FFN_MOE)
    const float*    moe_shortcut_read_logit = nullptr; // F32 [3]
    const float*    moe_shortcut_pre_norm = nullptr;   // F32 [3072]
    const uint16_t* moe_gate = nullptr;                // BF16 [512, 3072]
    const float*    moe_router_biases = nullptr;       // F32 [512]
    const uint16_t* moe_down_proj = nullptr;           // BF16 [768, 3072]
    const float*    moe_latent_norm = nullptr;         // F32 [768]
    const uint16_t* moe_up_proj = nullptr;             // BF16 [3072, 768]
    const void*     moe_shared_w1 = nullptr;           // Q8_0 SoA64 [4096, 3072]
    const void*     moe_shared_w2 = nullptr;           // Q8_0 SoA64 [3072, 4096]
};

struct NcMtpWeights {
    const float*    norm_e = nullptr;           // F32  [3072]
    const float*    norm_h = nullptr;           // F32  [3072]
    const float*    norm = nullptr;             // F32  [3072]
    const void*     linear = nullptr;           // Q8_0 SoA64 [3072, 6144]
    const float*    attn_norm = nullptr;        // F32  [3072]
    const void*     dsa_qkv = nullptr;          // Q8_0 SoA64 [4608, 3072]
    const void*     dsa_wo = nullptr;           // Q8_0 SoA64 [3072, 4096]
    const float*    dsa_idx_q_norm_w = nullptr; // F32  [3072]
    const float*    dsa_idx_q_norm_b = nullptr; // F32  [3072]
    const void*     dsa_idx_wq_b = nullptr;     // Q8_0 SoA64 OR BF16 [512, 3072]
    bool            dsa_idx_wq_b_is_bf16 = false;
    const uint16_t* dsa_idx_wk = nullptr;       // BF16 [128, 3072]
    const uint16_t* dsa_idx_wproj = nullptr;    // BF16 [4, 3072]
    const float*    dsa_idx_k_norm_w = nullptr; // F32  [128]
    const float*    dsa_idx_k_norm_b = nullptr; // F32  [128]
    const float*    ffn_norm = nullptr;         // F32  [3072]
    const float*    shortcut_pre_norm = nullptr;// F32  [3072]
    const uint16_t* moe_gate = nullptr;         // BF16 [512, 3072]
    const float*    moe_router_biases = nullptr;// F32  [512]
    const uint16_t* moe_down_proj = nullptr;    // BF16 [768, 3072]
    const float*    moe_latent_norm = nullptr;  // F32  [768]
    const uint16_t* moe_up_proj = nullptr;      // BF16 [3072, 768]
    const void*     moe_shared_w1 = nullptr;    // Q8_0 SoA64 [4096, 3072]
    const void*     moe_shared_w2 = nullptr;    // Q8_0 SoA64 [3072, 4096]
};

// ============================================================================
// NcRunner::Impl
// ============================================================================

struct NcRunner::Impl {
    static constexpr int kMaxVerifyT = 8; // verify windows T=1..8 (MTP uses T<=4)
    static constexpr size_t kGdpStateElems = size_t(NC_GDP_NH) * NC_GDP_KD * NC_GDP_VD;     // 196,608 floats (768 KiB)
    static constexpr size_t kGdpConvElems  = size_t(NC_GDP_CONV_DIM) * NC_GDP_CONV_STATE;   //  50,688 floats (198 KiB)

    NcRunnerOpts opts{};
    NcModelInfo  info{};
    hipStream_t  st = nullptr;
    hipEvent_t   ev_route = nullptr;

    // Uploaded contiguous GPU weight regions
    uint8_t* d_trunk_gpu = nullptr;
    size_t   trunk_gpu_bytes = 0;
    uint8_t* d_mtp_gpu = nullptr;
    size_t   mtp_gpu_bytes = 0;

    // Host mmap'd tok_embeddings.weight [262144, 3072] BF16 (1.50 GiB)
    int             trunk_fd = -1;
    const uint8_t*  trunk_embed_map = nullptr;
    size_t          trunk_embed_map_bytes = 0;
    const uint16_t* h_tok_embeddings = nullptr;

    // Resolved global & per-block pointers
    const float* w_readout_logit = nullptr;
    const float* w_final_norm = nullptr;
    const void*  w_lm_head = nullptr; // Q8_0 SoA64 OR BF16 [262144, 3072]
    bool         w_lm_head_is_bf16 = false;
    NcBlockWeights blocks[NC_NUM_BLOCKS]{};
    NcMtpWeights   mtp{};

    // Persistent 32-layer GDP states + 4-step verify rollback snapshots
    float* d_gdp_states = nullptr;       // [32, 196608]
    float* d_gdp_convs = nullptr;        // [32, 50688]
    float* d_gdp_state_snaps = nullptr;  // [32, 4, 196608]
    float* d_gdp_conv_snaps = nullptr;   // [32, 4, 50688]
    static constexpr int kSnapT = 4;     // MTP depth=3 => max verify T=4

    // Persistent DSA KV + Indexer K caches: 8 trunk layers [0..7] + 1 MTP layer [8]
    nc_dsa::NcDsaLayerCache dsa_caches[NC_NUM_DSA_LAYERS + 1];
    nc_dsa::NcDsaWorkspace  dsa_ws;

    // Hybrid VRAM + 18-thread Xeon AVX2 MXFP4 expert cache (28 trunk + 1 MTP = 29 layers)
    nc_moe::NcExpertCache expert_cache;
    int mtp_moe_layer_idx = -1;

    // Activation scratch buffers (sized for max_T = max(chunk_size, kMaxVerifyT))
    int max_T = 512;
    uint16_t* h_embed_pinned = nullptr;    // [max_T, 3072] BF16
    uint16_t* d_embed_bf16 = nullptr;      // [max_T, 3072] BF16
    float*    d_R = nullptr;               // [max_T, 3, 3072] FP32
    float*    d_x_f32 = nullptr;           // [max_T, 3072] FP32
    NcQ8Act*  d_x_q8 = nullptr;            // [max_T, 96]
    float*    d_shortcut_f32 = nullptr;    // [max_T, 3072] FP32
    float*    d_mixer_out = nullptr;       // [max_T, 3072] FP32
    float*    d_ffn_out = nullptr;         // [max_T, 3072] FP32
    float*    d_shared_out = nullptr;      // [max_T, 3072] FP32

    // GDP scratch
    float*   d_gdp_qkv_raw = nullptr;      // [max_T, 16896] FP32
    float*   d_gdp_qkv_conv = nullptr;     // [max_T, 16896] FP32 (out-of-place for T > 64)
    float*   d_gdp_gate = nullptr;         // [max_T, 1536] FP32
    float*   d_gdp_decay_beta = nullptr;   // [max_T, 96] FP32
    float*   d_gdp_out_f32 = nullptr;      // [max_T, 1536] FP32
    NcQ8Act* d_gdp_out_q8 = nullptr;       // [max_T, 48]

    // DSA scratch
    float*   d_dsa_qkv = nullptr;          // [max_T, 4608] FP32
    float*   d_dsa_attn_out = nullptr;     // [max_T, 4096] FP32
    NcQ8Act* d_dsa_out_q8 = nullptr;       // [max_T, 128]
    float*   d_idx_ln_f32 = nullptr;       // [max_T, 3072] FP32
    NcQ8Act* d_idx_ln_q8 = nullptr;        // [max_T, 96]
    float*   d_idx_q_raw = nullptr;        // [max_T, 512] FP32
    float*   d_idx_k_raw = nullptr;        // [max_T, 128] FP32
    float*   d_idx_w_raw = nullptr;        // [max_T, 4] FP32

    // Dense / Shared FFN scratch
    float*   d_ffn_mid = nullptr;          // [max_T, 12288] FP32
    NcQ8Act* d_ffn_mid_q8 = nullptr;       // [max_T, 384]

    // MoE scratch
    float*              d_router_logits = nullptr; // [max_T, 512] FP32
    int32_t*            d_topk_ids = nullptr;      // [max_T, 10]
    float*              d_topk_weights = nullptr;  // [max_T, 10]
    int32_t*            h_topk_pinned = nullptr;   // [max_T, 10]
    float*              d_latent_in = nullptr;     // [max_T, 768] FP32
    nc_moe::NcQ8_0Gpu*  d_latent_gpu_q8 = nullptr;     // [max_T, 24]
    nc_moe::NcBlockQ8_0* d_latent_cpu_q8 = nullptr;    // [max_T, 24] (legacy STRATA_NC_MOE_U8_ACT=0)
    nc_moe::NcBlockQ8_0* h_latent_pinned = nullptr;    // [max_T, 24] (legacy)
    nc_moe::NcQ8_0Gpu*  h_latent_gpu_pinned = nullptr; // [max_T, 24] (Plan A FP32 scale shared with GPU)
    float*              d_pair_out = nullptr;      // [max_T * 10, 768] FP32
    float*              d_latent_out = nullptr;    // [max_T, 768] FP32

    // Final hidden, verify hidden, MTP hidden & logits
    float*   d_h_final = nullptr;          // [max_T, 3072] FP32
    NcQ8Act* d_h_final_q8 = nullptr;       // [max_T, 96]
    float*   d_h_last = nullptr;           // [3072] FP32 (turn-boundary h_target[pos-1])
    float*   d_h_verify = nullptr;         // [kMaxVerifyT, 3072] FP32
    float*   d_logits = nullptr;           // [kMaxVerifyT, 262144] FP32

    // MTP scratch
    float*   d_mtp_embed_f32 = nullptr;    // [max_T, 3072] FP32
    NcQ8Act* d_mtp_cat_q8 = nullptr;       // [max_T, 192]
    float*   d_mtp_res = nullptr;          // [max_T, 3072] FP32
    float*   d_mtp_h_out = nullptr;        // [max_T, 3072] FP32
    NcQ8Act* d_mtp_h_last_q8 = nullptr;    // [96] (last row for lm_head)
    float*   d_h_mtp_cur = nullptr;        // [3072] FP32 (current autoregressive MTP hidden)
    float*   d_mtp_logits = nullptr;       // [262144] FP32

    // Fast GPU argmax + top1-prob scratch
    void*    d_argmax_scratch = nullptr;
    int32_t* d_argmax_ids = nullptr;       // [kMaxVerifyT]
    float*   d_argmax_vals = nullptr;      // [kMaxVerifyT]
    float*   d_prob_block_sums = nullptr;  // [256]
    float*   d_top1_prob = nullptr;        // [1]
    int32_t* h_argmax_pinned = nullptr;    // [kMaxVerifyT]
    float*   h_prob_pinned = nullptr;      // [kMaxVerifyT]
    float*   h_logits_pinned = nullptr;    // [kMaxVerifyT, 262144] pinned host DMA buffer (zero bounce!)
    float*   h_mtp_logits_pinned = nullptr;// [262144] pinned host DMA buffer

    // Profiling state
    NcVerifyProfile prof_verify{};
    NcVerifyProfile prof_prefill{};

    ~Impl() { destroy(); }

    static uint64_t fnv1a_bytes(uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    }

    static bool upload_file_region_to_gpu(const std::string& path,
                                          uint64_t offset,
                                          uint64_t nbytes,
                                          uint8_t** out_dev,
                                          hipStream_t st,
                                          std::string& err) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + path + ": " + std::strerror(errno);
            return false;
        }
        uint8_t* dev = nullptr;
        hipError_t he = hipMalloc(reinterpret_cast<void**>(&dev), nbytes);
        if (he != hipSuccess) {
            ::close(fd);
            err = "hipMalloc(" + std::to_string(nbytes) + ") failed: " + hipGetErrorString(he);
            return false;
        }

        constexpr size_t kStage = 64ull << 20; // 64 MiB pinned staging
        uint8_t* h_stg = nullptr;
        he = hipHostMalloc(reinterpret_cast<void**>(&h_stg), std::min<size_t>(kStage, nbytes), hipHostMallocDefault);
        if (he != hipSuccess) {
            (void)hipFree(dev);
            ::close(fd);
            err = "hipHostMalloc staging failed";
            return false;
        }

        uint64_t done = 0;
        while (done < nbytes) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kStage, nbytes - done));
            size_t got = 0;
            while (got < chunk) {
                ssize_t r = ::pread(fd, h_stg + got, chunk - got, static_cast<off_t>(offset + done + got));
                if (r <= 0) {
                    if (r < 0 && errno == EINTR) continue;
                    (void)hipHostFree(h_stg);
                    (void)hipFree(dev);
                    ::close(fd);
                    err = "pread failed on " + path;
                    return false;
                }
                got += static_cast<size_t>(r);
            }
            NC_HIP_CHECK(hipMemcpyAsync(dev + done, h_stg, chunk, hipMemcpyHostToDevice, st));
            NC_HIP_CHECK(hipStreamSynchronize(st));
            done += chunk;
        }

        (void)hipHostFree(h_stg);
        // Drop host page cache for uploaded GPU weight region (keeps DDR4 free for 44.6 GiB experts!)
        (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
        ::close(fd);
        *out_dev = dev;
        return true;
    }

    static bool repack_all_q8_soa64_inplace(const NcPackIndex& idx,
                                            uint8_t* gpu_base,
                                            hipStream_t st,
                                            int& repacked_count,
                                            std::string& err) {
        repacked_count = 0;
        constexpr size_t kRepackScratch = 32ull << 20;
        void* d_tmp = nullptr;
        hipError_t he = hipMalloc(&d_tmp, kRepackScratch);
        if (he != hipSuccess) {
            err = "hipMalloc repack scratch failed";
            return false;
        }
        for (const auto& t : idx.tensors) {
            if (t.placement != NC_PLACE_GPU) continue;
            if (t.dtype != NC_DTYPE_Q8_0) continue;
            // CRITICAL: Skip contiguous fused aliases (wqkv, qkv) so no 64-row tile is repacked twice!
            if ((t.flags & NC_TENSOR_FLAG_ALIAS) != 0u) continue;
            if (t.ndim != 2) continue;
            const int n_out = static_cast<int>(t.shape[0]);
            const int n_in  = static_cast<int>(t.shape[1]);
            if ((n_out % 64) != 0 || (n_in % 32) != 0) {
                (void)hipFree(d_tmp);
                err = std::string("Q8_0 tensor ") + t.name + " shape not divisible by (64,32)";
                return false;
            }
            const uint64_t rel = t.offset - idx.header.gpu_data_offset;
            nc_repack_q80_to_soa64_inplace(gpu_base + rel, n_out, n_in, d_tmp, kRepackScratch, st);
            ++repacked_count;
        }
        NC_HIP_CHECK(hipStreamSynchronize(st));
        (void)hipFree(d_tmp);
        return true;
    }

    static const void* resolve_gpu_ptr(const NcPackIndex& idx,
                                       const uint8_t* gpu_base,
                                       const std::string& name,
                                       std::string& err) {
        const NcTensorDesc* td = idx.find(name);
        if (!td || td->placement != NC_PLACE_GPU) {
            err = "missing GPU tensor: " + name;
            return nullptr;
        }
        return gpu_base + (td->offset - idx.header.gpu_data_offset);
    }

    bool init(const NcRunnerOpts& o, std::string& err) {
        destroy();
        opts = o;
        NC_HIP_CHECK(hipSetDevice(opts.device_id));
        NC_HIP_CHECK(hipStreamCreate(&st));
        NC_HIP_CHECK(hipEventCreateWithFlags(&ev_route, hipEventDisableTiming));

        const std::string trunk_path   = opts.pack_dir + "/trunk.bin";
        const std::string experts_path = opts.pack_dir + "/experts.bin";
        const std::string mtp_path     = opts.pack_dir + "/mtp.bin";

        // 1. Load trunk.bin header & tensor table
        NcPackIndex trunk_idx;
        if (!trunk_idx.load_header(trunk_path, NC_TRUNK_MAGIC)) {
            err = "failed to load trunk.bin header from " + trunk_path;
            return false;
        }
        info.cfg = trunk_idx.header.config;
        std::memcpy(info.blocks, trunk_idx.header.blocks, sizeof(info.blocks));
        info.trunk_file_bytes = trunk_idx.header.total_file_bytes;
        info.max_ctx = std::min(opts.max_ctx, info.cfg.max_position_embeddings);
        info.kv_resident = opts.kv_resident;
        info.chunk_size = std::max(8, opts.chunk_size);
        info.pool_workers = std::max(1, opts.pool_workers);
        max_T = std::max(info.chunk_size, kMaxVerifyT);

        // 2. Upload trunk.bin contiguous GPU region (4.45 GiB) + in-place SoA64 Q8_0 repack
        const double t0 = now_s();
        trunk_gpu_bytes = static_cast<size_t>(trunk_idx.header.gpu_data_bytes);
        if (!upload_file_region_to_gpu(trunk_path, trunk_idx.header.gpu_data_offset,
                                       trunk_idx.header.gpu_data_bytes, &d_trunk_gpu, st, err)) {
            return false;
        }
        int repacked_trunk = 0;
        if (!repack_all_q8_soa64_inplace(trunk_idx, d_trunk_gpu, st, repacked_trunk, err)) {
            return false;
        }
        std::fprintf(stderr, "[load] trunk.bin GPU %.2f GiB uploaded & %d Q8_0 tensors repacked SoA64 in %.2f s\n",
                     trunk_gpu_bytes / 1073741824.0, repacked_trunk, now_s() - t0);

        // 3. Mmap host tok_embeddings.weight [262144, 3072] BF16 (1.50 GiB) from trunk.bin
        {
            const NcTensorDesc* emb = trunk_idx.find("tok_embeddings.weight");
            if (!emb || emb->dtype != NC_DTYPE_BF16) {
                err = "missing BF16 tok_embeddings.weight in trunk.bin";
                return false;
            }
            trunk_fd = ::open(trunk_path.c_str(), O_RDONLY);
            if (trunk_fd < 0) {
                err = "cannot open trunk.bin for tok_embeddings mmap";
                return false;
            }
            const uint64_t map_off = trunk_idx.header.host_data_offset;
            const uint64_t map_len = trunk_idx.header.host_data_bytes;
            void* mp = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, trunk_fd, static_cast<off_t>(map_off));
            if (mp == MAP_FAILED) {
                err = "mmap tok_embeddings failed";
                return false;
            }
            trunk_embed_map = static_cast<const uint8_t*>(mp);
            trunk_embed_map_bytes = static_cast<size_t>(map_len);
            h_tok_embeddings = reinterpret_cast<const uint16_t*>(trunk_embed_map + (emb->offset - map_off));
        }

        // 4. Resolve all trunk GPU tensor pointers
        auto gptr = [&](const std::string& name) -> const void* {
            return resolve_gpu_ptr(trunk_idx, d_trunk_gpu, name, err);
        };
        w_readout_logit = static_cast<const float*>(gptr("wide_residual_readout.read_logit"));
        w_final_norm    = static_cast<const float*>(gptr("norm.weight"));
        w_lm_head       = gptr("output.weight");
        if (!w_readout_logit || !w_final_norm || !w_lm_head) return false;
        w_lm_head_is_bf16 = (trunk_idx.find("output.weight")->dtype == NC_DTYPE_BF16);
        int trunk_idx_wqb_bf16 = 0;

        for (int b = 0; b < NC_NUM_BLOCKS; ++b) {
            char pfx[16];
            std::snprintf(pfx, sizeof(pfx), "b%02d.", b);
            const std::string p(pfx);
            auto& bw = blocks[b];
            const auto& sp = info.blocks[b];

            bw.attn_read_logit  = static_cast<const float*>(gptr(p + "attn_conn.read_logit"));
            bw.attn_write_logit = static_cast<const float*>(gptr(p + "attn_conn.write_logit"));
            bw.attn_ret_logit   = static_cast<const float*>(gptr(p + "attn_conn.retention_logit"));
            bw.attn_norm        = static_cast<const float*>(gptr(p + "attn_norm"));
            if (!bw.attn_read_logit || !bw.attn_write_logit || !bw.attn_ret_logit || !bw.attn_norm) return false;

            if (sp.mixer_type == NC_MIXER_GDP) {
                bw.gdp_wqkv         = gptr(p + "gdp.wqkv");
                bw.gdp_wo           = gptr(p + "gdp.wo");
                bw.gdp_wo_gate      = static_cast<const uint16_t*>(gptr(p + "gdp.wo_gate"));
                bw.gdp_w_decay_beta = static_cast<const uint16_t*>(gptr(p + "gdp.w_decay_beta"));
                bw.gdp_conv1d       = static_cast<const float*>(gptr(p + "gdp.conv1d"));
                bw.gdp_A_log        = static_cast<const float*>(gptr(p + "gdp.A_log"));
                bw.gdp_dt_bias      = static_cast<const float*>(gptr(p + "gdp.dt_bias"));
                bw.gdp_o_norm       = static_cast<const float*>(gptr(p + "gdp.o_norm"));
                if (!bw.gdp_wqkv || !bw.gdp_wo || !bw.gdp_wo_gate || !bw.gdp_w_decay_beta ||
                    !bw.gdp_conv1d || !bw.gdp_A_log || !bw.gdp_dt_bias || !bw.gdp_o_norm) return false;
            } else {
                bw.dsa_qkv          = gptr(p + "dsa.qkv");
                bw.dsa_wo           = gptr(p + "dsa.wo");
                bw.dsa_idx_q_norm_w = static_cast<const float*>(gptr(p + "dsa.idx.q_input_norm.w"));
                bw.dsa_idx_q_norm_b = static_cast<const float*>(gptr(p + "dsa.idx.q_input_norm.b"));
                bw.dsa_idx_wq_b     = gptr(p + "dsa.idx.wq_b");
                if (bw.dsa_idx_wq_b) {
                    bw.dsa_idx_wq_b_is_bf16 = (trunk_idx.find(p + "dsa.idx.wq_b")->dtype == NC_DTYPE_BF16);
                    if (bw.dsa_idx_wq_b_is_bf16) ++trunk_idx_wqb_bf16;
                }
                bw.dsa_idx_wk       = static_cast<const uint16_t*>(gptr(p + "dsa.idx.wk"));
                bw.dsa_idx_wproj    = static_cast<const uint16_t*>(gptr(p + "dsa.idx.weights_proj"));
                bw.dsa_idx_k_norm_w = static_cast<const float*>(gptr(p + "dsa.idx.k_norm.w"));
                bw.dsa_idx_k_norm_b = static_cast<const float*>(gptr(p + "dsa.idx.k_norm.b"));
                if (!bw.dsa_qkv || !bw.dsa_wo || !bw.dsa_idx_q_norm_w || !bw.dsa_idx_q_norm_b ||
                    !bw.dsa_idx_wq_b || !bw.dsa_idx_wk || !bw.dsa_idx_wproj ||
                    !bw.dsa_idx_k_norm_w || !bw.dsa_idx_k_norm_b) return false;
            }

            if (sp.ffn_type != NC_FFN_NONE) {
                bw.ffn_read_logit  = static_cast<const float*>(gptr(p + "ffn_conn.read_logit"));
                bw.ffn_write_logit = static_cast<const float*>(gptr(p + "ffn_conn.write_logit"));
                bw.ffn_ret_logit   = static_cast<const float*>(gptr(p + "ffn_conn.retention_logit"));
                bw.ffn_norm        = static_cast<const float*>(gptr(p + "ffn_norm"));
                if (!bw.ffn_read_logit || !bw.ffn_write_logit || !bw.ffn_ret_logit || !bw.ffn_norm) return false;
            }
            if (sp.ffn_type == NC_FFN_DENSE) {
                bw.dense_w1 = gptr(p + "dense.w1");
                bw.dense_w2 = gptr(p + "dense.w2");
                if (!bw.dense_w1 || !bw.dense_w2) return false;
            } else if (sp.ffn_type == NC_FFN_MOE) {
                bw.moe_shortcut_read_logit = static_cast<const float*>(gptr(p + "moe.shortcut_read_logit"));
                bw.moe_shortcut_pre_norm   = static_cast<const float*>(gptr(p + "moe.shortcut_pre_norm"));
                bw.moe_gate                = static_cast<const uint16_t*>(gptr(p + "moe.gate"));
                bw.moe_router_biases       = static_cast<const float*>(gptr(p + "moe.router_biases"));
                bw.moe_down_proj           = static_cast<const uint16_t*>(gptr(p + "moe.down_proj"));
                bw.moe_latent_norm         = static_cast<const float*>(gptr(p + "moe.latent_norm"));
                bw.moe_up_proj             = static_cast<const uint16_t*>(gptr(p + "moe.up_proj"));
                bw.moe_shared_w1           = gptr(p + "moe.shared_w1");
                bw.moe_shared_w2           = gptr(p + "moe.shared_w2");
                if (!bw.moe_shortcut_read_logit || !bw.moe_shortcut_pre_norm || !bw.moe_gate ||
                    !bw.moe_router_biases || !bw.moe_down_proj || !bw.moe_latent_norm ||
                    !bw.moe_up_proj || !bw.moe_shared_w1 || !bw.moe_shared_w2) return false;
            }
        }

        // 5. Optional mtp.bin GPU weights + header
        NcPackIndex mtp_idx;
        uint64_t mtp_experts_off = 0;
        if (opts.load_mtp && ::access(mtp_path.c_str(), R_OK) == 0) {
            if (!mtp_idx.load_header(mtp_path, NC_MTP_MAGIC)) {
                err = "failed to load mtp.bin header from " + mtp_path;
                return false;
            }
            mtp_gpu_bytes = static_cast<size_t>(mtp_idx.header.gpu_data_bytes);
            if (!upload_file_region_to_gpu(mtp_path, mtp_idx.header.gpu_data_offset,
                                           mtp_idx.header.gpu_data_bytes, &d_mtp_gpu, st, err)) {
                return false;
            }
            int repacked_mtp = 0;
            if (!repack_all_q8_soa64_inplace(mtp_idx, d_mtp_gpu, st, repacked_mtp, err)) {
                return false;
            }
            auto mptr = [&](const std::string& name) -> const void* {
                return resolve_gpu_ptr(mtp_idx, d_mtp_gpu, name, err);
            };
            mtp.norm_e            = static_cast<const float*>(mptr("mtp.norm_e"));
            mtp.norm_h            = static_cast<const float*>(mptr("mtp.norm_h"));
            mtp.norm              = static_cast<const float*>(mptr("mtp.norm"));
            mtp.linear            = mptr("mtp.linear");
            mtp.attn_norm         = static_cast<const float*>(mptr("mtp.l0.attn_norm"));
            mtp.dsa_qkv           = mptr("mtp.l0.dsa.qkv");
            mtp.dsa_wo            = mptr("mtp.l0.dsa.wo");
            mtp.dsa_idx_q_norm_w  = static_cast<const float*>(mptr("mtp.l0.dsa.idx.q_input_norm.w"));
            mtp.dsa_idx_q_norm_b  = static_cast<const float*>(mptr("mtp.l0.dsa.idx.q_input_norm.b"));
            mtp.dsa_idx_wq_b      = mptr("mtp.l0.dsa.idx.wq_b");
            if (mtp.dsa_idx_wq_b) {
                mtp.dsa_idx_wq_b_is_bf16 = (mtp_idx.find("mtp.l0.dsa.idx.wq_b")->dtype == NC_DTYPE_BF16);
            }
            mtp.dsa_idx_wk        = static_cast<const uint16_t*>(mptr("mtp.l0.dsa.idx.wk"));
            mtp.dsa_idx_wproj     = static_cast<const uint16_t*>(mptr("mtp.l0.dsa.idx.weights_proj"));
            mtp.dsa_idx_k_norm_w  = static_cast<const float*>(mptr("mtp.l0.dsa.idx.k_norm.w"));
            mtp.dsa_idx_k_norm_b  = static_cast<const float*>(mptr("mtp.l0.dsa.idx.k_norm.b"));
            mtp.ffn_norm          = static_cast<const float*>(mptr("mtp.l0.ffn_norm"));
            mtp.shortcut_pre_norm = static_cast<const float*>(mptr("mtp.l0.moe.shortcut_pre_norm"));
            mtp.moe_gate          = static_cast<const uint16_t*>(mptr("mtp.l0.moe.gate"));
            mtp.moe_router_biases = static_cast<const float*>(mptr("mtp.l0.moe.router_biases"));
            mtp.moe_down_proj     = static_cast<const uint16_t*>(mptr("mtp.l0.moe.down_proj"));
            mtp.moe_latent_norm   = static_cast<const float*>(mptr("mtp.l0.moe.latent_norm"));
            mtp.moe_up_proj       = static_cast<const uint16_t*>(mptr("mtp.l0.moe.up_proj"));
            mtp.moe_shared_w1     = mptr("mtp.l0.moe.shared_w1");
            mtp.moe_shared_w2     = mptr("mtp.l0.moe.shared_w2");
            if (!mtp.norm_e || !mtp.norm_h || !mtp.norm || !mtp.linear || !mtp.attn_norm ||
                !mtp.dsa_qkv || !mtp.dsa_wo || !mtp.dsa_idx_q_norm_w || !mtp.dsa_idx_q_norm_b ||
                !mtp.dsa_idx_wq_b || !mtp.dsa_idx_wk || !mtp.dsa_idx_wproj ||
                !mtp.dsa_idx_k_norm_w || !mtp.dsa_idx_k_norm_b || !mtp.ffn_norm ||
                !mtp.shortcut_pre_norm || !mtp.moe_gate || !mtp.moe_router_biases ||
                !mtp.moe_down_proj || !mtp.moe_latent_norm || !mtp.moe_up_proj ||
                !mtp.moe_shared_w1 || !mtp.moe_shared_w2) {
                return false;
            }
            mtp_experts_off = mtp_idx.header.experts_data_offset;
            info.has_mtp = true;
            info.mtp_file_bytes = mtp_idx.header.total_file_bytes;
            mtp_moe_layer_idx = NC_NUM_MOE_LAYERS; // layer index 28 (29th MoE layer)
            std::fprintf(stderr, "[load] mtp.bin GPU %.1f MiB uploaded (%d Q8_0 SoA64) + 512 MXFP4 experts attached\n",
                         mtp_gpu_bytes / (1024.0 * 1024.0), repacked_mtp);
        }
        std::fprintf(stderr, "[load] precision: lm_head=%s idx_wq_b=%s(%d/8+mtp:%d) kv=%s moe_act=%s ffn_act=%s\n",
                     w_lm_head_is_bf16 ? "BF16" : "Q8_0",
                     trunk_idx_wqb_bf16 == NC_NUM_DSA_LAYERS ? "BF16" : (trunk_idx_wqb_bf16 > 0 ? "MIXED" : "Q8_0"),
                     trunk_idx_wqb_bf16, mtp.dsa_idx_wq_b_is_bf16 ? 1 : 0,
                     nc_dsa::dsa_kv_bf16_on() ? "BF16" : "FP16(clamped)",
                     nc_moe::moe_u8_act_on() ? "U8+F32d" : "I7+F16d",
                     nc_ffn_u8_act_on() ? "U8+F32d" : "I7+F16d");

        // Compute pack identity fingerprint for conversation cache safety
        {
            uint64_t fp = 1469598103934665603ull;
            fp = fnv1a_bytes(fp, &trunk_idx.header, sizeof(trunk_idx.header));
            if (info.has_mtp) fp = fnv1a_bytes(fp, &mtp_idx.header, sizeof(mtp_idx.header));
            struct stat st_exp{};
            if (::stat(experts_path.c_str(), &st_exp) == 0) {
                info.experts_file_bytes = static_cast<uint64_t>(st_exp.st_size);
                fp = fnv1a_bytes(fp, &info.experts_file_bytes, sizeof(info.experts_file_bytes));
            }
            if (nc_dsa::dsa_kv_bf16_on()) {
                static constexpr char kKvBf16Tag[] = "KV_BF16_V1";
                fp = fnv1a_bytes(fp, kKvBf16Tag, sizeof(kKvBf16Tag) - 1);
            }
            info.pack_fingerprint = fp;
        }

        // 6. Allocate ALL fixed GPU states, DSA caches, and activation scratch BEFORE expert cache auto-sizing!
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_states),
                               size_t(NC_NUM_GDP_LAYERS) * kGdpStateElems * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_convs),
                               size_t(NC_NUM_GDP_LAYERS) * kGdpConvElems * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_state_snaps),
                               size_t(NC_NUM_GDP_LAYERS) * kSnapT * kGdpStateElems * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_conv_snaps),
                               size_t(NC_NUM_GDP_LAYERS) * kSnapT * kGdpConvElems * sizeof(float)));

        const int n_dsa_total = info.has_mtp ? (NC_NUM_DSA_LAYERS + 1) : NC_NUM_DSA_LAYERS;
        size_t total_kv_vram = 0, total_kv_host = 0;
        for (int i = 0; i < n_dsa_total; ++i) {
            hipError_t he = dsa_caches[i].init(info.max_ctx, info.kv_resident);
            if (he != hipSuccess) {
                err = "NcDsaLayerCache::init failed: " + std::string(hipGetErrorString(he));
                return false;
            }
            total_kv_vram += dsa_caches[i].vram_bytes();
            total_kv_host += dsa_caches[i].host_bytes();
        }
        {
            hipError_t he = dsa_ws.init(max_T, info.max_ctx, 8);
            if (he != hipSuccess) {
                err = "NcDsaWorkspace::init failed: " + std::string(hipGetErrorString(he));
                return false;
            }
        }
        std::fprintf(stderr, "[kv] %d DSA caches (ctx=%d, resident=%d, kv=%s): %.1f MiB VRAM, %.1f MiB pinned host\n",
                     n_dsa_total, info.max_ctx, info.kv_resident,
                     nc_dsa::dsa_kv_bf16_on() ? "BF16" : "FP16(clamped)",
                     total_kv_vram / (1024.0 * 1024.0), total_kv_host / (1024.0 * 1024.0));

        // Activation scratch buffers
        const size_t Tsz = static_cast<size_t>(max_T);
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_embed_pinned), Tsz * NC_DIM * sizeof(uint16_t), hipHostMallocDefault));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_embed_bf16), Tsz * NC_DIM * sizeof(uint16_t)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_R), Tsz * NC_NUM_RESIDUALS * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_x_f32), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_x_q8), Tsz * (NC_DIM / 32) * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_shortcut_f32), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mixer_out), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_ffn_out), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_shared_out), Tsz * NC_DIM * sizeof(float)));

        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_qkv_raw), Tsz * NC_GDP_CONV_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_qkv_conv), Tsz * NC_GDP_CONV_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_gate), Tsz * NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_decay_beta), Tsz * 96u * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_out_f32), Tsz * NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_gdp_out_q8), Tsz * (NC_GDP_OUT_DIM / 32) * sizeof(NcQ8Act)));

        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_dsa_qkv), Tsz * 4608u * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_dsa_attn_out), Tsz * NC_DSA_Q_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_dsa_out_q8), Tsz * (NC_DSA_Q_DIM / 32) * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_idx_ln_f32), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_idx_ln_q8), Tsz * (NC_DIM / 32) * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_idx_q_raw), Tsz * 512u * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_idx_k_raw), Tsz * 128u * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_idx_w_raw), Tsz * 4u * sizeof(float)));

        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_ffn_mid), Tsz * NC_DENSE_HIDDEN * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_ffn_mid_q8), Tsz * (NC_DENSE_HIDDEN / 32) * sizeof(NcQ8Act)));

        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_router_logits), Tsz * NC_MOE_NUM_EXPERTS * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_topk_ids), Tsz * NC_MOE_TOPK * sizeof(int32_t)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_topk_weights), Tsz * NC_MOE_TOPK * sizeof(float)));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_topk_pinned), Tsz * NC_MOE_TOPK * sizeof(int32_t), hipHostMallocDefault));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_latent_in), Tsz * NC_MOE_LATENT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_latent_gpu_q8), Tsz * nc_moe::kLatentBlocks * sizeof(nc_moe::NcQ8_0Gpu)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_latent_cpu_q8), Tsz * nc_moe::kLatentBlocks * sizeof(nc_moe::NcBlockQ8_0)));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_latent_pinned), Tsz * nc_moe::kLatentBlocks * sizeof(nc_moe::NcBlockQ8_0), hipHostMallocDefault));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_latent_gpu_pinned), Tsz * nc_moe::kLatentBlocks * sizeof(nc_moe::NcQ8_0Gpu), hipHostMallocDefault));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_pair_out), Tsz * NC_MOE_TOPK * NC_MOE_LATENT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_latent_out), Tsz * NC_MOE_LATENT_DIM * sizeof(float)));

        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_h_final), Tsz * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_h_final_q8), Tsz * (NC_DIM / 32) * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_h_last), NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_h_verify), size_t(kMaxVerifyT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_logits), size_t(kMaxVerifyT) * NC_VOCAB_SIZE * sizeof(float)));

        if (info.has_mtp) {
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_embed_f32), Tsz * NC_DIM * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_cat_q8), Tsz * 2u * (NC_DIM / 32) * sizeof(NcQ8Act)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_res), Tsz * NC_DIM * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_h_out), Tsz * NC_DIM * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_h_last_q8), (NC_DIM / 32) * sizeof(NcQ8Act)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_h_mtp_cur), NC_DIM * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mtp_logits), size_t(NC_VOCAB_SIZE) * sizeof(float)));
        }

        NC_HIP_CHECK(hipMalloc(&d_argmax_scratch, nc_argmax_scratch_bytes(kMaxVerifyT)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_argmax_ids), size_t(kMaxVerifyT) * sizeof(int32_t)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_argmax_vals), size_t(kMaxVerifyT) * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_prob_block_sums), 256u * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_top1_prob), sizeof(float)));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_argmax_pinned), size_t(kMaxVerifyT) * sizeof(int32_t), hipHostMallocDefault));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_prob_pinned), size_t(kMaxVerifyT) * sizeof(float), hipHostMallocDefault));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_logits_pinned), size_t(kMaxVerifyT) * NC_VOCAB_SIZE * sizeof(float), hipHostMallocDefault));
        NC_HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&h_mtp_logits_pinned), size_t(NC_VOCAB_SIZE) * sizeof(float), hipHostMallocDefault));

        // 7. Initialize Hybrid VRAM + 18-thread Xeon AVX2 Expert Cache (~21-25 GiB HBM2 + 44.6 GiB DDR4)
        const double te0 = now_s();
        nc_moe::NcExpertCacheConfig ecfg{};
        ecfg.num_moe_layers = info.has_mtp ? (NC_NUM_MOE_LAYERS + 1) : NC_NUM_MOE_LAYERS;
        ecfg.num_experts_per_layer = NC_MOE_NUM_EXPERTS;
        ecfg.vram_budget_bytes = (opts.vram_experts_gib > 0.0)
                                     ? static_cast<size_t>(opts.vram_experts_gib * 1073741824.0)
                                     : 0ull;
        ecfg.vram_reserve_bytes = static_cast<size_t>(std::max(256, opts.vram_reserve_mib)) << 20;
        ecfg.max_tokens = max_T;
        ecfg.pool_workers = info.pool_workers;
        ecfg.mtp_layer_idx = info.has_mtp ? NC_NUM_MOE_LAYERS : -1;
        // Pin all 512 MTP experts in VRAM when budget allows (eliminates 100% of MTP CPU misses!).
        if (info.has_mtp) {
            if (opts.vram_experts_gib == 0.0 || opts.vram_experts_gib >= 6.0) {
                ecfg.mtp_initial_slots = NC_MOE_NUM_EXPERTS; // 512 (1.59 GiB)
                ecfg.pin_mtp_slots = true;
            } else if (opts.vram_experts_gib >= 3.0) {
                ecfg.mtp_initial_slots = 256;
                ecfg.pin_mtp_slots = false;
            } else {
                ecfg.mtp_initial_slots = 64;
                ecfg.pin_mtp_slots = false;
            }
        } else {
            ecfg.mtp_initial_slots = 0;
            ecfg.pin_mtp_slots = false;
        }
        ecfg.mlock_experts = opts.mlock_experts;
        ecfg.use_soa64 = true;
        ecfg.profile_path = opts.expert_profile_path;

        hipError_t ehe = expert_cache.init_from_files(
            experts_path, ecfg,
            info.has_mtp ? mtp_path : std::string(),
            info.has_mtp ? mtp_experts_off : 0ull);
        if (ehe != hipSuccess) {
            err = "NcExpertCache::init_from_files failed: " + std::string(hipGetErrorString(ehe));
            return false;
        }
        info.vram_expert_slots = expert_cache.num_slots();
        info.total_expert_slots = expert_cache.total_logical_experts();

        size_t fr = 0, tot = 0;
        NC_HIP_CHECK(hipMemGetInfo(&fr, &tot));
        info.vram_free_after_load = fr;
        info.vram_total = tot;
        std::fprintf(stderr,
                     "[experts] %d / %d slots in HBM2 (%.2f GiB, SoA64=%d) + %d-thread Xeon AVX2 DDR4 pool in %.2f s | VRAM free %.2f / %.2f GiB\n",
                     info.vram_expert_slots, info.total_expert_slots,
                     (double(info.vram_expert_slots) * NC_EXPERT_BYTES) / 1073741824.0,
                     expert_cache.is_soa64() ? 1 : 0,
                     expert_cache.pool_workers(),
                     now_s() - te0,
                     fr / 1073741824.0, tot / 1073741824.0);

        reset_states();
        return true;
    }

    void destroy() noexcept {
        expert_cache.destroy();
        for (int i = 0; i < NC_NUM_DSA_LAYERS + 1; ++i) dsa_caches[i].destroy();
        dsa_ws.destroy();

        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        auto freeh = [](auto*& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };

        freep(d_trunk_gpu); freep(d_mtp_gpu);
        freep(d_gdp_states); freep(d_gdp_convs); freep(d_gdp_state_snaps); freep(d_gdp_conv_snaps);
        freeh(h_embed_pinned); freep(d_embed_bf16);
        freep(d_R); freep(d_x_f32); freep(d_x_q8); freep(d_shortcut_f32);
        freep(d_mixer_out); freep(d_ffn_out); freep(d_shared_out);
        freep(d_gdp_qkv_raw); freep(d_gdp_qkv_conv); freep(d_gdp_gate);
        freep(d_gdp_decay_beta); freep(d_gdp_out_f32); freep(d_gdp_out_q8);
        freep(d_dsa_qkv); freep(d_dsa_attn_out); freep(d_dsa_out_q8);
        freep(d_idx_ln_f32); freep(d_idx_ln_q8); freep(d_idx_q_raw); freep(d_idx_k_raw); freep(d_idx_w_raw);
        freep(d_ffn_mid); freep(d_ffn_mid_q8);
        freep(d_router_logits); freep(d_topk_ids); freep(d_topk_weights); freeh(h_topk_pinned);
        freep(d_latent_in); freep(d_latent_gpu_q8); freep(d_latent_cpu_q8); freeh(h_latent_pinned); freeh(h_latent_gpu_pinned);
        freep(d_pair_out); freep(d_latent_out);
        freep(d_h_final); freep(d_h_final_q8); freep(d_h_last); freep(d_h_verify); freep(d_logits);
        freep(d_mtp_embed_f32); freep(d_mtp_cat_q8); freep(d_mtp_res);
        freep(d_mtp_h_out); freep(d_mtp_h_last_q8); freep(d_h_mtp_cur); freep(d_mtp_logits);
        freep(d_argmax_scratch); freep(d_argmax_ids); freep(d_argmax_vals);
        freep(d_prob_block_sums); freep(d_top1_prob); freeh(h_argmax_pinned); freeh(h_prob_pinned);
        freeh(h_logits_pinned); freeh(h_mtp_logits_pinned);

        if (trunk_embed_map && trunk_embed_map_bytes > 0) {
            (void)::munmap(const_cast<uint8_t*>(trunk_embed_map), trunk_embed_map_bytes);
            trunk_embed_map = nullptr;
            trunk_embed_map_bytes = 0;
        }
        if (trunk_fd >= 0) { ::close(trunk_fd); trunk_fd = -1; }
        h_tok_embeddings = nullptr;

        if (ev_route) { (void)hipEventDestroy(ev_route); ev_route = nullptr; }
        if (st) { (void)hipStreamDestroy(st); st = nullptr; }
    }

    static double now_s() noexcept {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static double now_us() noexcept {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void reset_states() {
        NC_HIP_CHECK(hipMemsetAsync(d_gdp_states, 0, size_t(NC_NUM_GDP_LAYERS) * kGdpStateElems * sizeof(float), st));
        NC_HIP_CHECK(hipMemsetAsync(d_gdp_convs,  0, size_t(NC_NUM_GDP_LAYERS) * kGdpConvElems  * sizeof(float), st));
        NC_HIP_CHECK(hipStreamSynchronize(st));
        for (int i = 0; i < NC_NUM_DSA_LAYERS + 1; ++i) dsa_caches[i].reset();
    }

    // Gather BF16 token embeddings on host -> H2D -> FP32 [T, num_streams, 3072]
    void gather_embeddings_to_device(const int32_t* tok_ids, int T, float* d_dst, int num_streams) {
        const int V = info.cfg.vocab_size;
        for (int t = 0; t < T; ++t) {
            int32_t tid = tok_ids[t];
            if (tid < 0 || tid >= V) tid = 0;
            std::memcpy(h_embed_pinned + size_t(t) * NC_DIM,
                        h_tok_embeddings + size_t(tid) * NC_DIM,
                        size_t(NC_DIM) * sizeof(uint16_t));
        }
        NC_HIP_CHECK(hipMemcpyAsync(d_embed_bf16, h_embed_pinned,
                                    size_t(T) * NC_DIM * sizeof(uint16_t),
                                    hipMemcpyHostToDevice, st));
        nc_bf16_staged_to_f32_streams_kernel<<<unsigned(T), 256, 0, st>>>(
            d_embed_bf16, d_dst, T, NC_DIM, num_streams);
    }

    // Helper: run DSA mixer (shared by trunk 8 '*' layers & MTP layer 0!)
    void run_dsa_mixer(const void* w_qkv,
                       const void* w_wo,
                       const float* idx_q_norm_w, const float* idx_q_norm_b,
                       const void* idx_wq_b, bool idx_wq_b_is_bf16,
                       const uint16_t* idx_wk, const uint16_t* idx_wproj,
                       const float* idx_k_norm_w, const float* idx_k_norm_b,
                       nc_dsa::NcDsaLayerCache& cache,
                       int pos0, int T,
                       NcVerifyProfile* prof) {
        const bool do_p = (prof != nullptr);
        double ts = do_p ? (NC_HIP_CHECK(hipStreamSynchronize(st)), now_us()) : 0.0;

        // 1. QKV projection (Q8_0 SoA64 [4608, 3072]) + KV cache write (BF16 or clamped FP16)
        nc_q8_soa64_linear(w_qkv, d_x_q8, d_dsa_qkv, 4608, NC_DIM, T, st);
        nc_dsa::launch_kv_write(d_dsa_qkv + NC_DSA_Q_DIM,
                                d_dsa_qkv + NC_DSA_Q_DIM + NC_DSA_KV_DIM,
                                4608, cache, pos0, T, st);
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->dsa_proj_us += (tn - ts); ts = tn; }

        // 2. Lightning Indexer: q_input_norm -> wq_b [512,3072], wk [128,3072] + weights_proj [4,3072] -> Top-2048
        nc_dsa::launch_layernorm_3072_q8(d_x_f32, idx_q_norm_w, idx_q_norm_b,
                                         d_idx_ln_f32, nullptr, T, st, info.cfg.dsa_idx_norm_eps);
        if (idx_wq_b_is_bf16) {
            nc_bf16_linear(static_cast<const uint16_t*>(idx_wq_b), d_idx_ln_f32, d_idx_q_raw, 512, NC_DIM, T, st);
        } else {
            nc_quantize_f32_to_q8(d_idx_ln_f32, d_idx_ln_q8, nullptr, int64_t(T) * NC_DIM, st);
            nc_q8_soa64_linear(idx_wq_b, d_idx_ln_q8, d_idx_q_raw, 512, NC_DIM, T, st);
        }
        nc_bf16_linear_pair(idx_wk, d_idx_k_raw, 128,
                            idx_wproj, d_idx_w_raw, 4,
                            d_x_f32, NC_DIM, T, st);
        const bool need_sparse = (pos0 + T > info.cfg.dsa_idx_topk);
        nc_dsa::launch_indexer_select(d_idx_q_raw, d_idx_k_raw, d_idx_w_raw,
                                      idx_k_norm_w, idx_k_norm_b,
                                      cache, dsa_ws, pos0, T, st,
                                      info.cfg.dsa_idx_topk, /*force_emit_ids=*/need_sparse);
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->dsa_idx_us += (tn - ts); ts = tn; }

        // 3. NoPE Sparse MQA (16:1, head_dim=256, scale=1/16)
        const int32_t* tids = need_sparse ? dsa_ws.d_topk_ids : nullptr;
        nc_dsa::launch_sparse_mqa(d_dsa_qkv, 4608, cache, dsa_ws, tids,
                                  info.cfg.dsa_idx_topk, pos0, T, d_dsa_attn_out, st,
                                  info.cfg.dsa_idx_topk);
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->dsa_attn_us += (tn - ts); ts = tn; }

        // 4. Quantize attention output [T, 4096] -> Q8Act -> wo [3072, 4096]
        nc_quantize_f32_to_q8(d_dsa_attn_out, d_dsa_out_q8, nullptr, int64_t(T) * NC_DSA_Q_DIM, st);
        nc_q8_soa64_linear(w_wo, d_dsa_out_q8, d_mixer_out, NC_DIM, NC_DSA_Q_DIM, T, st);
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->dsa_out_us += (now_us() - ts); }
    }

    // Core 40-block trunk forward (unified for both chunked Prefill and T=1..8 Decode/Verify!)
    bool run_trunk_forward(const int32_t* tok_ids,
                           int pos0,
                           int T,
                           bool save_step_snaps,
                           bool compute_all_logits,   // true for verify window (T rows), false for prefill (last row only)
                           bool compute_last_logits,
                           std::vector<std::vector<float>>* capture_block_streams, // optional oracle dump [40][3*3072]
                           NcVerifyProfile* prof,
                           std::string& err) {
        if (T <= 0 || T > max_T) {
            err = "invalid T=" + std::to_string(T);
            return false;
        }
        if (save_step_snaps && T > kSnapT) {
            err = "save_step_snaps requires T <= " + std::to_string(kSnapT);
            return false;
        }
        const bool do_p = (prof != nullptr);
        const double t_total0 = do_p ? (NC_HIP_CHECK(hipStreamSynchronize(st)), now_us()) : 0.0;
        double ts = t_total0;

        // 1. Embedding lookup -> 3-stream FP32 Wide Residual d_R[T, 3, 3072]
        gather_embeddings_to_device(tok_ids, T, d_R, NC_NUM_RESIDUALS);
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->embed_us += (tn - ts); ts = tn; }

        // 2. Initial read for Block 0 (Block 0 is M- = GDP + Dense)
        {
            NcWideWriteSpec wr{}; // read-only
            NcWideReadSpec rd1{};
            rd1.read_logit = blocks[0].attn_read_logit;
            rd1.norm_w     = blocks[0].attn_norm;
            rd1.eps        = info.cfg.norm_eps;
            rd1.out_f32    = d_x_f32;
            rd1.out_q8act  = d_x_q8;

            NcWideReadSpec rd2{};
            const NcWideReadSpec* rd2_ptr = nullptr;
            if (info.blocks[0].ffn_type == NC_FFN_MOE) {
                rd2.read_logit = blocks[0].moe_shortcut_read_logit;
                rd2.norm_w     = blocks[0].moe_shortcut_pre_norm;
                rd2.eps        = info.cfg.norm_eps;
                rd2.out_f32    = d_shortcut_f32;
                rd2_ptr        = &rd2;
            }
            nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, rd2_ptr, st);
        }
        if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->wide_res_us += (now_us() - ts); }

        // Helper to build next-block reads (or final readout after block 39)
        auto fill_next_reads = [&](int b, NcWideReadSpec& rd1, NcWideReadSpec& rd2, const NcWideReadSpec*& rd2_ptr) {
            rd2_ptr = nullptr;
            if (b + 1 < NC_NUM_BLOCKS) {
                const auto& nb = blocks[b + 1];
                const auto& nsp = info.blocks[b + 1];
                rd1.read_logit = nb.attn_read_logit;
                rd1.norm_w     = nb.attn_norm;
                rd1.eps        = info.cfg.norm_eps;
                rd1.out_f32    = d_x_f32;
                rd1.out_q8act  = d_x_q8;
                if (nsp.ffn_type == NC_FFN_MOE) {
                    rd2.read_logit = nb.moe_shortcut_read_logit;
                    rd2.norm_w     = nb.moe_shortcut_pre_norm;
                    rd2.eps        = info.cfg.norm_eps;
                    rd2.out_f32    = d_shortcut_f32;
                    rd2_ptr        = &rd2;
                }
            } else {
                // Fuse block 39 final write with wide_residual_readout + final RMSNorm (+ Q8Act if Q8 lm_head)
                rd1.read_logit = w_readout_logit;
                rd1.norm_w     = w_final_norm;
                rd1.eps        = info.cfg.norm_eps;
                rd1.out_f32    = d_h_final;
                rd1.out_q8act  = w_lm_head_is_bf16 ? nullptr : d_h_final_q8;
            }
        };

        // 3. Execute all 40 blocks!
        for (int b = 0; b < NC_NUM_BLOCKS; ++b) {
            const auto& sp = info.blocks[b];
            const auto& bw = blocks[b];
            const bool is_moe = (sp.ffn_type == NC_FFN_MOE);

            // ---- ZERO-BUBBLE SHORTCUT MOE PROLOGUE (BEFORE MIXER!) ----
            // Because shortcut_moe_pos1 == true, `d_shortcut_f32` is already ready before the mixer runs.
            // Fuse router `moe_gate [512,3072]` + `moe_down_proj [768,3072]` via `nc_bf16_linear_pair`
            // (saves 28 launches + 28 reads of d_shortcut_f32 per trunk pass!), then topk + latent Q8 +
            // tiny D2H + ev_route BEFORE enqueueing the mixer so GPU never idles!
            nc_moe::NcMoeDispatchHandle moe_h{};
            if (is_moe) {
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
                nc_bf16_linear_pair(bw.moe_gate, d_router_logits, NC_MOE_NUM_EXPERTS,
                                    bw.moe_down_proj, d_latent_in, NC_MOE_LATENT_DIM,
                                    d_shortcut_f32, NC_DIM, T, st);
                nc_moe::launch_sigmoid_bias_topk(d_router_logits, bw.moe_router_biases,
                                                 d_topk_ids, d_topk_weights, T, st, info.cfg.routed_scale);
                if (nc_moe::moe_u8_act_on()) {
                    nc_moe::launch_quantize_latent_q8(d_latent_in, d_latent_gpu_q8, nullptr, T, st, 1);
                    NC_HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk_ids,
                                                size_t(T) * NC_MOE_TOPK * sizeof(int32_t),
                                                hipMemcpyDeviceToHost, st));
                    NC_HIP_CHECK(hipMemcpyAsync(h_latent_gpu_pinned, d_latent_gpu_q8,
                                                size_t(T) * nc_moe::kLatentBlocks * sizeof(nc_moe::NcQ8_0Gpu),
                                                hipMemcpyDeviceToHost, st));
                } else {
                    nc_moe::launch_quantize_latent_q8(d_latent_in, d_latent_gpu_q8, d_latent_cpu_q8, T, st, 0);
                    NC_HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk_ids,
                                                size_t(T) * NC_MOE_TOPK * sizeof(int32_t),
                                                hipMemcpyDeviceToHost, st));
                    NC_HIP_CHECK(hipMemcpyAsync(h_latent_pinned, d_latent_cpu_q8,
                                                size_t(T) * nc_moe::kLatentBlocks * sizeof(nc_moe::NcBlockQ8_0),
                                                hipMemcpyDeviceToHost, st));
                }
                NC_HIP_CHECK(hipEventRecord(ev_route, st));
                if (do_p) { NC_HIP_CHECK(hipEventSynchronize(ev_route)); prof->moe_route_down_us += (now_us() - ts); }
            }

            // ---- MIXER (GDP or NoPE DSA) ----
            if (sp.mixer_type == NC_MIXER_GDP) {
                const int gi = sp.gdp_idx;
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
                nc_q8_soa64_linear(bw.gdp_wqkv, d_x_q8, d_gdp_qkv_raw, NC_GDP_CONV_DIM, NC_DIM, T, st);
                nc_bf16_linear_pair(bw.gdp_wo_gate, d_gdp_gate, NC_GDP_OUT_DIM,
                                    bw.gdp_w_decay_beta, d_gdp_decay_beta, 96,
                                    d_x_f32, NC_DIM, T, st);
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->gdp_proj_us += (tn - ts); ts = tn; }

                float* conv_st = d_gdp_convs + size_t(gi) * kGdpConvElems;
                float* conv_sn = save_step_snaps ? (d_gdp_conv_snaps + size_t(gi) * kSnapT * kGdpConvElems) : nullptr;
                float* qkv_conv_out = (!save_step_snaps && T > 64) ? d_gdp_qkv_conv : d_gdp_qkv_raw;
                nc_gdp_conv1d_silu(d_gdp_qkv_raw, qkv_conv_out, bw.gdp_conv1d, conv_st, conv_sn, T, NC_GDP_CONV_DIM, st, true);

                float* gdp_st = d_gdp_states + size_t(gi) * kGdpStateElems;
                float* gdp_sn = save_step_snaps ? (d_gdp_state_snaps + size_t(gi) * kSnapT * kGdpStateElems) : nullptr;
                NcGdpArgs ga = nc_gdp_make_fused_args(
                    gdp_st, gdp_sn, qkv_conv_out, d_gdp_decay_beta,
                    bw.gdp_A_log, bw.gdp_dt_bias, d_gdp_gate, bw.gdp_o_norm,
                    (T > 8) ? d_gdp_out_f32 : nullptr, d_gdp_out_q8, T, true, info.cfg.norm_eps);
                nc_gdp_forward(ga, st);
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->gdp_conv_scan_us += (tn - ts); ts = tn; }

                nc_q8_soa64_linear(bw.gdp_wo, d_gdp_out_q8, d_mixer_out, NC_DIM, NC_GDP_OUT_DIM, T, st);
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->gdp_out_us += (now_us() - ts); }
            } else {
                const int di = sp.dsa_idx;
                run_dsa_mixer(bw.dsa_qkv, bw.dsa_wo,
                              bw.dsa_idx_q_norm_w, bw.dsa_idx_q_norm_b,
                              bw.dsa_idx_wq_b, bw.dsa_idx_wq_b_is_bf16,
                              bw.dsa_idx_wk, bw.dsa_idx_wproj,
                              bw.dsa_idx_k_norm_w, bw.dsa_idx_k_norm_b,
                              dsa_caches[di], pos0, T, prof);
            }

            // ---- FFN & WIDE-RESIDUAL CONNECTIONS ----
            if (sp.ffn_type == NC_FFN_NONE) {
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
                NcWideWriteSpec wr{};
                wr.update          = d_mixer_out;
                wr.write_logit     = bw.attn_write_logit;
                wr.retention_logit = bw.attn_ret_logit;
                wr.max_forget      = info.cfg.wide_res_max_forget;

                if (capture_block_streams) {
                    nc_wide_res_write(d_R, d_R, wr.update, nullptr, wr.write_logit, wr.retention_logit, T, NC_DIM, st, wr.max_forget);
                    capture_last_streams(*capture_block_streams, b, T);
                    NcWideWriteSpec wr_ro{};
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr_ro, rd1, rd2_ptr, st);
                } else {
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, rd2_ptr, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->wide_res_us += (now_us() - ts); }
            } else if (sp.ffn_type == NC_FFN_DENSE) {
                // Fuse mixer write + FFN read + FFN norm + Q8Act
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
                {
                    NcWideWriteSpec wr{};
                    wr.update          = d_mixer_out;
                    wr.write_logit     = bw.attn_write_logit;
                    wr.retention_logit = bw.attn_ret_logit;
                    wr.max_forget      = info.cfg.wide_res_max_forget;
                    NcWideReadSpec rd1{};
                    rd1.read_logit = bw.ffn_read_logit;
                    rd1.norm_w     = bw.ffn_norm;
                    rd1.eps        = info.cfg.norm_eps;
                    rd1.out_q8act  = d_x_q8;
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, nullptr, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->wide_res_us += (tn - ts); ts = tn; }

                nc_q8_soa64_linear(bw.dense_w1, d_x_q8, d_ffn_mid, NC_DENSE_HIDDEN, NC_DIM, T, st);
                const bool ffn_u8 = nc_ffn_u8_act_on();
                nc_clamped_relu2(d_ffn_mid, nullptr, d_ffn_mid_q8, nullptr, int64_t(T) * NC_DENSE_HIDDEN, st, info.cfg.clamp_scale, ffn_u8);
                if (ffn_u8) {
                    nc_q8_soa64_linear_u8(bw.dense_w2, d_ffn_mid_q8, d_ffn_out, NC_DIM, NC_DENSE_HIDDEN, T, st);
                } else {
                    nc_q8_soa64_linear(bw.dense_w2, d_ffn_mid_q8, d_ffn_out, NC_DIM, NC_DENSE_HIDDEN, T, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->dense_ffn_us += (tn - ts); ts = tn; }

                NcWideWriteSpec wr{};
                wr.update          = d_ffn_out;
                wr.write_logit     = bw.ffn_write_logit;
                wr.retention_logit = bw.ffn_ret_logit;
                wr.max_forget      = info.cfg.wide_res_max_forget;
                if (capture_block_streams) {
                    nc_wide_res_write(d_R, d_R, wr.update, nullptr, wr.write_logit, wr.retention_logit, T, NC_DIM, st, wr.max_forget);
                    capture_last_streams(*capture_block_streams, b, T);
                    NcWideWriteSpec wr_ro{};
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr_ro, rd1, rd2_ptr, st);
                } else {
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, rd2_ptr, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->wide_res_us += (now_us() - ts); }
            } else {
                // ---- NC_FFN_MOE: TRUE GPU/CPU OVERLAP ----
                // 1. Enqueue mixer write + FFN read/norm + shared_experts on GPU FIRST (keeps GPU 100% saturated!)
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
                {
                    NcWideWriteSpec wr{};
                    wr.update          = d_mixer_out;
                    wr.write_logit     = bw.attn_write_logit;
                    wr.retention_logit = bw.attn_ret_logit;
                    wr.max_forget      = info.cfg.wide_res_max_forget;
                    NcWideReadSpec rd1{};
                    rd1.read_logit = bw.ffn_read_logit;
                    rd1.norm_w     = bw.ffn_norm;
                    rd1.eps        = info.cfg.norm_eps;
                    rd1.out_q8act  = d_x_q8;
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, nullptr, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->wide_res_us += (tn - ts); ts = tn; }

                // 2. Wake 18 Xeon threads IMMEDIATELY after WideRes (while GPU is STILL executing mixer
                //    + WideRes!) so CPU misses overlap with mixer tail + shared_experts + VRAM-hit experts!
                if (!do_p) {
                    NC_HIP_CHECK(hipEventSynchronize(ev_route));
                    if (nc_moe::moe_u8_act_on()) {
                        expert_cache.submit_layer_cpu(sp.moe_idx, T, h_topk_pinned, h_latent_gpu_pinned, moe_h);
                    } else {
                        expert_cache.submit_layer_cpu(sp.moe_idx, T, h_topk_pinned, h_latent_pinned, moe_h);
                    }
                }

                // 3. Shared expert runs on GPU concurrently with Xeon AVX2 VRAM-miss routed experts!
                const bool ffn_u8 = nc_ffn_u8_act_on();
                nc_q8_soa64_linear(bw.moe_shared_w1, d_x_q8, d_ffn_mid, NC_MOE_SHARED_HIDDEN, NC_DIM, T, st);
                nc_clamped_relu2(d_ffn_mid, nullptr, d_ffn_mid_q8, nullptr, int64_t(T) * NC_MOE_SHARED_HIDDEN, st, info.cfg.clamp_scale, ffn_u8);
                if (ffn_u8) {
                    nc_q8_soa64_linear_u8(bw.moe_shared_w2, d_ffn_mid_q8, d_shared_out, NC_DIM, NC_MOE_SHARED_HIDDEN, T, st);
                } else {
                    nc_q8_soa64_linear(bw.moe_shared_w2, d_ffn_mid_q8, d_shared_out, NC_DIM, NC_MOE_SHARED_HIDDEN, T, st);
                }

                if (do_p) {
                    NC_HIP_CHECK(hipEventSynchronize(ev_route));
                    if (nc_moe::moe_u8_act_on()) {
                        expert_cache.submit_layer_cpu(sp.moe_idx, T, h_topk_pinned, h_latent_gpu_pinned, moe_h);
                    } else {
                        expert_cache.submit_layer_cpu(sp.moe_idx, T, h_topk_pinned, h_latent_pinned, moe_h);
                    }
                }

                // 4. Launch VRAM-hit routed experts on GPU (concurrent with Xeon AVX2 misses!)
                expert_cache.launch_layer_gpu(moe_h, d_latent_gpu_q8, d_pair_out, st);

                // 5. Join Xeon AVX2 misses -> H2D scatter tiny [n_miss, 768] into d_pair_out
                expert_cache.wait_and_merge_cpu(moe_h, d_pair_out, st);
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->moe_exec_us += (tn - ts); ts = tn; }

                // 5. Weighted combine + latent RMSNorm(768) -> up_proj BF16 [3072, 768]
                nc_moe::launch_combine_rmsnorm(d_pair_out, d_topk_weights, bw.moe_latent_norm,
                                               d_latent_out, T, st, info.cfg.norm_eps);
                nc_bf16_linear(bw.moe_up_proj, d_latent_out, d_ffn_out, NC_DIM, NC_MOE_LATENT_DIM, T, st);
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); const double tn = now_us(); prof->moe_up_shared_us += (tn - ts); ts = tn; }

                // 6. Fused Wide Residual write (routed_out + shared_out) + next block reads!
                NcWideWriteSpec wr{};
                wr.update          = d_ffn_out;
                wr.extra_update    = d_shared_out;
                wr.write_logit     = bw.ffn_write_logit;
                wr.retention_logit = bw.ffn_ret_logit;
                wr.max_forget      = info.cfg.wide_res_max_forget;
                if (capture_block_streams) {
                    nc_wide_res_write(d_R, d_R, wr.update, wr.extra_update, wr.write_logit, wr.retention_logit, T, NC_DIM, st, wr.max_forget);
                    capture_last_streams(*capture_block_streams, b, T);
                    NcWideWriteSpec wr_ro{};
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr_ro, rd1, rd2_ptr, st);
                } else {
                    NcWideReadSpec rd1{}, rd2{}; const NcWideReadSpec* rd2_ptr = nullptr;
                    fill_next_reads(b, rd1, rd2, rd2_ptr);
                    nc_wide_res_write_read_rmsnorm<false, false>(d_R, T, wr, rd1, rd2_ptr, st);
                }
                if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->wide_res_us += (now_us() - ts); }
            }
        }

        // 4. LM Head logits (output.weight BF16 OR Q8_0 SoA64 [262144, 3072] -> FP32)
        if (compute_all_logits || compute_last_logits) {
            if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); ts = now_us(); }
            if (w_lm_head_is_bf16) {
                const auto* w_bf16 = static_cast<const uint16_t*>(w_lm_head);
                if (compute_all_logits) {
                    nc_lm_head_bf16(w_bf16, d_h_final, d_logits, T, NC_VOCAB_SIZE, NC_DIM, st);
                } else {
                    const float* last_f32 = d_h_final + size_t(T - 1) * NC_DIM;
                    nc_lm_head_bf16(w_bf16, last_f32, d_logits, 1, NC_VOCAB_SIZE, NC_DIM, st);
                }
            } else {
                if (compute_all_logits) {
                    nc_lm_head_q8_soa64(w_lm_head, d_h_final_q8, d_logits, T, NC_VOCAB_SIZE, NC_DIM, st);
                } else {
                    const NcQ8Act* last_q8 = d_h_final_q8 + size_t(T - 1) * (NC_DIM / 32);
                    nc_lm_head_q8_soa64(w_lm_head, last_q8, d_logits, 1, NC_VOCAB_SIZE, NC_DIM, st);
                }
            }
            if (do_p) { NC_HIP_CHECK(hipStreamSynchronize(st)); prof->lm_head_us += (now_us() - ts); }
        }

        if (do_p) {
            NC_HIP_CHECK(hipStreamSynchronize(st));
            prof->total_us += (now_us() - t_total0);
            prof->calls += 1;
            prof->tokens += T;
        }
        return true;
    }

    void capture_last_streams(std::vector<std::vector<float>>& out, int b, int T) {
        constexpr size_t kElems = size_t(NC_NUM_RESIDUALS) * NC_DIM;
        if (out.size() < NC_NUM_BLOCKS) out.resize(NC_NUM_BLOCKS);
        out[static_cast<size_t>(b)].resize(kElems);
        NC_HIP_CHECK(hipMemcpyAsync(out[static_cast<size_t>(b)].data(),
                                    d_R + size_t(T - 1) * kElems,
                                    kElems * sizeof(float),
                                    hipMemcpyDeviceToHost, st));
        NC_HIP_CHECK(hipStreamSynchronize(st));
    }

    // Core MTP layer forward (`mtp_layers.0`, single stream, DSA + Shortcut Latent MoE)
    bool run_mtp_forward(int pos0,
                         int count,
                         const int32_t* next_tok_ids,
                         const float* d_h_in, // [count, 3072] FP32
                         bool compute_last_logits,
                         NcVerifyProfile* prof,
                         std::string& err) {
        if (!info.has_mtp) {
            err = "MTP weights not loaded";
            return false;
        }
        if (count <= 0 || count > max_T) {
            err = "invalid MTP count=" + std::to_string(count);
            return false;
        }
        const bool do_p = (prof != nullptr);
        const double tm0 = do_p ? (NC_HIP_CHECK(hipStreamSynchronize(st)), now_us()) : 0.0;

        // 1. Gather next_tok_ids embeddings -> d_mtp_embed_f32 [count, 3072]
        gather_embeddings_to_device(next_tok_ids, count, d_mtp_embed_f32, 1);

        // 2. Fused Megatron norm_e(embed) || norm_h(h_in) -> Q8Act [count, 192] -> mtp.linear [3072, 6144] -> d_mtp_res
        nc_mtp_norm_concat_q8_kernel<<<unsigned(count), 256, 0, st>>>(
            d_mtp_embed_f32, d_h_in, mtp.norm_e, mtp.norm_h, d_mtp_cat_q8, info.cfg.norm_eps, count);
        nc_q8_soa64_linear(mtp.linear, d_mtp_cat_q8, d_mtp_res, NC_DIM, 2 * NC_DIM, count, st);

        // 3. Pre-attention norms: input_layernorm -> d_x_f32 + d_x_q8; shortcut_pre_norm -> d_shortcut_f32
        nc_rmsnorm(d_mtp_res, mtp.attn_norm, false, d_x_f32, d_x_q8, nullptr, count, NC_DIM, info.cfg.norm_eps, st);
        nc_rmsnorm(d_mtp_res, mtp.shortcut_pre_norm, false, d_shortcut_f32, nullptr, nullptr, count, NC_DIM, info.cfg.norm_eps, st);

        // 4. Zero-bubble Shortcut MoE prologue (BEFORE DSA mixer, fused gate + down_proj!)
        nc_bf16_linear_pair(mtp.moe_gate, d_router_logits, NC_MOE_NUM_EXPERTS,
                            mtp.moe_down_proj, d_latent_in, NC_MOE_LATENT_DIM,
                            d_shortcut_f32, NC_DIM, count, st);
        nc_moe::launch_sigmoid_bias_topk(d_router_logits, mtp.moe_router_biases,
                                         d_topk_ids, d_topk_weights, count, st, info.cfg.routed_scale);
        if (nc_moe::moe_u8_act_on()) {
            nc_moe::launch_quantize_latent_q8(d_latent_in, d_latent_gpu_q8, nullptr, count, st, 1);
            NC_HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk_ids,
                                        size_t(count) * NC_MOE_TOPK * sizeof(int32_t),
                                        hipMemcpyDeviceToHost, st));
            NC_HIP_CHECK(hipMemcpyAsync(h_latent_gpu_pinned, d_latent_gpu_q8,
                                        size_t(count) * nc_moe::kLatentBlocks * sizeof(nc_moe::NcQ8_0Gpu),
                                        hipMemcpyDeviceToHost, st));
        } else {
            nc_moe::launch_quantize_latent_q8(d_latent_in, d_latent_gpu_q8, d_latent_cpu_q8, count, st, 0);
            NC_HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk_ids,
                                        size_t(count) * NC_MOE_TOPK * sizeof(int32_t),
                                        hipMemcpyDeviceToHost, st));
            NC_HIP_CHECK(hipMemcpyAsync(h_latent_pinned, d_latent_cpu_q8,
                                        size_t(count) * nc_moe::kLatentBlocks * sizeof(nc_moe::NcBlockQ8_0),
                                        hipMemcpyDeviceToHost, st));
        }
        NC_HIP_CHECK(hipEventRecord(ev_route, st));

        // 5. MTP DSA Sparse MQA (9th cache: dsa_caches[NC_NUM_DSA_LAYERS])
        run_dsa_mixer(mtp.dsa_qkv, mtp.dsa_wo,
                      mtp.dsa_idx_q_norm_w, mtp.dsa_idx_q_norm_b,
                      mtp.dsa_idx_wq_b, mtp.dsa_idx_wq_b_is_bf16,
                      mtp.dsa_idx_wk, mtp.dsa_idx_wproj,
                      mtp.dsa_idx_k_norm_w, mtp.dsa_idx_k_norm_b,
                      dsa_caches[NC_NUM_DSA_LAYERS], pos0, count, nullptr);
        dsa_caches[NC_NUM_DSA_LAYERS].kv_len = pos0 + count;

        // 6. Residual add + ffn_norm -> Q8Act; wake CPU misses early before shared_experts!
        nc_res_add_rmsnorm_3072_kernel<false><<<unsigned(count), 256, 0, st>>>(
            d_mtp_res, d_mixer_out, nullptr, mtp.ffn_norm, nullptr, d_x_q8, info.cfg.norm_eps, count);
        NC_HIP_CHECK(hipEventSynchronize(ev_route));
        nc_moe::NcMoeDispatchHandle moe_h{};
        if (nc_moe::moe_u8_act_on()) {
            expert_cache.submit_layer_cpu(mtp_moe_layer_idx, count, h_topk_pinned, h_latent_gpu_pinned, moe_h);
        } else {
            expert_cache.submit_layer_cpu(mtp_moe_layer_idx, count, h_topk_pinned, h_latent_pinned, moe_h);
        }

        const bool ffn_u8 = nc_ffn_u8_act_on();
        nc_q8_soa64_linear(mtp.moe_shared_w1, d_x_q8, d_ffn_mid, NC_MOE_SHARED_HIDDEN, NC_DIM, count, st);
        nc_clamped_relu2(d_ffn_mid, nullptr, d_ffn_mid_q8, nullptr, int64_t(count) * NC_MOE_SHARED_HIDDEN, st, info.cfg.clamp_scale, ffn_u8);
        if (ffn_u8) {
            nc_q8_soa64_linear_u8(mtp.moe_shared_w2, d_ffn_mid_q8, d_shared_out, NC_DIM, NC_MOE_SHARED_HIDDEN, count, st);
        } else {
            nc_q8_soa64_linear(mtp.moe_shared_w2, d_ffn_mid_q8, d_shared_out, NC_DIM, NC_MOE_SHARED_HIDDEN, count, st);
        }

        // 7. Launch VRAM-hit MTP routed experts + merge any CPU misses
        expert_cache.launch_layer_gpu(moe_h, d_latent_gpu_q8, d_pair_out, st);
        expert_cache.wait_and_merge_cpu(moe_h, d_pair_out, st);

        nc_moe::launch_combine_rmsnorm(d_pair_out, d_topk_weights, mtp.moe_latent_norm,
                                       d_latent_out, count, st, info.cfg.norm_eps);
        nc_bf16_linear(mtp.moe_up_proj, d_latent_out, d_ffn_out, NC_DIM, NC_MOE_LATENT_DIM, count, st);

        // 8. Final MTP residual add (routed + shared) + mtp.norm -> d_mtp_h_out
        nc_res_add_rmsnorm_3072_kernel<true><<<unsigned(count), 256, 0, st>>>(
            d_mtp_res, d_ffn_out, d_shared_out, mtp.norm, d_mtp_h_out, nullptr, info.cfg.norm_eps, count);

        // Save last row into d_h_mtp_cur [3072]
        NC_HIP_CHECK(hipMemcpyAsync(d_h_mtp_cur,
                                    d_mtp_h_out + size_t(count - 1) * NC_DIM,
                                    size_t(NC_DIM) * sizeof(float),
                                    hipMemcpyDeviceToDevice, st));

        // 9. Shared output.weight lm_head on LAST row only (skipped during prompt prefill!)
        if (compute_last_logits) {
            if (w_lm_head_is_bf16) {
                nc_lm_head_bf16(static_cast<const uint16_t*>(w_lm_head), d_h_mtp_cur, d_mtp_logits,
                                1, NC_VOCAB_SIZE, NC_DIM, st);
            } else {
                nc_quantize_f32_to_q8(d_h_mtp_cur, d_mtp_h_last_q8, nullptr, NC_DIM, st);
                nc_lm_head_q8_soa64(w_lm_head, d_mtp_h_last_q8, d_mtp_logits, 1, NC_VOCAB_SIZE, NC_DIM, st);
            }
        }

        if (do_p) {
            NC_HIP_CHECK(hipStreamSynchronize(st));
            prof->mtp_us += (now_us() - tm0);
        }
        return true;
    }

    // Export / Import DSA KV+Indexer cache range [start_pos, start_pos + count) across all active DSA layers
    size_t dsa_layer_row_bytes() const noexcept {
        return size_t(nc_dsa::kMqaHeadDim) * sizeof(__half) * 2u +
               size_t(nc_dsa::kIdxHeadDim) * sizeof(int8_t) +
               sizeof(float); // 512 + 512 + 128 + 4 = 1,156 B
    }

    int active_dsa_layers() const noexcept {
        return info.has_mtp ? (NC_NUM_DSA_LAYERS + 1) : NC_NUM_DSA_LAYERS;
    }

    bool copy_dsa_range(int start_pos, int count, void* host_buf, size_t bytes, bool to_host, std::string& err) {
        const int n_layers = active_dsa_layers();
        const size_t need = size_t(count) * size_t(n_layers) * dsa_layer_row_bytes();
        if (bytes < need) {
            err = "DSA KV buffer too small";
            return false;
        }
        NC_HIP_CHECK(hipStreamSynchronize(st));
        auto* cur = static_cast<uint8_t*>(host_buf);

        auto copy_slab = [&](void* dev_vram, void* host_pin, int vram_cap_tok, size_t elem_bytes) {
            const int end_pos = start_pos + count;
            if (start_pos < vram_cap_tok) {
                const int n_v = std::min(end_pos, vram_cap_tok) - start_pos;
                const size_t off_b = size_t(start_pos) * elem_bytes;
                const size_t len_b = size_t(n_v) * elem_bytes;
                if (to_host) {
                    NC_HIP_CHECK(hipMemcpy(cur, static_cast<uint8_t*>(dev_vram) + off_b, len_b, hipMemcpyDeviceToHost));
                } else {
                    NC_HIP_CHECK(hipMemcpy(static_cast<uint8_t*>(dev_vram) + off_b, cur, len_b, hipMemcpyHostToDevice));
                }
                cur += len_b;
            }
            if (end_pos > vram_cap_tok) {
                const int hs = std::max(start_pos, vram_cap_tok) - vram_cap_tok;
                const int n_h = end_pos - std::max(start_pos, vram_cap_tok);
                const size_t off_b = size_t(hs) * elem_bytes;
                const size_t len_b = size_t(n_h) * elem_bytes;
                if (to_host) {
                    std::memcpy(cur, static_cast<uint8_t*>(host_pin) + off_b, len_b);
                } else {
                    std::memcpy(static_cast<uint8_t*>(host_pin) + off_b, cur, len_b);
                }
                cur += len_b;
            }
        };

        for (int l = 0; l < n_layers; ++l) {
            auto& c = dsa_caches[l];
            const int vcap = c.vram_pages * nc_dsa::kPageSize;
            copy_slab(c.d_k_vram,     c.h_k_pinned,     vcap, size_t(nc_dsa::kMqaHeadDim) * sizeof(__half));
            copy_slab(c.d_v_vram,     c.h_v_pinned,     vcap, size_t(nc_dsa::kMqaHeadDim) * sizeof(__half));
            copy_slab(c.d_idx_k_vram, c.h_idx_k_pinned, vcap, size_t(nc_dsa::kIdxHeadDim) * sizeof(int8_t));
            copy_slab(c.d_idx_s_vram, c.h_idx_s_pinned, vcap, sizeof(float));
        }
        return true;
    }
};

// ============================================================================
// NcRunner Public Method Forwarding
// ============================================================================

NcRunner::NcRunner() : impl_(std::make_unique<Impl>()) {}
NcRunner::~NcRunner() = default;

bool NcRunner::init(const NcRunnerOpts& opts, std::string& err) {
    return impl_->init(opts, err);
}

const NcModelInfo& NcRunner::info() const noexcept {
    return impl_->info;
}

void NcRunner::reset_states() {
    impl_->reset_states();
}

bool NcRunner::prefill_chunk(const int32_t* tok_ids,
                             int pos0,
                             int T,
                             bool compute_last_logits,
                             const int32_t* mtp_next_ids,
                             int mtp_count,
                             std::string& err) {
    NcVerifyProfile* prof = impl_->opts.profile_stages ? &impl_->prof_prefill : nullptr;
    if (!impl_->run_trunk_forward(tok_ids, pos0, T,
                                  /*save_step_snaps=*/false,
                                  /*compute_all_logits=*/false,
                                  compute_last_logits,
                                  nullptr, prof, err)) {
        return false;
    }
    // Save h_target[T - 1] into d_h_last for MTP & turn-boundary prefix cache!
    NC_HIP_CHECK(hipMemcpyAsync(impl_->d_h_last,
                                impl_->d_h_final + size_t(T - 1) * NC_DIM,
                                size_t(NC_DIM) * sizeof(float),
                                hipMemcpyDeviceToDevice, impl_->st));

    // Populate MTP KV cache for positions [pos0, pos0 + mtp_count) using true trunk hidden states!
    if (impl_->info.has_mtp && mtp_next_ids != nullptr && mtp_count > 0) {
        if (!impl_->run_mtp_forward(pos0, mtp_count, mtp_next_ids, impl_->d_h_final,
                                    /*compute_last_logits=*/false, prof, err)) {
            return false;
        }
    }
    // Promote prompt-hot experts into HBM2 across all layers right after prefill chunk!
    static const int promote_override = [] {
        const char* v = std::getenv("STRATA_NC_PROMOTE_PER_STEP");
        return (v && v[0]) ? std::atoi(v) : -1;
    }();
    if (promote_override != 0 && impl_->expert_cache.num_slots() > 0) {
        const int prefill_budget = (promote_override > 0) ? (promote_override * 4) : (T >= 64 ? 64 : 24);
        impl_->expert_cache.step_promote(impl_->st, prefill_budget);
    }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    return true;
}

bool NcRunner::forward_verify_window(const int32_t* tok_ids,
                                     int pos0,
                                     int T,
                                     bool save_step_snaps,
                                     std::string& err) {
    NcVerifyProfile* prof = impl_->opts.profile_stages ? &impl_->prof_verify : nullptr;
    if (!impl_->run_trunk_forward(tok_ids, pos0, T,
                                  save_step_snaps,
                                  /*compute_all_logits=*/true,
                                  /*compute_last_logits=*/false,
                                  nullptr, prof, err)) {
        return false;
    }
    // Preserve post-norm hidden states [0..T-1] for MTP catch-up on next round!
    NC_HIP_CHECK(hipMemcpyAsync(impl_->d_h_verify, impl_->d_h_final,
                                size_t(T) * NC_DIM * sizeof(float),
                                hipMemcpyDeviceToDevice, impl_->st));
    // Adaptive EMA frequency slot promotion: warm up aggressively when hit rate < 85%,
    // then settle to 4/round (set STRATA_NC_PROMOTE_PER_STEP=0 to freeze slots for parity tests).
    static const int promote_override = [] {
        const char* v = std::getenv("STRATA_NC_PROMOTE_PER_STEP");
        return (v && v[0]) ? std::atoi(v) : -1;
    }();
    if (promote_override != 0 && impl_->expert_cache.num_slots() > 0) {
        int budget = promote_override;
        if (budget < 0) {
            const double hr = impl_->expert_cache.hit_rate();
            budget = (hr < 0.85) ? 4 : 2;
        }
        impl_->expert_cache.step_promote(impl_->st, budget);
    }
    return true;
}

bool NcRunner::rollback_trunk_to_step(int pos0, int accepted_step, int T, std::string& err) {
    if (accepted_step < 0 || accepted_step >= T || T > Impl::kSnapT) {
        err = "invalid rollback_trunk_to_step args";
        return false;
    }
    const bool do_p = impl_->opts.profile_stages;
    const double tr0 = do_p ? (NC_HIP_CHECK(hipStreamSynchronize(impl_->st)), Impl::now_us()) : 0.0;

    // 1. Roll back ALL 32 GDP recurrent states + conv states in ONE single kernel launch (~30 us)!
    nc_gdp_rollback_all_layers(impl_->d_gdp_states, impl_->d_gdp_state_snaps,
                               impl_->d_gdp_convs, impl_->d_gdp_conv_snaps,
                               NC_NUM_GDP_LAYERS, Impl::kSnapT, accepted_step,
                               impl_->st, NC_GDP_CONV_DIM);

    // 2. O(1) cursor rewind across all 8 trunk DSA KV/Indexer caches!
    const int new_kv_len = pos0 + accepted_step + 1;
    for (int i = 0; i < NC_NUM_DSA_LAYERS; ++i) {
        impl_->dsa_caches[i].truncate(new_kv_len);
    }

    if (do_p) {
        NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
        impl_->prof_verify.rollback_us += (Impl::now_us() - tr0);
    }
    return true;
}

bool NcRunner::mtp_forward_batch(int pos0,
                                 int count,
                                 const int32_t* next_tok_ids,
                                 const void* d_h_target_src,
                                 int h_row_offset,
                                 std::string& err) {
    const float* h_ptr = static_cast<const float*>(d_h_target_src) + size_t(h_row_offset) * NC_DIM;
    NcVerifyProfile* prof = impl_->opts.profile_stages ? &impl_->prof_verify : nullptr;
    return impl_->run_mtp_forward(pos0, count, next_tok_ids, h_ptr,
                                  /*compute_last_logits=*/true, prof, err);
}

bool NcRunner::mtp_forward_draft_step(int pos, int32_t draft_tok_id, std::string& err) {
    NcVerifyProfile* prof = impl_->opts.profile_stages ? &impl_->prof_verify : nullptr;
    return impl_->run_mtp_forward(pos, 1, &draft_tok_id, impl_->d_h_mtp_cur,
                                  /*compute_last_logits=*/true, prof, err);
}

bool NcRunner::catchup_mtp_single(int pos, int32_t next_tok_id, std::string& err) {
    if (!impl_->info.has_mtp) return true;
    NcVerifyProfile* prof = impl_->opts.profile_stages ? &impl_->prof_prefill : nullptr;
    if (!impl_->run_mtp_forward(pos, 1, &next_tok_id, impl_->d_h_last,
                                /*compute_last_logits=*/false, prof, err)) {
        return false;
    }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    return true;
}

void NcRunner::set_mtp_kv_len(int mtp_len) {
    if (impl_->info.has_mtp) {
        impl_->dsa_caches[NC_NUM_DSA_LAYERS].kv_len = std::max(0, mtp_len);
    }
}

void NcRunner::save_verify_row_as_last_hidden(int row) {
    if (row < 0 || row >= Impl::kMaxVerifyT) row = 0;
    NC_HIP_CHECK(hipMemcpyAsync(impl_->d_h_last,
                                impl_->d_h_verify + size_t(row) * NC_DIM,
                                size_t(NC_DIM) * sizeof(float),
                                hipMemcpyDeviceToDevice, impl_->st));
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
}

const void* NcRunner::trunk_verify_hidden_device() const noexcept {
    return impl_->d_h_verify;
}

const void* NcRunner::trunk_last_hidden_device() const noexcept {
    return impl_->d_h_last;
}

void NcRunner::argmax_trunk_rows(int T, int32_t* h_out_ids, float* h_out_probs_opt) {
    nc_argmax_f32_batch(impl_->d_logits, T, NC_VOCAB_SIZE,
                        impl_->d_argmax_ids, impl_->d_argmax_vals,
                        impl_->d_argmax_scratch, impl_->st);
    NC_HIP_CHECK(hipMemcpyAsync(impl_->h_argmax_pinned, impl_->d_argmax_ids,
                                size_t(T) * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->st));
    if (h_out_probs_opt) {
        for (int r = 0; r < T; ++r) {
            nc_top1_prob_stage1_kernel<<<256u, 256, 0, impl_->st>>>(
                impl_->d_logits + size_t(r) * NC_VOCAB_SIZE, NC_VOCAB_SIZE,
                impl_->d_argmax_vals + r, impl_->d_prob_block_sums);
            nc_top1_prob_stage2_kernel<<<1u, 256, 0, impl_->st>>>(
                impl_->d_prob_block_sums, impl_->d_top1_prob);
            NC_HIP_CHECK(hipMemcpyAsync(impl_->h_prob_pinned + r, impl_->d_top1_prob,
                                        sizeof(float), hipMemcpyDeviceToHost, impl_->st));
        }
    }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    std::memcpy(h_out_ids, impl_->h_argmax_pinned, size_t(T) * sizeof(int32_t));
    if (h_out_probs_opt) {
        std::memcpy(h_out_probs_opt, impl_->h_prob_pinned, size_t(T) * sizeof(float));
    }
}

void NcRunner::argmax_mtp_row(int32_t* h_out_id, float* h_out_prob) {
    nc_argmax_f32_batch(impl_->d_mtp_logits, 1, NC_VOCAB_SIZE,
                        impl_->d_argmax_ids, impl_->d_argmax_vals,
                        impl_->d_argmax_scratch, impl_->st);
    NC_HIP_CHECK(hipMemcpyAsync(impl_->h_argmax_pinned, impl_->d_argmax_ids, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->st));
    if (h_out_prob) {
        nc_top1_prob_stage1_kernel<<<256u, 256, 0, impl_->st>>>(
            impl_->d_mtp_logits, NC_VOCAB_SIZE, impl_->d_argmax_vals, impl_->d_prob_block_sums);
        nc_top1_prob_stage2_kernel<<<1u, 256, 0, impl_->st>>>(
            impl_->d_prob_block_sums, impl_->d_top1_prob);
        NC_HIP_CHECK(hipMemcpyAsync(impl_->h_prob_pinned, impl_->d_top1_prob, sizeof(float), hipMemcpyDeviceToHost, impl_->st));
    }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    *h_out_id = impl_->h_argmax_pinned[0];
    if (h_out_prob) *h_out_prob = impl_->h_prob_pinned[0];
}

void NcRunner::copy_trunk_logits_d2h(int T, float* h_dst) {
    const float* pinned = fetch_trunk_logits_pinned(T);
    std::memcpy(h_dst, pinned, size_t(T) * NC_VOCAB_SIZE * sizeof(float));
}

void NcRunner::copy_mtp_logits_d2h(float* h_dst) {
    const float* pinned = fetch_mtp_logits_pinned();
    std::memcpy(h_dst, pinned, size_t(NC_VOCAB_SIZE) * sizeof(float));
}

float* NcRunner::fetch_trunk_logits_pinned(int T) {
    NC_HIP_CHECK(hipMemcpyAsync(impl_->h_logits_pinned, impl_->d_logits,
                                size_t(T) * NC_VOCAB_SIZE * sizeof(float),
                                hipMemcpyDeviceToHost, impl_->st));
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    return impl_->h_logits_pinned;
}

float* NcRunner::fetch_mtp_logits_pinned() {
    NC_HIP_CHECK(hipMemcpyAsync(impl_->h_mtp_logits_pinned, impl_->d_mtp_logits,
                                size_t(NC_VOCAB_SIZE) * sizeof(float),
                                hipMemcpyDeviceToHost, impl_->st));
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    return impl_->h_mtp_logits_pinned;
}

// ---- Turn-Boundary Prefix State Cache Export / Import ----
size_t NcRunner::gdp_state_bytes() const noexcept {
    return size_t(NC_NUM_GDP_LAYERS) * (Impl::kGdpStateElems + Impl::kGdpConvElems) * sizeof(float)
         + size_t(NC_DIM) * sizeof(float); // + 12 KiB d_h_last
}

size_t NcRunner::dsa_kv_row_bytes() const noexcept {
    return size_t(impl_->active_dsa_layers()) * impl_->dsa_layer_row_bytes();
}

bool NcRunner::export_gdp_state(void* h_dst, size_t bytes, std::string& err) const {
    if (bytes < gdp_state_bytes()) { err = "gdp export buffer too small"; return false; }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    auto* p = static_cast<uint8_t*>(h_dst);
    const size_t sb = size_t(NC_NUM_GDP_LAYERS) * Impl::kGdpStateElems * sizeof(float);
    const size_t cb = size_t(NC_NUM_GDP_LAYERS) * Impl::kGdpConvElems  * sizeof(float);
    const size_t hb = size_t(NC_DIM) * sizeof(float);
    NC_HIP_CHECK(hipMemcpy(p,           impl_->d_gdp_states, sb, hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(p + sb,      impl_->d_gdp_convs,  cb, hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(p + sb + cb, impl_->d_h_last,     hb, hipMemcpyDeviceToHost));
    return true;
}

bool NcRunner::import_gdp_state(const void* h_src, size_t bytes, std::string& err) {
    if (bytes < gdp_state_bytes()) { err = "gdp import buffer too small"; return false; }
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
    const auto* p = static_cast<const uint8_t*>(h_src);
    const size_t sb = size_t(NC_NUM_GDP_LAYERS) * Impl::kGdpStateElems * sizeof(float);
    const size_t cb = size_t(NC_NUM_GDP_LAYERS) * Impl::kGdpConvElems  * sizeof(float);
    const size_t hb = size_t(NC_DIM) * sizeof(float);
    NC_HIP_CHECK(hipMemcpy(impl_->d_gdp_states, p,           sb, hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(impl_->d_gdp_convs,  p + sb,      cb, hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(impl_->d_h_last,     p + sb + cb, hb, hipMemcpyHostToDevice));
    return true;
}

bool NcRunner::export_dsa_kv_range(int start_pos, int count, void* h_dst, size_t bytes, std::string& err) const {
    return impl_->copy_dsa_range(start_pos, count, h_dst, bytes, /*to_host=*/true, err);
}

bool NcRunner::import_dsa_kv_range(int start_pos, int count, const void* h_src, size_t bytes, std::string& err) {
    return impl_->copy_dsa_range(start_pos, count, const_cast<void*>(h_src), bytes, /*to_host=*/false, err);
}

void NcRunner::set_kv_cursors(int trunk_pos, int mtp_pos) {
    for (int i = 0; i < NC_NUM_DSA_LAYERS; ++i) impl_->dsa_caches[i].kv_len = std::max(0, trunk_pos);
    if (impl_->info.has_mtp) impl_->dsa_caches[NC_NUM_DSA_LAYERS].kv_len = std::max(0, mtp_pos);
}

// ---- Oracle Parity Trace (--verify-oracle real_golden.bin) ----
bool NcRunner::run_oracle_trace(const int32_t* tok_ids,
                                int T,
                                const int32_t* forced_mtp_toks,
                                std::vector<float>& out_final_h,
                                std::vector<float>& out_trunk_logits,
                                std::vector<std::vector<float>>& out_block_streams,
                                std::vector<std::vector<float>>& out_mtp_hidden,
                                std::vector<std::vector<float>>& out_mtp_logits,
                                std::vector<int32_t>& out_mtp_top1,
                                std::string& err) {
    reset_states();
    out_block_streams.clear();
    if (!impl_->run_trunk_forward(tok_ids, 0, T,
                                  /*save_step_snaps=*/false,
                                  /*compute_all_logits=*/false,
                                  /*compute_last_logits=*/true,
                                  &out_block_streams, nullptr, err)) {
        return false;
    }

    out_final_h.resize(size_t(T) * NC_DIM);
    out_trunk_logits.resize(NC_VOCAB_SIZE);
    NC_HIP_CHECK(hipMemcpyAsync(out_final_h.data(), impl_->d_h_final,
                                out_final_h.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->st));
    NC_HIP_CHECK(hipMemcpyAsync(out_trunk_logits.data(), impl_->d_logits,
                                size_t(NC_VOCAB_SIZE) * sizeof(float), hipMemcpyDeviceToHost, impl_->st));
    NC_HIP_CHECK(hipStreamSynchronize(impl_->st));

    const int32_t trunk_top1 = static_cast<int32_t>(
        std::max_element(out_trunk_logits.begin(), out_trunk_logits.end()) - out_trunk_logits.begin());

    out_mtp_hidden.clear();
    out_mtp_logits.clear();
    out_mtp_top1.clear();
    if (impl_->info.has_mtp) {
        // 1. Prefill MTP KV positions 0..(T-2) using (tok_ids[1..T-1], d_h_final[0..T-2])
        if (T > 1) {
            if (!impl_->run_mtp_forward(0, T - 1, tok_ids + 1, impl_->d_h_final,
                                        /*compute_last_logits=*/false, nullptr, err)) {
                return false;
            }
        }
        // Save d_h_final[T-1] into d_h_last
        NC_HIP_CHECK(hipMemcpyAsync(impl_->d_h_last,
                                    impl_->d_h_final + size_t(T - 1) * NC_DIM,
                                    size_t(NC_DIM) * sizeof(float), hipMemcpyDeviceToDevice, impl_->st));

        // 2. Run 3 sequential autoregressive MTP steps
        out_mtp_hidden.resize(3);
        out_mtp_logits.resize(3);
        out_mtp_top1.resize(3);

        int32_t cur_tok = forced_mtp_toks ? forced_mtp_toks[0] : trunk_top1;
        for (int s = 0; s < 3; ++s) {
            const float* h_in = (s == 0) ? impl_->d_h_last : impl_->d_h_mtp_cur;
            if (!impl_->run_mtp_forward((T - 1) + s, 1, &cur_tok, h_in,
                                        /*compute_last_logits=*/true, nullptr, err)) {
                return false;
            }
            out_mtp_hidden[static_cast<size_t>(s)].resize(NC_DIM);
            out_mtp_logits[static_cast<size_t>(s)].resize(NC_VOCAB_SIZE);
            NC_HIP_CHECK(hipMemcpyAsync(out_mtp_hidden[static_cast<size_t>(s)].data(),
                                        impl_->d_h_mtp_cur, size_t(NC_DIM) * sizeof(float),
                                        hipMemcpyDeviceToHost, impl_->st));
            NC_HIP_CHECK(hipMemcpyAsync(out_mtp_logits[static_cast<size_t>(s)].data(),
                                        impl_->d_mtp_logits, size_t(NC_VOCAB_SIZE) * sizeof(float),
                                        hipMemcpyDeviceToHost, impl_->st));
            NC_HIP_CHECK(hipStreamSynchronize(impl_->st));
            const auto& lg = out_mtp_logits[static_cast<size_t>(s)];
            const int32_t top1 = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
            out_mtp_top1[static_cast<size_t>(s)] = top1;
            cur_tok = (forced_mtp_toks && s + 1 < 3) ? forced_mtp_toks[s + 1] : top1;
        }
    }
    return true;
}

// ---- Stats & Profiling ----
NcCacheStats NcRunner::cache_stats() const noexcept {
    NcCacheStats s{};
    s.vram_hits = impl_->expert_cache.total_hits();
    s.vram_lookups = impl_->expert_cache.total_lookups();
    s.cpu_experts = (s.vram_lookups >= s.vram_hits) ? (s.vram_lookups - s.vram_hits) : 0;
    s.promotions = impl_->expert_cache.total_promotions();
    return s;
}

void NcRunner::reset_cache_stats() noexcept {
    impl_->expert_cache.reset_stats();
}

const NcVerifyProfile& NcRunner::verify_profile() const noexcept {
    return impl_->prof_verify;
}

const NcVerifyProfile& NcRunner::prefill_profile() const noexcept {
    return impl_->prof_prefill;
}

void NcRunner::reset_profiles() noexcept {
    impl_->prof_verify.reset();
    impl_->prof_prefill.reset();
}

void NcRunner::save_expert_profile_if_configured() const {
    if (!impl_->opts.expert_profile_path.empty()) {
        if (impl_->expert_cache.save_profile(impl_->opts.expert_profile_path)) {
            std::fprintf(stderr, "[experts] saved hotness profile to %s\n",
                         impl_->opts.expert_profile_path.c_str());
        }
    }
}

} // namespace nc
