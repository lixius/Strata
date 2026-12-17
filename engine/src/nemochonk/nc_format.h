// nc_format.h - Binary pack layout, model config, 40-block spec, and golden-vector
// reader for standalone MI50 (gfx906) NemoChonk-Nano-95B-A7B-Preview engine.
//
// Shared contract across:
//   - terminal/tools/nemochonk_pack.py
//   - terminal/tools/nemochonk_oracle.py
//   - engine/src/nemochonk/gfx906_nc_*.cuh
//   - engine/src/nemochonk/nc_expert_cache.hpp
//   - engine/src/nemochonk/nc_{model,runner,mtp_spec,main}.*
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace nc {

// ============================================================================
// Constants & Magic Identifiers
// ============================================================================

inline constexpr uint32_t NC_PACK_VERSION = 1;
inline constexpr uint64_t NC_ALIGN = 64;
inline constexpr uint64_t NC_PAGE_ALIGN = 4096;

inline constexpr char NC_TRUNK_MAGIC[8]   = {'N','C','T','R','U','N','K','1'};
inline constexpr char NC_EXPERTS_MAGIC[8] = {'N','C','E','X','P','R','T','1'};
inline constexpr char NC_MTP_MAGIC[8]     = {'N','C','M','T','P','0','0','1'};
inline constexpr char NC_GOLDEN_MAGIC[8]  = {'N','C','G','O','L','D','0','1'};

// NemoChonk-Nano-95B-A7B-Preview architecture constants (verified from params.json)
inline constexpr int NC_DIM                 = 3072;
inline constexpr int NC_VOCAB_SIZE          = 262144;
inline constexpr int NC_MAX_POS_EMBED       = 1048576;
inline constexpr int NC_NUM_SUBLAYERS       = 72;
inline constexpr int NC_NUM_BLOCKS          = 40;
inline constexpr int NC_NUM_GDP_LAYERS      = 32;
inline constexpr int NC_NUM_DSA_LAYERS      = 8;
inline constexpr int NC_NUM_DENSE_LAYERS    = 4;
inline constexpr int NC_NUM_MOE_LAYERS      = 28;
inline constexpr int NC_NUM_RESIDUALS       = 3;
inline constexpr int NC_DENSE_HIDDEN        = 12288;

// Gated DeltaProduct (GDP) linear attention (32 blocks)
inline constexpr int NC_GDP_N_QK_HEADS      = 24;
inline constexpr int NC_GDP_N_V_HEADS       = 24;
inline constexpr int NC_GDP_QK_HEAD_DIM     = 128;
inline constexpr int NC_GDP_V_HEAD_DIM      = 64;
inline constexpr int NC_GDP_NUM_HOUSEHOLDER = 3;
inline constexpr int NC_GDP_CONV_K          = 4;
inline constexpr int NC_GDP_Q_DIM           = NC_GDP_N_QK_HEADS * NC_GDP_QK_HEAD_DIM;                       // 3072
inline constexpr int NC_GDP_K_DIM           = NC_GDP_N_QK_HEADS * NC_GDP_NUM_HOUSEHOLDER * NC_GDP_QK_HEAD_DIM; // 9216
inline constexpr int NC_GDP_V_DIM           = NC_GDP_N_V_HEADS  * NC_GDP_NUM_HOUSEHOLDER * NC_GDP_V_HEAD_DIM;  // 4608
inline constexpr int NC_GDP_CONV_DIM        = NC_GDP_Q_DIM + NC_GDP_K_DIM + NC_GDP_V_DIM;                   // 16896
inline constexpr int NC_GDP_O_DIM           = NC_GDP_N_V_HEADS * NC_GDP_V_HEAD_DIM;                         // 1536

// NoPE DSA Sparse MQA (8 trunk blocks + 1 MTP layer)
inline constexpr int NC_DSA_N_HEADS         = 16;
inline constexpr int NC_DSA_N_KV_HEADS      = 1;
inline constexpr int NC_DSA_HEAD_DIM        = 256;
inline constexpr int NC_DSA_Q_DIM           = NC_DSA_N_HEADS * NC_DSA_HEAD_DIM;    // 4096
inline constexpr int NC_DSA_KV_DIM          = NC_DSA_N_KV_HEADS * NC_DSA_HEAD_DIM; // 256
inline constexpr int NC_DSA_IDX_N_HEADS     = 4;
inline constexpr int NC_DSA_IDX_HEAD_DIM    = 128;
inline constexpr int NC_DSA_IDX_TOPK        = 2048;

// Shortcut Latent MoE (28 trunk layers + 1 MTP layer)
inline constexpr int NC_MOE_NUM_EXPERTS     = 512;
inline constexpr int NC_MOE_TOPK            = 10;
inline constexpr int NC_MOE_LATENT_DIM      = 768;
inline constexpr int NC_MOE_EXPERT_HIDDEN   = 4096;
inline constexpr int NC_MOE_SHARED_HIDDEN   = 4096;

// Built-in sequential MTP (mtp_layers.0, depth=3)
inline constexpr int NC_MTP_NUM_LAYERS      = 1;
inline constexpr int NC_MTP_DEPTH           = 3;

// Quantized block sizes (matching strata-quant-common.h)
inline constexpr int      NC_QK8_0               = 32;
inline constexpr uint64_t NC_Q8_0_BLOCK_BYTES    = 34;  // 2B fp16 d + 32B int8 qs
inline constexpr int      NC_QK_MXFP4            = 32;
inline constexpr uint64_t NC_MXFP4_BLOCK_BYTES   = 17;  // 1B UE8M0 e + 16B split-half qs

// Per-expert MXFP4 byte counts (exact multiples of 64 bytes -> zero padding!)
inline constexpr uint64_t NC_EXPERT_W1_BYTES     =
    uint64_t(NC_MOE_EXPERT_HIDDEN) * (NC_MOE_LATENT_DIM / NC_QK_MXFP4) * NC_MXFP4_BLOCK_BYTES; // 1,671,168 B
inline constexpr uint64_t NC_EXPERT_W2_BYTES     =
    uint64_t(NC_MOE_LATENT_DIM) * (NC_MOE_EXPERT_HIDDEN / NC_QK_MXFP4) * NC_MXFP4_BLOCK_BYTES; // 1,671,168 B
inline constexpr uint64_t NC_EXPERT_BYTES        = NC_EXPERT_W1_BYTES + NC_EXPERT_W2_BYTES;    // 3,342,336 B (3.1875 MiB)
inline constexpr uint64_t NC_EXPERTS_DATA_OFFSET = NC_PAGE_ALIGN;                              // 4096 B

static_assert(NC_EXPERT_W1_BYTES == 1671168ull, "w1 MXFP4 size mismatch");
static_assert(NC_EXPERT_W2_BYTES == 1671168ull, "w2 MXFP4 size mismatch");
static_assert(NC_EXPERT_BYTES    == 3342336ull, "expert MXFP4 stride mismatch");
static_assert(NC_EXPERT_W1_BYTES % NC_ALIGN == 0, "w1 must be 64-byte aligned");
static_assert(NC_EXPERT_BYTES    % NC_ALIGN == 0, "expert stride must be 64-byte aligned");

// Hybrid 72-sublayer Megatron pattern for NemoChonk-Nano-95B-A7B-Preview
inline constexpr const char* NC_HYBRID_PATTERN =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// ============================================================================
// Enums
// ============================================================================

enum NcDtype : uint32_t {
    NC_DTYPE_F32   = 0,  // 4 B/elem
    NC_DTYPE_BF16  = 1,  // 2 B/elem (bfloat16 bits)
    NC_DTYPE_F16   = 2,  // 2 B/elem (IEEE fp16 bits)
    NC_DTYPE_I32   = 3,  // 4 B/elem
    NC_DTYPE_U8    = 4,  // 1 B/elem
    NC_DTYPE_Q8_0  = 5,  // block_q8_0: 34 B per 32 elems (last dim divisible by 32)
    NC_DTYPE_MXFP4 = 6,  // block_mxfp4: 17 B per 32 elems, GGML split-half nibble order!
    NC_DTYPE_I64   = 7,  // 8 B/elem
};

// MXFP4 nibble ordering stored in experts.bin and mtp.bin:
//   NC_MXFP4_NIBBLE_SPLIT_HALF (1):
//     Matches Strata/ggml block_mxfp4 (strata-quant-common.h & x86_dots.inc dot_mxfp4_q8_0):
//     For each 32-element block (1B e + 16B qs[0..15]):
//       elem[j]      = kvalues_fp4[qs[j] & 0x0F] * e8m0_to_fp32_half(e)   (j = 0..15)
//       elem[j + 16] = kvalues_fp4[qs[j] >> 4]   * e8m0_to_fp32_half(e)   (j = 0..15)
//     where kvalues_fp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} = 2 * E2M1(nib).
//     NOTE: HF/Mistral safetensors pack even/odd pairs (raw[k]&0xF = 2k, raw[k]>>4 = 2k+1);
//     nemochonk_pack.py reorders nibbles during packing into SPLIT_HALF!
enum NcMxfp4NibbleLayout : uint32_t {
    NC_MXFP4_NIBBLE_INTERLEAVED = 0, // HF/OCP raw (unused in pack)
    NC_MXFP4_NIBBLE_SPLIT_HALF  = 1, // GGML / Strata block_mxfp4 (used in pack)
};

enum NcMixerType : uint8_t {
    NC_MIXER_GDP = 0,  // 'M': 3-step Householder Gated DeltaProduct
    NC_MIXER_DSA = 1,  // '*': NoPE DSA Sparse MQA (16:1, head_dim=256, topk=2048)
};

enum NcFfnType : uint8_t {
    NC_FFN_NONE  = 0,  // mixer-only block (followed directly by another mixer)
    NC_FFN_DENSE = 1,  // '-': ClampedReLU2(16.0) dense FFN (12288)
    NC_FFN_MOE   = 2,  // 'E': Shortcut Latent 512-choose-10 MXFP4 MoE + 1 shared expert
};

enum NcPlacement : uint32_t {
    NC_PLACE_GPU    = 0, // Upload to MI50 HBM2 (contiguous GPU region in trunk.bin / mtp.bin)
    NC_PLACE_HOST   = 1, // Keep in host RAM (tok_embeddings.weight)
    NC_PLACE_HYBRID = 2, // Managed by nc_expert_cache.hpp (MXFP4 routed experts)
};

// ============================================================================
// Model Config & 40-Block Spec (POD, fixed binary layout)
// ============================================================================

struct NcConfig {
    int32_t dim;                     // 3072
    int32_t vocab_size;              // 262144
    int32_t max_position_embeddings; // 1048576
    int32_t num_blocks;              // 40
    int32_t num_sublayers;           // 72
    int32_t num_gdp_layers;          // 32
    int32_t num_dsa_layers;          // 8
    int32_t num_dense_layers;        // 4
    int32_t num_moe_layers;          // 28
    int32_t num_residuals;           // 3
    int32_t dense_hidden_dim;        // 12288
    int32_t gdp_n_qk_heads;          // 24
    int32_t gdp_n_v_heads;           // 24
    int32_t gdp_qk_head_dim;         // 128
    int32_t gdp_v_head_dim;          // 64
    int32_t gdp_num_householder;     // 3
    int32_t gdp_conv_kernel_size;    // 4
    int32_t dsa_n_heads;             // 16
    int32_t dsa_n_kv_heads;          // 1
    int32_t dsa_head_dim;            // 256
    int32_t dsa_idx_n_heads;         // 4
    int32_t dsa_idx_head_dim;        // 128
    int32_t dsa_idx_topk;            // 2048
    int32_t moe_num_experts;         // 512
    int32_t moe_topk;                // 10
    int32_t moe_latent_dim;          // 768
    int32_t moe_expert_hidden_dim;   // 4096
    int32_t moe_shared_hidden_dim;   // 4096
    int32_t mtp_n_layers;            // 1
    int32_t mtp_depth;               // 3
    float   norm_eps;                // 1e-5f
    float   dsa_idx_norm_eps;        // 1e-6f
    float   gdp_l2_eps;              // 1e-6f
    float   clamp_scale;             // 16.0f
    float   routed_scale;            // 3.16f
    float   wide_res_max_forget;     // 0.1f
    float   wide_res_write_init;     // 0.01f
    uint32_t flags;                  // bit0: shortcut_moe_pos1, bit1: router_bias_score_space,
                                     // bit2: mtp_shortcut_moe, bit3: mtp_norm_megatron
    char    hybrid_pattern[80];      // null-terminated 72-char pattern
};
static_assert(sizeof(NcConfig) == 232, "NcConfig size check");

inline constexpr uint32_t NC_FLAG_SHORTCUT_MOE_POS1      = 1u << 0;
inline constexpr uint32_t NC_FLAG_ROUTER_BIAS_SCORE      = 1u << 1;
inline constexpr uint32_t NC_FLAG_MTP_SHORTCUT_MOE       = 1u << 2;
inline constexpr uint32_t NC_FLAG_MTP_NORM_MEGATRON      = 1u << 3;
inline constexpr uint32_t NC_FLAG_GDP_ORM_AFTER_GATE     = 1u << 4; // RMSNormGated norm_before_gate=False!

struct NcBlockSpec {
    uint8_t block_idx;          // 0..39
    uint8_t mixer_type;         // NcMixerType
    uint8_t ffn_type;           // NcFfnType
    uint8_t mixer_sublayer_idx; // Megatron sublayer index of mixer (layers.<N>)
    int8_t  ffn_sublayer_idx;   // Megatron sublayer index of FFN (same as mixer for MoE, +1 for Dense, -1 for None)
    int8_t  gdp_idx;            // 0..31 if GDP, else -1
    int8_t  dsa_idx;            // 0..7  if DSA, else -1
    int8_t  dense_idx;          // 0..3  if Dense, else -1
    int8_t  moe_idx;            // 0..27 if MoE, else -1
    uint8_t has_indexer;        // 1 if DSA block owns a Lightning Indexer (all 8 in Nano-95B)
    uint8_t pad[6];
};
static_assert(sizeof(NcBlockSpec) == 16, "NcBlockSpec size check");

inline NcConfig nc_default_config() {
    NcConfig c{};
    c.dim                     = NC_DIM;
    c.vocab_size              = NC_VOCAB_SIZE;
    c.max_position_embeddings = NC_MAX_POS_EMBED;
    c.num_blocks              = NC_NUM_BLOCKS;
    c.num_sublayers           = NC_NUM_SUBLAYERS;
    c.num_gdp_layers          = NC_NUM_GDP_LAYERS;
    c.num_dsa_layers          = NC_NUM_DSA_LAYERS;
    c.num_dense_layers        = NC_NUM_DENSE_LAYERS;
    c.num_moe_layers          = NC_NUM_MOE_LAYERS;
    c.num_residuals           = NC_NUM_RESIDUALS;
    c.dense_hidden_dim        = NC_DENSE_HIDDEN;
    c.gdp_n_qk_heads          = NC_GDP_N_QK_HEADS;
    c.gdp_n_v_heads           = NC_GDP_N_V_HEADS;
    c.gdp_qk_head_dim         = NC_GDP_QK_HEAD_DIM;
    c.gdp_v_head_dim          = NC_GDP_V_HEAD_DIM;
    c.gdp_num_householder     = NC_GDP_NUM_HOUSEHOLDER;
    c.gdp_conv_kernel_size    = NC_GDP_CONV_K;
    c.dsa_n_heads             = NC_DSA_N_HEADS;
    c.dsa_n_kv_heads          = NC_DSA_N_KV_HEADS;
    c.dsa_head_dim            = NC_DSA_HEAD_DIM;
    c.dsa_idx_n_heads         = NC_DSA_IDX_N_HEADS;
    c.dsa_idx_head_dim        = NC_DSA_IDX_HEAD_DIM;
    c.dsa_idx_topk            = NC_DSA_IDX_TOPK;
    c.moe_num_experts         = NC_MOE_NUM_EXPERTS;
    c.moe_topk                = NC_MOE_TOPK;
    c.moe_latent_dim          = NC_MOE_LATENT_DIM;
    c.moe_expert_hidden_dim   = NC_MOE_EXPERT_HIDDEN;
    c.moe_shared_hidden_dim   = NC_MOE_SHARED_HIDDEN;
    c.mtp_n_layers            = NC_MTP_NUM_LAYERS;
    c.mtp_depth               = NC_MTP_DEPTH;
    c.norm_eps                = 1e-5f;
    c.dsa_idx_norm_eps        = 1e-6f;
    c.gdp_l2_eps              = 1e-6f;
    c.clamp_scale             = 16.0f;
    c.routed_scale            = 3.16f;
    c.wide_res_max_forget     = 0.1f;
    c.wide_res_write_init     = 0.01f;
    c.flags = NC_FLAG_SHORTCUT_MOE_POS1
            | NC_FLAG_ROUTER_BIAS_SCORE
            | NC_FLAG_MTP_SHORTCUT_MOE
            | NC_FLAG_MTP_NORM_MEGATRON
            | NC_FLAG_GDP_ORM_AFTER_GATE;
    std::memcpy(c.hybrid_pattern, NC_HYBRID_PATTERN, NC_NUM_SUBLAYERS + 1);
    return c;
}

inline std::vector<NcBlockSpec> nc_parse_block_specs(const char* pattern = NC_HYBRID_PATTERN) {
    std::vector<NcBlockSpec> specs;
    int gdp_i = 0, dsa_i = 0, dense_i = 0, moe_i = 0;
    const size_t n = std::strlen(pattern);
    for (size_t s = 0; s < n; ++s) {
        const char ch = pattern[s];
        if (ch == 'M' || ch == '*') {
            NcBlockSpec b{};
            b.block_idx          = static_cast<uint8_t>(specs.size());
            b.mixer_type         = (ch == 'M') ? NC_MIXER_GDP : NC_MIXER_DSA;
            b.ffn_type           = NC_FFN_NONE;
            b.mixer_sublayer_idx = static_cast<uint8_t>(s);
            b.ffn_sublayer_idx   = -1;
            b.gdp_idx            = (ch == 'M') ? static_cast<int8_t>(gdp_i++) : -1;
            b.dsa_idx            = (ch == '*') ? static_cast<int8_t>(dsa_i++) : -1;
            b.dense_idx          = -1;
            b.moe_idx            = -1;
            b.has_indexer        = (ch == '*') ? 1 : 0;
            specs.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            auto& b = specs.back();
            if (ch == '-') {
                b.ffn_type         = NC_FFN_DENSE;
                b.ffn_sublayer_idx = static_cast<int8_t>(s);
                b.dense_idx        = static_cast<int8_t>(dense_i++);
            } else {
                b.ffn_type         = NC_FFN_MOE;
                // In NemoChonk consolidated safetensors, MoE tensors live under the mixer's sublayer ID!
                b.ffn_sublayer_idx = static_cast<int8_t>(b.mixer_sublayer_idx);
                b.moe_idx          = static_cast<int8_t>(moe_i++);
            }
        }
    }
    return specs;
}

// ============================================================================
// Binary File Headers: trunk.bin, mtp.bin, experts.bin
// ============================================================================

// Tensor descriptor inside trunk.bin and mtp.bin (128 bytes, exact C/Python struct match).
// Note: Fused contiguous groups (e.g. "b00.gdp.wqkv" aliasing [wq, wk, wv],
//       "b00.gdp.w_decay_beta" aliasing [w_decay, w_beta], "b00.gdp.conv1d" aliasing [q,k,v]_conv1d,
//       "b03.dsa.qkv" aliasing [wq, wk, wv], "b03.dsa.idx.wk_weights" aliasing [wk, weights_proj])
//       are flagged with NC_TENSOR_FLAG_ALIAS so loaders know not to double-count bytes.
inline constexpr uint32_t NC_TENSOR_FLAG_ALIAS = 1u << 0;

struct NcTensorDesc {
    char     name[64];  // null-terminated canonical tensor name
    uint32_t dtype;     // NcDtype
    uint32_t placement; // NcPlacement
    uint32_t ndim;      // 1..4
    uint32_t flags;     // NC_TENSOR_FLAG_*
    int64_t  shape[4];  // logical element dimensions (unused dims = 0)
    uint64_t offset;    // byte offset from file start (64-byte aligned)
    uint64_t nbytes;    // exact byte size
};
static_assert(sizeof(NcTensorDesc) == 128, "NcTensorDesc size check");

// Header at offset 0 of trunk.bin and mtp.bin (padded to 4096 B before tensor table or
// tensor table immediately at offset 4096, and data starting at page-aligned gpu_data_offset).
struct NcPackHeader {
    char     magic[8];            // NC_TRUNK_MAGIC or NC_MTP_MAGIC
    uint32_t version;             // NC_PACK_VERSION (1)
    uint32_t num_tensors;         // number of NcTensorDesc entries at table_offset
    uint64_t table_offset;        // byte offset of NcTensorDesc[num_tensors] (4096)
    uint64_t gpu_data_offset;     // page-aligned byte offset of contiguous GPU tensor region
    uint64_t gpu_data_bytes;      // total bytes of contiguous GPU tensor region (uploadable in 1 slice)
    uint64_t host_data_offset;    // page-aligned byte offset of host-only region (tok_embeddings in trunk.bin; 0 if none)
    uint64_t host_data_bytes;     // byte size of host-only region
    uint64_t experts_data_offset; // page-aligned offset of MXFP4 experts inside mtp.bin (0 in trunk.bin)
    uint64_t experts_data_bytes;  // byte size of MXFP4 experts inside mtp.bin (0 in trunk.bin)
    uint64_t total_file_bytes;    // exact file size for integrity check
    uint64_t reserved0;           // 0
    NcConfig config;              // 232 B
    NcBlockSpec blocks[NC_NUM_BLOCKS]; // 40 * 16 = 640 B
};
static_assert(sizeof(NcPackHeader) == 960, "NcPackHeader size check");

// Canonical tensor names stored in trunk.bin:
//   Global:
//     "wide_residual_readout.read_logit"   F32  [3]              GPU
//     "norm.weight"                        F32  [3072]           GPU
//     "output.weight"                      Q8_0 [262144, 3072]   GPU
//     "tok_embeddings.weight"              BF16 [262144, 3072]   HOST (at host_data_offset)
//   Per block b = 00..39 (prefix "b%02d."):
//     "bXX.attn_conn.read_logit"           F32  [3]
//     "bXX.attn_conn.write_logit"          F32  [3]
//     "bXX.attn_conn.retention_logit"      F32  [3]
//     "bXX.attn_norm"                      F32  [3072]
//     If GDP (mixer_type == NC_MIXER_GDP):
//       "bXX.gdp.wq"                       Q8_0 [3072, 3072]
//       "bXX.gdp.wk"                       Q8_0 [9216, 3072]
//       "bXX.gdp.wv"                       Q8_0 [4608, 3072]
//       "bXX.gdp.wqkv"         (ALIAS)     Q8_0 [16896, 3072]    (contiguous wq+wk+wv)
//       "bXX.gdp.wo"                       Q8_0 [3072, 1536]
//       "bXX.gdp.wo_gate"                  BF16 [1536, 3072]
//       "bXX.gdp.w_decay"                  BF16 [24, 3072]
//       "bXX.gdp.w_beta"                   BF16 [72, 3072]
//       "bXX.gdp.w_decay_beta" (ALIAS)     BF16 [96, 3072]       (contiguous w_decay+w_beta)
//       "bXX.gdp.q_conv1d"                 F32  [3072, 4]
//       "bXX.gdp.k_conv1d"                 F32  [9216, 4]
//       "bXX.gdp.v_conv1d"                 F32  [4608, 4]
//       "bXX.gdp.conv1d"       (ALIAS)     F32  [16896, 4]       (contiguous q+k+v conv1d)
//       "bXX.gdp.A_log"                    F32  [24]
//       "bXX.gdp.dt_bias"                  F32  [24]
//       "bXX.gdp.o_norm"                   F32  [1536]
//     If DSA (mixer_type == NC_MIXER_DSA):
//       "bXX.dsa.wq"                       Q8_0 [4096, 3072]
//       "bXX.dsa.wk"                       Q8_0 [256, 3072]
//       "bXX.dsa.wv"                       Q8_0 [256, 3072]
//       "bXX.dsa.qkv"          (ALIAS)     Q8_0 [4608, 3072]     (contiguous wq+wk+wv)
//       "bXX.dsa.wo"                       Q8_0 [3072, 4096]
//       "bXX.dsa.idx.q_input_norm.w"       F32  [3072]
//       "bXX.dsa.idx.q_input_norm.b"       F32  [3072]
//       "bXX.dsa.idx.wq_b"                 Q8_0 [512, 3072]
//       "bXX.dsa.idx.wk"                   BF16 [128, 3072]
//       "bXX.dsa.idx.weights_proj"         BF16 [4, 3072]
//       "bXX.dsa.idx.wk_weights" (ALIAS)   BF16 [132, 3072]      (contiguous wk+weights_proj)
//       "bXX.dsa.idx.k_norm.w"             F32  [128]
//       "bXX.dsa.idx.k_norm.b"             F32  [128]
//     If ffn_type != NC_FFN_NONE:
//       "bXX.ffn_conn.read_logit"          F32  [3]
//       "bXX.ffn_conn.write_logit"         F32  [3]
//       "bXX.ffn_conn.retention_logit"     F32  [3]
//       "bXX.ffn_norm"                     F32  [3072]
//     If Dense (ffn_type == NC_FFN_DENSE):
//       "bXX.dense.w1"                     Q8_0 [12288, 3072]
//       "bXX.dense.w2"                     Q8_0 [3072, 12288]
//     If MoE (ffn_type == NC_FFN_MOE):
//       "bXX.moe.shortcut_read_logit"      F32  [3]
//       "bXX.moe.shortcut_pre_norm"        F32  [3072]
//       "bXX.moe.gate"                     BF16 [512, 3072]
//       "bXX.moe.router_biases"            F32  [512]
//       "bXX.moe.down_proj"                BF16 [768, 3072]
//       "bXX.moe.latent_norm"              F32  [768]
//       "bXX.moe.up_proj"                  BF16 [3072, 768]
//       "bXX.moe.shared_w1"                Q8_0 [4096, 3072]
//       "bXX.moe.shared_w2"                Q8_0 [3072, 4096]
//
// Canonical tensor names stored in mtp.bin:
//   "mtp.norm_e"                           F32  [3072]           GPU
//   "mtp.norm_h"                           F32  [3072]           GPU
//   "mtp.norm"                             F32  [3072]           GPU
//   "mtp.linear"                           Q8_0 [3072, 6144]     GPU
//   "mtp.l0.attn_norm"                     F32  [3072]           GPU
//   "mtp.l0.dsa.{wq,wk,wv,qkv,wo,idx.*}"   same as block DSA     GPU
//   "mtp.l0.ffn_norm"                      F32  [3072]           GPU
//   "mtp.l0.moe.shortcut_pre_norm"         F32  [3072]           GPU
//   "mtp.l0.moe.{gate,router_biases,down_proj,latent_norm,up_proj,shared_w1,shared_w2}" GPU
//   "mtp.l0.experts"                       MXFP4 [512, ...]      HYBRID (at experts_data_offset,
//                                                                512 * NC_EXPERT_BYTES = 1,711,276,032 B)

// Header at offset 0 of experts.bin (raw 28 * 512 MXFP4 experts begin at data_offset = 4096).
struct NcExpertsHeader {
    char     magic[8];              // NC_EXPERTS_MAGIC ("NCEXPRT1")
    uint32_t version;               // NC_PACK_VERSION (1)
    uint32_t num_moe_layers;        // 28
    uint32_t num_experts_per_layer; // 512
    uint32_t latent_dim;            // 768
    uint32_t expert_hidden_dim;     // 4096
    uint32_t nibble_layout;         // NC_MXFP4_NIBBLE_SPLIT_HALF (1)
    uint64_t w1_bytes;              // 1,671,168
    uint64_t w2_bytes;              // 1,671,168
    uint64_t expert_stride_bytes;   // 3,342,336
    uint64_t data_offset;           // 4096
    uint64_t total_file_bytes;      // 4096 + 28 * 512 * 3,342,336
    uint8_t  moe_to_block[32];      // maps moe_idx (0..27) -> block_idx (0..39)
    uint8_t  reserved[24];
};
static_assert(sizeof(NcExpertsHeader) == 128, "NcExpertsHeader size check");

inline uint64_t nc_expert_file_offset(uint32_t moe_idx, uint32_t expert_id,
                                      uint64_t data_offset = NC_EXPERTS_DATA_OFFSET) {
    return data_offset + (uint64_t(moe_idx) * NC_MOE_NUM_EXPERTS + uint64_t(expert_id)) * NC_EXPERT_BYTES;
}

inline uint64_t nc_dtype_nbytes(NcDtype dtype, const int64_t* shape, uint32_t ndim) {
    if (ndim == 0) return 0;
    uint64_t nelems = 1;
    for (uint32_t i = 0; i < ndim; ++i) nelems *= uint64_t(shape[i]);
    switch (dtype) {
        case NC_DTYPE_F32:   return nelems * 4ull;
        case NC_DTYPE_BF16:  return nelems * 2ull;
        case NC_DTYPE_F16:   return nelems * 2ull;
        case NC_DTYPE_I32:   return nelems * 4ull;
        case NC_DTYPE_U8:    return nelems * 1ull;
        case NC_DTYPE_I64:   return nelems * 8ull;
        case NC_DTYPE_Q8_0:  return (nelems / NC_QK8_0) * NC_Q8_0_BLOCK_BYTES;
        case NC_DTYPE_MXFP4: return (nelems / NC_QK_MXFP4) * NC_MXFP4_BLOCK_BYTES;
        default:             return 0;
    }
}

// ============================================================================
// Golden Vector Binary Container (unit_*.bin & real_golden.bin)
// ============================================================================

struct NcGoldenHeader {
    char     magic[8];    // NC_GOLDEN_MAGIC ("NCGOLD01")
    uint32_t version;     // 1
    uint32_t num_tensors; // count of NcGoldenEntry immediately following header
    uint64_t data_offset; // 64-byte aligned payload start
    uint64_t total_bytes; // full file size
};
static_assert(sizeof(NcGoldenHeader) == 32, "NcGoldenHeader size check");

struct NcGoldenEntry {
    char     name[64];
    uint32_t dtype;    // NcDtype
    uint32_t ndim;     // 1..4
    int64_t  shape[4];
    uint64_t offset;   // byte offset from start of file (64-byte aligned)
    uint64_t nbytes;
    uint64_t reserved;
};
static_assert(sizeof(NcGoldenEntry) == 128, "NcGoldenEntry size check");

// Lightweight header-only reader for unit_*.bin and real_golden.bin (zero dependencies).
struct NcGoldenFile {
    NcGoldenHeader header{};
    std::vector<NcGoldenEntry> entries;
    std::vector<uint8_t> raw;

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        if (sz < static_cast<long>(sizeof(NcGoldenHeader))) {
            std::fclose(f);
            return false;
        }
        std::fseek(f, 0, SEEK_SET);
        raw.resize(static_cast<size_t>(sz));
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);
        std::memcpy(&header, raw.data(), sizeof(NcGoldenHeader));
        if (std::memcmp(header.magic, NC_GOLDEN_MAGIC, 8) != 0 || header.version != 1) {
            return false;
        }
        const size_t tbl_bytes = size_t(header.num_tensors) * sizeof(NcGoldenEntry);
        if (sizeof(NcGoldenHeader) + tbl_bytes > raw.size()) return false;
        entries.resize(header.num_tensors);
        std::memcpy(entries.data(), raw.data() + sizeof(NcGoldenHeader), tbl_bytes);
        return true;
    }

    const NcGoldenEntry* find(std::string_view name) const {
        for (const auto& e : entries) {
            if (name == std::string_view(e.name)) return &e;
        }
        return nullptr;
    }

    const void* data(const NcGoldenEntry* e) const {
        if (!e || e->offset + e->nbytes > raw.size()) return nullptr;
        return raw.data() + e->offset;
    }

    template <typename T>
    const T* as(std::string_view name, const NcGoldenEntry** out_entry = nullptr) const {
        const NcGoldenEntry* e = find(name);
        if (out_entry) *out_entry = e;
        return reinterpret_cast<const T*>(data(e));
    }
};

// Lightweight header-only metadata reader for trunk.bin / mtp.bin (without slurping whole file).
struct NcPackIndex {
    NcPackHeader header{};
    std::vector<NcTensorDesc> tensors;

    bool load_header(const std::string& path, const char expected_magic[8]) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        if (std::fread(&header, sizeof(NcPackHeader), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        if (std::memcmp(header.magic, expected_magic, 8) != 0 ||
            header.version != NC_PACK_VERSION) {
            std::fclose(f);
            return false;
        }
        if (std::fseek(f, static_cast<long>(header.table_offset), SEEK_SET) != 0) {
            std::fclose(f);
            return false;
        }
        tensors.resize(header.num_tensors);
        if (header.num_tensors > 0 &&
            std::fread(tensors.data(), sizeof(NcTensorDesc), header.num_tensors, f) != header.num_tensors) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);
        return true;
    }

    const NcTensorDesc* find(std::string_view name) const {
        for (const auto& t : tensors) {
            if (name == std::string_view(t.name)) return &t;
        }
        return nullptr;
    }
};

} // namespace nc
