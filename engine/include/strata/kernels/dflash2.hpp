// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp) for Qwen3.8-Flash-Next.
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< K/V heads
constexpr int kDf2Gqa = 4;             ///< query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2PartChunks = 33;     ///< SYCL: the attention partials hold up to 33 chunks of 64 keys (part: kDf2PartChunks x 8 x 32 x 130 floats)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)
constexpr int kDf2MetaWords = 48;      ///< d_meta_ / h_meta_ words: [0..31] positions/tokens, [32..47] probabilistic sampling params
constexpr int kDf2SampleMetaOff = 32;  ///< offset of probabilistic sampling metadata in d_meta_ ([0]=mode, [1..2]=seed, [3..4]=pos0, [5]=temp, [6]=top_p, [7]=min_p, [8]=top_k, [9]=min_keep)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Eight block rows attend over a head-major KV ring [kv_heads][ring_slots][128] and the block's own
/// keys and values [8][kv_heads][128]. Row i sees context j when anchor + i - j < window, and block keys
/// visible under `causal` (causal=false: all block keys; causal=true: key_row <= query_row).
/// Four contiguous query heads share each tile. Partials are [kDf2MaxChunks][q_heads / 4][32][130].
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                   const int64_t* tag = nullptr, const int32_t* epoch = nullptr, int n_blk = kDf2Rows, bool causal = false);
/// Flash-Next geometry overload (also used by the SYCL backend).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr,
                   int n_blk = kDf2Rows);
/// CUDA/HIP attention with an explicit causal mask flag over the block's own keys.
void df2_attention_mode(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int n_blk = kDf2Rows);

/// Stage 13: Multi-slot batched DFlash2 attention (1 part + 1 merge launch per layer across up to 4 slots,
/// skipping unused query rows >= n_blk[s] in QK^T and PV for SLIM blocks).
struct Df2AttnSlots {
    const float* q[4] = {};
    const float* kring[4] = {};
    const float* vring[4] = {};
    const float* kblk[4] = {};
    const float* vblk[4] = {};
    const int32_t* anchor_pos[4] = {};
    const int64_t* tag[4] = {};
    const int32_t* epoch[4] = {};
    float* part[4] = {};
    void* xq[4] = {};
    float* xd[4] = {};
    int n_blk[4] = {};
    int n = 0;
    int q_heads = kDf2Kv * kDf2Gqa;
    int kv_heads = kDf2Kv;
    bool causal = false;
    bool ring_fp16 = false;
    int chunk_size = kDf2Chunk;
};
void df2_attention_slots(const Df2AttnSlots& slots, int ring_slots, int window, void* stream);

#if defined(STRATA_HIP_GFX906)
/// MI50 (gfx906) OPT-3B: FP16 KV ring write & FP16/chunk-tunable attention (bit-exact with attn_part_gfx906).
void df2_kv_ring_f16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                     void* kring_f16, void* vring_f16, int slots, int rows, int heads, float eps, void* stream,
                     int64_t* tag = nullptr, const int32_t* epoch = nullptr);
void df2_attention_gfx906(const float* q, const void* kring, const void* vring, bool ring_fp16,
                          const float* kblk, const float* vblk, const int32_t* anchor_pos,
                          int ring_slots, int window, int q_heads, int kv_heads, float* part,
                          void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch,
                          bool causal, int n_blk = kDf2Rows, int chunk_size = kDf2Chunk);

/// Stage Q4-15 (gfx906): Fused Q4_0 SoA64 Gate+Up + SwiGLU + Planar-Int8 Quant (out_xq/out_xd MUST NOT alias xq/xd).
/// Returns false when disabled (STRATA_DF2_GU_SWIGLU=0 / STRATA_BIT_EXACT=1) or shapes/layout ineligible.
bool df2_gu_swiglu_q4_gfx906(const void* w_gate, const void* w_up, const void* xq, const float* xd,
                             void* out_xq, float* out_xd, int n_in, int n_out, int ncols, void* stream);

/// Stage Q4-15 (gfx906): Batched multi-layer Q4_0 SoA64 context K+V projection + multi-layer FP16 ring write.
struct Df2CtxKvMats {
    static constexpr int kMaxLayers = 8;
    const void* kp[kMaxLayers] = {};
    const void* vp[kMaxLayers] = {};
    int n_layers = 0;
    int n_kv_out = 0;
};
struct Df2KvRingMulti {
    static constexpr int kMaxLayers = 8;
    const float* gk[kMaxLayers] = {};
    void* kring_f16[kMaxLayers] = {};
    void* vring_f16[kMaxLayers] = {};
    int n_layers = 0;
};
bool df2_ctx_kv_q4_gfx906(const Df2CtxKvMats& mats, const void* xq, const float* xd,
                          float* y_all, int n_in, int ncols, void* stream);
void df2_kv_ring_f16_multi_gfx906(const Df2KvRingMulti& rings, const float* kv_all, int kv_stride_rows, int row_off,
                                  const int32_t* pos, const float* table, int slots, int rows, int heads,
                                  float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);
#endif

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
/// df2_rope_table with the inverse frequencies computed once (df2_rope_inv: the same double-precision pow per i), so a round pays no pow: the same table, bitwise.
void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
/// Fill pos[i] = pos0 + i for i in 0..rows-1 on the device (async batched context updates without host sync).
void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream);
/// The same table computed on the host (double precision, bitwise the CUDA kernel up to sincosf): table [rows][2][64].  The SYCL port uses this one: a kernel with FP64 operations on an Arc Alchemist (IGC DP emulation) slows every later kernel of the process by 2x or more, so the drafter has no device FP64.
void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table);
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
/// Bench only (SYCL): keys per attention work-group, 64 or 128 (0 = the default).
void df2_attention_chunk(int ck);
/// q4: the weights are the Q4_0 nibble plane (n_out * n_in / 2 bytes, see gemm4_kernel in dflash2.cu) then the fp16 scale plane (df2_q4_tile); all matrices of a launch share the format.
struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream);
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
/// ggml Q4_0 blocks (18 bytes) of a matrix with rows of n_in -> the tiled nibble plane (n_out * n_in / 2 bytes) and the tiled d plane (Df2Mat::q4).
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, void* head_xq = nullptr, int head_ndraft = 0);
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.  With `tag` (int64 per slot) the slot is
/// stamped (*epoch << 32 | pos) and the attention (same tag / epoch) ignores a slot whose stamp is not the position it expects.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag = nullptr, const int32_t* epoch = nullptr);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] + dot(succ[tok[i][j]],
/// pred[prev] * hp[i]) over `rank` values (codebooks are bf16 rows of `rank`), the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from *anchor_tok on the device.
/// `cb_q4`: the codebooks are ggml Q4_0 rows in block order (rank / 32 blocks of 18 bytes a row: fp16 d, 16 bytes, value i in the low nibble of byte i,
/// value i + 16 in the high nibble; NOT tiled like the matrices), dequantized to fp32 ((q - 8) * d) before the same dot; default: bf16 rows.
/// `sample_meta` (optional, kDf2MetaWords - kDf2SampleMetaOff ints on device) + `out_q` (optional, rows * kSpecQStride ints):
/// when sample_meta != nullptr && sample_meta[0] == 1 (STRATA_DF2_PROB=1), applies top_k / top_p / min_p / temperature to the 16 selector
/// scores, draws out_tok[i] from q_i via Philox (conditioning prev on the draw), writes unbiased out_prob[i] = max(q_i), and writes
/// the sparse proposal distribution q_i to out_q + i * kSpecQStride for lossless speculative rejection sampling (sample_tokens_spec).
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4 = false,
                const int32_t* sample_meta = nullptr, int32_t* out_q = nullptr);

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

}  // namespace strata::kernels
