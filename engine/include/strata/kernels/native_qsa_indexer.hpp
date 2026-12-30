#pragma once
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/window_limits.hpp"

namespace strata::kernels {

// Configure before session construction/capture. Disabled independently of the
// native QSA norm/gate switch; existing captures retain their selected kernels.
void native_qsa_indexer_set_enabled(bool enabled);
bool native_qsa_indexer_enabled();

// Pinned F16 raw-key cache / F32 pooling / weighted RMSNorm / text IMRoPE.
// Fixed single-sequence geometry: idx_dim=128, idx_block=4, n_rot=64.
// Uses the existing buffers: tail[3,128] stores half-rounded raw values expanded
// to F32; dead[128] is the repeated-cell0 spare key; pooled[max_cells/4+1,128]
// contains completed blocks followed by the spare; block_pos[1] changes only on
// completion and records that block's first absolute position.
//
// relative_pos_device is a cell index, advancing 0..max_cells-1 (use kStepPos,
// not the absolute RoPE position vector). The sequence is text,
// contiguous, with nonnegative pos_base divisible by four. Clear state before
// starting a new sequence. Completed block b rotates at pos_base+4*b; the spare
// always rotates at zero, including nonzero sequence bases, as in the oracle.
// Under rope scaling (rope_scaling.hpp) the zero angle keeps the spare's
// rotation an identity; YaRN's mscale rides in through cos(0) on both the pooled
// keys and the indexer queries, so selection is unchanged.
//
// Explicit nonnull stream; no allocation or synchronization. All spans must be
// aligned and disjoint, remain valid through replay, and contain finite values;
// raw values must round to finite F16 and epsilon must be finite and positive.
// max_cells is a positive fixed capacity; pos_base+max_cells must fit int32.
// Out-of-range device positions are ignored defensively, not host-validated.
// This adapter does not alter score accumulation, top-k, or finite 1e9 tail bias.
// perf-review C-2: the appends of cells [p0, p0 + n) at once, leaving the buffers exactly as n calls of the
// single append in order would (the prompt path appends a chunk before any query reads the state). raw [n, 128].
// Host-side positions (not for a captured graph).
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream);

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const RopeScaling& scaling, void* stream,
                               int64_t mtab_off = 0);

void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream,
                                     int64_t mtab_off = 0);

// engine-latency: the commit's append of the same window rows into several QSA layers in one launch.  Layer i reads
// raw0 + i * raw_stride and its own gamma/buffers; with tail_src[i] set its tail is first restored from there (the
// commit's snapshot, mapped memory), as copy_from_mapped did before the per-layer append.  Bitwise the per-layer calls.
struct QsaIndexerLayers {
    static constexpr int kMax = 16;
    const float* gamma[kMax] = {};
    const float* tail_src[kMax] = {};
    float* tail[kMax] = {};
    float* dead[kMax] = {};
    float* pooled[kMax] = {};
    int32_t* block_pos[kMax] = {};
};
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& shapes,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream);

/// Stage 12: multi-slot batched indexer append (+ optional tail snapshot) across up to kWindowMaxT distinct slots.
struct QsaIndexerGroups {
    float* tail[kWindowMaxT] = {};
    float* dead[kWindowMaxT] = {};
    float* pooled[kWindowMaxT] = {};
    int32_t* block_pos[kWindowMaxT] = {};
    float* tail_snap[kWindowMaxT] = {};   ///< optional: if non-null, snapshot tail BEFORE appending
    int first[kWindowMaxT] = {};
    int ntok[kWindowMaxT] = {};
    int max_cells[kWindowMaxT] = {};
    uint32_t mtab_off[kWindowMaxT] = {};  ///< per-slot int32 offset into contiguous M-RoPE device table (0 = slice 0)
    int n = 0;
};
void native_qsa_indexer_append_groups(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                                      int32_t pos_base, const float* gamma, float epsilon,
                                      const QsaIndexerGroups& groups, const QsaShapes& shapes,
                                      const RopeScaling& scaling, void* stream);

/// Stage 13: multi-slot commit (restore tail from snapshot + append committed prefix per slot) in 1 launch/layer.
struct QsaIndexerCommitGroups {
    float* tail[kWindowMaxT] = {};
    const float* tail_src[kWindowMaxT] = {};
    float* dead[kWindowMaxT] = {};
    float* pooled[kWindowMaxT] = {};
    int32_t* block_pos[kWindowMaxT] = {};
    const int32_t* pos_dev[kWindowMaxT] = {};
    int first[kWindowMaxT] = {};
    int ntok[kWindowMaxT] = {};
    int max_cells[kWindowMaxT] = {};
    uint32_t mtab_off[kWindowMaxT] = {};  ///< per-slot int32 offset into contiguous M-RoPE device table (0 = slice 0)
    int n = 0;
};
void native_qsa_indexer_commit_groups(const float* raw, int32_t pos_base, const float* gamma, float epsilon,
                                      const QsaIndexerCommitGroups& groups, const QsaShapes& shapes,
                                      const RopeScaling& scaling, void* stream);

// STRATA_E12_DECODE=1|2 (opt-in, default off): split-plane INT8/FP16 shadow registry and sync helpers.
struct E12PooledShadow {
    int8_t* q8 = nullptr;
    uint32_t* meta = nullptr;
    int64_t rows = 0;
    bool host_fp32 = false;
};
void e12_decode_register_pooled(const float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, bool host_fp32);
void e12_decode_unregister_pooled(const float* pooled);
bool e12_decode_lookup_pooled(const float* pooled, E12PooledShadow& out);
void e12_decode_quantize_pooled_rows(const float* pooled, int8_t* q8, uint32_t* meta,
                                     int64_t row_begin, int64_t row_count, void* stream);
void e12_decode_zero_pooled(float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, void* stream);

} // namespace strata::kernels
