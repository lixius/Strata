// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_batch_check.hpp"
#if defined(STRATA_HIP_GFX906)
#define STRATA_GFX906_E12_INDEXER_ONLY
#include "gfx906_qsa_e12_decode.cuh"
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
#if defined(STRATA_HIP_GFX906)
struct E12GroupShadows {
    int8_t* q8[kWindowMaxT] = {};
    uint32_t* meta[kWindowMaxT] = {};
};

struct E12LayerShadows {
    int8_t* q8[QsaIndexerLayers::kMax] = {};
    uint32_t* meta[QsaIndexerLayers::kMax] = {};
};
#endif

// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB, int E12_MODE = 0>
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt,
                        int8_t* __restrict__ pooled_q8 = nullptr,
                        uint32_t* __restrict__ pooled_q8_meta = nullptr) {
    __shared__ float values[D];
    __shared__ float partials[32];
#if defined(STRATA_HIP_GFX906)
    __shared__ typename std::conditional<(E12_MODE != 0), gfx906_e12::E12QuantSmemW64, int>::type e12_sm;
#endif
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * D;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < D) {
                // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * D + d] = incoming;
            }
            if (pos == 0 || slot == R - 1) {
                float mean = 0.0f;
                if (d < D) {
                    // The spare's four gather indices all name cell zero. Completed blocks
                    // use chronological slices; each graph ADD materializes an F32 sum.
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
                }
                float square_sum = 0.0f;
                if (d < D) square_sum += mean * mean;
                square_sum = warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / D + epsilon);
                if (d < D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                float y_out = 0.0f;
                float dead_val = 0.0f;
                if (d < D) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        // The spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in
                        // through cos(0) - which is exactly what the queries are scaled by, so the top-k is unmoved.
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    y_out = y;
                    pooled[std::size_t(b) * D + d] = y;
                    if (pos == 0) dead[d] = y;
                    else {
                        dead_val = dead[d];
                        pooled[std::size_t(b + 1) * D + d] = dead_val;
                    }
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
#if defined(STRATA_HIP_GFX906)
                if constexpr (E12_MODE != 0) {
                    if (pooled_q8 != nullptr && pooled_q8_meta != nullptr) {
                        const int b = pos / R;
                        gfx906_e12::quantize_dispatch_cta_w64<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta,
                                                                        std::size_t(b), e12_sm);
                        if (pos != 0) {
                            gfx906_e12::quantize_dispatch_cta_w64<E12_MODE>(dead_val, d, pooled_q8, pooled_q8_meta,
                                                                            std::size_t(b + 1), e12_sm);
                        }
                    }
                }
#else
                (void) y_out; (void) dead_val; (void) pooled_q8; (void) pooled_q8_meta;
#endif
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}
template <bool TAB>
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}
template <bool TAB>
__global__ void append_groups(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_stride,
                              int pos_base, const float* __restrict__ gamma, float epsilon, QsaIndexerGroups grp,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= grp.n) return;
    if (grp.tail_snap[gi] != nullptr) {
        const int d = threadIdx.x;
        if (d < D) {
            float* dst = grp.tail_snap[gi];
            const float* src = grp.tail[gi];
#pragma unroll
            for (int j = 0; j < R - 1; ++j) dst[j * D + d] = src[j * D + d];
        }
        __syncthreads();
    }
    const std::size_t f = (std::size_t) grp.first[gi];
    const int32_t* grp_mtab = mtab != nullptr ? (mtab + (std::size_t) grp.mtab_off[gi]) : nullptr;
    append_body<TAB>(raw + f * D, pos_dev + f * (std::size_t) pos_stride, pos_stride, grp.ntok[gi], pos_base, gamma,
                     epsilon, grp.tail[gi], grp.dead[gi], grp.pooled[gi], grp.block_pos[gi], grp.max_cells[gi],
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, grp_mtab, rt);
}
template <bool TAB>
__global__ void commit_groups(const float* __restrict__ raw, int pos_base, const float* __restrict__ gamma,
                              float epsilon, QsaIndexerCommitGroups grp, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= grp.n) return;
    if (grp.tail_src[gi] != nullptr) {
        const int d = threadIdx.x;
        if (d < D) {
            float* dst = grp.tail[gi];
            const float* src = grp.tail_src[gi];
#pragma unroll
            for (int j = 0; j < R - 1; ++j) dst[j * D + d] = src[j * D + d];
        }
        __syncthreads();
    }
    const std::size_t f = (std::size_t) grp.first[gi];
    const int32_t* grp_mtab = mtab != nullptr ? (mtab + (std::size_t) grp.mtab_off[gi]) : nullptr;
    append_body<TAB>(raw + f * D, grp.pos_dev[gi], 1, grp.ntok[gi], pos_base, gamma,
                     epsilon, grp.tail[gi], grp.dead[gi], grp.pooled[gi], grp.block_pos[gi], grp.max_cells[gi],
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, grp_mtab, rt);
}
// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body
template <bool TAB>
__global__ void append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt);
}
#if defined(STRATA_HIP_GFX906)
template <bool TAB, int E12_MODE>
__global__ void append_e12(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                           int pos_stride, int n_steps,
                           int pos_base, const float* __restrict__ gamma, float epsilon,
                           float* __restrict__ tail, float* __restrict__ dead,
                           float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                           int max_cells, float theta_scale, float freq_scale, float corr_low,
                           float corr_high, float ext_factor, float mscale,
                           const int32_t* __restrict__ mtab, RopeTab rt,
                           int8_t* __restrict__ pooled_q8, uint32_t* __restrict__ pooled_q8_meta) {
    append_body<TAB, E12_MODE>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos,
                               max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                               pooled_q8, pooled_q8_meta);
}
template <bool TAB, int E12_MODE>
__global__ void append_groups_e12(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_stride,
                                  int pos_base, const float* __restrict__ gamma, float epsilon, QsaIndexerGroups grp,
                                  E12GroupShadows gsh, float theta_scale, float freq_scale, float corr_low,
                                  float corr_high, float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                                  RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= grp.n) return;
    if (grp.tail_snap[gi] != nullptr) {
        const int d = threadIdx.x;
        if (d < D) {
            float* dst = grp.tail_snap[gi];
            const float* src = grp.tail[gi];
#pragma unroll
            for (int j = 0; j < R - 1; ++j) dst[j * D + d] = src[j * D + d];
        }
        __syncthreads();
    }
    const std::size_t f = (std::size_t) grp.first[gi];
    const int32_t* grp_mtab = mtab != nullptr ? (mtab + (std::size_t) grp.mtab_off[gi]) : nullptr;
    append_body<TAB, E12_MODE>(raw + f * D, pos_dev + f * (std::size_t) pos_stride, pos_stride, grp.ntok[gi], pos_base,
                               gamma, epsilon, grp.tail[gi], grp.dead[gi], grp.pooled[gi], grp.block_pos[gi],
                               grp.max_cells[gi], theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                               grp_mtab, rt, gsh.q8[gi], gsh.meta[gi]);
}
template <bool TAB, int E12_MODE>
__global__ void commit_groups_e12(const float* __restrict__ raw, int pos_base, const float* __restrict__ gamma,
                                  float epsilon, QsaIndexerCommitGroups grp, E12GroupShadows gsh, float theta_scale,
                                  float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                                  const int32_t* __restrict__ mtab, RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= grp.n) return;
    if (grp.tail_src[gi] != nullptr) {
        const int d = threadIdx.x;
        if (d < D) {
            float* dst = grp.tail[gi];
            const float* src = grp.tail_src[gi];
#pragma unroll
            for (int j = 0; j < R - 1; ++j) dst[j * D + d] = src[j * D + d];
        }
        __syncthreads();
    }
    const std::size_t f = (std::size_t) grp.first[gi];
    const int32_t* grp_mtab = mtab != nullptr ? (mtab + (std::size_t) grp.mtab_off[gi]) : nullptr;
    append_body<TAB, E12_MODE>(raw + f * D, grp.pos_dev[gi], 1, grp.ntok[gi], pos_base, gamma, epsilon, grp.tail[gi],
                               grp.dead[gi], grp.pooled[gi], grp.block_pos[gi], grp.max_cells[gi], theta_scale,
                               freq_scale, corr_low, corr_high, ext_factor, mscale, grp_mtab, rt, gsh.q8[gi], gsh.meta[gi]);
}
template <bool TAB, int E12_MODE>
__global__ void append_layers_e12(const float* __restrict__ raw0, long long raw_stride,
                                  const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps, int pos_base,
                                  float epsilon, QsaIndexerLayers L, E12LayerShadows lsh, int max_cells,
                                  float theta_scale, float freq_scale, float corr_low, float corr_high,
                                  float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB, E12_MODE>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i],
                               epsilon, tail, L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale,
                               freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, lsh.q8[i], lsh.meta[i]);
}
#endif
// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // The same rotation the single append applies, rope_scaling.hpp's helper shared: under none this is
        // today's cosf/sinf; under linear/YaRN the pooled keys move with the cache's K, and the spare's zero
        // angle carries the mscale magnitude through cos(0) exactly as the single append's does.
        float c, s;
        if (!(TAB && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
template <bool TAB, int E12_MODE = 0>
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                             const int32_t* __restrict__ mtab, RopeTab rt,
                             int8_t* __restrict__ pooled_q8 = nullptr,
                             uint32_t* __restrict__ pooled_q8_meta = nullptr) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
#if defined(STRATA_HIP_GFX906)
    __shared__ typename std::conditional<(E12_MODE != 0), gfx906_e12::E12QuantSmemW64, int>::type e12_sm;
#endif
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    if (d < D) {
        y_out = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                  mtab, true, rt);
        pooled[d] = y_out;
        dead[d] = y_out;
    }
#if defined(STRATA_HIP_GFX906)
    if constexpr (E12_MODE != 0) {
        if (pooled_q8 != nullptr && pooled_q8_meta != nullptr) {
            gfx906_e12::quantize_dispatch_cta_w64<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta, 0, e12_sm);
        }
    }
#else
    (void) y_out; (void) pooled_q8; (void) pooled_q8_meta;
#endif
}
template <bool TAB, int E12_MODE = 0>
__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt,
                              int8_t* __restrict__ pooled_q8 = nullptr,
                              uint32_t* __restrict__ pooled_q8_meta = nullptr) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
#if defined(STRATA_HIP_GFX906)
    __shared__ typename std::conditional<(E12_MODE != 0), gfx906_e12::E12QuantSmemW64, int>::type e12_sm;
#endif
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    float dead_val = 0.0f;
    if (d < D) {
        const int rope_pos = pos_base + R * (int) b;
        y_out = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                  ext_factor, mscale, mtab, false, rt);
        pooled[std::size_t(b) * D + d] = y_out;
        if (b == last_block) {
            dead_val = dead[d];
            pooled[std::size_t(b + 1) * D + d] = dead_val;
            if (d == 0) *block_pos = rope_pos;
        }
    }
#if defined(STRATA_HIP_GFX906)
    if constexpr (E12_MODE != 0) {
        if (pooled_q8 != nullptr && pooled_q8_meta != nullptr) {
            gfx906_e12::quantize_dispatch_cta_w64<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta, std::size_t(b), e12_sm);
            if (b == last_block) {
                gfx906_e12::quantize_dispatch_cta_w64<E12_MODE>(dead_val, d, pooled_q8, pooled_q8_meta,
                                                                std::size_t(b + 1), e12_sm);
            }
        }
    }
#else
    (void) y_out; (void) dead_val; (void) pooled_q8; (void) pooled_q8_meta;
#endif
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream,
                                     int64_t mtab_off) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,std::size_t(max_cells/R+1)*D*4},{b.block_pos,4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const RopeTab rt = rope_table_for(scaling);
    const int32_t* mtab = mrope_table();
    if (mtab != nullptr && mtab_off > 0) mtab += mtab_off;
#if defined(STRATA_HIP_GFX906)
    E12PooledShadow sh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    if (e12_mode != e12_decode::kE12ModeOff && e12_decode_lookup_pooled(b.pooled, sh)) {
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_e12<true, e12_decode::kE12ModeFp16><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt,sh.q8,sh.meta);
            else
                append_e12<false, e12_decode::kE12ModeFp16><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt,sh.q8,sh.meta);
        } else {
            if (rt.cos != nullptr)
                append_e12<true, e12_decode::kE12ModeInt8><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt,sh.q8,sh.meta);
            else
                append_e12<false, e12_decode::kE12ModeInt8><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt,sh.q8,sh.meta);
        }
    } else
#endif
    if (rt.cos != nullptr)
        append<true><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt);
    else
        append<false><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mtab,rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],std::size_t(max_cells/R+1)*D*4},{layers.block_pos[i],4}};
        for (const auto& span : spans) validate(span);
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_HIP_GFX906)
    bool any_e12 = false;
    E12LayerShadows lsh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    if (e12_mode != e12_decode::kE12ModeOff) {
        for (int i = 0; i < n_layers; ++i) {
            E12PooledShadow sh{};
            if (e12_decode_lookup_pooled(layers.pooled[i], sh)) {
                lsh.q8[i] = sh.q8;
                lsh.meta[i] = sh.meta;
                any_e12 = true;
            }
        }
    }
    if (any_e12) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_layers_e12<true, e12_decode::kE12ModeFp16><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
            else
                append_layers_e12<false, e12_decode::kE12ModeFp16><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
        } else {
            if (rt.cos != nullptr)
                append_layers_e12<true, e12_decode::kE12ModeInt8><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
            else
                append_layers_e12<false, e12_decode::kE12ModeInt8><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
        }
    } else
#endif
    if (rt.cos != nullptr)
        append_layers<true><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    else
        append_layers<false><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_groups(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                                      int32_t pos_base, const float* gamma, float epsilon,
                                      const QsaIndexerGroups& groups, const QsaShapes& s,
                                      const RopeScaling& scaling, void* stream) {
    if (groups.n <= 0) return;
    if (!stream || groups.n > kWindowMaxT || !raw || !relative_pos_device || !gamma || s.idx_dim != D ||
        s.idx_block != R || s.n_rot != ROT || pos_base < 0 || pos_base % R || !std::isfinite(epsilon) ||
        epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (groups): bad geometry, group count or parameters");
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.tail[i] || !groups.dead[i] || !groups.pooled[i] || !groups.block_pos[i] ||
            groups.ntok[i] < 1 || groups.max_cells[i] < 1)
            throw std::invalid_argument("native QSA indexer (groups): invalid group descriptor");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_HIP_GFX906)
    bool any_e12 = false;
    E12GroupShadows gsh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    if (e12_mode != e12_decode::kE12ModeOff) {
        for (int i = 0; i < groups.n; ++i) {
            E12PooledShadow sh{};
            if (e12_decode_lookup_pooled(groups.pooled[i], sh)) {
                gsh.q8[i] = sh.q8;
                gsh.meta[i] = sh.meta;
                any_e12 = true;
            }
        }
    }
    if (any_e12) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_groups_e12<true, e12_decode::kE12ModeFp16><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
                    gamma, epsilon, groups, gsh, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                    mrope_table(), rt);
            else
                append_groups_e12<false, e12_decode::kE12ModeFp16><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
                    gamma, epsilon, groups, gsh, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                    mrope_table(), rt);
        } else {
            if (rt.cos != nullptr)
                append_groups_e12<true, e12_decode::kE12ModeInt8><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
                    gamma, epsilon, groups, gsh, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                    mrope_table(), rt);
            else
                append_groups_e12<false, e12_decode::kE12ModeInt8><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
                    gamma, epsilon, groups, gsh, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                    mrope_table(), rt);
        }
    } else
#endif
    if (rt.cos != nullptr)
        append_groups<true><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
            gamma, epsilon, groups, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt);
    else
        append_groups<false><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, relative_pos_device, pos_stride, pos_base,
            gamma, epsilon, groups, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_commit_groups(const float* raw, int32_t pos_base, const float* gamma, float epsilon,
                                      const QsaIndexerCommitGroups& groups, const QsaShapes& s,
                                      const RopeScaling& scaling, void* stream) {
    if (groups.n <= 0) return;
    if (!stream || groups.n > kWindowMaxT || !raw || !gamma || s.idx_dim != D ||
        s.idx_block != R || s.n_rot != ROT || pos_base < 0 || pos_base % R || !std::isfinite(epsilon) ||
        epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (commit groups): bad geometry, group count or parameters");
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.tail[i] || !groups.dead[i] || !groups.pooled[i] || !groups.block_pos[i] ||
            !groups.pos_dev[i] || groups.ntok[i] < 1 || groups.max_cells[i] < 1)
            throw std::invalid_argument("native QSA indexer (commit groups): invalid group descriptor");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_HIP_GFX906)
    bool any_e12 = false;
    E12GroupShadows gsh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    if (e12_mode != e12_decode::kE12ModeOff) {
        for (int i = 0; i < groups.n; ++i) {
            E12PooledShadow sh{};
            if (e12_decode_lookup_pooled(groups.pooled[i], sh)) {
                gsh.q8[i] = sh.q8;
                gsh.meta[i] = sh.meta;
                any_e12 = true;
            }
        }
    }
    if (any_e12) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                commit_groups_e12<true, e12_decode::kE12ModeFp16><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups, gsh,
                    theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
            else
                commit_groups_e12<false, e12_decode::kE12ModeFp16><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups, gsh,
                    theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
        } else {
            if (rt.cos != nullptr)
                commit_groups_e12<true, e12_decode::kE12ModeInt8><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups, gsh,
                    theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
            else
                commit_groups_e12<false, e12_decode::kE12ModeInt8><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups, gsh,
                    theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
        }
    } else
#endif
    if (rt.cos != nullptr)
        commit_groups<true><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        commit_groups<false><<<(unsigned) groups.n, THREADS, 0, st>>>(raw, pos_base, gamma, epsilon, groups,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream,
                               int64_t mtab_off) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream, mtab_off);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    {   // #5822: the failed predicate and its values, not one text for seven causes (qsa_batch_check.hpp)
        QsaBatchArgs ca;
        ca.has_stream = stream != nullptr;
        ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot;
        ca.want_dim = D; ca.want_block = R; ca.want_rot = ROT;
        ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
        ca.rope_problem = rope_scaling_invalid(scaling);
        const std::string why = qsa_batch_problem(ca);
        if (!why.empty()) throw std::invalid_argument(why);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
#if defined(STRATA_HIP_GFX906)
    E12PooledShadow sh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    const bool use_e12 = e12_mode != e12_decode::kE12ModeOff && e12_decode_lookup_pooled(b.pooled, sh);
#endif
    if (p0 == 0) {
#if defined(STRATA_HIP_GFX906)
        if (use_e12) {
            if (e12_mode == e12_decode::kE12ModeFp16) {
                if (rt.cos != nullptr)
                    append_first<true, e12_decode::kE12ModeFp16><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                        fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
                else
                    append_first<false, e12_decode::kE12ModeFp16><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                         fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
            } else {
                if (rt.cos != nullptr)
                    append_first<true, e12_decode::kE12ModeInt8><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                        fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
                else
                    append_first<false, e12_decode::kE12ModeInt8><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                         fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
            }
        } else
#endif
        if (rt.cos != nullptr)
            append_first<true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                      fsf, cl, ch, ef, ms, mtab, rt);
        else
            append_first<false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                       fsf, cl, ch, ef, ms, mtab, rt);
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
#if defined(STRATA_HIP_GFX906)
    if (use_e12 && hi >= first) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_blocks<true, e12_decode::kE12ModeFp16><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
            else
                append_blocks<false, e12_decode::kE12ModeFp16><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
        } else {
            if (rt.cos != nullptr)
                append_blocks<true, e12_decode::kE12ModeInt8><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
            else
                append_blocks<false, e12_decode::kE12ModeInt8><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta);
        }
    } else
#endif
    if (hi >= first && rt.cos != nullptr)
        append_blocks<true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    else if (hi >= first)
        append_blocks<false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

namespace {
struct E12ShadowEntry {
    const float* pooled = nullptr;
    E12PooledShadow shadow{};
};
struct E12ShadowRegistry {
    std::mutex mu;
    std::vector<E12ShadowEntry> entries;
};
E12ShadowRegistry& e12_shadow_registry() {
    static E12ShadowRegistry* reg = new E12ShadowRegistry;
    return *reg;
}
} // namespace

void e12_decode_register_pooled(const float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, bool host_fp32) {
    if (pooled == nullptr || q8 == nullptr || meta == nullptr || rows <= 0) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.entries) {
        if (e.pooled == pooled) {
            e.shadow = {q8, meta, rows, host_fp32};
            return;
        }
    }
    reg.entries.push_back({pooled, {q8, meta, rows, host_fp32}});
}

void e12_decode_unregister_pooled(const float* pooled) {
    if (pooled == nullptr) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (std::size_t i = 0; i < reg.entries.size(); ++i) {
        if (reg.entries[i].pooled == pooled) {
            reg.entries[i] = reg.entries.back();
            reg.entries.pop_back();
            return;
        }
    }
}

bool e12_decode_lookup_pooled(const float* pooled, E12PooledShadow& out) {
    if (pooled == nullptr) return false;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& e : reg.entries) {
        if (e.pooled == pooled) {
            out = e.shadow;
            return out.q8 != nullptr && out.meta != nullptr && out.rows > 0;
        }
    }
    return false;
}

void e12_decode_quantize_pooled_rows(const float* pooled, int8_t* q8, uint32_t* meta,
                                     int64_t row_begin, int64_t row_count, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (pooled == nullptr || q8 == nullptr || meta == nullptr || row_begin < 0 || row_count <= 0) return;
    const unsigned grid = (unsigned) (row_count < 65535 ? row_count : 65535);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (e12_decode::e12_decode_fp16_enabled()) {
        gfx906_e12::gfx906_e12_quantize_rows_kernel<e12_decode::kE12ModeFp16><<<grid, 128, 0, cs>>>(
            pooled, q8, meta, row_begin, row_count);
    } else {
        gfx906_e12::gfx906_e12_quantize_rows_kernel<e12_decode::kE12ModeInt8><<<grid, 128, 0, cs>>>(
            pooled, q8, meta, row_begin, row_count);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
#else
    (void) pooled; (void) q8; (void) meta; (void) row_begin; (void) row_count; (void) stream;
#endif
}

void e12_decode_zero_pooled(float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (rows <= 0 || (pooled == nullptr && q8 == nullptr && meta == nullptr)) return;
    const int64_t blocks = (rows + 7) / 8;
    const unsigned grid = (unsigned) (blocks < 256 ? (blocks > 0 ? blocks : 1) : 256);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (e12_decode::e12_decode_fp16_enabled()) {
        gfx906_e12::gfx906_e12_zero_pooled_kernel<true><<<grid, 256, 0, cs>>>(pooled, q8, meta, rows);
    } else {
        gfx906_e12::gfx906_e12_zero_pooled_kernel<false><<<grid, 256, 0, cs>>>(pooled, q8, meta, rows);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
#else
    (void) pooled; (void) q8; (void) meta; (void) rows; (void) stream;
#endif
}
} // namespace strata::kernels
