#pragma once
// gfx906_nc_wide_res.cuh — NemoChonk-95B 3-Stream Wide Residual, RMSNorm & ClampedReLU2.
//
// Exact parity with Mistral5-NemoChonk-Preview:
//   - wide_residual.py:
//       write:     w[s]   = 2 * sigmoid(write_logit[s])
//                  ret[s] = 1 - max_forget * sigmoid(-retention_logit[s])   (max_forget=0.1)
//                  R_new[t, s, c] = R[t, s, c] * ret[s] + (update[t, c] + extra[t, c]) * w[s]
//       read:      f[s]   = sigmoid(read_logit[s])
//                  mix[t, c] = sum_{s=0..2} f[s] * R[t, s, c]
//       rmsnorm:   y[t, c] = mix[t, c] * rsqrt(mean(mix^2) + eps) * weight[c]  (eps=1e-5)
//   - mlp.py:
//       ClampedReLU2(x, clamp_scale=16.0):
//                  y = max(0, clamp_scale * tanh(x / clamp_scale))^2
//
// All kernels are Wave64 native with 0 B VGPR/SGPR spill and 0 B scratch on gfx906.

#include "gfx906_nc_common.cuh"

namespace nc {

// ============================================================================
// 1. Embedding Lookup -> Broadcast into 3 FP32 Wide Residual Streams
//    Matches model.py: residual_streams = embed(input_ids).float().repeat(1, 3)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void nc_embed_to_wide_bf16_kernel(
    const uint16_t* __restrict__ embed_bf16,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ streams,
    int T, int dim, int num_streams) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int tok = token_ids[t];
    const uint16_t* src = embed_bf16 + std::size_t(tok) * std::size_t(dim);
    float* dst_row = streams + std::size_t(t) * std::size_t(num_streams) * std::size_t(dim);
    for (int c = tid; c < dim; c += 256) {
        const float v = nc_bf16_to_f32(src[c]);
        for (int s = 0; s < num_streams; ++s) {
            dst_row[std::size_t(s) * std::size_t(dim) + c] = v;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void nc_embed_to_wide_q80_kernel(
    const NcQ80Block* __restrict__ embed_q80,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ streams,
    int T, int dim, int num_streams) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int tok = token_ids[t];
    const int nb = dim >> 5;
    const NcQ80Block* src = embed_q80 + std::size_t(tok) * std::size_t(nb);
    float* dst_row = streams + std::size_t(t) * std::size_t(num_streams) * std::size_t(dim);
    for (int c = tid; c < dim; c += 256) {
        const int kb = c >> 5;
        const int j = c & 31;
        const float v = nc_half_bits_to_f32(src[kb].d) * float(src[kb].qs[j]);
        for (int s = 0; s < num_streams; ++s) {
            dst_row[std::size_t(s) * std::size_t(dim) + c] = v;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void nc_embed_to_wide_f32_kernel(
    const float* __restrict__ embed_f32,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ streams,
    int T, int dim, int num_streams) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int tok = token_ids[t];
    const float* src = embed_f32 + std::size_t(tok) * std::size_t(dim);
    float* dst_row = streams + std::size_t(t) * std::size_t(num_streams) * std::size_t(dim);
    for (int c = tid; c < dim; c += 256) {
        const float v = src[c];
        for (int s = 0; s < num_streams; ++s) {
            dst_row[std::size_t(s) * std::size_t(dim) + c] = v;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void nc_bf16_rows_to_wide_kernel(
    const uint16_t* __restrict__ rows_bf16,
    float* __restrict__ streams,
    int T, int dim, int num_streams) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const uint16_t* src = rows_bf16 + std::size_t(t) * std::size_t(dim);
    float* dst_row = streams + std::size_t(t) * std::size_t(num_streams) * std::size_t(dim);
    for (int c = tid; c < dim; c += 256) {
        const float v = nc_bf16_to_f32(src[c]);
        for (int s = 0; s < num_streams; ++s) {
            dst_row[std::size_t(s) * std::size_t(dim) + c] = v;
        }
    }
}

inline void nc_bf16_rows_to_wide_streams(
    const uint16_t* rows_bf16, float* streams,
    int T, int dim, hipStream_t st, int num_streams = NC_NUM_RESIDUALS) {
    if (T <= 0) return;
    nc_bf16_rows_to_wide_kernel<<<unsigned(T), 256, 0, st>>>(rows_bf16, streams, T, dim, num_streams);
}

inline void nc_embed_to_wide_bf16(
    const uint16_t* embed_bf16, const int32_t* token_ids, float* streams,
    int T, int dim, hipStream_t st, int num_streams = NC_NUM_RESIDUALS) {
    if (T <= 0) return;
    nc_embed_to_wide_bf16_kernel<<<unsigned(T), 256, 0, st>>>(embed_bf16, token_ids, streams, T, dim, num_streams);
}

inline void nc_embed_to_wide_q80(
    const NcQ80Block* embed_q80, const int32_t* token_ids, float* streams,
    int T, int dim, hipStream_t st, int num_streams = NC_NUM_RESIDUALS) {
    if (T <= 0) return;
    nc_embed_to_wide_q80_kernel<<<unsigned(T), 256, 0, st>>>(embed_q80, token_ids, streams, T, dim, num_streams);
}

inline void nc_embed_to_wide_f32(
    const float* embed_f32, const int32_t* token_ids, float* streams,
    int T, int dim, hipStream_t st, int num_streams = NC_NUM_RESIDUALS) {
    if (T <= 0) return;
    nc_embed_to_wide_f32_kernel<<<unsigned(T), 256, 0, st>>>(embed_f32, token_ids, streams, T, dim, num_streams);
}

// ============================================================================
// 2. Standalone Wide Residual Write (when no immediate read is fused)
// ============================================================================
template <bool HAS_EXTRA>
__launch_bounds__(256, 4)
__global__ void nc_wide_res_write_kernel(
    float* __restrict__ streams,          // [T, 3, dim] in-place (or read)
    float* __restrict__ new_streams,      // [T, 3, dim] (may alias streams)
    const float* __restrict__ update,     // [T, dim]
    const float* __restrict__ extra,      // [T, dim] or nullptr
    const float* __restrict__ write_logit,     // [3]
    const float* __restrict__ retention_logit, // [3]
    float max_forget, int T, int dim) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);

    const float w0 = 2.0f * nc_sigmoid(write_logit[0]);
    const float w1 = 2.0f * nc_sigmoid(write_logit[1]);
    const float w2 = 2.0f * nc_sigmoid(write_logit[2]);
    const float r0 = 1.0f - max_forget * nc_sigmoid(-retention_logit[0]);
    const float r1 = 1.0f - max_forget * nc_sigmoid(-retention_logit[1]);
    const float r2 = 1.0f - max_forget * nc_sigmoid(-retention_logit[2]);

    const std::size_t row_off = std::size_t(t) * std::size_t(dim);
    const float* s_in  = streams     + row_off * 3u;
    float*       s_out = new_streams + row_off * 3u;
    const float* up    = update      + row_off;
    const float* ex    = HAS_EXTRA ? (extra + row_off) : nullptr;

    for (int c = tid; c < dim; c += 256) {
        float u = up[c];
        if constexpr (HAS_EXTRA) u += ex[c];
        s_out[0u * dim + c] = fmaf(u, w0, s_in[0u * dim + c] * r0);
        s_out[1u * dim + c] = fmaf(u, w1, s_in[1u * dim + c] * r1);
        s_out[2u * dim + c] = fmaf(u, w2, s_in[2u * dim + c] * r2);
    }
}

inline void nc_wide_res_write(
    float* streams, float* new_streams,
    const float* update, const float* extra,
    const float* write_logit, const float* retention_logit,
    int T, int dim, hipStream_t st, float max_forget = NC_MAX_FORGET) {
    if (T <= 0) return;
    if (!new_streams) new_streams = streams;
    if (extra) {
        nc_wide_res_write_kernel<true><<<unsigned(T), 256, 0, st>>>(
            streams, new_streams, update, extra, write_logit, retention_logit, max_forget, T, dim);
    } else {
        nc_wide_res_write_kernel<false><<<unsigned(T), 256, 0, st>>>(
            streams, new_streams, update, nullptr, write_logit, retention_logit, max_forget, T, dim);
    }
}

// ============================================================================
// 3. Fused Wide-Residual Write + Up to 2 Reads + RMSNorm(1e-5) + Optional Q8
//
//    Specialized fast path for dim == 3072 (12 contiguous Q8 blocks per 32-lane
//    half-wave = 12 floats/thread, 100% register-resident, 32 B LDS, 0 B spill!).
//    Each 32-lane half-wave owns 12 blocks (stride 256 = 8 * 32), so in-register
//    nc_wave_max32_dpp quantizes directly to NcQ8Act / NcQ80Block with ZERO LDS!
// ============================================================================
template <bool DO_WRITE, bool HAS_EXTRA, bool DO_READ2, bool W_BF16, bool ROUND_MIX_BF16>
__launch_bounds__(512, 2)
__global__ void nc_wide_res_fused_3072_kernel(
    float* __restrict__ streams,          // [T, 3, 3072] (updated in-place if DO_WRITE)
    const float* __restrict__ update,     // [T, 3072]
    const float* __restrict__ extra,      // [T, 3072]
    const float* __restrict__ write_logit,     // [3]
    const float* __restrict__ retention_logit, // [3]
    float max_forget,
    // Read 1 (always active):
    const float* __restrict__ read_logit1,     // [3]
    const void*  __restrict__ norm_w1,         // [3072] F32 or BF16
    float eps1,
    float*       __restrict__ out1_f32,        // [T, 3072] or nullptr
    NcQ8Act*     __restrict__ out1_q8act,      // [T, 96]   or nullptr
    NcQ80Block*  __restrict__ out1_q80,        // [T, 96]   or nullptr
    // Read 2 (active if DO_READ2 — e.g. Shortcut MoE reader):
    const float* __restrict__ read_logit2,     // [3]
    const void*  __restrict__ norm_w2,         // [3072] F32 or BF16
    float eps2,
    float*       __restrict__ out2_f32,        // [T, 3072] or nullptr
    NcQ8Act*     __restrict__ out2_q8act,      // [T, 96]   or nullptr
    NcQ80Block*  __restrict__ out2_q80,        // [T, 96]   or nullptr
    int T) {
    constexpr int DIM   = 3072;
    constexpr int ITERS = 6; // 512 threads * 6 = 3072; 16 half-waves * 6 = 96 blocks of 32

    __shared__ float s_wsum1[8];
    __shared__ float s_wsum2[8];

    const int t = int(blockIdx.x);
    if (t >= T) return;

    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int wave   = nc_readfirstlane_i32(tid >> 6); // 0..7
    const int hwave  = tid >> 5;                       // 0..15
    const int l32    = tid & 31;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float r0 = 1.0f, r1 = 1.0f, r2 = 1.0f;
    if constexpr (DO_WRITE) {
        w0 = 2.0f * nc_sigmoid(write_logit[0]);
        w1 = 2.0f * nc_sigmoid(write_logit[1]);
        w2 = 2.0f * nc_sigmoid(write_logit[2]);
        r0 = 1.0f - max_forget * nc_sigmoid(-retention_logit[0]);
        r1 = 1.0f - max_forget * nc_sigmoid(-retention_logit[1]);
        r2 = 1.0f - max_forget * nc_sigmoid(-retention_logit[2]);
    }

    const float f1_0 = nc_sigmoid(read_logit1[0]);
    const float f1_1 = nc_sigmoid(read_logit1[1]);
    const float f1_2 = nc_sigmoid(read_logit1[2]);

    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if constexpr (DO_READ2) {
        f2_0 = nc_sigmoid(read_logit2[0]);
        f2_1 = nc_sigmoid(read_logit2[1]);
        f2_2 = nc_sigmoid(read_logit2[2]);
    }

    const std::size_t row_off = std::size_t(t) * std::size_t(DIM);
    float*       s_ptr = streams + row_off * 3u;
    const float* u_ptr = DO_WRITE ? (update + row_off) : nullptr;
    const float* e_ptr = (DO_WRITE && HAS_EXTRA) ? (extra + row_off) : nullptr;

    float m1[ITERS];
    float m2[DO_READ2 ? ITERS : 1];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

#pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        const int c = (k * 16 + hwave) * 32 + l32;
        float x0 = s_ptr[0 * DIM + c];
        float x1 = s_ptr[1 * DIM + c];
        float x2 = s_ptr[2 * DIM + c];
        if constexpr (DO_WRITE) {
            float u = u_ptr[c];
            if constexpr (HAS_EXTRA) u += e_ptr[c];
            x0 = fmaf(u, w0, x0 * r0);
            x1 = fmaf(u, w1, x1 * r1);
            x2 = fmaf(u, w2, x2 * r2);
            s_ptr[0 * DIM + c] = x0;
            s_ptr[1 * DIM + c] = x1;
            s_ptr[2 * DIM + c] = x2;
        }
        float v1 = fmaf(f1_2, x2, fmaf(f1_1, x1, f1_0 * x0));
        if constexpr (ROUND_MIX_BF16) v1 = nc_bf16_to_f32(nc_f32_to_bf16(v1));
        m1[k] = v1;
        ss1 = fmaf(v1, v1, ss1);

        if constexpr (DO_READ2) {
            float v2 = fmaf(f2_2, x2, fmaf(f2_1, x1, f2_0 * x0));
            if constexpr (ROUND_MIX_BF16) v2 = nc_bf16_to_f32(nc_f32_to_bf16(v2));
            m2[k] = v2;
            ss2 = fmaf(v2, v2, ss2);
        }
    }

    const float ws1 = nc_wave_sum64_dpp(ss1);
    if (lane64 == 0) s_wsum1[wave] = ws1;
    if constexpr (DO_READ2) {
        const float ws2 = nc_wave_sum64_dpp(ss2);
        if (lane64 == 0) s_wsum2[wave] = ws2;
    }
    __syncthreads();

    const float tot1 = ((s_wsum1[0] + s_wsum1[1]) + (s_wsum1[2] + s_wsum1[3]))
                     + ((s_wsum1[4] + s_wsum1[5]) + (s_wsum1[6] + s_wsum1[7]));
    const float inv_rms1 = rsqrtf(tot1 * (1.0f / float(DIM)) + eps1);
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ2) {
        const float tot2 = ((s_wsum2[0] + s_wsum2[1]) + (s_wsum2[2] + s_wsum2[3]))
                         + ((s_wsum2[4] + s_wsum2[5]) + (s_wsum2[6] + s_wsum2[7]));
        inv_rms2 = rsqrtf(tot2 * (1.0f / float(DIM)) + eps2);
    }

    const std::size_t q_row = std::size_t(t) * std::size_t(DIM >> 5);
    const bool do_f1 = (out1_f32 != nullptr);
    const bool do_a1 = (out1_q8act != nullptr);
    const bool do_q1 = (out1_q80 != nullptr);

#pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        const int blk = k * 16 + hwave;
        const int c = blk * 32 + l32;
        float nw1;
        if constexpr (W_BF16) {
            nw1 = nc_bf16_to_f32(reinterpret_cast<const uint16_t*>(norm_w1)[c]);
        } else {
            nw1 = reinterpret_cast<const float*>(norm_w1)[c];
        }
        float y1 = m1[k] * inv_rms1 * nw1;
        if constexpr (ROUND_MIX_BF16) y1 = nc_bf16_to_f32(nc_f32_to_bf16(y1));
        if (do_f1) out1_f32[row_off + c] = y1;
        if (do_a1 || do_q1) {
            nc_quant32_to_q8act_and_q80(
                y1, lane64,
                do_a1 ? (out1_q8act + q_row + blk) : nullptr,
                do_q1 ? (out1_q80   + q_row + blk) : nullptr);
        }
    }

    if constexpr (DO_READ2) {
        const bool do_f2 = (out2_f32 != nullptr);
        const bool do_a2 = (out2_q8act != nullptr);
        const bool do_q2 = (out2_q80 != nullptr);
#pragma unroll
        for (int k = 0; k < ITERS; ++k) {
            const int blk = k * 16 + hwave;
            const int c = blk * 32 + l32;
            float nw2;
            if constexpr (W_BF16) {
                nw2 = nc_bf16_to_f32(reinterpret_cast<const uint16_t*>(norm_w2)[c]);
            } else {
                nw2 = reinterpret_cast<const float*>(norm_w2)[c];
            }
            float y2 = m2[k] * inv_rms2 * nw2;
            if constexpr (ROUND_MIX_BF16) y2 = nc_bf16_to_f32(nc_f32_to_bf16(y2));
            if (do_f2) out2_f32[row_off + c] = y2;
            if (do_a2 || do_q2) {
                nc_quant32_to_q8act_and_q80(
                    y2, lane64,
                    do_a2 ? (out2_q8act + q_row + blk) : nullptr,
                    do_q2 ? (out2_q80   + q_row + blk) : nullptr);
            }
        }
    }
}

struct NcWideReadSpec {
    const float* read_logit = nullptr; // [3] FP32
    const void*  norm_w     = nullptr; // [dim] FP32 or BF16 (set norm_w_bf16 accordingly)
    float        eps        = NC_NORM_EPS;
    float*       out_f32    = nullptr; // optional [T, dim]
    NcQ8Act*     out_q8act  = nullptr; // optional [T, dim/32]
    NcQ80Block*  out_q80    = nullptr; // optional [T, dim/32]
};

struct NcWideWriteSpec {
    const float* update          = nullptr; // [T, dim] FP32 (nullptr => read-only)
    const float* extra_update    = nullptr; // optional [T, dim] FP32 (e.g. routed_out + shared_out)
    const float* write_logit     = nullptr; // [3] FP32
    const float* retention_logit = nullptr; // [3] FP32
    float        max_forget      = NC_MAX_FORGET;
};

// Host launcher for fused wide-residual write + 1 or 2 reads + RMSNorm + optional Q8 quant.
// dim must be 3072 (NemoChonk hidden size). Set norm_w_bf16=true if norm weights are BF16.
template <bool W_BF16 = false, bool ROUND_MIX_BF16 = false>
inline void nc_wide_res_write_read_rmsnorm(
    float* streams, int T,
    const NcWideWriteSpec& wr,
    const NcWideReadSpec& rd1,
    const NcWideReadSpec* rd2,
    hipStream_t st) {
    if (T <= 0) return;
    const bool do_write  = (wr.update != nullptr);
    const bool has_extra = (do_write && wr.extra_update != nullptr);
    const bool do_read2  = (rd2 != nullptr && rd2->read_logit != nullptr);

    NcWideReadSpec dummy_rd2{};
    const NcWideReadSpec& r2 = do_read2 ? *rd2 : dummy_rd2;

#define NC_LAUNCH_WR(DW, HE, DR2)                                                                     \
    nc_wide_res_fused_3072_kernel<DW, HE, DR2, W_BF16, ROUND_MIX_BF16><<<unsigned(T), 512, 0, st>>>(  \
        streams, wr.update, wr.extra_update, wr.write_logit, wr.retention_logit, wr.max_forget,       \
        rd1.read_logit, rd1.norm_w, rd1.eps, rd1.out_f32, rd1.out_q8act, rd1.out_q80,                 \
        r2.read_logit,  r2.norm_w,  r2.eps,  r2.out_f32,  r2.out_q8act,  r2.out_q80, T)

    if (!do_write) {
        if (!do_read2) { NC_LAUNCH_WR(false, false, false); }
        else           { NC_LAUNCH_WR(false, false, true);  }
    } else if (!has_extra) {
        if (!do_read2) { NC_LAUNCH_WR(true,  false, false); }
        else           { NC_LAUNCH_WR(true,  false, true);  }
    } else {
        if (!do_read2) { NC_LAUNCH_WR(true,  true,  false); }
        else           { NC_LAUNCH_WR(true,  true,  true);  }
    }
#undef NC_LAUNCH_WR
}

// ============================================================================
// 4. General Standalone RMSNorm (+ Optional Q8Act / Q8_0 Quant)
//    Used by MTP (mtp_norm_e, mtp_norm_h, mtp_norm) and Latent MoE (dim=768).
//    Supports any dim % 32 == 0, 0 B spill.
// ============================================================================
template <bool W_BF16>
__launch_bounds__(256, 4)
__global__ void nc_rmsnorm_kernel(
    const float* __restrict__ x,
    const void*  __restrict__ weight,
    float*       __restrict__ out_f32,
    NcQ8Act*     __restrict__ out_q8act,
    NcQ80Block*  __restrict__ out_q80,
    int T, int dim, float eps) {
    __shared__ float s_wsum[4];
    const int t = int(blockIdx.x);
    if (t >= T) return;

    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int wave   = nc_readfirstlane_i32(tid >> 6);
    const int hwave  = tid >> 5;
    const int l32    = tid & 31;
    const int nb     = dim >> 5;

    const float* x_row = x + std::size_t(t) * std::size_t(dim);
    float ss = 0.0f;
    for (int blk = hwave; blk < nb; blk += 8) {
        const float v = x_row[blk * 32 + l32];
        ss = fmaf(v, v, ss);
    }
    const float ws = nc_wave_sum64_dpp(ss);
    if (lane64 == 0) s_wsum[wave] = ws;
    __syncthreads();

    const float inv_rms = rsqrtf(((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) / float(dim) + eps);
    float* y_row = out_f32 ? (out_f32 + std::size_t(t) * std::size_t(dim)) : nullptr;
    NcQ8Act*    a_row = out_q8act ? (out_q8act + std::size_t(t) * std::size_t(nb)) : nullptr;
    NcQ80Block* q_row = out_q80   ? (out_q80   + std::size_t(t) * std::size_t(nb)) : nullptr;

    for (int blk = hwave; blk < nb; blk += 8) {
        const int c = blk * 32 + l32;
        float nw;
        if constexpr (W_BF16) {
            nw = nc_bf16_to_f32(reinterpret_cast<const uint16_t*>(weight)[c]);
        } else {
            nw = reinterpret_cast<const float*>(weight)[c];
        }
        const float y = x_row[c] * inv_rms * nw;
        if (y_row) y_row[c] = y;
        if (a_row || q_row) {
            nc_quant32_to_q8act_and_q80(y, lane64, a_row ? (a_row + blk) : nullptr, q_row ? (q_row + blk) : nullptr);
        }
    }
}

inline void nc_rmsnorm(
    const float* x, const void* weight, bool weight_is_bf16,
    float* out_f32, NcQ8Act* out_q8act, NcQ80Block* out_q80,
    int T, int dim, float eps, hipStream_t st) {
    if (T <= 0) return;
    if (weight_is_bf16) {
        nc_rmsnorm_kernel<true><<<unsigned(T), 256, 0, st>>>(x, weight, out_f32, out_q8act, out_q80, T, dim, eps);
    } else {
        nc_rmsnorm_kernel<false><<<unsigned(T), 256, 0, st>>>(x, weight, out_f32, out_q8act, out_q80, T, dim, eps);
    }
}

// ============================================================================
// 5. Fused ClampedReLU2(clamp_scale=16.0) + Optional Q8Act / Q8_0 Quantize
//    Matches mlp.py: relu(clamp_scale * tanh(x / clamp_scale))^2
//    0 B LDS, 0 B spill, handles Dense FFN (12288) & Shared/Routed Experts (4096).
// ============================================================================
template <bool WRITE_F32, bool WRITE_ACT, bool WRITE_Q80, bool U8_NONNEG = false>
__launch_bounds__(256, 4)
__global__ void nc_clamped_relu2_q8_kernel(
    const float* __restrict__ x,
    float*       __restrict__ out_f32,
    NcQ8Act*     __restrict__ out_act,
    NcQ80Block*  __restrict__ out_q80,
    int64_t num_blocks,
    float clamp_scale, float inv_clamp_scale) {
    const int tid    = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int hwave  = tid >> 5; // 0..7 blocks per CTA
    const int l32    = tid & 31;
    const int64_t blk = int64_t(blockIdx.x) * 8 + hwave;
    if (blk >= num_blocks) return;

    const int64_t idx = blk * 32 + l32;
    const float y = nc_clamped_relu2_val(x[idx], clamp_scale, inv_clamp_scale);

    if constexpr (WRITE_F32) out_f32[idx] = y;
    if constexpr (U8_NONNEG && WRITE_ACT && !WRITE_Q80) {
        nc_quant32_nonneg_to_u8act(y, lane64, out_act + blk);
    } else if constexpr (WRITE_ACT || WRITE_Q80) {
        nc_quant32_to_q8act_and_q80(
            y, lane64,
            WRITE_ACT ? (out_act + blk) : nullptr,
            WRITE_Q80 ? (out_q80 + blk) : nullptr);
    }
}

inline void nc_clamped_relu2(
    const float* x, float* out_f32, NcQ8Act* out_act, NcQ80Block* out_q80,
    int64_t num_elems, hipStream_t st, float clamp_scale = NC_CLAMP_SCALE,
    bool u8_nonneg = false) {
    if (num_elems <= 0) return;
    const int64_t nb = num_elems >> 5;
    const unsigned grid = static_cast<unsigned>((nb + 7) / 8);
    const float inv_s = 1.0f / clamp_scale;
    const int mask = (out_f32 ? 1 : 0) | (out_act ? 2 : 0) | (out_q80 ? 4 : 0);
    if (u8_nonneg && out_act && !out_q80) {
        if (out_f32) {
            nc_clamped_relu2_q8_kernel<true,  true, false, true><<<grid, 256, 0, st>>>(x, out_f32, out_act, nullptr, nb, clamp_scale, inv_s);
        } else {
            nc_clamped_relu2_q8_kernel<false, true, false, true><<<grid, 256, 0, st>>>(x, nullptr, out_act, nullptr, nb, clamp_scale, inv_s);
        }
        return;
    }
    switch (mask) {
        case 1: nc_clamped_relu2_q8_kernel<true,  false, false><<<grid, 256, 0, st>>>(x, out_f32, nullptr, nullptr, nb, clamp_scale, inv_s); break;
        case 2: nc_clamped_relu2_q8_kernel<false, true,  false><<<grid, 256, 0, st>>>(x, nullptr, out_act, nullptr, nb, clamp_scale, inv_s); break;
        case 3: nc_clamped_relu2_q8_kernel<true,  true,  false><<<grid, 256, 0, st>>>(x, out_f32, out_act, nullptr, nb, clamp_scale, inv_s); break;
        case 4: nc_clamped_relu2_q8_kernel<false, false, true> <<<grid, 256, 0, st>>>(x, nullptr, nullptr, out_q80, nb, clamp_scale, inv_s); break;
        case 5: nc_clamped_relu2_q8_kernel<true,  false, true> <<<grid, 256, 0, st>>>(x, out_f32, nullptr, out_q80, nb, clamp_scale, inv_s); break;
        case 6: nc_clamped_relu2_q8_kernel<false, true,  true> <<<grid, 256, 0, st>>>(x, nullptr, out_act, out_q80, nb, clamp_scale, inv_s); break;
        case 7: nc_clamped_relu2_q8_kernel<true,  true,  true> <<<grid, 256, 0, st>>>(x, out_f32, out_act, out_q80, nb, clamp_scale, inv_s); break;
        default: break;
    }
}

} // namespace nc
