#pragma once
// gfx906_nc_gdp.cuh — NemoChonk-95B 32-Layer 3-Step Householder Gated DeltaProduct (GDP).
//
// Exact parity with Mistral5-NemoChonk-Preview (gdp.py, gdp_decode_prep.py, gdp_log_decay.py,
// fused_recurrent.py, layernorm.py):
//   - Causal Conv1d (width=4, 3-tap state [C, 3]) + SiLU on contiguous qkv [T, 16896]
//       (q: [T, 24, 128] = 3072, k: [T, 24, 3, 128] = 9216, v: [T, 24, 3, 64] = 4608)
//   - Log-decay: g[t, h] = -exp(A_log[h]) * softplus(decay[t, h] + dt_bias[h])  (threshold=20.0)
//   - Beta:      beta[t, h, u] = sigmoid(beta_logits[t, h, u]) in FP32
//   - 3-step Householder recurrence (u = 0, 1, 2):
//       * Decay exp(g) is applied ONLY on u == 0 (u == 1, 2 have log-decay 0 -> multiplier 1.0!)
//       * Each k_u is L2-normalized with eps = 1e-6: k_u /= sqrt(sum(k_u^2) + 1e-6)
//       * v_pred = S^T @ k_u;  delta = beta_u * (v_u - v_pred);  S += k_u @ delta^T
//       * Query readout ONLY after u == 2:
//         q_t = (q_t / sqrt(sum(q_t^2) + 1e-6)) * (1 / sqrt(128))
//         o[t, h, :] = S^T @ q_t
//   - RMSNormGated (mamba2 o_norm, group_size=64, eps=1e-5, norm_before_gate=FALSE, silu):
//       * u = o * silu(gate)    (GATING BEFORE NORM!)
//       * y = u * rsqrt(mean(u^2) + 1e-5) * o_norm_weight
//
// State layout on MI50: S[24, 128, 64] ([head, k_dim, v_dim], row-major so v=0..63 is 256B coalesced!).
// Supports speculative verify rollback via optional per-step snapshot buffers:
//   - S_steps    [T, 24, 128, 64] FP32 (post-token-t state for t = 0..T-1, or nullptr)
//   - conv_steps [T, C, 3]        FP32 (post-token-t conv state for t = 0..T-1, or nullptr)
//
// EVERY kernel is Wave64 native with 0 B VGPR/SGPR spill and 0 B scratch on gfx906.

#include "gfx906_nc_common.cuh"

namespace nc {

// ============================================================================
// 1. Causal Conv1d (width=4) + SiLU (In-Place Decode/Verify + Parallel Prefill)
// ============================================================================
template <bool SAVE_STEPS, bool UPDATE_STATE>
__launch_bounds__(256, 4)
__global__ void nc_gdp_conv1d_silu_seq_kernel(
    const float* __restrict__ x_in,       // [T, C]
    float*       __restrict__ y_out,      // [T, C] (may alias x_in)
    const float* __restrict__ conv_w,     // [C, 4] (w0=t-3, w1=t-2, w2=t-1, w3=t)
    float*       __restrict__ conv_state, // [C, 3] (s0=t-3, s1=t-2, s2=t-1)
    float*       __restrict__ conv_steps, // [T, C, 3] or nullptr
    int T, int C) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= C) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + std::size_t(c) * 4u);
    float* st_ptr = conv_state + std::size_t(c) * 3u;
    float s0 = st_ptr[0];
    float s1 = st_ptr[1];
    float s2 = st_ptr[2];

#pragma nounroll
    for (int t = 0; t < T; ++t) {
        const std::size_t idx = std::size_t(t) * std::size_t(C) + c;
        const float xv = x_in[idx];
        float acc = s0 * w.x;
        acc = fmaf(s1, w.y, acc);
        acc = fmaf(s2, w.z, acc);
        acc = fmaf(xv, w.w, acc);
        y_out[idx] = nc_silu(acc);

        s0 = s1;
        s1 = s2;
        s2 = xv;
        if constexpr (SAVE_STEPS) {
            float* cs = conv_steps + (std::size_t(t) * std::size_t(C) + c) * 3u;
            cs[0] = s0;
            cs[1] = s1;
            cs[2] = s2;
        }
    }

    if constexpr (UPDATE_STATE) {
        st_ptr[0] = s0;
        st_ptr[1] = s1;
        st_ptr[2] = s2;
    }
}

// 2D-parallel out-of-place Conv1d + SiLU for large prefill chunks (T > 64, y_out != x_in).
__launch_bounds__(256, 4)
__global__ void nc_gdp_conv1d_silu_prefill_kernel(
    const float* __restrict__ x_in,       // [T, C] (must NOT alias y_out)
    float*       __restrict__ y_out,      // [T, C]
    const float* __restrict__ conv_w,     // [C, 4]
    const float* __restrict__ conv_state, // [C, 3] initial state
    int T, int C) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int t0 = int(blockIdx.y) * 16;
    if (c >= C) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + std::size_t(c) * 4u);
    const float* st_ptr = conv_state + std::size_t(c) * 3u;

    auto read_tap = [&](int tt) -> float {
        if (tt >= 0) return x_in[std::size_t(tt) * std::size_t(C) + c];
        return st_ptr[3 + tt]; // tt = -3 -> 0, -2 -> 1, -1 -> 2
    };

    float s0 = read_tap(t0 - 3);
    float s1 = read_tap(t0 - 2);
    float s2 = read_tap(t0 - 1);
    const int t1 = (t0 + 16 < T) ? (t0 + 16) : T;
    for (int t = t0; t < t1; ++t) {
        const float xv = x_in[std::size_t(t) * std::size_t(C) + c];
        float acc = s0 * w.x;
        acc = fmaf(s1, w.y, acc);
        acc = fmaf(s2, w.z, acc);
        acc = fmaf(xv, w.w, acc);
        y_out[std::size_t(t) * std::size_t(C) + c] = nc_silu(acc);
        s0 = s1; s1 = s2; s2 = xv;
    }
}

__launch_bounds__(256, 4)
__global__ void nc_gdp_conv1d_update_state_tail_kernel(
    const float* __restrict__ x_in,       // [T, C]
    float*       __restrict__ conv_state, // [C, 3]
    int T, int C) {
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= C) return;
    float* st = conv_state + std::size_t(c) * 3u;
    const float p1 = st[1];
    const float p2 = st[2];
    const float n0 = (T >= 3) ? x_in[std::size_t(T - 3) * std::size_t(C) + c] : ((T == 2) ? p2 : p1);
    const float n1 = (T >= 2) ? x_in[std::size_t(T - 2) * std::size_t(C) + c] : p2;
    const float n2 = x_in[std::size_t(T - 1) * std::size_t(C) + c];
    st[0] = n0;
    st[1] = n1;
    st[2] = n2;
}

// Host launcher for Causal Conv1d + SiLU.
// - Supports in-place (y_out == x_in) and out-of-place (y_out != x_in).
// - If conv_steps != nullptr, saves post-token-t conv state to conv_steps[t, C, 3].
// - If update_state == true, writes final post-(T-1) conv state into conv_state[C, 3].
inline void nc_gdp_conv1d_silu(
    const float* x_in, float* y_out, const float* conv_w,
    float* conv_state, float* conv_steps,
    int T, int C, hipStream_t st, bool update_state = true) {
    if (T <= 0 || C <= 0) return;
    const unsigned grid_c = unsigned((C + 255) / 256);
    if (!conv_steps && x_in != y_out && T > 64) {
        const dim3 grid{grid_c, unsigned((T + 15) / 16)};
        nc_gdp_conv1d_silu_prefill_kernel<<<grid, 256, 0, st>>>(x_in, y_out, conv_w, conv_state, T, C);
        if (update_state) {
            nc_gdp_conv1d_update_state_tail_kernel<<<grid_c, 256, 0, st>>>(x_in, conv_state, T, C);
        }
        return;
    }
    if (conv_steps) {
        if (update_state) {
            nc_gdp_conv1d_silu_seq_kernel<true, true><<<grid_c, 256, 0, st>>>(
                x_in, y_out, conv_w, conv_state, conv_steps, T, C);
        } else {
            nc_gdp_conv1d_silu_seq_kernel<true, false><<<grid_c, 256, 0, st>>>(
                x_in, y_out, conv_w, conv_state, conv_steps, T, C);
        }
    } else {
        if (update_state) {
            nc_gdp_conv1d_silu_seq_kernel<false, true><<<grid_c, 256, 0, st>>>(
                x_in, y_out, conv_w, conv_state, nullptr, T, C);
        } else {
            nc_gdp_conv1d_silu_seq_kernel<false, false><<<grid_c, 256, 0, st>>>(
                x_in, y_out, conv_w, conv_state, nullptr, T, C);
        }
    }
}

// ============================================================================
// 2. Decode / Speculative-Verify Fused 3-Step Householder GDP Kernel (T=1..8)
//
//    Grid:  24 CTAs (1 CTA per head h = 0..23)
//    Block: 512 threads = 8 Wave64s (col = tid & 63 in 0..63 = V_DIM,
//                                    rg  = tid >> 6 in 0..7 -> RPG = 16 K-rows/wave!)
//    State S[24, 128, 64] loaded ONCE at entry, held 100% in 16 VGPRs/thread across
//    all 3*T Householder updates, stored ONCE at exit (~34 VGPRs, ~7 KB LDS, 0 B spill!).
//    Fuses:
//      - Q/K L2-normalization (eps=1e-6) + Q scale (1/sqrt(128))
//      - Log-decay g = -exp(A_log) * softplus(decay + dt_bias) (applied ONLY on u == 0!)
//      - FP32 beta = sigmoid(beta_logits)
//      - 3 Householder rank-1 updates + query readout
//      - Optional per-step state snapshot write to S_steps[t, 24, 128, 64]
//      - Optional RMSNormGated (norm_before_gate=False: RMSNorm_64(o * silu(gate)) * o_norm)
//      - Optional fused NcQ8Act quantization directly for subsequent wo MMVQ!
// ============================================================================
template <bool FUSED_NORM_GATE, bool WRITE_Q8ACT, bool SAVE_STEPS, bool UPDATE_STATE>
__launch_bounds__(512, 2)
__global__ void nc_gdp_decode_fused_kernel(
    float*       __restrict__ state,       // [24, 128, 64] FP32
    float*       __restrict__ state_steps, // [T, 24, 128, 64] FP32 or nullptr
    const float* __restrict__ q_ptr,       // [T, q_stride] -> head h at h*128
    int q_stride,
    const float* __restrict__ k_ptr,       // [T, k_stride] -> head h, u at (h*3 + u)*128
    int k_stride,
    const float* __restrict__ v_ptr,       // [T, v_stride] -> head h, u at (h*3 + u)*64
    int v_stride,
    const float* __restrict__ decay_ptr,   // [T, decay_stride] -> head h at h
    int decay_stride,
    const float* __restrict__ beta_ptr,    // [T, beta_stride] -> head h, u at h*3 + u
    int beta_stride,
    const float* __restrict__ A_log,       // [24] FP32
    const float* __restrict__ dt_bias,     // [24] FP32
    const float* __restrict__ gate_ptr,    // [T, 1536] FP32 (used if FUSED_NORM_GATE)
    const float* __restrict__ o_norm_w,    // [1536] FP32    (used if FUSED_NORM_GATE)
    float norm_eps,
    float*       __restrict__ out_f32,     // [T, 1536] FP32 (optional if WRITE_Q8ACT)
    NcQ8Act*     __restrict__ out_q8act,   // [T, 48]        (used if WRITE_Q8ACT)
    int T) {
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 64;
    constexpr int RPG   = 16; // 128 / 8 waves = 16 floats per thread!

    __shared__ float sk[3][K_DIM];
    __shared__ float sq[K_DIM];
    __shared__ float sv[3][V_DIM];
    __shared__ float red[2][8][V_DIM];
    __shared__ float s_gb[4]; // [0] = exp(g), [1..3] = beta[0..2]

    const int h   = int(blockIdx.x); // 0..23
    const int tid = int(threadIdx.x);
    const int col = tid & 63;        // 0..63 (v_dim)
    const int rg  = nc_readfirstlane_i32(tid >> 6); // 0..7 (wave id = k row group)

    const float a_neg_exp = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];
    const float norm_w    = (FUSED_NORM_GATE && rg == 0) ? o_norm_w[h * V_DIM + col] : 0.0f;

    // Load S[h, rg*16 + 0..15, col] once into 16 VGPRs!
    float s[RPG];
    float* const s_head = state + std::size_t(h) * std::size_t(K_DIM * V_DIM);
    {
        const float* sp = s_head + std::size_t(rg * RPG) * V_DIM + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = sp[r * V_DIM];
        }
    }

#pragma nounroll
    for (int t = 0; t < T; ++t) {
        // ---- Parallel Prep across all 8 Wave64s (1 barrier total!) ----
        if (rg < 3) {
            // Waves 0, 1, 2: load & L2-normalize k[t, h, u=rg, 0..127]
            const float* kp = k_ptr + std::size_t(t) * std::size_t(k_stride) + (h * 3 + rg) * K_DIM;
            const float k0 = kp[col];
            const float k1 = kp[col + 64];
            const float ss = nc_wave_sum64_dpp(fmaf(k0, k0, k1 * k1));
            const float inv = rsqrtf(ss + NC_GDP_L2_EPS);
            sk[rg][col]      = k0 * inv;
            sk[rg][col + 64] = k1 * inv;
        } else if (rg == 3) {
            // Wave 3: load, L2-normalize & scale q[t, h, 0..127] by 1/sqrt(128)
            const float* qp = q_ptr + std::size_t(t) * std::size_t(q_stride) + h * K_DIM;
            const float q0 = qp[col];
            const float q1 = qp[col + 64];
            const float ss = nc_wave_sum64_dpp(fmaf(q0, q0, q1 * q1));
            const float sc = rsqrtf(ss + NC_GDP_L2_EPS) * NC_GDP_Q_SCALE;
            sq[col]      = q0 * sc;
            sq[col + 64] = q1 * sc;
        } else if (rg < 7) {
            // Waves 4, 5, 6: load v[t, h, u=rg-4, 0..63]
            const int u = rg - 4;
            const float* vp = v_ptr + std::size_t(t) * std::size_t(v_stride) + (h * 3 + u) * V_DIM;
            sv[u][col] = vp[col];
        } else if (col == 0) {
            // Wave 7, lane 0: compute decay multiplier & 3 betas in FP32
            const float d_raw = decay_ptr[std::size_t(t) * std::size_t(decay_stride) + h];
            const float g = a_neg_exp * nc_softplus(d_raw + dt_b);
            s_gb[0] = expf(g);
            const float* bp = beta_ptr + std::size_t(t) * std::size_t(beta_stride) + h * 3;
            s_gb[1] = nc_sigmoid(bp[0]);
            s_gb[2] = nc_sigmoid(bp[1]);
            s_gb[3] = nc_sigmoid(bp[2]);
        }
        __syncthreads();

        // ---- 3 Householder Updates (u = 0, 1, 2) ----
        // Decay is applied ONLY on u == 0!
        const float decay_m = s_gb[0];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] *= decay_m;

#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int rb = u & 1;
            int rg_dot = rg;
            asm volatile("" : "+v"(rg_dot));
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                kv = fmaf(s[r], sk[u][rg_dot * RPG + r], kv);
            }
            red[rb][rg][col] = kv;
            __syncthreads();

            const float v_pred = ((red[rb][0][col] + red[rb][1][col]) + (red[rb][2][col] + red[rb][3][col]))
                               + ((red[rb][4][col] + red[rb][5][col]) + (red[rb][6][col] + red[rb][7][col]));
            const float delta = (sv[u][col] - v_pred) * s_gb[1 + u];

            // Prevent LLVM from caching 16 sk[] floats across __syncthreads() (0 B spill!)
            int rg_upd = rg;
            asm volatile("" : "+v"(rg_upd));
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = fmaf(sk[u][rg_upd * RPG + r], delta, s[r]);
            }
        }

        // ---- Query Readout (ONLY after u == 2) ----
        {
            int rg_q = rg;
            asm volatile("" : "+v"(rg_q));
            float oq = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                oq = fmaf(s[r], sq[rg_q * RPG + r], oq);
            }
            red[1][rg][col] = oq;
        }
        __syncthreads();

        // Save per-step snapshot S_steps[t, h, 128, 64] if requested (speculative verify!)
        if constexpr (SAVE_STEPS) {
            float* st_dst = state_steps
                + (std::size_t(t) * std::size_t(NC_GDP_NH) + std::size_t(h)) * std::size_t(K_DIM * V_DIM)
                + std::size_t(rg * RPG) * V_DIM + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                st_dst[r * V_DIM] = s[r];
            }
        }

        // Wave 0 computes final head output (+ fused RMSNormGated + optional Q8Act!)
        if (rg == 0) {
            float val = ((red[1][0][col] + red[1][1][col]) + (red[1][2][col] + red[1][3][col]))
                      + ((red[1][4][col] + red[1][5][col]) + (red[1][6][col] + red[1][7][col]));

            const std::size_t out_off = std::size_t(t) * std::size_t(NC_GDP_OUT_DIM) + std::size_t(h * V_DIM) + col;
            if constexpr (FUSED_NORM_GATE) {
                // RMSNormGated with norm_before_gate=False: RMSNorm_64(o * silu(gate)) * o_norm_w
                const float g_val = gate_ptr[out_off];
                const float gated = val * nc_silu(g_val);
                const float ms    = nc_wave_sum64_dpp(gated * gated) * (1.0f / 64.0f);
                val = gated * rsqrtf(ms + norm_eps) * norm_w;
            }
            if (out_f32) out_f32[out_off] = val;
            if constexpr (WRITE_Q8ACT) {
                const int q_blk = h * 2 + (col >> 5);
                nc_quant32_to_q8act_and_q80(val, col, out_q8act + std::size_t(t) * 48u + q_blk, nullptr);
            }
        }
    }

    // Write final state S[h, 128, 64] ONCE!
    if constexpr (UPDATE_STATE) {
        float* sp = s_head + std::size_t(rg * RPG) * V_DIM + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sp[r * V_DIM] = s[r];
        }
    }
}

// ============================================================================
// 3. High-Throughput Prefill GDP Kernel (T > 8): 48 CTAs (24 heads x 2 V-halves)
//    + Fused RMSNormGated (norm_before_gate=False) + Optional Q8Act Quantize.
//    Doubles MI50 CU occupancy (48/60 CUs) with 16 VGPRs for state -> 0 B spill!
// ============================================================================
__launch_bounds__(256, 4)
__global__ void nc_gdp_prefill_48cta_kernel(
    float*       __restrict__ state,     // [24, 128, 64] FP32 (updated in-place)
    const float* __restrict__ q_ptr,     // [T, q_stride]
    int q_stride,
    const float* __restrict__ k_ptr,     // [T, k_stride]
    int k_stride,
    const float* __restrict__ v_ptr,     // [T, v_stride]
    int v_stride,
    const float* __restrict__ decay_ptr, // [T, decay_stride]
    int decay_stride,
    const float* __restrict__ beta_ptr,  // [T, beta_stride]
    int beta_stride,
    const float* __restrict__ A_log,     // [24]
    const float* __restrict__ dt_bias,   // [24]
    float*       __restrict__ o_raw,     // [T, 1536] FP32
    int T) {
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 64;
    constexpr int RPG   = 16;

    __shared__ float sk[3][K_DIM];
    __shared__ float sq[K_DIM];
    __shared__ float sv[3][32];
    __shared__ float red[2][8][32];
    __shared__ float s_gb[4];

    const int h      = int(blockIdx.x); // 0..23
    const int v_half = int(blockIdx.y); // 0 or 1 (V cols [0..31] or [32..63])
    const int tid    = int(threadIdx.x); // 0..255
    const int w64    = nc_readfirstlane_i32(tid >> 6); // 0..3 Wave64 id
    const int l64    = tid & 63;                       // 0..63 lane within Wave64
    const int col32  = tid & 31;                       // 0..31 local V col
    const int rg     = tid >> 5;                       // 0..7 K row group (RPG = 16)
    const int v_col  = v_half * 32 + col32;

    const float a_neg_exp = -expf(A_log[h]);
    const float dt_b      = dt_bias[h];

    float s[RPG];
    float* const s_head = state + std::size_t(h) * std::size_t(K_DIM * V_DIM);
    {
        const float* sp = s_head + std::size_t(rg * RPG) * V_DIM + v_col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = sp[r * V_DIM];
    }

#pragma nounroll
    for (int t = 0; t < T; ++t) {
        // All 4 Wave64s normalize k[0], k[1], k[2], q in parallel!
        if (w64 < 3) {
            const float* kp = k_ptr + std::size_t(t) * std::size_t(k_stride) + (h * 3 + w64) * K_DIM;
            const float k0 = kp[l64];
            const float k1 = kp[l64 + 64];
            const float inv = rsqrtf(nc_wave_sum64_dpp(fmaf(k0, k0, k1 * k1)) + NC_GDP_L2_EPS);
            sk[w64][l64]      = k0 * inv;
            sk[w64][l64 + 64] = k1 * inv;
            if (l64 < 32) {
                const float* vp = v_ptr + std::size_t(t) * std::size_t(v_stride) + (h * 3 + w64) * V_DIM;
                sv[w64][l64] = vp[v_half * 32 + l64];
            }
        } else {
            const float* qp = q_ptr + std::size_t(t) * std::size_t(q_stride) + h * K_DIM;
            const float q0 = qp[l64];
            const float q1 = qp[l64 + 64];
            const float sc = rsqrtf(nc_wave_sum64_dpp(fmaf(q0, q0, q1 * q1)) + NC_GDP_L2_EPS) * NC_GDP_Q_SCALE;
            sq[l64]      = q0 * sc;
            sq[l64 + 64] = q1 * sc;
            if (l64 == 0) {
                const float d_raw = decay_ptr[std::size_t(t) * std::size_t(decay_stride) + h];
                s_gb[0] = expf(a_neg_exp * nc_softplus(d_raw + dt_b));
                const float* bp = beta_ptr + std::size_t(t) * std::size_t(beta_stride) + h * 3;
                s_gb[1] = nc_sigmoid(bp[0]);
                s_gb[2] = nc_sigmoid(bp[1]);
                s_gb[3] = nc_sigmoid(bp[2]);
            }
        }
        __syncthreads();

        // Decay applied ONLY on u == 0
        const float decay_m = s_gb[0];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] *= decay_m;

#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int rb = u & 1;
            int rg_dot = rg;
            asm volatile("" : "+v"(rg_dot));
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[u][rg_dot * RPG + r], kv);
            red[rb][rg][col32] = kv;
            __syncthreads();

            const float v_pred = ((red[rb][0][col32] + red[rb][1][col32]) + (red[rb][2][col32] + red[rb][3][col32]))
                               + ((red[rb][4][col32] + red[rb][5][col32]) + (red[rb][6][col32] + red[rb][7][col32]));
            const float delta = (sv[u][col32] - v_pred) * s_gb[1 + u];

            int rg_upd = rg;
            asm volatile("" : "+v"(rg_upd));
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(sk[u][rg_upd * RPG + r], delta, s[r]);
        }

        // Query readout
        {
            int rg_q = rg;
            asm volatile("" : "+v"(rg_q));
            float oq = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) oq = fmaf(s[r], sq[rg_q * RPG + r], oq);
            red[1][rg][col32] = oq;
        }
        __syncthreads();

        if (rg == 0) {
            const float o_val = ((red[1][0][col32] + red[1][1][col32]) + (red[1][2][col32] + red[1][3][col32]))
                              + ((red[1][4][col32] + red[1][5][col32]) + (red[1][6][col32] + red[1][7][col32]));
            o_raw[std::size_t(t) * std::size_t(NC_GDP_OUT_DIM) + std::size_t(h * V_DIM) + v_col] = o_val;
        }
    }

    // Store final state once
    float* sp = s_head + std::size_t(rg * RPG) * V_DIM + v_col;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sp[r * V_DIM] = s[r];
}

// Standalone RMSNormGated (norm_before_gate=False, group_size=64, silu) + optional Q8Act.
// 1 Wave64 per (head, token) -> 0 B LDS, 0 B spill!
template <bool WRITE_Q8ACT>
__launch_bounds__(64, 8)
__global__ void nc_gdp_rmsnorm_gated_kernel(
    const float* __restrict__ o_in,      // [T, 1536]
    const float* __restrict__ gate,      // [T, 1536]
    const float* __restrict__ o_norm_w,  // [1536]
    float*       __restrict__ out_f32,   // [T, 1536] (may alias o_in; optional if WRITE_Q8ACT)
    NcQ8Act*     __restrict__ out_q8act, // [T, 48] or nullptr
    float eps, int T) {
    const int h   = int(blockIdx.x); // 0..23
    const int t   = int(blockIdx.y); // 0..T-1
    const int col = int(threadIdx.x); // 0..63
    if (t >= T) return;

    const std::size_t off = std::size_t(t) * std::size_t(NC_GDP_OUT_DIM) + std::size_t(h * 64) + col;
    const float gated = o_in[off] * nc_silu(gate[off]);
    const float ms = nc_wave_sum64_dpp(gated * gated) * (1.0f / 64.0f);
    const float y  = gated * rsqrtf(ms + eps) * o_norm_w[h * 64 + col];

    if (out_f32) out_f32[off] = y;
    if constexpr (WRITE_Q8ACT) {
        const int q_blk = h * 2 + (col >> 5);
        nc_quant32_to_q8act_and_q80(y, col, out_q8act + std::size_t(t) * 48u + q_blk, nullptr);
    }
}

inline void nc_gdp_rmsnorm_gated(
    const float* o_in, const float* gate, const float* o_norm_w,
    float* out_f32, NcQ8Act* out_q8act, int T, hipStream_t st, float eps = NC_NORM_EPS) {
    if (T <= 0) return;
    const dim3 grid{unsigned(NC_GDP_NH), unsigned(T)};
    if (out_q8act) {
        nc_gdp_rmsnorm_gated_kernel<true><<<grid, 64, 0, st>>>(o_in, gate, o_norm_w, out_f32, out_q8act, eps, T);
    } else {
        nc_gdp_rmsnorm_gated_kernel<false><<<grid, 64, 0, st>>>(o_in, gate, o_norm_w, out_f32, nullptr, eps, T);
    }
}

// ============================================================================
// 4. Unified GDP Forward Launcher (Handles T=1..8 Decode/Verify & T>8 Prefill)
// ============================================================================
struct NcGdpArgs {
    float*       state        = nullptr; // [24, 128, 64] FP32
    float*       state_steps  = nullptr; // optional [T, 24, 128, 64] FP32 for spec rollback
    // Fused qkv [T, 16896] OR separate q/k/v with custom strides:
    const float* q_ptr        = nullptr;
    int          q_stride     = NC_GDP_CONV_DIM; // default assumes fused qkv [T, 16896]
    const float* k_ptr        = nullptr;
    int          k_stride     = NC_GDP_CONV_DIM;
    const float* v_ptr        = nullptr;
    int          v_stride     = NC_GDP_CONV_DIM;
    // Fused decay_beta [T, 96] OR separate decay [T, 24] / beta [T, 72]:
    const float* decay_ptr    = nullptr;
    int          decay_stride = NC_GDP_NH * (1 + NC_GDP_H_STEPS); // 96
    const float* beta_ptr     = nullptr;
    int          beta_stride  = NC_GDP_NH * (1 + NC_GDP_H_STEPS); // 96
    const float* A_log        = nullptr; // [24] FP32
    const float* dt_bias      = nullptr; // [24] FP32
    // Optional fused RMSNormGated (set gate_ptr == nullptr for raw recurrence output o):
    const float* gate_ptr     = nullptr; // [T, 1536] FP32
    const float* o_norm_w     = nullptr; // [1536] FP32
    float        norm_eps     = NC_NORM_EPS;
    float*       out_f32      = nullptr; // [T, 1536] FP32 (required for T>8 prefill scratch or raw out)
    NcQ8Act*     out_q8act    = nullptr; // optional [T, 48] quantized output for wo MMVQ
    int          T            = 1;
    bool         update_state = true;
};

// Convenience builder when qkv is fused [T, 16896] and decay_beta is fused [T, 96].
inline NcGdpArgs nc_gdp_make_fused_args(
    float* state, float* state_steps,
    const float* qkv_conv, const float* decay_beta,
    const float* A_log, const float* dt_bias,
    const float* gate, const float* o_norm_w,
    float* out_f32, NcQ8Act* out_q8act, int T,
    bool update_state = true, float norm_eps = NC_NORM_EPS) {
    NcGdpArgs a{};
    a.state        = state;
    a.state_steps  = state_steps;
    a.q_ptr        = qkv_conv;
    a.q_stride     = NC_GDP_CONV_DIM;
    a.k_ptr        = qkv_conv + NC_GDP_Q_DIM;
    a.k_stride     = NC_GDP_CONV_DIM;
    a.v_ptr        = qkv_conv + NC_GDP_Q_DIM + NC_GDP_K_DIM;
    a.v_stride     = NC_GDP_CONV_DIM;
    a.decay_ptr    = decay_beta;
    a.decay_stride = NC_GDP_NH * (1 + NC_GDP_H_STEPS); // 96
    a.beta_ptr     = decay_beta + NC_GDP_NH;
    a.beta_stride  = NC_GDP_NH * (1 + NC_GDP_H_STEPS); // 96
    a.A_log        = A_log;
    a.dt_bias      = dt_bias;
    a.gate_ptr     = gate;
    a.o_norm_w     = o_norm_w;
    a.norm_eps     = norm_eps;
    a.out_f32      = out_f32;
    a.out_q8act    = out_q8act;
    a.T            = T;
    a.update_state = update_state;
    return a;
}

inline void nc_gdp_forward(const NcGdpArgs& a, hipStream_t st) {
    if (a.T <= 0) return;
    const bool do_norm   = (a.gate_ptr != nullptr && a.o_norm_w != nullptr);
    const bool do_q8     = (a.out_q8act != nullptr);
    const bool do_steps  = (a.state_steps != nullptr);

    // Prefill fast path (T > 8, no per-step snapshots, updating state in-place, out_f32 available):
    if (a.T > 8 && !do_steps && a.update_state && a.out_f32 != nullptr) {
        nc_gdp_prefill_48cta_kernel<<<dim3(unsigned(NC_GDP_NH), 2u), 256, 0, st>>>(
            a.state, a.q_ptr, a.q_stride, a.k_ptr, a.k_stride, a.v_ptr, a.v_stride,
            a.decay_ptr, a.decay_stride, a.beta_ptr, a.beta_stride,
            a.A_log, a.dt_bias, a.out_f32, a.T);
        if (do_norm) {
            nc_gdp_rmsnorm_gated(a.out_f32, a.gate_ptr, a.o_norm_w, a.out_f32, a.out_q8act, a.T, st, a.norm_eps);
        } else if (do_q8) {
            nc_quantize_f32_to_q8(a.out_f32, a.out_q8act, nullptr, int64_t(a.T) * NC_GDP_OUT_DIM, st);
        }
        return;
    }

    // Single-launch fused decode/verify kernel (grid = 24 heads, 512T = 8 Wave64s, 0 B spill):
#define NC_LAUNCH_GDP(FN, Q8, ST, UP)                                                                \
    nc_gdp_decode_fused_kernel<FN, Q8, ST, UP><<<unsigned(NC_GDP_NH), 512, 0, st>>>(                 \
        a.state, a.state_steps, a.q_ptr, a.q_stride, a.k_ptr, a.k_stride, a.v_ptr, a.v_stride,       \
        a.decay_ptr, a.decay_stride, a.beta_ptr, a.beta_stride, a.A_log, a.dt_bias,                  \
        a.gate_ptr, a.o_norm_w, a.norm_eps, a.out_f32, a.out_q8act, a.T)

    if (do_norm) {
        if (do_q8) {
            if (do_steps) {
                if (a.update_state) { NC_LAUNCH_GDP(true, true, true, true); }
                else                { NC_LAUNCH_GDP(true, true, true, false); }
            } else {
                if (a.update_state) { NC_LAUNCH_GDP(true, true, false, true); }
                else                { NC_LAUNCH_GDP(true, true, false, false); }
            }
        } else {
            if (do_steps) {
                if (a.update_state) { NC_LAUNCH_GDP(true, false, true, true); }
                else                { NC_LAUNCH_GDP(true, false, true, false); }
            } else {
                if (a.update_state) { NC_LAUNCH_GDP(true, false, false, true); }
                else                { NC_LAUNCH_GDP(true, false, false, false); }
            }
        }
    } else {
        if (do_steps) {
            if (a.update_state) { NC_LAUNCH_GDP(false, false, true, true); }
            else                { NC_LAUNCH_GDP(false, false, true, false); }
        } else {
            if (a.update_state) { NC_LAUNCH_GDP(false, false, false, true); }
            else                { NC_LAUNCH_GDP(false, false, false, false); }
        }
    }
#undef NC_LAUNCH_GDP
}

// ============================================================================
// 5. Speculative Rollback & State Layout Transpose Utilities
// ============================================================================
// Rollback GDP state + conv_state to post-token `accept_idx` (accept_idx = n_accept - 1, 0..T-1).
// ~30 us D2D copy per layer, 0 recompute!
inline void nc_gdp_rollback_from_steps(
    float* state, const float* state_steps,
    float* conv_state, const float* conv_steps,
    int accept_idx, hipStream_t st, int conv_dim = NC_GDP_CONV_DIM) {
    constexpr std::size_t kStateElems = std::size_t(NC_GDP_NH) * NC_GDP_KD * NC_GDP_VD;
    if (state && state_steps) {
        NC_HIP_CHECK(hipMemcpyAsync(
            state, state_steps + std::size_t(accept_idx) * kStateElems,
            kStateElems * sizeof(float), hipMemcpyDeviceToDevice, st));
    }
    if (conv_state && conv_steps) {
        const std::size_t conv_elems = std::size_t(conv_dim) * NC_GDP_CONV_STATE;
        NC_HIP_CHECK(hipMemcpyAsync(
            conv_state, conv_steps + std::size_t(accept_idx) * conv_elems,
            conv_elems * sizeof(float), hipMemcpyDeviceToDevice, st));
    }
}

// Batched multi-layer rollback across all 32 GDP layers in ONE kernel launch (0 host loop overhead!).
__launch_bounds__(256, 4)
__global__ void nc_gdp_rollback_all_layers_kernel(
    float* __restrict__ states_all,            // [n_layers, 24*128*64]
    const float* __restrict__ state_steps_all, // [n_layers, max_T, 24*128*64]
    float* __restrict__ conv_all,              // [n_layers, conv_dim*3]
    const float* __restrict__ conv_steps_all,  // [n_layers, max_T, conv_dim*3]
    int n_layers, int max_T, int accept_idx, int conv_dim) {
    constexpr std::size_t kStateElems = std::size_t(NC_GDP_NH) * NC_GDP_KD * NC_GDP_VD; // 196608
    const std::size_t conv_elems = std::size_t(conv_dim) * NC_GDP_CONV_STATE;           // 50688
    const int layer = int(blockIdx.y);
    if (layer >= n_layers) return;

    const std::size_t tid = std::size_t(blockIdx.x) * 256u + std::size_t(threadIdx.x);
    const std::size_t stride = std::size_t(gridDim.x) * 256u;

    if (states_all && state_steps_all) {
        float* dst = states_all + std::size_t(layer) * kStateElems;
        const float* src = state_steps_all + (std::size_t(layer) * std::size_t(max_T) + std::size_t(accept_idx)) * kStateElems;
        for (std::size_t i = tid; i < kStateElems; i += stride) dst[i] = src[i];
    }
    if (conv_all && conv_steps_all) {
        float* dst = conv_all + std::size_t(layer) * conv_elems;
        const float* src = conv_steps_all + (std::size_t(layer) * std::size_t(max_T) + std::size_t(accept_idx)) * conv_elems;
        for (std::size_t i = tid; i < conv_elems; i += stride) dst[i] = src[i];
    }
}

inline void nc_gdp_rollback_all_layers(
    float* states_all, const float* state_steps_all,
    float* conv_all, const float* conv_steps_all,
    int n_layers, int max_T, int accept_idx, hipStream_t st, int conv_dim = NC_GDP_CONV_DIM) {
    if (n_layers <= 0) return;
    const dim3 grid{128u, unsigned(n_layers)};
    nc_gdp_rollback_all_layers_kernel<<<grid, 256, 0, st>>>(
        states_all, state_steps_all, conv_all, conv_steps_all, n_layers, max_T, accept_idx, conv_dim);
}

// Transpose helper: [24, 64, 128] (PyTorch/FLA/oracle [H, V, K]) <-> [24, 128, 64] (MI50 [H, K, V]).
__launch_bounds__(256, 4)
__global__ void nc_gdp_state_transpose_kernel(
    const float* __restrict__ src, float* __restrict__ dst, bool vk_to_kv) {
    const int h = int(blockIdx.x);
    const int idx = int(blockIdx.y) * 256 + int(threadIdx.x);
    if (idx >= NC_GDP_KD * NC_GDP_VD) return;
    const float* sh = src + std::size_t(h) * (NC_GDP_KD * NC_GDP_VD);
    float* dh = dst + std::size_t(h) * (NC_GDP_KD * NC_GDP_VD);
    if (vk_to_kv) {
        const int k = idx >> 6;  // 0..127
        const int v = idx & 63;  // 0..63
        dh[k * 64 + v] = sh[v * 128 + k];
    } else {
        const int v = idx >> 7;  // 0..63
        const int k = idx & 127; // 0..127
        dh[v * 128 + k] = sh[k * 64 + v];
    }
}

inline void nc_gdp_state_vk_to_kv(const float* src_vk, float* dst_kv, hipStream_t st) {
    nc_gdp_state_transpose_kernel<<<dim3(unsigned(NC_GDP_NH), 32u), 256, 0, st>>>(src_vk, dst_kv, true);
}

inline void nc_gdp_state_kv_to_vk(const float* src_kv, float* dst_vk, hipStream_t st) {
    nc_gdp_state_transpose_kernel<<<dim3(unsigned(NC_GDP_NH), 32u), 256, 0, st>>>(src_kv, dst_vk, false);
}

} // namespace nc
