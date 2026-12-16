// engine/src/kernels/cuda/gfx906_ple_postops.cuh
// Stage Q4-11.3: MI50 (gfx906) 2-Launch Fused Wave64 Layer-1 PLE Postops.
//
// Collapses the 7-launch batched (or 7*T = 56-launch per-token!) Layer-1 PLE postops into
// 2 0-spill Wave64 DPP kernels:
//   1. `gfx906_ple_gate_norm_kernel`: fuses rms_norm(key) + rms_norm(hidden) + dot/sigmoid
//      gate + broadcast(value, gate) + rms_norm(gated) into 1 launch per (t, h) row, keeping
//      key_norm / query_norm / gate strictly in registers (zero global roundtrips).
//   2. `gfx906_ple_conv_hist_{batch,slots}_kernel`: fuses dilated conv1d + SiLU + residual
//      add + 9-step history advance + per-token snapshot into 1 launch per channel `c`,
//      holding the 9-step history ring and 4 F16 conv weights in VGPRs across all T tokens.
//
// Cross-geometry safe (`q4_lite` N=2048 -> ITERS=1; `flash_next` N=2560 -> ITERS=2).
// Opt-out: `STRATA_PLE_GFX906=0` or `STRATA_BIT_EXACT=1`.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `native_ple_postops.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

inline bool ple_gfx906_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_PLE_GFX906");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ float ple906_w64_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x143, 0xc, 0xf, false));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}

// Kernel 1: fuses rms_norm(key) + rms_norm(hidden) + gate + broadcast + rms_norm(gated).
// Grid = T * H CTAs, Block = 512 threads (8 Wave64s).
__global__ void __launch_bounds__(512, 2) gfx906_ple_gate_norm_kernel(
    const float* __restrict__ key, const float* __restrict__ hidden, const float* __restrict__ value,
    const float* __restrict__ norm_key, const float* __restrict__ norm_query, const float* __restrict__ norm_conv,
    float* __restrict__ gated_out, float* __restrict__ norm_out) {
    static_assert(N % 4 == 0, "gfx906_ple_gate_norm_kernel requires N % 4 == 0");
    constexpr int ITERS = (N + 2047) / 2048;   // 1 for q4_lite (N=2048), 2 for flash_next (N=2560)
    // Separate wave-reduction slots per phase prevent LDS WAR races without extra barriers.
    __shared__ float s_wk[8], s_wq[8], s_wd[8], s_wg[8];
    const int row = (int) blockIdx.x;
    const int tok = row / H;
    const int h = row % H;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    float4 k4[ITERS], q4[ITERS], nk4[ITERS], nq4[ITERS];
    float pk = 0.0f, pq = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (tid + it * 512) * 4;
        if (ITERS == 1 || off < N) {
            k4[it]  = *reinterpret_cast<const float4*>(key + (size_t) row * N + off);
            q4[it]  = *reinterpret_cast<const float4*>(hidden + (size_t) row * N + off);
            nk4[it] = *reinterpret_cast<const float4*>(norm_key + (size_t) h * N + off);
            nq4[it] = *reinterpret_cast<const float4*>(norm_query + (size_t) h * N + off);
            pk += k4[it].x * k4[it].x + k4[it].y * k4[it].y + k4[it].z * k4[it].z + k4[it].w * k4[it].w;
            pq += q4[it].x * q4[it].x + q4[it].y * q4[it].y + q4[it].z * q4[it].z + q4[it].w * q4[it].w;
        }
    }
    pk = ple906_w64_sum(pk);
    pq = ple906_w64_sum(pq);
    if (lane == 0) { s_wk[wave] = pk; s_wq[wave] = pq; }
    __syncthreads();
    float tk = 0.0f, tq = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { tk += s_wk[w]; tq += s_wq[w]; }
    const float sk = rsqrtf(tk * (1.0f / (float) N) + NG_RMS_EPS);
    const float sq = rsqrtf(tq * (1.0f / (float) N) + NG_RMS_EPS);

    float dot_local = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (tid + it * 512) * 4;
        if (ITERS == 1 || off < N) {
            dot_local +=
                (sk * k4[it].x * nk4[it].x) * (sq * q4[it].x * nq4[it].x) +
                (sk * k4[it].y * nk4[it].y) * (sq * q4[it].y * nq4[it].y) +
                (sk * k4[it].z * nk4[it].z) * (sq * q4[it].z * nq4[it].z) +
                (sk * k4[it].w * nk4[it].w) * (sq * q4[it].w * nq4[it].w);
        }
    }
    const float pd = ple906_w64_sum(dot_local);
    if (lane == 0) s_wd[wave] = pd;
    __syncthreads();
    float sum_dot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum_dot += s_wd[w];
    const float s = sum_dot * (1.0f / sqrtf((float) N));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sign = float((s > 0.0f) - (s < 0.0f));
    const float g = 1.0f / (1.0f + expf(-sign * mag));

    float4 gt4[ITERS], nc4[ITERS];
    float pg = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (tid + it * 512) * 4;
        if (ITERS == 1 || off < N) {
            const float4 v4 = *reinterpret_cast<const float4*>(value + (size_t) tok * N + off);
            nc4[it] = *reinterpret_cast<const float4*>(norm_conv + (size_t) h * N + off);
            gt4[it] = make_float4(v4.x * g, v4.y * g, v4.z * g, v4.w * g);
            *reinterpret_cast<float4*>(gated_out + (size_t) row * N + off) = gt4[it];
            pg += gt4[it].x * gt4[it].x + gt4[it].y * gt4[it].y + gt4[it].z * gt4[it].z + gt4[it].w * gt4[it].w;
        }
    }
    pg = ple906_w64_sum(pg);
    if (lane == 0) s_wg[wave] = pg;
    __syncthreads();
    float tg = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tg += s_wg[w];
    const float sg = rsqrtf(tg * (1.0f / (float) N) + NG_RMS_EPS);
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (tid + it * 512) * 4;
        if (ITERS == 1 || off < N) {
            *reinterpret_cast<float4*>(norm_out + (size_t) row * N + off) = make_float4(
                sg * gt4[it].x * nc4[it].x, sg * gt4[it].y * nc4[it].y,
                sg * gt4[it].z * nc4[it].z, sg * gt4[it].w * nc4[it].w);
        }
    }
}

// Kernel 2a (batch / P=1): fuses conv_residual_batch + history_batch(_snap).
__global__ void __launch_bounds__(256, 4) gfx906_ple_conv_hist_batch_kernel(
    float* __restrict__ history, const float* __restrict__ normalized, const uint16_t* __restrict__ weights,
    float* __restrict__ hidden, const float* __restrict__ gated, int T, float* __restrict__ snap) {
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (c >= D) return;
    float* hptr = history + (size_t) c * HISTORY;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h[r] = hptr[r];
    const uint2 wraw = *reinterpret_cast<const uint2*>(weights + (size_t) c * 4);
    const __half2* wh2 = reinterpret_cast<const __half2*>(&wraw);
    const float2 w01 = __half22float2(wh2[0]);
    const float2 w23 = __half22float2(wh2[1]);
    for (int t = 0; t < T; ++t) {
        const size_t idx = (size_t) t * D + (size_t) c;
        const float x_cur = normalized[idx];
        float sum = __fmul_rn(h[0], w01.x);
        sum = __fadd_rn(sum, __fmul_rn(h[3], w01.y));
        sum = __fadd_rn(sum, __fmul_rn(h[6], w23.x));
        sum = __fadd_rn(sum, __fmul_rn(x_cur, w23.y));
        const float act = sum / (1.0f + expf(-sum));
        hidden[idx] = __fadd_rn(hidden[idx], __fadd_rn(gated[idx], act));
#pragma unroll
        for (int r = 0; r < HISTORY - 1; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = x_cur;
        if (snap != nullptr) {
            float* sout = snap + (size_t) t * HISTORY * D + (size_t) c * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) sout[r] = h[r];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) hptr[r] = h[r];
}

// Kernel 2b (slots / P=2): fuses conv_residual_slots + history_slots_snap across PleSlotGroups.
__global__ void __launch_bounds__(256, 4) gfx906_ple_conv_hist_slots_kernel(
    PleSlotGroups grp, const float* __restrict__ normalized, const uint16_t* __restrict__ weights,
    float* __restrict__ hidden, const float* __restrict__ gated, float* __restrict__ snap) {
    const int gi = (int) blockIdx.y;
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (gi >= grp.n || c >= D) return;
    // Constant-index select avoids local-memory spill of pass-by-value `grp`
    float* hbase = grp.history[0];
    int f = grp.first[0];
    int nt = grp.ntok[0];
#pragma unroll
    for (int i = 1; i < kWindowMaxT; ++i) {
        if (gi == i) {
            hbase = grp.history[i];
            f = grp.first[i];
            nt = grp.ntok[i];
        }
    }
    float* hptr = hbase + (size_t) c * HISTORY;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h[r] = hptr[r];
    const uint2 wraw = *reinterpret_cast<const uint2*>(weights + (size_t) c * 4);
    const __half2* wh2 = reinterpret_cast<const __half2*>(&wraw);
    const float2 w01 = __half22float2(wh2[0]);
    const float2 w23 = __half22float2(wh2[1]);
    for (int tl = 0; tl < nt; ++tl) {
        const size_t idx = (size_t) (f + tl) * D + (size_t) c;
        const float x_cur = normalized[idx];
        float sum = __fmul_rn(h[0], w01.x);
        sum = __fadd_rn(sum, __fmul_rn(h[3], w01.y));
        sum = __fadd_rn(sum, __fmul_rn(h[6], w23.x));
        sum = __fadd_rn(sum, __fmul_rn(x_cur, w23.y));
        const float act = sum / (1.0f + expf(-sum));
        hidden[idx] = __fadd_rn(hidden[idx], __fadd_rn(gated[idx], act));
#pragma unroll
        for (int r = 0; r < HISTORY - 1; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = x_cur;
        if (snap != nullptr) {
            float* sout = snap + (size_t) (f + tl) * HISTORY * D + (size_t) c * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) sout[r] = h[r];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) hptr[r] = h[r];
}
