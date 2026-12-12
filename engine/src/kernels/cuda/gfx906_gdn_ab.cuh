#pragma once
// Stage Q4-10 (gfx906): Wave64 1-Read Multi-Token Split-K GDN alpha/beta projection (+0 B VRAM).
//
// Replaces `gdn_ab_multi_gfx906_kernel` (dim3(32, T) x 64T, which re-read the 30L BF16 alpha/beta
// weights T times across tokens and under-occupied the 60 CUs at T=1..2) with a single 256-thread
// (4-Wave64) CTA per output row (2*h_v = 64 CTAs on q4_lite, 96 CTAs on flash_next):
//   - Reads each BF16 weight row ONCE via non-temporal address_space(1) `global_load_dwordx4 slc`
//     and shares it across all T=1..8 tokens (100% exact FP32 arithmetic, 0 quantization error).
//   - For n_embd=2048 (q4_lite): 2048/8 = 256 uint4s = 1 load per thread across 4 Wave64s,
//     pure ALU DPP 64-lane reduction (0 ds_bpermute), 128 B LDS wave sum, 23 VGPRs, 0 B spill.
//   - General loop handles any n_embd % 8 == 0 (including flash_next n_embd=2560, h_v=48).
//
// Feature flag:
//   STRATA_GDN_AB_W64=0  opt-out back to gdn_ab_multi_gfx906_kernel (also off when STRATA_BIT_EXACT=1)

#if defined(STRATA_HIP_GFX906)

namespace gfx906_gdn_ab {

using GPtr     = const uint8_t __attribute__((address_space(1)))*;
using U32x4a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ GPtr u_gptr(const void* p) {
    const uint64_t v = reinterpret_cast<uintptr_t>(p);
    return reinterpret_cast<GPtr>(
        (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(int(v >> 32)))) << 32) |
        uint32_t(__builtin_amdgcn_readfirstlane(int(v))));
}

__device__ __forceinline__ U32x4a4 nt_load4(GPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(reinterpret_cast<const U32x4a4 __attribute__((address_space(1)))*>(base + byte_off));
}

__device__ __forceinline__ float dpp_sum64(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return (r0 + r16) + (r32 + r48);
}

inline bool enabled() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_GDN_AB_W64");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

}  // namespace gfx906_gdn_ab

template <int T>
__launch_bounds__(256, 4)
__global__ void gfx906_gdn_ab_w64_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int n_embd, int h_v) {
    __shared__ float s_part[4][T];
    const int row = int(blockIdx.x);
    const bool is_beta = (row >= h_v);
    const int r = is_beta ? (row - h_v) : row;
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int n8 = n_embd >> 3;

    gfx906_gdn_ab::GPtr wbase = gfx906_gdn_ab::u_gptr((is_beta ? wb : wa) + std::size_t(r) * std::size_t(n_embd));

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    auto eval_j = [&](int j) {
        const gfx906_gdn_ab::U32x4a4 wv = gfx906_gdn_ab::nt_load4(wbase, uint32_t(j) * 16u);
        const float w0 = __uint_as_float(wv[0] << 16);
        const float w1 = __uint_as_float(wv[0] & 0xffff0000u);
        const float w2 = __uint_as_float(wv[1] << 16);
        const float w3 = __uint_as_float(wv[1] & 0xffff0000u);
        const float w4 = __uint_as_float(wv[2] << 16);
        const float w5 = __uint_as_float(wv[2] & 0xffff0000u);
        const float w6 = __uint_as_float(wv[3] << 16);
        const float w7 = __uint_as_float(wv[3] & 0xffff0000u);
        const int xoff = j * 8;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xt = x + std::size_t(t) * std::size_t(n_embd) + xoff;
            const float4 xa = *reinterpret_cast<const float4*>(xt);
            const float4 xb = *reinterpret_cast<const float4*>(xt + 4);
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    };

    if (n8 == 256) {
        eval_j(w * 64 + l);
    } else {
        for (int j = w * 64 + l; j < n8; j += 256) eval_j(j);
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float ws = gfx906_gdn_ab::dpp_sum64(acc[t]);
        if (l == 0) s_part[w][t] = ws;
    }
    __syncthreads();

    if (w == 0 && l < T) {
        const float a = (s_part[0][l] + s_part[1][l]) + (s_part[2][l] + s_part[3][l]);
        if (is_beta) {
            beta[std::size_t(l) * std::size_t(h_v) + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
            gate[std::size_t(l) * std::size_t(h_v) + r] = sp * ssm_a[r];
        }
    }
}

inline bool launch_gdn_ab_w64_gfx906(
    const float* x, const uint16_t* wa, const uint16_t* wb, const float* dt, const float* ssm_a,
    float* gate, float* beta, int n_embd, int h_v, int n_tok, cudaStream_t st) {
    if (!gfx906_gdn_ab::enabled() || n_tok < 1 || n_tok > 8 || (n_embd & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(wa) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(wb) & 3u) != 0)
        return false;
    const unsigned grid = unsigned(2 * h_v);
    switch (n_tok) {
        case 1: gfx906_gdn_ab_w64_kernel<1><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 2: gfx906_gdn_ab_w64_kernel<2><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 3: gfx906_gdn_ab_w64_kernel<3><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 4: gfx906_gdn_ab_w64_kernel<4><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 5: gfx906_gdn_ab_w64_kernel<5><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 6: gfx906_gdn_ab_w64_kernel<6><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        case 7: gfx906_gdn_ab_w64_kernel<7><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
        default: gfx906_gdn_ab_w64_kernel<8><<<grid, 256, 0, st>>>(x, wa, wb, dt, ssm_a, gate, beta, n_embd, h_v); break;
    }
    return true;
}

#endif  // STRATA_HIP_GFX906
