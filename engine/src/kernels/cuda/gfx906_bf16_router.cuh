// engine/src/kernels/cuda/gfx906_bf16_router.cuh
// Stage Q4-9 (OPT-2B Part 2): MI50 (gfx906) high-MLP Wave64 BF16/FP32 GEMV kernels
// for router (256+1 x 2048), QSA indexer (128+512 x 2048), and general n_in % 512 == 0 shapes.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `native_bf16.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.
//
// Root causes fixed vs Stage Q4-3 `bf16_f32_mmvf_wave64_kernel`:
//   1. Half-pass weight unpacking (lo-4 `xa`, hi-4 `xb`) + wave-uniform SGPR base pointers
//      eliminate 64 serialized `global_load_dwordx4 -> s_waitcnt vmcnt(0)` stalls while
//      keeping VGPRs <= 62 (0 B spill, 4 waves/SIMD).
//   2. `__builtin_nontemporal_load` (`slc`) streams BF16 weights without evicting shared `x`.
//   3. In-CTA multi-wave Split-K (`NW = 2` or `4` Wave64s/CTA along K with a tiny <= 128 B
//      LDS reduction) saturates all 60 MI50 CUs (1..2 K-steps/wave for n_in=2048).

#pragma once

__device__ __forceinline__ bf16_u32x4a4 bf16_nt_load_u32x4(const bf16_u32x4a4* p) {
    return __builtin_nontemporal_load(p);
}

template <int NT>
__device__ __forceinline__ void bf16_eval_half_r1(
    uint32_t w01, uint32_t w23, const float4* __restrict__ x4_it, int64_t ldx4, int l2, float (&acc)[NT]) {
    const float f0 = __uint_as_float(w01 << 16);
    const float f1 = __uint_as_float(w01 & 0xffff0000u);
    const float f2 = __uint_as_float(w23 << 16);
    const float f3 = __uint_as_float(w23 & 0xffff0000u);

    constexpr int B = (NT <= 4) ? NT : 4;
    float4 xa[B];
#pragma unroll
    for (int k = 0; k < B; ++k) xa[k] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
    if constexpr (NT <= 4) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            float a = acc[k];
            a = fmaf(f0, xa[k].x, a);
            a = fmaf(f1, xa[k].y, a);
            a = fmaf(f2, xa[k].z, a);
            a = fmaf(f3, xa[k].w, a);
            acc[k] = a;
        }
    } else {
        float4 xb[NT - 4];
#pragma unroll
        for (int k = 4; k < NT; ++k) xb[k - 4] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a = acc[k];
            a = fmaf(f0, xa[k].x, a);
            a = fmaf(f1, xa[k].y, a);
            a = fmaf(f2, xa[k].z, a);
            a = fmaf(f3, xa[k].w, a);
            acc[k] = a;
        }
#pragma unroll
        for (int k = 4; k < NT; ++k) {
            float a = acc[k];
            a = fmaf(f0, xb[k - 4].x, a);
            a = fmaf(f1, xb[k - 4].y, a);
            a = fmaf(f2, xb[k - 4].z, a);
            a = fmaf(f3, xb[k - 4].w, a);
            acc[k] = a;
        }
    }
}

template <int NT>
__device__ __forceinline__ void bf16_eval_half_r2(
    uint32_t a01, uint32_t a23, uint32_t b01, uint32_t b23,
    const float4* __restrict__ x4_it, int64_t ldx4, int l2, float (&acc0)[NT], float (&acc1)[NT]) {
    const float fa0 = __uint_as_float(a01 << 16), fa1 = __uint_as_float(a01 & 0xffff0000u);
    const float fa2 = __uint_as_float(a23 << 16), fa3 = __uint_as_float(a23 & 0xffff0000u);
    const float fb0 = __uint_as_float(b01 << 16), fb1 = __uint_as_float(b01 & 0xffff0000u);
    const float fb2 = __uint_as_float(b23 << 16), fb3 = __uint_as_float(b23 & 0xffff0000u);

    constexpr int B = (NT <= 4) ? NT : 4;
    float4 xa[B];
#pragma unroll
    for (int k = 0; k < B; ++k) xa[k] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
#pragma unroll
    for (int k = 0; k < B; ++k) {
        float u0 = acc0[k], u1 = acc1[k];
        u0 = fmaf(fa0, xa[k].x, u0); u1 = fmaf(fb0, xa[k].x, u1);
        u0 = fmaf(fa1, xa[k].y, u0); u1 = fmaf(fb1, xa[k].y, u1);
        u0 = fmaf(fa2, xa[k].z, u0); u1 = fmaf(fb2, xa[k].z, u1);
        u0 = fmaf(fa3, xa[k].w, u0); u1 = fmaf(fb3, xa[k].w, u1);
        acc0[k] = u0; acc1[k] = u1;
    }
    if constexpr (NT > 4) {
        float4 xb[NT - 4];
#pragma unroll
        for (int k = 4; k < NT; ++k) xb[k - 4] = (x4_it + (size_t) k * (size_t) ldx4)[l2];
#pragma unroll
        for (int k = 4; k < NT; ++k) {
            float u0 = acc0[k], u1 = acc1[k];
            u0 = fmaf(fa0, xb[k - 4].x, u0); u1 = fmaf(fb0, xb[k - 4].x, u1);
            u0 = fmaf(fa1, xb[k - 4].y, u0); u1 = fmaf(fb1, xb[k - 4].y, u1);
            u0 = fmaf(fa2, xb[k - 4].z, u0); u1 = fmaf(fb2, xb[k - 4].z, u1);
            u0 = fmaf(fa3, xb[k - 4].w, u0); u1 = fmaf(fb3, xb[k - 4].w, u1);
            acc0[k] = u0; acc1[k] = u1;
        }
    }
}

template <int NT, int RPB, int NW, bool AUX>
__launch_bounds__(64 * NW, (NW == 4) ? 2 : 4)
__global__ void gfx906_bf16_w64_v2_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1, int n_out1,
    const uint16_t* __restrict__ w2, float* __restrict__ y2, int64_t ldy2, int n_out2, int b1, int n_in) {
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w_id = (NW > 1) ? __builtin_amdgcn_readfirstlane(tid >> 6) : 0;
    int bx = int(blockIdx.x);
    const uint16_t* w = w1;
    float* y = y1;
    int64_t ldy = ldy1;
    int n_out = n_out1;
    if constexpr (AUX) {
        if (bx >= b1) {
            bx -= b1;
            w = w2;
            y = y2;
            ldy = ldy2;
            n_out = n_out2;
        }
    }
    const int row0 = bx * RPB;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int64_t ldx4 = ldx >> 2;
    const int n_it = n_in >> 9;
    const int l2 = l << 1;

    __shared__ float s_part[(NW > 1) ? NW : 1][RPB * NT];

    if constexpr (RPB == 1) {
        const bf16_u32x4a4* w4 = reinterpret_cast<const bf16_u32x4a4*>(w + (size_t) row0 * (size_t) n_in) + l;
        float acc[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

        if (w_id < n_it) {
            bf16_u32x4a4 wv = bf16_nt_load_u32x4(w4 + (size_t) w_id * 64);
            for (int it = w_id; it < n_it; it += NW) {
                const int it_nxt = it + NW;
                bf16_u32x4a4 wv_nxt = {};
                if (it_nxt < n_it) wv_nxt = bf16_nt_load_u32x4(w4 + (size_t) it_nxt * 64);
                const float4* x4_it = x4 + (it << 7);
                bf16_eval_half_r1<NT>(wv[0], wv[1], x4_it, ldx4, l2, acc);
                bf16_eval_half_r1<NT>(wv[2], wv[3], x4_it + 1, ldx4, l2, acc);
                wv = wv_nxt;
            }
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float s = bf16_w64_dpp_sum(acc[k]);
            if constexpr (NW == 1) {
                if (l == 0) y[(size_t) k * (size_t) ldy + row0] = s;
            } else {
                if (l == 0) s_part[w_id][k] = s;
            }
        }
        if constexpr (NW > 1) {
            __syncthreads();
            if (w_id == 0 && l < NT) {
                float s = s_part[0][l];
#pragma unroll
                for (int j = 1; j < NW; ++j) s += s_part[j][l];
                y[(size_t) l * (size_t) ldy + row0] = s;
            }
        }
    } else {
        const bool two = (row0 + 1 < n_out);
        const bf16_u32x4a4* wa4 = reinterpret_cast<const bf16_u32x4a4*>(w + (size_t) row0 * (size_t) n_in) + l;
        const bf16_u32x4a4* wb4 = two ? reinterpret_cast<const bf16_u32x4a4*>(w + (size_t) (row0 + 1) * (size_t) n_in) + l : wa4;
        float acc0[NT], acc1[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

        if (w_id < n_it) {
            for (int it = w_id; it < n_it; it += NW) {
                const bf16_u32x4a4 wva = bf16_nt_load_u32x4(wa4 + (size_t) it * 64);
                const bf16_u32x4a4 wvb = bf16_nt_load_u32x4(wb4 + (size_t) it * 64);
                const float4* x4_it = x4 + (it << 7);
                bf16_eval_half_r2<NT>(wva[0], wva[1], wvb[0], wvb[1], x4_it, ldx4, l2, acc0, acc1);
                bf16_eval_half_r2<NT>(wva[2], wva[3], wvb[2], wvb[3], x4_it + 1, ldx4, l2, acc0, acc1);
            }
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float s0 = bf16_w64_dpp_sum(acc0[k]);
            const float s1 = bf16_w64_dpp_sum(acc1[k]);
            if constexpr (NW == 1) {
                if (l == 0) {
                    y[(size_t) k * (size_t) ldy + row0] = s0;
                    if (two) y[(size_t) k * (size_t) ldy + row0 + 1] = s1;
                }
            } else {
                if (l == 0) {
                    s_part[w_id][k] = s0;
                    s_part[w_id][NT + k] = s1;
                }
            }
        }
        if constexpr (NW > 1) {
            __syncthreads();
            if (w_id == 0 && l < 2 * NT) {
                float s = s_part[0][l];
#pragma unroll
                for (int j = 1; j < NW; ++j) s += s_part[j][l];
                const int r = (l < NT) ? 0 : 1;
                const int k = (l < NT) ? l : (l - NT);
                if (r == 0 || two) y[(size_t) k * (size_t) ldy + row0 + r] = s;
            }
        }
    }
}

// Opt-out feature flag: STRATA_BF16_W64_V2=0 reverts to Stage Q4-3 bf16_f32_mmvf_wave64_kernel.
inline int bf16_w64_v2_mode() {
    static const int mode = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return 0;
        const char* v = std::getenv("STRATA_BF16_W64_V2");
        if (!v || !v[0]) return 1;
        return std::atoi(v);
    }();
    return mode;
}

template <int RPB, int NW, bool AUX>
inline void launch_bf16_w64_v2_cfg(
    const float* x, int64_t ldx, const uint16_t* w1, float* y1, int64_t ldy1, int n_out1,
    const uint16_t* w2, float* y2, int64_t ldy2, int n_out2, int n_in, int n_tok, cudaStream_t st) {
    const int b1 = (n_out1 + RPB - 1) / RPB;
    const int b2 = AUX ? ((n_out2 + RPB - 1) / RPB) : 0;
    const unsigned grid = (unsigned) (b1 + b2);
    const unsigned blk = (unsigned) (64 * NW);
    switch (n_tok) {
        case 1: gfx906_bf16_w64_v2_kernel<1, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 2: gfx906_bf16_w64_v2_kernel<2, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 3: gfx906_bf16_w64_v2_kernel<3, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 4: gfx906_bf16_w64_v2_kernel<4, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 5: gfx906_bf16_w64_v2_kernel<5, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 6: gfx906_bf16_w64_v2_kernel<6, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        case 7: gfx906_bf16_w64_v2_kernel<7, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
        default: gfx906_bf16_w64_v2_kernel<8, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, b1, n_in); break;
    }
}

template <bool AUX>
inline bool launch_w64_bf16_v2(
    const float* x, int64_t ldx, const uint16_t* w1, float* y1, int64_t ldy1, int n_out1,
    const uint16_t* w2, float* y2, int64_t ldy2, int n_out2, int n_in, int n_tok, cudaStream_t st) {
    const int mode = bf16_w64_v2_mode();
    if (mode == 0) return false;
    const int n_it = n_in >> 9;
    const bool div4 = (n_it >= 4) && ((n_it & 3) == 0);
    const bool div2 = (n_it >= 2) && ((n_it & 1) == 0);
    const int n_out_tot = AUX ? (n_out1 + n_out2) : n_out1;

    if (div4) {
        if (n_tok <= 2 || (n_tok <= 4 && n_out_tot <= 384)) {
            launch_bf16_w64_v2_cfg<1, 4, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
        } else if (n_out_tot <= 384) {
            launch_bf16_w64_v2_cfg<1, 2, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
        } else {
            launch_bf16_w64_v2_cfg<2, 2, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
        }
        return true;
    }
    if (div2) {
        if (n_tok <= 2 || n_out_tot <= 384) {
            launch_bf16_w64_v2_cfg<1, 2, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
        } else {
            launch_bf16_w64_v2_cfg<2, 2, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
        }
        return true;
    }
    launch_bf16_w64_v2_cfg<1, 1, AUX>(x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok, st);
    return true;
}
