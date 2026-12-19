// engine/src/kernels/cuda/gfx906_qsa_prompt_i8.cuh
// Stage Q4-14 Direction 1: MI50 (gfx906) Native sdot4 (v_dot4_i32_i8) + v_dot2_f32_f16
// INT8-KV (`kv_mode == 1`) Single-Pass Flash QSA Prompt Attention (`SPLIT` FP32-exact & `FAST`).
//
// Closes the +30% INT8 vs FP16 prefill latency gap observed in `prompt_attn_gfx906_kernel<..., 0>`:
//   - Per-head radix-254 split-INT8 Q (`sq0, sq1[, sq2]`, 1x global Q read, |q_i| <= 127):
//     `SPLIT=true` uses 3 int8 bytes (`24-bit` FP32-exact `~6e-8` precision via Horner FMA combine);
//     `SPLIT=false` (`STRATA_PA_FAST=1`) uses 2 bytes (`15-bit`, `~1.5e-5`).
//     Eliminates all 24 VALU/iter `pa906_i8x2_to_h2` K-unpack ops, cuts Q LDS traffic by 25%, and frees VGPRs.
//   - Stages `k_scale` into bank-conflict-free LDS `ks[4][33]` once per chunk alongside `vs[4][33]`,
//     eliminating 50% of QK^T global load instructions (32 coalesced `uint2` vs 1024 scattered `ushort`) and 4 VGPRs.
//   - Replaces 14x-`ds_swizzle` `pa906_reduce12` with DPP-first `pa906_reduce16_dpp` (12x single-cycle DPP + 4x `ds_swizzle`).
//   - Reorders `sph_hi/sph_lo` to `[V_NG][PA906_CH/2][SPH_S]` (`SPH_S=12` for `G=8`): eliminates the 16-way
//     LDS bank conflict on softmax stores (2-way vs 16-way = 8x faster) while preserving 16B-aligned `ds_read_b128`
//     Wave64 broadcasts with `vg_t = readfirstlane(t >> 6)`.
//   - `__launch_bounds__(256, 3)` matches `prompt_attn_gfx906_kernel` occupancy (3 blocks/CU, <=84 VGPRs, 0 B spill).
//
// Opt-out: `STRATA_GFX906_PA_I8_SDOT4=0` falls back to `prompt_attn_gfx906_kernel<SPLIT, GATE, 0>`.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_prompt_attn.cu`
// right after `prompt_attn_gfx906_kernel` under `#if defined(STRATA_HIP_GFX906)`.
// Do not put `#include` directives here.

#pragma once

inline bool gfx906_pa_i8_sdot4_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_GFX906_PA_I8_SDOT4");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ int pa906_sdot4_zero(uint32_t a, uint32_t b) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

__device__ __forceinline__ int pa906_sdot4_acc(uint32_t a, uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4((int) a, (int) b, acc, false);
}

// Max across all 64 lanes of Wave64: 4x DPP + 4x readlane (zero LDS, zero barriers).
__device__ __forceinline__ float pa906_dpp_max64(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return fmaxf(fmaxf(r0, r16), fmaxf(r32, r48));
}

// DPP-first 16-value reduce-scatter across 32 lanes:
// 12x single-cycle DPP (o=1,2) + 4x ds_swizzle (o=4,8,16), replacing 14x ds_swizzle in pa906_reduce12.
__device__ __forceinline__ float pa906_reduce16_dpp(const float (&part)[16], int lane) {
    const bool o1 = (lane & 1) != 0;
    const bool o2 = (lane & 2) != 0;
    const bool o4 = (lane & 4) != 0;
    const bool o8 = (lane & 8) != 0;
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float send = o1 ? part[i] : part[i + 8];
        const float keep = o1 ? part[i + 8] : part[i];
        r8[i] = keep + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, send), 0xb1, 0xf, 0xf, false));
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = o2 ? r8[i] : r8[i + 4];
        const float keep = o2 ? r8[i + 4] : r8[i];
        r4[i] = keep + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, send), 0x4e, 0xf, 0xf, false));
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = o4 ? r4[i] : r4[i + 2];
        const float keep = o4 ? r4[i + 2] : r4[i];
        r2[i] = keep + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, send), 0x101f));
    }
    const float send8 = o8 ? r2[0] : r2[1];
    const float keep8 = o8 ? r2[1] : r2[0];
    float r1 = keep8 + __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, send8), 0x201f));
    r1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, r1), 0x401f));
    return r1;
}

__device__ __forceinline__ int pa906_reduce16_slot(int lane) {
    return ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3);
}

template <bool SPLIT, bool GATE>
__global__ void __launch_bounds__(PA906_TH, 3) gfx906_prompt_attn_i8_sdot4_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap,
    const float* __restrict__ qf = nullptr, uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    static_assert(HD == 256 && KV_Q8_GROUP == 64 && PA906_CH == 32 && PA906_TH == 256 &&
                  G >= 4 && G <= 16 && (G % 4) == 0,
                  "gfx906_prompt_attn_i8_sdot4_kernel expects HD=256, KV_Q8_GROUP=64, CH=32, TH=256, G in {4,8,12,16}");
    constexpr int NG = HD / KV_Q8_GROUP;      // 4 scale groups of 64 dims
    constexpr int SPH_S = (G == 8) ? 12 : G;  // 16B aligned; G=8 -> 12 cuts softmax store conflicts 16-way -> 2-way

    __shared__ __align__(16) int8_t sq0[G][HD];
    __shared__ __align__(16) int8_t sq1[G][HD];
    __shared__ __align__(16) int8_t sq2[SPLIT ? G : 1][SPLIT ? HD : 1];
    __shared__ float sp[G][PA906_CH + 1];
    __shared__ float ks[NG][PA906_CH + 1];
    __shared__ float vs[NG][PA906_CH + 1];
    __shared__ __align__(16) uint32_t sph_hi[NG][PA906_CH / 2][SPH_S];
    __shared__ __align__(16) uint32_t sph_lo[SPLIT ? NG : 1][SPLIT ? (PA906_CH / 2) : 1][SPLIT ? SPH_S : 1];
    __shared__ __align__(16) long long srow[PA906_CH];
    __shared__ float qdown[G], mrow[G], lsum[G], alpha[G];
    __shared__ float vup[NG], vdown[NG];

    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const int t = (int) threadIdx.x, lane64 = t & 63, lane = t & 31, warp = t >> 5;
    const int vg_t = __builtin_amdgcn_readfirstlane(t >> 6);   // 0..3, Wave64-uniform SGPR
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __builtin_amdgcn_readfirstlane(__ldg(steps + (size_t) qi * kStepCount + kStepWidth));
    if (n <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if constexpr (GATE) o16[(size_t) qi * ld16 + (size_t) (kvh * G + h) * HD + t] = 0;
            else attn[(size_t) h * HD + t] = 0.0f;
        }
        return;
    }

    // Prologue: 1x global Q read + per-head radix-254 split-INT8 quantization (`|i0|,|i1|,|i2| <= 127`, 24-bit FP32-exact).
    // Uses `sp[h][0..3]` temporarily to reduce the 4 Wave64 maxima across all 256 dims.
    {
        float qv[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            qv[h] = q[(size_t) h * HD + t];
            const float m64 = pa906_dpp_max64(fabsf(qv[h]));
            if (lane64 == 0) sp[h][vg_t] = m64;
        }
        if (t < G) { mrow[t] = -INFINITY; lsum[t] = 0.0f; }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float qm = fmaxf(fmaxf(sp[h][0], sp[h][1]), fmaxf(sp[h][2], sp[h][3]));
            const float qup = qm > 1e-30f ? (127.0f / qm) : 0.0f;
            if (t == 0) qdown[h] = qm > 1e-30f ? ((qm * (1.0f / 127.0f)) * scale_log2) : 0.0f;
            const float v0 = qv[h] * qup;
            int i0 = __float2int_rn(v0);
            i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
            const float v1 = (v0 - (float) i0) * 254.0f;
            int i1 = __float2int_rn(v1);
            i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
            sq0[h][t] = (int8_t) i0;
            sq1[h][t] = (int8_t) i1;
            if constexpr (SPLIT) {
                const float v2 = (v1 - (float) i1) * 254.0f;
                int i2 = __float2int_rn(v2);
                i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                sq2[h][t] = (int8_t) i2;
            }
        }
    }

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int n_chunks = (n + PA906_CH - 1) / PA906_CH;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0_base = ci * PA906_CH;
        const int n_here = min(PA906_CH, n - c0_base);
        if (t < PA906_CH) {
            long long r = -1;
            if (t < n_here) {
                const int cell = __ldg(ids + c0_base + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
            if (r >= 0) {
                const uint2 ksc4 = __ldg(reinterpret_cast<const uint2*>(p.k_scale + r * NG));
                ks[0][t] = __half2float(__ushort_as_half((uint16_t) (ksc4.x & 0xffffu)));
                ks[1][t] = __half2float(__ushort_as_half((uint16_t) (ksc4.x >> 16)));
                ks[2][t] = __half2float(__ushort_as_half((uint16_t) (ksc4.y & 0xffffu)));
                ks[3][t] = __half2float(__ushort_as_half((uint16_t) (ksc4.y >> 16)));
                const uint2 vsc4 = __ldg(reinterpret_cast<const uint2*>(p.v_scale + r * NG));
                vs[0][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.x & 0xffffu)));
                vs[1][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.x >> 16)));
                vs[2][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.y & 0xffffu)));
                vs[3][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.y >> 16)));
            } else {
                ks[0][t] = 0.0f; ks[1][t] = 0.0f; ks[2][t] = 0.0f; ks[3][t] = 0.0f;
                vs[0][t] = 0.0f; vs[1][t] = 0.0f; vs[2][t] = 0.0f; vs[3][t] = 0.0f;
            }
        }
        __syncthreads();   // Barrier #1: sq0/1/2 (ci==0), srow, ks, vs ready; previous chunk's PV done.

        // Per-group V scale normalization (warps 0..3 -> ready after Barrier #2).
        if (warp < NG) {
            const float vm = pa906_dpp_max32(fabsf(vs[warp][lane]), lane64);
            if (lane == 0) {
                vup[warp]   = vm > 1e-30f ? (16384.0f / vm) : 0.0f;
                vdown[warp] = vm > 1e-30f ? (vm * (1.0f / 16384.0f)) : 0.0f;
            }
        }

        // Phase 1: Pipelined uint2 K loads + native sdot4 QK^T (zero K unpack, zero k_scale global loads).
        auto load_kq = [&](int c) -> uint2 {
            const long long row = (c < n_here) ? srow[c] : -1LL;
            return row >= 0 ? __ldg(reinterpret_cast<const uint2*>(p.k_q + row * HD + lane * 8)) : make_uint2(0u, 0u);
        };
        const int kg = lane >> 3;
        if constexpr (G == 8) {
            uint2 nk0 = load_kq(warp);
            uint2 nk1 = load_kq(warp + 8);
            for (int ic = 0; ic < 4; ic += 2) {
                const int c0 = warp + ic * 8;
                const int c1 = c0 + 8;
                const uint2 kraw0 = nk0, kraw1 = nk1;
                if (ic + 2 < 4) {
                    nk0 = load_kq(c0 + 16);
                    nk1 = load_kq(c1 + 16);
                }
                const bool ok0 = (c0 < n_here && srow[c0] >= 0);
                const bool ok1 = (c1 < n_here && srow[c1] >= 0);
                if (!ok0 && !ok1) {
                    if (lane < G) { sp[lane][c0] = -INFINITY; sp[lane][c1] = -INFINITY; }
                    continue;
                }
                const float ksc0 = ks[kg][c0];
                const float ksc1 = ks[kg][c1];
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint2 q0 = *reinterpret_cast<const uint2*>(&sq0[h][lane * 8]);
                    int a0 = pa906_sdot4_zero(q0.x, kraw0.x); a0 = pa906_sdot4_acc(q0.y, kraw0.y, a0);
                    int b0 = pa906_sdot4_zero(q0.x, kraw1.x); b0 = pa906_sdot4_acc(q0.y, kraw1.y, b0);
                    const uint2 q1 = *reinterpret_cast<const uint2*>(&sq1[h][lane * 8]);
                    int a1 = pa906_sdot4_zero(q1.x, kraw0.x); a1 = pa906_sdot4_acc(q1.y, kraw0.y, a1);
                    int b1 = pa906_sdot4_zero(q1.x, kraw1.x); b1 = pa906_sdot4_acc(q1.y, kraw1.y, b1);
                    float fa = (float) a0, fb = (float) b0;
                    if constexpr (SPLIT) {
                        const uint2 q2 = *reinterpret_cast<const uint2*>(&sq2[h][lane * 8]);
                        int a2 = pa906_sdot4_zero(q2.x, kraw0.x); a2 = pa906_sdot4_acc(q2.y, kraw0.y, a2);
                        int b2 = pa906_sdot4_zero(q2.x, kraw1.x); b2 = pa906_sdot4_acc(q2.y, kraw1.y, b2);
                        fa = fmaf(fmaf((float) a2, (1.0f / 254.0f), (float) a1), (1.0f / 254.0f), fa);
                        fb = fmaf(fmaf((float) b2, (1.0f / 254.0f), (float) b1), (1.0f / 254.0f), fb);
                    } else {
                        fa = fmaf((float) a1, (1.0f / 254.0f), fa);
                        fb = fmaf((float) b1, (1.0f / 254.0f), fb);
                    }
                    part[h]     = fa * ksc0;
                    part[h + 8] = fb * ksc1;
                }
                const float score = pa906_reduce16_dpp(part, lane);
                if (lane < 16) {
                    const int sid = pa906_reduce16_slot(lane);
                    if (sid < 8) sp[sid][c0]     = ok0 ? (score * qdown[sid]) : -INFINITY;
                    else         sp[sid - 8][c1] = ok1 ? (score * qdown[sid - 8]) : -INFINITY;
                }
            }
        } else {
            uint2 nk = load_kq(warp);
            for (int ic = 0; ic < 4; ++ic) {
                const int c = warp + ic * 8;
                const uint2 kraw = nk;
                if (ic + 1 < 4) nk = load_kq(c + 8);
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -INFINITY;
                    continue;
                }
                const float ksc = ks[kg][c];
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint2 q0 = *reinterpret_cast<const uint2*>(&sq0[h][lane * 8]);
                    int a0 = pa906_sdot4_zero(q0.x, kraw.x); a0 = pa906_sdot4_acc(q0.y, kraw.y, a0);
                    const uint2 q1 = *reinterpret_cast<const uint2*>(&sq1[h][lane * 8]);
                    int a1 = pa906_sdot4_zero(q1.x, kraw.x); a1 = pa906_sdot4_acc(q1.y, kraw.y, a1);
                    float fa = (float) a0;
                    if constexpr (SPLIT) {
                        const uint2 q2 = *reinterpret_cast<const uint2*>(&sq2[h][lane * 8]);
                        int a2 = pa906_sdot4_zero(q2.x, kraw.x); a2 = pa906_sdot4_acc(q2.y, kraw.y, a2);
                        fa = fmaf(fmaf((float) a2, (1.0f / 254.0f), (float) a1), (1.0f / 254.0f), fa);
                    } else {
                        fa = fmaf((float) a1, (1.0f / 254.0f), fa);
                    }
                    part[h] = fa * ksc;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float score = pa906_reduce16_dpp(part, lane);
                if (lane < 16) {
                    const int head = pa906_reduce16_slot(lane);
                    if (head < G) sp[head][c] = score * qdown[head];
                }
            }
        }
        __syncthreads();   // Barrier #2: sp, vup, vdown ready.

        // Phase 2: Online softmax + bank-conflict-reduced transposed half2 sph_hi / sph_lo.
        for (int h = warp; h < G; h += 8) {
            const float sc = sp[h][lane];
            const float mx = pa906_dpp_max32(sc, lane64);
            const float m_old = mrow[h];
            const float m_new = fmaxf(m_old, mx);
            const float e0 = (sc == -INFINITY) ? 0.0f : exp2f(sc - m_new);
            const float sum = pa906_dpp_sum32(e0, lane64);
            const float e1 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, e0), 0xb1, 0xf, 0xf, false));
            if ((lane & 1) == 0) {
                const int cp = lane >> 1;
#pragma unroll
                for (int vg = 0; vg < NG; ++vg) {
                    const float vu = vup[vg];
                    const float p0 = e0 * (vs[vg][lane] * vu);
                    const float p1 = e1 * (vs[vg][lane + 1] * vu);
                    const _Float16 hi0 = (_Float16) p0, hi1 = (_Float16) p1;
                    sph_hi[vg][cp][h] = pa906_pack_h2(hi0, hi1);
                    if constexpr (SPLIT)
                        sph_lo[vg][cp][h] = pa906_pack_h2((_Float16) (p0 - (float) hi0), (_Float16) (p1 - (float) hi1));
                }
            }
            if (lane == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                alpha[h] = a;
                lsum[h] = fmaf(lsum[h], a, sum);
                mrow[h] = m_new;
            }
        }
        __syncthreads();   // Barrier #3: sph_hi, sph_lo, alpha ready.

        // Phase 3: 4-way pipelined uint8 V loads + v_pk_add_f16 unpack + SGPR-broadcast ds_read_b128 + v_dot2_f32_f16.
        float tmp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) tmp[h] = 0.0f;
        const int n_pairs = (n_here + 1) >> 1;
        auto load_vpair = [&](int cp, uint8_t& v0, uint8_t& v1) {
            const long long r0 = srow[2 * cp], r1 = srow[2 * cp + 1];
            v0 = r0 >= 0 ? (uint8_t) __ldg(p.v_q + r0 * HD + t) : (uint8_t) 0u;
            v1 = r1 >= 0 ? (uint8_t) __ldg(p.v_q + r1 * HD + t) : (uint8_t) 0u;
        };
        auto accum_vpair = [&](int cp, uint8_t cv0, uint8_t cv1) {
            const uint32_t vb = pa906_u8pair_to_h2(cv0, cv1);
            const uint4* ph4 = reinterpret_cast<const uint4*>(&sph_hi[vg_t][cp][0]);
#pragma unroll
            for (int i = 0; i < G / 4; ++i) {
                const uint4 p4 = ph4[i];
                tmp[4 * i + 0] = pa906_fdot2(p4.x, vb, tmp[4 * i + 0]);
                tmp[4 * i + 1] = pa906_fdot2(p4.y, vb, tmp[4 * i + 1]);
                tmp[4 * i + 2] = pa906_fdot2(p4.z, vb, tmp[4 * i + 2]);
                tmp[4 * i + 3] = pa906_fdot2(p4.w, vb, tmp[4 * i + 3]);
            }
            if constexpr (SPLIT) {
                const uint4* pl4 = reinterpret_cast<const uint4*>(&sph_lo[vg_t][cp][0]);
#pragma unroll
                for (int i = 0; i < G / 4; ++i) {
                    const uint4 l4 = pl4[i];
                    tmp[4 * i + 0] = pa906_fdot2(l4.x, vb, tmp[4 * i + 0]);
                    tmp[4 * i + 1] = pa906_fdot2(l4.y, vb, tmp[4 * i + 1]);
                    tmp[4 * i + 2] = pa906_fdot2(l4.z, vb, tmp[4 * i + 2]);
                    tmp[4 * i + 3] = pa906_fdot2(l4.w, vb, tmp[4 * i + 3]);
                }
            }
        };
        uint8_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        if (n_pairs > 0) load_vpair(0, a0, a1);
        if (n_pairs > 1) load_vpair(1, b0, b1);
        for (int cp = 0; cp < n_pairs; cp += 2) {
            const uint8_t ca0 = a0, ca1 = a1;
            if (cp + 2 < n_pairs) load_vpair(cp + 2, a0, a1);
            accum_vpair(cp, ca0, ca1);
            if (cp + 1 < n_pairs) {
                const uint8_t cb0 = b0, cb1 = b1;
                if (cp + 3 < n_pairs) load_vpair(cp + 3, b0, b1);
                accum_vpair(cp + 1, cb0, cb1);
            }
        }
        const float vd = vdown[vg_t];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(acc[h], alpha[h], tmp[h] * vd);
        if (ci + 1 < n_chunks) __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = lsum[h];
        const float a = l > 0.0f ? (acc[h] / l) : 0.0f;
        if constexpr (GATE) {
            const int hh = kvh * G + h;
            const float g = qf[(size_t) qi * n_head * 2 * HD + (size_t) hh * 2 * HD + HD + t];
            o16[(size_t) qi * ld16 + (size_t) hh * HD + t] = __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-g)))));
        } else {
            attn[(size_t) h * HD + t] = a;
        }
    }
}
