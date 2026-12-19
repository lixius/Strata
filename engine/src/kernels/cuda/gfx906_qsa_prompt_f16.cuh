// engine/src/kernels/cuda/gfx906_qsa_prompt_f16.cuh
// Stage Q4-15 Step 2: MI50 (gfx906) Dedicated FP16-KV (`KV_KIND == 1`) Single-Pass Flash QSA Prompt Attention.
//
// Eliminates 6 concrete bottlenecks in the shared `prompt_attn_gfx906_kernel<SPLIT, GATE, 1>` template:
//   1. Doubles chunk size `CH = 32 -> 64`: halves `__syncthreads()` barriers (`260 -> 132`), halves `alpha`
//      rescaling, and runs full Wave64 online softmax (`pa906_dpp_max64` + `pa906_dpp_sum64`).
//   2. Replaces 14x-`ds_swizzle` `pa906_reduce12` with DPP-first `pa906_reduce16_dpp` (4x `ds_swizzle` + 12x DPP).
//   3. Eliminates 2-way LDS bank conflicts on `sqh`/`sql` reads via `[G][4][68]` (+2 dword/8-lane pad -> conflict-free
//      `ds_read2_b64`), cuts softmax store conflicts on `sph_hi`/`sph_lo` via `SPH_S = (G == 8) ? 12 : G`, and reads Q once.
//   4. Vectorized 2-dim/thread split-pair PV (`global_load_dword` + `v_perm_b32` 2x2 half transpose, `readfirstlane`
//      SGPR row offsets): cuts V load instructions, PV iterations, and `sph` `ds_read_b128` traffic by 2x; folds
//      `1/16384` into final `lsum` (eliminating `tmp[G]` VGPRs) and reduces halves once per query via aliased `u_sqh.red`.
//   5. Dedicated FP16-only kernel (`int32_t srow[64]`, SGPR `qdown`, `sched_barrier(0)` QK^T pacing): fits `<=64 VGPR`
//      with `0 B` spill and `14,208 B` LDS on `G == 8` -> **4 blocks/CU (+33% occupancy)** (`3 blocks/CU` on `G == 12`).
//   6. Supports both `q4_lite` (`G == 8`, `14,208 B` LDS) and `flash_next` (`G == 12`, `19,648 B` LDS).
//
// Feature gate:
//   STRATA_GFX906_PA_F16_V2=0  opt-out back to `prompt_attn_gfx906_kernel<SPLIT, GATE, 1>` (auto-off under STRATA_BIT_EXACT=1)
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_prompt_attn.cu`
// right after `#include "gfx906_qsa_prompt_i8.cuh"` under `#if defined(STRATA_HIP_GFX906)`.
// Do not put `#include` directives here.

#pragma once

inline bool gfx906_pa_f16_v2_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_GFX906_PA_F16_V2");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

struct __attribute__((aligned(8))) Pa906U4a8 {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ int pa906_pin_v(int x) {
    asm("" : "+v"(x));
    return x;
}

__device__ __forceinline__ float pa906_fdot2_zero(uint32_t a, uint32_t b) {
    float r;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

// Sum across all 64 lanes of Wave64: 4x DPP + 4x readlane (zero LDS, zero barriers).
__device__ __forceinline__ float pa906_dpp_sum64(float v) {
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

template <bool SPLIT, bool GATE>
__global__ void __launch_bounds__(PA906_TH, (G <= 8) ? 4 : 3) gfx906_prompt_attn_f16_v2_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap,
    const float* __restrict__ qf = nullptr, uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    static_assert(HD == 256 && PA906_TH == 256 && G >= 4 && G <= 16 && (G % 4) == 0,
                  "gfx906_prompt_attn_f16_v2_kernel expects HD=256, TH=256, G in {4,8,12,16}");
    constexpr int F16_CH = 64;
    constexpr int F16_PAIRS = F16_CH / 2;
    constexpr int F16_SPH_S = (G == 8) ? 12 : G;

    __shared__ __align__(16) union {
        _Float16 sq[G][SPLIT ? 2 : 1][4][68];
        float red[4][HD];
    } u_sq;
    __shared__ float sp[G][F16_CH + 1];
    __shared__ __align__(16) uint32_t sph_hi[F16_PAIRS][F16_SPH_S];
    __shared__ __align__(16) uint32_t sph_lo[SPLIT ? F16_PAIRS : 1][SPLIT ? F16_SPH_S : 1];
    __shared__ __align__(16) int32_t srow[F16_CH];
    __shared__ float mrow[G], lsum[G], alpha[G];

    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(t >> 6);        // 0..3 (Wave64 id, SGPR)
    const int half_id = __builtin_amdgcn_readfirstlane(t >> 7);     // 0..1 (128T half id, SGPR)

    q += static_cast<size_t>(qi) * n_head * HD + static_cast<size_t>(kvh) * G * HD;
    if constexpr (!GATE) attn += static_cast<size_t>(qi) * n_head * HD + static_cast<size_t>(kvh) * G * HD;
    ids += static_cast<size_t>(qi) * cap;
    const int n = __builtin_amdgcn_readfirstlane(__ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth));
    if (n <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if constexpr (GATE) o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(kvh * G + h) * HD + t] = 0;
            else attn[static_cast<size_t>(h) * HD + t] = 0.0f;
        }
        return;
    }

    // Prologue: 1x global Q read + shared frexpf scaling into bank-conflict-free sqh/sql[G][4][68]
    float qdown;
    {
        const int lane64 = t & 63;
        float qv[G];
        float qm = 0.0f;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float v = q[static_cast<size_t>(h) * HD + t];
            qv[h] = v;
            qm = fmaxf(qm, fabsf(v));
        }
        qm = pa906_dpp_max64(qm);
        if (lane64 == 0) sp[0][wave] = qm;
        if (t < G) { mrow[t] = -INFINITY; lsum[t] = 0.0f; }
        __syncthreads();
        qm = fmaxf(fmaxf(sp[0][0], sp[0][1]), fmaxf(sp[0][2], sp[0][3]));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        qdown = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, ldexpf(scale_log2, qe - 14))));
        const int g8 = t >> 6;
        const int rem = t & 63;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float v = qv[h] * qup;
            const _Float16 hi = static_cast<_Float16>(v);
            u_sq.sq[h][0][g8][rem] = hi;
            if constexpr (SPLIT) u_sq.sq[h][1][g8][rem] = static_cast<_Float16>(v - static_cast<float>(hi));
        }
    }

    float acc0[G], acc1[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { acc0[h] = 0.0f; acc1[h] = 0.0f; }

    const int n_chunks = (n + F16_CH - 1) / F16_CH;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0_base = ci * F16_CH;
        const int n_here = min(F16_CH, n - c0_base);

        // Phase 0: 64-thread (1 Wave64) coalesced cell->row page table lookup
        if (t < F16_CH) {
            const int t0 = pa906_pin_v(t);
            int32_t r = -1;
            if (t0 < n_here) {
                const int cell = __ldg(ids + c0_base + t0);
                const int page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t0] = r;
        }
        __syncthreads();   // Barrier #1: sqh/sql (ci==0) and srow ready; previous PV done

        // Phase 1: QK^T (8 sub-warps x 8 cells, bank-conflict-free sq[G][2][4][68], DPP-first reduce16, <=64 VGPR paced)
        {
            const int t1 = pa906_pin_v(t);
            const int lane = t1 & 31;
            const int warp = t1 >> 5;
            const _Float16* sq_base = &u_sq.sq[0][0][0][0];
            constexpr int Q_HEAD_STRIDE = (SPLIT ? 2 : 1) * 4 * 68;
            if constexpr (G == 8) {
#pragma nounroll
                for (int ic = 0; ic < 8; ic += 2) {
                    const int c0 = warp + ic * 8;
                    const int32_t r0 = srow[c0];
                    const int32_t r1 = srow[c0 + 8];
                    const bool ok0 = (r0 >= 0);
                    const bool ok1 = (r1 >= 0);
                    if (!ok0 && !ok1) {
                        if (lane < G) { sp[lane][c0] = -INFINITY; sp[lane][c0 + 8] = -INFINITY; }
                        continue;
                    }
                    const uint4 kw0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(p.k_pool + static_cast<int64_t>(r0) * HD + lane * 8))
                                          : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 kw1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(p.k_pool + static_cast<int64_t>(r1) * HD + lane * 8))
                                          : make_uint4(0u, 0u, 0u, 0u);
                    int q_e = (lane >> 3) * 68 + (lane & 7) * 8;
                    asm("" : "+v"(q_e));
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const Pa906U4a8 qh4 = *reinterpret_cast<const Pa906U4a8*>(sq_base + q_e);
                        float s0 = pa906_fdot2_zero(qh4.x, kw0.x);
                        s0 = pa906_fdot2(qh4.y, kw0.y, s0);
                        s0 = pa906_fdot2(qh4.z, kw0.z, s0);
                        s0 = pa906_fdot2(qh4.w, kw0.w, s0);
                        float s1 = pa906_fdot2_zero(qh4.x, kw1.x);
                        s1 = pa906_fdot2(qh4.y, kw1.y, s1);
                        s1 = pa906_fdot2(qh4.z, kw1.z, s1);
                        s1 = pa906_fdot2(qh4.w, kw1.w, s1);
                        if constexpr (SPLIT) {
                            __builtin_amdgcn_sched_barrier(0);
                            const Pa906U4a8 ql4 = *reinterpret_cast<const Pa906U4a8*>(sq_base + q_e + 272);
                            s0 = pa906_fdot2(ql4.x, kw0.x, s0);
                            s0 = pa906_fdot2(ql4.y, kw0.y, s0);
                            s0 = pa906_fdot2(ql4.z, kw0.z, s0);
                            s0 = pa906_fdot2(ql4.w, kw0.w, s0);
                            s1 = pa906_fdot2(ql4.x, kw1.x, s1);
                            s1 = pa906_fdot2(ql4.y, kw1.y, s1);
                            s1 = pa906_fdot2(ql4.z, kw1.z, s1);
                            s1 = pa906_fdot2(ql4.w, kw1.w, s1);
                        }
                        part[h]     = s0;
                        part[h + 8] = s1;
                        if (h + 1 < G) {
                            q_e += Q_HEAD_STRIDE;
                            asm("" : "+v"(q_e));
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    const float score = pa906_reduce16_dpp(part, lane);
                    if (lane < 16) {
                        const int sid = pa906_reduce16_slot(lane);
                        if (sid < 8) sp[sid][c0]         = ok0 ? (score * qdown) : -INFINITY;
                        else         sp[sid - 8][c0 + 8] = ok1 ? (score * qdown) : -INFINITY;
                    }
                }
            } else {
#pragma nounroll
                for (int ic = 0; ic < 8; ++ic) {
                    const int c = warp + ic * 8;
                    const int32_t row = srow[c];
                    if (row < 0) {
                        if (lane < G) sp[lane][c] = -INFINITY;
                        continue;
                    }
                    const uint4 kw = __ldg(reinterpret_cast<const uint4*>(p.k_pool + static_cast<int64_t>(row) * HD + lane * 8));
                    int q_e = (lane >> 3) * 68 + (lane & 7) * 8;
                    asm("" : "+v"(q_e));
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const Pa906U4a8 qh4 = *reinterpret_cast<const Pa906U4a8*>(sq_base + q_e);
                        float s = pa906_fdot2_zero(qh4.x, kw.x);
                        s = pa906_fdot2(qh4.y, kw.y, s);
                        s = pa906_fdot2(qh4.z, kw.z, s);
                        s = pa906_fdot2(qh4.w, kw.w, s);
                        if constexpr (SPLIT) {
                            __builtin_amdgcn_sched_barrier(0);
                            const Pa906U4a8 ql4 = *reinterpret_cast<const Pa906U4a8*>(sq_base + q_e + 272);
                            s = pa906_fdot2(ql4.x, kw.x, s);
                            s = pa906_fdot2(ql4.y, kw.y, s);
                            s = pa906_fdot2(ql4.z, kw.z, s);
                            s = pa906_fdot2(ql4.w, kw.w, s);
                        }
                        part[h] = s;
                        if (h + 1 < G) {
                            q_e += Q_HEAD_STRIDE;
                            asm("" : "+v"(q_e));
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float score = pa906_reduce16_dpp(part, lane);
                    if (lane < 16) {
                        const int head = pa906_reduce16_slot(lane);
                        if (head < G) sp[head][c] = score * qdown;
                    }
                }
            }
        }
        __syncthreads();   // Barrier #2: sp ready

        // Phase 2: Full Wave64 online softmax over 64 cells + bank-conflict-reduced sph_hi/sph_lo
        {
            const int lane64 = pa906_pin_v(t) & 63;
            for (int h = wave; h < G; h += 4) {
                const float sc = sp[h][lane64];
                const float mx = pa906_dpp_max64(sc);
                const float m_old = mrow[h];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (sc == -INFINITY) ? 0.0f : exp2f(sc - m_new);
                const float sum = pa906_dpp_sum64(e0);
                const float e1 = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, e0), 0xb1, 0xf, 0xf, false));
                if ((lane64 & 1) == 0) {
                    const int cp = lane64 >> 1;
                    const float p0 = e0 * 16384.0f;
                    const float p1 = e1 * 16384.0f;
                    const _Float16 hi0 = static_cast<_Float16>(p0);
                    const _Float16 hi1 = static_cast<_Float16>(p1);
                    sph_hi[cp][h] = pa906_pack_h2(hi0, hi1);
                    if constexpr (SPLIT) {
                        sph_lo[cp][h] = pa906_pack_h2(
                            static_cast<_Float16>(p0 - static_cast<float>(hi0)),
                            static_cast<_Float16>(p1 - static_cast<float>(hi1)));
                    }
                }
                if (lane64 == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    alpha[h] = a;
                    lsum[h] = fmaf(lsum[h], a, sum);
                    mrow[h] = m_new;
                }
            }
        }
        __syncthreads();   // Barrier #3: sph_hi, sph_lo, alpha ready

        // Phase 3: Vectorized 2-dim/thread split-pair PV (global_load_dword + v_perm_b32, 0 tmp VGPRs)
        {
            const int d2 = pa906_pin_v(t) & 127;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float a = alpha[h];
                acc0[h] *= a;
                acc1[h] *= a;
            }
            const int n_pairs = (n_here + 1) >> 1;
            const int n_half = (n_pairs > half_id) ? ((n_pairs - half_id + 1) >> 1) : 0;
            auto load_vpair2 = [&](int cp, uint32_t& v0, uint32_t& v1) {
                const int32_t r0 = __builtin_amdgcn_readfirstlane(srow[2 * cp]);
                const int32_t r1 = __builtin_amdgcn_readfirstlane(srow[2 * cp + 1]);
                v0 = (r0 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(p.v_pool + static_cast<int64_t>(r0) * HD) + d2) : 0u;
                v1 = (r1 >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(p.v_pool + static_cast<int64_t>(r1) * HD) + d2) : 0u;
            };
            auto accum_vpair2 = [&](int cp, uint32_t cv0, uint32_t cv1) {
                const uint32_t vb0 = __builtin_amdgcn_perm(cv1, cv0, 0x05040100u);
                const uint32_t vb1 = __builtin_amdgcn_perm(cv1, cv0, 0x07060302u);
                const uint4* ph4 = reinterpret_cast<const uint4*>(&sph_hi[cp][0]);
#pragma unroll
                for (int i = 0; i < G / 4; ++i) {
                    const uint4 p4 = ph4[i];
                    acc0[4 * i + 0] = pa906_fdot2(p4.x, vb0, acc0[4 * i + 0]);
                    acc0[4 * i + 1] = pa906_fdot2(p4.y, vb0, acc0[4 * i + 1]);
                    acc0[4 * i + 2] = pa906_fdot2(p4.z, vb0, acc0[4 * i + 2]);
                    acc0[4 * i + 3] = pa906_fdot2(p4.w, vb0, acc0[4 * i + 3]);
                    acc1[4 * i + 0] = pa906_fdot2(p4.x, vb1, acc1[4 * i + 0]);
                    acc1[4 * i + 1] = pa906_fdot2(p4.y, vb1, acc1[4 * i + 1]);
                    acc1[4 * i + 2] = pa906_fdot2(p4.z, vb1, acc1[4 * i + 2]);
                    acc1[4 * i + 3] = pa906_fdot2(p4.w, vb1, acc1[4 * i + 3]);
                }
                if constexpr (SPLIT) {
                    __builtin_amdgcn_sched_barrier(0);
                    const uint4* pl4 = reinterpret_cast<const uint4*>(&sph_lo[cp][0]);
#pragma unroll
                    for (int i = 0; i < G / 4; ++i) {
                        const uint4 l4 = pl4[i];
                        acc0[4 * i + 0] = pa906_fdot2(l4.x, vb0, acc0[4 * i + 0]);
                        acc0[4 * i + 1] = pa906_fdot2(l4.y, vb0, acc0[4 * i + 1]);
                        acc0[4 * i + 2] = pa906_fdot2(l4.z, vb0, acc0[4 * i + 2]);
                        acc0[4 * i + 3] = pa906_fdot2(l4.w, vb0, acc0[4 * i + 3]);
                        acc1[4 * i + 0] = pa906_fdot2(l4.x, vb1, acc1[4 * i + 0]);
                        acc1[4 * i + 1] = pa906_fdot2(l4.y, vb1, acc1[4 * i + 1]);
                        acc1[4 * i + 2] = pa906_fdot2(l4.z, vb1, acc1[4 * i + 2]);
                        acc1[4 * i + 3] = pa906_fdot2(l4.w, vb1, acc1[4 * i + 3]);
                    }
                }
            };

            uint32_t a0 = 0u, a1 = 0u, b0 = 0u, b1 = 0u;
            if (n_half > 0) load_vpair2(half_id, a0, a1);
            if (n_half > 1) load_vpair2(half_id + 2, b0, b1);
#pragma nounroll
            for (int k = 0; k < n_half; k += 2) {
                const uint32_t ca0 = a0, ca1 = a1;
                const int cp0 = half_id + 2 * k;
                if (k + 2 < n_half) load_vpair2(cp0 + 4, a0, a1);
                accum_vpair2(cp0, ca0, ca1);
                if (k + 1 < n_half) {
                    const uint32_t cb0 = b0, cb1 = b1;
                    if (k + 3 < n_half) load_vpair2(cp0 + 6, b0, b1);
                    accum_vpair2(cp0 + 2, cb0, cb1);
                }
            }
        }
        if (ci + 1 < n_chunks) __syncthreads();
    }

    // Final once-per-query reduction of half_id=0 + half_id=1 via aliased u_sq.red[4][HD] (+0 B LDS)
    const int d2 = pa906_pin_v(t) & 127;
    const bool o16_vec = GATE && ((reinterpret_cast<uintptr_t>(o16) & 3u) == 0u) && ((ld16 & 1) == 0);
#pragma unroll
    for (int h0 = 0; h0 < G; h0 += 4) {
        __syncthreads();
        if (half_id == 1) {
#pragma unroll
            for (int dh = 0; dh < 4; ++dh) {
                *reinterpret_cast<float2*>(&u_sq.red[dh][2 * d2]) = make_float2(acc0[h0 + dh], acc1[h0 + dh]);
            }
        }
        __syncthreads();
        if (half_id == 0) {
#pragma unroll
            for (int dh = 0; dh < 4; ++dh) {
                const int h = h0 + dh;
                const float l = lsum[h];
                const float inv_l = l > 0.0f ? (1.0f / (16384.0f * l)) : 0.0f;
                const float2 r2 = *reinterpret_cast<const float2*>(&u_sq.red[dh][2 * d2]);
                const float v0 = (acc0[h] + r2.x) * inv_l;
                const float v1 = (acc1[h] + r2.y) * inv_l;
                if constexpr (GATE) {
                    const int hh = kvh * G + h;
                    const float2 g2 = *reinterpret_cast<const float2*>(
                        qf + static_cast<size_t>(qi) * n_head * 2 * HD + static_cast<size_t>(hh) * 2 * HD + HD + 2 * d2);
                    const uint16_t h0u = __half_as_ushort(__float2half_rn(v0 * (1.0f / (1.0f + expf(-g2.x)))));
                    const uint16_t h1u = __half_as_ushort(__float2half_rn(v1 * (1.0f / (1.0f + expf(-g2.y)))));
                    uint16_t* op = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(hh) * HD + 2 * d2;
                    if (o16_vec) {
                        *reinterpret_cast<uint32_t*>(op) = static_cast<uint32_t>(h0u) | (static_cast<uint32_t>(h1u) << 16);
                    } else {
                        op[0] = h0u;
                        op[1] = h1u;
                    }
                } else {
                    *reinterpret_cast<float2*>(attn + static_cast<size_t>(h) * HD + 2 * d2) = make_float2(v0, v1);
                }
            }
        }
    }
}
