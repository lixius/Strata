// engine/src/kernels/cuda/gfx906_qsa_prompt_i8_v2.cuh
// Stage Q4-21 Pillar 1B: MI50 (gfx906) High-Occupancy CH=64 2-Half Vectorized INT8-KV
// (`kv_mode == 1`) Single-Pass Flash QSA Prompt Attention (`SPLIT` FP32-exact & `FAST`).
//
// Upgrades `gfx906_prompt_attn_i8_sdot4_kernel` (`CH=32`, 3 blk/CU, scalar 1-byte `ubyte` V loads,
// `tmp[G]` VGPRs, 2x barriers) using the `f16_v2` microarchitecture:
//   - `I8V2_CH = 64` cells/chunk: cuts CTA barriers in HALF vs `i8_sdot4` (`CH=32`), full Wave64
//     DPP softmax (`pa906_dpp_max64`/`pa906_dpp_sum64`), 1-Wave64 coalesced `srow/ks/vs` load.
//   - 2-pass L1-resident Q prologue (0 `qv[G]` VGPRs) + contiguous 0-conflict `sq[G][2|3][256]`
//     (gfx906 executes `ds_read_b64` in 16-lane phases, so 16*8B = 128B hits all 32 banks once).
//   - Monotonic per-group `s_vmax_run[4]` in LDS (0 VGPRs, eliminates `tmp[G]` VGPRs & extra FMA).
//   - 2-half (`half_id = 0, 1`) vectorized `uint16_t` (2-dim/thread) PV: 2x fewer VMEM load
//     instructions (`global_load_ushort` vs `ubyte`), 2x fewer `ds_read_b128` `sph` reads, exact
//     2-half balanced summation (matching `f16_v2` ~2.5e-6 FP64 precision!), and 12.5 KB LDS on
//     `G=8, SPLIT=false` (`STRATA_PA_FAST=1`) -> **4 blocks/CU (16 waves/CU, <=64 VGPR, 0 B spill)**!
//   - Preserves `G=12` (`flash_next`, 3 blk/CU `FAST`, 2 blk/CU `SPLIT`, 0 B spill).
//
// Feature gate:
//   STRATA_GFX906_PA_I8_V2=0  opt-out back to `gfx906_prompt_attn_i8_sdot4_kernel`
//   Auto-disabled under `STRATA_BIT_EXACT=1`.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_prompt_attn.cu`
// right after `#include "gfx906_qsa_prompt_f16.cuh"` under `#if defined(STRATA_HIP_GFX906)`.
// Do not put `#include` directives here.

#pragma once

inline bool gfx906_pa_i8_v2_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_GFX906_PA_I8_V2");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

template <bool SPLIT, bool GATE>
__global__ void __launch_bounds__(PA906_TH, (G == 8 && !SPLIT) ? 4 : ((G == 8) ? 3 : 2))
gfx906_prompt_attn_i8_v2_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap,
    const float* __restrict__ qf = nullptr, uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    static_assert(HD == 256 && KV_Q8_GROUP == 64 && PA906_TH == 256 &&
                  G >= 4 && G <= 16 && (G % 4) == 0,
                  "gfx906_prompt_attn_i8_v2_kernel expects HD=256, KV_Q8_GROUP=64, TH=256, G in {4,8,12,16}");
    constexpr int I8V2_CH = 64;
    constexpr int NG = HD / KV_Q8_GROUP;   // 4 scale groups of 64 dims
    constexpr int NQ_PLANES = SPLIT ? 3 : 2;

    __shared__ __align__(16) union {
        int8_t sq[G][NQ_PLANES][HD];       // G=8: 4,096 B (FAST) / 6,144 B (SPLIT); G=12: 6,144 / 9,216 B
        float  red[4][HD];                 // 4,096 B: final half_id=0 + half_id=1 epilogue reduction
    } u_sq;
    __shared__ __align__(16) float sp[G][I8V2_CH + 1];               // G=8: 2,080 B; G=12: 3,120 B
    __shared__ __align__(16) float ks[NG][I8V2_CH + 1];              // 1,040 B
    __shared__ __align__(16) float vs[NG][I8V2_CH + 1];              // 1,040 B
    __shared__ __align__(16) uint32_t sph_hi[NG][I8V2_CH / 2][G];    // G=8: 4,096 B; G=12: 6,144 B
    __shared__ __align__(16) uint32_t sph_lo[SPLIT ? NG : 1][SPLIT ? (I8V2_CH / 2) : 1][SPLIT ? G : 1];
    __shared__ __align__(16) int32_t srow[I8V2_CH];                  //   256 B
    __shared__ float qdown[G], mrow[G], lsum[G], alpha[G];
    __shared__ float s_vmax_run[NG], vup[NG], vratio[NG];

    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(t >> 6);         // 0..3
    const int half_id = __builtin_amdgcn_readfirstlane(t >> 7);      // 0..1

    q += static_cast<size_t>(qi) * n_head * HD + static_cast<size_t>(kvh) * G * HD;
    if constexpr (!GATE) attn += static_cast<size_t>(qi) * n_head * HD + static_cast<size_t>(kvh) * G * HD;
    ids += static_cast<size_t>(qi) * cap;
    const int n = __builtin_amdgcn_readfirstlane(__ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth));
    if (n <= 0) {
        const int tp = pa906_pin_v(t);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if constexpr (GATE) o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(kvh * G + h) * HD + tp] = 0;
            else attn[static_cast<size_t>(h) * HD + tp] = 0.0f;
        }
        return;
    }

    // 2-pass L1-resident Q prologue: 0 qv[G] VGPRs, radix-254 split-INT8 Q -> u_sq.sq[h][0..1(,2)][t]
    {
        const int tp = pa906_pin_v(t);
        const int lane64 = tp & 63;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float m64 = pa906_dpp_max64(fabsf(q[static_cast<size_t>(h) * HD + tp]));
            if (lane64 == 0) sp[h][wave] = m64;
        }
        if (tp < G) { mrow[tp] = -INFINITY; lsum[tp] = 0.0f; }
        if (tp < NG) s_vmax_run[tp] = 0.0f;
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float qm = fmaxf(fmaxf(sp[h][0], sp[h][1]), fmaxf(sp[h][2], sp[h][3]));
            const float qup = (qm > 1e-30f) ? (127.0f / qm) : 0.0f;
            if (tp == 0) qdown[h] = (qm > 1e-30f) ? ((qm * (1.0f / 127.0f)) * scale_log2) : 0.0f;
            const float v0 = q[static_cast<size_t>(h) * HD + tp] * qup;
            int i0 = __float2int_rn(v0);
            i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
            const float v1 = (v0 - static_cast<float>(i0)) * 254.0f;
            int i1 = __float2int_rn(v1);
            i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
            u_sq.sq[h][0][tp] = static_cast<int8_t>(i0);
            u_sq.sq[h][1][tp] = static_cast<int8_t>(i1);
            if constexpr (SPLIT) {
                const float v2 = (v1 - static_cast<float>(i1)) * 254.0f;
                int i2 = __float2int_rn(v2);
                i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                u_sq.sq[h][2][tp] = static_cast<int8_t>(i2);
            }
        }
    }

    float acc0[G], acc1[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { acc0[h] = 0.0f; acc1[h] = 0.0f; }

    const int n_chunks = (n + I8V2_CH - 1) / I8V2_CH;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0_base = ci * I8V2_CH;
        const int n_here = min(I8V2_CH, n - c0_base);

        // Phase 0: 1 Wave64 coalesced cell->row + k_scale + v_scale load for all 64 cells
        if (t < I8V2_CH) {
            const int t0 = pa906_pin_v(t);
            int32_t r = -1;
            if (t0 < n_here) {
                const int cell = __ldg(ids + c0_base + t0);
                const int page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t0] = r;
            if (r >= 0) {
                const uint2 ksc4 = __ldg(reinterpret_cast<const uint2*>(p.k_scale + static_cast<int64_t>(r) * NG));
                ks[0][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(ksc4.x & 0xFFFFu)));
                ks[1][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(ksc4.x >> 16)));
                ks[2][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(ksc4.y & 0xFFFFu)));
                ks[3][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(ksc4.y >> 16)));
                const uint2 vsc4 = __ldg(reinterpret_cast<const uint2*>(p.v_scale + static_cast<int64_t>(r) * NG));
                vs[0][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(vsc4.x & 0xFFFFu)));
                vs[1][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(vsc4.x >> 16)));
                vs[2][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(vsc4.y & 0xFFFFu)));
                vs[3][t0] = __half2float(__ushort_as_half(static_cast<uint16_t>(vsc4.y >> 16)));
            } else {
                ks[0][t0] = 0.0f; ks[1][t0] = 0.0f; ks[2][t0] = 0.0f; ks[3][t0] = 0.0f;
                vs[0][t0] = 0.0f; vs[1][t0] = 0.0f; vs[2][t0] = 0.0f; vs[3][t0] = 0.0f;
            }
        }
        __syncthreads();   // Barrier #1: sq (ci==0), srow, ks, vs ready; previous PV done

        // Monotonic per-group V-scale envelope (4 waves = 4 scale groups -> ready after Barrier #2)
        {
            const int lane64 = pa906_pin_v(t) & 63;
            const float vm = pa906_dpp_max64(fabsf(vs[wave][lane64]));
            if (lane64 == 0) {
                const float vm_old = s_vmax_run[wave];
                const float vm_new = fmaxf(vm_old, vm);
                s_vmax_run[wave] = vm_new;
                vup[wave] = (vm_new > 1e-30f) ? (16384.0f / vm_new) : 0.0f;
                vratio[wave] = (vm_old > 0.0f) ? (vm_old / vm_new) : 0.0f;
            }
        }

        // Phase 1: Native sdot4 QK^T over 64 cells (8 sub-warps x 8 cells, 0-conflict sq, DPP reduce16)
        {
            const int t1 = pa906_pin_v(t);
            const int lane = t1 & 31;
            const int warp = t1 >> 5;
            const int kg = lane >> 3;
            const int8_t* sq_base = &u_sq.sq[0][0][0];
            constexpr int Q_HEAD_STRIDE = NQ_PLANES * HD;

            if constexpr (G == 8) {
#pragma nounroll
                for (int ic = 0; ic < 8; ic += 2) {
                    const int c0 = warp + ic * 8;
                    const int c1 = c0 + 8;
                    const int32_t r0 = srow[c0];
                    const int32_t r1 = srow[c1];
                    const bool ok0 = (r0 >= 0);
                    const bool ok1 = (r1 >= 0);
                    if (!ok0 && !ok1) {
                        if (lane < G) { sp[lane][c0] = -INFINITY; sp[lane][c1] = -INFINITY; }
                        continue;
                    }
                    const uint2 kraw0 = ok0 ? __ldg(reinterpret_cast<const uint2*>(p.k_q + static_cast<int64_t>(r0) * HD) + lane)
                                            : make_uint2(0u, 0u);
                    const uint2 kraw1 = ok1 ? __ldg(reinterpret_cast<const uint2*>(p.k_q + static_cast<int64_t>(r1) * HD) + lane)
                                            : make_uint2(0u, 0u);
                    const float ksc0 = ks[kg][c0];
                    const float ksc1 = ks[kg][c1];
                    int q_e = lane * 8;
                    asm("" : "+v"(q_e));
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const uint2 q0 = *reinterpret_cast<const uint2*>(sq_base + q_e);
                        int a0 = pa906_sdot4_zero(q0.x, kraw0.x); a0 = pa906_sdot4_acc(q0.y, kraw0.y, a0);
                        int b0 = pa906_sdot4_zero(q0.x, kraw1.x); b0 = pa906_sdot4_acc(q0.y, kraw1.y, b0);
                        const uint2 q1 = *reinterpret_cast<const uint2*>(sq_base + q_e + HD);
                        int a1 = pa906_sdot4_zero(q1.x, kraw0.x); a1 = pa906_sdot4_acc(q1.y, kraw0.y, a1);
                        int b1 = pa906_sdot4_zero(q1.x, kraw1.x); b1 = pa906_sdot4_acc(q1.y, kraw1.y, b1);
                        float fa = static_cast<float>(a0), fb = static_cast<float>(b0);
                        if constexpr (SPLIT) {
                            __builtin_amdgcn_sched_barrier(0);
                            const uint2 q2 = *reinterpret_cast<const uint2*>(sq_base + q_e + 2 * HD);
                            int a2 = pa906_sdot4_zero(q2.x, kraw0.x); a2 = pa906_sdot4_acc(q2.y, kraw0.y, a2);
                            int b2 = pa906_sdot4_zero(q2.x, kraw1.x); b2 = pa906_sdot4_acc(q2.y, kraw1.y, b2);
                            fa = fmaf(fmaf(static_cast<float>(a2), (1.0f / 254.0f), static_cast<float>(a1)), (1.0f / 254.0f), fa);
                            fb = fmaf(fmaf(static_cast<float>(b2), (1.0f / 254.0f), static_cast<float>(b1)), (1.0f / 254.0f), fb);
                        } else {
                            fa = fmaf(static_cast<float>(a1), (1.0f / 254.0f), fa);
                            fb = fmaf(static_cast<float>(b1), (1.0f / 254.0f), fb);
                        }
                        part[h]     = fa * ksc0;
                        part[h + 8] = fb * ksc1;
                        if (h + 1 < G) {
                            q_e += Q_HEAD_STRIDE;
                            asm("" : "+v"(q_e));
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    const float score = pa906_reduce16_dpp(part, lane);
                    if (lane < 16) {
                        const int sid = pa906_reduce16_slot(lane);
                        if (sid < 8) sp[sid][c0]     = ok0 ? (score * qdown[sid]) : -INFINITY;
                        else         sp[sid - 8][c1] = ok1 ? (score * qdown[sid - 8]) : -INFINITY;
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
                    const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(p.k_q + static_cast<int64_t>(row) * HD) + lane);
                    const float ksc = ks[kg][c];
                    int q_e = lane * 8;
                    asm("" : "+v"(q_e));
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const uint2 q0 = *reinterpret_cast<const uint2*>(sq_base + q_e);
                        int a0 = pa906_sdot4_zero(q0.x, kraw.x); a0 = pa906_sdot4_acc(q0.y, kraw.y, a0);
                        const uint2 q1 = *reinterpret_cast<const uint2*>(sq_base + q_e + HD);
                        int a1 = pa906_sdot4_zero(q1.x, kraw.x); a1 = pa906_sdot4_acc(q1.y, kraw.y, a1);
                        float fa = static_cast<float>(a0);
                        if constexpr (SPLIT) {
                            __builtin_amdgcn_sched_barrier(0);
                            const uint2 q2 = *reinterpret_cast<const uint2*>(sq_base + q_e + 2 * HD);
                            int a2 = pa906_sdot4_zero(q2.x, kraw.x); a2 = pa906_sdot4_acc(q2.y, kraw.y, a2);
                            fa = fmaf(fmaf(static_cast<float>(a2), (1.0f / 254.0f), static_cast<float>(a1)), (1.0f / 254.0f), fa);
                        } else {
                            fa = fmaf(static_cast<float>(a1), (1.0f / 254.0f), fa);
                        }
                        part[h] = fa * ksc;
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
                        if (head < G) sp[head][c] = score * qdown[head];
                    }
                }
            }
        }
        __syncthreads();   // Barrier #2: sp, vup, vratio ready

        // Phase 2: Full Wave64 online softmax over 64 cells + packed sph_hi/sph_lo[NG][32][G]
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
#pragma unroll
                    for (int vg = 0; vg < NG; ++vg) {
                        const float vu = vup[vg];
                        const float p0 = e0 * (vs[vg][lane64] * vu);
                        const float p1 = e1 * (vs[vg][lane64 + 1] * vu);
                        const _Float16 hi0 = static_cast<_Float16>(p0);
                        const _Float16 hi1 = static_cast<_Float16>(p1);
                        sph_hi[vg][cp][h] = pa906_pack_h2(hi0, hi1);
                        if constexpr (SPLIT) {
                            sph_lo[vg][cp][h] = pa906_pack_h2(
                                static_cast<_Float16>(p0 - static_cast<float>(hi0)),
                                static_cast<_Float16>(p1 - static_cast<float>(hi1)));
                        }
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

        // Phase 3: 2-Half Vectorized 2-dim/thread `uint16_t` PV (0 tmp VGPRs, 2x fewer VMEM & LDS reads!)
        {
            const int d2 = pa906_pin_v(t) & 127;
            const int vg_d2 = d2 >> 5;   // 0..3 (uniform across each 32-lane half-wave!)
            const float vr = vratio[vg_d2];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float a = alpha[h] * vr;
                acc0[h] *= a;
                acc1[h] *= a;
            }
            const int n_pairs = (n_here + 1) >> 1;
            const int n_half = (n_pairs > half_id) ? ((n_pairs - half_id + 1) >> 1) : 0;
            auto load_vpair2 = [&](int cp, uint16_t& v0, uint16_t& v1) {
                const int32_t r0 = __builtin_amdgcn_readfirstlane(srow[2 * cp]);
                const int32_t r1 = __builtin_amdgcn_readfirstlane(srow[2 * cp + 1]);
                v0 = (r0 >= 0) ? __ldg(reinterpret_cast<const uint16_t*>(p.v_q + static_cast<int64_t>(r0) * HD) + d2) : static_cast<uint16_t>(0u);
                v1 = (r1 >= 0) ? __ldg(reinterpret_cast<const uint16_t*>(p.v_q + static_cast<int64_t>(r1) * HD) + d2) : static_cast<uint16_t>(0u);
            };
            auto accum_vpair2 = [&](int cp, uint16_t cv0, uint16_t cv1) {
                const uint32_t vb0 = pa906_u8pair_to_h2(static_cast<uint8_t>(cv0), static_cast<uint8_t>(cv1));
                const uint32_t vb1 = pa906_u8pair_to_h2(static_cast<uint8_t>(cv0 >> 8), static_cast<uint8_t>(cv1 >> 8));
                const uint4* ph4 = reinterpret_cast<const uint4*>(&sph_hi[vg_d2][cp][0]);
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
                    const uint4* pl4 = reinterpret_cast<const uint4*>(&sph_lo[vg_d2][cp][0]);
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

            uint16_t a0 = 0u, a1 = 0u, b0 = 0u, b1 = 0u;
            if (n_half > 0) load_vpair2(half_id, a0, a1);
            if (n_half > 1) load_vpair2(half_id + 2, b0, b1);
#pragma nounroll
            for (int k = 0; k < n_half; k += 2) {
                const uint16_t ca0 = a0, ca1 = a1;
                const int cp0 = half_id + 2 * k;
                if (k + 2 < n_half) load_vpair2(cp0 + 4, a0, a1);
                accum_vpair2(cp0, ca0, ca1);
                if (k + 1 < n_half) {
                    const uint16_t cb0 = b0, cb1 = b1;
                    if (k + 3 < n_half) load_vpair2(cp0 + 6, b0, b1);
                    accum_vpair2(cp0 + 2, cb0, cb1);
                }
            }
        }
        if (ci + 1 < n_chunks) __syncthreads();
    }

    // Final once-per-query reduction of half_id=0 + half_id=1 via aliased u_sq.red[4][HD] (+0 B LDS)
    const int d2 = pa906_pin_v(t) & 127;
    const int vg_ep = d2 >> 5;
    const float vdown_ep = s_vmax_run[vg_ep] * (1.0f / 16384.0f);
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
                const float inv_l = (l > 0.0f) ? (vdown_ep / l) : 0.0f;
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
