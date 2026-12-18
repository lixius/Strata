// engine/src/kernels/cuda/gfx906_qsa_select.cuh
// Stage Q4-9 + Q4-11: MI50 (gfx906) 0-Spill Wave64 DPP 4-Head Reduce-Scatter QSA Block Scorer.
//
// Replaces `block_scores_multi_kernel` / `block_scores_slots_kernel` /
// `block_scores_slot_groups_multi_kernel` / `block_scores_rows_kernel` on gfx906 with
// 0-spill Wave64 kernels:
//   - 4-head pure-DPP reduce-scatter + single cross-16 shfl + parallel ReLU + 2-DPP head sum
//     (7 DPP + 1 bpermute + 1 vmax per (block, query), vs 20 DPP + 16 readlane + 4 vmax in Q4-9)
//   - 512 threads (16 sub-warps/CTA) x 120 CTAs = 2 CTAs/CU = 16 Wave64/CU with 16.5 KB LDS
//     (eliminates Q4-9's 240-CTA 3-CTA/CU tail wave!)
//   - 2-block-at-a-time non-temporal (`slc`) key loads reusing `qs` from LDS (2x fewer LDS reads
//     + 2x HBM2 latency hiding) in a branch-free `b < min(n_bid)` hot loop
//   - opt-out via `STRATA_QSA_SCORES_GFX906=0` or `STRATA_BIT_EXACT=1`
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_select.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

typedef float qsa906_f32x4 __attribute__((ext_vector_type(4), aligned(16)));

constexpr int QSA906_SC_WARPS = 16;   // 512 threads = 8 Wave64 = 16 32-lane sub-warps per CTA
constexpr int QSA906_SC_CTAS = 120;   // 2 CTAs/CU on 60-CU MI50 (16 Wave64/CU, 0 tail wave)

inline bool qsa_scores_gfx906_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_QSA_SCORES_GFX906");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ float4 qsa906_nt_load_f4(const float* p) {
    const qsa906_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const qsa906_f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}

// 4-head pure-DPP reduce-scatter + 1 cross-16 shfl + parallel ReLU + 2-DPP head sum.
// Valid on sub-wave lane == 28 (Wave64 lanes 28 and 60).
__device__ __forceinline__ float qsa906_rs4_relu_sum_l28(float d0, float d1, float d2, float d3, int lane) {
    const bool o1 = (lane & 1) != 0;
    const bool o2 = (lane & 2) != 0;
    const float s0 = o1 ? d0 : d2;
    const float s1 = o1 ? d1 : d3;
    const float k0 = o1 ? d2 : d0;
    const float k1 = o1 ? d3 : d1;
    const float r0 = k0 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s0), 0xb1, 0xf, 0xf, false));
    const float r1 = k1 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s1), 0xb1, 0xf, 0xf, false));
    const float s2 = o2 ? r0 : r1;
    const float k2 = o2 ? r1 : r0;
    float r = k2 + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, s2), 0x4e, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x114, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x118, 0xf, 0xf, false));
    r += __shfl_xor(r, 16, 32);
    r = r > 0.0f ? r : 0.0f;
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0xb1, 0xf, 0xf, false));
    r += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, r), 0x4e, 0xf, 0xf, false));
    return r;
}

__device__ __forceinline__ void gfx906_qsa_block_scores_multi_body(
    const float* __restrict__ pooled, const float* __restrict__ dead,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    const int tid = (int) threadIdx.x;
    const int q_f4 = nq * (IDX_HEADS * IDX_DIM / 4);
    if (!early_exit) {
        const float4* q_src = reinterpret_cast<const float4*>(q_idx);
        float4* q_dst = reinterpret_cast<float4*>(qs);
        for (int i = tid; i < q_f4; i += QSA906_SC_WARPS * 32) q_dst[i] = q_src[i];
    }
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = -1;
    int64_t bot = s_nbid[0];
    for (int q = 0; q < nq; ++q) {
        const int64_t nb = s_nbid[q];
        if (nb > top) top = nb;
        if (nb < bot) bot = nb;
    }
    if (top < 0) return;
    if (early_exit) {
        if ((int64_t) blockIdx.x * QSA906_SC_WARPS > top) return;
        const float4* q_src = reinterpret_cast<const float4*>(q_idx);
        float4* q_dst = reinterpret_cast<float4*>(qs);
        for (int i = tid; i < q_f4; i += QSA906_SC_WARPS * 32) q_dst[i] = q_src[i];
        __syncthreads();
    }
    const int lane = tid & 31;
    const int64_t wstride = (int64_t) gridDim.x * QSA906_SC_WARPS;
    const int64_t limit = top < max_blocks - 1 ? top : max_blocks - 1;
    const int64_t fast_end = bot < max_blocks ? bot : max_blocks;
    int64_t b = (int64_t) blockIdx.x * QSA906_SC_WARPS + (tid >> 5);
    // Branch-free 2-block-at-a-time hot loop for b < min(n_bid)
    for (; b + wstride < fast_end; b += 2 * wstride) {
        const float4 ka = qsa906_nt_load_f4(pooled + b * IDX_DIM + lane * 4);
        const float4 kb = qsa906_nt_load_f4(pooled + (b + wstride) * IDX_DIM + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * IDX_DIM);
            const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * IDX_DIM);
            const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * IDX_DIM);
            const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * IDX_DIM);
            const float sa = qsa906_rs4_relu_sum_l28(
                ka.x * q0.x + ka.y * q0.y + ka.z * q0.z + ka.w * q0.w,
                ka.x * q1.x + ka.y * q1.y + ka.z * q1.z + ka.w * q1.w,
                ka.x * q2.x + ka.y * q2.y + ka.z * q2.z + ka.w * q2.w,
                ka.x * q3.x + ka.y * q3.y + ka.z * q3.z + ka.w * q3.w, lane);
            const float sb = qsa906_rs4_relu_sum_l28(
                kb.x * q0.x + kb.y * q0.y + kb.z * q0.z + kb.w * q0.w,
                kb.x * q1.x + kb.y * q1.y + kb.z * q1.z + kb.w * q1.w,
                kb.x * q2.x + kb.y * q2.y + kb.z * q2.z + kb.w * q2.w,
                kb.x * q3.x + kb.y * q3.y + kb.z * q3.z + kb.w * q3.w, lane);
            if (lane == 28) {
                out[qi * max_blocks + b] = sa;
                out[qi * max_blocks + b + wstride] = sb;
            }
        }
    }
    // Tail blocks (b >= fast_end, handles odd remaining block + dead key + partial-block +1e9f)
    if (b <= limit) {
        const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (; b <= limit; b += wstride) {
            const float4 kp = qsa906_nt_load_f4(pooled + b * IDX_DIM + lane * 4);
            for (int qi = 0; qi < nq; ++qi) {
                const int64_t n_bid = s_nbid[qi];
                if (b > n_bid) continue;
                const float4 k4 = (b == n_bid) ? kd : kp;
                const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
                const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * IDX_DIM);
                const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * IDX_DIM);
                const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * IDX_DIM);
                const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * IDX_DIM);
                float score = qsa906_rs4_relu_sum_l28(
                    k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w,
                    k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w,
                    k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w,
                    k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w, lane);
                if (lane == 28) {
                    if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(QSA906_SC_WARPS * 32, 2) gfx906_qsa_block_scores_multi_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    gfx906_qsa_block_scores_multi_body(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit);
}

__global__ void __launch_bounds__(QSA906_SC_WARPS * 32, 2) gfx906_qsa_block_scores_slots_kernel(
    ScoreSlotKeys keys, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned z = blockIdx.y;
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
#pragma unroll
    for (unsigned i = 1; i < (unsigned) kScoreMaxGroups; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; }
    gfx906_qsa_block_scores_multi_body(pooled, dead, q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                                       steps + (size_t) z * kStepCount, 1, max_blocks,
                                       out + (size_t) z * max_blocks, early_exit);
}

__global__ void __launch_bounds__(QSA906_SC_WARPS * 32, 2) gfx906_qsa_block_scores_slot_groups_kernel(
    QsaScoreGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned g = blockIdx.y;
    const float* pooled = groups.pooled[0];
    const float* dead = groups.dead[0];
    int first = groups.first[0];
    int ntok = groups.ntok[0];
#pragma unroll
    for (unsigned i = 1; i < (unsigned) kScoreMaxGroups; ++i) {
        if (g == i) {
            pooled = groups.pooled[i];
            dead = groups.dead[i];
            first = groups.first[i];
            ntok = groups.ntok[i];
        }
    }
    gfx906_qsa_block_scores_multi_body(pooled, dead, q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                       steps + (size_t) first * kStepCount, ntok, max_blocks,
                                       out + (size_t) first * max_blocks, early_exit);
}

__global__ void __launch_bounds__(QSA906_SC_WARPS * 32, 2) gfx906_qsa_block_scores_rows_kernel(
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit, QsaScoreRows srow) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    __shared__ const float* s_pooled[MQ];
    __shared__ const float* s_dead[MQ];
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        s_pooled[0] = srow.pooled[0]; s_dead[0] = srow.dead[0];
        s_pooled[1] = srow.pooled[1]; s_dead[1] = srow.dead[1];
        s_pooled[2] = srow.pooled[2]; s_dead[2] = srow.dead[2];
        s_pooled[3] = srow.pooled[3]; s_dead[3] = srow.dead[3];
        s_pooled[4] = srow.pooled[4]; s_dead[4] = srow.dead[4];
        s_pooled[5] = srow.pooled[5]; s_dead[5] = srow.dead[5];
        s_pooled[6] = srow.pooled[6]; s_dead[6] = srow.dead[6];
        s_pooled[7] = srow.pooled[7]; s_dead[7] = srow.dead[7];
    }
    const int q_f4 = nq * (IDX_HEADS * IDX_DIM / 4);
    if (!early_exit) {
        const float4* q_src = reinterpret_cast<const float4*>(q_idx);
        float4* q_dst = reinterpret_cast<float4*>(qs);
        for (int i = tid; i < q_f4; i += QSA906_SC_WARPS * 32) q_dst[i] = q_src[i];
    }
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * QSA906_SC_WARPS > top) return;
        const float4* q_src = reinterpret_cast<const float4*>(q_idx);
        float4* q_dst = reinterpret_cast<float4*>(qs);
        for (int i = tid; i < q_f4; i += QSA906_SC_WARPS * 32) q_dst[i] = q_src[i];
        __syncthreads();
    }
    const int lane = tid & 31;
    const int64_t wstride = (int64_t) gridDim.x * QSA906_SC_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * QSA906_SC_WARPS + (tid >> 5); b <= top && b < max_blocks; b += wstride) {
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid)
                ? *reinterpret_cast<const float4*>(s_dead[qi] + lane * 4)
                : qsa906_nt_load_f4(s_pooled[qi] + b * IDX_DIM + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * IDX_DIM);
            const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * IDX_DIM);
            const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * IDX_DIM);
            const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * IDX_DIM);
            float score = qsa906_rs4_relu_sum_l28(
                k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w,
                k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w,
                k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w,
                k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w, lane);
            if (lane == 28) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
