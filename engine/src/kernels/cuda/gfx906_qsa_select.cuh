// engine/src/kernels/cuda/gfx906_qsa_select.cuh
// Stage Q4-9 (OPT-5): MI50 (gfx906) 0-Spill Wave64 DPP QSA Block Scorer.
//
// Replaces `block_scores_multi_kernel` / `block_scores_slots_kernel` /
// `block_scores_slot_groups_multi_kernel` on gfx906 (which spill 48 B due to
// runtime indexing of by-value `QsaScoreRows` and execute 5 ds_bpermute_b32 per
// head/query/block) with 0-spill Wave64 DPP kernels:
//   - pure ALU DPP + SALU readlane 32-lane sub-wave reduction (0 ds_bpermute,
//     exact binary-tree float addition order matching 5-step xor-butterfly)
//   - non-temporal loads (`__builtin_nontemporal_load`) on streamed `pooled` keys
//   - `QsaScoreRows` omitted from the shared-key path and constant-index unpacked
//     into LDS on the per-query rows path (0 B private stack spill)
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_select.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

typedef float qsa906_f32x4 __attribute__((ext_vector_type(4), aligned(16)));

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

// 32-lane sub-wave sum inside Wave64 via pure ALU DPP + SALU readlane (0 ds_bpermute).
__device__ __forceinline__ float qsa906_dpp_sum32(float v, int lane64) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? (r0 + r16) : (r32 + r48);
}

__device__ __forceinline__ void gfx906_qsa_block_scores_multi_body(
    const float* __restrict__ pooled, const float* __restrict__ dead,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    const int tid = (int) threadIdx.x;
    if (!early_exit)
        for (int i = tid; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) qs[i] = q_idx[i];
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = tid; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane64 = tid & 63;
    const int lane = tid & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (tid >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = qsa906_nt_load_f4(pooled + b * IDX_DIM + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                d = qsa906_dpp_sum32(d, lane64);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

__global__ void __launch_bounds__(SCORE_WARPS * 32, 4) gfx906_qsa_block_scores_multi_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    gfx906_qsa_block_scores_multi_body(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32, 4) gfx906_qsa_block_scores_slots_kernel(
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

__global__ void __launch_bounds__(SCORE_WARPS * 32, 4) gfx906_qsa_block_scores_slot_groups_kernel(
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

__global__ void __launch_bounds__(SCORE_WARPS * 32, 4) gfx906_qsa_block_scores_rows_kernel(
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
    if (!early_exit)
        for (int i = tid; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) qs[i] = q_idx[i];
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = tid; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane64 = tid & 63;
    const int lane = tid & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (tid >> 5); b <= top && b < max_blocks; b += wstride) {
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid)
                ? *reinterpret_cast<const float4*>(s_dead[qi] + lane * 4)
                : qsa906_nt_load_f4(s_pooled[qi] + b * IDX_DIM + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                d = qsa906_dpp_sum32(d, lane64);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
