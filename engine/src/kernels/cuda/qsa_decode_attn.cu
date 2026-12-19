// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

struct AttnQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(AttnQ81Block) == 36, "Q8_1 block size");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
__device__ __constant__ float kQsaTurbo4Centroids[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f, -0.083292f, -0.058050f, -0.034299f, -0.011349f,
     0.011349f,  0.034299f,  0.058050f,  0.083292f,  0.111036f,  0.143016f,  0.182877f,  0.241529f,
};
__device__ __forceinline__ void load8_turbo4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK_TURBO4) * (int) sizeof(block_turbo4);
    const int b = d0 / QK_TURBO4;
    const int rem = d0 % QK_TURBO4;
    const block_turbo4* blk = reinterpret_cast<const block_turbo4*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float norm = __half2float(__ushort_as_half(blk->norm));
    if (rem < 64) {
        const uint8_t* bytes = blk->qs + rem;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = kQsaTurbo4Centroids[bytes[k] & 0x0F] * norm;
    } else {
        const uint8_t* bytes = blk->qs + (rem - 64);
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = kQsaTurbo4Centroids[bytes[k] >> 4] * norm;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 4) load8_turbo4(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else if constexpr (KV_MODE == 5) {
        // hybrid K8T4 (--kv k8t4): INT8 K, Signed-FWHT Turbo4 V
        if (value) load8_turbo4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else if constexpr (KV_MODE == 4 || KV_MODE == 5) {   // turbo4 / K8T4: Signed-FWHT Lloyd-Max 4-bit V
            constexpr int bytes_per_head = (HD / QK_TURBO4) * (int) sizeof(block_turbo4);
            const int b = t / QK_TURBO4;
            const int rem = t % QK_TURBO4;
            const block_turbo4* blk = reinterpret_cast<const block_turbo4*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float norm = __half2float(__ushort_as_half(blk->norm));
            const uint8_t byte = blk->qs[rem < 64 ? rem : (rem - 64)];
            const int q = rem < 64 ? (byte & 0x0F) : (byte >> 4);
            v = kQsaTurbo4Centroids[q] * norm;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is

#if defined(STRATA_HIP_GFX906)
// ======================= gfx906: INT8-KV chunk attention on V_DOT2_F32_F16 & V_DOT4_I32_I8 =======================
// STRATA_GFX906_ATTN_DOT2:
//   = 1 : lixius V_DOT2_F32_F16 (FP16 Q + V_DOT2 scores + V_DOT2 values)
//   = 2 : V_DOT2+ (same FP16 Q/V_DOT2 numerics, transposed half2 sph[CHUNK/2][G] 3x b128 broadcast + pipelined V loads)
//   = 3 : V_DOT4 (per-32-dim INT8 Q + 2x v_dot4_i32_i8 scores [half LDS traffic, 0 K conv] + V_DOT2+ transposed/pipelined values)
__device__ __forceinline__ float strata_dot2_f32_f16(uint32_t a, uint32_t b, float acc) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}
__device__ __forceinline__ int strata_dot4_i32_i8_zero(uint32_t a, uint32_t b) {
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ int strata_dot4_i32_i8_acc(uint32_t a, uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4((int) a, (int) b, acc, false);
}

// Mode 1: exact port of lixius attn_chunk_kernel_gfx906 (V_DOT2_F32_F16)
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_gfx906(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    constexpr int NG = HD / KV_Q8_GROUP;
    constexpr float kProbScale = 256.0f;

    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    __shared__ __align__(16) __half sqh[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ __half sph[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS)
        sqh[i / HD][i % HD] = __float2half_rn(q[(size_t) (kvh * G) * HD + i]);
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        const long long row = srow[c];
        const uint2 kraw = *reinterpret_cast<const uint2*>(p.k_q + row * HD + lane * 8);
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kraw);
        const __half2 kh[4] = {__floats2half2_rn((float) kb[0], (float) kb[1]),
                               __floats2half2_rn((float) kb[2], (float) kb[3]),
                               __floats2half2_rn((float) kb[4], (float) kb[5]),
                               __floats2half2_rn((float) kb[6], (float) kb[7])};
        const uint32_t k0 = *reinterpret_cast<const uint32_t*>(&kh[0]);
        const uint32_t k1 = *reinterpret_cast<const uint32_t*>(&kh[1]);
        const uint32_t k2 = *reinterpret_cast<const uint32_t*>(&kh[2]);
        const uint32_t k3 = *reinterpret_cast<const uint32_t*>(&kh[3]);
        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * NG + lane / 8]));
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const uint4 qraw = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
            float s = strata_dot2_f32_f16(qraw.x, k0, 0.0f);
            s = strata_dot2_f32_f16(qraw.y, k1, s);
            s = strata_dot2_f32_f16(qraw.z, k2, s);
            s = strata_dot2_f32_f16(qraw.w, k3, s);
            part[h] = s * ksc;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        sph[h][lane] = __float2half_rn(ea * kProbScale);
        sph[h][lane + 32] = __float2half_rn(eb * kProbScale);
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int n_pair = n_here & ~1;
    for (int c = 0; c < n_pair; c += 2) {
        const long long r0 = srow[c], r1 = srow[c + 1];
        float v0 = 0.0f, v1 = 0.0f;
        if (r0 >= 0)
            v0 = (float) p.v_q[r0 * HD + t] * __half2float(__ushort_as_half(p.v_scale[r0 * NG + t / KV_Q8_GROUP]));
        if (r1 >= 0)
            v1 = (float) p.v_q[r1 * HD + t] * __half2float(__ushort_as_half(p.v_scale[r1 * NG + t / KV_Q8_GROUP]));
        const __half2 vv = __floats2half2_rn(v0, v1);
        const uint32_t vb = *reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
        for (int h = 0; h < G; ++h)
            acc[h] = strata_dot2_f32_f16(*reinterpret_cast<const uint32_t*>(&sph[h][c]), vb, acc[h]);
    }
    if (n_here & 1) {
        const int c = n_here - 1;
        if (srow[c] >= 0) {
            const long long r = srow[c];
            const float v =
                (float) p.v_q[r * HD + t] * __half2float(__ushort_as_half(p.v_scale[r * NG + t / KV_Q8_GROUP]));
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c] * kProbScale, v, acc[h]);
        }
    }
    const float inv = 1.0f / kProbScale;
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h] * inv;
}

// Mode 2 (INT8_Q=false: V_DOT2+, 48 VGPRs / 5 waves/SIMD) & Mode 3 (INT8_Q=true: V_DOT4 per-head INT8-Q, <=40 VGPRs / 6 waves/SIMD):
// Transposed sph_t[CHUNK/2][G] (3x broadcast ds_read_b128) + pipelined V global loads.
template <bool INT8_Q, bool V_TURBO4 = false>
__device__ __forceinline__ void attn_chunk_gfx906_opt_body(
    const float* __restrict__ q, const QsaAttnPools& p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    constexpr int NG = HD / KV_Q8_GROUP;
    constexpr float kProbScale = 256.0f;

    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    __shared__ __align__(16) __half sqh[INT8_Q ? 1 : G][INT8_Q ? 1 : HD];
    __shared__ __align__(16) int8_t sq8[INT8_Q ? G : 1][INT8_Q ? HD : 1];
    __shared__ float sq_sc[INT8_Q ? G : 1];
    __shared__ float sq_wmax[INT8_Q ? G : 1][WARPS];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) uint32_t sph_t[CHUNK / 2][G];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    if constexpr (INT8_Q) {
        // Compute per-head amax in 1 barrier without keeping qvals[12] live in VGPRs!
        for (int h = 0; h < G; ++h) {
            const float qv = q[(size_t) (kvh * G + h) * HD + t];
            const float wm = warp_max(fabsf(qv));
            if (lane == 0) sq_wmax[h][warp] = wm;
        }
        __syncthreads();
        for (int h = 0; h < G; ++h) {
            float m = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) m = fmaxf(m, sq_wmax[h][w]);
            if (t == 0) sq_sc[h] = m * (1.0f / 127.0f);
            const float inv = m > 0.0f ? (127.0f / m) : 0.0f;
            const float qv = q[(size_t) (kvh * G + h) * HD + t];
            sq8[h][t] = (int8_t) __float2int_rn(qv * inv);
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS)
            sqh[i / HD][i % HD] = __float2half_rn(q[(size_t) (kvh * G) * HD + i]);
    }
    __syncthreads();

    if constexpr (G == 8) {
        // q4_lite (G=8): pack 2 cells x 8 heads into 16 lanes of reduce12_gfx906 (bitwise-exact, halves Q LDS reads & shuffles).
        for (int c0 = warp; c0 < CHUNK; c0 += 2 * WARPS) {
            const int c1 = c0 + WARPS;
            const bool ok0 = (c0 < n_here && srow[c0] >= 0);
            const bool ok1 = (c1 < n_here && srow[c1] >= 0);
            if (!ok0 && !ok1) {
                if (lane < G) { sp[lane][c0] = -FLT_MAX; sp[lane][c1] = -FLT_MAX; }
                continue;
            }
            const long long row0 = ok0 ? srow[c0] : -1LL;
            const long long row1 = ok1 ? srow[c1] : -1LL;
            const uint2 kraw0 = ok0 ? *reinterpret_cast<const uint2*>(p.k_q + row0 * HD + lane * 8) : make_uint2(0u, 0u);
            const uint2 kraw1 = ok1 ? *reinterpret_cast<const uint2*>(p.k_q + row1 * HD + lane * 8) : make_uint2(0u, 0u);
            const float ksc0 = ok0 ? __half2float(__ushort_as_half(p.k_scale[row0 * NG + (lane >> 3)])) : 0.0f;
            const float ksc1 = ok1 ? __half2float(__ushort_as_half(p.k_scale[row1 * NG + (lane >> 3)])) : 0.0f;
            float part[16];
            if constexpr (INT8_Q) {
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint2 qraw = *reinterpret_cast<const uint2*>(&sq8[h][lane * 8]);
                    int s0 = strata_dot4_i32_i8_zero(qraw.x, kraw0.x);
                    s0 = strata_dot4_i32_i8_acc(qraw.y, kraw0.y, s0);
                    int s1 = strata_dot4_i32_i8_zero(qraw.x, kraw1.x);
                    s1 = strata_dot4_i32_i8_acc(qraw.y, kraw1.y, s1);
                    part[h]     = (float) s0 * ksc0;
                    part[h + 8] = (float) s1 * ksc1;
                }
            } else {
                const int8_t* kb0 = reinterpret_cast<const int8_t*>(&kraw0);
                const int8_t* kb1 = reinterpret_cast<const int8_t*>(&kraw1);
                const __half2 kh0[4] = {__floats2half2_rn((float) kb0[0], (float) kb0[1]),
                                        __floats2half2_rn((float) kb0[2], (float) kb0[3]),
                                        __floats2half2_rn((float) kb0[4], (float) kb0[5]),
                                        __floats2half2_rn((float) kb0[6], (float) kb0[7])};
                const __half2 kh1[4] = {__floats2half2_rn((float) kb1[0], (float) kb1[1]),
                                        __floats2half2_rn((float) kb1[2], (float) kb1[3]),
                                        __floats2half2_rn((float) kb1[4], (float) kb1[5]),
                                        __floats2half2_rn((float) kb1[6], (float) kb1[7])};
                const uint32_t k00 = *reinterpret_cast<const uint32_t*>(&kh0[0]);
                const uint32_t k01 = *reinterpret_cast<const uint32_t*>(&kh0[1]);
                const uint32_t k02 = *reinterpret_cast<const uint32_t*>(&kh0[2]);
                const uint32_t k03 = *reinterpret_cast<const uint32_t*>(&kh0[3]);
                const uint32_t k10 = *reinterpret_cast<const uint32_t*>(&kh1[0]);
                const uint32_t k11 = *reinterpret_cast<const uint32_t*>(&kh1[1]);
                const uint32_t k12 = *reinterpret_cast<const uint32_t*>(&kh1[2]);
                const uint32_t k13 = *reinterpret_cast<const uint32_t*>(&kh1[3]);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint4 qraw = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
                    float s0 = strata_dot2_f32_f16(qraw.x, k00, 0.0f);
                    s0 = strata_dot2_f32_f16(qraw.y, k01, s0);
                    s0 = strata_dot2_f32_f16(qraw.z, k02, s0);
                    s0 = strata_dot2_f32_f16(qraw.w, k03, s0);
                    float s1 = strata_dot2_f32_f16(qraw.x, k10, 0.0f);
                    s1 = strata_dot2_f32_f16(qraw.y, k11, s1);
                    s1 = strata_dot2_f32_f16(qraw.z, k12, s1);
                    s1 = strata_dot2_f32_f16(qraw.w, k13, s1);
                    part[h]     = s0 * ksc0;
                    part[h + 8] = s1 * ksc1;
                }
            }
            const float score = reduce12_gfx906(part, lane);
            const int slot_id = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0) {
                if (slot_id < 8) {
                    const float sc = INT8_Q ? (sq_sc[slot_id] * scale) : scale;
                    sp[slot_id][c0] = ok0 ? (score * sc) : -FLT_MAX;
                } else {
                    const int h1 = slot_id - 8;
                    const float sc = INT8_Q ? (sq_sc[h1] * scale) : scale;
                    sp[h1][c1] = ok1 ? (score * sc) : -FLT_MAX;
                }
            }
        }
    } else
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        const long long row = srow[c];
        const uint2 kraw = *reinterpret_cast<const uint2*>(p.k_q + row * HD + lane * 8);
        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * NG + (lane >> 3)]));
        float part[16];
        if constexpr (INT8_Q) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint2 qraw = *reinterpret_cast<const uint2*>(&sq8[h][lane * 8]);
                int s = strata_dot4_i32_i8_zero(qraw.x, kraw.x);
                s = strata_dot4_i32_i8_acc(qraw.y, kraw.y, s);
                part[h] = (float) s * ksc;
            }
        } else {
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kraw);
            const __half2 kh[4] = {__floats2half2_rn((float) kb[0], (float) kb[1]),
                                   __floats2half2_rn((float) kb[2], (float) kb[3]),
                                   __floats2half2_rn((float) kb[4], (float) kb[5]),
                                   __floats2half2_rn((float) kb[6], (float) kb[7])};
            const uint32_t k0 = *reinterpret_cast<const uint32_t*>(&kh[0]);
            const uint32_t k1 = *reinterpret_cast<const uint32_t*>(&kh[1]);
            const uint32_t k2 = *reinterpret_cast<const uint32_t*>(&kh[2]);
            const uint32_t k3 = *reinterpret_cast<const uint32_t*>(&kh[3]);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint4 qraw = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
                float s = strata_dot2_f32_f16(qraw.x, k0, 0.0f);
                s = strata_dot2_f32_f16(qraw.y, k1, s);
                s = strata_dot2_f32_f16(qraw.z, k2, s);
                s = strata_dot2_f32_f16(qraw.w, k3, s);
                part[h] = s * ksc;
            }
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) {
            if constexpr (INT8_Q) sp[head][c] = score * (sq_sc[head] * scale);
            else sp[head][c] = score * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += WARPS) {
        const int c0p = 2 * lane, c1p = 2 * lane + 1;
        const float a = sp[h][c0p], b = sp[h][c1p];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (c0p < n_here && srow[c0p] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (c1p < n_here && srow[c1p] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][c0p] = ea;
        sp[h][c1p] = eb;
        const __half2 ph = __floats2half2_rn(ea * kProbScale, eb * kProbScale);
        sph_t[lane][h] = *reinterpret_cast<const uint32_t*>(&ph);
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const int n_pairs = n_here >> 1;
    if constexpr (V_TURBO4) {
        constexpr int bytes_per_head = (HD / QK_TURBO4) * (int) sizeof(block_turbo4);
        const int vb_idx = t / QK_TURBO4;
        const int vrem = t % QK_TURBO4;
        const int vbyte = vrem < 64 ? vrem : (vrem - 64);
        const bool vhi = vrem >= 64;
        auto load_pair_t4 = [&](int cp, uint8_t& b0, uint16_t& s0, uint8_t& b1, uint16_t& s1) {
            const long long r0 = srow[2 * cp], r1 = srow[2 * cp + 1];
            if (r0 >= 0) {
                const block_turbo4* blk0 = reinterpret_cast<const block_turbo4*>(p.v_q4 + r0 * bytes_per_head) + vb_idx;
                b0 = __ldg(&blk0->qs[vbyte]); s0 = __ldg(&blk0->norm);
            } else { b0 = 0; s0 = 0; }
            if (r1 >= 0) {
                const block_turbo4* blk1 = reinterpret_cast<const block_turbo4*>(p.v_q4 + r1 * bytes_per_head) + vb_idx;
                b1 = __ldg(&blk1->qs[vbyte]); s1 = __ldg(&blk1->norm);
            } else { b1 = 0; s1 = 0; }
        };
        uint8_t nb0 = 0, nb1 = 0;
        uint16_t ns0 = 0, ns1 = 0;
        if (n_pairs > 0) load_pair_t4(0, nb0, ns0, nb1, ns1);
        for (int cp = 0; cp < n_pairs; ++cp) {
            const uint8_t cb0 = nb0, cb1 = nb1;
            const uint16_t cs0 = ns0, cs1 = ns1;
            if (cp + 1 < n_pairs) load_pair_t4(cp + 1, nb0, ns0, nb1, ns1);
            const int q0 = vhi ? (cb0 >> 4) : (cb0 & 0x0F);
            const int q1 = vhi ? (cb1 >> 4) : (cb1 & 0x0F);
            const float v0 = kQsaTurbo4Centroids[q0] * __half2float(__ushort_as_half(cs0));
            const float v1 = kQsaTurbo4Centroids[q1] * __half2float(__ushort_as_half(cs1));
            const __half2 vv = __floats2half2_rn(v0, v1);
            const uint32_t vb = *reinterpret_cast<const uint32_t*>(&vv);
            if constexpr (G == 12) {
                const uint4* ph4 = reinterpret_cast<const uint4*>(&sph_t[cp][0]);
                const uint4 p0 = ph4[0], p1 = ph4[1], p2 = ph4[2];
                acc[0]  = strata_dot2_f32_f16(p0.x, vb, acc[0]);
                acc[1]  = strata_dot2_f32_f16(p0.y, vb, acc[1]);
                acc[2]  = strata_dot2_f32_f16(p0.z, vb, acc[2]);
                acc[3]  = strata_dot2_f32_f16(p0.w, vb, acc[3]);
                acc[4]  = strata_dot2_f32_f16(p1.x, vb, acc[4]);
                acc[5]  = strata_dot2_f32_f16(p1.y, vb, acc[5]);
                acc[6]  = strata_dot2_f32_f16(p1.z, vb, acc[6]);
                acc[7]  = strata_dot2_f32_f16(p1.w, vb, acc[7]);
                acc[8]  = strata_dot2_f32_f16(p2.x, vb, acc[8]);
                acc[9]  = strata_dot2_f32_f16(p2.y, vb, acc[9]);
                acc[10] = strata_dot2_f32_f16(p2.z, vb, acc[10]);
                acc[11] = strata_dot2_f32_f16(p2.w, vb, acc[11]);
            } else {
#pragma unroll
                for (int h = 0; h < G; ++h)
                    acc[h] = strata_dot2_f32_f16(sph_t[cp][h], vb, acc[h]);
            }
        }
        if (n_here & 1) {
            const int c = n_here - 1;
            if (srow[c] >= 0) {
                const block_turbo4* blk = reinterpret_cast<const block_turbo4*>(p.v_q4 + srow[c] * bytes_per_head) + vb_idx;
                const uint8_t b = __ldg(&blk->qs[vbyte]);
                const int qv = vhi ? (b >> 4) : (b & 0x0F);
                const float v = kQsaTurbo4Centroids[qv] * __half2float(__ushort_as_half(__ldg(&blk->norm)));
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c] * kProbScale, v, acc[h]);
            }
        }
    } else {
        const int vg = t / KV_Q8_GROUP;
        auto load_pair_raw = [&](int cp, int8_t& q0, uint16_t& s0, int8_t& q1, uint16_t& s1) {
            const long long r0 = srow[2 * cp], r1 = srow[2 * cp + 1];
            if (r0 >= 0) { q0 = p.v_q[r0 * HD + t]; s0 = p.v_scale[r0 * NG + vg]; }
            else { q0 = 0; s0 = 0; }
            if (r1 >= 0) { q1 = p.v_q[r1 * HD + t]; s1 = p.v_scale[r1 * NG + vg]; }
            else { q1 = 0; s1 = 0; }
        };
        int8_t nq0 = 0, nq1 = 0;
        uint16_t ns0 = 0, ns1 = 0;
        if (n_pairs > 0) load_pair_raw(0, nq0, ns0, nq1, ns1);
        for (int cp = 0; cp < n_pairs; ++cp) {
            const int8_t cq0 = nq0, cq1 = nq1;
            const uint16_t cs0 = ns0, cs1 = ns1;
            if (cp + 1 < n_pairs) load_pair_raw(cp + 1, nq0, ns0, nq1, ns1);
            const float v0 = (float) cq0 * __half2float(__ushort_as_half(cs0));
            const float v1 = (float) cq1 * __half2float(__ushort_as_half(cs1));
            const __half2 vv = __floats2half2_rn(v0, v1);
            const uint32_t vb = *reinterpret_cast<const uint32_t*>(&vv);
            if constexpr (G == 12) {
                const uint4* ph4 = reinterpret_cast<const uint4*>(&sph_t[cp][0]);
                const uint4 p0 = ph4[0], p1 = ph4[1], p2 = ph4[2];
                acc[0]  = strata_dot2_f32_f16(p0.x, vb, acc[0]);
                acc[1]  = strata_dot2_f32_f16(p0.y, vb, acc[1]);
                acc[2]  = strata_dot2_f32_f16(p0.z, vb, acc[2]);
                acc[3]  = strata_dot2_f32_f16(p0.w, vb, acc[3]);
                acc[4]  = strata_dot2_f32_f16(p1.x, vb, acc[4]);
                acc[5]  = strata_dot2_f32_f16(p1.y, vb, acc[5]);
                acc[6]  = strata_dot2_f32_f16(p1.z, vb, acc[6]);
                acc[7]  = strata_dot2_f32_f16(p1.w, vb, acc[7]);
                acc[8]  = strata_dot2_f32_f16(p2.x, vb, acc[8]);
                acc[9]  = strata_dot2_f32_f16(p2.y, vb, acc[9]);
                acc[10] = strata_dot2_f32_f16(p2.z, vb, acc[10]);
                acc[11] = strata_dot2_f32_f16(p2.w, vb, acc[11]);
            } else {
#pragma unroll
                for (int h = 0; h < G; ++h)
                    acc[h] = strata_dot2_f32_f16(sph_t[cp][h], vb, acc[h]);
            }
        }
        if (n_here & 1) {
            const int c = n_here - 1;
            if (srow[c] >= 0) {
                const long long r = srow[c];
                const float v = (float) p.v_q[r * HD + t] * __half2float(__ushort_as_half(p.v_scale[r * NG + vg]));
#pragma unroll
                for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c] * kProbScale, v, acc[h]);
            }
        }
    }
    const float inv = 1.0f / kProbScale;
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h] * inv;
}

template <bool INT8_Q, bool V_TURBO4 = false>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_kernel_gfx906_opt(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_gfx906_opt_body<INT8_Q, V_TURBO4>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                 part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

template <bool INT8_Q, bool V_TURBO4 = false>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_gfx906_opt_slots_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_gfx906_opt_body<INT8_Q, V_TURBO4>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                 part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Zero-loss (100% bit-for-bit identical to attn_chunk_kernel<0>) gfx906 Wave64 FP16-KV decode attention:
// - XOR-swizzled sq[G][HD] eliminates 2-way LDS bank conflicts across all 96 Q loads/CTA;
// - 2-stage software-pipelined uint4 global K loads + 16-exchange DPP/swizzle reduce12_gfx906 (replaces 60 shuffles);
// - Transposed cell-major spt[CHUNK][G] (3x uniform ds_read_b128 broadcasts/cell) + 4-way software-pipelined V loads.
__device__ __forceinline__ void attn_chunk_f16_gfx906_body(
    const float* __restrict__ q, const QsaAttnPools& p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    auto load_k4 = [&](int c) -> uint4 {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        return r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD + lane * 8))
                      : make_uint4(0u, 0u, 0u, 0u);
    };
    const int qflip = lane & 4;
    if constexpr (G == 8) {
        // q4_lite (G=8): pack 2 cells x 8 heads into 16 lanes of reduce12_gfx906 (bitwise-exact, halves Q LDS reads & shuffles).
        uint4 nk0 = load_k4(warp);
        uint4 nk1 = load_k4(warp + WARPS);
        for (int ic = 0; ic < CHUNK / WARPS; ic += 2) {
            const int c0 = warp + ic * WARPS;
            const int c1 = c0 + WARPS;
            const uint4 raw0 = nk0, raw1 = nk1;
            if (ic + 2 < CHUNK / WARPS) {
                nk0 = load_k4(c0 + 2 * WARPS);
                nk1 = load_k4(c1 + 2 * WARPS);
            }
            const bool ok0 = (c0 < n_here && srow[c0] >= 0);
            const bool ok1 = (c1 < n_here && srow[c1] >= 0);
            if (!ok0 && !ok1) {
                if (lane < G) { spt[c0][lane] = -FLT_MAX; spt[c1][lane] = -FLT_MAX; }
                continue;
            }
            const __half2* h2_0 = reinterpret_cast<const __half2*>(&raw0);
            const __half2* h2_1 = reinterpret_cast<const __half2*>(&raw1);
            float k8_0[8], k8_1[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __half22float2(h2_0[j]);
                k8_0[2 * j] = f0.x; k8_0[2 * j + 1] = f0.y;
                const float2 f1 = __half22float2(h2_1[j]);
                k8_1[2 * j] = f1.x; k8_1[2 * j + 1] = f1.y;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                part[h]     = k8_0[0] * qa.x + k8_0[1] * qa.y + k8_0[2] * qa.z + k8_0[3] * qa.w +
                              k8_0[4] * qb.x + k8_0[5] * qb.y + k8_0[6] * qb.z + k8_0[7] * qb.w;
                part[h + 8] = k8_1[0] * qa.x + k8_1[1] * qa.y + k8_1[2] * qa.z + k8_1[3] * qa.w +
                              k8_1[4] * qb.x + k8_1[5] * qb.y + k8_1[6] * qb.z + k8_1[7] * qb.w;
            }
            const float score = reduce12_gfx906(part, lane);
            const int slot_id = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0) {
                if (slot_id < 8) spt[c0][slot_id]     = ok0 ? (score * scale) : -FLT_MAX;
                else             spt[c1][slot_id - 8] = ok1 ? (score * scale) : -FLT_MAX;
            }
        }
    } else {
        uint4 nk = load_k4(warp);
        for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
            const int c = warp + ic * WARPS;
            const uint4 raw = nk;
            if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) spt[c][lane] = -FLT_MAX;
                continue;
            }
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float k8[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                k8[2 * j] = f.x;
                k8[2 * j + 1] = f.y;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = reduce12_gfx906(part, lane);
            const int head = reduce12_head_of_lane(lane);
            if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    auto load_v16 = [&](int c) -> uint16_t {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        return r >= 0 ? __ldg(p.v_pool + r * HD + t) : 0u;
    };
    auto accum_cell = [&](int c, uint16_t vbits) {
        if (srow[c] >= 0) {
            const float v = __half2float(__ushort_as_half(vbits));
            fold_cell<G>(acc, &spt[c][0], v);
        }
    };
    uint16_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    if (n_here > 0) v0 = load_v16(0);
    if (n_here > 1) v1 = load_v16(1);
    if (n_here > 2) v2 = load_v16(2);
    if (n_here > 3) v3 = load_v16(3);
    int c = 0;
    for (; c + 3 < n_here; c += 4) {
        const uint16_t c0v = v0, c1v = v1, c2v = v2, c3v = v3;
        if (c + 4 < n_here) v0 = load_v16(c + 4);
        if (c + 5 < n_here) v1 = load_v16(c + 5);
        if (c + 6 < n_here) v2 = load_v16(c + 6);
        if (c + 7 < n_here) v3 = load_v16(c + 7);
        accum_cell(c + 0, c0v);
        accum_cell(c + 1, c1v);
        accum_cell(c + 2, c2v);
        accum_cell(c + 3, c3v);
    }
    if (c < n_here)     accum_cell(c, v0);
    if (c + 1 < n_here) accum_cell(c + 1, v1);
    if (c + 2 < n_here) accum_cell(c + 2, v2);
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

__global__ void __launch_bounds__(THREADS, 4) attn_chunk_f16_gfx906_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_f16_gfx906_body(q, p, ids, step, n_kv_heads, page_size, scale,
                               part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(THREADS, 4) attn_chunk_f16_gfx906_slots_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_f16_gfx906_body(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                               part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

bool gfx906_f16_attn_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_F16");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

int gfx906_dot2_attn_mode() {
    static const int mode = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1') return 0;
        const char* v = std::getenv("STRATA_GFX906_ATTN_DOT2");
        if (!v || !*v) return 0;
        const int m = std::atoi(v);
        return (m >= 1 && m <= 3) ? m : 0;
    }();
    return mode;
}

#include "gfx906_qsa_attn_f16.cuh"
#include "gfx906_qsa_attn_i8.cuh"
#endif  // STRATA_HIP_GFX906

// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* __restrict__ q, QsaAttnSlotPools ps,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = (float) p.v_q[srow[c] * HD + t] * sc;
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else if constexpr (KV_MODE == 4 || KV_MODE == 5) {
        constexpr int bytes_per_head = (HD / QK_TURBO4) * (int) sizeof(block_turbo4);
        const int b = d / QK_TURBO4;
        const int rem = d % QK_TURBO4;
        const block_turbo4* blk = reinterpret_cast<const block_turbo4*>(p.v_q4 + row * bytes_per_head) + b;
        const float norm = __half2float(__ushort_as_half(blk->norm));
        const uint8_t byte = blk->qs[rem < 64 ? rem : (rem - 64)];
        const int q = rem < 64 ? (byte & 0x0F) : (byte >> 4);
        return kQsaTurbo4Centroids[q] * norm;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                const float* __restrict__ pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_kernel(const float* __restrict__ part_acc,
                                                           const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, int n_chunks,
                                                           const int32_t* __restrict__ steps,
                                                           float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if !defined(STRATA_HIP_GFX906)
__device__ __forceinline__ void attn_q8_1_store_gated(AttnQ81Block* __restrict__ dst, int lane, float val, float raw) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    const float sig = 1.0f / (1.0f + expf(-raw));
    const float gated = __fmul_rn(val, sig);
#else
    const float sig = q81_div(1.0f, 1.0f + __expf(-raw));
    const float gated = val * sig;
#endif
    const float amax = warp_max(fabsf(gated));
    const float sum = warp_sum(gated);
    const float sc = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qv = q8_1_quant(gated, sc, amax);
    dst->qs[lane] = qv;
    if (lane == 0) dst->ds = q8_1_ds(sc, sum);
}

template <int U>
__global__ void __launch_bounds__(HD) attn_merge_v2_gated_q8_kernel(const float* part_acc_,
                                                                    const float* part_m_,
                                                                    const float* part_l_, int n_chunks,
                                                                    const int32_t* steps_,
                                                                    const float* q_full_,
                                                                    AttnQ81Block* xq_,
                                                                    long long scratch_stride = 0) {
    pdl_wait();
    pdl_trigger();
    const float* STRATA_PDL_RESTRICT part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT part_m = part_m_;
    const float* STRATA_PDL_RESTRICT part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT steps = steps_;
    const float* STRATA_PDL_RESTRICT q_full = q_full_;
    AttnQ81Block* STRATA_PDL_RESTRICT xq = xq_;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    const int width = __ldg(steps + (size_t) blockIdx.y * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float val = L > 0.0f ? acc / L : 0.0f;
    const size_t head_global = (size_t) blockIdx.y * (size_t) gridDim.x + (size_t) h;
    const float raw = q_full[head_global * (2 * HD) + HD + d];
    attn_q8_1_store_gated(xq + head_global * (HD / 32) + (d >> 5), d & 31, val, raw);
}
#endif

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        return b != nullptr && std::atoi(b) != 0;
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, 4 turbo4, 5 int8 K with turbo4 V (k8t4)
int attn_kv_mode(const QsaAttnPools& p) {
    return (p.k_q != nullptr && p.v_q4 != nullptr) ? (p.kv_turbo4 ? 5 : 3)
           : (p.kv_turbo4 ? 4 : (p.k_q4 != nullptr ? 2 : (p.k_q != nullptr ? 1 : 0)));
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
#if defined(STRATA_HIP_GFX906)
    return env >= 0 ? env : 1;
#else
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
#endif
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    if (v2)
        attn_merge_v2_kernel<kMergeU><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, steps,
                                                                         attn, stride);
    else
        attn_merge_kernel<<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
}

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    const int kv_mode = (pools.k_q != nullptr && pools.v_q4 != nullptr) ? (pools.kv_turbo4 ? 5 : 3)
                        : (pools.kv_turbo4 ? 4
                        : (pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr ? 1 : 0)));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
    if (kv_mode == 5) STRATA_ATTN_LC(5);
        else if (kv_mode == 4) STRATA_ATTN_LC(4);
        else if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    if (kernel < 0 && kv_mode == 1 && gfx906_i8_sdot4_attn_on() && query_swizzle_gfx906_device()) {
        gfx906_attn_i8_sdot4_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 1 && gfx906_dot2_attn_mode() > 0 && query_swizzle_gfx906_device()) {
        const int dm = gfx906_dot2_attn_mode();
        if (dm == 3)
            attn_chunk_kernel_gfx906_opt<true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (dm == 2)
            attn_chunk_kernel_gfx906_opt<false><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_kernel_gfx906<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 5 && gfx906_dot2_attn_mode() > 0 && query_swizzle_gfx906_device()) {
        attn_chunk_kernel_gfx906_opt<false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 0 && gfx906_f16_dot2_attn_on() && query_swizzle_gfx906_device()) {
        gfx906_attn_f16_dot2_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 0 && gfx906_f16_attn_on() && query_swizzle_gfx906_device()) {
        attn_chunk_f16_gfx906_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            attn_chunk_kernel<1, false, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<1, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
    if (kv_mode == 5)
        STRATA_ATTN_CHUNK_SEL(5, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 4)
        STRATA_ATTN_CHUNK_SEL(4, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK_SEL(3, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK_SEL(2, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK_SEL(1, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
    else
        STRATA_ATTN_CHUNK_SEL(0, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

void launch_merge_gated_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                              int64_t n_q, const float* q_full, void* xq, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
#if defined(STRATA_HIP_GFX906)
    gfx906_attn_merge_v2_gated_q8_kernel<8><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
        part_acc, part_m, part_l, n_chunks, steps, q_full, static_cast<AttnQ81Block*>(xq), stride);
#else
    launch_pdl(attn_merge_v2_gated_q8_kernel<kMergeU>, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st,
               part_acc, part_m, part_l, n_chunks, steps, q_full, static_cast<AttnQ81Block*>(xq), stride);
#endif
}

bool qsa_decode_attn_slots_impl(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                const float* q_full, void* xq) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    const bool gated = (q_full != nullptr && xq != nullptr);
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        (!gated && !attn)) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    const bool gfx906_dev = !lane_cell && query_swizzle_gfx906_device();
    const int dm906 = gfx906_dev ? gfx906_dot2_attn_mode() : 0;
    const bool use_gfx906_f16 = gfx906_dev && kv_mode == 0 && gfx906_f16_attn_on();
    const bool use_gfx906_k8t4 = gfx906_dev && kv_mode == 5 && dm906 > 0;
    const bool use_gfx906_i8_sdot4 = gfx906_dev && kv_mode == 1 && gfx906_i8_sdot4_attn_on();
    const bool use_gfx906_q8_opt = !use_gfx906_i8_sdot4 && gfx906_dev && kv_mode == 1 && dm906 >= 2;
    if ((use_gfx906_i8_sdot4 || use_gfx906_q8_opt) && !gfx906_qsa_slots_i8_on()) return false;
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (!use_gfx906_i8_sdot4 && !use_gfx906_q8_opt && query_swizzle && gfx906_dev && kv_mode == 1) return false;
    if (!use_gfx906_i8_sdot4 && gfx906_dev && kv_mode == 1 && dm906 == 1) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_HIP_GFX906)
    if (use_gfx906_f16 && gfx906_f16_dot2_attn_on()) {
        gfx906_attn_f16_dot2_slots_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
            part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (use_gfx906_f16) {
        attn_chunk_f16_gfx906_slots_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
            part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (use_gfx906_k8t4) {
        attn_chunk_gfx906_opt_slots_kernel<false, true><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
            part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (use_gfx906_i8_sdot4) {
        gfx906_attn_i8_sdot4_slots_kernel<<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
            part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (use_gfx906_q8_opt) {
        if (dm906 == 3)
            attn_chunk_gfx906_opt_slots_kernel<true, false><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_gfx906_opt_slots_kernel<false, false><<<grid, THREADS, 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) attn_chunk_slots_pre75_kernel<M, 8, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) attn_chunk_slots_pre75_kernel<M, 2, false><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
    if (kv_mode == 5) STRATA_ATTN_SLOTS_PRE75(5);
        else if (kv_mode == 4) STRATA_ATTN_SLOTS_PRE75(4);
        else if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC) attn_chunk_slots_kernel<M, LC><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (lane_cell) {
        if (kv_mode == 5) STRATA_ATTN_SLOTS(5, true);
            else if (kv_mode == 4) STRATA_ATTN_SLOTS(4, true);
            else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else {
        if (kv_mode == 5) STRATA_ATTN_SLOTS(5, false);
            else if (kv_mode == 4) STRATA_ATTN_SLOTS(4, false);
            else if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    if (gated)
        launch_merge_gated_batch(steps, cap, s, scratch, n_q, q_full, xq, st);
    else
        launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                     (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                                 const float* q_full, void* xq, void* merge_after) {
    if (n_q <= 0) return;
    const bool gated = (q_full != nullptr && xq != nullptr);
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535 || (!gated && !attn)) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    if (merge_after != nullptr) {
        const cudaError_t we = cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
        if (we != cudaSuccess) {
            std::fprintf(stderr, "qsa_decode_attn_batch_gated: wait event failed: %s\n", cudaGetErrorString(we));
            std::exit(1);
        }
    }
    if (gated)
        launch_merge_gated_batch(steps, cap, s, scratch, n_q, q_full, xq, st);
    else
        launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    return qsa_decode_attn_slots_impl(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, nullptr, nullptr);
}

bool qsa_decode_attn_slots_gated(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids,
                                 const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn,
                                 int64_t n_q, void* stream, const float* q_full, void* xq) {
    return qsa_decode_attn_slots_impl(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, xq);
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kv_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    if (!per_row && n_q <= kQsaAttnMaxSlots) {
        QsaAttnSlotPools sp{};
        for (int64_t r = 0; r < n_q; ++r) sp.p[r] = rows.p[r];
        if (qsa_decode_attn_slots(q, sp, ids, steps, cap, s, scratch, attn, n_q, stream)) return;
    }
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) attn_chunk_rows_pre75_kernel<M, 8, true><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) attn_chunk_rows_pre75_kernel<M, 2, false><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
    if (kv_mode == 5) STRATA_ATTN_ROWS_PRE75(5);
        else if (kv_mode == 4) STRATA_ATTN_ROWS_PRE75(4);
        else if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M) attn_chunk_rows_kernel<M><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (kv_mode == 5) STRATA_ATTN_ROWS(5);
        else if (kv_mode == 4) STRATA_ATTN_ROWS(4);
        else if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = (pools.k_q != nullptr && pools.v_q4 != nullptr) ? (pools.kv_turbo4 ? 5 : 3)
                        : (pools.kv_turbo4 ? 4
                        : (pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr ? 1 : 0)));
    if (kv_mode == 5 ? (!pools.k_q || !pools.k_scale || !pools.v_q4)
                     : kv_mode == 4 ? (!pools.k_q4 || !pools.v_q4)
                     : kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (kv_mode == 1 && attn_v3_on())
        attn_chunk_q8_v3_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
#if defined(STRATA_HIP_GFX906)
    if (kv_mode == 1 && gfx906_i8_sdot4_attn_on() && query_swizzle_gfx906_device())
        gfx906_attn_i8_sdot4_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
                                                              (int) s.page_size, scale, part_acc, part_m,
                                                              part_l, n_chunks, 0, 0);
    else if (kv_mode == 5 && gfx906_dot2_attn_mode() > 0 && query_swizzle_gfx906_device())
        attn_chunk_kernel_gfx906_opt<false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
                                                                            (int) s.page_size, scale, part_acc, part_m,
                                                                            part_l, n_chunks, 0, 0);
    else
#endif
    if (kv_mode == 5)
        STRATA_ATTN_CHUNK(5)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 4)
        STRATA_ATTN_CHUNK(4)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
#if defined(STRATA_HIP_GFX906)
    else if (kv_mode == 0 && gfx906_f16_dot2_attn_on() && query_swizzle_gfx906_device())
        gfx906_attn_f16_dot2_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
                                                             (int) s.page_size, scale, part_acc, part_m, part_l,
                                                             n_chunks, 0, 0);
    else if (kv_mode == 0 && gfx906_f16_attn_on() && query_swizzle_gfx906_device())
        attn_chunk_f16_gfx906_kernel<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
                                                               (int) s.page_size, scale, part_acc, part_m, part_l,
                                                               n_chunks, 0, 0);
#endif
    else
        STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
