// engine/src/kernels/cuda/gfx906_qsa_attn_f16.cuh
// Stage Q4-11.2: MI50 (gfx906) Native v_dot2_f32_f16 FP16-KV QSA Decode Attention.
//
// Upgrades FP16-KV (`kv_mode == 0`) decode attention on gfx906 (`attn_chunk_f16_gfx906_*`):
//   - Stages Q in FP16 LDS `sqh[G][HD]` (4 KB for G=8, half of FP32 `sq`, 1x `ds_read_b128`/head)
//   - Scores QK with native `v_dot2_f32_f16` (2x MAC throughput, FP32 accum, zero FP16->FP32 K unpack)
//   - DPP-first 16-value reduce-scatter (`o=1,2` single-cycle DPP + `o=4,8` ds_swizzle + 1x `o=16`
//     ds_bpermute instead of 8x `o=16` ds_bpermute)
//   - Pure-DPP softmax max/sum (0 ds_bpermute) + in-register `0xb1` DPP pairing into `sph_t[CHUNK/2][G]`
//   - Raw-`uint16_t` packed V accumulation (`v0 | (v1 << 16)` -> `v_dot2_f32_f16`, zero FP16->FP32 V
//     conversions, 2x fewer LDS probability reads, 4-way pipelined V loads)
//   - Paired with `attn_merge_v2_kernel` default ON on gfx906 (bitwise exact to v1 merge).
//
// Opt-out: `STRATA_QSA_ATTN_F16_DOT2=0` (or `STRATA_BIT_EXACT=1` or `STRATA_GFX906_ATTN_F16=0`).
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_decode_attn.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

inline bool gfx906_f16_dot2_attn_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* f16 = std::getenv("STRATA_GFX906_ATTN_F16");
        if (f16 && f16[0] == '0' && f16[1] == '\0') return false;
        const char* v = std::getenv("STRATA_QSA_ATTN_F16_DOT2");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ float attn906_dpp_sum32(float v, int lane64) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? r0 : r1;
}

__device__ __forceinline__ float attn906_dpp_max32(float v, int lane64) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? r0 : r1;
}

// DPP-first 16-value reduce-scatter across 32 lanes:
// 12x single-cycle DPP (o=1,2) + 3x ds_swizzle (o=4,8) + 1x ds_bpermute (o=16).
__device__ __forceinline__ float attn906_reduce16_dpp(const float (&part)[16], int lane) {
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
    r1 += __shfl_xor(r1, 16, 32);
    return r1;
}

__device__ __forceinline__ int attn906_reduce16_slot(int lane) {
    return ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3);
}

__device__ __forceinline__ void gfx906_attn_f16_dot2_body(
    const float* __restrict__ q, const QsaAttnPools& p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    constexpr float kProbScale = 256.0f;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    __shared__ __align__(16) __half sqh[G][HD];
    __shared__ __align__(16) float sp[G][CHUNK];
    __shared__ __align__(16) uint32_t sph_t[CHUNK / 2][G];
    __shared__ long long srow[CHUNK];

    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, lane64 = t & 63;
    const int c0_base = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0_base);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i4 = t; i4 < (G * HD) / 4; i4 += THREADS) {
        const float4 qf = *reinterpret_cast<const float4*>(q + (size_t) (kvh * G) * HD + i4 * 4);
        const __half2 h0 = __floats2half2_rn(qf.x, qf.y);
        const __half2 h1 = __floats2half2_rn(qf.z, qf.w);
        const int base = i4 * 4;
        *reinterpret_cast<uint2*>(&sqh[base / HD][base % HD]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0_base + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    auto load_k4 = [&](int c) -> uint4 {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        return r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD + lane * 8)) : make_uint4(0u, 0u, 0u, 0u);
    };

    if constexpr (G == 8) {
        uint4 nk0 = load_k4(warp);
        uint4 nk1 = load_k4(warp + WARPS);
        for (int ic = 0; ic < CHUNK / WARPS; ic += 2) {
            const int c0 = warp + ic * WARPS, c1 = c0 + WARPS;
            const uint4 raw0 = nk0, raw1 = nk1;
            if (ic + 2 < CHUNK / WARPS) {
                nk0 = load_k4(c0 + 2 * WARPS);
                nk1 = load_k4(c1 + 2 * WARPS);
            }
            const bool ok0 = (c0 < n_here && srow[c0] >= 0);
            const bool ok1 = (c1 < n_here && srow[c1] >= 0);
            if (!ok0 && !ok1) {
                if (lane < G) { sp[lane][c0] = -FLT_MAX; sp[lane][c1] = -FLT_MAX; }
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint4 qr = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
                float s0 = 0.0f, s1 = 0.0f;
                s0 = strata_dot2_f32_f16(qr.x, raw0.x, s0); s1 = strata_dot2_f32_f16(qr.x, raw1.x, s1);
                s0 = strata_dot2_f32_f16(qr.y, raw0.y, s0); s1 = strata_dot2_f32_f16(qr.y, raw1.y, s1);
                s0 = strata_dot2_f32_f16(qr.z, raw0.z, s0); s1 = strata_dot2_f32_f16(qr.z, raw1.z, s1);
                s0 = strata_dot2_f32_f16(qr.w, raw0.w, s0); s1 = strata_dot2_f32_f16(qr.w, raw1.w, s1);
                part[h] = s0;
                part[h + 8] = s1;
            }
            const float score = attn906_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int sid = attn906_reduce16_slot(lane);
                if (sid < 8) sp[sid][c0]     = ok0 ? (score * scale) : -FLT_MAX;
                else         sp[sid - 8][c1] = ok1 ? (score * scale) : -FLT_MAX;
            }
        }
    } else {
        uint4 nk = load_k4(warp);
        for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
            const int c = warp + ic * WARPS;
            const uint4 raw = nk;
            if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) sp[lane][c] = -FLT_MAX;
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint4 qr = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
                float s0 = 0.0f;
                s0 = strata_dot2_f32_f16(qr.x, raw.x, s0);
                s0 = strata_dot2_f32_f16(qr.y, raw.y, s0);
                s0 = strata_dot2_f32_f16(qr.z, raw.z, s0);
                s0 = strata_dot2_f32_f16(qr.w, raw.w, s0);
                part[h] = s0;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = attn906_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int head = attn906_reduce16_slot(lane);
                if (head < G) sp[head][c] = score * scale;
            }
        }
    }
    __syncthreads();

    // Pure-DPP Softmax + register-paired half2 sph_t[CHUNK/2][G] via 0xb1 DPP
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = attn906_dpp_max32(fmaxf(a, b), lane64);
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        const float l = attn906_dpp_sum32(ea + eb, lane64);
        const float ea_p = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, ea), 0xb1, 0xf, 0xf, false));
        const float eb_p = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, eb), 0xb1, 0xf, 0xf, false));
        if ((lane & 1) == 0) {
            const __half2 pa = __floats2half2_rn(ea * kProbScale, ea_p * kProbScale);
            const __half2 pb = __floats2half2_rn(eb * kProbScale, eb_p * kProbScale);
            sph_t[lane >> 1][h] = *reinterpret_cast<const uint32_t*>(&pa);
            sph_t[16 + (lane >> 1)][h] = *reinterpret_cast<const uint32_t*>(&pb);
        }
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();

    // Raw-uint16 packed v_dot2_f32_f16 V accumulation (4-way pipelined loads)
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    auto load_v16 = [&](int c) -> uint16_t {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        return r >= 0 ? __ldg(p.v_pool + r * HD + t) : 0u;
    };
    auto accum_pair = [&](int p_idx, uint16_t va, uint16_t vb) {
        const uint32_t vpair = (uint32_t) va | ((uint32_t) vb << 16);
        const uint4* pw = reinterpret_cast<const uint4*>(&sph_t[p_idx][0]);
#pragma unroll
        for (int i = 0; i < G / 4; ++i) {
            const uint4 p4 = pw[i];
            acc[4 * i + 0] = strata_dot2_f32_f16(p4.x, vpair, acc[4 * i + 0]);
            acc[4 * i + 1] = strata_dot2_f32_f16(p4.y, vpair, acc[4 * i + 1]);
            acc[4 * i + 2] = strata_dot2_f32_f16(p4.z, vpair, acc[4 * i + 2]);
            acc[4 * i + 3] = strata_dot2_f32_f16(p4.w, vpair, acc[4 * i + 3]);
        }
    };

    const int n_pairs = (n_here + 1) >> 1;
    uint16_t v0 = load_v16(0), v1 = load_v16(1), v2 = load_v16(2), v3 = load_v16(3);
    int pi = 0;
    for (; pi + 1 < n_pairs; pi += 2) {
        const uint16_t c0 = v0, c1 = v1, c2 = v2, c3 = v3;
        const int next_c = (pi + 2) * 2;
        if (next_c < n_here) {
            v0 = load_v16(next_c + 0); v1 = load_v16(next_c + 1);
            v2 = load_v16(next_c + 2); v3 = load_v16(next_c + 3);
        }
        accum_pair(pi + 0, c0, c1);
        accum_pair(pi + 1, c2, c3);
    }
    if (pi < n_pairs) accum_pair(pi, v0, v1);

    const float inv = 1.0f / kProbScale;
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h] * inv;
}

__global__ void __launch_bounds__(THREADS, 4) gfx906_attn_f16_dot2_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    gfx906_attn_f16_dot2_body(q, p, ids, step, n_kv_heads, page_size, scale,
                              part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(THREADS, 4) gfx906_attn_f16_dot2_slots_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    gfx906_attn_f16_dot2_body(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                              part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Stage Q4-13 P2: Wave64 0-ULP fused attn_merge_v2 + output SiLU gate + Q8_1 quantization into `xq`.
// Works with BOTH STRATA_QSA_ATTN_F16_DOT2=1 and =0 (STRATA_BIT_EXACT=1) and all KV chunk kernels.
__device__ __forceinline__ float attn906_sload_f32(const float* p) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, *p)));
}

__device__ __forceinline__ float attn906_xor32_sum(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true));
    return v;
}

__device__ __forceinline__ float attn906_xor32_max(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, true)));
    return v;
}

template <int U, bool TAIL>
__device__ __forceinline__ void gfx906_merge_max_block(const float* __restrict__ pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u)
        mm[u] = (!TAIL || c0 + u < n_act) ? attn906_sload_f32(pm + (size_t) (c0 + u) * G) : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int U, bool TAIL>
__device__ __forceinline__ void gfx906_merge_sum_block(const float* __restrict__ pm, const float* __restrict__ pl,
                                                       const float* __restrict__ pa, int c0, int n_act, float M,
                                                       float& L, float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? attn906_sload_f32(pm + (size_t) (c0 + u) * G) : -FLT_MAX;
        ll[u] = in ? attn906_sload_f32(pl + (size_t) (c0 + u) * G) : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int U>
__global__ void __launch_bounds__(HD, 4) gfx906_attn_merge_v2_gated_q8_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_chunks, const int32_t* __restrict__ steps, const float* __restrict__ q_full, AttnQ81Block* __restrict__ xq,
    long long scratch_stride = 0) {
    const int q_idx = (int) blockIdx.y;
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    part_acc += (size_t) q_idx * (size_t) scratch_stride;
    part_m += (size_t) q_idx * (size_t) scratch_stride;
    part_l += (size_t) q_idx * (size_t) scratch_stride;
    const int width = __builtin_amdgcn_readfirstlane(__ldg(steps + (size_t) q_idx * kStepCount + kStepWidth));
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int kvh = h / G, hl = h % G;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) gfx906_merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) gfx906_merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) gfx906_merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) gfx906_merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float val = L > 0.0f ? acc / L : 0.0f;
    const size_t head_global = (size_t) q_idx * (size_t) gridDim.x + (size_t) h;
    const float raw = q_full[head_global * (2 * HD) + HD + d];
    // Matches native_qsa.cu::gate on HIP (no --use_fast_math: expf + IEEE div + rounded mul).
    const float sig = 1.0f / (1.0f + expf(-raw));
    const float gated = __fmul_rn(val, sig);
    // Matches native_mmvq.cu::native_quantize_q8_1_kernel (0-ULP XOR-tree max & sum, q8_1_finite).
    const float amax = attn906_xor32_max(fabsf(gated));
    const float sum = attn906_xor32_sum(gated);
    const float sc = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qv = q8_1_quant(gated, sc, amax);
    AttnQ81Block* const dst = xq + head_global * (HD / 32) + (d >> 5);
    const int lane32 = d & 31;
    dst->qs[lane32] = qv;
    if (lane32 == 0) dst->ds = q8_1_ds(sc, sum);
}
