// engine/src/kernels/cuda/gfx906_dflash2.cuh
// Stage Q4-9 / Q4-15: MI50 (gfx906) DFlash2 64-Row SoA Q4_0 GEMM (NW=8/4 + B=4 batched s_load),
// Fused NW=8/4 Dual-Gate+Up+SwiGLU+Quant, 5-Layer Batched Ctx K+V GEMM + Multi-Layer FP16 KV Ring, and FP16 Attention.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `dflash2.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

typedef int32_t df2_soa64_i32x8 __attribute__((ext_vector_type(8), aligned(4)));
typedef uint32_t df2_soa64_u32x4 __attribute__((ext_vector_type(4), aligned(16)));

constexpr size_t kDf2Q4Soa64TileBytes = 1152;

inline bool df2_q4_soa64_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_DF2_Q4_SOA64");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline int df2_q4_soa64_ks_override() {
    static const int ks = [] {
        const char* v = std::getenv("STRATA_DF2_Q4_SOA64_KS");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    return ks;
}

inline int df2_q4_soa64_min_out() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_DF2_Q4_SOA64_MIN_OUT");
        return (v && v[0]) ? std::atoi(v) : 64;
    }();
    return m;
}

inline bool df2_gu_swiglu_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_DF2_GU_SWIGLU");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool df2_ctx_fuse_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_DF2_CTX_FUSE");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline int df2_ctx_ks_override() {
    static const int ks = [] {
        const char* v = std::getenv("STRATA_DF2_CTX_KS");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    return ks;
}

__global__ void df2_q4_soa64_tile_kernel(
    const uint8_t* __restrict__ blocks, uint8_t* __restrict__ out, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in >> 5;
    const int64_t row = b / nb;
    const int kb = (int) (b % nb);
    const int64_t tg = row >> 6;
    const int r = (int) (row & 63);
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);

    uint32_t w[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t v = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + g * 8 + p];
                const uint8_t b_hi = src[2 + g * 8 + 4 + p];
                const uint32_t q_lo = (half == 0) ? (b_lo & 15u) : (b_lo >> 4);
                const uint32_t q_hi = (half == 0) ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            w[half * 2 + g] = v;
        }
    }

    uint8_t* tile = out + ((size_t) tg * (size_t) nb + (size_t) kb) * kDf2Q4Soa64TileBytes;
    reinterpret_cast<__half*>(tile)[r] = __ushort_as_half(dh);
    reinterpret_cast<uint4*>(tile + 128)[r] = make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ df2_soa64_u32x4 df2_nt_load_u32x4(const df2_soa64_u32x4* p) {
    return __builtin_nontemporal_load(p);
}

struct Df2Soa64Scratch {
    float* part = nullptr;
    uint32_t* done = nullptr;
    size_t part_floats = 0;
    uint32_t max_tiles = 0;
    int dev = -1;
};

struct Df2Soa64ScratchTable {
    static constexpr int kMaxStreams = 4;
    static constexpr size_t kDefaultFloats = 262144u;   // 1.0 MiB/stream
    static constexpr uint32_t kDefaultTiles = 256u;
    cudaStream_t streams[kMaxStreams] = {};
    bool bound[kMaxStreams] = {};
    Df2Soa64Scratch slots[kMaxStreams] = {};
    int alloc_count = 0;

    void prealloc_for_device(int want_slots = 2) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        int have = 0;
        for (int i = 0; i < alloc_count; ++i)
            if (slots[i].dev == dev) ++have;
        while (have < want_slots && alloc_count < kMaxStreams) {
            Df2Soa64Scratch s;
            s.dev = dev;
            if (cudaMalloc((void**) &s.part, kDefaultFloats * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); break; }
            if (cudaMalloc((void**) &s.done, kDefaultTiles * sizeof(uint32_t)) != cudaSuccess) { (void) cudaFree(s.part); (void) cudaGetLastError(); break; }
            if (cudaMemset(s.done, 0, kDefaultTiles * sizeof(uint32_t)) != cudaSuccess) { (void) cudaFree(s.part); (void) cudaFree(s.done); (void) cudaGetLastError(); break; }
            s.part_floats = kDefaultFloats;
            s.max_tiles = kDefaultTiles;
            slots[alloc_count] = s;
            bound[alloc_count] = false;
            streams[alloc_count] = nullptr;
            ++alloc_count;
            ++have;
        }
    }

    Df2Soa64Scratch* get(cudaStream_t st, int need_tiles, int ks, int nc) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        const size_t want_floats = (size_t) need_tiles * (size_t) ks * (size_t) nc * 64u;
        const uint32_t want_tiles = (uint32_t) need_tiles;
        for (int i = 0; i < alloc_count; ++i) {
            if (bound[i] && streams[i] == st && slots[i].dev == dev)
                return (slots[i].part_floats >= want_floats && slots[i].max_tiles >= want_tiles) ? &slots[i] : nullptr;
        }
        for (int i = 0; i < alloc_count; ++i) {
            if (!bound[i] && slots[i].dev == dev &&
                slots[i].part_floats >= want_floats && slots[i].max_tiles >= want_tiles) {
                bound[i] = true;
                streams[i] = st;
                return &slots[i];
            }
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
        if (alloc_count >= kMaxStreams) return nullptr;
        const size_t alloc_floats = (want_floats > kDefaultFloats) ? want_floats : kDefaultFloats;
        const uint32_t alloc_tiles = (want_tiles > kDefaultTiles) ? want_tiles : kDefaultTiles;
        Df2Soa64Scratch s;
        s.dev = dev;
        if (cudaMalloc((void**) &s.part, alloc_floats * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        if (cudaMalloc((void**) &s.done, alloc_tiles * sizeof(uint32_t)) != cudaSuccess) { (void) cudaFree(s.part); (void) cudaGetLastError(); return nullptr; }
        if (cudaMemset(s.done, 0, alloc_tiles * sizeof(uint32_t)) != cudaSuccess) { (void) cudaFree(s.part); (void) cudaFree(s.done); (void) cudaGetLastError(); return nullptr; }
        s.part_floats = alloc_floats;
        s.max_tiles = alloc_tiles;
        const int idx = alloc_count++;
        slots[idx] = s;
        bound[idx] = true;
        streams[idx] = st;
        return &slots[idx];
    }
};

inline Df2Soa64ScratchTable& df2_soa64_scratch_table() {
    static Df2Soa64ScratchTable tbl;
    return tbl;
}

inline Df2Soa64Scratch* df2_soa64_scratch(cudaStream_t st, int need_tiles, int ks, int nc) {
    return df2_soa64_scratch_table().get(st, need_tiles, ks, nc);
}

template <int NC>
__device__ __forceinline__ void df2_soa64_eval_blk(
    const df2_soa64_u32x4 qw, const float dw,
    const df2_soa64_i32x8* __restrict__ xq8, const float* __restrict__ xd,
    const int nb, const int kb, const int ncols, float (&acc)[NC]) {
    const int w0 = df2_q4_to_s8(qw[0]);
    const int w1 = df2_q4_to_s8(qw[0] >> 4);
    const int w2 = df2_q4_to_s8(qw[1]);
    const int w3 = df2_q4_to_s8(qw[1] >> 4);
    const int w4 = df2_q4_to_s8(qw[2]);
    const int w5 = df2_q4_to_s8(qw[2] >> 4);
    const int w6 = df2_q4_to_s8(qw[3]);
    const int w7 = df2_q4_to_s8(qw[3] >> 4);

#pragma unroll
    for (int c0 = 0; c0 < NC; c0 += 4) {
        constexpr int B = 4;
        df2_soa64_i32x8 xv[B];
        float xs[B];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (c0 + j < NC) {
                const int c = c0 + j;
                const int cn = (NC <= 8) ? c : ((c < ncols) ? c : (ncols - 1));
                xv[j] = xq8[(size_t) cn * (size_t) nb + kb];
                xs[j] = xd[(size_t) cn * (size_t) nb + kb];
            }
        }
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (c0 + j < NC) {
                int isum = STRATA_DP4A(w0, xv[j][0], 0);
                isum = STRATA_DP4A(w1, xv[j][1], isum);
                isum = STRATA_DP4A(w2, xv[j][2], isum);
                isum = STRATA_DP4A(w3, xv[j][3], isum);
                isum = STRATA_DP4A(w4, xv[j][4], isum);
                isum = STRATA_DP4A(w5, xv[j][5], isum);
                isum = STRATA_DP4A(w6, xv[j][6], isum);
                isum = STRATA_DP4A(w7, xv[j][7], isum);
                acc[c0 + j] = fmaf(dw * xs[j], (float) isum, acc[c0 + j]);
            }
        }
    }
}

// Multi-wave (NW=8 for NC<=8, NW=4 for NC=16) + Parallel-Column LDS & Split-K Finish Q4_0 SoA64 GEMM.
template <int NC, int NW, int KS>
__launch_bounds__(64 * NW, (NW == 8) ? 2 : 3)
__global__ void gfx906_df2_q4_soa64_kernel(
    Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int n_in, int ncols, float* __restrict__ part, uint32_t* __restrict__ done) {
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int tg_g = int(blockIdx.x);
    const int ks_id = (KS > 1) ? int(blockIdx.y) : 0;
    const int row_g = tg_g << 6;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int tg_local = (row_g - sg.row0) >> 6;
    const int row = (row_g - sg.row0) + l;
    const int nb = n_in >> 5;

    const int kb0 = (KS == 1) ? 0 : (ks_id * nb) / KS;
    const int kb1 = (KS == 1) ? nb : ((ks_id + 1) * nb) / KS;

    const uint8_t* tile_base = reinterpret_cast<const uint8_t*>(sg.q)
                             + ((size_t) tg_local * (size_t) nb) * kDf2Q4Soa64TileBytes;
    const df2_soa64_i32x8* xq8 = reinterpret_cast<const df2_soa64_i32x8*>(xq);

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const int kb_first = kb0 + w_id;
    if (kb_first < kb1) {
        const uint8_t* tp = tile_base + (size_t) kb_first * kDf2Q4Soa64TileBytes;
        df2_soa64_u32x4 qw = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(tp + 128) + l);
        __half dh = reinterpret_cast<const __half*>(tp)[l];

        for (int kb = kb_first; kb < kb1; kb += NW) {
            df2_soa64_u32x4 qw_nxt = {};
            __half dh_nxt = __ushort_as_half(0);
            const int kb_nxt = kb + NW;
            if (kb_nxt < kb1) {
                const uint8_t* tp_nxt = tile_base + (size_t) kb_nxt * kDf2Q4Soa64TileBytes;
                qw_nxt = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(tp_nxt + 128) + l);
                dh_nxt = reinterpret_cast<const __half*>(tp_nxt)[l];
            }
            df2_soa64_eval_blk<NC>(qw, __half2float(dh), xq8, xd, nb, kb, ncols, acc);
            qw = qw_nxt;
            dh = dh_nxt;
        }
    }

    __shared__ float s_red[NW][NC][64];
    __shared__ uint32_t s_is_last;
#pragma unroll
    for (int c = 0; c < NC; ++c) s_red[w_id][c][l] = acc[c];
    __syncthreads();

    if constexpr (KS == 1) {
        for (int c = w_id; c < NC; c += NW) {
            if (c < ncols) {
                float sum = s_red[0][c][l];
#pragma unroll
                for (int w = 1; w < NW; ++w) sum += s_red[w][c][l];
                sg.y[(size_t) c * (size_t) sg.n_out + (size_t) row] = sum;
            }
        }
    } else {
        float* my_slot = part + (((size_t) tg_g * (size_t) KS + (size_t) ks_id) * (size_t) NC) * 64u;
        constexpr int C_PER_W = (NC + NW - 1) / NW;
        float my_sum[C_PER_W];
#pragma unroll
        for (int ci = 0; ci < C_PER_W; ++ci) {
            const int c = w_id + ci * NW;
            if (c < NC) {
                float sum = s_red[0][c][l];
#pragma unroll
                for (int w = 1; w < NW; ++w) sum += s_red[w][c][l];
                my_sum[ci] = sum;
                my_slot[(size_t) c * 64u + l] = sum;
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&done[tg_g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (prev == (uint32_t) (KS - 1)) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;

        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const float* base_p = part + ((size_t) tg_g * (size_t) KS * (size_t) NC) * 64u;
#pragma unroll
        for (int ci = 0; ci < C_PER_W; ++ci) {
            const int c = w_id + ci * NW;
            if (c < NC && c < ncols) {
                float sum = my_sum[ci];
#pragma unroll
                for (int k = 0; k < KS; ++k) {
                    if (k != ks_id) {
                        const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(
                            base_p + ((size_t) k * (size_t) NC + (size_t) c) * 64u + l);
                        sum += __uint_as_float(__hip_atomic_load(p_u32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                    }
                }
                sg.y[(size_t) c * (size_t) sg.n_out + (size_t) row] = sum;
            }
        }
        __syncthreads();
        if (tid == 0) __hip_atomic_store(&done[tg_g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int KS>
inline void launch_df2_q4_soa64_ks(
    const Df2Segs& segs, const int8_t* xqp, const float* xd, int n_in, int ncols,
    int n_tiles, cudaStream_t st) {
    const int nc_tpl = (ncols <= 8) ? ncols : 16;
    float* part = nullptr;
    uint32_t* done = nullptr;
    if constexpr (KS > 1) {
        Df2Soa64Scratch* sc = df2_soa64_scratch(st, n_tiles, KS, nc_tpl);
        if (!sc) {
            launch_df2_q4_soa64_ks<1>(segs, xqp, xd, n_in, ncols, n_tiles, st);
            return;
        }
        part = sc->part;
        done = sc->done;
    }
    const dim3 grid((unsigned) n_tiles, (unsigned) KS);
    if (ncols <= 8) {
        constexpr unsigned blk = 64 * 8;
        switch (ncols) {
            case 1: gfx906_df2_q4_soa64_kernel<1, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 2: gfx906_df2_q4_soa64_kernel<2, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 3: gfx906_df2_q4_soa64_kernel<3, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 4: gfx906_df2_q4_soa64_kernel<4, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 5: gfx906_df2_q4_soa64_kernel<5, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 6: gfx906_df2_q4_soa64_kernel<6, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            case 7: gfx906_df2_q4_soa64_kernel<7, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
            default: gfx906_df2_q4_soa64_kernel<8, 8, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done); break;
        }
    } else {
        constexpr unsigned blk = 64 * 4;
        gfx906_df2_q4_soa64_kernel<16, 4, KS><<<grid, blk, 0, st>>>(segs, xqp, xd, n_in, ncols, part, done);
    }
    check("df2_q4_soa64");
}

inline bool df2_q4_soa64_mat_eligible(int n_out, int n_in) {
    return (n_out >= df2_q4_soa64_min_out()) && ((n_out & 63) == 0) && ((n_in % 512) == 0);
}

inline bool df2_q4_soa64_try_launch(
    const Df2Mat* mats, int n, const int8_t* xqp, const float* xd, int n_in, int ncols, cudaStream_t st) {
    if (!df2_q4_soa64_on() || g_gemm_variant != 0 || !mats[0].q4) return false;
    bool any_soa = false, all_soa = true;
    int total_rows = 0;
    for (int i = 0; i < n; ++i) {
        const bool e = df2_q4_soa64_mat_eligible(mats[i].n_out, n_in);
        any_soa = any_soa || e;
        all_soa = all_soa && e;
        total_rows += mats[i].n_out;
    }
    if (!any_soa) return false;
    if (!all_soa) {
        for (int i = 0; i < n; ++i) df2_gemm(&mats[i], 1, xqp, xd, n_in, ncols, (void*) st);
        return true;
    }
    if (ncols > 16) {
        const int nb = n_in >> 5;
        for (int c0 = 0; c0 < ncols; c0 += 16) {
            const int nc = (ncols - c0 < 16) ? (ncols - c0) : 16;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_q4_soa64_try_launch(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, st);
        }
        return true;
    }

    Df2Segs segs;
    int off = 0;
    for (int i = 0; i < n; ++i) {
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, nullptr, mats[i].y, mats[i].n_out, off};
        off += mats[i].n_out;
    }
    segs.n = n;

    const int n_tiles = total_rows >> 6;
    const int nb = n_in >> 5;
    const int nw = (ncols <= 8) ? 8 : 4;
    int ks = df2_q4_soa64_ks_override();
    if (ks <= 0) {
        if (n_tiles >= 96) ks = 1;
        else if (n_tiles >= 32) ks = (nb >= 160 && ncols <= 8) ? 8 : 4;
        else if (n_tiles >= 8) ks = 4;
        else ks = 8;
    }
    if (n_tiles > 64) ks = 1;
    while (ks > 1 && nb < ks * nw) ks >>= 1;

    if (ks >= 8) launch_df2_q4_soa64_ks<8>(segs, xqp, xd, n_in, ncols, n_tiles, st);
    else if (ks >= 4) launch_df2_q4_soa64_ks<4>(segs, xqp, xd, n_in, ncols, n_tiles, st);
    else if (ks >= 2) launch_df2_q4_soa64_ks<2>(segs, xqp, xd, n_in, ncols, n_tiles, st);
    else launch_df2_q4_soa64_ks<1>(segs, xqp, xd, n_in, ncols, n_tiles, st);
    return true;
}

// =============================================================================
// Stage Q4-15: Fused NW=8 (512T) / NW=4 (256T) Dual-Gate+Up + SwiGLU + Planar-Int8 Quant
//   - All NW waves evaluate BOTH Gate and Up for each kb, sharing B=4 batched x loads (2x less K$ traffic!).
//   - Reuses 16 KB LDS (s_red[NW][NC][64]) across two sequential reductions (Gate -> reg gv, Up -> reg uv)
//     so occupancy stays 16 waves/CU (NW=8) / 12 waves/CU (NW=4), 0 B spill, 0 gate/up global round-trips!
//   - out_xq / out_xd MUST NOT alias input xq / xd (caller reuses unused gate_/up_ buffers -> +0 B VRAM).
// =============================================================================
template <int NC, bool EXACT>
__device__ __forceinline__ void df2_soa64_eval_blk_dual(
    const df2_soa64_u32x4 qwg, const float dwg,
    const df2_soa64_u32x4 qwu, const float dwu,
    const df2_soa64_i32x8* __restrict__ xq8, const float* __restrict__ xd,
    const int nb, const int kb, const int ncols,
    float (&acc_g)[NC], float (&acc_u)[NC]) {
    const int wg0 = df2_q4_to_s8(qwg[0]);
    const int wg1 = df2_q4_to_s8(qwg[0] >> 4);
    const int wg2 = df2_q4_to_s8(qwg[1]);
    const int wg3 = df2_q4_to_s8(qwg[1] >> 4);
    const int wg4 = df2_q4_to_s8(qwg[2]);
    const int wg5 = df2_q4_to_s8(qwg[2] >> 4);
    const int wg6 = df2_q4_to_s8(qwg[3]);
    const int wg7 = df2_q4_to_s8(qwg[3] >> 4);

    const int wu0 = df2_q4_to_s8(qwu[0]);
    const int wu1 = df2_q4_to_s8(qwu[0] >> 4);
    const int wu2 = df2_q4_to_s8(qwu[1]);
    const int wu3 = df2_q4_to_s8(qwu[1] >> 4);
    const int wu4 = df2_q4_to_s8(qwu[2]);
    const int wu5 = df2_q4_to_s8(qwu[2] >> 4);
    const int wu6 = df2_q4_to_s8(qwu[3]);
    const int wu7 = df2_q4_to_s8(qwu[3] >> 4);

#pragma unroll
    for (int c0 = 0; c0 < NC; c0 += 4) {
        if (c0 > 0) __builtin_amdgcn_sched_barrier(0);
        constexpr int B = 4;
        df2_soa64_i32x8 xv[B];
        float xs[B];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (c0 + j < NC) {
                const int c = c0 + j;
                const int cn = EXACT ? c : ((c < ncols) ? c : 0);
                xv[j] = xq8[(size_t) cn * (size_t) nb + kb];
                xs[j] = xd[(size_t) cn * (size_t) nb + kb];
            }
        }
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (c0 + j < NC) {
                int isum = STRATA_DP4A(wg0, xv[j][0], 0);
                isum = STRATA_DP4A(wg1, xv[j][1], isum);
                isum = STRATA_DP4A(wg2, xv[j][2], isum);
                isum = STRATA_DP4A(wg3, xv[j][3], isum);
                isum = STRATA_DP4A(wg4, xv[j][4], isum);
                isum = STRATA_DP4A(wg5, xv[j][5], isum);
                isum = STRATA_DP4A(wg6, xv[j][6], isum);
                isum = STRATA_DP4A(wg7, xv[j][7], isum);
                acc_g[c0 + j] = fmaf(dwg * xs[j], (float) isum, acc_g[c0 + j]);
            }
        }
#pragma unroll
        for (int j = 0; j < B; ++j) {
            if (c0 + j < NC) {
                int isum = STRATA_DP4A(wu0, xv[j][0], 0);
                isum = STRATA_DP4A(wu1, xv[j][1], isum);
                isum = STRATA_DP4A(wu2, xv[j][2], isum);
                isum = STRATA_DP4A(wu3, xv[j][3], isum);
                isum = STRATA_DP4A(wu4, xv[j][4], isum);
                isum = STRATA_DP4A(wu5, xv[j][5], isum);
                isum = STRATA_DP4A(wu6, xv[j][6], isum);
                isum = STRATA_DP4A(wu7, xv[j][7], isum);
                acc_u[c0 + j] = fmaf(dwu * xs[j], (float) isum, acc_u[c0 + j]);
            }
        }
    }
}

template <int NC, int NW, bool EXACT>
__launch_bounds__(64 * NW, (NW == 8) ? 2 : 3)
__global__ void gfx906_df2_q4_soa64_gu_swiglu_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int8_t* __restrict__ out_xq, float* __restrict__ out_xd,
    int n_in, int n_out, int ncols) {
    __shared__ float s_red[NW][NC][64];

    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int rt = int(blockIdx.x);
    const int nb = n_in >> 5;

    const size_t tile_off = ((size_t) rt * (size_t) nb) * kDf2Q4Soa64TileBytes;
    const uint8_t* gate_base = w_gate + tile_off;
    const uint8_t* up_base = w_up + tile_off;
    const df2_soa64_i32x8* xq8 = reinterpret_cast<const df2_soa64_i32x8*>(xq);

    float acc_g[NC], acc_u[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

    if (w_id < nb) {
        const size_t off0 = (size_t) w_id * kDf2Q4Soa64TileBytes;
        df2_soa64_u32x4 qwg = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(gate_base + off0 + 128) + l);
        __half dhg = reinterpret_cast<const __half*>(gate_base + off0)[l];
        df2_soa64_u32x4 qwu = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(up_base + off0 + 128) + l);
        __half dhu = reinterpret_cast<const __half*>(up_base + off0)[l];

        for (int kb = w_id; kb < nb; kb += NW) {
            df2_soa64_u32x4 qwg_nxt = {}, qwu_nxt = {};
            __half dhg_nxt = __ushort_as_half(0), dhu_nxt = __ushort_as_half(0);
            const int kb_nxt = kb + NW;
            if (kb_nxt < nb) {
                const size_t off_n = (size_t) kb_nxt * kDf2Q4Soa64TileBytes;
                qwg_nxt = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(gate_base + off_n + 128) + l);
                dhg_nxt = reinterpret_cast<const __half*>(gate_base + off_n)[l];
                qwu_nxt = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(up_base + off_n + 128) + l);
                dhu_nxt = reinterpret_cast<const __half*>(up_base + off_n)[l];
            }
            df2_soa64_eval_blk_dual<NC, EXACT>(
                qwg, __half2float(dhg), qwu, __half2float(dhu),
                xq8, xd, nb, kb, ncols, acc_g, acc_u);
            qwg = qwg_nxt; dhg = dhg_nxt;
            qwu = qwu_nxt; dhu = dhu_nxt;
        }
    }

    constexpr int C_PER_W = (NC + NW - 1) / NW;
    float gv[C_PER_W] = {};
#pragma unroll
    for (int c = 0; c < NC; ++c) s_red[w_id][c][l] = acc_g[c];
    __syncthreads();
#pragma unroll
    for (int ci = 0; ci < C_PER_W; ++ci) {
        const int c = w_id + ci * NW;
        if (c < NC && (EXACT || c < ncols)) {
            float s = s_red[0][c][l];
#pragma unroll
            for (int w = 1; w < NW; ++w) s += s_red[w][c][l];
            gv[ci] = s;
        }
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < NC; ++c) s_red[w_id][c][l] = acc_u[c];
    __syncthreads();

    const int blk = (rt << 1) + (l >> 5);
#pragma unroll
    for (int ci = 0; ci < C_PER_W; ++ci) {
        const int c = w_id + ci * NW;
        if (c < NC && (EXACT || c < ncols)) {
            float uv = s_red[0][c][l];
#pragma unroll
            for (int w = 1; w < NW; ++w) uv += s_red[w][c][l];
            const float val = (gv[ci] / (1.0f + __expf(-gv[ci]))) * uv;
            quant_block(val, blk, c, n_out, out_xq, out_xd);
        }
    }
}

inline bool df2_gu_swiglu_q4_try_launch(
    const void* w_gate, const void* w_up, const int8_t* xqp, const float* xd,
    int8_t* out_xq, float* out_xd, int n_in, int n_out, int ncols, cudaStream_t st) {
    if (!df2_q4_soa64_on() || !df2_gu_swiglu_on() || g_gemm_variant != 0) return false;
    if (!df2_q4_soa64_mat_eligible(n_out, n_in) || ncols < 1 || ncols > 16) return false;
    const auto* wg = static_cast<const uint8_t*>(w_gate);
    const auto* wu = static_cast<const uint8_t*>(w_up);
    const unsigned n_tiles = unsigned(n_out >> 6);
    if (ncols <= 4) {
        gfx906_df2_q4_soa64_gu_swiglu_kernel<4, 8, false><<<n_tiles, 512, 0, st>>>(wg, wu, xqp, xd, out_xq, out_xd, n_in, n_out, ncols);
    } else if (ncols == 8) {
        gfx906_df2_q4_soa64_gu_swiglu_kernel<8, 8, true><<<n_tiles, 512, 0, st>>>(wg, wu, xqp, xd, out_xq, out_xd, n_in, n_out, ncols);
    } else if (ncols < 8) {
        gfx906_df2_q4_soa64_gu_swiglu_kernel<8, 8, false><<<n_tiles, 512, 0, st>>>(wg, wu, xqp, xd, out_xq, out_xd, n_in, n_out, ncols);
    } else {
        gfx906_df2_q4_soa64_gu_swiglu_kernel<16, 4, false><<<n_tiles, 256, 0, st>>>(wg, wu, xqp, xd, out_xq, out_xd, n_in, n_out, ncols);
    }
    check("df2_gu_swiglu_q4_soa64");
    return true;
}

// =============================================================================
// Stage Q4-15: Batched Multi-Layer Context K+V Q4_0 SoA64 GEMM (NW=8) + Multi-Layer FP16 KV Ring
//   - Collapses L*(gemm(kp,vp) + kv_ring_f16) = 10 tiny launches (15 for P=2) -> 2 (3 for P=2) launches!
// =============================================================================
template <int NC, int KS>
__launch_bounds__(512, 2)
__global__ void gfx906_df2_ctx_kv_q4_soa64_kernel(
    Df2CtxKvMats mats, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y_all, int n_in, int ncols, float* __restrict__ part, uint32_t* __restrict__ done) {
    constexpr int NW = 8;
    const int tid = int(threadIdx.x);
    const int l = tid & 63;
    const int w_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int tg_g = int(blockIdx.x);
    const int ks_id = (KS > 1) ? int(blockIdx.y) : 0;
    const int tpm = mats.n_kv_out >> 6;
    const int m_idx = tg_g / tpm;
    const int tg_local = tg_g - m_idx * tpm;
    const int layer = m_idx >> 1;
    const int is_v = m_idx & 1;
    const int row = (tg_local << 6) + l;
    const int nb = n_in >> 5;

    const int kb0 = (KS == 1) ? 0 : (ks_id * nb) / KS;
    const int kb1 = (KS == 1) ? nb : ((ks_id + 1) * nb) / KS;

    const uint8_t* w_mat = static_cast<const uint8_t*>(is_v ? mats.vp[layer] : mats.kp[layer]);
    const uint8_t* tile_base = w_mat + ((size_t) tg_local * (size_t) nb) * kDf2Q4Soa64TileBytes;
    const df2_soa64_i32x8* xq8 = reinterpret_cast<const df2_soa64_i32x8*>(xq);

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const int kb_first = kb0 + w_id;
    if (kb_first < kb1) {
        const uint8_t* tp = tile_base + (size_t) kb_first * kDf2Q4Soa64TileBytes;
        df2_soa64_u32x4 qw = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(tp + 128) + l);
        __half dh = reinterpret_cast<const __half*>(tp)[l];

        for (int kb = kb_first; kb < kb1; kb += NW) {
            df2_soa64_u32x4 qw_nxt = {};
            __half dh_nxt = __ushort_as_half(0);
            const int kb_nxt = kb + NW;
            if (kb_nxt < kb1) {
                const uint8_t* tp_nxt = tile_base + (size_t) kb_nxt * kDf2Q4Soa64TileBytes;
                qw_nxt = df2_nt_load_u32x4(reinterpret_cast<const df2_soa64_u32x4*>(tp_nxt + 128) + l);
                dh_nxt = reinterpret_cast<const __half*>(tp_nxt)[l];
            }
            df2_soa64_eval_blk<NC>(qw, __half2float(dh), xq8, xd, nb, kb, ncols, acc);
            qw = qw_nxt;
            dh = dh_nxt;
        }
    }

    __shared__ float s_red[NW][NC][64];
    __shared__ uint32_t s_is_last;
#pragma unroll
    for (int c = 0; c < NC; ++c) s_red[w_id][c][l] = acc[c];
    __syncthreads();

    float* y_mat = y_all + (size_t) m_idx * (size_t) ncols * (size_t) mats.n_kv_out;
    if constexpr (KS == 1) {
        if (w_id < NC) {
            float sum = s_red[0][w_id][l];
#pragma unroll
            for (int w = 1; w < NW; ++w) sum += s_red[w][w_id][l];
            y_mat[(size_t) w_id * (size_t) mats.n_kv_out + (size_t) row] = sum;
        }
    } else {
        float* my_slot = part + (((size_t) tg_g * (size_t) KS + (size_t) ks_id) * (size_t) NC) * 64u;
        float my_sum = 0.0f;
        if (w_id < NC) {
            my_sum = s_red[0][w_id][l];
#pragma unroll
            for (int w = 1; w < NW; ++w) my_sum += s_red[w][w_id][l];
            my_slot[(size_t) w_id * 64u + l] = my_sum;
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&done[tg_g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (prev == (uint32_t) (KS - 1)) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;

        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (w_id < NC) {
            const float* base_p = part + ((size_t) tg_g * (size_t) KS * (size_t) NC) * 64u;
            float sum = my_sum;
#pragma unroll
            for (int k = 0; k < KS; ++k) {
                if (k != ks_id) {
                    const uint32_t* p_u32 = reinterpret_cast<const uint32_t*>(
                        base_p + ((size_t) k * (size_t) NC + (size_t) w_id) * 64u + l);
                    sum += __uint_as_float(__hip_atomic_load(p_u32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                }
            }
            y_mat[(size_t) w_id * (size_t) mats.n_kv_out + (size_t) row] = sum;
        }
        __syncthreads();
        if (tid == 0) __hip_atomic_store(&done[tg_g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <int KS>
inline void launch_df2_ctx_kv_ks(
    const Df2CtxKvMats& mats, const int8_t* xqp, const float* xd, float* y_all,
    int n_in, int ncols, int n_tiles, cudaStream_t st) {
    float* part = nullptr;
    uint32_t* done = nullptr;
    if constexpr (KS > 1) {
        Df2Soa64Scratch* sc = df2_soa64_scratch(st, n_tiles, KS, ncols);
        if (!sc) {
            launch_df2_ctx_kv_ks<1>(mats, xqp, xd, y_all, n_in, ncols, n_tiles, st);
            return;
        }
        part = sc->part;
        done = sc->done;
    }
    const dim3 grid((unsigned) n_tiles, (unsigned) KS);
    switch (ncols) {
        case 1: gfx906_df2_ctx_kv_q4_soa64_kernel<1, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 2: gfx906_df2_ctx_kv_q4_soa64_kernel<2, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 3: gfx906_df2_ctx_kv_q4_soa64_kernel<3, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 4: gfx906_df2_ctx_kv_q4_soa64_kernel<4, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 5: gfx906_df2_ctx_kv_q4_soa64_kernel<5, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 6: gfx906_df2_ctx_kv_q4_soa64_kernel<6, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        case 7: gfx906_df2_ctx_kv_q4_soa64_kernel<7, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
        default: gfx906_df2_ctx_kv_q4_soa64_kernel<8, KS><<<grid, 512, 0, st>>>(mats, xqp, xd, y_all, n_in, ncols, part, done); break;
    }
    check("df2_ctx_kv_q4_soa64");
}

inline bool df2_ctx_kv_q4_try_launch(
    const Df2CtxKvMats& mats, const int8_t* xqp, const float* xd, float* y_all,
    int n_in, int ncols, cudaStream_t st) {
    if (!df2_q4_soa64_on() || !df2_ctx_fuse_on() || g_gemm_variant != 0) return false;
    if (mats.n_layers < 1 || mats.n_layers > Df2CtxKvMats::kMaxLayers || ncols < 1 || ncols > 8) return false;
    if (!df2_q4_soa64_mat_eligible(mats.n_kv_out, n_in)) return false;
    const int n_tiles = 2 * mats.n_layers * (mats.n_kv_out >> 6);
    const int nb = n_in >> 5;
    int ks = df2_ctx_ks_override();
    if (ks <= 0) ks = (n_tiles >= 64) ? 1 : 2;
    if (n_tiles > 64) ks = 1;
    while (ks > 1 && nb < ks * 8) ks >>= 1;
    if (ks >= 4) launch_df2_ctx_kv_ks<4>(mats, xqp, xd, y_all, n_in, ncols, n_tiles, st);
    else if (ks >= 2) launch_df2_ctx_kv_ks<2>(mats, xqp, xd, y_all, n_in, ncols, n_tiles, st);
    else launch_df2_ctx_kv_ks<1>(mats, xqp, xd, y_all, n_in, ncols, n_tiles, st);
    return true;
}

__global__ void __launch_bounds__(64, 6) gfx906_df2_kv_ring_f16_multi_kernel(
    Df2KvRingMulti rings, const float* __restrict__ kv_all, int kv_stride_rows, int row_off,
    const int32_t* __restrict__ pos, const float* __restrict__ table,
    int slots, int heads, float eps, int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int rr = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
    const size_t mat_stride = (size_t) kv_stride_rows * (size_t) heads * HD;
    const size_t row_base = ((size_t) (row_off + rr) * (size_t) heads + (size_t) h) * HD;
    const float* kin = kv_all + (size_t) (2 * l + 0) * mat_stride + row_base;
    const float* vin = kv_all + (size_t) (2 * l + 1) * mat_stride + row_base;
    const float* gk = rings.gk[l];
    const float x0 = kin[d];
    const float x1 = kin[d + 64];
    const float ss = df2_wave64_sum(fmaf(x0, x0, x1 * x1));
    const float inv = rsqrtf(ss / (float) HD + eps);
    const float v0 = x0 * inv * gk[d];
    const float v1 = x1 * inv * gk[d + 64];
    const float c = table[(rr * 2 + 0) * 64 + d], sn = table[(rr * 2 + 1) * 64 + d];
    const int slot = (int) (pos[rr] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD;
    _Float16* kring = static_cast<_Float16*>(rings.kring_f16[l]);
    _Float16* vring = static_cast<_Float16*>(rings.vring_f16[l]);
    kring[at + d]      = (_Float16) (v0 * c - v1 * sn);
    kring[at + d + 64] = (_Float16) (v1 * c + v0 * sn);
    vring[at + d]      = (_Float16) vin[d];
    vring[at + d + 64] = (_Float16) vin[d + 64];
    if (tag != nullptr && l == 0 && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[rr];
}

// =============================================================================
// Stage Q4-9 (OPT-3B): MI50 (gfx906) FP16 KV Ring & Chunk-Tunable Attention
// =============================================================================
// `attn_part_gfx906_kernel` already converts `kring`/`vring` from FP32 to FP16
// before staging in LDS, so storing `kring`/`vring` directly in FP16 is bit-exact
// (at CHUNK=128), halves ring VRAM (-10.5 MiB P=1 / -21.0 MiB P=2), halves ring
// HBM2 bandwidth with 128-bit `uint4` loads, eliminates 64 v_cvt_f16_f32/tile,
// uses 4x4 in-wave bpermute + 64-bit bank-free `ds_write_b64` for KV.Vt, and
// supports CHUNK=64 (33 chunks -> 2.2 blocks/CU vs 1.1 blocks/CU at CHUNK=128).

__global__ void __launch_bounds__(64, 6) gfx906_df2_kv_ring_f16_kernel(
    const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk,
    const int32_t* __restrict__ pos, const float* __restrict__ table,
    _Float16* __restrict__ kring, _Float16* __restrict__ vring,
    int slots, int heads, float eps, int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t in_base = ((size_t) r * heads + h) * HD;
    const float x0 = kin[in_base + d];
    const float x1 = kin[in_base + d + 64];
    const float ss = df2_wave64_sum(fmaf(x0, x0, x1 * x1));
    const float inv = rsqrtf(ss / (float) HD + eps);
    const float v0 = x0 * inv * gk[d];
    const float v1 = x1 * inv * gk[d + 64];
    const float c = table[(r * 2 + 0) * 64 + d], sn = table[(r * 2 + 1) * 64 + d];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD;
    kring[at + d]      = (_Float16) (v0 * c - v1 * sn);
    kring[at + d + 64] = (_Float16) (v1 * c + v0 * sn);
    vring[at + d]      = (_Float16) vin[in_base + d];
    vring[at + d + 64] = (_Float16) vin[in_base + d + 64];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

inline bool df2_attn_v2_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* v = std::getenv("STRATA_DF2_ATTN_V2");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

__device__ __forceinline__ float df2_wave64_max(float v) {
    v = fmaxf(v, df2_dpp_f32<0xb1>(v));
    v = fmaxf(v, df2_dpp_f32<0x4e>(v));
    v = fmaxf(v, df2_dpp_f32<0x124>(v));
    v = fmaxf(v, df2_dpp_f32<0x128>(v));
    const float r0 = df2_readlane_f32(v, 0);
    const float r1 = df2_readlane_f32(v, 16);
    const float r2 = df2_readlane_f32(v, 32);
    const float r3 = df2_readlane_f32(v, 48);
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

__device__ __forceinline__ uint32_t df2_pack_h2_lo(uint32_t a, uint32_t b) {
    return (a & 0xffffu) | (b << 16);
}

__device__ __forceinline__ uint32_t df2_pack_h2_hi(uint32_t a, uint32_t b) {
    return (a >> 16) | (b & 0xffff0000u);
}

template <bool RingF16, int CHUNK>
__device__ __forceinline__ void gfx906_df2_attn_part_impl(
    const float* __restrict__ q, const void* __restrict__ kring, const void* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window,
    int kv_heads, int groups_per_kv, float* __restrict__ part, int variant,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int n_blk, bool causal) {
    __shared__ __align__(16) _Float16 Qs[32 * HD];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * HD];
        _Float16 Vt[HD * 32];
    } KV;
    __shared__ __align__(16) union {
        float Sc[32 * 32];
        _Float16 Ps[32 * 32];
    } SP;
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + n_blk;
    const int k_begin = chunk * CHUNK;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, g = a & 3;
        float4 v = (row < n_blk)
            ? *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        const int d8 = (d4 >> 1) ^ ((a >> 1) & 7);
        *reinterpret_cast<uint2*>(&Qs[a * HD + d8 * 8 + (d4 & 1) * 4]) = df2_f4_to_h4(v);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 3, kg_s = tid & 7;      // QK^T: 2 queries x 4 keys per thread
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: 4 queries x 8 dims per thread
    const int k_end = min(k_begin + CHUNK, nkeys);

    // 128-bit (uint4 = 8 FP16s) coalesced fetch: t0 = tid >> 4 (0..7), d8 = tid & 15 (0..15), 4 iters per 32 keys.
    const int t0_8 = tid >> 4;
    const int d8_8 = tid & 15;
    const int sub_8 = t0_8 & 3;
    const size_t ring_head_off = (size_t) kvh * (size_t) ring_slots * HD + (size_t) d8_8 * 8u;
    const size_t blk_head_off = (size_t) kvh * HD + (size_t) d8_8 * 8u;
    const size_t blk_row_stride = (size_t) kv_heads * HD;
    auto fetch_h8 = [&](int k0, int slot0, uint4 (&reg)[4], const void* ring, const float* blk) {
        int slot = slot0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = t0_8 + u * 8, k = k0 + t;
            if (k < nctx) {
                if constexpr (RingF16) {
                    const _Float16* rp = reinterpret_cast<const _Float16*>(ring) + ring_head_off + (size_t) slot * HD;
                    reg[u] = *reinterpret_cast<const uint4*>(rp);
                } else {
                    const float* rp = reinterpret_cast<const float*>(ring) + ring_head_off + (size_t) slot * HD;
                    const uint2 h0 = df2_f4_to_h4(*reinterpret_cast<const float4*>(rp));
                    const uint2 h1 = df2_f4_to_h4(*reinterpret_cast<const float4*>(rp + 4));
                    reg[u] = make_uint4(h0.x, h0.y, h1.x, h1.y);
                }
            } else if (k < nkeys) {
                const float* bp = blk + (size_t) (k - nctx) * blk_row_stride + blk_head_off;
                const uint2 h0 = df2_f4_to_h4(*reinterpret_cast<const float4*>(bp));
                const uint2 h1 = df2_f4_to_h4(*reinterpret_cast<const float4*>(bp + 4));
                reg[u] = make_uint4(h0.x, h0.y, h1.x, h1.y);
            } else {
                reg[u] = make_uint4(0u, 0u, 0u, 0u);
            }
            slot += 8;
            if (slot >= ring_slots) slot -= ring_slots;
        }
    };

    // Stage Q4-15: Hoist % ring_slots out of loop (0 software mod in loop; keep kreg scoped out of PV so VGPR <= 128 -> 3 CTAs/CU).
    int slot_kv = (lo + k_begin + t0_8) % ring_slots;
    int slot_tag = (tid < 32) ? ((lo + k_begin + tid) % ring_slots) : 0;

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        uint4 kreg[4];
        fetch_h8(k0, slot_kv, kreg, kring, kblk);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = t0_8 + u * 8;
            const int d8s = d8_8 ^ (t >> 2);
            *reinterpret_cast<uint4*>(&KV.Ks[t * HD + d8s * 8]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[slot_tag] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        uint4 vreg[4];
        fetch_h8(k0, slot_kv, vreg, vring, vblk);
        slot_kv += 32;
        if (slot_kv >= ring_slots) slot_kv -= ring_slots;
        slot_tag += 32;
        if (slot_tag >= ring_slots) slot_tag -= ring_slots;
        __syncthreads();

        // S = Q * K^T: all 128 threads active, 2 queries x 4 keys, v_dot2_f32_f16
        {
            float acc[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
            if ((variant & 1) == 0 && (qg_s >> 1) < n_blk) {
                const int qsw = qg_s & 7;
#pragma unroll 1
                for (int d8 = 0; d8 < HD / 8; ++d8) {
                    const int qoff = (d8 ^ qsw) * 8;
                    const int koff = (d8 ^ kg_s) * 8;
                    const df2_u32x4 q0 = df2_lds_b128(&Qs[(qg_s * 2 + 0) * HD + qoff]);
                    const df2_u32x4 q1 = df2_lds_b128(&Qs[(qg_s * 2 + 1) * HD + qoff]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const df2_u32x4 kv = df2_lds_b128(&KV.Ks[(kg_s * 4 + j) * HD + koff]);
                        float a0 = df2_fdot2(q0[0], kv[0], acc[0][j]);
                        a0 = df2_fdot2(q0[1], kv[1], a0);
                        a0 = df2_fdot2(q0[2], kv[2], a0);
                        acc[0][j] = df2_fdot2(q0[3], kv[3], a0);
                        float a1 = df2_fdot2(q1[0], kv[0], acc[1][j]);
                        a1 = df2_fdot2(q1[1], kv[1], a1);
                        a1 = df2_fdot2(q1[2], kv[2], a1);
                        acc[1][j] = df2_fdot2(q1[3], kv[3], a1);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg_s * 2 + i, t = kg_s * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    SP.Sc[qi * 32 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();

        // Online softmax: read Sc into regs, compute FP16 probabilities in regs, then barrier before union overwrite
        const int qi_sm = tid >> 2, sub_sm = tid & 3;
        _Float16 ph[8];
        {
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = SP.Sc[qi_sm * 32 + sub_sm * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, tmax), 0xb1, 0xf, 0xf, false)));
            tmax = fmaxf(tmax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, tmax), 0x4e, 0xf, 0xf, false)));
            const float m_old = m_s[qi_sm];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            psum += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, psum), 0xb1, 0xf, 0xf, false));
            psum += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, psum), 0x4e, 0xf, 0xf, false));
            if (sub_sm == 0) { l_s[qi_sm] = l_s[qi_sm] * corr + psum; m_s[qi_sm] = mn; corr_s[qi_sm] = corr; }
        }
        __syncthreads();   // all reads of SP.Sc and KV.Ks complete

        // Write Ps and 4x4 in-wave transposed Vt[d][t] via 8 bank-free ds_write_b64 (instead of 32 scalar ds_write_b16),
        // while prefetching next K.
        *reinterpret_cast<uint4*>(&SP.Ps[qi_sm * 32 + sub_sm * 8]) = *reinterpret_cast<const uint4*>(ph);
        const int a1 = (d8_8 + ((sub_8 ^ 1) << 4)) << 2;
        const int a2 = (d8_8 + ((sub_8 ^ 2) << 4)) << 2;
        const int a3 = (d8_8 + ((sub_8 ^ 3) << 4)) << 2;
        const int d_base = d8_8 * 8 + sub_8 * 2;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t r0 = vreg[u].x, r1 = vreg[u].y, r2 = vreg[u].z, r3 = vreg[u].w;
            const uint32_t s0 = (sub_8 == 0) ? r0 : (sub_8 == 1) ? r1 : (sub_8 == 2) ? r2 : r3;
            const uint32_t s1 = (sub_8 == 0) ? r1 : (sub_8 == 1) ? r0 : (sub_8 == 2) ? r3 : r2;
            const uint32_t s2 = (sub_8 == 0) ? r2 : (sub_8 == 1) ? r3 : (sub_8 == 2) ? r0 : r1;
            const uint32_t s3 = (sub_8 == 0) ? r3 : (sub_8 == 1) ? r2 : (sub_8 == 2) ? r1 : r0;
            const uint32_t g0 = s0;
            const uint32_t g1 = (uint32_t) __builtin_amdgcn_ds_bpermute(a1, (int) s1);
            const uint32_t g2 = (uint32_t) __builtin_amdgcn_ds_bpermute(a2, (int) s2);
            const uint32_t g3 = (uint32_t) __builtin_amdgcn_ds_bpermute(a3, (int) s3);
            const uint32_t p0 = (sub_8 == 0) ? g0 : (sub_8 == 1) ? g1 : (sub_8 == 2) ? g2 : g3;
            const uint32_t p1 = (sub_8 == 0) ? g1 : (sub_8 == 1) ? g0 : (sub_8 == 2) ? g3 : g2;
            const uint32_t p2 = (sub_8 == 0) ? g2 : (sub_8 == 1) ? g3 : (sub_8 == 2) ? g0 : g1;
            const uint32_t p3 = (sub_8 == 0) ? g3 : (sub_8 == 1) ? g2 : (sub_8 == 2) ? g1 : g0;
            const int ts0 = (t0_8 & 4) | ((u ^ (d8_8 & 3)) << 3);
            *reinterpret_cast<uint2*>(&KV.Vt[(d_base + 0) * 32 + ts0]) = make_uint2(df2_pack_h2_lo(p0, p1), df2_pack_h2_lo(p2, p3));
            *reinterpret_cast<uint2*>(&KV.Vt[(d_base + 1) * 32 + ts0]) = make_uint2(df2_pack_h2_hi(p0, p1), df2_pack_h2_hi(p2, p3));
        }
        __syncthreads();

        // O = O * corr + P * V via v_dot2_f32_f16 (4 steps of 8 keys = 4 half2s)
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
            if ((variant & 2) == 0 && qg_pv < n_blk) {
                const int dsw = dg_pv & 3;
#pragma unroll 1
                for (int t8 = 0; t8 < 4; ++t8) {
                    const df2_u32x4 p0 = df2_lds_b128(&SP.Ps[(qg_pv * 4 + 0) * 32 + t8 * 8]);
                    const df2_u32x4 p1 = df2_lds_b128(&SP.Ps[(qg_pv * 4 + 1) * 32 + t8 * 8]);
                    const df2_u32x4 p2 = df2_lds_b128(&SP.Ps[(qg_pv * 4 + 2) * 32 + t8 * 8]);
                    const df2_u32x4 p3 = df2_lds_b128(&SP.Ps[(qg_pv * 4 + 3) * 32 + t8 * 8]);
                    const int voff = (t8 ^ dsw) * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if ((j & 1) == 0 && j > 0) __builtin_amdgcn_sched_barrier(0);
                        const df2_u32x4 vv = df2_lds_b128(&KV.Vt[(dg_pv * 8 + j) * 32 + voff]);
                        float o0 = df2_fdot2(p0[0], vv[0], O[0][j]);
                        o0 = df2_fdot2(p0[1], vv[1], o0);
                        o0 = df2_fdot2(p0[2], vv[2], o0);
                        O[0][j] = df2_fdot2(p0[3], vv[3], o0);

                        float o1 = df2_fdot2(p1[0], vv[0], O[1][j]);
                        o1 = df2_fdot2(p1[1], vv[1], o1);
                        o1 = df2_fdot2(p1[2], vv[2], o1);
                        O[1][j] = df2_fdot2(p1[3], vv[3], o1);

                        float o2 = df2_fdot2(p2[0], vv[0], O[2][j]);
                        o2 = df2_fdot2(p2[1], vv[1], o2);
                        o2 = df2_fdot2(p2[2], vv[2], o2);
                        O[2][j] = df2_fdot2(p2[3], vv[3], o2);

                        float o3 = df2_fdot2(p3[0], vv[0], O[3][j]);
                        o3 = df2_fdot2(p3[1], vv[1], o3);
                        o3 = df2_fdot2(p3[2], vv[2], o3);
                        O[3][j] = df2_fdot2(p3[3], vv[3], o3);
                    }
                }
            }
        }
    }
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    if (qg_pv < n_blk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
            *reinterpret_cast<float2*>(o)     = make_float2(O[i][0], O[i][1]);
            *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
            *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
            *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
        }
    }
}

template <bool RingF16, int CHUNK>
__global__ void __launch_bounds__(128, 3) gfx906_df2_attn_part_kernel(
    const float* __restrict__ q, const void* __restrict__ kring, const void* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window,
    int kv_heads, int groups_per_kv, float* __restrict__ part, int variant,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int n_blk, bool causal) {
    gfx906_df2_attn_part_impl<RingF16, CHUNK>(
        q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
        kv_heads, groups_per_kv, part, variant, tag, epoch_ptr, n_blk, causal);
}

template <bool RingF16, int CHUNK>
__global__ void __launch_bounds__(128, 3) gfx906_df2_attn_part_slots_kernel(
    Df2AttnSlots slots, int ring_slots, int window, int variant) {
    const int si = (int) blockIdx.z;
    if (si >= slots.n) return;
    const int kv_heads = slots.kv_heads;
    const int groups_per_kv = (int) gridDim.x / kv_heads;
    gfx906_df2_attn_part_impl<RingF16, CHUNK>(
        slots.q[si], slots.kring[si], slots.vring[si], slots.kblk[si], slots.vblk[si],
        slots.anchor_pos[si], ring_slots, window, kv_heads, groups_per_kv, slots.part[si],
        variant, slots.tag[si], slots.epoch[si], slots.n_blk[si], slots.causal);
}

template <int CHUNK, int MAX_CHUNKS>
__device__ __forceinline__ void gfx906_df2_attn_merge_impl(
    const float* __restrict__ part, const int32_t* __restrict__ anchor_pos, int window,
    int8_t* __restrict__ xq, float* __restrict__ xd, int n_blk, bool fast_merge) {
    static_assert(MAX_CHUNKS <= 64, "1-wave parallel merge requires MAX_CHUNKS <= 64");
    __shared__ float s_w[MAX_CHUNKS];
    const int a = blockIdx.x;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    const int row = qi >> 2, g = qi & 3;
    if (row >= n_blk) return;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + n_blk;
    int nchunks = (nkeys + CHUNK - 1) / CHUNK;
    if (nchunks < 1) nchunks = 1;
    if (nchunks > MAX_CHUNKS) nchunks = MAX_CHUNKS;
    float out_v;
    if (nchunks == 1) {
        const float* p = part + (size_t) a * 130;
        const float L = p[1];
        out_v = L > 0.0f ? p[2 + d] / L : 0.0f;
    } else if (fast_merge) {
        // Stage Q4-15: 1-wave parallel (M, w/L) across all <=33 chunks -> 1 single pass over O partials.
        const size_t chunk_stride = (size_t) gridDim.x * 130u;
        const float* p0 = part + (size_t) a * 130u;
        if (d < 64) {
            const bool active = (d < nchunks);
            const float* pc = p0 + (size_t) d * chunk_stride;
            const float mc = active ? pc[0] : -INFINITY;
            const float lc = active ? pc[1] : 0.0f;
            const float M = df2_wave64_max(mc);
            const float w = (active && mc != -INFINITY) ? __expf(mc - M) : 0.0f;
            const float L = df2_wave64_sum(lc * w);
            if (active) s_w[d] = (L > 0.0f) ? (w / L) : 0.0f;
        }
        __syncthreads();
        float o = 0.0f;
        const float* pd = p0 + 2 + d;
        for (int c = 0; c < nchunks; ++c) {
            o = fmaf(pd[(size_t) c * chunk_stride], s_w[c], o);
        }
        out_v = o;
    } else {
        float M = -INFINITY;
        for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
        float L = 0.0f, o = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            const float* p = part + ((size_t) c * gridDim.x + a) * 130;
            const float mc = p[0];
            const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
            L += p[1] * w;
            o = fmaf(p[2 + d], w, o);
        }
        out_v = L > 0.0f ? o / L : 0.0f;
    }
    const int q_heads = gridDim.x / kDf2Rows;
    quant_block(out_v, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
}

template <int CHUNK, int MAX_CHUNKS>
__global__ void __launch_bounds__(128, 4) gfx906_df2_attn_merge_kernel(
    const float* __restrict__ part, const int32_t* __restrict__ anchor_pos, int window,
    int8_t* __restrict__ xq, float* __restrict__ xd, int n_blk, bool fast_merge) {
    gfx906_df2_attn_merge_impl<CHUNK, MAX_CHUNKS>(part, anchor_pos, window, xq, xd, n_blk, fast_merge);
}

template <int CHUNK, int MAX_CHUNKS>
__global__ void __launch_bounds__(128, 4) gfx906_df2_attn_merge_slots_kernel(
    Df2AttnSlots slots, int window, bool fast_merge) {
    const int si = (int) blockIdx.y;
    if (si >= slots.n) return;
    gfx906_df2_attn_merge_impl<CHUNK, MAX_CHUNKS>(
        slots.part[si], slots.anchor_pos[si], window,
        static_cast<int8_t*>(slots.xq[si]), slots.xd[si], slots.n_blk[si], fast_merge);
}
