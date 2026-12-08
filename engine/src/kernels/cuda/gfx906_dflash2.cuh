// engine/src/kernels/cuda/gfx906_dflash2.cuh
// Stage Q4-9 (OPT-3A): MI50 (gfx906) DFlash2 64-Row SoA Q4_0 GEMM
// (NW=8 Wave64s/CTA for NC<=8, NW=4 for NC=16; parallel-column LDS + 1-kernel Split-K finish).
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

    // Parallel-column in-CTA reduction: every wave stores its NC accumulators, then wave `w_id`
    // reduces columns `c = w_id, w_id + NW, ...` across all NW waves in parallel (up to 8x faster).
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
        // Each wave sums its column(s) and writes to global Split-K scratch in parallel.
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
        if (tid == 0) __hip_atomic_store(&done[tg_g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

        // Parallel-column Split-K finish: each wave reduces its own column(s) across KS partials!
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
