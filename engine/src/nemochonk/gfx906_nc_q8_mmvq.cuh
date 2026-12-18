#pragma once
// gfx906_nc_q8_mmvq.cuh — NemoChonk-95B High-Bandwidth Q8_0 SoA64 & BF16 Linear Kernels + LM Head & Sampling.
//
// Components (ALL 0 B VGPR/SGPR spill and 0 B scratch on AMD MI50 gfx906):
//   1. 64-row SoA Q8_0 repacker (+0 B VRAM: 2,176 B/tile = d[64] | qs_lo[64] | qs_hi[64])
//   2. Wave64 Q8_0 SoA64 MMVQ (T=1..8):
//        - NW=1 (64T, 0 LDS, 0 atomics) for very wide matrices (lm_head [262144, 3072])
//        - NW=2 (128T in-CTA 2-wave Split-K, 0 atomics) for wide/fused matrices (w1, wk, wq+wk+wv)
//        - Hierarchical Split-K (KS_BLK x NW) for narrow/medium matrices (wq, wo, w2, dsa wk/wv)
//        - Fused Pair & Triple projections sharing a single activation vector x
//   3. Native gfx906 W8A8 INT8 sdot4 Tiled Prefill GEMM (T > 8):
//        - BM=64, BN=64, BK=32 (256T, 10 KB LDS, 0 B spill) & BM=64, BN=32, BK=32 (128T, 5 KB LDS)
//        - Reads Q8_0 SoA64 weights directly with ZERO dequant VRAM overhead
//   4. Wave64 BF16 GEMV/MMVQ (T=1..8) + Tiled BF16xF32 / rocBLAS Prefill (T > 8)
//        - Single & fused Pair projections (w_decay+w_beta, wo_gate, gate, routed_expert_{down,up}_proj)
//   5. Split-K / SoA64 Q8_0 lm_head ([262144, 3072] -> FP32 logits) + Fast GPU Argmax & Sampling

#include "gfx906_nc_common.cuh"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nc {

// ============================================================================
// 1. 64-Row SoA Q8_0 Repacker (Raw block_q8_0 34 B -> 2,176 B SoA64 Tile)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void nc_repack_q80_to_soa64_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int n_out, int n_in, int rt_offset) {
    const int nb = n_in >> 5;
    const std::size_t idx = std::size_t(blockIdx.x) * 256u + std::size_t(threadIdx.x);
    const std::size_t total = std::size_t(n_out) * std::size_t(nb);
    if (idx >= total) return;

    const int row = int(idx / std::size_t(nb));
    const int kb  = int(idx - std::size_t(row) * std::size_t(nb));
    const int rt  = row >> 6;
    const int l   = row & 63;

    const uint8_t* sp = src + idx * 34u;
    uint8_t* tp = dst + (std::size_t(rt + rt_offset) * std::size_t(nb) + std::size_t(kb)) * NC_Q8_SOA64_TILE_BYTES;

    tp[l * 2 + 0] = sp[0];
    tp[l * 2 + 1] = sp[1];
    const uint16_t* sq = reinterpret_cast<const uint16_t*>(sp + 2);
    uint16_t* dq0 = reinterpret_cast<uint16_t*>(tp + 128u  + std::size_t(l) * 16u);
    uint16_t* dq1 = reinterpret_cast<uint16_t*>(tp + 1152u + std::size_t(l) * 16u);
#pragma unroll
    for (int i = 0; i < 8; ++i) dq0[i] = sq[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) dq1[i] = sq[8 + i];
}

inline void nc_repack_q80_to_soa64_copy(
    const void* src_q80, void* dst_soa64, int n_out, int n_in, hipStream_t st) {
    const int nb = n_in >> 5;
    const std::size_t total = std::size_t(n_out) * std::size_t(nb);
    if (total == 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    nc_repack_q80_to_soa64_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const uint8_t*>(src_q80),
        reinterpret_cast<uint8_t*>(dst_soa64),
        n_out, n_in, 0);
}

// In-place GPU repack (+0 B persistent VRAM) using a small reusable strip buffer.
// Every 64-row strip occupies the EXACT same byte range (64 * nb * 34 == nb * 2176).
inline void nc_repack_q80_to_soa64_inplace(
    void* dev_buf, int n_out, int n_in,
    void* scratch_buf, std::size_t scratch_bytes, hipStream_t st) {
    const int nb = n_in >> 5;
    const int n_rt = n_out >> 6;
    if (n_rt <= 0 || nb <= 0) return;

    const std::size_t tile_row_bytes = std::size_t(nb) * NC_Q8_SOA64_TILE_BYTES;
    void* tmp = scratch_buf;
    bool own_tmp = false;
    std::size_t tmp_bytes = scratch_bytes;

    if (!tmp || tmp_bytes < tile_row_bytes) {
        tmp_bytes = std::min(std::size_t(n_rt) * tile_row_bytes,
                             std::max(tile_row_bytes, std::size_t(8u << 20)));
        NC_HIP_CHECK(hipMalloc(&tmp, tmp_bytes));
        own_tmp = true;
    }

    const int chunk_rt = static_cast<int>(std::min<std::size_t>(std::size_t(n_rt), tmp_bytes / tile_row_bytes));
    auto* base = reinterpret_cast<uint8_t*>(dev_buf);
    for (int rt0 = 0; rt0 < n_rt; rt0 += chunk_rt) {
        const int rt_cnt = std::min(chunk_rt, n_rt - rt0);
        const int rows = rt_cnt << 6;
        const std::size_t byte_off = std::size_t(rt0) * tile_row_bytes;
        const std::size_t byte_len = std::size_t(rt_cnt) * tile_row_bytes;
        const std::size_t total = std::size_t(rows) * std::size_t(nb);
        const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
        nc_repack_q80_to_soa64_kernel<<<grid, 256, 0, st>>>(
            base + byte_off, reinterpret_cast<uint8_t*>(tmp), rows, n_in, 0);
        NC_HIP_CHECK(hipMemcpyAsync(base + byte_off, tmp, byte_len, hipMemcpyDeviceToDevice, st));
    }

    if (own_tmp) {
        NC_HIP_CHECK(hipStreamSynchronize(st));
        NC_HIP_CHECK(hipFree(tmp));
    }
}

// Host in-place repack (for optional CPU-side repacking before upload).
inline void nc_repack_q80_to_soa64_host(void* host_buf, int n_out, int n_in) {
    const int nb = n_in >> 5;
    const int n_rt = n_out >> 6;
    if (n_rt <= 0 || nb <= 0) return;
    const std::size_t strip_bytes = std::size_t(nb) * NC_Q8_SOA64_TILE_BYTES;
    std::vector<uint8_t> tmp(strip_bytes);
    auto* base = reinterpret_cast<uint8_t*>(host_buf);
    for (int rt = 0; rt < n_rt; ++rt) {
        const uint8_t* src_strip = base + std::size_t(rt) * strip_bytes;
        for (int l = 0; l < 64; ++l) {
            const uint8_t* row_src = src_strip + std::size_t(l) * std::size_t(nb) * 34u;
            for (int kb = 0; kb < nb; ++kb) {
                const uint8_t* sp = row_src + std::size_t(kb) * 34u;
                uint8_t* tp = tmp.data() + std::size_t(kb) * NC_Q8_SOA64_TILE_BYTES;
                tp[l * 2 + 0] = sp[0];
                tp[l * 2 + 1] = sp[1];
                std::memcpy(tp + 128u  + std::size_t(l) * 16u, sp + 2u,  16u);
                std::memcpy(tp + 1152u + std::size_t(l) * 16u, sp + 18u, 16u);
            }
        }
        std::memcpy(base + std::size_t(rt) * strip_bytes, tmp.data(), strip_bytes);
    }
}

// ============================================================================
// 2. Wave64 0-Spill Q8_0 SoA64 Decode MMVQ (T = 1..8)
// ============================================================================
namespace detail {

constexpr int kSkMaxRows       = 4096;
constexpr int kSkMaxKsBlk      = 8;
constexpr int kSkMaxCols       = 8;
constexpr int kSkSlots         = 2;
constexpr std::size_t kSkPartFloats = std::size_t(kSkMaxKsBlk) * std::size_t(kSkMaxCols) * std::size_t(kSkMaxRows);

struct Q8SkScratch {
    float*    part[kSkSlots] = {};
    uint32_t* cnt[kSkSlots]  = {};
    hipStream_t slot_st[kSkSlots] = {};
    bool      ready = false;
};

inline Q8SkScratch& q8_sk_scratch(int dev) {
    static Q8SkScratch s[16];
    return s[dev & 15];
}

inline std::mutex& q8_sk_mutex() {
    static std::mutex mu;
    return mu;
}

inline bool q8_sk_get_slot(hipStream_t st, float*& part_out, uint32_t*& cnt_out) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    Q8SkScratch& ds = q8_sk_scratch(dev);
    if (!ds.ready) {
        std::lock_guard<std::mutex> lock(q8_sk_mutex());
        if (!ds.ready) {
            const std::size_t pbytes = kSkPartFloats * sizeof(float);
            const std::size_t cbytes = std::size_t((kSkMaxRows + 63) / 64) * sizeof(uint32_t);
            for (int i = 0; i < kSkSlots; ++i) {
                if (hipMalloc(reinterpret_cast<void**>(&ds.part[i]), pbytes) != hipSuccess ||
                    hipMalloc(reinterpret_cast<void**>(&ds.cnt[i]),  cbytes) != hipSuccess ||
                    hipMemset(ds.cnt[i], 0, cbytes) != hipSuccess) {
                    for (int j = 0; j <= i; ++j) {
                        if (ds.part[j]) { (void) hipFree(ds.part[j]); ds.part[j] = nullptr; }
                        if (ds.cnt[j])  { (void) hipFree(ds.cnt[j]);  ds.cnt[j]  = nullptr; }
                    }
                    return false;
                }
                ds.slot_st[i] = nullptr;
            }
            ds.ready = true;
        }
    }
    if (ds.slot_st[0] == st) {
        part_out = ds.part[0];
        cnt_out  = ds.cnt[0];
        return true;
    }
    std::lock_guard<std::mutex> lock(q8_sk_mutex());
    for (int i = 0; i < kSkSlots; ++i) {
        if (ds.slot_st[i] == st || ds.slot_st[i] == nullptr) {
            ds.slot_st[i] = st;
            part_out = ds.part[i];
            cnt_out  = ds.cnt[i];
            return true;
        }
    }
    const std::size_t idx = (reinterpret_cast<std::uintptr_t>(st) >> 6) & std::size_t(kSkSlots - 1);
    part_out = ds.part[idx];
    cnt_out  = ds.cnt[idx];
    return true;
}

template <int NCOLS, bool U8_ACT = false>
__device__ __forceinline__ void eval_q8_soa64_kb(
    uint16_t d_raw, NcU32x4a16 w0, NcU32x4a16 w1,
    NcCU32P xbase, uint32_t kb_u, uint32_t nb_u32, float (&acc)[NCOLS]) {
    const float wd = nc_half_bits_to_f32(d_raw);
    int wbias = 0;
    if constexpr (U8_ACT) {
        int ws = nc_sdot4(int(w0[0]), 0x01010101, 0);
        ws = nc_sdot4(int(w0[1]), 0x01010101, ws);
        ws = nc_sdot4(int(w0[2]), 0x01010101, ws);
        ws = nc_sdot4(int(w0[3]), 0x01010101, ws);
        ws = nc_sdot4(int(w1[0]), 0x01010101, ws);
        ws = nc_sdot4(int(w1[1]), 0x01010101, ws);
        ws = nc_sdot4(int(w1[2]), 0x01010101, ws);
        ws = nc_sdot4(int(w1[3]), 0x01010101, ws);
        wbias = ws * 128;
    }
    NcCU32P xp = xbase + kb_u * 9u;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const float xd = __uint_as_float(xp[0]);
        const NcU32x4a4 x0 = *reinterpret_cast<const NcU32x4a4 __attribute__((address_space(4)))*>(xp + 1);
        const NcU32x4a4 x1 = *reinterpret_cast<const NcU32x4a4 __attribute__((address_space(4)))*>(xp + 5);
        xp += nb_u32;
        int s = nc_sdot4(int(w0[0]), int(x0[0]), wbias);
        s = nc_sdot4(int(w0[1]), int(x0[1]), s);
        s = nc_sdot4(int(w0[2]), int(x0[2]), s);
        s = nc_sdot4(int(w0[3]), int(x0[3]), s);
        s = nc_sdot4(int(w1[0]), int(x1[0]), s);
        s = nc_sdot4(int(w1[1]), int(x1[1]), s);
        s = nc_sdot4(int(w1[2]), int(x1[2]), s);
        s = nc_sdot4(int(w1[3]), int(x1[3]), s);
        acc[j] = fmaf(wd * xd, float(s), acc[j]);
    }
}

} // namespace detail

// 2A. 1-Wave64/CTA Q8_0 SoA64 MMVQ (0 LDS, 0 barriers, 0 atomics — optimal for lm_head & very wide shapes).
template <int NCOLS, int NMAT>
__launch_bounds__(64, NCOLS <= 4 ? 6 : 4)
__global__ void nc_q8_soa64_nw1_kernel(
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n_out1, int rt1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2, int rt2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int n_out3,
    const NcQ8Act* __restrict__ x, int n_in) {
    const int l  = int(threadIdx.x);
    const int nb = n_in >> 5;

    int bx = int(blockIdx.x);
    const uint8_t* base = w1;
    float* y = y1;
    int n_out = n_out1;
    if constexpr (NMAT >= 2) {
        if (bx >= rt1) {
            bx -= rt1;
            if constexpr (NMAT == 3) {
                if (bx >= rt2) {
                    bx -= rt2;
                    base = w3; y = y3; n_out = n_out3;
                } else {
                    base = w2; y = y2; n_out = n_out2;
                }
            } else {
                base = w2; y = y2; n_out = n_out2;
            }
        }
    }

    const int rt = bx;
    const uint32_t l2  = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    NcGPtr  bp     = nc_u_gptr(base + std::size_t(rt) * std::size_t(nb) * NC_Q8_SOA64_TILE_BYTES);
    NcCU32P xbase  = nc_u_cptr(x);
    const uint32_t nb_u32 = uint32_t(nb) * 9u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    if (nb > 0) {
        uint16_t   d_cur  = nc_nt_load_u16(bp, l2);
        NcU32x4a16 w0_cur = nc_nt_load_u32x4a16(bp, 128u + l16);
        NcU32x4a16 w1_cur = nc_nt_load_u32x4a16(bp, 1152u + l16);
        const uint32_t nb_m1 = uint32_t(nb - 1);
#pragma nounroll
        for (uint32_t kb_u = 0; kb_u < nb_m1; ++kb_u) {
            NcGPtr bn = bp + NC_Q8_SOA64_TILE_BYTES;
            const uint16_t   d_nxt  = nc_nt_load_u16(bn, l2);
            const NcU32x4a16 w0_nxt = nc_nt_load_u32x4a16(bn, 128u + l16);
            const NcU32x4a16 w1_nxt = nc_nt_load_u32x4a16(bn, 1152u + l16);
            __builtin_amdgcn_sched_barrier(0);
            detail::eval_q8_soa64_kb<NCOLS>(d_cur, w0_cur, w1_cur, xbase, kb_u, nb_u32, acc);
            __builtin_amdgcn_sched_barrier(0);
            bp = bn; d_cur = d_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        }
        detail::eval_q8_soa64_kb<NCOLS>(d_cur, w0_cur, w1_cur, xbase, nb_m1, nb_u32, acc);
    }

    const int row = (rt << 6) + l;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        y[std::size_t(j) * std::size_t(n_out) + row] = acc[j];
    }
}

// 2B. 2-Wave64/CTA In-CTA Split-K Q8_0 SoA64 MMVQ (128T, 0 global atomics — optimal for w1, wk, wq+wk+wv).
template <int NCOLS, int NMAT, bool U8_ACT = false>
__launch_bounds__(128, 4)
__global__ void nc_q8_soa64_nw2_kernel(
    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n_out1, int rt1,
    const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2, int rt2,
    const uint8_t* __restrict__ w3, float* __restrict__ y3, int n_out3,
    const NcQ8Act* __restrict__ x, int n_in) {
    __shared__ float s_red[NCOLS][64];

    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int kw  = nc_readfirstlane_i32(tid >> 6);
    const int nb  = n_in >> 5;

    int bx = int(blockIdx.x);
    const uint8_t* base = w1;
    float* y = y1;
    int n_out = n_out1;
    if constexpr (NMAT >= 2) {
        if (bx >= rt1) {
            bx -= rt1;
            if constexpr (NMAT == 3) {
                if (bx >= rt2) {
                    bx -= rt2;
                    base = w3; y = y3; n_out = n_out3;
                } else {
                    base = w2; y = y2; n_out = n_out2;
                }
            } else {
                base = w2; y = y2; n_out = n_out2;
            }
        }
    }

    const int rt  = bx;
    const int kb0 = (kw == 0) ? 0 : (nb >> 1);
    const int kb1 = (kw == 0) ? (nb >> 1) : nb;
    const uint32_t l2  = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    NcGPtr  bp     = nc_u_gptr(base + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb0)) * NC_Q8_SOA64_TILE_BYTES);
    NcCU32P xbase  = nc_u_cptr(x);
    const uint32_t nb_u32 = uint32_t(nb) * 9u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    if (kb0 < kb1) {
        uint16_t   d_cur  = nc_nt_load_u16(bp, l2);
        NcU32x4a16 w0_cur = nc_nt_load_u32x4a16(bp, 128u + l16);
        NcU32x4a16 w1_cur = nc_nt_load_u32x4a16(bp, 1152u + l16);
        uint32_t kb_u = uint32_t(nc_readfirstlane_i32(kb0));
        const uint32_t kb1_m1 = uint32_t(nc_readfirstlane_i32(kb1 - 1));
#pragma nounroll
        for (; kb_u < kb1_m1; ++kb_u) {
            NcGPtr bn = bp + NC_Q8_SOA64_TILE_BYTES;
            const uint16_t   d_nxt  = nc_nt_load_u16(bn, l2);
            const NcU32x4a16 w0_nxt = nc_nt_load_u32x4a16(bn, 128u + l16);
            const NcU32x4a16 w1_nxt = nc_nt_load_u32x4a16(bn, 1152u + l16);
            __builtin_amdgcn_sched_barrier(0);
            detail::eval_q8_soa64_kb<NCOLS, U8_ACT>(d_cur, w0_cur, w1_cur, xbase, kb_u, nb_u32, acc);
            __builtin_amdgcn_sched_barrier(0);
            bp = bn; d_cur = d_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        }
        detail::eval_q8_soa64_kb<NCOLS, U8_ACT>(d_cur, w0_cur, w1_cur, xbase, kb1_m1, nb_u32, acc);
    }

    if (kw == 1) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) s_red[j][l] = acc[j];
    }
    __syncthreads();
    if (kw == 0) {
        const int row = (rt << 6) + l;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            y[std::size_t(j) * std::size_t(n_out) + row] = acc[j] + s_red[j][l];
        }
    }
}

// 2C. Hierarchical Split-K Q8_0 SoA64 MMVQ (for medium/narrow shapes: n_out <= 3072, e.g. wo, w2, wq_b, wk/wv).
template <int NCOLS, int KS_BLK, int NW, bool U8_ACT = false>
__launch_bounds__(64 * NW, (NW == 2) ? 4 : 2)
__global__ void nc_q8_soa64_hier_sk_kernel(
    const uint8_t* __restrict__ base,
    const NcQ8Act* __restrict__ x,
    float* __restrict__ part,
    uint32_t* __restrict__ cnt,
    float* __restrict__ y,
    int n_in, int n_out) {
    __shared__ float s_red[NW > 1 ? (NW - 1) : 1][NCOLS][64];
    __shared__ int s_last;

    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int kw  = nc_readfirstlane_i32(tid >> 6);
    const int rt  = int(blockIdx.x);
    const int ks  = int(blockIdx.y);
    const int nb  = n_in >> 5;
    constexpr int TOT_KS = KS_BLK * NW;
    const int kb0 = ((ks * NW + kw) * nb) / TOT_KS;
    const int kb1 = ((ks * NW + kw + 1) * nb) / TOT_KS;
    const uint32_t l2  = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    NcGPtr  bp    = nc_u_gptr(base + (std::size_t(rt) * std::size_t(nb) + std::size_t(kb0)) * NC_Q8_SOA64_TILE_BYTES);
    NcCU32P xbase = nc_u_cptr(x);
    const uint32_t nb_u32 = uint32_t(nb) * 9u;

    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    if (kb0 < kb1) {
        uint16_t   d_cur  = nc_nt_load_u16(bp, l2);
        NcU32x4a16 w0_cur = nc_nt_load_u32x4a16(bp, 128u + l16);
        NcU32x4a16 w1_cur = nc_nt_load_u32x4a16(bp, 1152u + l16);
        uint32_t kb_u = uint32_t(nc_readfirstlane_i32(kb0));
        const uint32_t kb1_m1 = uint32_t(nc_readfirstlane_i32(kb1 - 1));
#pragma nounroll
        for (; kb_u < kb1_m1; ++kb_u) {
            NcGPtr bn = bp + NC_Q8_SOA64_TILE_BYTES;
            const uint16_t   d_nxt  = nc_nt_load_u16(bn, l2);
            const NcU32x4a16 w0_nxt = nc_nt_load_u32x4a16(bn, 128u + l16);
            const NcU32x4a16 w1_nxt = nc_nt_load_u32x4a16(bn, 1152u + l16);
            __builtin_amdgcn_sched_barrier(0);
            detail::eval_q8_soa64_kb<NCOLS, U8_ACT>(d_cur, w0_cur, w1_cur, xbase, kb_u, nb_u32, acc);
            __builtin_amdgcn_sched_barrier(0);
            bp = bn; d_cur = d_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        }
        detail::eval_q8_soa64_kb<NCOLS, U8_ACT>(d_cur, w0_cur, w1_cur, xbase, kb1_m1, nb_u32, acc);
    }

    if constexpr (NW > 1) {
        if (kw > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s_red[kw - 1][j][l] = acc[j];
        }
        __syncthreads();
        if (kw != 0) return;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int w = 0; w < NW - 1; ++w) acc[j] += s_red[w][j][l];
        }
    }

    const int row = (rt << 6) + l;
    if constexpr (KS_BLK == 1) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) y[std::size_t(j) * std::size_t(n_out) + row] = acc[j];
        return;
    }

    float* const p_my = part + std::size_t(ks) * std::size_t(NCOLS) * std::size_t(n_out) + row;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        p_my[std::size_t(j) * std::size_t(n_out)] = acc[j];
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    int is_last = 0;
    if (l == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(cnt + rt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (prev == uint32_t(KS_BLK - 1)) ? 1 : 0;
        s_last = is_last;
    }
    if (!nc_readfirstlane_i32(is_last)) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

    const float* const p_row = part + row;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < KS_BLK; ++s) {
            const uint32_t bits = __hip_atomic_load(
                reinterpret_cast<const uint32_t*>(
                    p_row + (std::size_t(s) * std::size_t(NCOLS) + std::size_t(j)) * std::size_t(n_out)),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            sum += __uint_as_float(bits);
        }
        y[std::size_t(j) * std::size_t(n_out) + row] = sum;
    }
    if (l == 0) {
        __hip_atomic_store(cnt + rt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// 3. Native gfx906 W8A8 INT8 sdot4 Tiled Prefill GEMM (T > 8)
//    Reads Q8_0 SoA64 weights directly with ZERO dequant VRAM!
//    - 64x64x32 (256T, 10 KB LDS, 0 B spill): optimal for T > 32
//    - 64x32x32 (128T,  5 KB LDS, 0 B spill): optimal for 9 <= T <= 32
// ============================================================================
template <bool U8_ACT = false>
__launch_bounds__(256, 2)
__global__ void nc_q8_soa64_gemm_64x64_kernel(
    const uint8_t* __restrict__ w_soa64,
    const NcQ8Act* __restrict__ x_q8,
    float* __restrict__ y,
    int n_out, int n_in, int T) {
    // Double-buffered LDS (10,240 B; +1,024 B when U8_ACT for exact per-row weight sums)
    __shared__ uint32_t sW[2][64][9];
    __shared__ uint32_t sX[2][64][9];
    __shared__ float    sWd[2][64];
    __shared__ float    sXd[2][64];
    __shared__ int      sWsum0[U8_ACT ? 2 : 1][U8_ACT ? 64 : 1];
    __shared__ int      sWsum1[U8_ACT ? 2 : 1][U8_ACT ? 64 : 1];

    const int rt     = int(blockIdx.x);        // row tile [rt*64 .. rt*64+63]
    const int t_base = int(blockIdx.y) * 64;   // token tile [t_base .. t_base+63]
    const int nb     = n_in >> 5;
    const int tid    = int(threadIdx.x);       // 0..255
    const int g      = nc_readfirstlane_i32(tid >> 6); // 0..3
    const int l      = tid & 63;                       // 0..63
    const int tm     = tid & 15;                       // 0..15 (rows tm + {0,16,32,48})
    const int tn     = tid >> 4;                       // 0..15 (toks tn + {0,16,32,48})

    const uint8_t* const w_tile0 = w_soa64 + std::size_t(rt) * std::size_t(nb) * NC_Q8_SOA64_TILE_BYTES;
    const uint32_t l2  = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    const bool t_valid = (t_base + l) < T;
    const NcQ8Act* const x_row_l = t_valid ? (x_q8 + std::size_t(t_base + l) * std::size_t(nb)) : nullptr;

    auto load_stage = [&](int kb, int stg) {
        const uint8_t* wp = w_tile0 + std::size_t(kb) * NC_Q8_SOA64_TILE_BYTES;
        if (g == 0) {
            const uint16_t d_raw = *reinterpret_cast<const uint16_t*>(wp + l2);
            const NcU32x4a16 q0  = *reinterpret_cast<const NcU32x4a16*>(wp + 128u + l16);
            sWd[stg][l]    = nc_half_bits_to_f32(d_raw);
            sW[stg][l][0]  = q0[0];
            sW[stg][l][1]  = q0[1];
            sW[stg][l][2]  = q0[2];
            sW[stg][l][3]  = q0[3];
            if constexpr (U8_ACT) {
                int ws = nc_sdot4(int(q0[0]), 0x01010101, 0);
                ws = nc_sdot4(int(q0[1]), 0x01010101, ws);
                ws = nc_sdot4(int(q0[2]), 0x01010101, ws);
                ws = nc_sdot4(int(q0[3]), 0x01010101, ws);
                sWsum0[stg][l] = ws;
            }
        } else if (g == 1) {
            const NcU32x4a16 q1  = *reinterpret_cast<const NcU32x4a16*>(wp + 1152u + l16);
            sW[stg][l][4]  = q1[0];
            sW[stg][l][5]  = q1[1];
            sW[stg][l][6]  = q1[2];
            sW[stg][l][7]  = q1[3];
            if constexpr (U8_ACT) {
                int ws = nc_sdot4(int(q1[0]), 0x01010101, 0);
                ws = nc_sdot4(int(q1[1]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[2]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[3]), 0x01010101, ws);
                sWsum1[stg][l] = ws;
            }
        } else if (g == 2) {
            if (t_valid) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row_l + kb);
                sXd[stg][l]   = __uint_as_float(xp[0]);
                sX[stg][l][0] = xp[1];
                sX[stg][l][1] = xp[2];
                sX[stg][l][2] = xp[3];
                sX[stg][l][3] = xp[4];
            } else {
                sXd[stg][l]   = 0.0f;
                sX[stg][l][0] = 0u; sX[stg][l][1] = 0u; sX[stg][l][2] = 0u; sX[stg][l][3] = 0u;
            }
        } else {
            if (t_valid) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row_l + kb);
                sX[stg][l][4] = xp[5];
                sX[stg][l][5] = xp[6];
                sX[stg][l][6] = xp[7];
                sX[stg][l][7] = xp[8];
            } else {
                sX[stg][l][4] = 0u; sX[stg][l][5] = 0u; sX[stg][l][6] = 0u; sX[stg][l][7] = 0u;
            }
        }
    };

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (nb > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

#pragma nounroll
    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(kb + 1, nxt);

        int ic[4][4];
        if constexpr (U8_ACT) {
            const int b0 = (sWsum0[cur][tm +  0] + sWsum1[cur][tm +  0]) * 128;
            const int b1 = (sWsum0[cur][tm + 16] + sWsum1[cur][tm + 16]) * 128;
            const int b2 = (sWsum0[cur][tm + 32] + sWsum1[cur][tm + 32]) * 128;
            const int b3 = (sWsum0[cur][tm + 48] + sWsum1[cur][tm + 48]) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ic[0][j] = b0; ic[1][j] = b1; ic[2][j] = b2; ic[3][j] = b3;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ic[i][j] = 0;
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int w0 = int(sW[cur][tm +  0][p]);
            const int w1 = int(sW[cur][tm + 16][p]);
            const int w2 = int(sW[cur][tm + 32][p]);
            const int w3 = int(sW[cur][tm + 48][p]);
            const int x0 = int(sX[cur][tn +  0][p]);
            const int x1 = int(sX[cur][tn + 16][p]);
            const int x2 = int(sX[cur][tn + 32][p]);
            const int x3 = int(sX[cur][tn + 48][p]);

            ic[0][0] = nc_sdot4(w0, x0, ic[0][0]); ic[0][1] = nc_sdot4(w0, x1, ic[0][1]);
            ic[0][2] = nc_sdot4(w0, x2, ic[0][2]); ic[0][3] = nc_sdot4(w0, x3, ic[0][3]);
            ic[1][0] = nc_sdot4(w1, x0, ic[1][0]); ic[1][1] = nc_sdot4(w1, x1, ic[1][1]);
            ic[1][2] = nc_sdot4(w1, x2, ic[1][2]); ic[1][3] = nc_sdot4(w1, x3, ic[1][3]);
            ic[2][0] = nc_sdot4(w2, x0, ic[2][0]); ic[2][1] = nc_sdot4(w2, x1, ic[2][1]);
            ic[2][2] = nc_sdot4(w2, x2, ic[2][2]); ic[2][3] = nc_sdot4(w2, x3, ic[2][3]);
            ic[3][0] = nc_sdot4(w3, x0, ic[3][0]); ic[3][1] = nc_sdot4(w3, x1, ic[3][1]);
            ic[3][2] = nc_sdot4(w3, x2, ic[3][2]); ic[3][3] = nc_sdot4(w3, x3, ic[3][3]);
        }

        const float wd0 = sWd[cur][tm +  0], wd1 = sWd[cur][tm + 16];
        const float wd2 = sWd[cur][tm + 32], wd3 = sWd[cur][tm + 48];
        const float xd0 = sXd[cur][tn +  0], xd1 = sXd[cur][tn + 16];
        const float xd2 = sXd[cur][tn + 32], xd3 = sXd[cur][tn + 48];

        acc[0][0] = fmaf(wd0 * xd0, float(ic[0][0]), acc[0][0]);
        acc[0][1] = fmaf(wd0 * xd1, float(ic[0][1]), acc[0][1]);
        acc[0][2] = fmaf(wd0 * xd2, float(ic[0][2]), acc[0][2]);
        acc[0][3] = fmaf(wd0 * xd3, float(ic[0][3]), acc[0][3]);
        acc[1][0] = fmaf(wd1 * xd0, float(ic[1][0]), acc[1][0]);
        acc[1][1] = fmaf(wd1 * xd1, float(ic[1][1]), acc[1][1]);
        acc[1][2] = fmaf(wd1 * xd2, float(ic[1][2]), acc[1][2]);
        acc[1][3] = fmaf(wd1 * xd3, float(ic[1][3]), acc[1][3]);
        acc[2][0] = fmaf(wd2 * xd0, float(ic[2][0]), acc[2][0]);
        acc[2][1] = fmaf(wd2 * xd1, float(ic[2][1]), acc[2][1]);
        acc[2][2] = fmaf(wd2 * xd2, float(ic[2][2]), acc[2][2]);
        acc[2][3] = fmaf(wd2 * xd3, float(ic[2][3]), acc[2][3]);
        acc[3][0] = fmaf(wd3 * xd0, float(ic[3][0]), acc[3][0]);
        acc[3][1] = fmaf(wd3 * xd1, float(ic[3][1]), acc[3][1]);
        acc[3][2] = fmaf(wd3 * xd2, float(ic[3][2]), acc[3][2]);
        acc[3][3] = fmaf(wd3 * xd3, float(ic[3][3]), acc[3][3]);

        __syncthreads();
    }

    const int row0 = (rt << 6) + tm;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = t_base + tn + j * 16;
        if (tok < T) {
            float* yt = y + std::size_t(tok) * std::size_t(n_out);
            yt[row0 +  0] = acc[0][j];
            yt[row0 + 16] = acc[1][j];
            yt[row0 + 32] = acc[2][j];
            yt[row0 + 48] = acc[3][j];
        }
    }
}

// Slim 64x32x32 W8A8 sdot4 GEMM (128T, 7.6 KB LDS, 0 B spill) for 9 <= T <= 32.
template <bool U8_ACT = false>
__launch_bounds__(128, 2)
__global__ void nc_q8_soa64_gemm_64x32_kernel(
    const uint8_t* __restrict__ w_soa64,
    const NcQ8Act* __restrict__ x_q8,
    float* __restrict__ y,
    int n_out, int n_in, int T) {
    __shared__ uint32_t sW[2][64][9];
    __shared__ uint32_t sX[2][32][9];
    __shared__ float    sWd[2][64];
    __shared__ float    sXd[2][32];
    __shared__ int      sWbias[U8_ACT ? 2 : 1][U8_ACT ? 64 : 1];

    const int rt     = int(blockIdx.x);
    const int t_base = int(blockIdx.y) * 32;
    const int nb     = n_in >> 5;
    const int tid    = int(threadIdx.x);       // 0..127
    const int w_id   = nc_readfirstlane_i32(tid >> 6); // 0 or 1
    const int l      = tid & 63;
    const int tm     = tid & 15;               // 0..15 (rows tm + {0,16,32,48})
    const int tn     = tid >> 4;               // 0..7  (toks tn + {0,8,16,24})

    const uint8_t* const w_tile0 = w_soa64 + std::size_t(rt) * std::size_t(nb) * NC_Q8_SOA64_TILE_BYTES;
    const uint32_t l2  = uint32_t(l) * 2u;
    const uint32_t l16 = uint32_t(l) * 16u;
    const int xl = l & 31;
    const bool t_valid = (t_base + xl) < T;
    const NcQ8Act* const x_row_l = t_valid ? (x_q8 + std::size_t(t_base + xl) * std::size_t(nb)) : nullptr;

    auto load_stage = [&](int kb, int stg) {
        const uint8_t* wp = w_tile0 + std::size_t(kb) * NC_Q8_SOA64_TILE_BYTES;
        if (w_id == 0) {
            const uint16_t   d_raw = *reinterpret_cast<const uint16_t*>(wp + l2);
            const NcU32x4a16 q0    = *reinterpret_cast<const NcU32x4a16*>(wp + 128u + l16);
            const NcU32x4a16 q1    = *reinterpret_cast<const NcU32x4a16*>(wp + 1152u + l16);
            sWd[stg][l]   = nc_half_bits_to_f32(d_raw);
            sW[stg][l][0] = q0[0]; sW[stg][l][1] = q0[1]; sW[stg][l][2] = q0[2]; sW[stg][l][3] = q0[3];
            sW[stg][l][4] = q1[0]; sW[stg][l][5] = q1[1]; sW[stg][l][6] = q1[2]; sW[stg][l][7] = q1[3];
            if constexpr (U8_ACT) {
                int ws = nc_sdot4(int(q0[0]), 0x01010101, 0);
                ws = nc_sdot4(int(q0[1]), 0x01010101, ws);
                ws = nc_sdot4(int(q0[2]), 0x01010101, ws);
                ws = nc_sdot4(int(q0[3]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[0]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[1]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[2]), 0x01010101, ws);
                ws = nc_sdot4(int(q1[3]), 0x01010101, ws);
                sWbias[stg][l] = ws * 128;
            }
        } else {
            if (l < 32) {
                if (t_valid) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row_l + kb);
                    sXd[stg][xl]   = __uint_as_float(xp[0]);
                    sX[stg][xl][0] = xp[1]; sX[stg][xl][1] = xp[2];
                    sX[stg][xl][2] = xp[3]; sX[stg][xl][3] = xp[4];
                } else {
                    sXd[stg][xl] = 0.0f;
                    sX[stg][xl][0] = 0u; sX[stg][xl][1] = 0u; sX[stg][xl][2] = 0u; sX[stg][xl][3] = 0u;
                }
            } else {
                if (t_valid) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_row_l + kb);
                    sX[stg][xl][4] = xp[5]; sX[stg][xl][5] = xp[6];
                    sX[stg][xl][6] = xp[7]; sX[stg][xl][7] = xp[8];
                } else {
                    sX[stg][xl][4] = 0u; sX[stg][xl][5] = 0u; sX[stg][xl][6] = 0u; sX[stg][xl][7] = 0u;
                }
            }
        }
    };

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (nb > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

#pragma nounroll
    for (int kb = 0; kb < nb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nb) load_stage(kb + 1, nxt);

        int ic[4][4];
        if constexpr (U8_ACT) {
            const int b0 = sWbias[cur][tm +  0];
            const int b1 = sWbias[cur][tm + 16];
            const int b2 = sWbias[cur][tm + 32];
            const int b3 = sWbias[cur][tm + 48];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ic[0][j] = b0; ic[1][j] = b1; ic[2][j] = b2; ic[3][j] = b3;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ic[i][j] = 0;
        }

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int w0 = int(sW[cur][tm +  0][p]);
            const int w1 = int(sW[cur][tm + 16][p]);
            const int w2 = int(sW[cur][tm + 32][p]);
            const int w3 = int(sW[cur][tm + 48][p]);
            const int x0 = int(sX[cur][tn +  0][p]);
            const int x1 = int(sX[cur][tn +  8][p]);
            const int x2 = int(sX[cur][tn + 16][p]);
            const int x3 = int(sX[cur][tn + 24][p]);

            ic[0][0] = nc_sdot4(w0, x0, ic[0][0]); ic[0][1] = nc_sdot4(w0, x1, ic[0][1]);
            ic[0][2] = nc_sdot4(w0, x2, ic[0][2]); ic[0][3] = nc_sdot4(w0, x3, ic[0][3]);
            ic[1][0] = nc_sdot4(w1, x0, ic[1][0]); ic[1][1] = nc_sdot4(w1, x1, ic[1][1]);
            ic[1][2] = nc_sdot4(w1, x2, ic[1][2]); ic[1][3] = nc_sdot4(w1, x3, ic[1][3]);
            ic[2][0] = nc_sdot4(w2, x0, ic[2][0]); ic[2][1] = nc_sdot4(w2, x1, ic[2][1]);
            ic[2][2] = nc_sdot4(w2, x2, ic[2][2]); ic[2][3] = nc_sdot4(w2, x3, ic[2][3]);
            ic[3][0] = nc_sdot4(w3, x0, ic[3][0]); ic[3][1] = nc_sdot4(w3, x1, ic[3][1]);
            ic[3][2] = nc_sdot4(w3, x2, ic[3][2]); ic[3][3] = nc_sdot4(w3, x3, ic[3][3]);
        }

        const float wd0 = sWd[cur][tm +  0], wd1 = sWd[cur][tm + 16];
        const float wd2 = sWd[cur][tm + 32], wd3 = sWd[cur][tm + 48];
        const float xd0 = sXd[cur][tn +  0], xd1 = sXd[cur][tn +  8];
        const float xd2 = sXd[cur][tn + 16], xd3 = sXd[cur][tn + 24];

        acc[0][0] = fmaf(wd0 * xd0, float(ic[0][0]), acc[0][0]);
        acc[0][1] = fmaf(wd0 * xd1, float(ic[0][1]), acc[0][1]);
        acc[0][2] = fmaf(wd0 * xd2, float(ic[0][2]), acc[0][2]);
        acc[0][3] = fmaf(wd0 * xd3, float(ic[0][3]), acc[0][3]);
        acc[1][0] = fmaf(wd1 * xd0, float(ic[1][0]), acc[1][0]);
        acc[1][1] = fmaf(wd1 * xd1, float(ic[1][1]), acc[1][1]);
        acc[1][2] = fmaf(wd1 * xd2, float(ic[1][2]), acc[1][2]);
        acc[1][3] = fmaf(wd1 * xd3, float(ic[1][3]), acc[1][3]);
        acc[2][0] = fmaf(wd2 * xd0, float(ic[2][0]), acc[2][0]);
        acc[2][1] = fmaf(wd2 * xd1, float(ic[2][1]), acc[2][1]);
        acc[2][2] = fmaf(wd2 * xd2, float(ic[2][2]), acc[2][2]);
        acc[2][3] = fmaf(wd2 * xd3, float(ic[2][3]), acc[2][3]);
        acc[3][0] = fmaf(wd3 * xd0, float(ic[3][0]), acc[3][0]);
        acc[3][1] = fmaf(wd3 * xd1, float(ic[3][1]), acc[3][1]);
        acc[3][2] = fmaf(wd3 * xd2, float(ic[3][2]), acc[3][2]);
        acc[3][3] = fmaf(wd3 * xd3, float(ic[3][3]), acc[3][3]);

        __syncthreads();
    }

    const int row0 = (rt << 6) + tm;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = t_base + tn + j * 8;
        if (tok < T) {
            float* yt = y + std::size_t(tok) * std::size_t(n_out);
            yt[row0 +  0] = acc[0][j];
            yt[row0 + 16] = acc[1][j];
            yt[row0 + 32] = acc[2][j];
            yt[row0 + 48] = acc[3][j];
        }
    }
}

// ============================================================================
// Unified Q8_0 SoA64 Linear Launchers (Single, Pair, Triple, T=1..infinity)
// ============================================================================
namespace detail {

template <int NCOLS>
inline void launch_q8_soa64_1_t(
    const uint8_t* w, const NcQ8Act* x, float* y, int n_out, int n_in, hipStream_t st) {
    const int n_rt = n_out >> 6;
    const int nb   = n_in >> 5;
    if (n_rt >= 512 || nb < 8) {
        nc_q8_soa64_nw1_kernel<NCOLS, 1><<<unsigned(n_rt), 64, 0, st>>>(
            w, y, n_out, n_rt, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, x, n_in);
    } else if (n_rt > 64) {
        nc_q8_soa64_nw2_kernel<NCOLS, 1><<<unsigned(n_rt), 128, 0, st>>>(
            w, y, n_out, n_rt, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, x, n_in);
    } else {
        float* part = nullptr;
        uint32_t* cnt = nullptr;
        if (n_out <= kSkMaxRows && nb >= 16 && q8_sk_get_slot(st, part, cnt)) {
            if (n_rt <= 16 && nb >= 32) {
                // e.g. DSA wk/wv [256, 3072] (n_rt=4), indexer wq_b [512, 3072] (n_rt=8)
                nc_q8_soa64_hier_sk_kernel<NCOLS, 8, 2><<<dim3(unsigned(n_rt), 8u), 128, 0, st>>>(
                    w, x, part, cnt, y, n_in, n_out);
            } else {
                // e.g. wq/wo/w2 [3072, *] (n_rt=48) -> 48 * 4 = 192 CTAs x 2 waves = 384 waves
                nc_q8_soa64_hier_sk_kernel<NCOLS, 4, 2><<<dim3(unsigned(n_rt), 4u), 128, 0, st>>>(
                    w, x, part, cnt, y, n_in, n_out);
            }
        } else {
            nc_q8_soa64_nw2_kernel<NCOLS, 1><<<unsigned(n_rt), 128, 0, st>>>(
                w, y, n_out, n_rt, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, x, n_in);
        }
    }
}

template <int NCOLS>
inline void launch_q8_soa64_pair_t(
    const uint8_t* w1, float* y1, int n_out1,
    const uint8_t* w2, float* y2, int n_out2,
    const NcQ8Act* x, int n_in, hipStream_t st) {
    const int rt1 = n_out1 >> 6;
    const int rt2 = n_out2 >> 6;
    const int tot = rt1 + rt2;
    if (tot >= 512 || (n_in >> 5) < 8) {
        nc_q8_soa64_nw1_kernel<NCOLS, 2><<<unsigned(tot), 64, 0, st>>>(
            w1, y1, n_out1, rt1, w2, y2, n_out2, rt2, nullptr, nullptr, 0, x, n_in);
    } else {
        nc_q8_soa64_nw2_kernel<NCOLS, 2><<<unsigned(tot), 128, 0, st>>>(
            w1, y1, n_out1, rt1, w2, y2, n_out2, rt2, nullptr, nullptr, 0, x, n_in);
    }
}

template <int NCOLS>
inline void launch_q8_soa64_triple_t(
    const uint8_t* w1, float* y1, int n_out1,
    const uint8_t* w2, float* y2, int n_out2,
    const uint8_t* w3, float* y3, int n_out3,
    const NcQ8Act* x, int n_in, hipStream_t st) {
    const int rt1 = n_out1 >> 6;
    const int rt2 = n_out2 >> 6;
    const int rt3 = n_out3 >> 6;
    const int tot = rt1 + rt2 + rt3;
    if (tot >= 512 || (n_in >> 5) < 8) {
        nc_q8_soa64_nw1_kernel<NCOLS, 3><<<unsigned(tot), 64, 0, st>>>(
            w1, y1, n_out1, rt1, w2, y2, n_out2, rt2, w3, y3, n_out3, x, n_in);
    } else {
        nc_q8_soa64_nw2_kernel<NCOLS, 3><<<unsigned(tot), 128, 0, st>>>(
            w1, y1, n_out1, rt1, w2, y2, n_out2, rt2, w3, y3, n_out3, x, n_in);
    }
}

template <int NCOLS>
inline void launch_q8_soa64_u8_1_t(
    const uint8_t* w, const NcQ8Act* x, float* y, int n_out, int n_in, hipStream_t st) {
    const int n_rt = n_out >> 6;
    const int nb   = n_in >> 5;
    float* part = nullptr;
    uint32_t* cnt = nullptr;
    if (n_rt <= 64 && n_out <= kSkMaxRows && nb >= 16 && q8_sk_get_slot(st, part, cnt)) {
        nc_q8_soa64_hier_sk_kernel<NCOLS, 4, 2, true><<<dim3(unsigned(n_rt), 4u), 128, 0, st>>>(
            w, x, part, cnt, y, n_in, n_out);
    } else {
        nc_q8_soa64_nw2_kernel<NCOLS, 1, true><<<unsigned(n_rt), 128, 0, st>>>(
            w, y, n_out, n_rt, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, x, n_in);
    }
}

} // namespace detail

inline void nc_q8_soa64_linear(
    const void* w_soa64, const NcQ8Act* x_q8, float* y_f32,
    int n_out, int n_in, int T, hipStream_t st) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) return;
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa64);
    if (T <= 8) {
        switch (T) {
            case 1: detail::launch_q8_soa64_1_t<1>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 2: detail::launch_q8_soa64_1_t<2>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 3: detail::launch_q8_soa64_1_t<3>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 4: detail::launch_q8_soa64_1_t<4>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 5: detail::launch_q8_soa64_1_t<5>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 6: detail::launch_q8_soa64_1_t<6>(w, x_q8, y_f32, n_out, n_in, st); break;
            case 7: detail::launch_q8_soa64_1_t<7>(w, x_q8, y_f32, n_out, n_in, st); break;
            default: detail::launch_q8_soa64_1_t<8>(w, x_q8, y_f32, n_out, n_in, st); break;
        }
    } else if (T <= 32) {
        const dim3 grid{unsigned(n_out >> 6), unsigned((T + 31) / 32)};
        nc_q8_soa64_gemm_64x32_kernel<false><<<grid, 128, 0, st>>>(w, x_q8, y_f32, n_out, n_in, T);
    } else {
        const dim3 grid{unsigned(n_out >> 6), unsigned((T + 63) / 64)};
        nc_q8_soa64_gemm_64x64_kernel<false><<<grid, 256, 0, st>>>(w, x_q8, y_f32, n_out, n_in, T);
    }
}

// Non-negative shifted-u8 [0, 255] activation linear (Dense FFN w2 & Shared Expert w2 after ClampedReLU2).
inline void nc_q8_soa64_linear_u8(
    const void* w_soa64, const NcQ8Act* x_u8, float* y_f32,
    int n_out, int n_in, int T, hipStream_t st) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) return;
    const auto* w = reinterpret_cast<const uint8_t*>(w_soa64);
    if (T <= 8) {
        switch (T) {
            case 1: detail::launch_q8_soa64_u8_1_t<1>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 2: detail::launch_q8_soa64_u8_1_t<2>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 3: detail::launch_q8_soa64_u8_1_t<3>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 4: detail::launch_q8_soa64_u8_1_t<4>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 5: detail::launch_q8_soa64_u8_1_t<5>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 6: detail::launch_q8_soa64_u8_1_t<6>(w, x_u8, y_f32, n_out, n_in, st); break;
            case 7: detail::launch_q8_soa64_u8_1_t<7>(w, x_u8, y_f32, n_out, n_in, st); break;
            default: detail::launch_q8_soa64_u8_1_t<8>(w, x_u8, y_f32, n_out, n_in, st); break;
        }
    } else if (T <= 32) {
        const dim3 grid{unsigned(n_out >> 6), unsigned((T + 31) / 32)};
        nc_q8_soa64_gemm_64x32_kernel<true><<<grid, 128, 0, st>>>(w, x_u8, y_f32, n_out, n_in, T);
    } else {
        const dim3 grid{unsigned(n_out >> 6), unsigned((T + 63) / 64)};
        nc_q8_soa64_gemm_64x64_kernel<true><<<grid, 256, 0, st>>>(w, x_u8, y_f32, n_out, n_in, T);
    }
}

inline void nc_q8_soa64_linear_pair(
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    const NcQ8Act* x_q8, int n_in, int T, hipStream_t st) {
    if (T <= 0) return;
    if (T <= 8) {
        const auto* bw1 = reinterpret_cast<const uint8_t*>(w1);
        const auto* bw2 = reinterpret_cast<const uint8_t*>(w2);
        switch (T) {
            case 1: detail::launch_q8_soa64_pair_t<1>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 2: detail::launch_q8_soa64_pair_t<2>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 3: detail::launch_q8_soa64_pair_t<3>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 4: detail::launch_q8_soa64_pair_t<4>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 5: detail::launch_q8_soa64_pair_t<5>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 6: detail::launch_q8_soa64_pair_t<6>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            case 7: detail::launch_q8_soa64_pair_t<7>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
            default: detail::launch_q8_soa64_pair_t<8>(bw1, y1, n_out1, bw2, y2, n_out2, x_q8, n_in, st); break;
        }
    } else {
        nc_q8_soa64_linear(w1, x_q8, y1, n_out1, n_in, T, st);
        nc_q8_soa64_linear(w2, x_q8, y2, n_out2, n_in, T, st);
    }
}

inline void nc_q8_soa64_linear_triple(
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    const void* w3, float* y3, int n_out3,
    const NcQ8Act* x_q8, int n_in, int T, hipStream_t st) {
    if (T <= 0) return;
    if (T <= 8) {
        const auto* bw1 = reinterpret_cast<const uint8_t*>(w1);
        const auto* bw2 = reinterpret_cast<const uint8_t*>(w2);
        const auto* bw3 = reinterpret_cast<const uint8_t*>(w3);
        switch (T) {
            case 1: detail::launch_q8_soa64_triple_t<1>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 2: detail::launch_q8_soa64_triple_t<2>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 3: detail::launch_q8_soa64_triple_t<3>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 4: detail::launch_q8_soa64_triple_t<4>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 5: detail::launch_q8_soa64_triple_t<5>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 6: detail::launch_q8_soa64_triple_t<6>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            case 7: detail::launch_q8_soa64_triple_t<7>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
            default: detail::launch_q8_soa64_triple_t<8>(bw1, y1, n_out1, bw2, y2, n_out2, bw3, y3, n_out3, x_q8, n_in, st); break;
        }
    } else {
        nc_q8_soa64_linear(w1, x_q8, y1, n_out1, n_in, T, st);
        nc_q8_soa64_linear(w2, x_q8, y2, n_out2, n_in, T, st);
        nc_q8_soa64_linear(w3, x_q8, y3, n_out3, n_in, T, st);
    }
}

// ============================================================================
// 4. Wave64 0-Spill BF16 GEMV/MMVQ (T = 1..8) + Tiled BF16xF32 Prefill (T > 8)
//    Covers w_beta [72, 3072], w_decay [24, 3072], wo_gate [1536, 3072],
//    gate [512, 3072], routed_expert_down_proj [768, 3072],
//    routed_expert_up_proj [3072, 768], indexer wk/weights_proj.
// ============================================================================
template <int NT>
__device__ __forceinline__ void nc_bf16_eval_half_r1(
    uint32_t w01, uint32_t w23, const float* __restrict__ x, int64_t ldx, int xoff, float (&acc)[NT]) {
    const float f0 = __uint_as_float(w01 << 16);
    const float f1 = __uint_as_float(w01 & 0xffff0000u);
    const float f2 = __uint_as_float(w23 << 16);
    const float f3 = __uint_as_float(w23 & 0xffff0000u);
    constexpr int B = (NT <= 4) ? NT : 4;
    float4 xa[B];
#pragma unroll
    for (int k = 0; k < B; ++k) xa[k] = *reinterpret_cast<const float4*>(x + std::size_t(k) * std::size_t(ldx) + xoff);
#pragma unroll
    for (int k = 0; k < B; ++k) {
        float a = acc[k];
        a = fmaf(f0, xa[k].x, a); a = fmaf(f1, xa[k].y, a);
        a = fmaf(f2, xa[k].z, a); a = fmaf(f3, xa[k].w, a);
        acc[k] = a;
    }
    if constexpr (NT > 4) {
        float4 xb[NT - 4];
#pragma unroll
        for (int k = 4; k < NT; ++k) xb[k - 4] = *reinterpret_cast<const float4*>(x + std::size_t(k) * std::size_t(ldx) + xoff);
#pragma unroll
        for (int k = 4; k < NT; ++k) {
            float a = acc[k];
            a = fmaf(f0, xb[k - 4].x, a); a = fmaf(f1, xb[k - 4].y, a);
            a = fmaf(f2, xb[k - 4].z, a); a = fmaf(f3, xb[k - 4].w, a);
            acc[k] = a;
        }
    }
}

template <int NT, int RPB, int NW, bool AUX>
__launch_bounds__(64 * NW, (NW == 4) ? 2 : 4)
__global__ void nc_bf16_mmvq_w64_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1, int n_out1, int b1,
    const uint16_t* __restrict__ w2, float* __restrict__ y2, int64_t ldy2, int n_out2,
    int n_in) {
    __shared__ float s_part[(NW > 1) ? NW : 1][RPB * NT];

    const int tid  = int(threadIdx.x);
    const int l    = tid & 63;
    const int w_id = (NW > 1) ? nc_readfirstlane_i32(tid >> 6) : 0;

    int bx = int(blockIdx.x);
    const uint16_t* w = w1;
    float* y = y1;
    int64_t ldy = ldy1;
    int n_out = n_out1;
    if constexpr (AUX) {
        if (bx >= b1) {
            bx -= b1;
            w = w2; y = y2; ldy = ldy2; n_out = n_out2;
        }
    }

    const int row0 = bx * RPB;
    const int n8   = n_in >> 3;
    const int step = NW * 64;

    if constexpr (RPB == 1) {
        NcGPtr wbase = nc_u_gptr(w + std::size_t(row0) * std::size_t(n_in));
        float acc[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

        for (int j = w_id * 64 + l; j < n8; j += step) {
            const NcU32x4a4 wv = nc_nt_load_u32x4a4(wbase, uint32_t(j) * 16u);
            nc_bf16_eval_half_r1<NT>(wv[0], wv[1], x, ldx, j * 8,     acc);
            nc_bf16_eval_half_r1<NT>(wv[2], wv[3], x, ldx, j * 8 + 4, acc);
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float ws = nc_wave_sum64_dpp(acc[k]);
            if constexpr (NW == 1) {
                if (l == 0) y[std::size_t(k) * std::size_t(ldy) + row0] = ws;
            } else {
                if (l == 0) s_part[w_id][k] = ws;
            }
        }
        if constexpr (NW > 1) {
            __syncthreads();
            if (w_id == 0 && l < NT) {
                float s = s_part[0][l];
#pragma unroll
                for (int w_i = 1; w_i < NW; ++w_i) s += s_part[w_i][l];
                y[std::size_t(l) * std::size_t(ldy) + row0] = s;
            }
        }
    } else {
        NcGPtr wbase[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int rr = (row0 + r < n_out) ? (row0 + r) : row0;
            wbase[r] = nc_u_gptr(w + std::size_t(rr) * std::size_t(n_in));
        }
        float acc[RPB][NT];
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

        for (int j = w_id * 64 + l; j < n8; j += step) {
            const int xoff = j * 8;
            constexpr int B = (NT <= 4) ? NT : 4;
            float4 xa[B], xb[B];
#pragma unroll
            for (int k = 0; k < B; ++k) {
                const float* xk = x + std::size_t(k) * std::size_t(ldx) + xoff;
                xa[k] = *reinterpret_cast<const float4*>(xk);
                xb[k] = *reinterpret_cast<const float4*>(xk + 4);
            }
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const NcU32x4a4 wv = nc_nt_load_u32x4a4(wbase[r], uint32_t(j) * 16u);
                const float f0 = __uint_as_float(wv[0] << 16);
                const float f1 = __uint_as_float(wv[0] & 0xffff0000u);
                const float f2 = __uint_as_float(wv[1] << 16);
                const float f3 = __uint_as_float(wv[1] & 0xffff0000u);
                const float f4 = __uint_as_float(wv[2] << 16);
                const float f5 = __uint_as_float(wv[2] & 0xffff0000u);
                const float f6 = __uint_as_float(wv[3] << 16);
                const float f7 = __uint_as_float(wv[3] & 0xffff0000u);
#pragma unroll
                for (int k = 0; k < B; ++k) {
                    float a = acc[r][k];
                    a = fmaf(f0, xa[k].x, a); a = fmaf(f1, xa[k].y, a);
                    a = fmaf(f2, xa[k].z, a); a = fmaf(f3, xa[k].w, a);
                    a = fmaf(f4, xb[k].x, a); a = fmaf(f5, xb[k].y, a);
                    a = fmaf(f6, xb[k].z, a); a = fmaf(f7, xb[k].w, a);
                    acc[r][k] = a;
                }
                if constexpr (NT > 4) {
#pragma unroll
                    for (int k = 4; k < NT; ++k) {
                        const float* xk = x + std::size_t(k) * std::size_t(ldx) + xoff;
                        const float4 ca = *reinterpret_cast<const float4*>(xk);
                        const float4 cb = *reinterpret_cast<const float4*>(xk + 4);
                        float a = acc[r][k];
                        a = fmaf(f0, ca.x, a); a = fmaf(f1, ca.y, a);
                        a = fmaf(f2, ca.z, a); a = fmaf(f3, ca.w, a);
                        a = fmaf(f4, cb.x, a); a = fmaf(f5, cb.y, a);
                        a = fmaf(f6, cb.z, a); a = fmaf(f7, cb.w, a);
                        acc[r][k] = a;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float ws = nc_wave_sum64_dpp(acc[r][k]);
                if constexpr (NW == 1) {
                    if (l == 0 && row0 + r < n_out) y[std::size_t(k) * std::size_t(ldy) + row0 + r] = ws;
                } else {
                    if (l == 0) s_part[w_id][r * NT + k] = ws;
                }
            }
        }
        if constexpr (NW > 1) {
            __syncthreads();
            if (w_id == 0 && l < RPB * NT) {
                float s = s_part[0][l];
#pragma unroll
                for (int w_i = 1; w_i < NW; ++w_i) s += s_part[w_i][l];
                const int r = l / NT;
                const int k = l - r * NT;
                if (row0 + r < n_out) y[std::size_t(k) * std::size_t(ldy) + row0 + r] = s;
            }
        }
    }
}

// 0-spill tiled BF16 x F32 -> F32 GEMM (BM=64, BN=64, BK=16, 256T, 8.7 KB LDS) for T > 8.
// Exact FP32 compute, handles arbitrary n_out (including 4, 24, 72, 128, 512, 768, 1536, 3072) & T.
__launch_bounds__(256, 2)
__global__ void nc_bf16_gemm_64x64_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x, int64_t ldx,
    float* __restrict__ y, int64_t ldy,
    int n_out, int n_in, int T) {
    __shared__ float sW[2][64][17]; // 64 x 17 floats = 4,352 B (stride 17 -> 0 bank conflicts)
    __shared__ float sX[2][64][17]; // 64 x 17 floats = 4,352 B -> total 17,408 B double-buffered

    const int m_base = int(blockIdx.x) * 64;
    const int t_base = int(blockIdx.y) * 64;
    const int tid    = int(threadIdx.x);
    const int tm     = tid & 15; // 0..15 -> rows m_base + tm + {0,16,32,48}
    const int tn     = tid >> 4; // 0..15 -> toks t_base + tn + {0,16,32,48}

    // Load mapping: 256 threads load 64x16 elements = 1024 floats -> 4 floats/thread!
    const int lr  = tid >> 2;        // 0..63 row/tok index
    const int lc4 = (tid & 3) * 4;   // 0, 4, 8, 12 col offset
    const int w_row = m_base + lr;
    const int x_tok = t_base + lr;
    const bool w_ok = (w_row < n_out);
    const bool x_ok = (x_tok < T);

    auto load_tile = [&](int k0, int stg) {
        if (w_ok && k0 + lc4 + 3 < n_in) {
            const uint2 wb = *reinterpret_cast<const uint2*>(w + std::size_t(w_row) * std::size_t(n_in) + k0 + lc4);
            sW[stg][lr][lc4 + 0] = __uint_as_float(wb.x << 16);
            sW[stg][lr][lc4 + 1] = __uint_as_float(wb.x & 0xffff0000u);
            sW[stg][lr][lc4 + 2] = __uint_as_float(wb.y << 16);
            sW[stg][lr][lc4 + 3] = __uint_as_float(wb.y & 0xffff0000u);
        } else {
            for (int c = 0; c < 4; ++c) {
                sW[stg][lr][lc4 + c] = (w_ok && (k0 + lc4 + c < n_in))
                    ? nc_bf16_to_f32(w[std::size_t(w_row) * std::size_t(n_in) + k0 + lc4 + c]) : 0.0f;
            }
        }
        if (x_ok && k0 + lc4 + 3 < n_in) {
            const float4 xv = *reinterpret_cast<const float4*>(x + std::size_t(x_tok) * std::size_t(ldx) + k0 + lc4);
            sX[stg][lr][lc4 + 0] = xv.x;
            sX[stg][lr][lc4 + 1] = xv.y;
            sX[stg][lr][lc4 + 2] = xv.z;
            sX[stg][lr][lc4 + 3] = xv.w;
        } else {
            for (int c = 0; c < 4; ++c) {
                sX[stg][lr][lc4 + c] = (x_ok && (k0 + lc4 + c < n_in))
                    ? x[std::size_t(x_tok) * std::size_t(ldx) + k0 + lc4 + c] : 0.0f;
            }
        }
    };

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int n_tiles = (n_in + 15) >> 4;
    if (n_tiles > 0) {
        load_tile(0, 0);
        __syncthreads();
    }

#pragma nounroll
    for (int kt = 0; kt < n_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_tiles) load_tile((kt + 1) * 16, nxt);

#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w0 = sW[cur][tm +  0][k], w1 = sW[cur][tm + 16][k];
            const float w2 = sW[cur][tm + 32][k], w3 = sW[cur][tm + 48][k];
            const float x0 = sX[cur][tn +  0][k], x1 = sX[cur][tn + 16][k];
            const float x2 = sX[cur][tn + 32][k], x3 = sX[cur][tn + 48][k];
            acc[0][0] = fmaf(w0, x0, acc[0][0]); acc[0][1] = fmaf(w0, x1, acc[0][1]);
            acc[0][2] = fmaf(w0, x2, acc[0][2]); acc[0][3] = fmaf(w0, x3, acc[0][3]);
            acc[1][0] = fmaf(w1, x0, acc[1][0]); acc[1][1] = fmaf(w1, x1, acc[1][1]);
            acc[1][2] = fmaf(w1, x2, acc[1][2]); acc[1][3] = fmaf(w1, x3, acc[1][3]);
            acc[2][0] = fmaf(w2, x0, acc[2][0]); acc[2][1] = fmaf(w2, x1, acc[2][1]);
            acc[2][2] = fmaf(w2, x2, acc[2][2]); acc[2][3] = fmaf(w2, x3, acc[2][3]);
            acc[3][0] = fmaf(w3, x0, acc[3][0]); acc[3][1] = fmaf(w3, x1, acc[3][1]);
            acc[3][2] = fmaf(w3, x2, acc[3][2]); acc[3][3] = fmaf(w3, x3, acc[3][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = t_base + tn + j * 16;
        if (tok < T) {
            float* yt = y + std::size_t(tok) * std::size_t(ldy);
            if (m_base + tm +  0 < n_out) yt[m_base + tm +  0] = acc[0][j];
            if (m_base + tm + 16 < n_out) yt[m_base + tm + 16] = acc[1][j];
            if (m_base + tm + 32 < n_out) yt[m_base + tm + 32] = acc[2][j];
            if (m_base + tm + 48 < n_out) yt[m_base + tm + 48] = acc[3][j];
        }
    }
}

namespace detail {

template <int RPB, int NW, bool AUX>
inline void launch_bf16_mmvq_cfg(
    const float* x, int64_t ldx,
    const uint16_t* w1, float* y1, int64_t ldy1, int n_out1,
    const uint16_t* w2, float* y2, int64_t ldy2, int n_out2,
    int n_in, int T, hipStream_t st) {
    const int b1 = (n_out1 + RPB - 1) / RPB;
    const int b2 = AUX ? ((n_out2 + RPB - 1) / RPB) : 0;
    const unsigned grid = unsigned(b1 + b2);
    const unsigned blk  = unsigned(64 * NW);
    if constexpr (RPB == 4) {
        switch (T) {
            case 2: nc_bf16_mmvq_w64_kernel<2, 4, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 3: nc_bf16_mmvq_w64_kernel<3, 4, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            default: nc_bf16_mmvq_w64_kernel<4, 4, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
        }
    } else {
        switch (T) {
            case 1: nc_bf16_mmvq_w64_kernel<1, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 2: nc_bf16_mmvq_w64_kernel<2, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 3: nc_bf16_mmvq_w64_kernel<3, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 4: nc_bf16_mmvq_w64_kernel<4, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 5: nc_bf16_mmvq_w64_kernel<5, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 6: nc_bf16_mmvq_w64_kernel<6, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            case 7: nc_bf16_mmvq_w64_kernel<7, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
            default: nc_bf16_mmvq_w64_kernel<8, RPB, NW, AUX><<<grid, blk, 0, st>>>(x, ldx, w1, y1, ldy1, n_out1, b1, w2, y2, ldy2, n_out2, n_in); break;
        }
    }
}

} // namespace detail

inline void nc_bf16_linear(
    const uint16_t* w_bf16, const float* x_f32, float* y_f32,
    int n_out, int n_in, int T, hipStream_t st, int64_t ldx = -1, int64_t ldy = -1) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) return;
    if (ldx < 0) ldx = n_in;
    if (ldy < 0) ldy = n_out;
    if (T <= 8) {
        const int n8 = n_in >> 3;
        if (T >= 2 && T <= 4 && n_out >= 512 && n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<4, 2, false>(x_f32, ldx, w_bf16, y_f32, ldy, n_out, nullptr, nullptr, 0, 0, n_in, T, st);
        } else if (T >= 2 && n_out >= 384 && n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<2, 2, false>(x_f32, ldx, w_bf16, y_f32, ldy, n_out, nullptr, nullptr, 0, 0, n_in, T, st);
        } else if (n8 >= 256 && n_out <= 384) {
            detail::launch_bf16_mmvq_cfg<1, 4, false>(x_f32, ldx, w_bf16, y_f32, ldy, n_out, nullptr, nullptr, 0, 0, n_in, T, st);
        } else if (n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<1, 2, false>(x_f32, ldx, w_bf16, y_f32, ldy, n_out, nullptr, nullptr, 0, 0, n_in, T, st);
        } else {
            detail::launch_bf16_mmvq_cfg<1, 1, false>(x_f32, ldx, w_bf16, y_f32, ldy, n_out, nullptr, nullptr, 0, 0, n_in, T, st);
        }
    } else {
        const dim3 grid{unsigned((n_out + 63) / 64), unsigned((T + 63) / 64)};
        nc_bf16_gemm_64x64_kernel<<<grid, 256, 0, st>>>(w_bf16, x_f32, ldx, y_f32, ldy, n_out, n_in, T);
    }
}

inline void nc_bf16_linear_pair(
    const uint16_t* w1, float* y1, int n_out1,
    const uint16_t* w2, float* y2, int n_out2,
    const float* x_f32, int n_in, int T, hipStream_t st,
    int64_t ldx = -1, int64_t ldy1 = -1, int64_t ldy2 = -1) {
    if (T <= 0) return;
    if (ldx  < 0) ldx  = n_in;
    if (ldy1 < 0) ldy1 = n_out1;
    if (ldy2 < 0) ldy2 = n_out2;
    if (T <= 8) {
        const int n8 = n_in >> 3;
        const int tot = n_out1 + n_out2;
        if (T >= 2 && T <= 4 && tot >= 512 && n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<4, 2, true>(x_f32, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, T, st);
        } else if (T >= 2 && tot >= 384 && n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<2, 2, true>(x_f32, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, T, st);
        } else if (n8 >= 256 && tot <= 384) {
            detail::launch_bf16_mmvq_cfg<1, 4, true>(x_f32, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, T, st);
        } else if (n8 >= 96) {
            detail::launch_bf16_mmvq_cfg<1, 2, true>(x_f32, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, T, st);
        } else {
            detail::launch_bf16_mmvq_cfg<1, 1, true>(x_f32, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, T, st);
        }
    } else {
        nc_bf16_linear(w1, x_f32, y1, n_out1, n_in, T, st, ldx, ldy1);
        nc_bf16_linear(w2, x_f32, y2, n_out2, n_in, T, st, ldx, ldy2);
    }
}

// Optional rocBLAS BF16-weight Prefill GEMM helper (dequant/convert x F32->BF16 + rocblas_gemm_ex -> F32).
#if defined(NC_HAVE_ROCBLAS)
__launch_bounds__(256, 4)
__global__ void nc_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = nc_f32_to_bf16(src[i]);
}

inline bool nc_bf16_linear_rocblas(
    const uint16_t* w_bf16, const float* x_f32, uint16_t* x_bf16_scratch, float* y_f32,
    int n_out, int n_in, int T, hipStream_t st) {
    if (T <= 0 || !x_bf16_scratch) return false;
    const int64_t nx = int64_t(T) * n_in;
    nc_f32_to_bf16_kernel<<<unsigned((nx + 255) / 256), 256, 0, st>>>(x_f32, x_bf16_scratch, nx);
    // Row-major Y[T, n_out] = X[T, n_in] @ W[n_out, n_in]^T
    // In column-major: Y^T[n_out, T] = W^T^T[n_out, n_in] @ X^T[n_in, T] => C(n_out, T) = A^T(n_out, n_in) * B(n_in, T)
    const float alpha = 1.0f, beta = 0.0f;
    rocblas_status rs = rocblas_gemm_ex(
        nc_get_rocblas(st),
        rocblas_operation_transpose, rocblas_operation_none,
        n_out, T, n_in,
        &alpha,
        w_bf16, rocblas_datatype_bf16_r, n_in,
        x_bf16_scratch, rocblas_datatype_bf16_r, n_in,
        &beta,
        y_f32, rocblas_datatype_f32_r, n_out,
        y_f32, rocblas_datatype_f32_r, n_out,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return rs == rocblas_status_success;
}
#endif

// ============================================================================
// 5. LM Head (Q8_0 SoA64 OR Native BF16 [262144, 3072] -> FP32) + GPU Argmax
// ============================================================================
inline void nc_lm_head_q8_soa64(
    const void* lm_head_soa64, const NcQ8Act* x_q8, float* logits_f32,
    int T, int vocab_size, int dim, hipStream_t st) {
    nc_q8_soa64_linear(lm_head_soa64, x_q8, logits_f32, vocab_size, dim, T, st);
}

// Dedicated 0-LDS, 0-barrier Wave64 BF16 LM Head kernel for T=1 (865+ GB/s = 98.7% HBM2!).
template <int RPB>
__launch_bounds__(64, 4)
__global__ void nc_bf16_lm_head_t1_w64_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_out, int n_in) {
    const int l    = int(threadIdx.x); // 0..63
    const int row0 = int(blockIdx.x) * RPB;
    const int n8   = n_in >> 3;

    NcGPtr wbase[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : row0;
        wbase[r] = nc_u_gptr(w + std::size_t(rr) * std::size_t(n_in));
    }

    float acc[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) acc[r] = 0.0f;

    for (int j = l; j < n8; j += 64) {
        NcU32x4a4 wv[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            wv[r] = nc_nt_load_u32x4a4(wbase[r], uint32_t(j) * 16u);
        }
        const int xoff = j * 8;
        const float4 xa = *reinterpret_cast<const float4*>(x + xoff);
        const float4 xb = *reinterpret_cast<const float4*>(x + xoff + 4);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            float a = acc[r];
            a = fmaf(__uint_as_float(wv[r][0] << 16),        xa.x, a);
            a = fmaf(__uint_as_float(wv[r][0] & 0xffff0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv[r][1] << 16),        xa.z, a);
            a = fmaf(__uint_as_float(wv[r][1] & 0xffff0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv[r][2] << 16),        xb.x, a);
            a = fmaf(__uint_as_float(wv[r][2] & 0xffff0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv[r][3] << 16),        xb.z, a);
            a = fmaf(__uint_as_float(wv[r][3] & 0xffff0000u), xb.w, a);
            acc[r] = a;
        }
    }

#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const float ws = nc_wave_sum64_dpp(acc[r]);
        if (l == 0 && row0 + r < n_out) y[row0 + r] = ws;
    }
}

// Multi-token (T=2..8) LDS-shared BF16 LM Head kernel (`NW=8` waves = 512T, 32 rows/CTA for RPB=4).
// Eliminates L1D/L2 thrashing on x (48 KB for T=4) and unpacks BF16 weights ONCE across all T tokens!
template <int NT, int RPB, int NW>
__launch_bounds__(64 * NW, 2)
__global__ void nc_bf16_lm_head_lds_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x, int64_t ldx,
    float* __restrict__ y, int64_t ldy,
    int n_out, int n_in) {
    static_assert(NW == 8, "NW must be 8 (512 threads) for 512-float coalesced x tile");
    __shared__ float sX[NT][8][65]; // 65 stride -> 0 bank conflicts on all 64-lane reads!

    const int tid  = int(threadIdx.x); // 0..511
    const int l    = tid & 63;         // 0..63
    const int w_id = nc_readfirstlane_i32(tid >> 6); // 0..7
    const int row0 = (int(blockIdx.x) * NW + w_id) * RPB;
    const int n8   = n_in >> 3;

    NcGPtr wbase[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const int rr = (row0 + r < n_out) ? (row0 + r) : 0;
        wbase[r] = nc_u_gptr(w + std::size_t(rr) * std::size_t(n_in));
    }

    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

    const int s_col = tid & 7;
    const int s_ln  = tid >> 3; // 0..63
    for (int j0 = 0; j0 < n8; j0 += 64) {
        // Cooperatively load 512 coalesced floats per token into LDS (shared across 8*RPB rows!)
        const int xcol = j0 * 8 + tid;
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            sX[k][s_col][s_ln] = (xcol < n_in) ? x[std::size_t(k) * std::size_t(ldx) + xcol] : 0.0f;
        }
        __syncthreads();

        const int j = j0 + l;
        if (j < n8) {
            NcU32x4a4 wv[RPB];
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                wv[r] = nc_nt_load_u32x4a4(wbase[r], uint32_t(j) * 16u);
            }
            // Unpack each row's 8 BF16 weights ONCE, then FMA across all NT tokens from 0-conflict LDS!
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const float f0 = __uint_as_float(wv[r][0] << 16);
                const float f1 = __uint_as_float(wv[r][0] & 0xffff0000u);
                const float f2 = __uint_as_float(wv[r][1] << 16);
                const float f3 = __uint_as_float(wv[r][1] & 0xffff0000u);
                const float f4 = __uint_as_float(wv[r][2] << 16);
                const float f5 = __uint_as_float(wv[r][2] & 0xffff0000u);
                const float f6 = __uint_as_float(wv[r][3] << 16);
                const float f7 = __uint_as_float(wv[r][3] & 0xffff0000u);
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float a = acc[r][k];
                    a = fmaf(f0, sX[k][0][l], a);
                    a = fmaf(f1, sX[k][1][l], a);
                    a = fmaf(f2, sX[k][2][l], a);
                    a = fmaf(f3, sX[k][3][l], a);
                    a = fmaf(f4, sX[k][4][l], a);
                    a = fmaf(f5, sX[k][5][l], a);
                    a = fmaf(f6, sX[k][6][l], a);
                    a = fmaf(f7, sX[k][7][l], a);
                    acc[r][k] = a;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float ws = nc_wave_sum64_dpp(acc[r][k]);
            if (l == 0 && row0 + r < n_out) {
                y[std::size_t(k) * std::size_t(ldy) + row0 + r] = ws;
            }
        }
    }
}

inline void nc_lm_head_bf16(
    const uint16_t* lm_head_bf16, const float* x_f32, float* logits_f32,
    int T, int vocab_size, int dim, hipStream_t st) {
    if (T <= 0 || vocab_size <= 0 || dim <= 0) return;
    if (T == 1) {
        const unsigned grid = unsigned((vocab_size + 3) / 4);
        nc_bf16_lm_head_t1_w64_kernel<4><<<grid, 64, 0, st>>>(lm_head_bf16, x_f32, logits_f32, vocab_size, dim);
    } else if (T <= 4) {
        const unsigned grid = unsigned((vocab_size + 31) / 32);
        switch (T) {
            case 2: nc_bf16_lm_head_lds_kernel<2, 4, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
            case 3: nc_bf16_lm_head_lds_kernel<3, 4, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
            default: nc_bf16_lm_head_lds_kernel<4, 4, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
        }
    } else if (T <= 8) {
        const unsigned grid = unsigned((vocab_size + 15) / 16);
        switch (T) {
            case 5: nc_bf16_lm_head_lds_kernel<5, 2, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
            case 6: nc_bf16_lm_head_lds_kernel<6, 2, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
            case 7: nc_bf16_lm_head_lds_kernel<7, 2, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
            default: nc_bf16_lm_head_lds_kernel<8, 2, 8><<<grid, 512, 0, st>>>(lm_head_bf16, x_f32, dim, logits_f32, vocab_size, vocab_size, dim); break;
        }
    } else {
        nc_bf16_linear(lm_head_bf16, x_f32, logits_f32, vocab_size, dim, T, st);
    }
}

// 2-Stage 0-Spill Wave64 DPP Argmax over vocab_size (supports batched T rows).
// Scratch required: T * 256 * (sizeof(float) + sizeof(int32_t)) bytes (= 2 KiB * T).
__launch_bounds__(256, 4)
__global__ void nc_argmax_stage1_kernel(
    const float* __restrict__ logits, int vocab_size,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
    __shared__ float   s_val[4];
    __shared__ int32_t s_idx[4];

    const int t   = int(blockIdx.y);
    const int bid = int(blockIdx.x); // 0..255
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);

    const float* row = logits + std::size_t(t) * std::size_t(vocab_size);
    const int stride = 256 * 256;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    for (int idx = bid * 256 + tid; idx < vocab_size; idx += stride) {
        const float v = row[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    // Wave64 max value via DPP, then deterministic lowest-index tiebreak via ballot!
    const float wmax = nc_wave_max64_dpp(best_v);
    const uint64_t mask = __ballot(best_v == wmax);
    const int win_lane = __ffsll(static_cast<long long>(mask)) - 1;
    const int win_idx = __builtin_amdgcn_readlane(best_i, win_lane);

    if (l == 0) {
        s_val[w] = wmax;
        s_idx[w] = win_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
#pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (s_val[k] > bv || (s_val[k] == bv && s_idx[k] < bi)) {
                bv = s_val[k];
                bi = s_idx[k];
            }
        }
        part_val[t * 256 + bid] = bv;
        part_idx[t * 256 + bid] = bi;
    }
}

__launch_bounds__(256, 4)
__global__ void nc_argmax_stage2_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ out_idx, float* __restrict__ out_val) {
    __shared__ float   s_val[4];
    __shared__ int32_t s_idx[4];

    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);

    const float   v = part_val[t * 256 + tid];
    const int32_t i = part_idx[t * 256 + tid];

    const float wmax = nc_wave_max64_dpp(v);
    const uint64_t mask = __ballot(v == wmax);
    // Find lowest global index among tied lanes
    int32_t win_idx = 0x7fffffff;
    if (v == wmax) win_idx = i;
    // Simple wave min on win_idx using readlane over set bits (at most 1-2 bits normally)
    const int first_lane = __ffsll(static_cast<long long>(mask)) - 1;
    int32_t best_i = __builtin_amdgcn_readlane(win_idx, first_lane);
    uint64_t rem = mask & ~(uint64_t(1) << first_lane);
    while (rem) {
        const int ln = __ffsll(static_cast<long long>(rem)) - 1;
        const int32_t cand = __builtin_amdgcn_readlane(win_idx, ln);
        if (cand < best_i) best_i = cand;
        rem &= (rem - 1);
    }

    if (l == 0) {
        s_val[w] = wmax;
        s_idx[w] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
#pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (s_val[k] > bv || (s_val[k] == bv && s_idx[k] < bi)) {
                bv = s_val[k];
                bi = s_idx[k];
            }
        }
        out_idx[t] = bi;
        if (out_val) out_val[t] = bv;
    }
}

inline std::size_t nc_argmax_scratch_bytes(int max_T) {
    return std::size_t(max_T) * 256u * (sizeof(float) + sizeof(int32_t));
}

inline void nc_argmax_f32_batch(
    const float* logits, int T, int vocab_size,
    int32_t* out_idx, float* out_val, void* scratch, hipStream_t st) {
    if (T <= 0 || vocab_size <= 0) return;
    auto* pval = reinterpret_cast<float*>(scratch);
    auto* pidx = reinterpret_cast<int32_t*>(pval + std::size_t(T) * 256u);
    nc_argmax_stage1_kernel<<<dim3(256u, unsigned(T)), 256, 0, st>>>(logits, vocab_size, pval, pidx);
    nc_argmax_stage2_kernel<<<unsigned(T), 256, 0, st>>>(pval, pidx, out_idx, out_val);
}

// GPU softmax + temperature + min_p filter (for fast sampling & block verification!).
__launch_bounds__(256, 4)
__global__ void nc_softmax_temp_minp_stage1_kernel(
    const float* __restrict__ logits, int vocab_size, float inv_temp,
    const float* __restrict__ row_max, float* __restrict__ probs,
    float* __restrict__ block_sums) {
    __shared__ float s_wsum[4];
    const int bid = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);
    const float m = row_max[0];
    const int stride = 256 * 256;
    float s = 0.0f;
    for (int i = bid * 256 + tid; i < vocab_size; i += stride) {
        const float p = expf((logits[i] - m) * inv_temp);
        probs[i] = p;
        s += p;
    }
    const float ws = nc_wave_sum64_dpp(s);
    if (l == 0) s_wsum[w] = ws;
    __syncthreads();
    if (tid == 0) {
        block_sums[bid] = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    }
}

__launch_bounds__(256, 4)
__global__ void nc_softmax_sum_reduce_kernel(const float* __restrict__ block_sums, float* __restrict__ inv_sum) {
    __shared__ float s_wsum[4];
    const int tid = int(threadIdx.x);
    const int l   = tid & 63;
    const int w   = nc_readfirstlane_i32(tid >> 6);
    const float ws = nc_wave_sum64_dpp(block_sums[tid]);
    if (l == 0) s_wsum[w] = ws;
    __syncthreads();
    if (tid == 0) {
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        inv_sum[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

__launch_bounds__(256, 4)
__global__ void nc_softmax_norm_minp_kernel(
    float* __restrict__ probs, int vocab_size,
    const float* __restrict__ inv_sum, float min_p,
    int32_t* __restrict__ kept_count, int32_t* __restrict__ kept_ids, float* __restrict__ kept_probs) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= vocab_size) return;
    // Note: max unnormalized exp is exp(0) == 1.0, so max_prob == inv_sum[0]!
    const float isum = inv_sum[0];
    const float p = probs[idx] * isum;
    const float thresh = min_p * isum; // min_p * max_p
    const bool keep = (p >= thresh) && (p > 0.0f);
    probs[idx] = keep ? p : 0.0f;
    if (kept_count && keep) {
        const int pos = atomicAdd(kept_count, 1);
        kept_ids[pos]   = idx;
        kept_probs[pos] = p;
    }
}

// Sampling parameters (official NemoChonk defaults: temp=1.0, top_p=1.0, min_p=0.005).
struct NcSampleParams {
    float    temperature     = 1.0f;
    float    top_p           = 1.0f;
    int      top_k           = 0;
    float    min_p           = 0.005f;
    float    penalty_repeat  = 1.0f;
    float    penalty_freq    = 0.0f;
    float    penalty_present = 0.0f;
    uint64_t seed            = 42ull;
};

// Deterministic SplitMix64 uniform [0, 1) draw.
inline float nc_prng_uniform01(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return float(z >> 40) * (1.0f / 16777216.0f);
}

// Host deterministic sampler over FP32 logits (supports greedy, temp, min_p, top_k, top_p, penalties).
inline int32_t nc_sample_logits_host(
    std::vector<float>& logits,
    const NcSampleParams& sp,
    uint64_t& rng_state,
    const int32_t* recent_tokens = nullptr,
    int num_recent = 0) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) return 0;

    // 1. Optional penalties
    if (recent_tokens && num_recent > 0 &&
        (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f)) {
        std::vector<int32_t> sorted(recent_tokens, recent_tokens + num_recent);
        std::sort(sorted.begin(), sorted.end());
        for (int i = 0; i < num_recent; ) {
            const int32_t tok = sorted[i];
            int cnt = 1;
            while (i + cnt < num_recent && sorted[i + cnt] == tok) ++cnt;
            i += cnt;
            if (tok >= 0 && tok < V) {
                float& l = logits[tok];
                if (sp.penalty_repeat != 1.0f) {
                    l = (l > 0.0f) ? (l / sp.penalty_repeat) : (l * sp.penalty_repeat);
                }
                l -= sp.penalty_freq * float(cnt) + sp.penalty_present;
            }
        }
    }

    // 2. Greedy
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    // 3. Softmax with temperature
    float max_l = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
    const float inv_t = 1.0f / sp.temperature;
    const float min_logit_thresh = (sp.min_p > 0.0f) ? (max_l + sp.temperature * std::log(sp.min_p)) : -1e30f;

    struct Cand { int32_t id; float p; };
    std::vector<Cand> cands;
    cands.reserve(256);
    double sum_p = 0.0;
    for (int i = 0; i < V; ++i) {
        if (logits[i] >= min_logit_thresh) {
            const float p = std::exp((logits[i] - max_l) * inv_t);
            cands.push_back({i, p});
            sum_p += double(p);
        }
    }
    if (cands.empty()) return 0;

    // 4. Optional top_k and top_p filtering
    const bool need_sort = (sp.top_k > 0 && sp.top_k < int(cands.size())) || (sp.top_p > 0.0f && sp.top_p < 1.0f);
    if (need_sort) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.p != b.p) ? (a.p > b.p) : (a.id < b.id);
        });
        if (sp.top_k > 0 && sp.top_k < int(cands.size())) {
            cands.resize(sp.top_k);
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double total = 0.0;
            for (const auto& c : cands) total += double(c.p);
            double cum = 0.0;
            std::size_t keep = cands.size();
            for (std::size_t i = 0; i < cands.size(); ++i) {
                cum += double(cands[i].p) / total;
                if (cum >= double(sp.top_p)) { keep = i + 1; break; }
            }
            cands.resize(std::max<std::size_t>(1, keep));
        }
        sum_p = 0.0;
        for (const auto& c : cands) sum_p += double(c.p);
    }

    // 5. Multinomial draw
    const double r = double(nc_prng_uniform01(rng_state)) * sum_p;
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += double(c.p);
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

} // namespace nc
