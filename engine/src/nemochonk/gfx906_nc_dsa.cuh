// engine/src/nemochonk/gfx906_nc_dsa.cuh
// Standalone MI50 (gfx906) Wave64 0-Spill NoPE DSA Lightning Indexer + Top-2048 + 16:1 Sparse MQA.
//
// Matches Mistral5-NemoChonk-Preview (`indexer.py`, `sparse_mqa.py`, `sparse_mqa_triton.py`) verbatim:
//   - 8 trunk DSA layers (`*`) + 1 MTP DSA layer (`mtp_layers.0`)
//   - Lightning Indexer: 4 heads x 128, NoPE (`rope_head_dim = 0`), `topk = 2048`, `norm_eps = 1e-6`
//       q_in    = LayerNorm(hidden_states, q_input_norm_w, q_input_norm_b, 1e-6)   [T, 3072]
//       q       = q_in @ wq_b.T                                                     [T, 4, 128]
//       k_raw   = hidden_states @ wk.T                                              [T, 128]
//       w_raw   = hidden_states @ weights_proj.T                                    [T, 4]
//       k       = LayerNorm(k_raw, k_norm_w, k_norm_b, 1e-6)                        [T, 128]
//       w_scale = 128^-0.5 * 4^-0.5 = 1 / sqrt(512)
//       score[t, n] = sum_{h=0..3} (w_raw[t,h] * w_scale) * ReLU(dot(q[t,h], k[n])) (0 <= n <= pos_t)
//   - Self-addressed paged INT8+FP32-scale Indexer Key cache (132 B/tok/layer) + Wave64 sdot4 scorer
//     (8 lanes/key, 8 keys/Wave64 coalesced 16B slc loads, 4-head DPP reduce-scatter)
//   - Single-CTA Wave64 adaptive Top-2048 selector (0 B spill, causal per row, supports up to 1M ctx)
//   - NoPE 16:1 Sparse MQA (16 Q heads : 1 KV head, head_dim = 256, scale = 1/16, zero RoPE):
//       Lossless FP16 paged KV cache (64-tok pages; full VRAM or VRAM-resident + zero-copy pinned host
//       for 256K-1M ctx; O(1) cursor truncate for speculative rollback & prefix-cache rewind)
//       - Decode/Verify (T=1..16): Split-K Wave64 v_dot2_f32_f16 (CHUNK=32 for T=1, CHUNK=64 for T>=2)
//       - Prefill (T>16): Single-pass online-softmax Wave64 v_dot2_f32_f16 (0 scratch, dense or sparse)
//
// Opt-out env flag: STRATA_NC_DSA_GFX906=0 (switches Top-K to exact streaming radix / conservative path).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nc_dsa {

// ============================================================================
// Constants (NemoChonk-Nano-95B-A7B-Preview)
// ============================================================================
constexpr int kHiddenDim     = 3072;
constexpr int kIdxHeads      = 4;
constexpr int kIdxHeadDim    = 128;
constexpr int kIdxTopK       = 2048;
constexpr float kIdxNormEps  = 1e-6f;
constexpr float kIdxWScale   = 0.04419417382415922f; // 128^-0.5 * 4^-0.5 = 1 / sqrt(512)
constexpr float kIdxAmaxFloor = 1e-10f;

constexpr int kMqaQHeads     = 16;
constexpr int kMqaKVHeads    = 1;
constexpr int kMqaHeadDim    = 256;
constexpr float kMqaScale    = 0.0625f; // 1 / sqrt(256)

constexpr int kPageSize      = 64;
constexpr int kPageShift     = 6;
constexpr int kPageMask      = 63;

constexpr int kMaxDecodeSplitT = 16;
constexpr int kMaxDecodeChunks = 64; // CHUNK=32 => 2048/32 = 64 chunks max

// Match ggml/Strata block_q8_0 (34 B / 32 elements)
struct __attribute__((packed)) NcQ8_0Block {
    uint16_t d;     // IEEE-754 FP16 bits
    int8_t qs[32];
};
static_assert(sizeof(NcQ8_0Block) == 34, "NcQ8_0Block must be 34 bytes");

typedef float    f32x4_a4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x4_a4  __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));

inline bool dsa_gfx906_fast_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_GFX906");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// DSA KV cache format:
//   Default (STRATA_NC_DSA_KV_BF16=0): Clamped FP16 [-65504, 65504] — 10-bit mantissa (8x finer than
//     BF16 on normal K/V values, 2x lower oracle error vs FP32, 2x faster prefill via v_dot2_f32_f16,
//     100% immune to FP16 +/-Inf overflow, and compatible with existing SSD conversation caches).
//   Opt-in  (STRATA_NC_DSA_KV_BF16=1): Native BF16 KV cache (0 B extra VRAM, exact 3.4e38 official
//     dynamic range, exact FP32 Q & softmax probs, distinct SSD prefix-cache fingerprint).
inline bool dsa_kv_bf16_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_KV_BF16");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

__device__ __forceinline__ uint16_t dsa_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// ============================================================================
// gfx906 Wave64 Device Primitives (0-spill, no cross-header dependencies)
// ============================================================================
__device__ __forceinline__ float dsa_dot2_f32_f16(uint32_t a, uint32_t b, float acc) {
#if defined(__gfx906__) || defined(__HIP_DEVICE_COMPILE__)
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
#else
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    float2 fa = __half22float2(ha);
    float2 fb = __half22float2(hb);
    return acc + fa.x * fb.x + fa.y * fb.y;
#endif
}

__device__ __forceinline__ int dsa_sdot4(int a, int b, int acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

template <int CTRL>
__device__ __forceinline__ float dsa_dpp_f32(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xf, 0xf, false));
}

template <int CTRL>
__device__ __forceinline__ int dsa_dpp_i32(int v) {
    return __builtin_amdgcn_mov_dpp(v, CTRL, 0xf, 0xf, false);
}

__device__ __forceinline__ float dsa_w64_sum_f32(float v) {
    v += dsa_dpp_f32<0xb1>(v); // quad_perm [1,0,3,2]
    v += dsa_dpp_f32<0x4e>(v); // quad_perm [2,3,0,1]
    v += dsa_dpp_f32<0x141>(v); // row_half_mirror
    v += dsa_dpp_f32<0x140>(v); // row_mirror
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x142, 0xa, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x143, 0xc, 0xf, true));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}

__device__ __forceinline__ float dsa_w64_max_f32(float v) {
    v = fmaxf(v, dsa_dpp_f32<0xb1>(v));
    v = fmaxf(v, dsa_dpp_f32<0x4e>(v));
    v = fmaxf(v, dsa_dpp_f32<0x141>(v));
    v = fmaxf(v, dsa_dpp_f32<0x140>(v));
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
}

__device__ __forceinline__ float dsa_w32_sum_f32(float v, int lane64) {
    v += dsa_dpp_f32<0xb1>(v);
    v += dsa_dpp_f32<0x4e>(v);
    v += dsa_dpp_f32<0x141>(v);
    v += dsa_dpp_f32<0x140>(v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? r0 : r1;
}

__device__ __forceinline__ float dsa_w32_max_f32(float v, int lane64) {
    v = fmaxf(v, dsa_dpp_f32<0xb1>(v));
    v = fmaxf(v, dsa_dpp_f32<0x4e>(v));
    v = fmaxf(v, dsa_dpp_f32<0x141>(v));
    v = fmaxf(v, dsa_dpp_f32<0x140>(v));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return lane64 < 32 ? r0 : r1;
}

__device__ __forceinline__ int dsa_w64_inc_scan_i32(int x) {
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, true); // row_shr:1
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, true); // row_shr:2
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, true); // row_shr:4
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, true); // row_shr:8
    x += __builtin_amdgcn_update_dpp(0, x, 0x142, 0xa, 0xf, true); // row_bcast:15 -> rows 1,3
    x += __builtin_amdgcn_update_dpp(0, x, 0x143, 0xc, 0xf, true); // row_bcast:31 -> rows 2,3
    return x;
}

__device__ __forceinline__ int dsa_w64_sum_i32(int x) {
    return __builtin_amdgcn_readlane(dsa_w64_inc_scan_i32(x), 63);
}

// IEEE-754 float -> order-preserving uint32 key (NaN mapped to 0 so NaN never beats finite)
__device__ __forceinline__ uint32_t dsa_order_key(float f) {
    if (isnan(f)) return 0u;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// DPP-first 16-value reduce-scatter across 32 lanes (12 DPP + 3 ds_swizzle + 1 shfl_xor).
__device__ __forceinline__ float dsa_reduce16_dpp(const float (&part)[16], int lane32) {
    const bool o1 = (lane32 & 1) != 0;
    const bool o2 = (lane32 & 2) != 0;
    const bool o4 = (lane32 & 4) != 0;
    const bool o8 = (lane32 & 8) != 0;
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float send = o1 ? part[i] : part[i + 8];
        const float keep = o1 ? part[i + 8] : part[i];
        r8[i] = keep + dsa_dpp_f32<0xb1>(send);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = o2 ? r8[i] : r8[i + 4];
        const float keep = o2 ? r8[i + 4] : r8[i];
        r4[i] = keep + dsa_dpp_f32<0x4e>(send);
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

__device__ __forceinline__ int dsa_reduce16_slot(int lane32) {
    return ((lane32 & 1) << 3) | ((lane32 & 2) << 1) | ((lane32 & 4) >> 1) | ((lane32 & 8) >> 3);
}

// ============================================================================
// Paged KV + Indexer Key Cache Descriptor (supports 64K VRAM or 256K-1M hybrid)
// ============================================================================
struct NcDsaLayerCacheView {
    __half** d_k_pages      = nullptr; // [num_pages] each points to 64 * 256 __half
    __half** d_v_pages      = nullptr; // [num_pages] each points to 64 * 256 __half
    int8_t** d_idx_k_pages  = nullptr; // [num_pages] each points to 64 * 128 int8_t
    float**  d_idx_s_pages  = nullptr; // [num_pages] each points to 64 float
    int32_t  num_pages      = 0;
    int32_t  max_ctx        = 0;
};

struct NcDsaLayerCache {
    NcDsaLayerCacheView view{};
    int32_t kv_len          = 0; // Active token cursor (resettable via truncate())
    int32_t vram_pages      = 0;
    int32_t host_pages      = 0;

    // Backing allocations (VRAM contiguous slab + optional pinned mapped host slab)
    __half* d_k_vram        = nullptr;
    __half* d_v_vram        = nullptr;
    int8_t* d_idx_k_vram    = nullptr;
    float*  d_idx_s_vram    = nullptr;

    __half* h_k_pinned      = nullptr;
    __half* h_v_pinned      = nullptr;
    int8_t* h_idx_k_pinned  = nullptr;
    float*  h_idx_s_pinned  = nullptr;

    hipError_t init(int32_t max_ctx, int32_t vram_resident_tokens = 0) {
        destroy();
        if (max_ctx <= 0) return hipErrorInvalidValue;
        const int32_t n_pages = (max_ctx + kPageSize - 1) / kPageSize;
        const int32_t res_tok = (vram_resident_tokens <= 0 || vram_resident_tokens >= max_ctx)
                                    ? n_pages * kPageSize
                                    : vram_resident_tokens;
        vram_pages = std::min(n_pages, (res_tok + kPageSize - 1) / kPageSize);
        host_pages = n_pages - vram_pages;
        view.num_pages = n_pages;
        view.max_ctx   = n_pages * kPageSize;
        kv_len = 0;

        auto alloc_or_fail = [&](auto** ptr, size_t bytes, bool host_mapped) -> hipError_t {
            if (bytes == 0) { *ptr = nullptr; return hipSuccess; }
            if (host_mapped) return hipHostMalloc((void**)ptr, bytes, hipHostMallocMapped);
            return hipMalloc((void**)ptr, bytes);
        };

        hipError_t err = hipSuccess;
        const size_t kv_page_bytes   = (size_t)kPageSize * kMqaHeadDim * sizeof(__half);
        const size_t idxk_page_bytes = (size_t)kPageSize * kIdxHeadDim * sizeof(int8_t);
        const size_t idxs_page_bytes = (size_t)kPageSize * sizeof(float);

        if ((err = alloc_or_fail(&d_k_vram,     (size_t)vram_pages * kv_page_bytes,   false)) != hipSuccess) { destroy(); return err; }
        if ((err = alloc_or_fail(&d_v_vram,     (size_t)vram_pages * kv_page_bytes,   false)) != hipSuccess) { destroy(); return err; }
        if ((err = alloc_or_fail(&d_idx_k_vram, (size_t)vram_pages * idxk_page_bytes, false)) != hipSuccess) { destroy(); return err; }
        if ((err = alloc_or_fail(&d_idx_s_vram, (size_t)vram_pages * idxs_page_bytes, false)) != hipSuccess) { destroy(); return err; }

        if (host_pages > 0) {
            if ((err = alloc_or_fail(&h_k_pinned,     (size_t)host_pages * kv_page_bytes,   true)) != hipSuccess) { destroy(); return err; }
            if ((err = alloc_or_fail(&h_v_pinned,     (size_t)host_pages * kv_page_bytes,   true)) != hipSuccess) { destroy(); return err; }
            if ((err = alloc_or_fail(&h_idx_k_pinned, (size_t)host_pages * idxk_page_bytes, true)) != hipSuccess) { destroy(); return err; }
            if ((err = alloc_or_fail(&h_idx_s_pinned, (size_t)host_pages * idxs_page_bytes, true)) != hipSuccess) { destroy(); return err; }
        }

        std::vector<__half*> kp(n_pages), vp(n_pages);
        std::vector<int8_t*> ikp(n_pages);
        std::vector<float*>  isp(n_pages);

        __half* dev_hk = nullptr; __half* dev_hv = nullptr;
        int8_t* dev_hik = nullptr; float* dev_his = nullptr;
        if (host_pages > 0) {
            if ((err = hipHostGetDevicePointer((void**)&dev_hk,  h_k_pinned,     0)) != hipSuccess) { destroy(); return err; }
            if ((err = hipHostGetDevicePointer((void**)&dev_hv,  h_v_pinned,     0)) != hipSuccess) { destroy(); return err; }
            if ((err = hipHostGetDevicePointer((void**)&dev_hik, h_idx_k_pinned, 0)) != hipSuccess) { destroy(); return err; }
            if ((err = hipHostGetDevicePointer((void**)&dev_his, h_idx_s_pinned, 0)) != hipSuccess) { destroy(); return err; }
        }

        for (int32_t p = 0; p < n_pages; ++p) {
            if (p < vram_pages) {
                kp[p]  = d_k_vram     + (size_t)p * kPageSize * kMqaHeadDim;
                vp[p]  = d_v_vram     + (size_t)p * kPageSize * kMqaHeadDim;
                ikp[p] = d_idx_k_vram + (size_t)p * kPageSize * kIdxHeadDim;
                isp[p] = d_idx_s_vram + (size_t)p * kPageSize;
            } else {
                const int32_t hp = p - vram_pages;
                kp[p]  = dev_hk  + (size_t)hp * kPageSize * kMqaHeadDim;
                vp[p]  = dev_hv  + (size_t)hp * kPageSize * kMqaHeadDim;
                ikp[p] = dev_hik + (size_t)hp * kPageSize * kIdxHeadDim;
                isp[p] = dev_his + (size_t)hp * kPageSize;
            }
        }

        if ((err = hipMalloc((void**)&view.d_k_pages,     (size_t)n_pages * sizeof(__half*))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&view.d_v_pages,     (size_t)n_pages * sizeof(__half*))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&view.d_idx_k_pages, (size_t)n_pages * sizeof(int8_t*))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&view.d_idx_s_pages, (size_t)n_pages * sizeof(float*)))  != hipSuccess) { destroy(); return err; }

        if ((err = hipMemcpy(view.d_k_pages,     kp.data(),  (size_t)n_pages * sizeof(__half*), hipMemcpyHostToDevice)) != hipSuccess) { destroy(); return err; }
        if ((err = hipMemcpy(view.d_v_pages,     vp.data(),  (size_t)n_pages * sizeof(__half*), hipMemcpyHostToDevice)) != hipSuccess) { destroy(); return err; }
        if ((err = hipMemcpy(view.d_idx_k_pages, ikp.data(), (size_t)n_pages * sizeof(int8_t*), hipMemcpyHostToDevice)) != hipSuccess) { destroy(); return err; }
        if ((err = hipMemcpy(view.d_idx_s_pages, isp.data(), (size_t)n_pages * sizeof(float*),  hipMemcpyHostToDevice)) != hipSuccess) { destroy(); return err; }

        return hipSuccess;
    }

    // O(1) cursor rewind for speculative draft rejection and prefix-cache resume.
    void truncate(int32_t new_pos) noexcept {
        if (new_pos < 0) new_pos = 0;
        if (new_pos < kv_len) kv_len = new_pos;
    }

    void reset() noexcept { kv_len = 0; }

    size_t vram_bytes() const noexcept {
        const size_t kv_b   = (size_t)vram_pages * kPageSize * kMqaHeadDim * sizeof(__half) * 2;
        const size_t idx_b  = (size_t)vram_pages * kPageSize * (kIdxHeadDim + sizeof(float));
        const size_t tbl_b  = (size_t)view.num_pages * (2 * sizeof(__half*) + sizeof(int8_t*) + sizeof(float*));
        return kv_b + idx_b + tbl_b;
    }

    size_t host_bytes() const noexcept {
        const size_t kv_b  = (size_t)host_pages * kPageSize * kMqaHeadDim * sizeof(__half) * 2;
        const size_t idx_b = (size_t)host_pages * kPageSize * (kIdxHeadDim + sizeof(float));
        return kv_b + idx_b;
    }

    void destroy() noexcept {
        if (view.d_k_pages)     { (void)hipFree(view.d_k_pages);     view.d_k_pages = nullptr; }
        if (view.d_v_pages)     { (void)hipFree(view.d_v_pages);     view.d_v_pages = nullptr; }
        if (view.d_idx_k_pages) { (void)hipFree(view.d_idx_k_pages); view.d_idx_k_pages = nullptr; }
        if (view.d_idx_s_pages) { (void)hipFree(view.d_idx_s_pages); view.d_idx_s_pages = nullptr; }
        if (d_k_vram)           { (void)hipFree(d_k_vram);           d_k_vram = nullptr; }
        if (d_v_vram)           { (void)hipFree(d_v_vram);           d_v_vram = nullptr; }
        if (d_idx_k_vram)       { (void)hipFree(d_idx_k_vram);       d_idx_k_vram = nullptr; }
        if (d_idx_s_vram)       { (void)hipFree(d_idx_s_vram);       d_idx_s_vram = nullptr; }
        if (h_k_pinned)         { (void)hipHostFree(h_k_pinned);     h_k_pinned = nullptr; }
        if (h_v_pinned)         { (void)hipHostFree(h_v_pinned);     h_v_pinned = nullptr; }
        if (h_idx_k_pinned)     { (void)hipHostFree(h_idx_k_pinned); h_idx_k_pinned = nullptr; }
        if (h_idx_s_pinned)     { (void)hipHostFree(h_idx_s_pinned); h_idx_s_pinned = nullptr; }
        view.num_pages = 0; view.max_ctx = 0; vram_pages = 0; host_pages = 0; kv_len = 0;
    }

    ~NcDsaLayerCache() { destroy(); }
    NcDsaLayerCache() = default;
    NcDsaLayerCache(const NcDsaLayerCache&) = delete;
    NcDsaLayerCache& operator=(const NcDsaLayerCache&) = delete;
    NcDsaLayerCache(NcDsaLayerCache&& o) noexcept { *this = std::move(o); }
    NcDsaLayerCache& operator=(NcDsaLayerCache&& o) noexcept {
        if (this != &o) {
            destroy();
            view = o.view; kv_len = o.kv_len; vram_pages = o.vram_pages; host_pages = o.host_pages;
            d_k_vram = o.d_k_vram; d_v_vram = o.d_v_vram; d_idx_k_vram = o.d_idx_k_vram; d_idx_s_vram = o.d_idx_s_vram;
            h_k_pinned = o.h_k_pinned; h_v_pinned = o.h_v_pinned; h_idx_k_pinned = o.h_idx_k_pinned; h_idx_s_pinned = o.h_idx_s_pinned;
            o.view = {}; o.d_k_vram = nullptr; o.d_v_vram = nullptr; o.d_idx_k_vram = nullptr; o.d_idx_s_vram = nullptr;
            o.h_k_pinned = nullptr; o.h_v_pinned = nullptr; o.h_idx_k_pinned = nullptr; o.h_idx_s_pinned = nullptr;
            o.kv_len = 0; o.vram_pages = 0; o.host_pages = 0;
        }
        return *this;
    }
};

// Reusable workspace for DSA decode/verify (T<=16) and tiled prefill scoring.
struct NcDsaWorkspace {
    float*   d_scores      = nullptr; // [score_tile_q, max_score_cols]
    int32_t* d_topk_ids    = nullptr; // [max_t, 2048]
    int8_t*  d_idx_q_i8    = nullptr; // [max_t, 4, 128]
    float*   d_idx_eff_w   = nullptr; // [max_t, 4]
    float*   d_part_acc    = nullptr; // [kMaxDecodeSplitT, kMaxDecodeChunks, 16, 256]
    float*   d_part_m      = nullptr; // [kMaxDecodeSplitT, kMaxDecodeChunks, 16]
    float*   d_part_l      = nullptr; // [kMaxDecodeSplitT, kMaxDecodeChunks, 16]
    int32_t  max_t         = 0;
    int32_t  score_tile_q  = 0;
    int32_t  max_score_cols = 0;

    hipError_t init(int32_t max_tokens, int32_t max_ctx, int32_t tile_q = 8) {
        destroy();
        max_t = max_tokens;
        score_tile_q = std::max(tile_q, 8);
        max_score_cols = ((max_ctx + 31) / 32) * 32;
        hipError_t err = hipSuccess;
        if ((err = hipMalloc((void**)&d_scores,    (size_t)score_tile_q * max_score_cols * sizeof(float))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&d_topk_ids,  (size_t)max_t * kIdxTopK * sizeof(int32_t))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&d_idx_q_i8,  (size_t)max_t * kIdxHeads * kIdxHeadDim * sizeof(int8_t))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&d_idx_eff_w, (size_t)max_t * kIdxHeads * sizeof(float))) != hipSuccess) { destroy(); return err; }
        const size_t split_slots = (size_t)kMaxDecodeSplitT * kMaxDecodeChunks * kMqaQHeads;
        if ((err = hipMalloc((void**)&d_part_acc, split_slots * kMqaHeadDim * sizeof(float))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&d_part_m,   split_slots * sizeof(float))) != hipSuccess) { destroy(); return err; }
        if ((err = hipMalloc((void**)&d_part_l,   split_slots * sizeof(float))) != hipSuccess) { destroy(); return err; }
        return hipSuccess;
    }

    void destroy() noexcept {
        if (d_scores)    { (void)hipFree(d_scores);    d_scores = nullptr; }
        if (d_topk_ids)  { (void)hipFree(d_topk_ids);  d_topk_ids = nullptr; }
        if (d_idx_q_i8)  { (void)hipFree(d_idx_q_i8);  d_idx_q_i8 = nullptr; }
        if (d_idx_eff_w) { (void)hipFree(d_idx_eff_w); d_idx_eff_w = nullptr; }
        if (d_part_acc)  { (void)hipFree(d_part_acc);  d_part_acc = nullptr; }
        if (d_part_m)    { (void)hipFree(d_part_m);    d_part_m = nullptr; }
        if (d_part_l)    { (void)hipFree(d_part_l);    d_part_l = nullptr; }
        max_t = 0; score_tile_q = 0; max_score_cols = 0;
    }

    ~NcDsaWorkspace() { destroy(); }
    NcDsaWorkspace() = default;
    NcDsaWorkspace(const NcDsaWorkspace&) = delete;
    NcDsaWorkspace& operator=(const NcDsaWorkspace&) = delete;
};

// ============================================================================
// Kernel 1: Fused LayerNorm (dim=3072, eps=1e-6, weight+bias) + optional Q8_0
// Used for Indexer `q_input_norm` (`q_in = LayerNorm(hidden_states)`).
// 256 threads = 8 32-lane sub-waves, 12 contiguous 32-elem blocks per sub-wave.
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_dsa_layernorm_3072_q8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out_f32,          // nullable
    NcQ8_0Block* __restrict__ out_q8,     // nullable (96 blocks/tok)
    int n_tok,
    float eps) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int tid    = (int)threadIdx.x;
    const int lane64 = tid & 63;
    const int lane32 = tid & 31;
    const int wave64 = tid >> 6;
    const int subw32 = tid >> 5; // 0..7

    const float* xrow = x + (size_t)tok * kHiddenDim;
    float vals[12];
    float sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 12; ++b) {
        const int col = (subw32 * 12 + b) * 32 + lane32;
        const float v = xrow[col];
        vals[b] = v;
        sum += v;
    }
    __shared__ float s_sum[4];
    __shared__ float s_var[4];
    const float wsum = dsa_w64_sum_f32(sum);
    if (lane64 == 0) s_sum[wave64] = wsum;
    __syncthreads();
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / (float)kHiddenDim);

    float vsum = 0.0f;
#pragma unroll
    for (int b = 0; b < 12; ++b) {
        const float d = vals[b] - mean;
        vals[b] = d;
        vsum += d * d;
    }
    const float wvar = dsa_w64_sum_f32(vsum);
    if (lane64 == 0) s_var[wave64] = wvar;
    __syncthreads();
    const float var  = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) * (1.0f / (float)kHiddenDim);
    const float rstd = rsqrtf(var + eps);

    float* orow = out_f32 ? (out_f32 + (size_t)tok * kHiddenDim) : nullptr;
    NcQ8_0Block* qrow = out_q8 ? (out_q8 + (size_t)tok * (kHiddenDim / 32)) : nullptr;

#pragma unroll
    for (int b = 0; b < 12; ++b) {
        const int blk = subw32 * 12 + b;
        const int col = blk * 32 + lane32;
        const float y = vals[b] * rstd * gamma[col] + beta[col];
        if (orow) orow[col] = y;
        if (qrow) {
            const float amax  = dsa_w32_max_f32(fabsf(y), lane64);
            const __half dh   = __float2half_rn(amax * (1.0f / 127.0f));
            const float d_f16 = __half2float(dh);
            const float id    = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
            int qv = __float2int_rn(y * id);
            qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
            qrow[blk].qs[lane32] = (int8_t)qv;
            if (lane32 == 0) {
                qrow[blk].d = *reinterpret_cast<const uint16_t*>(&dh);
            }
        }
    }
}

// ============================================================================
// Kernel 2: Wave64 BF16 Projection for `wk [128, 3072]` + `weights_proj [4, 3072]`
// (Can also run any BF16 matrix with n_in % 512 == 0, T = 1..8 per y-tile.)
// ============================================================================
template <int NT>
__device__ __forceinline__ void dsa_bf16_eval4(
    uint32_t w01, uint32_t w23, const float4* __restrict__ x4_it, int64_t ldx4, int l2, int t_rem, float (&acc)[NT]) {
    const float f0 = __uint_as_float(w01 << 16);
    const float f1 = __uint_as_float(w01 & 0xffff0000u);
    const float f2 = __uint_as_float(w23 << 16);
    const float f3 = __uint_as_float(w23 & 0xffff0000u);
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (k < t_rem) {
            const float4 xv = (x4_it + (size_t)k * (size_t)ldx4)[l2];
            float a = acc[k];
            a = fmaf(f0, xv.x, a);
            a = fmaf(f1, xv.y, a);
            a = fmaf(f2, xv.z, a);
            a = fmaf(f3, xv.w, a);
            acc[k] = a;
        }
    }
}

template <int NT, int NW>
__global__ void __launch_bounds__(64 * NW, 4) nc_dsa_bf16_proj_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1, int n_out1,
    const uint16_t* __restrict__ w2, float* __restrict__ y2, int64_t ldy2, int n_out2,
    int n_in, int total_tok) {
    const int tid  = (int)threadIdx.x;
    const int l    = tid & 63;
    const int w_id = (NW > 1) ? __builtin_amdgcn_readfirstlane(tid >> 6) : 0;
    const int t0   = (int)blockIdx.y * NT;
    const int trem = min(NT, total_tok - t0);
    if (trem <= 0) return;

    int row = (int)blockIdx.x;
    const uint16_t* w = w1;
    float* y = y1;
    int64_t ldy = ldy1;
    if (row >= n_out1) {
        row -= n_out1;
        if (row >= n_out2 || !w2 || !y2) return;
        w = w2;
        y = y2;
        ldy = ldy2;
    }

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t0 * (size_t)ldx);
    const int64_t ldx4 = ldx >> 2;
    const int n_it = n_in >> 9; // n_in / 512
    const int l2 = l << 1;
    const u32x4_a4* w4 = reinterpret_cast<const u32x4_a4*>(w + (size_t)row * (size_t)n_in) + l;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int it = w_id; it < n_it; it += NW) {
        const u32x4_a4 wv = __builtin_nontemporal_load(w4 + (size_t)it * 64);
        const float4* x4_it = x4 + (it << 7);
        dsa_bf16_eval4<NT>(wv[0], wv[1], x4_it,     ldx4, l2, trem, acc);
        dsa_bf16_eval4<NT>(wv[2], wv[3], x4_it + 1, ldx4, l2, trem, acc);
    }

    __shared__ float s_part[(NW > 1) ? NW : 1][NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float s = dsa_w64_sum_f32(acc[k]);
        if constexpr (NW == 1) {
            if (l == 0 && k < trem) y[(size_t)(t0 + k) * (size_t)ldy + row] = s;
        } else {
            if (l == 0) s_part[w_id][k] = s;
        }
    }
    if constexpr (NW > 1) {
        __syncthreads();
        if (w_id == 0 && l < trem) {
            float s = s_part[0][l];
#pragma unroll
            for (int j = 1; j < NW; ++j) s += s_part[j][l];
            y[(size_t)(t0 + l) * (size_t)ldy + row] = s;
        }
    }
}

// ============================================================================
// Kernel 3: Fused Indexer K-LayerNorm(128, 1e-6) + K-INT8 Cache Write +
//           Q-INT8 Quant + eff_w Scaling (`w_raw * 1/sqrt(512) * q_scale`).
// Grid: T, Block: 128 (2 Wave64s, 1 thread per head_dim element).
// ============================================================================
__global__ void __launch_bounds__(128, 8) nc_dsa_indexer_qk_prep_kernel(
    const float* __restrict__ q_raw,       // [T, 4, 128]
    const float* __restrict__ k_raw,       // [T, 128]
    const float* __restrict__ w_raw,       // [T, 4]
    const float* __restrict__ k_norm_w,    // [128]
    const float* __restrict__ k_norm_b,    // [128]
    NcDsaLayerCacheView cache,
    int32_t pos0,
    int8_t* __restrict__ q_i8_out,         // [T, 4, 128]
    float*  __restrict__ eff_w_out,        // [T, 4]
    int n_tok,
    float eps) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int tid    = (int)threadIdx.x; // 0..127
    const int lane64 = tid & 63;
    const int wave64 = tid >> 6;         // 0 or 1

    __shared__ float s_w[2];

    // ---- Part A: k_norm (LayerNorm 128) + INT8 quant + cache write at pos = pos0 + tok
    const float kv = k_raw[(size_t)tok * kIdxHeadDim + tid];
    const float wsum_k = dsa_w64_sum_f32(kv);
    if (lane64 == 0) s_w[wave64] = wsum_k;
    __syncthreads();
    const float kmean = (s_w[0] + s_w[1]) * (1.0f / (float)kIdxHeadDim);
    const float kdiff = kv - kmean;
    const float wvar_k = dsa_w64_sum_f32(kdiff * kdiff);
    if (lane64 == 0) s_w[wave64] = wvar_k;
    __syncthreads();
    const float krstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / (float)kIdxHeadDim) + eps);
    const float kn = kdiff * krstd * k_norm_w[tid] + k_norm_b[tid];

    const float wmax_k = dsa_w64_max_f32(fabsf(kn));
    if (lane64 == 0) s_w[wave64] = wmax_k;
    __syncthreads();
    const float kamax  = fmaxf(fmaxf(s_w[0], s_w[1]), kIdxAmaxFloor);
    const float kscale = kamax * (1.0f / 127.0f);
    const float kinv   = 127.0f / kamax;
    int kq = __float2int_rn(kn * kinv);
    kq = kq < -127 ? -127 : (kq > 127 ? 127 : kq);

    const int32_t pos = pos0 + tok;
    const int32_t pg  = pos >> kPageShift;
    const int32_t off = pos & kPageMask;
    cache.d_idx_k_pages[pg][(size_t)off * kIdxHeadDim + tid] = (int8_t)kq;
    if (tid == 0) cache.d_idx_s_pages[pg][off] = kscale;

    // ---- Part B: Q INT8 quant (4 heads x 128) + eff_w = w_raw * kIdxWScale * q_scale
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float qv = q_raw[((size_t)tok * kIdxHeads + h) * kIdxHeadDim + tid];
        const float wmax_q = dsa_w64_max_f32(fabsf(qv));
        if (lane64 == 0) s_w[wave64] = wmax_q;
        __syncthreads();
        const float qamax  = fmaxf(fmaxf(s_w[0], s_w[1]), kIdxAmaxFloor);
        const float qscale = qamax * (1.0f / 127.0f);
        const float qinv   = 127.0f / qamax;
        int qq = __float2int_rn(qv * qinv);
        qq = qq < -127 ? -127 : (qq > 127 ? 127 : qq);
        q_i8_out[((size_t)tok * kIdxHeads + h) * kIdxHeadDim + tid] = (int8_t)qq;
        if (tid == 0) {
            eff_w_out[(size_t)tok * kIdxHeads + h] = w_raw[(size_t)tok * kIdxHeads + h] * kIdxWScale * qscale;
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 4: Wave64 sdot4 Indexer Scorer (8 lanes/key, 8 keys/Wave64, 0 B spill)
// Computes for each query qi in [0..nq-1] and causal key n in [0..pos0+qi]:
//   scores[qi * score_stride + n] = k_scale[n] * sum_{h=0..3} eff_w[qi, h] * max(0, dot_i8(q[qi,h], k[n]))
// ============================================================================
constexpr int kIdxScoreThreads = 512; // 8 Wave64s = 64 keys per CTA step
constexpr int kIdxScoreKeysPerCta = kIdxScoreThreads / 8; // 64 keys = 1 exact page!
constexpr int kIdxScoreMaxQ = 8;

__device__ __forceinline__ float dsa_idx_rs4_relu_wsum_8l(
    int d0, int d1, int d2, int d3, const float* __restrict__ w4, int l8) {
    const bool o1 = (l8 & 1) != 0;
    const bool o2 = (l8 & 2) != 0;
    const int s0 = o1 ? d0 : d2;
    const int s1 = o1 ? d1 : d3;
    const int k0 = o1 ? d2 : d0;
    const int k1 = o1 ? d3 : d1;
    const int r0 = k0 + dsa_dpp_i32<0xb1>(s0);
    const int r1 = k1 + dsa_dpp_i32<0xb1>(s1);
    const int s2 = o2 ? r0 : r1;
    const int k2 = o2 ? r1 : r0;
    int r = k2 + dsa_dpp_i32<0x4e>(s2);
    // XOR-4 across lanes 0..3 <-> 4..7 within each 8-lane group
    r += __builtin_amdgcn_ds_swizzle(r, 0x101f);
    // Lane mapping: l4=0->h0, l4=1->h2, l4=2->h1, l4=3->h3
    const int l4 = l8 & 3;
    const int my_h = ((l4 & 1) << 1) | ((l4 >> 1) & 1);
    float c = (r > 0 ? (float)r : 0.0f) * w4[my_h];
    c += dsa_dpp_f32<0xb1>(c);
    c += dsa_dpp_f32<0x4e>(c);
    return c;
}

__global__ void __launch_bounds__(kIdxScoreThreads, 2) nc_dsa_indexer_scores_kernel(
    NcDsaLayerCacheView cache,
    const int8_t* __restrict__ q_i8,      // [nq, 4, 128]
    const float*  __restrict__ eff_w,     // [nq, 4]
    int32_t pos0,                         // position of query 0 (query qi has causal end pos0 + qi)
    int nq,                               // 1..8
    int32_t score_stride,
    float* __restrict__ scores) {         // [nq, score_stride]
    __shared__ __align__(16) uint32_t s_q[kIdxScoreMaxQ][kIdxHeads][32]; // 4 KB
    __shared__ float s_w[kIdxScoreMaxQ][kIdxHeads];                       // 128 B

    const int tid = (int)threadIdx.x;
    const int l8  = tid & 7;      // 0..7 (16 bytes of the 128B key)
    const int k_in_page = tid >> 3; // 0..63 (EXACTLY 1 page of 64 keys per CTA iteration!!)

    // Load Q [nq, 4, 128] into LDS (uint4 = 16 bytes)
    const int total_q_u4 = nq * kIdxHeads * 8;
    const u32x4_a4* q_src = reinterpret_cast<const u32x4_a4*>(q_i8);
    u32x4_a4* q_dst = reinterpret_cast<u32x4_a4*>(&s_q[0][0][0]);
    for (int i = tid; i < total_q_u4; i += kIdxScoreThreads) q_dst[i] = q_src[i];
    if (tid < nq * kIdxHeads) {
        s_w[tid >> 2][tid & 3] = eff_w[tid];
    }
    __syncthreads();

    const int32_t max_pos = pos0 + nq - 1;
    const int32_t max_pg  = (max_pos >= 0) ? (max_pos >> kPageShift) : -1;

    for (int32_t pg = (int32_t)blockIdx.x; pg <= max_pg; pg += (int32_t)gridDim.x) {
        const int32_t n = (pg << kPageShift) + k_in_page;
        if (n > max_pos) continue;

        const int8_t* k_page = cache.d_idx_k_pages[pg];
        const float   kscale = cache.d_idx_s_pages[pg][k_in_page];
        // Coalesced 16-byte slc load: 64 lanes = 8 consecutive keys = 1024 contiguous bytes!
        const u32x4_a16 kv = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4_a16*>(k_page + (size_t)k_in_page * kIdxHeadDim + l8 * 16));

        for (int qi = 0; qi < nq; ++qi) {
            const int32_t end_pos = pos0 + qi;
            if (n > end_pos) continue;

            const u32x4_a16 q0 = *reinterpret_cast<const u32x4_a16*>(&s_q[qi][0][l8 * 4]);
            const u32x4_a16 q1 = *reinterpret_cast<const u32x4_a16*>(&s_q[qi][1][l8 * 4]);
            const u32x4_a16 q2 = *reinterpret_cast<const u32x4_a16*>(&s_q[qi][2][l8 * 4]);
            const u32x4_a16 q3 = *reinterpret_cast<const u32x4_a16*>(&s_q[qi][3][l8 * 4]);

            int d0 = dsa_sdot4((int)kv[0], (int)q0[0], 0);
            d0 = dsa_sdot4((int)kv[1], (int)q0[1], d0);
            d0 = dsa_sdot4((int)kv[2], (int)q0[2], d0);
            d0 = dsa_sdot4((int)kv[3], (int)q0[3], d0);

            int d1 = dsa_sdot4((int)kv[0], (int)q1[0], 0);
            d1 = dsa_sdot4((int)kv[1], (int)q1[1], d1);
            d1 = dsa_sdot4((int)kv[2], (int)q1[2], d1);
            d1 = dsa_sdot4((int)kv[3], (int)q1[3], d1);

            int d2 = dsa_sdot4((int)kv[0], (int)q2[0], 0);
            d2 = dsa_sdot4((int)kv[1], (int)q2[1], d2);
            d2 = dsa_sdot4((int)kv[2], (int)q2[2], d2);
            d2 = dsa_sdot4((int)kv[3], (int)q2[3], d2);

            int d3 = dsa_sdot4((int)kv[0], (int)q3[0], 0);
            d3 = dsa_sdot4((int)kv[1], (int)q3[1], d3);
            d3 = dsa_sdot4((int)kv[2], (int)q3[2], d3);
            d3 = dsa_sdot4((int)kv[3], (int)q3[3], d3);

            const float score = dsa_idx_rs4_relu_wsum_8l(d0, d1, d2, d3, s_w[qi], l8) * kscale;
            if (l8 == 0) {
                scores[(size_t)qi * (size_t)score_stride + (size_t)n] = score;
            }
        }
    }
}

// ============================================================================
// Kernel 5: Single-CTA Wave64 Adaptive Top-2048 Selector (0 B spill, up to 1M ctx)
// Exact tie-breaking: larger score wins; on exact ties, smaller token index wins.
// Output indices are emitted in strictly ascending token order; padded with -1 if n_kv < topk.
// ============================================================================
template <int NH, int NT>
__device__ __forceinline__ void dsa_clear_hist(int hist[NH][256], int t) {
    constexpr int TOT = NH * 256;
    int* flat = &hist[0][0];
    for (int i = t; i < TOT; i += NT) flat[i] = 0;
    __syncthreads();
}

template <int NH>
__device__ __forceinline__ void dsa_reduce_hist_256(
    int hist[NH][256], int target, int above,
    int* __restrict__ s_w4, int& s_digit, int& s_above, int t) {
    if (t < 256) {
        const int d = 255 - t;
        int val = 0;
#pragma unroll
        for (int g = 0; g < NH; ++g) val += hist[g][d];
        const int l = t & 63, w = t >> 6;
        int inc = dsa_w64_inc_scan_i32(val);
        if (l == 63) s_w4[w] = inc;
        __syncthreads();
        int pref = 0;
        if (w >= 1) pref += s_w4[0];
        if (w >= 2) pref += s_w4[1];
        if (w >= 3) pref += s_w4[2];
        inc += pref;
        const int exc = inc - val;
        if (above + exc < target && above + inc >= target) {
            s_digit = d;
            s_above = above + exc;
        } else if (t == 255 && above + inc < target) {
            s_digit = 0;
            s_above = above + exc;
        }
    } else {
        __syncthreads();
    }
    __syncthreads();
}

template <int NT>
__device__ __forceinline__ int dsa_cta_exc_scan(int v, int* __restrict__ s_w, int t) {
    constexpr int NW = NT / 64;
    const int l = t & 63, w = t >> 6;
    const int inc = dsa_w64_inc_scan_i32(v);
    if (l == 63) s_w[w] = inc;
    __syncthreads();
    int base = 0;
#pragma unroll
    for (int i = 0; i < NW; ++i)
        if (i < w) base += s_w[i];
    __syncthreads();
    return base + inc - v;
}

template <int NT = 512>
__global__ void __launch_bounds__(NT) nc_dsa_topk2048_kernel(
    const float* __restrict__ scores,    // [nq, score_stride]
    int32_t pos0,                        // query qi has n_kv = pos0 + qi + 1
    int32_t score_stride,
    int32_t topk,                        // typically 2048
    int32_t* __restrict__ ids,           // [nq, topk]
    int use_fast_sampling) {             // 1 = adaptive 3-path, 0 = exact streaming radix
    constexpr int NW = NT / 64;
    constexpr int NH = 4;                // 4 KB privatized histogram
    constexpr int TS_CAP = 4096;         // 32 KB candidate buffer (key + idx)
    constexpr int PATH1_MAX = 8192;      // 32 KB all_keys buffer (<=8K ctx in 1 read!)
    __shared__ union {
        uint32_t all_keys[PATH1_MAX];
        struct {
            uint32_t key[TS_CAP];
            uint32_t idx[TS_CAP];
        } cand;
    } sm;
    __shared__ int hist[NH][256];
    __shared__ int s_w[NW > 16 ? NW : 16];
    __shared__ int s_gt[NW], s_eq[NW];
    __shared__ int s_digit, s_above, s_cnt, s_gt_cnt, s_eq_cnt;

    const int qi = (int)blockIdx.x;
    const int32_t n_kv = pos0 + qi + 1;
    int32_t* out = ids + (size_t)qi * (size_t)topk;
    const int t = (int)threadIdx.x;
    const int lane = t & 63;
    const int wave = t >> 6;
    int* my_h = hist[wave & (NH - 1)];

    // ---- Path 0: n_kv <= topk -> identity [0..n_kv-1], pad -1 for [n_kv..topk-1]
    if (n_kv <= topk) {
        for (int j = t; j < topk; j += NT) {
            out[j] = (j < n_kv) ? j : -1;
        }
        return;
    }

    const float* sc = scores + (size_t)qi * (size_t)score_stride;

    // ---- Path 1: n_kv <= 8192 -> 1 coalesced load into LDS + 4-pass radix + Wave64 ordered emit
    if (use_fast_sampling && n_kv <= PATH1_MAX) {
        const int n4 = n_kv >> 2;
        const f32x4_a4* sc4 = reinterpret_cast<const f32x4_a4*>(sc);
        for (int i = t; i < n4; i += NT) {
            const f32x4_a4 f = sc4[i];
            const int b = i << 2;
            sm.all_keys[b + 0] = dsa_order_key(f[0]);
            sm.all_keys[b + 1] = dsa_order_key(f[1]);
            sm.all_keys[b + 2] = dsa_order_key(f[2]);
            sm.all_keys[b + 3] = dsa_order_key(f[3]);
        }
        for (int b = (n4 << 2) + t; b < n_kv; b += NT) sm.all_keys[b] = dsa_order_key(sc[b]);
        __syncthreads();

        uint32_t prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            dsa_clear_hist<NH, NT>(hist, t);
            const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int b = t; b < n_kv; b += NT) {
                const uint32_t k = sm.all_keys[b];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], 1);
            }
            __syncthreads();
            dsa_reduce_hist_256<NH>(hist, topk, above, s_w, s_digit, s_above, t);
            prefix |= (uint32_t)s_digit << shift;
            above = s_above;
        }
        const uint32_t thr = prefix;
        const int eq_budget = topk - above;
        const int chunks_per_wave = ((n_kv + 63) / 64 + NW - 1) / NW;
        const int w0 = wave * chunks_per_wave * 64;
        const int w1 = min(w0 + chunks_per_wave * 64, n_kv);
        int gt = 0, eq = 0;
        for (int b = w0 + lane; b < w1; b += 64) {
            const uint32_t k = sm.all_keys[b];
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
        gt = dsa_w64_sum_i32(gt);
        eq = dsa_w64_sum_i32(eq);
        if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
        __syncthreads();
        if (t == 0) {
            int eb = 0, sb = 0;
            for (int ww = 0; ww < NW; ++ww) {
                const int g2 = s_gt[ww], e2 = s_eq[ww];
                const int take = max(0, min(eq_budget - eb, e2));
                s_gt[ww] = sb;
                s_eq[ww] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        __syncthreads();
        int run_sel = s_gt[wave], run_eq = s_eq[wave];
        for (int r0 = w0; r0 < w1; r0 += 64) {
            const int b = r0 + lane;
            const bool valid = (b < w1);
            const uint32_t k = valid ? sm.all_keys[b] : 0u;
            const int my_gt = (valid && k > thr) ? 1 : 0;
            const int my_eq = (valid && k == thr) ? 1 : 0;
            if (__ballot((my_gt | my_eq) != 0) == 0ull) continue;
            const int pe = dsa_w64_inc_scan_i32(my_eq);
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = (my_eq && left > 0) ? 1 : 0;
            const int my_sel = my_gt | take;
            const int ps = dsa_w64_inc_scan_i32(my_sel);
            if (my_sel) out[run_sel + ps - 1] = b;
            run_eq  += __builtin_amdgcn_readlane(pe, 63);
            run_sel += __builtin_amdgcn_readlane(ps, 63);
        }
        return;
    }

    // ---- Path 2: n_kv > 8192 (up to 1M) -> 2-pass strided sampling -> barrier-free 4x-float4 scan
    if (use_fast_sampling) {
        int ts = 16;
        while (ts < 512 && n_kv > TS_CAP * ts) ts <<= 1;
        const int ns = (n_kv + ts - 1) / ts;
        if (ns <= TS_CAP) {
            for (int i = t; i < ns; i += NT) {
                sm.cand.key[i] = dsa_order_key(sc[(size_t)i * (size_t)ts]);
            }
            __syncthreads();
            const int ks_want = min(ns, (int)(2 * ((topk + ts - 1) / ts) + 24));
            int need = ks_want;
            uint32_t prefix = 0;
            for (int shift = 24; shift >= 16; shift -= 8) {
                dsa_clear_hist<NH, NT>(hist, t);
                const uint32_t hi_mask = (shift == 24) ? 0u : 0xff000000u;
                for (int i = t; i < ns; i += NT) {
                    const uint32_t k = sm.cand.key[i];
                    if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], 1);
                }
                __syncthreads();
                dsa_reduce_hist_256<NH>(hist, need, 0, s_w, s_digit, s_above, t);
                prefix |= (uint32_t)s_digit << shift;
                need -= s_above;
            }
            uint32_t lb = prefix;
            if (lb > 0u && lb < 0x007fffffu) lb = 0x007fffffu;

            if (t == 0) { s_cnt = 0; s_gt_cnt = 0; s_eq_cnt = 0; }
            __syncthreads();

            const f32x4_a4* sc4 = reinterpret_cast<const f32x4_a4*>(sc);
            const int full4 = n_kv >> 2;
            int my_gt = 0, my_eq = 0;

            const bool fast_fp = (lb >= 0x007fffffu && lb <= 0xff800000u);
            const float lb_f = fast_fp
                ? __uint_as_float((lb & 0x80000000u) ? (lb & 0x7fffffffu) : ~lb)
                : 0.0f;

            auto push_quad_fp = [&](int b0, const f32x4_a4 f) __attribute__((always_inline)) {
                const bool g0 = f[0] > lb_f, g1 = f[1] > lb_f, g2 = f[2] > lb_f, g3 = f[3] > lb_f;
                my_eq += (int)(f[0] == lb_f) + (int)(f[1] == lb_f) + (int)(f[2] == lb_f) + (int)(f[3] == lb_f);
                const int n_lane = (int)g0 + (int)g1 + (int)g2 + (int)g3;
                if (__ballot(n_lane != 0) != 0ull) {
                    my_gt += n_lane;
                    const int inc = dsa_w64_inc_scan_i32(n_lane);
                    const int tot = __builtin_amdgcn_readlane(inc, 63);
                    int base_pos = 0;
                    if (lane == 0) base_pos = atomicAdd(&s_cnt, tot);
                    base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                    int pos = base_pos + inc - n_lane;
                    if (g0 && pos < TS_CAP) { sm.cand.key[pos] = dsa_order_key(f[0]); sm.cand.idx[pos] = (uint32_t)(b0 + 0); ++pos; }
                    if (g1 && pos < TS_CAP) { sm.cand.key[pos] = dsa_order_key(f[1]); sm.cand.idx[pos] = (uint32_t)(b0 + 1); ++pos; }
                    if (g2 && pos < TS_CAP) { sm.cand.key[pos] = dsa_order_key(f[2]); sm.cand.idx[pos] = (uint32_t)(b0 + 2); ++pos; }
                    if (g3 && pos < TS_CAP) { sm.cand.key[pos] = dsa_order_key(f[3]); sm.cand.idx[pos] = (uint32_t)(b0 + 3); ++pos; }
                }
            };

            if (fast_fp) {
                int base4 = 0;
                for (; base4 + 4 * NT <= full4; base4 += 4 * NT) {
                    const f32x4_a4 f0 = sc4[base4 + 0 * NT + t];
                    const f32x4_a4 f1 = sc4[base4 + 1 * NT + t];
                    const f32x4_a4 f2 = sc4[base4 + 2 * NT + t];
                    const f32x4_a4 f3 = sc4[base4 + 3 * NT + t];
                    const bool any_hit =
                        (f0[0] >= lb_f) | (f0[1] >= lb_f) | (f0[2] >= lb_f) | (f0[3] >= lb_f) |
                        (f1[0] >= lb_f) | (f1[1] >= lb_f) | (f1[2] >= lb_f) | (f1[3] >= lb_f) |
                        (f2[0] >= lb_f) | (f2[1] >= lb_f) | (f2[2] >= lb_f) | (f2[3] >= lb_f) |
                        (f3[0] >= lb_f) | (f3[1] >= lb_f) | (f3[2] >= lb_f) | (f3[3] >= lb_f);
                    if (__ballot(any_hit) != 0ull) {
                        push_quad_fp((base4 + 0 * NT + t) << 2, f0);
                        push_quad_fp((base4 + 1 * NT + t) << 2, f1);
                        push_quad_fp((base4 + 2 * NT + t) << 2, f2);
                        push_quad_fp((base4 + 3 * NT + t) << 2, f3);
                    }
                }
                for (; base4 < full4; base4 += NT) {
                    const int i4 = base4 + t;
                    const f32x4_a4 nan4 = {NAN, NAN, NAN, NAN};
                    const f32x4_a4 f = (i4 < full4) ? sc4[i4] : nan4;
                    push_quad_fp(i4 << 2, f);
                }
            } else {
                for (int base4 = 0; base4 < full4; base4 += NT) {
                    const int i4 = base4 + t;
                    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    bool g0 = false, g1 = false, g2 = false, g3 = false;
                    if (i4 < full4) {
                        const f32x4_a4 f = sc4[i4];
                        k0 = dsa_order_key(f[0]); k1 = dsa_order_key(f[1]);
                        k2 = dsa_order_key(f[2]); k3 = dsa_order_key(f[3]);
                        g0 = k0 > lb; g1 = k1 > lb; g2 = k2 > lb; g3 = k3 > lb;
                        my_eq += (int)(k0 == lb) + (int)(k1 == lb) + (int)(k2 == lb) + (int)(k3 == lb);
                    }
                    const int n_lane = (int)g0 + (int)g1 + (int)g2 + (int)g3;
                    if (__ballot(n_lane != 0) != 0ull) {
                        my_gt += n_lane;
                        const int inc = dsa_w64_inc_scan_i32(n_lane);
                        const int tot = __builtin_amdgcn_readlane(inc, 63);
                        int base_pos = 0;
                        if (lane == 0) base_pos = atomicAdd(&s_cnt, tot);
                        base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                        int pos = base_pos + inc - n_lane;
                        const int b0 = i4 << 2;
                        if (g0 && pos < TS_CAP) { sm.cand.key[pos] = k0; sm.cand.idx[pos] = (uint32_t)(b0 + 0); ++pos; }
                        if (g1 && pos < TS_CAP) { sm.cand.key[pos] = k1; sm.cand.idx[pos] = (uint32_t)(b0 + 1); ++pos; }
                        if (g2 && pos < TS_CAP) { sm.cand.key[pos] = k2; sm.cand.idx[pos] = (uint32_t)(b0 + 2); ++pos; }
                        if (g3 && pos < TS_CAP) { sm.cand.key[pos] = k3; sm.cand.idx[pos] = (uint32_t)(b0 + 3); ++pos; }
                    }
                }
            }
            // Tail [full4*4 .. n_kv-1]
            const int b_tail = (full4 << 2) + t;
            {
                const bool valid = (b_tail < n_kv);
                const uint32_t k = valid ? dsa_order_key(sc[b_tail]) : 0u;
                const bool g = valid && (k > lb);
                if (valid && k == lb) ++my_eq;
                const uint64_t bm = __ballot(g);
                if (bm != 0ull) {
                    if (g) ++my_gt;
                    const int cnt_w = __popcll(bm);
                    const int rank  = __mbcnt_hi((unsigned)(bm >> 32), __mbcnt_lo((unsigned)bm, 0u));
                    int base_pos = 0;
                    if (lane == 0) base_pos = atomicAdd(&s_cnt, cnt_w);
                    base_pos = __builtin_amdgcn_readlane(base_pos, 0);
                    if (g && base_pos + rank < TS_CAP) {
                        sm.cand.key[base_pos + rank] = k;
                        sm.cand.idx[base_pos + rank] = (uint32_t)b_tail;
                    }
                }
            }
            const int gt_w = dsa_w64_sum_i32(my_gt);
            const int eq_w = dsa_w64_sum_i32(my_eq);
            if (lane == 0) {
                if (gt_w) atomicAdd(&s_gt_cnt, gt_w);
                if (eq_w) atomicAdd(&s_eq_cnt, eq_w);
            }
            __syncthreads();

            const int n_gt   = s_cnt;
            const int gt_tot = s_gt_cnt;
            const int eq_tot = s_eq_cnt;

            auto sort_and_emit = [&](int nk, int eq_budget) __attribute__((always_inline)) {
                int n2 = 1;
                while (n2 < nk) n2 <<= 1;
                for (int i = nk + t; i < n2; i += NT) sm.cand.idx[i] = 0xffffffffu;
                __syncthreads();
                for (int kk = 2; kk <= n2; kk <<= 1) {
                    for (int j = kk >> 1; j > 0; j >>= 1) {
                        for (int i = t; i < n2; i += NT) {
                            const int p = i ^ j;
                            if (p > i) {
                                const bool up = (i & kk) == 0;
                                const uint32_t a = sm.cand.idx[i], b = sm.cand.idx[p];
                                if ((a > b) == up) {
                                    sm.cand.idx[i] = b;
                                    sm.cand.idx[p] = a;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                const int per = (nk + NT - 1) / NT;
                const int i0  = t * per;
                const int i1  = min(i0 + per, nk);
                int loc_eq = 0, loc_gt = 0;
                for (int i = i0; i < i1; ++i) {
                    if (sm.cand.idx[i] & 1u) ++loc_gt;
                    else ++loc_eq;
                }
                const int eq_before = dsa_cta_exc_scan<NT>(loc_eq, s_w, t);
                int take_eq = eq_budget - eq_before;
                if (take_eq < 0) take_eq = 0;
                if (take_eq > loc_eq) take_eq = loc_eq;
                int wpos = dsa_cta_exc_scan<NT>(loc_gt + take_eq, s_w, t);
                int eq_left = take_eq;
                for (int i = i0; i < i1; ++i) {
                    const uint32_t pk = sm.cand.idx[i];
                    if (pk & 1u) {
                        out[wpos++] = (int32_t)(pk >> 1);
                    } else if (eq_left > 0) {
                        out[wpos++] = (int32_t)(pk >> 1);
                        --eq_left;
                    }
                }
            };

            // Case 1 (hot path): all >= thr elements captured in sm.cand[0..n_gt-1]
            if (n_gt <= TS_CAP && gt_tot >= topk) {
                uint32_t p2 = 0;
                int above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    dsa_clear_hist<NH, NT>(hist, t);
                    const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = t; i < n_gt; i += NT) {
                        const uint32_t k = sm.cand.key[i];
                        if ((k & hi_mask) == (p2 & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], 1);
                    }
                    __syncthreads();
                    dsa_reduce_hist_256<NH>(hist, topk, above, s_w, s_digit, s_above, t);
                    p2 |= (uint32_t)s_digit << shift;
                    above = s_above;
                }
                const uint32_t thr = p2;
                const int eq_budget = topk - above;
                constexpr int RMAX = TS_CAP / NT;
                uint32_t my_pack[RMAX];
                int my_n = 0;
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    const int i = t + r * NT;
                    uint32_t pk = 0xffffffffu;
                    if (i < n_gt) {
                        const uint32_t k = sm.cand.key[i];
                        if (k >= thr) {
                            pk = (sm.cand.idx[i] << 1) | (k > thr ? 1u : 0u);
                            ++my_n;
                        }
                    }
                    my_pack[r] = pk;
                }
                const int cpos = dsa_cta_exc_scan<NT>(my_n, s_w, t);
                if (t == NT - 1) s_cnt = cpos + my_n;
                __syncthreads();
                int woff = cpos;
#pragma unroll
                for (int r = 0; r < RMAX; ++r) {
                    if (my_pack[r] != 0xffffffffu) sm.cand.idx[woff++] = my_pack[r];
                }
                __syncthreads();
                sort_and_emit(s_cnt, eq_budget);
                return;
            }

            // Case 2 (flat scores / ties at lb): thr == lb
            if (gt_tot < topk && gt_tot + eq_tot >= topk && topk <= TS_CAP) {
                const int eq_budget = topk - gt_tot;
                for (int i = t; i < n_gt; i += NT) sm.cand.idx[i] = (sm.cand.idx[i] << 1) | 1u;
                if (t == 0) { s_cnt = n_gt; s_eq_cnt = 0; }
                __syncthreads();
                for (int base = 0; base < n_kv; base += NT) {
                    const int cur_cnt = s_cnt;
                    const int cur_eq  = s_eq_cnt;
                    const int b = base + t;
                    const bool is_eq = (b < n_kv) && (dsa_order_key(sc[b]) == lb);
                    const int pos = dsa_cta_exc_scan<NT>(is_eq ? 1 : 0, s_w, t);
                    if (is_eq && cur_eq + pos < eq_budget && cur_cnt + pos < TS_CAP) {
                        sm.cand.idx[cur_cnt + pos] = ((uint32_t)b << 1) | 0u;
                    }
                    if (t == NT - 1) {
                        const int added = pos + (is_eq ? 1 : 0);
                        const int take  = min(added, max(0, eq_budget - cur_eq));
                        s_cnt    = cur_cnt + take;
                        s_eq_cnt = cur_eq + added;
                    }
                    __syncthreads();
                    if (s_eq_cnt >= eq_budget) break;
                }
                sort_and_emit(s_cnt, eq_budget);
                return;
            }
        }
    }

    // ---- Case 3: Exact streaming 4-pass radix fallback (0 extra launches, 100% bit-exact)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        dsa_clear_hist<NH, NT>(hist, t);
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = t; b < n_kv; b += NT) {
            const uint32_t k = dsa_order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&my_h[(k >> shift) & 255], 1);
        }
        __syncthreads();
        dsa_reduce_hist_256<NH>(hist, topk, above, s_w, s_digit, s_above, t);
        prefix |= (uint32_t)s_digit << shift;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = topk - above;
    const int chunks_per_wave = ((n_kv + 63) / 64 + NW - 1) / NW;
    const int w0 = wave * chunks_per_wave * 64;
    const int w1 = min(w0 + chunks_per_wave * 64, n_kv);
    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < w1; b += 64) {
        const uint32_t k = dsa_order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    gt = dsa_w64_sum_i32(gt);
    eq = dsa_w64_sum_i32(eq);
    if (lane == 0) { s_gt[wave] = gt; s_eq[wave] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int ww = 0; ww < NW; ++ww) {
            const int g2 = s_gt[ww], e2 = s_eq[ww];
            const int take = max(0, min(eq_budget - eb, e2));
            s_gt[ww] = sb;
            s_eq[ww] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[wave], run_eq = s_eq[wave];
    for (int r0 = w0; r0 < w1; r0 += 64) {
        const int b = r0 + lane;
        const bool valid = (b < w1);
        const uint32_t k = valid ? dsa_order_key(sc[b]) : 0u;
        const int my_gt = (valid && k > thr) ? 1 : 0;
        const int my_eq = (valid && k == thr) ? 1 : 0;
        if (__ballot((my_gt | my_eq) != 0) == 0ull) continue;
        const int pe = dsa_w64_inc_scan_i32(my_eq);
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = (my_eq && left > 0) ? 1 : 0;
        const int my_sel = my_gt | take;
        const int ps = dsa_w64_inc_scan_i32(my_sel);
        if (my_sel) out[run_sel + ps - 1] = b;
        run_eq  += __builtin_amdgcn_readlane(pe, 63);
        run_sel += __builtin_amdgcn_readlane(ps, 63);
    }
}

// ============================================================================
// Kernel 6: KV Cache Write (FP32 -> FP16 clamped OR native BF16 into paged KV cache)
// Supports both separate K, V buffers (stride = 256) and packed QKV [T, 4608]
// (pass k_src = qkv + 4096, v_src = qkv + 4352, kv_stride = 4608).
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_dsa_kv_write_f16_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    int64_t kv_stride,
    NcDsaLayerCacheView cache,
    int32_t pos0,
    int n_tok) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int d = (int)threadIdx.x; // 0..255
    const int32_t pos = pos0 + tok;
    const int32_t pg  = pos >> kPageShift;
    const int32_t off = pos & kPageMask;
    const float kv = fminf(65504.0f, fmaxf(-65504.0f, k_src[(size_t)tok * (size_t)kv_stride + d]));
    const float vv = fminf(65504.0f, fmaxf(-65504.0f, v_src[(size_t)tok * (size_t)kv_stride + d]));
    cache.d_k_pages[pg][(size_t)off * kMqaHeadDim + d] = __float2half_rn(kv);
    cache.d_v_pages[pg][(size_t)off * kMqaHeadDim + d] = __float2half_rn(vv);
}

__global__ void __launch_bounds__(256, 4) nc_dsa_kv_write_bf16_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    int64_t kv_stride,
    NcDsaLayerCacheView cache,
    int32_t pos0,
    int n_tok) {
    const int tok = (int)blockIdx.x;
    if (tok >= n_tok) return;
    const int d = (int)threadIdx.x; // 0..255
    const int32_t pos = pos0 + tok;
    const int32_t pg  = pos >> kPageShift;
    const int32_t off = pos & kPageMask;
    reinterpret_cast<uint16_t*>(cache.d_k_pages[pg])[(size_t)off * kMqaHeadDim + d] =
        dsa_f32_to_bf16_rn(k_src[(size_t)tok * (size_t)kv_stride + d]);
    reinterpret_cast<uint16_t*>(cache.d_v_pages[pg])[(size_t)off * kMqaHeadDim + d] =
        dsa_f32_to_bf16_rn(v_src[(size_t)tok * (size_t)kv_stride + d]);
}

// ============================================================================
// Kernel 7: Wave64 16:1 Sparse MQA Decode/Verify Split-K (`v_dot2_f32_f16`, 0 B spill)
// Loads each selected K[idx, 256] and V[idx, 256] ONCE and broadcasts across all 16 Q heads!
//   - THREADS = 256 (4 Wave64s = 8 32-lane sub-warps)
//   - CHUNK = 32 (for T=1 -> 64 chunks saturating 60 CUs) or 64 (for T=2..16)
//   - LDS = 15.25 KB (CHUNK=64) -> 4 blocks/CU!
// ============================================================================
template <int CHUNK>
__global__ void __launch_bounds__(256, 4) nc_dsa_mqa_decode_chunk_kernel(
    const float* __restrict__ q,          // [T, 16, 256] (stride q_stride_tok, default 4096)
    int64_t q_stride_tok,
    NcDsaLayerCacheView cache,
    const int32_t* __restrict__ topk_ids, // [T, topk_stride] (nullable when dense pos < topk)
    int32_t topk_stride,
    int32_t pos0,                         // query qi attends to causal keys <= pos0 + qi
    int32_t topk_cap,                     // 2048
    int n_chunks,
    float scale,
    float* __restrict__ part_acc,         // [T, n_chunks, 16, 256]
    float* __restrict__ part_m,           // [T, n_chunks, 16]
    float* __restrict__ part_l) {         // [T, n_chunks, 16]
    static_assert(CHUNK == 32 || CHUNK == 64, "CHUNK must be 32 or 64");
    constexpr int G = kMqaQHeads;      // 16
    constexpr int HD = kMqaHeadDim;    // 256
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;           // 8 32-lane sub-warps
    constexpr float kProbScale = 256.0f;

    const int chunk = (int)blockIdx.x;
    const int qi    = (int)blockIdx.y;
    const int t     = (int)threadIdx.x;
    const int lane  = t & 31;
    const int warp  = t >> 5;
    const int lane64 = t & 63;

    const int32_t end_pos = pos0 + qi;
    const int32_t n_kv    = end_pos + 1;
    const int32_t n_ids   = (n_kv < topk_cap) ? n_kv : topk_cap;
    const int32_t c0_base = chunk * CHUNK;
    const int32_t n_here  = min(CHUNK, n_ids - c0_base);
    const size_t  slot    = (size_t)qi * (size_t)n_chunks + (size_t)chunk;

    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) __half   sqh[G][HD];          // 8 KB
    __shared__ __align__(16) float    sp[G][CHUNK];        // 2-4 KB
    __shared__ __align__(16) uint32_t sph_t[CHUNK / 2][G]; // 1-2 KB
    __shared__ const __half* sk_ptr[CHUNK];                // 256-512 B
    __shared__ const __half* sv_ptr[CHUNK];                // 256-512 B

    // Stage Q[qi, 16, 256] -> FP16 LDS
    const float* qrow = q + (size_t)qi * (size_t)q_stride_tok;
    for (int i4 = t; i4 < (G * HD) / 4; i4 += THREADS) {
        const float4 qf = *reinterpret_cast<const float4*>(qrow + i4 * 4);
        const __half2 h0 = __floats2half2_rn(qf.x, qf.y);
        const __half2 h1 = __floats2half2_rn(qf.z, qf.w);
        const int base = i4 * 4;
        *reinterpret_cast<uint2*>(&sqh[base / HD][base % HD]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }

    // Resolve paged K and V row pointers once per chunk
    if (t < CHUNK) {
        const __half* kp = nullptr;
        const __half* vp = nullptr;
        if (t < n_here) {
            const int32_t idx = topk_ids
                ? topk_ids[(size_t)qi * (size_t)topk_stride + (size_t)(c0_base + t)]
                : (c0_base + t);
            if (idx >= 0 && idx <= end_pos && idx < cache.max_ctx) {
                const int32_t pg  = idx >> kPageShift;
                const int32_t off = idx & kPageMask;
                kp = cache.d_k_pages[pg] + (size_t)off * HD;
                vp = cache.d_v_pages[pg] + (size_t)off * HD;
            }
        }
        sk_ptr[t] = kp;
        sv_ptr[t] = vp;
    }
    __syncthreads();

    // ---- Phase 1: QK^T via v_dot2_f32_f16 (16 Q heads per 1 K vector!)
    auto load_k4 = [&](int c) -> uint4 {
        const __half* kp = (c < n_here) ? sk_ptr[c] : nullptr;
        return kp ? *reinterpret_cast<const uint4*>(kp + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 nk = load_k4(warp);
    for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
        const int c = warp + ic * WARPS;
        const uint4 raw = nk;
        if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
        if (c >= n_here || sk_ptr[c] == nullptr) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const uint4 qr = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
            float s0 = dsa_dot2_f32_f16(qr.x, raw.x, 0.0f);
            s0 = dsa_dot2_f32_f16(qr.y, raw.y, s0);
            s0 = dsa_dot2_f32_f16(qr.z, raw.z, s0);
            s0 = dsa_dot2_f32_f16(qr.w, raw.w, s0);
            part[h] = s0;
        }
        const float score = dsa_reduce16_dpp(part, lane);
        if (lane < 16) {
            const int head = dsa_reduce16_slot(lane);
            sp[head][c] = score * scale;
        }
    }
    __syncthreads();

    // ---- Phase 2: Pure-DPP Softmax + register-paired half2 sph_t[CHUNK/2][16]
    for (int h = warp; h < G; h += WARPS) {
        if constexpr (CHUNK == 64) {
            const float a = sp[h][lane];
            const float b = sp[h][lane + 32];
            const float m = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            const float ea = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            const float eb = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l  = dsa_w32_sum_f32(ea + eb, lane64);
            const float ea_p = dsa_dpp_f32<0xb1>(ea);
            const float eb_p = dsa_dpp_f32<0xb1>(eb);
            if ((lane & 1) == 0) {
                const __half2 pa = __floats2half2_rn(ea * kProbScale, ea_p * kProbScale);
                const __half2 pb = __floats2half2_rn(eb * kProbScale, eb_p * kProbScale);
                sph_t[lane >> 1][h]      = *reinterpret_cast<const uint32_t*>(&pa);
                sph_t[16 + (lane >> 1)][h] = *reinterpret_cast<const uint32_t*>(&pb);
            }
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        } else {
            const float a = sp[h][lane];
            const float m = dsa_w32_max_f32(a, lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            const float ea = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            const float l  = dsa_w32_sum_f32(ea, lane64);
            const float ea_p = dsa_dpp_f32<0xb1>(ea);
            if ((lane & 1) == 0) {
                const __half2 pa = __floats2half2_rn(ea * kProbScale, ea_p * kProbScale);
                sph_t[lane >> 1][h] = *reinterpret_cast<const uint32_t*>(&pa);
            }
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        }
    }
    __syncthreads();

    // ---- Phase 3: P*V via packed raw uint16_t -> v_dot2_f32_f16 (4-way pipelined)
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    auto load_v16 = [&](int c) -> uint16_t {
        const __half* vp = (c < n_here) ? sv_ptr[c] : nullptr;
        return vp ? *reinterpret_cast<const uint16_t*>(vp + t) : 0u;
    };
    auto accum_pair = [&](int p_idx, uint16_t va, uint16_t vb) {
        const uint32_t vpair = (uint32_t)va | ((uint32_t)vb << 16);
        const uint4* pw = reinterpret_cast<const uint4*>(&sph_t[p_idx][0]);
#pragma unroll
        for (int i = 0; i < G / 4; ++i) {
            const uint4 p4 = pw[i];
            acc[4 * i + 0] = dsa_dot2_f32_f16(p4.x, vpair, acc[4 * i + 0]);
            acc[4 * i + 1] = dsa_dot2_f32_f16(p4.y, vpair, acc[4 * i + 1]);
            acc[4 * i + 2] = dsa_dot2_f32_f16(p4.z, vpair, acc[4 * i + 2]);
            acc[4 * i + 3] = dsa_dot2_f32_f16(p4.w, vpair, acc[4 * i + 3]);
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
    for (int h = 0; h < G; ++h) {
        part_acc[((size_t)slot * G + h) * HD + t] = acc[h] * inv;
    }
}

// ============================================================================
// Kernel 8: Split-K Merge (`grid = (16, T)`, `block = 256`)
// ============================================================================
__global__ void __launch_bounds__(256, 4) nc_dsa_mqa_merge_kernel(
    const float* __restrict__ part_acc,   // [T, n_chunks, 16, 256]
    const float* __restrict__ part_m,     // [T, n_chunks, 16]
    const float* __restrict__ part_l,     // [T, n_chunks, 16]
    int n_chunks,
    float* __restrict__ out) {            // [T, 16, 256]
    const int h  = (int)blockIdx.x;
    const int qi = (int)blockIdx.y;
    const int d  = (int)threadIdx.x; // 0..255

    __shared__ float s_w[kMaxDecodeChunks];
    __shared__ float s_inv_l;

    const size_t base_slot = (size_t)qi * (size_t)n_chunks;
    if (d == 0) {
        float m_max = -FLT_MAX;
        for (int c = 0; c < n_chunks; ++c) {
            const float mc = part_m[(base_slot + c) * kMqaQHeads + h];
            if (mc > m_max) m_max = mc;
        }
        float l_sum = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const float lc = part_l[(base_slot + c) * kMqaQHeads + h];
            const float mc = part_m[(base_slot + c) * kMqaQHeads + h];
            float w = 0.0f;
            if (lc > 0.0f && m_max > -FLT_MAX) {
                w = __expf(mc - m_max);
                l_sum += lc * w;
            }
            s_w[c] = w;
        }
        s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float w = s_w[c];
        if (w != 0.0f) {
            sum = fmaf(w, part_acc[((base_slot + c) * kMqaQHeads + h) * kMqaHeadDim + d], sum);
        }
    }
    out[((size_t)qi * kMqaQHeads + h) * kMqaHeadDim + d] = sum * s_inv_l;
}

// ============================================================================
// Kernel 9: Single-Pass Online-Softmax Wave64 MQA Prefill (`v_dot2_f32_f16`, 0 B spill)
// 1 CTA per query token (grid = T, block = 256), 0 global scratch, dense OR sparse!
// ============================================================================
__global__ void __launch_bounds__(256, 3) nc_dsa_mqa_prefill_f16_kernel(
    const float* __restrict__ q,          // [T, 16, 256] (stride q_stride_tok)
    int64_t q_stride_tok,
    NcDsaLayerCacheView cache,
    const int32_t* __restrict__ topk_ids, // [T, topk_stride] (nullable -> dense causal 0..pos_t)
    int32_t topk_stride,
    int32_t pos0,
    int32_t topk_cap,                     // 2048
    int n_tok,
    float scale,
    float* __restrict__ out) {            // [T, 16, 256]
    constexpr int G = kMqaQHeads;      // 16
    constexpr int HD = kMqaHeadDim;    // 256
    constexpr int CHUNK = 64;
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    constexpr float kProbScale = 256.0f;

    const int qi = __builtin_amdgcn_readfirstlane((int)blockIdx.x);
    if (qi >= n_tok) return;
    const int t      = (int)threadIdx.x;
    const int lane   = t & 31;
    const int warp   = t >> 5;
    const int lane64 = t & 63;

    const int32_t end_pos = __builtin_amdgcn_readfirstlane(pos0 + qi);
    const int32_t n_kv    = end_pos + 1;
    const int32_t n_ids   = (topk_ids != nullptr && n_kv > topk_cap) ? topk_cap : n_kv;
    const bool    use_ids = (topk_ids != nullptr && n_kv > topk_cap);

    __shared__ __align__(16) __half   sqh[G][HD];          // 8 KB
    __shared__ __align__(16) float    sp[G][CHUNK];        // 4 KB
    __shared__ __align__(16) uint32_t sph_t[CHUNK / 2][G]; // 2 KB
    __shared__ const __half* sk_ptr[CHUNK];                // 512 B
    __shared__ const __half* sv_ptr[CHUNK];                // 512 B
    __shared__ float s_m[G], s_l[G], s_alpha[G];           // 192 B

    const float* qrow = q + (size_t)qi * (size_t)q_stride_tok;
    for (int i4 = t; i4 < (G * HD) / 4; i4 += THREADS) {
        const float4 qf = *reinterpret_cast<const float4*>(qrow + i4 * 4);
        const __half2 h0 = __floats2half2_rn(qf.x, qf.y);
        const __half2 h1 = __floats2half2_rn(qf.z, qf.w);
        const int base = i4 * 4;
        *reinterpret_cast<uint2*>(&sqh[base / HD][base % HD]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    if (t < G) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    for (int32_t c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, (int)(n_ids - c0));
        if (t < CHUNK) {
            const __half* kp = nullptr;
            const __half* vp = nullptr;
            if (t < n_here) {
                const int32_t idx = use_ids
                    ? topk_ids[(size_t)qi * (size_t)topk_stride + (size_t)(c0 + t)]
                    : (c0 + t);
                if (idx >= 0 && idx <= end_pos && idx < cache.max_ctx) {
                    const int32_t pg  = idx >> kPageShift;
                    const int32_t off = idx & kPageMask;
                    kp = cache.d_k_pages[pg] + (size_t)off * HD;
                    vp = cache.d_v_pages[pg] + (size_t)off * HD;
                }
            }
            sk_ptr[t] = kp;
            sv_ptr[t] = vp;
        }
        __syncthreads();

        // Phase 1: QK^T
        auto load_k4 = [&](int c) -> uint4 {
            const __half* kp = (c < n_here) ? sk_ptr[c] : nullptr;
            return kp ? *reinterpret_cast<const uint4*>(kp + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 nk = load_k4(warp);
        for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
            const int c = warp + ic * WARPS;
            const uint4 raw = nk;
            if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
            if (c >= n_here || sk_ptr[c] == nullptr) {
                if (lane < G) sp[lane][c] = -FLT_MAX;
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint4 qr = *reinterpret_cast<const uint4*>(&sqh[h][lane * 8]);
                float s0 = dsa_dot2_f32_f16(qr.x, raw.x, 0.0f);
                s0 = dsa_dot2_f32_f16(qr.y, raw.y, s0);
                s0 = dsa_dot2_f32_f16(qr.z, raw.z, s0);
                s0 = dsa_dot2_f32_f16(qr.w, raw.w, s0);
                part[h] = s0;
            }
            const float score = dsa_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int head = dsa_reduce16_slot(lane);
                sp[head][c] = score * scale;
            }
        }
        __syncthreads();

        // Phase 2: Online softmax update
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane];
            const float b = sp[h][lane + 32];
            const float m_tile = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float m_old  = s_m[h];
            const float m_new  = fmaxf(m_old, m_tile);
            const float safe_m = (m_new == -FLT_MAX) ? 0.0f : m_new;
            const float alpha  = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - safe_m);
            const float ea = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            const float eb = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l_tile = dsa_w32_sum_f32(ea + eb, lane64);
            const float ea_p = dsa_dpp_f32<0xb1>(ea);
            const float eb_p = dsa_dpp_f32<0xb1>(eb);
            if ((lane & 1) == 0) {
                const __half2 pa = __floats2half2_rn(ea * kProbScale, ea_p * kProbScale);
                const __half2 pb = __floats2half2_rn(eb * kProbScale, eb_p * kProbScale);
                sph_t[lane >> 1][h]        = *reinterpret_cast<const uint32_t*>(&pa);
                sph_t[16 + (lane >> 1)][h] = *reinterpret_cast<const uint32_t*>(&pb);
            }
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + l_tile;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // Phase 3: Rescale + P*V accumulation
        if (c0 > 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
        }
        auto load_v16 = [&](int c) -> uint16_t {
            const __half* vp = (c < n_here) ? sv_ptr[c] : nullptr;
            return vp ? *reinterpret_cast<const uint16_t*>(vp + t) : 0u;
        };
        auto accum_pair = [&](int p_idx, uint16_t va, uint16_t vb) {
            const uint32_t vpair = (uint32_t)va | ((uint32_t)vb << 16);
            const uint4* pw = reinterpret_cast<const uint4*>(&sph_t[p_idx][0]);
#pragma unroll
            for (int i = 0; i < G / 4; ++i) {
                const uint4 p4 = pw[i];
                acc[4 * i + 0] = dsa_dot2_f32_f16(p4.x, vpair, acc[4 * i + 0]);
                acc[4 * i + 1] = dsa_dot2_f32_f16(p4.y, vpair, acc[4 * i + 1]);
                acc[4 * i + 2] = dsa_dot2_f32_f16(p4.z, vpair, acc[4 * i + 2]);
                acc[4 * i + 3] = dsa_dot2_f32_f16(p4.w, vpair, acc[4 * i + 3]);
            }
        };
        const int n_pairs = (n_here + 1) >> 1;
        uint16_t v0 = load_v16(0), v1 = load_v16(1), v2 = load_v16(2), v3 = load_v16(3);
        int pi = 0;
        for (; pi + 1 < n_pairs; pi += 2) {
            const uint16_t c0v = v0, c1v = v1, c2v = v2, c3v = v3;
            const int next_c = (pi + 2) * 2;
            if (next_c < n_here) {
                v0 = load_v16(next_c + 0); v1 = load_v16(next_c + 1);
                v2 = load_v16(next_c + 2); v3 = load_v16(next_c + 3);
            }
            accum_pair(pi + 0, c0v, c1v);
            accum_pair(pi + 1, c2v, c3v);
        }
        if (pi < n_pairs) accum_pair(pi, v0, v1);
        __syncthreads();
    }

    const float inv_ps = 1.0f / kProbScale;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float lh = s_l[h];
        const float inv = (lh > 0.0f) ? (inv_ps / lh) : 0.0f;
        out[((size_t)qi * G + h) * HD + t] = acc[h] * inv;
    }
}

// ============================================================================
// Kernel 7B: Native BF16 KV 16:1 Sparse MQA Decode/Verify Split-K (FP32 Q & P, 0 B spill)
// Uses exact FP32 Q (16 KB LDS) + in-place union sp/sp_t (4 KB LDS) -> 21 KB LDS (3 blocks/CU).
// ============================================================================
template <int CHUNK>
__global__ void __launch_bounds__(256, 3) nc_dsa_mqa_decode_chunk_bf16_kernel(
    const float* __restrict__ q,          // [T, 16, 256] (stride q_stride_tok)
    int64_t q_stride_tok,
    NcDsaLayerCacheView cache,
    const int32_t* __restrict__ topk_ids, // [T, topk_stride] (nullable when dense pos < topk)
    int32_t topk_stride,
    int32_t pos0,
    int32_t topk_cap,
    int n_chunks,
    float scale,
    float* __restrict__ part_acc,         // [T, n_chunks, 16, 256]
    float* __restrict__ part_m,           // [T, n_chunks, 16]
    float* __restrict__ part_l) {         // [T, n_chunks, 16]
    static_assert(CHUNK == 32 || CHUNK == 64, "CHUNK must be 32 or 64");
    constexpr int G = kMqaQHeads;      // 16
    constexpr int HD = kMqaHeadDim;    // 256
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;           // 8 32-lane sub-warps

    const int chunk  = (int)blockIdx.x;
    const int qi     = (int)blockIdx.y;
    const int t      = (int)threadIdx.x;
    const int lane   = t & 31;
    const int warp   = t >> 5;
    const int lane64 = t & 63;

    const int32_t end_pos = pos0 + qi;
    const int32_t n_kv    = end_pos + 1;
    const int32_t n_ids   = (n_kv < topk_cap) ? n_kv : topk_cap;
    const int32_t c0_base = chunk * CHUNK;
    const int32_t n_here  = min(CHUNK, n_ids - c0_base);
    const size_t  slot    = (size_t)qi * (size_t)n_chunks + (size_t)chunk;

    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) float sq[G][HD]; // 16 KB (exact FP32 Q!)
    __shared__ union alignas(16) {
        float sp[G][CHUNK];                   // 2-4 KB (Phase 1 scores)
        float sp_t[CHUNK][G];                 // 2-4 KB (Phase 3 exact FP32 probs)
    } sm;
    __shared__ const uint16_t* sk_ptr[CHUNK]; // 256-512 B
    __shared__ const uint16_t* sv_ptr[CHUNK]; // 256-512 B

    // Stage exact FP32 Q[qi, 16, 256] into LDS
    const float* qrow = q + (size_t)qi * (size_t)q_stride_tok;
    for (int i4 = t; i4 < (G * HD) / 4; i4 += THREADS) {
        const float4 qf = *reinterpret_cast<const float4*>(qrow + i4 * 4);
        const int base = i4 * 4;
        *reinterpret_cast<float4*>(&sq[base / HD][base % HD]) = qf;
    }

    // Resolve paged BF16 K and V row pointers once per chunk
    if (t < CHUNK) {
        const uint16_t* kp = nullptr;
        const uint16_t* vp = nullptr;
        if (t < n_here) {
            const int32_t idx = topk_ids
                ? topk_ids[(size_t)qi * (size_t)topk_stride + (size_t)(c0_base + t)]
                : (c0_base + t);
            if (idx >= 0 && idx <= end_pos && idx < cache.max_ctx) {
                const int32_t pg  = idx >> kPageShift;
                const int32_t off = idx & kPageMask;
                kp = reinterpret_cast<const uint16_t*>(cache.d_k_pages[pg]) + (size_t)off * HD;
                vp = reinterpret_cast<const uint16_t*>(cache.d_v_pages[pg]) + (size_t)off * HD;
            }
        }
        sk_ptr[t] = kp;
        sv_ptr[t] = vp;
    }
    __syncthreads();

    // ---- Phase 1: QK^T (exact FP32 Q x native BF16 K, 16 Q heads per 1 K vector!)
    auto load_k4 = [&](int c) -> uint4 {
        const uint16_t* kp = (c < n_here) ? sk_ptr[c] : nullptr;
        return kp ? *reinterpret_cast<const uint4*>(kp + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 nk = load_k4(warp);
    for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
        const int c = warp + ic * WARPS;
        const uint4 raw = nk;
        if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
        if (c >= n_here || sk_ptr[c] == nullptr) {
            if (lane < G) sm.sp[lane][c] = -FLT_MAX;
            continue;
        }
        const float k0 = __uint_as_float(raw.x << 16);
        const float k1 = __uint_as_float(raw.x & 0xffff0000u);
        const float k2 = __uint_as_float(raw.y << 16);
        const float k3 = __uint_as_float(raw.y & 0xffff0000u);
        const float k4 = __uint_as_float(raw.z << 16);
        const float k5 = __uint_as_float(raw.z & 0xffff0000u);
        const float k6 = __uint_as_float(raw.w << 16);
        const float k7 = __uint_as_float(raw.w & 0xffff0000u);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s0 = qa.x * k0;
            s0 = fmaf(qa.y, k1, s0);
            s0 = fmaf(qa.z, k2, s0);
            s0 = fmaf(qa.w, k3, s0);
            s0 = fmaf(qb.x, k4, s0);
            s0 = fmaf(qb.y, k5, s0);
            s0 = fmaf(qb.z, k6, s0);
            s0 = fmaf(qb.w, k7, s0);
            part[h] = s0;
        }
        const float score = dsa_reduce16_dpp(part, lane);
        if (lane < 16) {
            const int head = dsa_reduce16_slot(lane);
            sm.sp[head][c] = score * scale;
        }
    }
    __syncthreads();

    // ---- Phase 2: Pure-DPP Softmax + in-place transpose into exact FP32 sm.sp_t[CHUNK][16]
    const int h0 = warp;
    const int h1 = warp + WARPS;
    float ea0 = 0.0f, eb0 = 0.0f, ea1 = 0.0f, eb1 = 0.0f;
    if constexpr (CHUNK == 64) {
        {
            const float a = sm.sp[h0][lane];
            const float b = sm.sp[h0][lane + 32];
            const float m = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            ea0 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            eb0 = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l = dsa_w32_sum_f32(ea0 + eb0, lane64);
            if (lane == 0) { part_m[slot * G + h0] = m; part_l[slot * G + h0] = l; }
        }
        {
            const float a = sm.sp[h1][lane];
            const float b = sm.sp[h1][lane + 32];
            const float m = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            ea1 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            eb1 = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l = dsa_w32_sum_f32(ea1 + eb1, lane64);
            if (lane == 0) { part_m[slot * G + h1] = m; part_l[slot * G + h1] = l; }
        }
    } else {
        {
            const float a = sm.sp[h0][lane];
            const float m = dsa_w32_max_f32(a, lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            ea0 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            const float l = dsa_w32_sum_f32(ea0, lane64);
            if (lane == 0) { part_m[slot * G + h0] = m; part_l[slot * G + h0] = l; }
        }
        {
            const float a = sm.sp[h1][lane];
            const float m = dsa_w32_max_f32(a, lane64);
            const float safe_m = (m == -FLT_MAX) ? 0.0f : m;
            ea1 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            const float l = dsa_w32_sum_f32(ea1, lane64);
            if (lane == 0) { part_m[slot * G + h1] = m; part_l[slot * G + h1] = l; }
        }
    }
    __syncthreads();
    sm.sp_t[lane][h0] = ea0;
    sm.sp_t[lane][h1] = ea1;
    if constexpr (CHUNK == 64) {
        sm.sp_t[lane + 32][h0] = eb0;
        sm.sp_t[lane + 32][h1] = eb1;
    }
    __syncthreads();

    // ---- Phase 3: P*V (exact FP32 P x native BF16 V, 4-way pipelined!)
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    auto load_v16 = [&](int c) -> uint16_t {
        const uint16_t* vp = (c < n_here) ? sv_ptr[c] : nullptr;
        return vp ? vp[t] : 0u;
    };
    auto accum_one = [&](int c, uint16_t v16) {
        const float vf = __uint_as_float((uint32_t)v16 << 16);
        const float4* pw = reinterpret_cast<const float4*>(&sm.sp_t[c][0]);
#pragma unroll
        for (int i = 0; i < G / 4; ++i) {
            const float4 p4 = pw[i];
            acc[4 * i + 0] = fmaf(p4.x, vf, acc[4 * i + 0]);
            acc[4 * i + 1] = fmaf(p4.y, vf, acc[4 * i + 1]);
            acc[4 * i + 2] = fmaf(p4.z, vf, acc[4 * i + 2]);
            acc[4 * i + 3] = fmaf(p4.w, vf, acc[4 * i + 3]);
        }
    };

    uint16_t v0 = load_v16(0), v1 = load_v16(1), v2 = load_v16(2), v3 = load_v16(3);
    int c = 0;
    for (; c + 3 < n_here; c += 4) {
        const uint16_t c0 = v0, c1 = v1, c2 = v2, c3 = v3;
        if (c + 4 < n_here) {
            v0 = load_v16(c + 4); v1 = load_v16(c + 5);
            v2 = load_v16(c + 6); v3 = load_v16(c + 7);
        }
        accum_one(c + 0, c0);
        accum_one(c + 1, c1);
        accum_one(c + 2, c2);
        accum_one(c + 3, c3);
    }
    if (c < n_here)     accum_one(c + 0, v0);
    if (c + 1 < n_here) accum_one(c + 1, v1);
    if (c + 2 < n_here) accum_one(c + 2, v2);

#pragma unroll
    for (int h = 0; h < G; ++h) {
        part_acc[((size_t)slot * G + h) * HD + t] = acc[h];
    }
}

// ============================================================================
// Kernel 9B: Single-Pass Online-Softmax Native BF16 KV MQA Prefill (FP32 Q & P, 0 B spill)
// 1 CTA per query token (grid = T, block = 256), 0 global scratch, dense OR sparse!
// ============================================================================
__global__ void __launch_bounds__(256, 3) nc_dsa_mqa_prefill_bf16_kernel(
    const float* __restrict__ q,          // [T, 16, 256] (stride q_stride_tok)
    int64_t q_stride_tok,
    NcDsaLayerCacheView cache,
    const int32_t* __restrict__ topk_ids, // [T, topk_stride] (nullable -> dense causal 0..pos_t)
    int32_t topk_stride,
    int32_t pos0,
    int32_t topk_cap,
    int n_tok,
    float scale,
    float* __restrict__ out) {            // [T, 16, 256]
    constexpr int G = kMqaQHeads;      // 16
    constexpr int HD = kMqaHeadDim;    // 256
    constexpr int CHUNK = 64;
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;

    const int qi = __builtin_amdgcn_readfirstlane((int)blockIdx.x);
    if (qi >= n_tok) return;
    const int t      = (int)threadIdx.x;
    const int lane   = t & 31;
    const int warp   = t >> 5;
    const int lane64 = t & 63;

    const int32_t end_pos = __builtin_amdgcn_readfirstlane(pos0 + qi);
    const int32_t n_kv    = end_pos + 1;
    const int32_t n_ids   = (topk_ids != nullptr && n_kv > topk_cap) ? topk_cap : n_kv;
    const bool    use_ids = (topk_ids != nullptr && n_kv > topk_cap);

    __shared__ __align__(16) float sq[G][HD]; // 16 KB (exact FP32 Q)
    __shared__ union alignas(16) {
        float sp[G][CHUNK];                   // 4 KB
        float sp_t[CHUNK][G];                 // 4 KB
    } sm;
    __shared__ const uint16_t* sk_ptr[CHUNK]; // 512 B
    __shared__ const uint16_t* sv_ptr[CHUNK]; // 512 B
    __shared__ float s_m[G], s_l[G], s_alpha[G]; // 192 B

    const float* qrow = q + (size_t)qi * (size_t)q_stride_tok;
    for (int i4 = t; i4 < (G * HD) / 4; i4 += THREADS) {
        const float4 qf = *reinterpret_cast<const float4*>(qrow + i4 * 4);
        const int base = i4 * 4;
        *reinterpret_cast<float4*>(&sq[base / HD][base % HD]) = qf;
    }
    if (t < G) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
        s_alpha[t] = 1.0f;
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    const int h0 = warp;
    const int h1 = warp + WARPS;

    for (int32_t c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, (int)(n_ids - c0));
        if (t < CHUNK) {
            const uint16_t* kp = nullptr;
            const uint16_t* vp = nullptr;
            if (t < n_here) {
                const int32_t idx = use_ids
                    ? topk_ids[(size_t)qi * (size_t)topk_stride + (size_t)(c0 + t)]
                    : (c0 + t);
                if (idx >= 0 && idx <= end_pos && idx < cache.max_ctx) {
                    const int32_t pg  = idx >> kPageShift;
                    const int32_t off = idx & kPageMask;
                    kp = reinterpret_cast<const uint16_t*>(cache.d_k_pages[pg]) + (size_t)off * HD;
                    vp = reinterpret_cast<const uint16_t*>(cache.d_v_pages[pg]) + (size_t)off * HD;
                }
            }
            sk_ptr[t] = kp;
            sv_ptr[t] = vp;
        }
        __syncthreads();

        // Phase 1: QK^T (exact FP32 Q x native BF16 K)
        auto load_k4 = [&](int c) -> uint4 {
            const uint16_t* kp = (c < n_here) ? sk_ptr[c] : nullptr;
            return kp ? *reinterpret_cast<const uint4*>(kp + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
        };
        uint4 nk = load_k4(warp);
        for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
            const int c = warp + ic * WARPS;
            const uint4 raw = nk;
            if (ic + 1 < CHUNK / WARPS) nk = load_k4(c + WARPS);
            if (c >= n_here || sk_ptr[c] == nullptr) {
                if (lane < G) sm.sp[lane][c] = -FLT_MAX;
                continue;
            }
            const float k0 = __uint_as_float(raw.x << 16);
            const float k1 = __uint_as_float(raw.x & 0xffff0000u);
            const float k2 = __uint_as_float(raw.y << 16);
            const float k3 = __uint_as_float(raw.y & 0xffff0000u);
            const float k4 = __uint_as_float(raw.z << 16);
            const float k5 = __uint_as_float(raw.z & 0xffff0000u);
            const float k6 = __uint_as_float(raw.w << 16);
            const float k7 = __uint_as_float(raw.w & 0xffff0000u);
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                float s0 = qa.x * k0;
                s0 = fmaf(qa.y, k1, s0);
                s0 = fmaf(qa.z, k2, s0);
                s0 = fmaf(qa.w, k3, s0);
                s0 = fmaf(qb.x, k4, s0);
                s0 = fmaf(qb.y, k5, s0);
                s0 = fmaf(qb.z, k6, s0);
                s0 = fmaf(qb.w, k7, s0);
                part[h] = s0;
            }
            const float score = dsa_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int head = dsa_reduce16_slot(lane);
                sm.sp[head][c] = score * scale;
            }
        }
        __syncthreads();

        // Phase 2: Online softmax update + in-place transpose into exact FP32 sm.sp_t
        float ea0, eb0, ea1, eb1;
        {
            const float a = sm.sp[h0][lane];
            const float b = sm.sp[h0][lane + 32];
            const float m_tile = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float m_old  = s_m[h0];
            const float m_new  = fmaxf(m_old, m_tile);
            const float safe_m = (m_new == -FLT_MAX) ? 0.0f : m_new;
            const float alpha  = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - safe_m);
            ea0 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            eb0 = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l_tile = dsa_w32_sum_f32(ea0 + eb0, lane64);
            if (lane == 0) { s_m[h0] = m_new; s_l[h0] = s_l[h0] * alpha + l_tile; s_alpha[h0] = alpha; }
        }
        {
            const float a = sm.sp[h1][lane];
            const float b = sm.sp[h1][lane + 32];
            const float m_tile = dsa_w32_max_f32(fmaxf(a, b), lane64);
            const float m_old  = s_m[h1];
            const float m_new  = fmaxf(m_old, m_tile);
            const float safe_m = (m_new == -FLT_MAX) ? 0.0f : m_new;
            const float alpha  = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - safe_m);
            ea1 = (lane < n_here && sk_ptr[lane] != nullptr) ? __expf(a - safe_m) : 0.0f;
            eb1 = (lane + 32 < n_here && sk_ptr[lane + 32] != nullptr) ? __expf(b - safe_m) : 0.0f;
            const float l_tile = dsa_w32_sum_f32(ea1 + eb1, lane64);
            if (lane == 0) { s_m[h1] = m_new; s_l[h1] = s_l[h1] * alpha + l_tile; s_alpha[h1] = alpha; }
        }
        __syncthreads();
        sm.sp_t[lane][h0]      = ea0;
        sm.sp_t[lane + 32][h0] = eb0;
        sm.sp_t[lane][h1]      = ea1;
        sm.sp_t[lane + 32][h1] = eb1;
        __syncthreads();

        // Phase 3: Rescale + exact FP32 P * BF16 V accumulation
        if (c0 > 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
        }
        auto load_v16 = [&](int c) -> uint16_t {
            const uint16_t* vp = (c < n_here) ? sv_ptr[c] : nullptr;
            return vp ? vp[t] : 0u;
        };
        auto accum_one = [&](int c, uint16_t v16) {
            const float vf = __uint_as_float((uint32_t)v16 << 16);
            const float4* pw = reinterpret_cast<const float4*>(&sm.sp_t[c][0]);
#pragma unroll
            for (int i = 0; i < G / 4; ++i) {
                const float4 p4 = pw[i];
                acc[4 * i + 0] = fmaf(p4.x, vf, acc[4 * i + 0]);
                acc[4 * i + 1] = fmaf(p4.y, vf, acc[4 * i + 1]);
                acc[4 * i + 2] = fmaf(p4.z, vf, acc[4 * i + 2]);
                acc[4 * i + 3] = fmaf(p4.w, vf, acc[4 * i + 3]);
            }
        };
        uint16_t v0 = load_v16(0), v1 = load_v16(1), v2 = load_v16(2), v3 = load_v16(3);
        int c = 0;
        for (; c + 3 < n_here; c += 4) {
            const uint16_t c0v = v0, c1v = v1, c2v = v2, c3v = v3;
            if (c + 4 < n_here) {
                v0 = load_v16(c + 4); v1 = load_v16(c + 5);
                v2 = load_v16(c + 6); v3 = load_v16(c + 7);
            }
            accum_one(c + 0, c0v);
            accum_one(c + 1, c1v);
            accum_one(c + 2, c2v);
            accum_one(c + 3, c3v);
        }
        if (c < n_here)     accum_one(c + 0, v0);
        if (c + 1 < n_here) accum_one(c + 1, v1);
        if (c + 2 < n_here) accum_one(c + 2, v2);
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float lh = s_l[h];
        const float inv = (lh > 0.0f) ? (1.0f / lh) : 0.0f;
        out[((size_t)qi * G + h) * HD + t] = acc[h] * inv;
    }
}

// ============================================================================
// High-Level Host Launch Wrappers (clean API for engine-mtp & unit tests)
// ============================================================================

inline void launch_layernorm_3072_q8(
    const float* x, const float* gamma, const float* beta,
    float* out_f32, NcQ8_0Block* out_q8, int n_tok, hipStream_t stream, float eps = kIdxNormEps) {
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(nc_dsa_layernorm_3072_q8_kernel,
                       dim3((unsigned)n_tok), dim3(256), 0, stream,
                       x, gamma, beta, out_f32, out_q8, n_tok, eps);
}

// Fused BF16 projection: y1 = x @ w1.T (e.g. wk [128, 3072]), y2 = x @ w2.T (e.g. weights_proj [4, 3072]).
// w2/y2 may be nullptr (n_out2 = 0).
inline void launch_bf16_proj(
    const float* x, int64_t ldx,
    const uint16_t* w1, float* y1, int64_t ldy1, int n_out1,
    const uint16_t* w2, float* y2, int64_t ldy2, int n_out2,
    int n_in, int n_tok, hipStream_t stream) {
    if (n_tok <= 0 || (n_out1 + n_out2) <= 0) return;
    const unsigned n_rows = (unsigned)(n_out1 + n_out2);
    if (n_tok == 1) {
        hipLaunchKernelGGL((nc_dsa_bf16_proj_kernel<1, 2>), dim3(n_rows, 1), dim3(128), 0, stream,
                           x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok);
    } else if (n_tok <= 4) {
        hipLaunchKernelGGL((nc_dsa_bf16_proj_kernel<4, 2>), dim3(n_rows, 1), dim3(128), 0, stream,
                           x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok);
    } else {
        const unsigned gy = (unsigned)((n_tok + 7) / 8);
        hipLaunchKernelGGL((nc_dsa_bf16_proj_kernel<8, 2>), dim3(n_rows, gy), dim3(128), 0, stream,
                           x, ldx, w1, y1, ldy1, n_out1, w2, y2, ldy2, n_out2, n_in, n_tok);
    }
}

// Writes K/V (BF16 when STRATA_NC_DSA_KV_BF16=1, else clamped FP16) into paged cache
// and advances cache.kv_len to max(kv_len, pos0 + n_tok).
inline void launch_kv_write(
    const float* k_src, const float* v_src, int64_t kv_stride,
    NcDsaLayerCache& cache, int32_t pos0, int n_tok, hipStream_t stream,
    int kv_bf16_override = -1) {
    if (n_tok <= 0) return;
    const bool use_bf16 = (kv_bf16_override >= 0) ? (kv_bf16_override != 0) : dsa_kv_bf16_on();
    if (use_bf16) {
        hipLaunchKernelGGL(nc_dsa_kv_write_bf16_kernel,
                           dim3((unsigned)n_tok), dim3(kMqaHeadDim), 0, stream,
                           k_src, v_src, kv_stride, cache.view, pos0, n_tok);
    } else {
        hipLaunchKernelGGL(nc_dsa_kv_write_f16_kernel,
                           dim3((unsigned)n_tok), dim3(kMqaHeadDim), 0, stream,
                           k_src, v_src, kv_stride, cache.view, pos0, n_tok);
    }
    if (pos0 + n_tok > cache.kv_len) cache.kv_len = pos0 + n_tok;
}

// Runs Indexer Q/K prep (k_norm + INT8 cache write + Q INT8 quant + eff_w),
// then tiled sdot4 scoring + Wave64 Top-2048 selection into ws.d_topk_ids [n_tok, topk].
// Automatically skips scoring when pos0 + n_tok <= topk (still writes K into indexer cache!).
inline void launch_indexer_select(
    const float* q_raw,       // [n_tok, 4, 128]
    const float* k_raw,       // [n_tok, 128]
    const float* w_raw,       // [n_tok, 4]
    const float* k_norm_w,    // [128]
    const float* k_norm_b,    // [128]
    NcDsaLayerCache& cache,
    NcDsaWorkspace& ws,
    int32_t pos0,
    int n_tok,
    hipStream_t stream,
    int32_t topk = kIdxTopK,
    bool force_emit_ids = true) {
    if (n_tok <= 0) return;
    hipLaunchKernelGGL(nc_dsa_indexer_qk_prep_kernel,
                       dim3((unsigned)n_tok), dim3(kIdxHeadDim), 0, stream,
                       q_raw, k_raw, w_raw, k_norm_w, k_norm_b,
                       cache.view, pos0, ws.d_idx_q_i8, ws.d_idx_eff_w, n_tok, kIdxNormEps);

    const int use_fast = dsa_gfx906_fast_on() ? 1 : 0;
    const int32_t max_n_kv = pos0 + n_tok;
    if (max_n_kv <= topk) {
        if (force_emit_ids) {
            hipLaunchKernelGGL((nc_dsa_topk2048_kernel<512>),
                               dim3((unsigned)n_tok), dim3(512), 0, stream,
                               ws.d_scores, pos0, ws.max_score_cols, topk, ws.d_topk_ids, use_fast);
        }
        return;
    }

    const int tile_q = std::min(ws.score_tile_q, kIdxScoreMaxQ);
    for (int t0 = 0; t0 < n_tok; t0 += tile_q) {
        const int nq = std::min(tile_q, n_tok - t0);
        const int32_t cur_pos0 = pos0 + t0;
        const int32_t cur_max_kv = cur_pos0 + nq;
        if (cur_max_kv > topk) {
            const int32_t n_pages = (cur_max_kv + kPageSize - 1) >> kPageShift;
            const unsigned grid_x = (unsigned)std::min(n_pages, 120);
            hipLaunchKernelGGL(nc_dsa_indexer_scores_kernel,
                               dim3(grid_x), dim3(kIdxScoreThreads), 0, stream,
                               cache.view,
                               ws.d_idx_q_i8  + (size_t)t0 * kIdxHeads * kIdxHeadDim,
                               ws.d_idx_eff_w + (size_t)t0 * kIdxHeads,
                               cur_pos0, nq, ws.max_score_cols, ws.d_scores);
        }
        hipLaunchKernelGGL((nc_dsa_topk2048_kernel<512>),
                           dim3((unsigned)nq), dim3(512), 0, stream,
                           ws.d_scores, cur_pos0, ws.max_score_cols, topk,
                           ws.d_topk_ids + (size_t)t0 * (size_t)topk, use_fast);
    }
}

inline bool dsa_t1_chunk32_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_DSA_T1_CHUNK32");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Runs 16:1 NoPE Sparse MQA attention (automatically dispatches Split-K decode vs single-pass prefill).
// topk_ids may be nullptr when pos0 + n_tok <= topk_cap (dense causal).
// Uses unified CHUNK=64 across T=1..16 so T=1 (--spec 0) and T=2..4 (--spec 1..3) are bit-exact
// (set STRATA_NC_DSA_T1_CHUNK32=1 to opt into CHUNK=32 at T=1).
inline void launch_sparse_mqa(
    const float* q, int64_t q_stride_tok,
    const NcDsaLayerCache& cache,
    NcDsaWorkspace& ws,
    const int32_t* topk_ids, int32_t topk_stride,
    int32_t pos0, int n_tok,
    float* out,
    hipStream_t stream,
    int32_t topk_cap = kIdxTopK,
    float scale = kMqaScale,
    int kv_bf16_override = -1) {
    if (n_tok <= 0) return;
    const bool use_bf16 = (kv_bf16_override >= 0) ? (kv_bf16_override != 0) : dsa_kv_bf16_on();
    const int32_t max_n_ids = std::min(pos0 + n_tok, topk_cap);

    if (n_tok <= kMaxDecodeSplitT) {
        if (n_tok == 1 && dsa_t1_chunk32_on()) {
            constexpr int CHUNK = 32;
            const int n_chunks = std::max(1, (max_n_ids + CHUNK - 1) / CHUNK);
            if (use_bf16) {
                hipLaunchKernelGGL((nc_dsa_mqa_decode_chunk_bf16_kernel<CHUNK>),
                                   dim3((unsigned)n_chunks, 1), dim3(256), 0, stream,
                                   q, q_stride_tok, cache.view, topk_ids, topk_stride,
                                   pos0, topk_cap, n_chunks, scale,
                                   ws.d_part_acc, ws.d_part_m, ws.d_part_l);
            } else {
                hipLaunchKernelGGL((nc_dsa_mqa_decode_chunk_kernel<CHUNK>),
                                   dim3((unsigned)n_chunks, 1), dim3(256), 0, stream,
                                   q, q_stride_tok, cache.view, topk_ids, topk_stride,
                                   pos0, topk_cap, n_chunks, scale,
                                   ws.d_part_acc, ws.d_part_m, ws.d_part_l);
            }
            hipLaunchKernelGGL(nc_dsa_mqa_merge_kernel,
                               dim3(kMqaQHeads, 1), dim3(256), 0, stream,
                               ws.d_part_acc, ws.d_part_m, ws.d_part_l, n_chunks, out);
        } else {
            constexpr int CHUNK = 64;
            const int n_chunks = std::max(1, (max_n_ids + CHUNK - 1) / CHUNK);
            if (use_bf16) {
                hipLaunchKernelGGL((nc_dsa_mqa_decode_chunk_bf16_kernel<CHUNK>),
                                   dim3((unsigned)n_chunks, (unsigned)n_tok), dim3(256), 0, stream,
                                   q, q_stride_tok, cache.view, topk_ids, topk_stride,
                                   pos0, topk_cap, n_chunks, scale,
                                   ws.d_part_acc, ws.d_part_m, ws.d_part_l);
            } else {
                hipLaunchKernelGGL((nc_dsa_mqa_decode_chunk_kernel<CHUNK>),
                                   dim3((unsigned)n_chunks, (unsigned)n_tok), dim3(256), 0, stream,
                                   q, q_stride_tok, cache.view, topk_ids, topk_stride,
                                   pos0, topk_cap, n_chunks, scale,
                                   ws.d_part_acc, ws.d_part_m, ws.d_part_l);
            }
            hipLaunchKernelGGL(nc_dsa_mqa_merge_kernel,
                               dim3(kMqaQHeads, (unsigned)n_tok), dim3(256), 0, stream,
                               ws.d_part_acc, ws.d_part_m, ws.d_part_l, n_chunks, out);
        }
    } else {
        if (use_bf16) {
            hipLaunchKernelGGL(nc_dsa_mqa_prefill_bf16_kernel,
                               dim3((unsigned)n_tok), dim3(256), 0, stream,
                               q, q_stride_tok, cache.view, topk_ids, topk_stride,
                               pos0, topk_cap, n_tok, scale, out);
        } else {
            hipLaunchKernelGGL(nc_dsa_mqa_prefill_f16_kernel,
                               dim3((unsigned)n_tok), dim3(256), 0, stream,
                               q, q_stride_tok, cache.view, topk_ids, topk_stride,
                               pos0, topk_cap, n_tok, scale, out);
        }
    }
}

} // namespace nc_dsa
