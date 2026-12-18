#pragma once
// gfx906_nc_common.cuh — Standalone AMD MI50 (gfx906) Wave64 primitives for NemoChonk-95B.
//
// Zero dependency on Qwen4/Flash-Next headers. Every device helper is designed for
// 0 B VGPR/SGPR spill and 0 B private-segment scratch on gfx906 (Wave64, 60 CUs,
// 64 KB LDS/CU, native 1-cycle sdot4 & fdot2, 876.7 GB/s HBM2).

#include "nc_format.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#if !defined(NC_DISABLE_ROCBLAS) && __has_include(<rocblas/rocblas.h>)
#define NC_HAVE_ROCBLAS 1
#include <rocblas/rocblas.h>
#endif

namespace nc {

// ============================================================================
// Convenience Kernel Constants (complementing nc_format.h)
// ============================================================================
inline constexpr float NC_NORM_EPS       = 1e-5f;
inline constexpr float NC_MAX_FORGET     = 0.1f;
inline constexpr float NC_CLAMP_SCALE    = 16.0f;
inline constexpr int   NC_DENSE_FFN_DIM  = NC_DENSE_HIDDEN;
inline constexpr int   NC_SHARED_FFN_DIM = NC_MOE_SHARED_HIDDEN;

// 32-Layer Gated DeltaProduct (GDP) shorthand constants
inline constexpr int   NC_GDP_NH         = NC_GDP_N_QK_HEADS;       // 24
inline constexpr int   NC_GDP_KD         = NC_GDP_QK_HEAD_DIM;      // 128
inline constexpr int   NC_GDP_VD         = NC_GDP_V_HEAD_DIM;       // 64
inline constexpr int   NC_GDP_H_STEPS    = NC_GDP_NUM_HOUSEHOLDER;  // 3
inline constexpr int   NC_GDP_CONV_STATE = NC_GDP_CONV_K - 1;       // 3
inline constexpr int   NC_GDP_OUT_DIM    = NC_GDP_O_DIM;            // 1536
inline constexpr float NC_GDP_L2_EPS     = 1e-6f;
inline constexpr float NC_GDP_Q_SCALE    = 0.08838834764831844f;    // 1 / sqrt(128)

// ============================================================================
// Quantized Block Layouts
// ============================================================================
// Raw GGML block_q8_0: 34 bytes / 32 values (matches strata-quant-common.h bit-for-bit).
struct NcQ80Block {
    uint16_t d;      // IEEE FP16 scale bits
    int8_t   qs[32];
};
static_assert(sizeof(NcQ80Block) == 34, "NcQ80Block must be 34 bytes");

// GPU fast-path quantized activation block: 36 bytes = 9 uint32s (4-byte aligned!).
// 4-byte alignment guarantees hardware SMEM s_load_dwordx4 broadcast across Wave64,
// and FP32 scale eliminates FP16 underflow/overflow & cvt instructions in inner loops.
struct alignas(4) NcQ8Act {
    float  d;
    int8_t qs[32];
};
static_assert(sizeof(NcQ8Act) == 36, "NcQ8Act must be 36 bytes (9 uint32s)");

// 64-row SoA tile of Q8_0 weights for 1 K-block (32 elements):
//   [0..127]     : uint16_t d[64]     (64 FP16 scales, 1 per row)
//   [128..1151]  : int8_t   qs_lo[64][16] (16 B/row = 4 x uint32 per lane)
//   [1152..2175] : int8_t   qs_hi[64][16] (16 B/row = 4 x uint32 per lane)
// Total = 2,176 B/tile == 64 * 34 B (exact +0 B in-place repack!).
constexpr std::size_t NC_Q8_SOA64_TILE_BYTES = 2176u;

// ============================================================================
// Address-Space / Non-Temporal Load / Uniform Pointer Helpers (gfx906)
// ============================================================================
using NcGPtr    = const uint8_t __attribute__((address_space(1)))*;
using NcCU32P   = const uint32_t __attribute__((address_space(4)))*;
using NcU32x4a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using NcU32x4a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using NcF32x4a16 = float __attribute__((ext_vector_type(4), aligned(16)));

__device__ __forceinline__ int nc_readfirstlane_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t nc_readfirstlane_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ int nc_lane_id() {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<int>(__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)));
#else
    return static_cast<int>(threadIdx.x) & 63;
#endif
}

__device__ __forceinline__ NcGPtr nc_u_gptr(const void* p) {
    const uint64_t v = reinterpret_cast<uintptr_t>(p);
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t u = (uint64_t(nc_readfirstlane_u32(uint32_t(v >> 32))) << 32) |
                       uint64_t(nc_readfirstlane_u32(uint32_t(v)));
    return reinterpret_cast<NcGPtr>(u);
#else
    return reinterpret_cast<NcGPtr>(v);
#endif
}

__device__ __forceinline__ NcCU32P nc_u_cptr(const void* p) {
    const uint64_t v = reinterpret_cast<uintptr_t>(p);
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t u = (uint64_t(nc_readfirstlane_u32(uint32_t(v >> 32))) << 32) |
                       uint64_t(nc_readfirstlane_u32(uint32_t(v)));
    return reinterpret_cast<NcCU32P>(u);
#else
    return reinterpret_cast<NcCU32P>(v);
#endif
}

__device__ __forceinline__ NcU32x4a16 nc_nt_load_u32x4a16(NcGPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(
        reinterpret_cast<const NcU32x4a16 __attribute__((address_space(1)))*>(base + byte_off));
}

__device__ __forceinline__ NcU32x4a4 nc_nt_load_u32x4a4(NcGPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(
        reinterpret_cast<const NcU32x4a4 __attribute__((address_space(1)))*>(base + byte_off));
}

__device__ __forceinline__ uint16_t nc_nt_load_u16(NcGPtr base, uint32_t byte_off) {
    return __builtin_nontemporal_load(
        reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(base + byte_off));
}

// ============================================================================
// gfx906 Native Dot-Product Intrinsics (1-cycle sdot4 & fdot2)
// ============================================================================
__device__ __forceinline__ int nc_sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    int s = c;
    s += int(int8_t(a & 0xff)) * int(int8_t(b & 0xff));
    s += int(int8_t((a >> 8) & 0xff)) * int(int8_t((b >> 8) & 0xff));
    s += int(int8_t((a >> 16) & 0xff)) * int(int8_t((b >> 16) & 0xff));
    s += int(int8_t((a >> 24) & 0xff)) * int(int8_t((b >> 24) & 0xff));
    return s;
#endif
}

__device__ __forceinline__ float nc_fdot2(__half2 a, __half2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    typedef _Float16 nc_f16x2 __attribute__((ext_vector_type(2)));
    nc_f16x2 fa = *reinterpret_cast<const nc_f16x2*>(&a);
    nc_f16x2 fb = *reinterpret_cast<const nc_f16x2*>(&b);
    return __builtin_amdgcn_fdot2(fa, fb, c, false);
#else
    return fmaf(__low2float(a), __low2float(b), fmaf(__high2float(a), __high2float(b), c));
#endif
}

// ============================================================================
// Scalar Format Conversions (BF16 <-> F32, FP16 <-> F32) & Activations
// ============================================================================
__host__ __device__ __forceinline__ float nc_bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
#if defined(__HIP_DEVICE_COMPILE__)
    f = __uint_as_float(u);
#else
    __builtin_memcpy(&f, &u, sizeof(float));
#endif
    return f;
}

__host__ __device__ __forceinline__ uint16_t nc_f32_to_bf16(float f) {
    uint32_t u;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(f);
#else
    __builtin_memcpy(&u, &f, sizeof(uint32_t));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((u >> 16) | 0x0040u); // quiet NaN
    }
    u += 0x7fffu + ((u >> 16) & 1u); // RNE
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float nc_half_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t nc_f32_to_half_bits(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) {
    // Matches FLA / gdp_log_decay.py threshold=20.0 verbatim
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float nc_clamped_relu2_val(float x, float clamp_scale, float inv_clamp_scale) {
    // Matches mlp.py: relu(clamp_scale * tanh(x / clamp_scale))^2
    const float c = clamp_scale * tanhf(x * inv_clamp_scale);
    const float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

// ============================================================================
// Pure-DPP Wave64 & Half-Wave32 Reductions (0 LDS, 0 ds_bpermute, 0 spill)
// ============================================================================
__device__ __forceinline__ float nc_wave_sum64_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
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
#else
    return v;
#endif
}

__device__ __forceinline__ float nc_wave_max64_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return fmaxf(fmaxf(r0, r16), fmaxf(r32, r48));
#else
    return v;
#endif
}

// Independent 32-lane half-wave sum (lanes 0..31 and lanes 32..63 reduce separately).
__device__ __forceinline__ float nc_wave_sum32_dpp(float v, int lane64) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return (lane64 < 32) ? (r0 + r16) : (r32 + r48);
#else
    (void) lane64;
    return v;
#endif
}

// Independent 32-lane half-wave max (ideal for QK=32 block quantization inside Wave64!).
__device__ __forceinline__ float nc_wave_max32_dpp(float v, int lane64) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return (lane64 < 32) ? fmaxf(r0, r16) : fmaxf(r32, r48);
#else
    (void) lane64;
    return v;
#endif
}

// ============================================================================
// In-Register 32-Lane Activation Quantizers (Q8Act 36B & GGML Q8_0 34B)
// ============================================================================
__device__ __forceinline__ void nc_quant32_to_q8act_and_q80(
    float val, int lane64, NcQ8Act* dst_act, NcQ80Block* dst_q80) {
    const float amax = nc_wave_max32_dpp(fabsf(val), lane64);
    const float d = amax * (1.0f / 127.0f);
    const int l32 = lane64 & 31;
    if (dst_act) {
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        float qf = rintf(val * inv_d);
        qf = fminf(127.0f, fmaxf(-127.0f, qf));
        dst_act->qs[l32] = static_cast<int8_t>(static_cast<int>(qf));
        if (l32 == 0) dst_act->d = d;
    }
    if (dst_q80) {
        const uint16_t d16 = nc_f32_to_half_bits(d);
        const float d_f32 = nc_half_bits_to_f32(d16);
        const float inv_d = (d_f32 > 0.0f) ? (1.0f / d_f32) : 0.0f;
        float qf = rintf(val * inv_d);
        qf = fminf(127.0f, fmaxf(-127.0f, qf));
        dst_q80->qs[l32] = static_cast<int8_t>(static_cast<int>(qf));
        if (l32 == 0) dst_q80->d = d16;
    }
}

// Non-negative activation quantizer (e.g. ClampedReLU2 in [0, 256]):
// Uses full 8-bit [0, 255] resolution with exact FP32 scale (2x finer than signed [0, 127]),
// storing shifted int8 `q - 128` in [-128, 127] so gfx906 `sdot4` computes:
//   sum(w_i * q_i) = sum(w_i * (q_i - 128)) + 128 * sum(w_i)
// with zero precision loss and exact 0.0f output when amax == 0.
__device__ __forceinline__ void nc_quant32_nonneg_to_u8act(
    float val, int lane64, NcQ8Act* dst_act) {
    const float amax = nc_wave_max32_dpp(val, lane64);
    const float d = amax * (1.0f / 255.0f);
    const float inv_d = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
    const int l32 = lane64 & 31;
    int q = __float2int_rn(val * inv_d);
    q = (q < 0) ? 0 : ((q > 255) ? 255 : q);
    dst_act->qs[l32] = static_cast<int8_t>(q - 128);
    if (l32 == 0) dst_act->d = d;
}

inline bool nc_ffn_u8_act_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_FFN_U8_ACT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// Standalone F32 -> Q8Act / Q8_0 quantization kernel (0 B spill, 0 LDS).
template <bool WRITE_ACT, bool WRITE_Q80>
__launch_bounds__(256, 4)
__global__ void nc_quantize_f32_q8_kernel(
    const float* __restrict__ x,
    NcQ8Act* __restrict__ out_act,
    NcQ80Block* __restrict__ out_q80,
    int64_t num_blocks) {
    const int tid = int(threadIdx.x);
    const int lane64 = tid & 63;
    const int half_in_cta = tid >> 5; // 0..7 (8 blocks of 32 per CTA)
    const int l32 = tid & 31;
    const int64_t blk = int64_t(blockIdx.x) * 8 + half_in_cta;
    if (blk >= num_blocks) return;

    const float val = x[blk * 32 + l32];
    nc_quant32_to_q8act_and_q80(
        val, lane64,
        WRITE_ACT ? (out_act + blk) : nullptr,
        WRITE_Q80 ? (out_q80 + blk) : nullptr);
}

inline void nc_quantize_f32_to_q8(
    const float* x, NcQ8Act* out_act, NcQ80Block* out_q80, int64_t num_elems, hipStream_t st) {
    if (num_elems <= 0) return;
    const int64_t nb = num_elems >> 5;
    const unsigned grid = static_cast<unsigned>((nb + 7) / 8);
    if (out_act && out_q80) {
        nc_quantize_f32_q8_kernel<true, true><<<grid, 256, 0, st>>>(x, out_act, out_q80, nb);
    } else if (out_act) {
        nc_quantize_f32_q8_kernel<true, false><<<grid, 256, 0, st>>>(x, out_act, nullptr, nb);
    } else if (out_q80) {
        nc_quantize_f32_q8_kernel<false, true><<<grid, 256, 0, st>>>(x, nullptr, out_q80, nb);
    }
}

// ============================================================================
// HIP & rocBLAS Helpers
// ============================================================================
inline void nc_hip_check(hipError_t err, const char* expr, const char* file, int line) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "[nc] HIP error %d (%s) at %s:%d in %s\n",
                     int(err), hipGetErrorString(err), file, line, expr);
        std::abort();
    }
}
#define NC_HIP_CHECK(x) ::nc::nc_hip_check((x), #x, __FILE__, __LINE__)

#if defined(NC_HAVE_ROCBLAS)
class NcRocblasHandle {
public:
    NcRocblasHandle() {
        rocblas_status st = rocblas_create_handle(&h_);
        if (st != rocblas_status_success) {
            std::fprintf(stderr, "[nc] rocblas_create_handle failed: %d\n", int(st));
            std::abort();
        }
    }
    ~NcRocblasHandle() {
        if (h_) rocblas_destroy_handle(h_);
    }
    NcRocblasHandle(const NcRocblasHandle&) = delete;
    NcRocblasHandle& operator=(const NcRocblasHandle&) = delete;

    rocblas_handle get(hipStream_t stream) {
        rocblas_set_stream(h_, stream);
        return h_;
    }

private:
    rocblas_handle h_ = nullptr;
};

inline rocblas_handle nc_get_rocblas(hipStream_t stream) {
    static NcRocblasHandle inst;
    return inst.get(stream);
}
#endif

} // namespace nc
