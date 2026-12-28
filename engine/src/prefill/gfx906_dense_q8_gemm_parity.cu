// engine/src/prefill/gfx906_dense_q8_gemm_parity.cu
// Standalone parity + microbenchmark for Stage Q4-15 Direct Q8_0 (SoA64 + SoA16) W8A8 sdot4 Prefill GEMM.
// Compiles cleanly in ~5s on MI50 (zero dependency on strata_kernels / native_mmvq / iq_kernels).

#include "gfx906_dense_i8_gemm.cuh"
#include "dense_i8.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::prefill::gfx906_q8;

#define HIP_CK(call)                                                                                    \
    do {                                                                                                \
        hipError_t _e = (call);                                                                         \
        if (_e != hipSuccess) {                                                                         \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e));   \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

struct Q80BlockHost {
    uint16_t d_bits;
    int8_t qs[32];
};

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    uint32_t res = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static std::vector<Q80BlockHost> make_q8_0_weights(int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);
    const int nb = K / 32;
    std::vector<Q80BlockHost> blocks(static_cast<size_t>(N) * nb);
    for (int r = 0; r < N; ++r) {
        for (int kb = 0; kb < nb; ++kb) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = dist(rng);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const float d = amax / 127.0f;
            const uint16_t d_bits = f32_to_f16_bits(d);
            const float d_eff = f16_bits_to_f32(d_bits);
            const float inv = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            Q80BlockHost& b = blocks[static_cast<size_t>(r) * nb + kb];
            b.d_bits = d_bits;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::nearbyint(vals[i] * inv));
                q = std::max(-127, std::min(127, q));
                b.qs[i] = static_cast<int8_t>(q);
            }
        }
    }
    return blocks;
}

static std::vector<uint8_t> pack_soa64(const std::vector<Q80BlockHost>& blocks, int N, int K) {
    const int nb = K / 32;
    const int n_rt = N / 64;
    std::vector<uint8_t> out(static_cast<size_t>(n_rt) * nb * kWSoaTileBytes, 0);
    for (int rt = 0; rt < n_rt; ++rt) {
        for (int kb = 0; kb < nb; ++kb) {
            uint8_t* tp = out.data() + (static_cast<size_t>(rt) * nb + kb) * kWSoaTileBytes;
            for (int r = 0; r < 64; ++r) {
                const Q80BlockHost& b = blocks[static_cast<size_t>(rt * 64 + r) * nb + kb];
                std::memcpy(tp + static_cast<size_t>(r) * 2u, &b.d_bits, 2u);
                std::memcpy(tp + 128u + static_cast<size_t>(r) * 16u, b.qs, 16u);
                std::memcpy(tp + 1152u + static_cast<size_t>(r) * 16u, b.qs + 16, 16u);
            }
        }
    }
    return out;
}

static std::vector<uint8_t> pack_soa16(const std::vector<Q80BlockHost>& blocks, int N, int K) {
    const int nb = K / 32;
    const int n_rt = N / 16;
    const int n_kt = nb / 4;
    std::vector<uint8_t> out(static_cast<size_t>(n_rt) * n_kt * kWSoaTileBytes, 0);
    for (int rt = 0; rt < n_rt; ++rt) {
        for (int kt = 0; kt < n_kt; ++kt) {
            uint8_t* tp = out.data() + (static_cast<size_t>(rt) * n_kt + kt) * kWSoaTileBytes;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int kb = kt * 4 + k4;
                for (int r = 0; r < 16; ++r) {
                    const int l = (k4 << 4) | r;
                    const Q80BlockHost& b = blocks[static_cast<size_t>(rt * 16 + r) * nb + kb];
                    std::memcpy(tp + static_cast<size_t>(l) * 2u, &b.d_bits, 2u);
                    std::memcpy(tp + 128u + static_cast<size_t>(l) * 16u, b.qs, 16u);
                    std::memcpy(tp + 1152u + static_cast<size_t>(l) * 16u, b.qs + 16, 16u);
                }
            }
        }
    }
    return out;
}

enum ActMode { kActNormal = 0, kActOutlier = 1, kActEdge = 2 };

static std::vector<uint16_t> make_f16_act(int T, int K, ActMode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    std::vector<uint16_t> x(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            float v = dist(rng);
            if (mode == kActOutlier && ((k % 64) == 7 || (k % 128) == 91)) {
                v *= 80.0f;
            } else if (mode == kActEdge) {
                if (t == 0) v = 0.0f;
                else if (t == 1) v = (k & 1) ? 1e-5f : -1e-5f;
                else if (t == 2) v = (k == 0) ? 500.0f : 0.0f;
            }
            x[static_cast<size_t>(t) * K + k] = f32_to_f16_bits(v);
        }
    }
    return x;
}

static std::vector<double> cpu_ref_f16(const std::vector<uint16_t>& X, const std::vector<Q80BlockHost>& W,
                                       int T, int N, int K, bool quant_x_q8) {
    const int nb = K / 32;
    std::vector<float> xf(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int kb = 0; kb < nb; ++kb) {
            float v[32];
            float m = 0.0f;
            for (int i = 0; i < 32; ++i) {
                v[i] = f16_bits_to_f32(X[static_cast<size_t>(t) * K + kb * 32 + i]);
                m = std::max(m, std::fabs(v[i]));
            }
            if (quant_x_q8) {
                const float d = m > 0.0f ? (m * (1.0f / 127.0f)) : 0.0f;
                const float inv = m > 0.0f ? (127.0f / m) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::nearbyint(v[i] * inv));
                    q = std::max(-127, std::min(127, q));
                    xf[static_cast<size_t>(t) * K + kb * 32 + i] = static_cast<float>(q) * d;
                }
            } else {
                for (int i = 0; i < 32; ++i) xf[static_cast<size_t>(t) * K + kb * 32 + i] = v[i];
            }
        }
    }
    std::vector<double> Y(static_cast<size_t>(T) * N, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int kb = 0; kb < nb; ++kb) {
                const Q80BlockHost& b = W[static_cast<size_t>(n) * nb + kb];
                const double wd = static_cast<double>(f16_bits_to_f32(b.d_bits));
                double sub = 0.0;
                for (int i = 0; i < 32; ++i) {
                    sub += static_cast<double>(xf[static_cast<size_t>(t) * K + kb * 32 + i]) *
                           static_cast<double>(b.qs[i]);
                }
                s += wd * sub;
            }
            Y[static_cast<size_t>(t) * N + n] = s;
        }
    }
    return Y;
}

struct ErrStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    int64_t nonfinite = 0;
};

static ErrStats compare_y(const std::vector<float>& got, int64_t ldy, const std::vector<double>& ref, int T, int N) {
    ErrStats s;
    double se = 0.0, sr = 0.0, mr = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            const float g = got[static_cast<size_t>(t) * ldy + n];
            const double r = ref[static_cast<size_t>(t) * N + n];
            if (!std::isfinite(g)) { ++s.nonfinite; continue; }
            const double d = std::fabs(static_cast<double>(g) - r);
            se += d * d;
            sr += r * r;
            s.max_abs = std::max(s.max_abs, d);
            mr = std::max(mr, std::fabs(r));
        }
    }
    s.rel_l2 = sr > 0.0 ? std::sqrt(se / sr) : s.max_abs;
    s.max_rel = mr > 0.0 ? (s.max_abs / mr) : s.max_abs;
    return s;
}

__global__ void bench_dequant_soa64_f16(const uint8_t* __restrict__ base, int N, int nb, __half* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * nb * 4;
    if (i >= total) return;
    const int64_t g = i >> 2, r = g / nb, gi = g % nb;
    const int piece = static_cast<int>(i & 3);
    const int64_t rt = r >> 6, rl = r & 63;
    const uint8_t* tp = base + (rt * nb + gi) * kWSoaTileBytes;
    const float d = __half2float(reinterpret_cast<const __half*>(tp)[rl]);
    const uint8_t* qp = tp + ((piece < 2) ? (128ll + rl * 16ll + piece * 8ll) : (1152ll + rl * 16ll + (piece - 2) * 8ll));
    const int2 qw = *reinterpret_cast<const int2*>(qp);
    __align__(16) __half v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k]     = __float2half(static_cast<float>(static_cast<int8_t>((qw.x >> (8 * k)) & 0xFF)) * d);
        v[k + 4] = __float2half(static_cast<float>(static_cast<int8_t>((qw.y >> (8 * k)) & 0xFF)) * d);
    }
    *reinterpret_cast<uint4*>(out + r * (nb * 32) + gi * 32 + 8 * piece) = *reinterpret_cast<const uint4*>(v);
}

__global__ void bench_dequant_soa16_f16(const uint8_t* __restrict__ base, int N, int nb, __half* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * nb * 4;
    if (i >= total) return;
    const int64_t g = i >> 2, r = g / nb, gi = g % nb;
    const int piece = static_cast<int>(i & 3);
    const int64_t rt = r >> 4, rl = r & 15;
    const int64_t kt = gi >> 2, k4 = gi & 3;
    const int64_t l = (k4 << 4) | rl;
    const int64_t n_kt = nb >> 2;
    const uint8_t* tp = base + (rt * n_kt + kt) * kWSoaTileBytes;
    const float d = __half2float(reinterpret_cast<const __half*>(tp)[l]);
    const uint8_t* qp = tp + ((piece < 2) ? (128ll + l * 16ll + piece * 8ll) : (1152ll + l * 16ll + (piece - 2) * 8ll));
    const int2 qw = *reinterpret_cast<const int2*>(qp);
    __align__(16) __half v[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k]     = __float2half(static_cast<float>(static_cast<int8_t>((qw.x >> (8 * k)) & 0xFF)) * d);
        v[k + 4] = __float2half(static_cast<float>(static_cast<int8_t>((qw.y >> (8 * k)) & 0xFF)) * d);
    }
    *reinterpret_cast<uint4*>(out + r * (nb * 32) + gi * 32 + 8 * piece) = *reinterpret_cast<const uint4*>(v);
}

// variant: 0 = auto launcher, 1 = 64x128, 2 = 64x64, 3 = sgpr (SoA64 zero-LDS)
static bool test_variant(int variant, const char* vname, bool soa16, int T, int N, int K, int64_t ldy,
                         ActMode mode, size_t scratch_cap_override = 0) {
    const auto w_blocks = make_q8_0_weights(N, K, 1001u + N + K);
    const auto w_soa = soa16 ? pack_soa16(w_blocks, N, K) : pack_soa64(w_blocks, N, K);
    const auto x_f16 = make_f16_act(T, K, mode, 2002u + T + static_cast<int>(mode) * 17);
    const auto ref_q8 = cpu_ref_f16(x_f16, w_blocks, T, N, K, true);
    const auto ref_f16 = cpu_ref_f16(x_f16, w_blocks, T, N, K, false);

    uint16_t* d_x = nullptr;
    uint8_t* d_w = nullptr;
    uint8_t* d_scratch = nullptr;
    float* d_y = nullptr;
    const size_t x_bytes = x_f16.size() * sizeof(uint16_t);
    const size_t nb = static_cast<size_t>(K / 32);
    const size_t full_scratch = static_cast<size_t>((T + 63) / 64) * nb * kXSoaTileBytes;
    const size_t scratch_bytes = scratch_cap_override > 0 ? scratch_cap_override : full_scratch;
    const size_t y_elems = static_cast<size_t>(T) * static_cast<size_t>(ldy);

    HIP_CK(hipMalloc(&d_x, x_bytes));
    HIP_CK(hipMalloc(&d_w, w_soa.size()));
    HIP_CK(hipMalloc(&d_scratch, scratch_bytes));
    HIP_CK(hipMalloc(&d_y, y_elems * sizeof(float)));
    HIP_CK(hipMemcpy(d_x, x_f16.data(), x_bytes, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_w, w_soa.data(), w_soa.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemset(d_y, 0x5a, y_elems * sizeof(float)));

    hipStream_t st = nullptr;
    if (variant == 0) {
        if (!launch_dense_q8_gemm(d_x, d_w, soa16, d_y, T, N, K, ldy, d_scratch, scratch_bytes, st)) {
            std::fprintf(stderr, "FAIL %s launch returned false (T=%d N=%d K=%d)\n", vname, T, N, K);
            return false;
        }
    } else if (variant == 3) {
        if (!strata::prefill::gfx906_q8_sgpr::launch_dense_q8_sgpr_gemm(
                d_x, d_w, d_y, T, N, K, ldy, d_scratch, scratch_bytes, st)) {
            std::fprintf(stderr, "FAIL %s sgpr launch returned false (T=%d N=%d K=%d)\n", vname, T, N, K);
            return false;
        }
    } else {
        const int n_tt = (T + 63) >> 6;
        hipLaunchKernelGGL(gfx906_quant_f16_to_q8_soa64_kernel, dim3(static_cast<unsigned>(nb), static_cast<unsigned>(n_tt)),
                           dim3(128), 0, st, reinterpret_cast<const __half*>(d_x), d_scratch, T, K);
        if (variant == 1) {
            const unsigned grid = static_cast<unsigned>(n_tt * ((N + 127) / 128));
            if (!soa16) hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x128_kernel<false>), dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, ldy, T, N, K);
            else        hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x128_kernel<true>),  dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, ldy, T, N, K);
        } else {
            const unsigned grid = static_cast<unsigned>(n_tt * ((N + 63) / 64));
            if (!soa16) hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x64_kernel<false>), dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, ldy, T, N, K);
            else        hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x64_kernel<true>),  dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, ldy, T, N, K);
        }
    }
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> h_y(y_elems);
    HIP_CK(hipMemcpy(h_y.data(), d_y, y_elems * sizeof(float), hipMemcpyDeviceToHost));

    int64_t bit_diff = 0;
    if (variant == 3) {
        // Verify bit-for-bit identical output vs Stage Q4-15 64x128 kernel (same sdot4/fmac K-order).
        const int n_tt = (T + 63) >> 6;
        uint8_t* d_ref_sc = nullptr;
        float* d_ref_y = nullptr;
        HIP_CK(hipMalloc(&d_ref_sc, full_scratch));
        HIP_CK(hipMalloc(&d_ref_y, y_elems * sizeof(float)));
        HIP_CK(hipMemset(d_ref_y, 0x5a, y_elems * sizeof(float)));
        hipLaunchKernelGGL(gfx906_quant_f16_to_q8_soa64_kernel, dim3(static_cast<unsigned>(nb), static_cast<unsigned>(n_tt)),
                           dim3(128), 0, st, reinterpret_cast<const __half*>(d_x), d_ref_sc, T, K);
        const unsigned grid = static_cast<unsigned>(n_tt * ((N + 127) / 128));
        hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x128_kernel<false>), dim3(grid), dim3(256), 0, st,
                           d_ref_sc, d_w, d_ref_y, ldy, T, N, K);
        HIP_CK(hipDeviceSynchronize());
        std::vector<float> h_ref(y_elems);
        HIP_CK(hipMemcpy(h_ref.data(), d_ref_y, y_elems * sizeof(float), hipMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < N; ++c) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &h_y[static_cast<size_t>(t) * ldy + c], 4);
                std::memcpy(&b, &h_ref[static_cast<size_t>(t) * ldy + c], 4);
                if (a != b) ++bit_diff;
            }
        }
        HIP_CK(hipFree(d_ref_sc));
        HIP_CK(hipFree(d_ref_y));
    }

    const ErrStats e_exact = compare_y(h_y, ldy, ref_q8, T, N);
    const ErrStats e_f16 = compare_y(h_y, ldy, ref_f16, T, N);

    int64_t pad_corrupt = 0;
    for (int t = 0; t < T; ++t) {
        for (int64_t c = N; c < ldy; ++c) {
            uint32_t bits = 0;
            std::memcpy(&bits, &h_y[static_cast<size_t>(t) * ldy + c], 4);
            if (bits != 0x5a5a5a5au) ++pad_corrupt;
        }
    }

    const bool ok = (e_exact.nonfinite == 0) && (pad_corrupt == 0) && (bit_diff == 0) &&
                    (e_exact.rel_l2 < 5e-5) && (e_f16.rel_l2 < 1.5e-2);
    std::printf("  [%s] %-10s %-5s T=%-4d N=%-4d K=%-4d ldy=%-4lld mode=%d | exact_l2=%.2e f16_l2=%.2e pad_bad=%lld bit_diff=%lld\n",
                ok ? "PASS" : "FAIL", vname, soa16 ? "SoA16" : "SoA64", T, N, K, (long long) ldy, static_cast<int>(mode),
                e_exact.rel_l2, e_f16.rel_l2, (long long) pad_corrupt, (long long) bit_diff);

    HIP_CK(hipFree(d_x));
    HIP_CK(hipFree(d_w));
    HIP_CK(hipFree(d_scratch));
    HIP_CK(hipFree(d_y));
    return ok;
}

struct BenchShape {
    const char* name;
    int N, K;
    bool soa16;
    int layers;
};

static void run_benchmarks(int T) {
    const BenchShape shapes[] = {
        {"attn_qkv/q",       8192, 2048, false, 40},
        {"attn_gate",        4096, 2048, false, 30},
        {"ssm_out/attn_out", 2048, 4096, false, 40},
        {"attn_kv/shexp_gu",  512, 2048, true, 100},
        {"shexp_down",       2048,  512, true,  40},
    };

    std::printf("\n=== MI50 Direct Q8_0 (SGPR vs 64x128 vs MXINT8-128, T=%d) ===\n", T);
    std::printf("%-18s | %-6s | %12s | %12s | %12s | %12s | %12s\n",
                "Shape (N x K)", "Layout", "MXINT8-128", "64x128", "64x64", "SGPR", "Auto");
    std::printf("---------------------------------------------------------------------------------------------------------\n");

    double tot_mx = 0, tot_128 = 0, tot_64 = 0, tot_sgpr = 0, tot_auto = 0;
    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));
    hipStream_t st = nullptr;
    StrataDenseI8Buf i8buf{};

    for (const auto& s : shapes) {
        const int N = s.N, K = s.K;
        const int nb = K / 32;
        const size_t w_bytes = static_cast<size_t>(N / (s.soa16 ? 16 : 64)) * (s.soa16 ? (nb / 4) : nb) * kWSoaTileBytes;
        const size_t x_bytes = static_cast<size_t>(T) * K * 2;
        const size_t scratch_bytes = 64ull << 20;
        const size_t wf16_bytes = static_cast<size_t>(N) * K * 2;
        const size_t y_bytes = static_cast<size_t>(T) * N * 4;

        uint16_t *d_x = nullptr, *d_wf16 = nullptr;
        uint8_t *d_w = nullptr, *d_scratch = nullptr;
        float* d_y = nullptr;
        HIP_CK(hipMalloc(&d_x, x_bytes));
        HIP_CK(hipMalloc(&d_w, w_bytes));
        HIP_CK(hipMalloc(&d_wf16, wf16_bytes));
        HIP_CK(hipMalloc(&d_scratch, scratch_bytes));
        HIP_CK(hipMalloc(&d_y, y_bytes));
        HIP_CK(hipMemset(d_x, 0x3c, x_bytes));
        HIP_CK(hipMemset(d_w, 0x3c, w_bytes));

        const double ops = 2.0 * static_cast<double>(T) * N * K;
        const int warmup = 5, iters = 20;

        auto time_fn = [&](auto fn) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            HIP_CK(hipEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            HIP_CK(hipEventRecord(e1, st));
            HIP_CK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_CK(hipEventElapsedTime(&ms, e0, e1));
            return static_cast<double>(ms) / iters;
        };

        const unsigned dq_grid = static_cast<unsigned>((static_cast<int64_t>(N) * nb * 4 + 255) / 256);
        const double ms_mx = time_fn([&]() {
            if (!s.soa16) hipLaunchKernelGGL(bench_dequant_soa64_f16, dim3(dq_grid), dim3(256), 0, st, d_w, N, nb, reinterpret_cast<__half*>(d_wf16));
            else hipLaunchKernelGGL(bench_dequant_soa16_f16, dim3(dq_grid), dim3(256), 0, st, d_w, N, nb, reinterpret_cast<__half*>(d_wf16));
            (void) strata_dense_i8_f16o(d_x, d_wf16, d_y, T, N, K, N, i8buf, st, true, nullptr);
        });

        const int n_tt = (T + 63) >> 6;
        const double ms_128 = time_fn([&]() {
            hipLaunchKernelGGL(gfx906_quant_f16_to_q8_soa64_kernel, dim3(static_cast<unsigned>(nb), static_cast<unsigned>(n_tt)),
                               dim3(128), 0, st, reinterpret_cast<const __half*>(d_x), d_scratch, T, K);
            const unsigned grid = static_cast<unsigned>(n_tt * ((N + 127) / 128));
            if (!s.soa16) hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x128_kernel<false>), dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, N, T, N, K);
            else          hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x128_kernel<true>),  dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, N, T, N, K);
        });

        const double ms_64 = time_fn([&]() {
            hipLaunchKernelGGL(gfx906_quant_f16_to_q8_soa64_kernel, dim3(static_cast<unsigned>(nb), static_cast<unsigned>(n_tt)),
                               dim3(128), 0, st, reinterpret_cast<const __half*>(d_x), d_scratch, T, K);
            const unsigned grid = static_cast<unsigned>(n_tt * ((N + 63) / 64));
            if (!s.soa16) hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x64_kernel<false>), dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, N, T, N, K);
            else          hipLaunchKernelGGL((gfx906_dense_q8_gemm_64x64_kernel<true>),  dim3(grid), dim3(256), 0, st, d_scratch, d_w, d_y, N, T, N, K);
        });

        const double ms_sgpr = (!s.soa16) ? time_fn([&]() {
            strata::prefill::gfx906_q8_sgpr::launch_dense_q8_sgpr_gemm(
                d_x, d_w, d_y, T, N, K, N, d_scratch, scratch_bytes, st);
        }) : ms_64;

        const double ms_auto = time_fn([&]() {
            launch_dense_q8_gemm(d_x, d_w, s.soa16, d_y, T, N, K, N, d_scratch, scratch_bytes, st);
        });

        auto tops = [&](double ms) { return ops / (ms * 1e9); };
        std::printf("%-18s | %-6s | %5.2fms %4.1fT | %5.2fms %4.1fT | %5.2fms %4.1fT | %5.2fms %4.1fT | %5.2fms %4.1fT\n",
                    s.name, s.soa16 ? "SoA16" : "SoA64",
                    ms_mx, tops(ms_mx), ms_128, tops(ms_128),
                    ms_64, tops(ms_64), ms_sgpr, tops(ms_sgpr), ms_auto, tops(ms_auto));

        tot_mx += ms_mx * s.layers;
        tot_128 += ms_128 * s.layers;
        tot_64 += ms_64 * s.layers;
        tot_sgpr += ms_sgpr * s.layers;
        tot_auto += ms_auto * s.layers;

        HIP_CK(hipFree(d_x));
        HIP_CK(hipFree(d_w));
        HIP_CK(hipFree(d_wf16));
        HIP_CK(hipFree(d_scratch));
        HIP_CK(hipFree(d_y));
    }

    const double scale_41k = 41447.0 / static_cast<double>(T);
    std::printf("---------------------------------------------------------------------------------------------------------\n");
    std::printf("Projected 41.4K dense Q8_0 (250 mats): MXINT8=%.0fms | 64x128=%.0fms (%.2fx) | 64x64=%.0fms (%.2fx) | SGPR=%.0fms (%.2fx) | Auto=%.0fms (%.2fx)\n",
                tot_mx * scale_41k,
                tot_128 * scale_41k, tot_mx / tot_128,
                tot_64 * scale_41k, tot_mx / tot_64,
                tot_sgpr * scale_41k, tot_mx / tot_sgpr,
                tot_auto * scale_41k, tot_mx / tot_auto);

    strata_dense_i8_free(i8buf);
    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) {
    setenv("STRATA_DENSE_I8", "1", 0);
    setenv("STRATA_DENSE_I8_BLK", "128", 0);
    setenv("STRATA_DENSE_I8_ROT", "1", 0);
    setenv("STRATA_DENSE_I8_QV2", "1", 0);
    setenv("STRATA_DENSE_I8_F32O", "1", 0);
    setenv("STRATA_DENSE_I8_MIN_N", "512", 0);
    setenv("STRATA_DENSE_I8_SLICE_MIB", "64", 0);

    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No HIP device found; skipping\n");
        return 77;
    }

    std::printf("=== Direct Q8_0 (v2 unrolled+overlap) Parity ===\n");
    bool all_ok = true;

    const char* vnames[3] = {"auto", "64x128", "64x64"};
    for (int v = 0; v < 3; ++v) {
        all_ok &= test_variant(v, vnames[v], false,   1,  256,  256,  256, kActNormal);
        all_ok &= test_variant(v, vnames[v], false,  17,  256,  256,  256, kActNormal);
        all_ok &= test_variant(v, vnames[v], false,  63,  192,  256,  208, kActOutlier);
        all_ok &= test_variant(v, vnames[v], false,  64,  256,  512,  259, kActEdge);
        all_ok &= test_variant(v, vnames[v], false,  65,  512,  256,  512, kActNormal);
        all_ok &= test_variant(v, vnames[v], false, 129,  384,  384,  400, kActOutlier);
        all_ok &= test_variant(v, vnames[v], true,   17,   80,  256,   80, kActNormal);
        all_ok &= test_variant(v, vnames[v], true,   65,   80,  256,   83, kActEdge);
        all_ok &= test_variant(v, vnames[v], true,  129,  512,  512,  512, kActOutlier);
        all_ok &= test_variant(v, vnames[v], true,  257,  256,  512,  272, kActNormal);
    }

    // Stage Q4-22 Pillar 4B: zero-LDS SGPR SoA64 parity (incl. bit_diff==0 vs 64x128, non-256 N, padded ldy, slice cap)
    all_ok &= test_variant(3, "sgpr",     false,   1,  256,  256,  256, kActNormal);
    all_ok &= test_variant(3, "sgpr",     false,  17,  256,  256,  256, kActNormal);
    all_ok &= test_variant(3, "sgpr",     false,  31,  320,  256,  331, kActOutlier);
    all_ok &= test_variant(3, "sgpr",     false,  32,  256,  512,  259, kActEdge);
    all_ok &= test_variant(3, "sgpr",     false,  33,  512,  256,  512, kActNormal);
    all_ok &= test_variant(3, "sgpr",     false,  63,  192,  256,  208, kActOutlier);
    all_ok &= test_variant(3, "sgpr",     false, 129,  384,  384,  400, kActOutlier);
    all_ok &= test_variant(3, "sgpr",     false, 257, 2112,  256, 2128, kActNormal);
    all_ok &= test_variant(0, "auto-sgpr",false, 257, 2048,  256, 2064, kActOutlier);
    all_ok &= test_variant(3, "sgpr-slc", false, 130, 2048,  256, 2048, kActNormal, 32ull * (256u + 32u) + 128u);

    const size_t one_tile_row = (256 / 32) * kXSoaTileBytes;
    all_ok &= test_variant(0, "slice64",  false, 257, 256, 256, 256, kActNormal, one_tile_row);
    all_ok &= test_variant(0, "slice128", true,  257, 512, 256, 512, kActOutlier, one_tile_row * 2);

    if (!all_ok) {
        std::fprintf(stderr, "PARITY FAILED!\n");
        return 1;
    }
    std::printf("\nALL PARITY CHECKS PASSED (0 failures)!\n");

    if (do_bench) {
        run_benchmarks(512);
        run_benchmarks(2048);
        run_benchmarks(8192);
    }
    return 0;
}
