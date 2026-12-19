// engine/src/prefill/gfx906_hc_prefill_i8_parity.cu
// Standalone Rule 6 parity + microbench for Stage Q4-17 Direct SoA64 Q8_0 sdot4 HC Prefill Pipeline.
// Compiles in ~5s on MI50 (zero dependency on strata_kernels / kernels.cu / prefill.cpp).
// Tests BOTH q4_lite (N=2048, LR=256) and flash_next (N=2560, LR=320).

#include "gfx906_hc_prefill_i8.cuh"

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

using namespace strata::prefill::gfx906_hc_i8;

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

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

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
        if (mant == 0) bits = sign;
        else {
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

static std::vector<Q80BlockHost> make_q8_weights(int n_out, int n_in, float std_dev, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, std_dev);
    const int nb = n_in / 32;
    std::vector<Q80BlockHost> blocks(static_cast<size_t>(n_out) * nb);
    for (int r = 0; r < n_out; ++r) {
        for (int kb = 0; kb < nb; ++kb) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = dist(rng);
                amax = std::max(amax, std::fabs(vals[i]));
            }
            const uint16_t d_bits = f32_to_f16_bits(amax / 127.0f);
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

// Exact match to gr_pack_q8_soa64_kernel<UP_INTERLEAVED> in gfx906_hc_q8_soa.cuh!
static std::vector<uint8_t> pack_hc_soa64(const std::vector<Q80BlockHost>& blocks, int n_in, int n_out, bool up_il) {
    const int nb = n_in / 32;
    const int n_rt = n_out / 64;
    std::vector<uint8_t> out(static_cast<size_t>(n_rt) * nb * kWSoaTileBytes, 0u);
    for (int row = 0; row < n_out; ++row) {
        int rt = 0, l = 0;
        if (up_il) {
            const int n_cols = n_out / kHC;
            const int sc = row / n_cols;
            const int col = row - sc * n_cols;
            rt = col >> 4;
            l = (sc << 4) | (col & 15);
        } else {
            rt = row >> 6;
            l = row & 63;
        }
        for (int kb = 0; kb < nb; ++kb) {
            const Q80BlockHost& b = blocks[static_cast<size_t>(row) * nb + kb];
            uint8_t* tp = out.data() + (static_cast<size_t>(rt) * nb + kb) * kWSoaTileBytes;
            std::memcpy(tp + static_cast<size_t>(l) * 2u, &b.d_bits, 2u);
            std::memcpy(tp + 128u + static_cast<size_t>(l) * 16u, b.qs, 16u);
            std::memcpy(tp + 1152u + static_cast<size_t>(l) * 16u, b.qs + 16, 16u);
        }
    }
    return out;
}

static void quant_row_q8_host(const std::vector<double>& src, int T, int K,
                              std::vector<int8_t>& qs, std::vector<float>& d_out, std::vector<double>& deq) {
    const int nb = K / 32;
    qs.resize(static_cast<size_t>(T) * K);
    d_out.resize(static_cast<size_t>(T) * nb);
    deq.resize(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int kb = 0; kb < nb; ++kb) {
            float m = 0.0f;
            float v[32];
            for (int i = 0; i < 32; ++i) {
                v[i] = static_cast<float>(src[static_cast<size_t>(t) * K + kb * 32 + i]);
                m = std::max(m, std::fabs(v[i]));
            }
            const bool ok = (m > 0.0f) && std::isfinite(m);
            const float d = ok ? (m * (1.0f / 127.0f)) : 0.0f;
            const float inv = ok ? (127.0f / m) : 0.0f;
            d_out[static_cast<size_t>(t) * nb + kb] = d;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::nearbyint(v[i] * inv));
                q = std::max(-127, std::min(127, q));
                qs[static_cast<size_t>(t) * K + kb * 32 + i] = static_cast<int8_t>(q);
                deq[static_cast<size_t>(t) * K + kb * 32 + i] = static_cast<double>(q) * static_cast<double>(d);
            }
        }
    }
}

struct RelErr {
    double rel_l2 = 0.0;
    double max_rel = 0.0;
    int64_t nonfinite = 0;
};

static RelErr cmp_vec(const std::vector<float>& got, const std::vector<double>& ref) {
    RelErr e;
    double se = 0.0, sr = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ++e.nonfinite; continue; }
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        se += d * d;
        sr += ref[i] * ref[i];
        ma = std::max(ma, d);
        mr = std::max(mr, std::fabs(ref[i]));
    }
    e.rel_l2 = sr > 0.0 ? std::sqrt(se / sr) : ma;
    e.max_rel = mr > 0.0 ? (ma / mr) : ma;
    return e;
}

enum ActMode { kNormal = 0, kOutlier = 1, kEdge = 2 };

template <int N, int LR>
static bool test_pipeline(const char* geom, int T, ActMode mode, bool write_r, int tile_mode, bool f16_act,
                          bool write_lo16, bool null_mixed, uint32_t seed) {
    constexpr int D = kHC * N;
    constexpr float EPS = 1e-6f;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> R(static_cast<size_t>(T) * D);
    std::vector<float> bo(static_cast<size_t>(T) * N);
    std::vector<float> inj_cur(static_cast<size_t>(T) * kHC);
    std::vector<float> wn(D);
    std::vector<uint16_t> wi(static_cast<size_t>(kHC) * D);

    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < D; ++k) {
            float v = nd(rng) * 2.0f;
            if (mode == kOutlier && ((k % 64) == 11 || (k % 128) == 97)) v *= 40.0f;
            else if (mode == kEdge) {
                if (t == 0) v = 0.0f;
                else if (t == 1) v = (k & 1) ? 1e-5f : -1e-5f;
                else if (t == 2) v = (k == 0) ? 200.0f : 0.0f;
            }
            R[static_cast<size_t>(t) * D + k] = v;
        }
        for (int d = 0; d < N; ++d) bo[static_cast<size_t>(t) * N + d] = nd(rng) * 1.2f;
        for (int c = 0; c < kHC; ++c) inj_cur[static_cast<size_t>(t) * kHC + c] = nd(rng) * 1.5f;
    }
    for (int k = 0; k < D; ++k) wn[k] = 1.0f + 0.15f * nd(rng);
    for (int i = 0; i < kHC * D; ++i) wi[i] = f32_to_bf16_bits(nd(rng) * 0.05f);

    const auto wd_blk = make_q8_weights(LR, D, 0.05f, seed + 17u);
    const auto wu_blk = make_q8_weights(D, LR, 0.12f, seed + 31u);
    const auto wd_soa = pack_hc_soa64(wd_blk, D, LR, false);
    const auto wu_soa = pack_hc_soa64(wu_blk, LR, D, true);

    // Host FP64 references (both exact-quantized W8A8 and unquantized FP64)
    std::vector<double> R_after(R.size());
    std::vector<double> rs_ref(static_cast<size_t>(T) * kHC);
    std::vector<double> inj_ref(static_cast<size_t>(T) * kHC, 0.0);
    std::vector<double> xn_ref(static_cast<size_t>(T) * D);

    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kHC; ++c) {
            const double sc = write_r ? (2.0 / (1.0 + std::exp(-static_cast<double>(inj_cur[static_cast<size_t>(t) * kHC + c]) / kHC))) : 0.0;
            double ss = 0.0;
            for (int d = 0; d < N; ++d) {
                const size_t idx = (static_cast<size_t>(t) * kHC + c) * N + d;
                const double rv = write_r ? (static_cast<double>(R[idx]) + static_cast<double>(bo[static_cast<size_t>(t) * N + d]) * sc)
                                          : static_cast<double>(R[idx]);
                R_after[idx] = rv;
                ss += rv * rv;
            }
            const double rs = 1.0 / std::sqrt(ss / N + static_cast<double>(EPS));
            rs_ref[static_cast<size_t>(t) * kHC + c] = rs;
            for (int d = 0; d < N; ++d) {
                const size_t idx = (static_cast<size_t>(t) * kHC + c) * N + d;
                const double y = R_after[idx] * rs * static_cast<double>(wn[c * N + d]);
                xn_ref[idx] = y;
                for (int j = 0; j < kHC; ++j) {
                    inj_ref[static_cast<size_t>(t) * kHC + j] +=
                        y * static_cast<double>(bf16_bits_to_f32(wi[static_cast<size_t>(j) * D + c * N + d]));
                }
            }
        }
    }

    std::vector<int8_t> xq_ref;
    std::vector<float> xd_ref;
    std::vector<double> x_deq;
    quant_row_q8_host(xn_ref, T, D, xq_ref, xd_ref, x_deq);

    // Sample tokens for full FP64 GEMM reference (all tokens when T <= 65, else 12 strided tokens including T-1)
    std::vector<int> sample_t;
    if (T <= 65) {
        for (int t = 0; t < T; ++t) sample_t.push_back(t);
    } else {
        for (int s = 0; s < 11; ++s) sample_t.push_back((s * T) / 11);
        sample_t.push_back(T - 1);
    }

    // Allocate device buffers (use exact m.xn16 and m.lo capacities!)
    float *d_R = nullptr, *d_bo = nullptr, *d_inj_cur = nullptr, *d_wn = nullptr;
    float *d_rs = nullptr, *d_inj_next = nullptr, *d_mixed = nullptr;
    uint16_t *d_wi = nullptr, *d_xn16 = nullptr, *d_lo16 = nullptr, *d_mixed16 = nullptr, *d_mixed_h = nullptr;
    float* d_lo = nullptr;
    uint8_t *d_wd = nullptr, *d_wu = nullptr;

    HIP_CK(hipMalloc(&d_R, R.size() * 4));
    HIP_CK(hipMalloc(&d_bo, bo.size() * 4));
    HIP_CK(hipMalloc(&d_inj_cur, inj_cur.size() * 4));
    HIP_CK(hipMalloc(&d_wn, wn.size() * 4));
    HIP_CK(hipMalloc(&d_wi, wi.size() * 2));
    HIP_CK(hipMalloc(&d_rs, static_cast<size_t>(T) * kHC * 4));
    HIP_CK(hipMalloc(&d_inj_next, static_cast<size_t>(T) * kHC * 4));
    HIP_CK(hipMalloc(&d_xn16, static_cast<size_t>(T) * D * 2));          // exact m.xn16 size!
    HIP_CK(hipMalloc(&d_lo, static_cast<size_t>(T) * LR * 4));           // exact m.lo size!
    HIP_CK(hipMalloc(&d_lo16, static_cast<size_t>(T) * LR * 2));
    HIP_CK(hipMalloc(&d_wd, wd_soa.size()));
    HIP_CK(hipMalloc(&d_wu, wu_soa.size()));
    HIP_CK(hipMalloc(&d_mixed, static_cast<size_t>(T) * N * 4));
    HIP_CK(hipMalloc(&d_mixed16, static_cast<size_t>(T) * N * 2));
    HIP_CK(hipMalloc(&d_mixed_h, static_cast<size_t>(T) * N * 2));

    HIP_CK(hipMemcpy(d_R, R.data(), R.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_bo, bo.data(), bo.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_inj_cur, inj_cur.data(), inj_cur.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_wn, wn.data(), wn.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_wi, wi.data(), wi.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_wd, wd_soa.data(), wd_soa.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_wu, wu_soa.data(), wu_soa.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemset(d_mixed, 0x5a, static_cast<size_t>(T) * N * 4));
    HIP_CK(hipMemset(d_mixed16, 0x5a, static_cast<size_t>(T) * N * 2));
    HIP_CK(hipMemset(d_mixed_h, 0x5a, static_cast<size_t>(T) * N * 2));
    HIP_CK(hipMemset(d_lo16, 0x5a, static_cast<size_t>(T) * LR * 2));

    hipStream_t st = nullptr;
    bool ok_launch = true;
    if (write_r) {
        ok_launch &= launch_hc_write_norm_rs_inj_q8<N>(
            d_R, d_bo, d_inj_cur, kHC, d_wn, d_wi, EPS, d_rs, d_inj_next, d_xn16, T, st);
    } else {
        ok_launch &= launch_hc_norm_rs_inj_q8<N>(
            d_R, d_wn, d_wi, EPS, d_rs, d_inj_next, d_xn16, T, st);
    }
    ok_launch &= launch_hc_down_silu_q8<N, LR>(
        d_xn16, d_wd, d_lo, write_lo16 ? d_lo16 : nullptr, f16_act, T, st, tile_mode);
    ok_launch &= launch_hc_upmix_q8<N, LR>(
        d_lo, d_wu, d_R, d_rs, d_wn,
        null_mixed ? nullptr : d_mixed, d_mixed16, d_mixed_h, f16_act, T, st, tile_mode);
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> h_R(R.size()), h_rs(static_cast<size_t>(T) * kHC), h_inj(static_cast<size_t>(T) * kHC);
    std::vector<float> h_mixed(static_cast<size_t>(T) * N);
    std::vector<uint16_t> h_mixed16(static_cast<size_t>(T) * N), h_mixed_h(static_cast<size_t>(T) * N);
    std::vector<uint16_t> h_lo16(static_cast<size_t>(T) * LR);
    std::vector<int8_t> h_loq(static_cast<size_t>(T) * LR);
    std::vector<float> h_lod(static_cast<size_t>(T) * (LR / 32));
    const RowQ8Buf lb = split_row_q8(d_lo, T, LR);

    std::vector<int8_t> h_xq(static_cast<size_t>(T) * D);
    std::vector<float> h_xd(static_cast<size_t>(T) * (D / 32));
    const RowQ8Buf xb = split_row_q8(d_xn16, T, D);
    HIP_CK(hipMemcpy(h_xq.data(), xb.qs, h_xq.size(), hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_xd.data(), xb.d, h_xd.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_R.data(), d_R, R.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_rs.data(), d_rs, h_rs.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_inj.data(), d_inj_next, h_inj.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_loq.data(), lb.qs, h_loq.size(), hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_lod.data(), lb.d, h_lod.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_lo16.data(), d_lo16, h_lo16.size() * 2, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_mixed.data(), d_mixed, h_mixed.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_mixed16.data(), d_mixed16, h_mixed16.size() * 2, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_mixed_h.data(), d_mixed_h, h_mixed_h.size() * 2, hipMemcpyDeviceToHost));

    const RelErr e_R   = cmp_vec(h_R, R_after);
    const RelErr e_rs  = cmp_vec(h_rs, rs_ref);
    const RelErr e_inj = cmp_vec(h_inj, inj_ref);

    // Compare sampled tokens on down+silu (using GPU's exact quantized X_q8 -> exact GEMM check!)
    // AND upmix (using GPU's exact quantized lo_q8 -> exact GEMM check!) PLUS unquantized FP64 ref!
    constexpr int NB_D = D / 32, NB_LR = LR / 32;
    double lo_se_q = 0, lo_sr_q = 0, lo_se_f = 0, lo_sr_f = 0;
    double lo16_se = 0, lo16_sr = 0;
    double mix_se_q = 0, mix_sr_q = 0, mix_se_f = 0, mix_sr_f = 0;
    double m16_se = 0, m16_sr = 0, mh_se = 0, mh_sr = 0;
    int64_t nonfin = e_R.nonfinite + e_rs.nonfinite + e_inj.nonfinite;
    int64_t null_mixed_bad = 0;
    if (null_mixed) {
        for (size_t i = 0; i < h_mixed.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &h_mixed[i], 4);
            if (bits != 0x5a5a5a5au) ++null_mixed_bad;
        }
    }

    for (int t : sample_t) {
        std::vector<double> lo_exact_q(LR, 0.0), lo_exact_f(LR, 0.0);
        for (int n = 0; n < LR; ++n) {
            double aq = 0.0, af = 0.0;
            for (int kb = 0; kb < NB_D; ++kb) {
                const Q80BlockHost& b = wd_blk[static_cast<size_t>(n) * NB_D + kb];
                const double wd = static_cast<double>(f16_bits_to_f32(b.d_bits));
                const double xd_g = static_cast<double>(h_xd[static_cast<size_t>(t) * NB_D + kb]);
                int32_t isum = 0;
                double sf = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const int8_t wq = b.qs[i];
                    isum += static_cast<int32_t>(h_xq[static_cast<size_t>(t) * D + kb * 32 + i]) * static_cast<int32_t>(wq);
                    sf += xn_ref[static_cast<size_t>(t) * D + kb * 32 + i] * static_cast<double>(wq);
                }
                aq += (wd * xd_g) * static_cast<double>(isum);
                af += wd * sf;
            }
            const double xq = aq / kHC, xf = af / kHC;
            lo_exact_q[n] = xq / (1.0 + std::exp(-xq));
            lo_exact_f[n] = xf / (1.0 + std::exp(-xf));
        }

        std::vector<int8_t> lo_q_ref;
        std::vector<float> lo_d_ref;
        std::vector<double> lo_deq_ref;
        quant_row_q8_host(lo_exact_q, 1, LR, lo_q_ref, lo_d_ref, lo_deq_ref);

        for (int n = 0; n < LR; ++n) {
            const float g_lo = static_cast<float>(h_loq[static_cast<size_t>(t) * LR + n]) *
                               h_lod[static_cast<size_t>(t) * NB_LR + (n >> 5)];
            if (!std::isfinite(g_lo)) ++nonfin;
            const double dq = static_cast<double>(g_lo) - lo_deq_ref[n];
            const double df = static_cast<double>(g_lo) - lo_exact_f[n];
            lo_se_q += dq * dq; lo_sr_q += lo_deq_ref[n] * lo_deq_ref[n];
            lo_se_f += df * df; lo_sr_f += lo_exact_f[n] * lo_exact_f[n];
            if (write_lo16) {
                const float g16 = f16_act ? f16_bits_to_f32(h_lo16[static_cast<size_t>(t) * LR + n])
                                          : bf16_bits_to_f32(h_lo16[static_cast<size_t>(t) * LR + n]);
                const double d16 = static_cast<double>(g16) - lo_exact_q[n];
                lo16_se += d16 * d16; lo16_sr += lo_exact_q[n] * lo_exact_q[n];
            }
        }

        // Upmix FP64 check (every 17th dim for speed while hitting all 4 mod-4 alignments & both d_lo/d_hi)
        for (int d = 0; d < N; d += 17) {
            double sq = 0.0, sf = 0.0;
            for (int c = 0; c < kHC; ++c) {
                const int row = c * N + d;
                double gq = 0.0, gf = 0.0;
                for (int kb = 0; kb < NB_LR; ++kb) {
                    const Q80BlockHost& b = wu_blk[static_cast<size_t>(row) * NB_LR + kb];
                    const double wd = static_cast<double>(f16_bits_to_f32(b.d_bits));
                    const double ld_g = static_cast<double>(h_lod[static_cast<size_t>(t) * NB_LR + kb]);
                    int32_t isum = 0;
                    double pf = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        const int8_t wq = b.qs[i];
                        isum += static_cast<int32_t>(h_loq[static_cast<size_t>(t) * LR + kb * 32 + i]) * static_cast<int32_t>(wq);
                        pf += lo_exact_f[kb * 32 + i] * static_cast<double>(wq);
                    }
                    gq += (wd * ld_g) * static_cast<double>(isum);
                    gf += wd * pf;
                }
                const double x = xn_ref[(static_cast<size_t>(t) * kHC + c) * N + d];
                sq += x / (1.0 + std::exp(-gq));
                sf += x / (1.0 + std::exp(-gf));
            }
            sq /= kHC;
            sf /= kHC;

            if (!null_mixed) {
                const float gm = h_mixed[static_cast<size_t>(t) * N + d];
                if (!std::isfinite(gm)) ++nonfin;
                const double dq = static_cast<double>(gm) - sq;
                const double df = static_cast<double>(gm) - sf;
                mix_se_q += dq * dq; mix_sr_q += sq * sq;
                mix_se_f += df * df; mix_sr_f += sf * sf;
            }
            const float g16 = f16_act ? f16_bits_to_f32(h_mixed16[static_cast<size_t>(t) * N + d])
                                      : bf16_bits_to_f32(h_mixed16[static_cast<size_t>(t) * N + d]);
            const float gh = f16_bits_to_f32(h_mixed_h[static_cast<size_t>(t) * N + d]);
            if (!std::isfinite(g16) || !std::isfinite(gh)) ++nonfin;
            const double d16 = static_cast<double>(g16) - sq;
            const double dh = static_cast<double>(gh) - sq;
            m16_se += d16 * d16; m16_sr += sq * sq;
            mh_se += dh * dh; mh_sr += sq * sq;
        }
    }

    auto rl2 = [](double se, double sr) { return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se); };
    const double lo_q_l2  = rl2(lo_se_q, lo_sr_q);
    const double lo_f_l2  = rl2(lo_se_f, lo_sr_f);
    const double lo16_l2  = rl2(lo16_se, lo16_sr);
    const double mix_q_l2 = rl2(mix_se_q, mix_sr_q);
    const double mix_f_l2 = rl2(mix_se_f, mix_sr_f);
    const double m16_l2   = rl2(m16_se, m16_sr);
    const double mh_l2    = rl2(mh_se, mh_sr);

    const double f_tol_lo  = (mode == kOutlier) ? 2.5e-2 : 1.0e-2;
    const double f_tol_mix = (mode == kOutlier) ? 1.5e-2 : 5.0e-3;
    const bool ok = ok_launch && nonfin == 0 && null_mixed_bad == 0 &&
                    e_R.rel_l2 < 1e-5 && e_rs.rel_l2 < 1e-5 && e_inj.rel_l2 < 5e-5 &&
                    lo_q_l2 < 2e-3 && lo_f_l2 < f_tol_lo && (!write_lo16 || lo16_l2 < (f16_act ? 3e-3 : 1e-2)) &&
                    (null_mixed || (mix_q_l2 < 1e-4 && mix_f_l2 < f_tol_mix)) &&
                    m16_l2 < (f16_act ? 3e-3 : 1e-2) && mh_l2 < 3e-3;

    std::printf("  [%s] %-10s T=%-4d m=%d wr=%d tm=%d %s w16=%d nm=%d | R=%.1e inj=%.1e | lo(q=%.1e f=%.1e) | mix(q=%.1e f=%.1e m16=%.1e)\n",
                ok ? "PASS" : "FAIL", geom, T, static_cast<int>(mode), write_r ? 1 : 0, tile_mode,
                f16_act ? "f16 " : "bf16", write_lo16 ? 1 : 0, null_mixed ? 1 : 0,
                e_R.rel_l2, e_inj.rel_l2, lo_q_l2, lo_f_l2, mix_q_l2, mix_f_l2, m16_l2);

    HIP_CK(hipFree(d_R)); HIP_CK(hipFree(d_bo)); HIP_CK(hipFree(d_inj_cur)); HIP_CK(hipFree(d_wn));
    HIP_CK(hipFree(d_wi)); HIP_CK(hipFree(d_rs)); HIP_CK(hipFree(d_inj_next)); HIP_CK(hipFree(d_xn16));
    HIP_CK(hipFree(d_lo)); HIP_CK(hipFree(d_lo16)); HIP_CK(hipFree(d_wd)); HIP_CK(hipFree(d_wu));
    HIP_CK(hipFree(d_mixed)); HIP_CK(hipFree(d_mixed16)); HIP_CK(hipFree(d_mixed_h));
    return ok;
}

template <int N, int LR>
static bool test_quant_fallback(const char* geom, int T, bool f16_act, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> lo16(static_cast<size_t>(T) * LR);
    std::vector<double> src_d(static_cast<size_t>(T) * LR);
    for (size_t i = 0; i < lo16.size(); ++i) {
        const float v = nd(rng) * 0.7f;
        lo16[i] = f16_act ? f32_to_f16_bits(v) : f32_to_bf16_bits(v);
        src_d[i] = static_cast<double>(f16_act ? f16_bits_to_f32(lo16[i]) : bf16_bits_to_f32(lo16[i]));
    }
    std::vector<int8_t> ref_q;
    std::vector<float> ref_d;
    std::vector<double> ref_deq;
    quant_row_q8_host(src_d, T, LR, ref_q, ref_d, ref_deq);

    uint16_t* d_lo16 = nullptr;
    float* d_lo = nullptr;
    HIP_CK(hipMalloc(&d_lo16, lo16.size() * 2));
    HIP_CK(hipMalloc(&d_lo, static_cast<size_t>(T) * LR * 4));
    HIP_CK(hipMemcpy(d_lo16, lo16.data(), lo16.size() * 2, hipMemcpyHostToDevice));
    launch_hc_quant_lo16_to_q8<LR>(d_lo16, d_lo, f16_act, T, nullptr);
    HIP_CK(hipDeviceSynchronize());

    const RowQ8Buf lb = split_row_q8(d_lo, T, LR);
    std::vector<int8_t> got_q(ref_q.size());
    std::vector<float> got_d(ref_d.size());
    HIP_CK(hipMemcpy(got_q.data(), lb.qs, got_q.size(), hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(got_d.data(), lb.d, got_d.size() * 4, hipMemcpyDeviceToHost));

    int64_t q_diffs = 0;
    double max_d_err = 0.0;
    for (size_t i = 0; i < ref_q.size(); ++i) q_diffs += (got_q[i] != ref_q[i]);
    for (size_t i = 0; i < ref_d.size(); ++i) max_d_err = std::max(max_d_err, std::fabs(static_cast<double>(got_d[i]) - ref_d[i]));
    const bool ok = (q_diffs == 0) && (max_d_err < 1e-6);
    std::printf("  [%s] %-10s quant_lo16(%s) T=%-4d q_diffs=%lld max_d_err=%.2e\n",
                ok ? "PASS" : "FAIL", geom, f16_act ? "f16 " : "bf16", T, (long long) q_diffs, max_d_err);
    HIP_CK(hipFree(d_lo16));
    HIP_CK(hipFree(d_lo));
    return ok;
}

template <int N, int LR>
static void run_bench(const char* geom, const std::vector<int>& ts) {
    constexpr int D = kHC * N;
    constexpr float EPS = 1e-6f;
    std::printf("\n=== MI50 Stage Q4-17 HC Prefill sdot4 Microbench (%s: N=%d, D=%d, LR=%d) ===\n", geom, N, D, LR);
    std::printf("%-6s | %9s | %13s | %13s | %13s | %13s | %12s | %10s\n",
                "T", "wr+inj+q8", "down 64x64", "up128(h0)", "up64(h0)", "up_best(h1)", "total(avg)", "proj 41K/80h");
    std::printf("--------------------------------------------------------------------------------------------------------------\n");

    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));
    hipStream_t st = nullptr;

    for (int T : ts) {
        float *d_R = nullptr, *d_bo = nullptr, *d_inj0 = nullptr, *d_inj1 = nullptr, *d_wn = nullptr, *d_rs = nullptr;
        float *d_lo = nullptr, *d_mixed = nullptr;
        uint16_t *d_wi = nullptr, *d_xn16 = nullptr, *d_mixed16 = nullptr, *d_mixed_h = nullptr;
        uint8_t *d_wd = nullptr, *d_wu = nullptr;

        const size_t wd_bytes = static_cast<size_t>(LR / 64) * static_cast<size_t>(D / 32) * kWSoaTileBytes;
        const size_t wu_bytes = static_cast<size_t>(N / 16) * static_cast<size_t>(LR / 32) * kWSoaTileBytes;

        HIP_CK(hipMalloc(&d_R, static_cast<size_t>(T) * D * 4));
        HIP_CK(hipMalloc(&d_bo, static_cast<size_t>(T) * N * 4));
        HIP_CK(hipMalloc(&d_inj0, static_cast<size_t>(T) * kHC * 4));
        HIP_CK(hipMalloc(&d_inj1, static_cast<size_t>(T) * kHC * 4));
        HIP_CK(hipMalloc(&d_wn, static_cast<size_t>(D) * 4));
        HIP_CK(hipMalloc(&d_rs, static_cast<size_t>(T) * kHC * 4));
        HIP_CK(hipMalloc(&d_wi, static_cast<size_t>(kHC) * D * 2));
        HIP_CK(hipMalloc(&d_xn16, static_cast<size_t>(T) * D * 2));
        HIP_CK(hipMalloc(&d_lo, static_cast<size_t>(T) * LR * 4));
        HIP_CK(hipMalloc(&d_wd, wd_bytes));
        HIP_CK(hipMalloc(&d_wu, wu_bytes));
        HIP_CK(hipMalloc(&d_mixed, static_cast<size_t>(T) * N * 4));
        HIP_CK(hipMalloc(&d_mixed16, static_cast<size_t>(T) * N * 2));
        HIP_CK(hipMalloc(&d_mixed_h, static_cast<size_t>(T) * N * 2));

        HIP_CK(hipMemset(d_R, 0x3e, static_cast<size_t>(T) * D * 4));
        HIP_CK(hipMemset(d_bo, 0x3d, static_cast<size_t>(T) * N * 4));
        HIP_CK(hipMemset(d_inj0, 0x00, static_cast<size_t>(T) * kHC * 4));
        HIP_CK(hipMemset(d_wn, 0x3f, static_cast<size_t>(D) * 4));
        HIP_CK(hipMemset(d_rs, 0x3f, static_cast<size_t>(T) * kHC * 4));
        HIP_CK(hipMemset(d_wi, 0x3c, static_cast<size_t>(kHC) * D * 2));
        HIP_CK(hipMemset(d_wd, 0x30, wd_bytes));
        HIP_CK(hipMemset(d_wu, 0x30, wu_bytes));

        auto time_fn = [&](auto fn, int iters) -> double {
            for (int i = 0; i < 4; ++i) fn();
            HIP_CK(hipEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            HIP_CK(hipEventRecord(e1, st));
            HIP_CK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_CK(hipEventElapsedTime(&ms, e0, e1));
            return static_cast<double>(ms) / iters;
        };
        const int iters = (T >= 16384) ? 10 : 20;

        const double ms_wr = time_fn([&]() {
            launch_hc_write_norm_rs_inj_q8<N>(d_R, d_bo, d_inj0, kHC, d_wn, d_wi, EPS, d_rs, d_inj1, d_xn16, T, st);
        }, iters);
        const double ms_d64 = time_fn([&]() {
            launch_hc_down_silu_q8<N, LR>(d_xn16, d_wd, d_lo, nullptr, true, T, st, 2);
        }, iters);
        const double ms_up128 = time_fn([&]() {
            launch_hc_upmix_q8<N, LR>(d_lo, d_wu, d_R, d_rs, d_wn, nullptr, d_mixed16, d_mixed_h, true, T, st, 1);
        }, iters);
        const double ms_up64 = time_fn([&]() {
            launch_hc_upmix_q8<N, LR>(d_lo, d_wu, d_R, d_rs, d_wn, nullptr, d_mixed16, d_mixed_h, true, T, st, 2);
        }, iters);
        const int best_up_tm = (ms_up64 < ms_up128) ? 2 : 1;
        const double ms_up_h1 = time_fn([&]() {
            launch_hc_upmix_q8<N, LR>(d_lo, d_wu, d_R, d_rs, d_wn, d_mixed, d_mixed16, d_mixed_h, true, T, st, best_up_tm);
        }, iters);

        const double ops = 2.0 * static_cast<double>(T) * static_cast<double>(D) * static_cast<double>(LR);
        const double best_up_h0 = std::min(ms_up128, ms_up64);
        const double avg_up = 0.5 * (best_up_h0 + ms_up_h1);
        const double tot = ms_wr + ms_d64 + avg_up;
        const double proj_41k = tot * (41447.0 / static_cast<double>(T)) * 80.0;

        std::printf("%-6d | %7.3fms | %5.2fms %4.1fT | %5.2fms %4.1fT | %5.2fms %4.1fT | %5.2fms %4.1fT | %9.3fms | %7.0f ms\n",
                    T, ms_wr,
                    ms_d64, ops / (ms_d64 * 1e9),
                    ms_up128, ops / (ms_up128 * 1e9),
                    ms_up64, ops / (ms_up64 * 1e9),
                    ms_up_h1, ops / (ms_up_h1 * 1e9),
                    tot, proj_41k);

        HIP_CK(hipFree(d_R)); HIP_CK(hipFree(d_bo)); HIP_CK(hipFree(d_inj0)); HIP_CK(hipFree(d_inj1));
        HIP_CK(hipFree(d_wn)); HIP_CK(hipFree(d_rs)); HIP_CK(hipFree(d_wi)); HIP_CK(hipFree(d_xn16));
        HIP_CK(hipFree(d_lo)); HIP_CK(hipFree(d_wd)); HIP_CK(hipFree(d_wu));
        HIP_CK(hipFree(d_mixed)); HIP_CK(hipFree(d_mixed16)); HIP_CK(hipFree(d_mixed_h));
    }

    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No HIP device found; skipping\n");
        return 77;
    }

    std::printf("=== Stage Q4-17 HC Prefill Direct SoA64 sdot4 Parity ===\n");
    bool ok = true;
    uint32_t seed = 4100u;

    // q4_lite (N=2048, LR=256)
    for (int T : {1, 7, 33, 63, 64, 65, 129, 512}) {
        ok &= test_pipeline<2048, 256>("q4_lite", T, kNormal,  true,  1, true,  false, false, seed++);
        ok &= test_pipeline<2048, 256>("q4_lite", T, kNormal,  false, 2, true,  true,  true,  seed++);
    }
    ok &= test_pipeline<2048, 256>("q4_lite", 65,   kOutlier, true,  1, true,  false, false, seed++);
    ok &= test_pipeline<2048, 256>("q4_lite", 65,   kOutlier, true,  2, false, true,  false, seed++);
    ok &= test_pipeline<2048, 256>("q4_lite", 65,   kEdge,    true,  1, true,  false, false, seed++);
    ok &= test_pipeline<2048, 256>("q4_lite", 65,   kEdge,    false, 2, true,  true,  true,  seed++);
    ok &= test_pipeline<2048, 256>("q4_lite", 2049, kNormal,  true,  0, true,  false, false, seed++);
    ok &= test_quant_fallback<2048, 256>("q4_lite", 65, true,  seed++);
    ok &= test_quant_fallback<2048, 256>("q4_lite", 65, false, seed++);

    // flash_next (N=2560, LR=320 — tail tile LR=320 % 128 == 64 & N4=640 % 256 == 128!)
    for (int T : {1, 33, 63, 64, 65, 129}) {
        ok &= test_pipeline<2560, 320>("flash_next", T, kNormal, true,  1, true,  false, false, seed++);
        ok &= test_pipeline<2560, 320>("flash_next", T, kNormal, false, 2, false, true,  true,  seed++);
    }
    ok &= test_pipeline<2560, 320>("flash_next", 65, kOutlier, true, 1, true, false, false, seed++);
    ok &= test_pipeline<2560, 320>("flash_next", 65, kEdge,    true, 1, true, false, false, seed++);
    ok &= test_quant_fallback<2560, 320>("flash_next", 65, true,  seed++);

    if (!ok) {
        std::fprintf(stderr, "HC PREFILL I8 PARITY FAILED!\n");
        return 1;
    }
    std::printf("\nALL HC PREFILL I8 PARITY CHECKS PASSED (0 failures)!\n");

    if (do_bench) {
        run_bench<2048, 256>("q4_lite", {1024, 2048, 4096, 8192, 16384, 32768});
        run_bench<2560, 320>("flash_next", {4096, 8192});
    }
    return 0;
}
