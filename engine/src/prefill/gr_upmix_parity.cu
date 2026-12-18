// src/prefill/gr_upmix_parity.cu - the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX=1)
// against the default pair (Gemm::bf16 - cuBLAS - writing `gated`, then gr_mix_r), on synthetic inputs of the model's
// shapes (N = 2560, 4 streams, K = 320).  Where cuBLAS's kernel sums K in the fused kernel's order the outputs are the
// same bits (CUDA 13.3 on an RTX 5090 from 33 tokens - the prompt path's default there); elsewhere FP32 rounding: the
// check bounds max |diff| / max |value| of `mixed`, counts the BF16 / FP16 images that differ, and measures both
// against an FP64 reference on sampled tokens (the fused one must be as close to it as cuBLAS).
//   gr_upmix_parity            the checks (T = 1 .. 32768)
//   gr_upmix_parity --bench    and the timings of the pair and the fused kernel at T = 2048 / 8192 / 32768
#include "strata/core/geometry.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd,
              HC = strata::core::kCompiledGeometry.hc,
              D = N * HC,
              LR = strata::core::kCompiledGeometry.hc_lr;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// FP16 (IEEE binary16) from a float, round to nearest even; values beyond 65504 saturate (the engine's hf_sat)
uint16_t to_f16(float f) {
    f = std::fmin(std::fmax(f, -65504.0f), 65504.0f);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e < -25) return (uint16_t) sign;
    if (e < -14) {   // subnormal
        m |= 0x800000u;
        const int sh = -e - 1;   // 14 .. 24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((uint32_t) (e + 15) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}
float from_f16(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 0x400u), (int) e - 25);
    return (h & 0x8000u) ? -f : f;
}
bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(2);
    return p;
}

struct Inputs {
    int64_t T;
    bool f16;   // lo16 holds FP16 bits (the HIP FP16 prompt path); w_up stays BF16
    std::vector<uint16_t> lo16, wu;
    std::vector<float> R, rs, w;
    uint16_t *d_lo16, *d_wu;
    float *d_R, *d_rs, *d_w;
    Inputs(int64_t t, uint32_t seed, bool as_f16 = false) : T(t), f16(as_f16) {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        lo16.resize((size_t) T * LR);
        for (auto& x : lo16) x = f16 ? to_f16(nd(g) * 0.5f) : to_bf16(nd(g) * 0.5f);   // silu outputs: O(1) and below
        wu.resize((size_t) D * LR);
        for (auto& x : wu) x = to_bf16(nd(g) * 0.12f);              // gated ~ N(0, ~1): sigmoid in its live range
        R.resize((size_t) T * D);
        for (auto& x : R) x = nd(g) * 3.0f;
        rs.resize((size_t) T * HC);
        for (auto& x : rs) x = 0.2f + 0.3f * std::fabs(nd(g));
        w.resize(D);
        for (auto& x : w) x = 1.0f + 0.1f * nd(g);
        d_lo16 = dalloc<uint16_t>(lo16.size());
        d_wu = dalloc<uint16_t>(wu.size());
        d_R = dalloc<float>(R.size());
        d_rs = dalloc<float>(rs.size());
        d_w = dalloc<float>(w.size());
        cudaMemcpy(d_lo16, lo16.data(), lo16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    }
    ~Inputs() { cudaFree(d_lo16); cudaFree(d_wu); cudaFree(d_R); cudaFree(d_rs); cudaFree(d_w); }
};

struct Outputs {
    float* mixed;
    uint16_t *bf, *h;
    explicit Outputs(int64_t T) {
        mixed = dalloc<float>((size_t) T * N);
        bf = dalloc<uint16_t>((size_t) T * N);
        h = dalloc<uint16_t>((size_t) T * N);
    }
    ~Outputs() { cudaFree(mixed); cudaFree(bf); cudaFree(h); }
};

// mixed[t][d] in FP64 from the same BF16 inputs (the exact result both GPU paths round)
double exact_mixed(const Inputs& in, int64_t t, int d) {
    double s = 0.0;
    for (int c = 0; c < HC; ++c) {
        double g = 0.0;
        const int j = c * N + d;
        for (int k = 0; k < LR; ++k)
            g += (double) (in.f16 ? from_f16(in.lo16[(size_t) t * LR + k]) : from_bf16(in.lo16[(size_t) t * LR + k])) *
                 (double) from_bf16(in.wu[(size_t) j * LR + k]);
        const double x = (double) in.R[(size_t) t * D + j] * in.rs[(size_t) t * HC + c] * in.w[j];
        s += x / (1.0 + std::exp(-g));
    }
    return s / HC;
}

// f16 (HIP only): the FP16 prompt path, as Prefill::init sets it up (Gemm::set_f16_io + set_act_f16): lo16 holds FP16 bits, the pair's
// GEMM writes FP16-rounded outputs, gr_upmix runs its FP16 matrix-core variant; the bound against the pair is the FP16 output rounding.
int check(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T, uint32_t seed, bool f16 = false) {
    if (f16) { gm.set_f16_io(true); strata::prefill::set_act_f16(true); }
    struct Reset {
        bool on;
        strata::prefill::Gemm& g;
        ~Reset() { if (on) { g.set_f16_io(false); strata::prefill::set_act_f16(false); } }
    } reset{f16, gm};
    Inputs in(T, seed, f16);
    Outputs ref(T), got(T);
    gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
    strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, ref.mixed, ref.bf, T, st, ref.h);
    if (!strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, got.mixed, got.bf, got.h, T, st)) {
        std::printf("FAIL T=%lld: gr_upmix refused (needs CUDA sm_80+)\n", (long long) T);
        return 1;
    }
    if (!ck(cudaStreamSynchronize(st), "run")) return 1;
    const size_t n = (size_t) T * N;
    std::vector<float> a(n), b(n);
    std::vector<uint16_t> abf(n), bbf(n), ah(n), bh(n);
    cudaMemcpy(a.data(), ref.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), got.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost);
    double md = 0, mv = 0;
    size_t bf_diff = 0, h_diff = 0, bit_diff = 0, nonfinite = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(b[i])) ++nonfinite;
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mv = std::max(mv, (double) std::fabs(a[i]));
        bf_diff += abf[i] != bbf[i];
        h_diff += ah[i] != bh[i];
        bit_diff += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    // FP64 on sampled tokens: each path's max |error| / max |value|
    std::mt19937 g(seed ^ 0x5a5a);
    const int samples = (int) std::min<int64_t>(T, 24);
    double ea = 0, eb = 0, ev = 0;
    for (int i = 0; i < samples; ++i) {
        const int64_t t = T <= 24 ? i : (int64_t) (g() % (uint32_t) T);
        for (int d = 0; d < N; d += 37) {
            const double x = exact_mixed(in, t, d);
            ea = std::max(ea, std::fabs(a[(size_t) t * N + d] - x));
            eb = std::max(eb, std::fabs(b[(size_t) t * N + d] - x));
            ev = std::max(ev, std::fabs(x));
        }
    }
    const double rel = md / std::max(mv, 1e-30);
    const bool bad = nonfinite != 0 || rel > (f16 ? 2e-3 : 1e-5) || eb > 2.0 * ea + 1e-6 * ev;
    std::printf("%s %sT=%-6lld %s mixed max |diff| / max |value| %.2e, BF16 / FP16 images differing %.4f%% / %.4f%%; "
                "vs FP64 (sampled): cuBLAS + mix %.2e, fused %.2e\n", bad ? "FAIL" : "ok  ", f16 ? "FP16 io " : "", (long long) T,
                bit_diff == 0 && bf_diff == 0 && h_diff == 0 ? "bitwise " : "        ", rel,
                100.0 * (double) bf_diff / (double) n, 100.0 * (double) h_diff / (double) n, ea / ev, eb / ev);
    return bad ? 1 : 0;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void bench(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T, bool f16 = false) {
    Inputs in(T, 7, f16);
    Outputs o(T);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> tp, tg, tm, tf;
    for (int i = 0; i < 23; ++i) {
        const bool fused_first = i & 1;   // alternate which runs first
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == fused_first) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, o.mixed, o.bf, o.h, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 3) tf.push_back(ms);
            } else {
                cudaEvent_t em;
                cudaEventCreate(&em);
                cudaEventRecord(e0, st);
                gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
                cudaEventRecord(em, st);
                strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, o.mixed, o.bf, T, st, o.h);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msg;
                cudaEventElapsedTime(&ms, e0, e1);
                cudaEventElapsedTime(&msg, e0, em);
                if (i >= 3) { tp.push_back(ms); tg.push_back(msg); tm.push_back(ms - msg); }
                cudaEventDestroy(em);
            }
        }
    }
    const float p = median(tp), f = median(tf);
    // the fused kernel's bytes: R and the outputs (FP32 + 3 x 16-bit), lo16 and w_up once
    const double bytes = (double) T * D * 4 + (double) T * N * (4 + 6) + (double) T * LR * 2 + (double) D * LR * 2;
    std::printf("  T=%-6lld default pair %.3f ms (up GEMM %.3f + gr_mix_r %.3f) | fused %.3f ms: %.2fx  "
                "(fused: %.0f GB/s of its bytes, %.0f TFLOPS of its GEMM)\n", (long long) T, p, median(tg), median(tm),
                f, p / f, bytes / f / 1e6, 2.0 * T * D * LR / f / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

#if defined(__HIPCC__)
int check_down_silu_inj(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T, uint32_t seed) {
    gm.set_f16_io(true);
    strata::prefill::set_act_f16(true);
    struct Reset {
        strata::prefill::Gemm& g;
        ~Reset() { g.set_f16_io(false); strata::prefill::set_act_f16(false); }
    } reset{gm};
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> xn16((size_t) T * D), wd((size_t) LR * D), wi((size_t) HC * D);
    for (auto& x : xn16) x = to_f16(nd(g) * 0.5f);
    for (auto& x : wd) x = to_bf16(nd(g) * 0.05f);
    for (auto& x : wi) x = to_bf16(nd(g) * 0.05f);
    uint16_t *d_x = dalloc<uint16_t>(xn16.size()), *d_wd = dalloc<uint16_t>(wd.size()), *d_wi = dalloc<uint16_t>(wi.size());
    uint16_t *d_lo16_ref = dalloc<uint16_t>((size_t) T * LR), *d_lo16_got = dalloc<uint16_t>((size_t) T * LR);
    float *d_lo = dalloc<float>((size_t) T * LR), *d_inj_ref = dalloc<float>((size_t) T * HC), *d_inj_got = dalloc<float>((size_t) T * HC);
    cudaMemcpy(d_x, xn16.data(), xn16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    gm.bf16(d_x, d_wd, d_lo, T, LR, D);
    strata::prefill::gr_silu(d_lo, d_lo16_ref, T, st);
    gm.bf16(d_x, d_wi, d_inj_ref, T, HC, D);
    if (!strata::prefill::gr_down_silu_inj(d_x, d_wd, d_wi, d_lo16_got, d_inj_got, T, st)) {
        std::printf("FAIL down+inj T=%lld: refused\n", (long long) T);
        return 1;
    }
    cudaStreamSynchronize(st);
    std::vector<uint16_t> lref((size_t) T * LR), lgot((size_t) T * LR);
    std::vector<float> iref((size_t) T * HC), igot((size_t) T * HC);
    cudaMemcpy(lref.data(), d_lo16_ref, lref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(lgot.data(), d_lo16_got, lgot.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(iref.data(), d_inj_ref, iref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(igot.data(), d_inj_got, igot.size() * 4, cudaMemcpyDeviceToHost);
    double lmd = 0, lmv = 0, imd = 0, imv = 0;
    for (size_t i = 0; i < lref.size(); ++i) {
        const float a = from_f16(lref[i]), b = from_f16(lgot[i]);
        lmd = std::max(lmd, (double) std::fabs(a - b));
        lmv = std::max(lmv, (double) std::fabs(a));
    }
    for (size_t i = 0; i < iref.size(); ++i) {
        imd = std::max(imd, (double) std::fabs(iref[i] - igot[i]));
        imv = std::max(imv, (double) std::fabs(iref[i]));
    }
    // Check vs FP64 on sampled rows
    double el_ref = 0, el_got = 0, el_v = 0, ei_ref = 0, ei_got = 0, ei_v = 0;
    const int ns = (int) std::min<int64_t>(T, 8);
    for (int t = 0; t < ns; ++t) {
        for (int n = 0; n < LR; n += 19) {
            double acc = 0.0;
            for (int k = 0; k < D; ++k) acc += (double) from_f16(xn16[(size_t) t * D + k]) * (double) from_bf16(wd[(size_t) n * D + k]);
            const double x = acc / (double) HC;
            const double ex = x / (1.0 + std::exp(-x));
            el_ref = std::max(el_ref, std::fabs(from_f16(lref[(size_t) t * LR + n]) - ex));
            el_got = std::max(el_got, std::fabs(from_f16(lgot[(size_t) t * LR + n]) - ex));
            el_v = std::max(el_v, std::fabs(ex));
        }
        for (int c = 0; c < HC; ++c) {
            double acc = 0.0;
            for (int k = 0; k < D; ++k) acc += (double) from_f16(xn16[(size_t) t * D + k]) * (double) from_bf16(wi[(size_t) c * D + k]);
            ei_ref = std::max(ei_ref, std::fabs(iref[(size_t) t * HC + c] - acc));
            ei_got = std::max(ei_got, std::fabs(igot[(size_t) t * HC + c] - acc));
            ei_v = std::max(ei_v, std::fabs(acc));
        }
    }
    const double lrel = lmd / std::max(lmv, 1e-30), irel = imd / std::max(imv, 1e-30);
    const bool bad = lrel > 2e-3 || irel > 2e-3 || el_got > 2.0 * el_ref + 1e-3 * el_v || ei_got > 2.0 * ei_ref + 1e-4 * ei_v;
    std::printf("%s down+inj T=%-6lld lo16 rel %.2e (FP64 ref %.2e fused %.2e) | inj rel %.2e (FP64 ref %.2e fused %.2e)\n",
                bad ? "FAIL" : "ok  ", (long long) T, lrel, el_ref / std::max(el_v, 1e-30), el_got / std::max(el_v, 1e-30),
                irel, ei_ref / std::max(ei_v, 1e-30), ei_got / std::max(ei_v, 1e-30));
    cudaFree(d_x); cudaFree(d_wd); cudaFree(d_wi); cudaFree(d_lo16_ref); cudaFree(d_lo16_got);
    cudaFree(d_lo); cudaFree(d_inj_ref); cudaFree(d_inj_got);
    return bad ? 1 : 0;
}

void bench_down_silu_inj(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T) {
    gm.set_f16_io(true);
    strata::prefill::set_act_f16(true);
    struct Reset {
        strata::prefill::Gemm& g;
        ~Reset() { g.set_f16_io(false); strata::prefill::set_act_f16(false); }
    } reset{gm};
    uint16_t *d_x = dalloc<uint16_t>((size_t) T * D), *d_wd = dalloc<uint16_t>((size_t) LR * D), *d_wi = dalloc<uint16_t>((size_t) HC * D);
    uint16_t *d_lo16 = dalloc<uint16_t>((size_t) T * LR);
    float *d_lo = dalloc<float>((size_t) T * LR), *d_inj = dalloc<float>((size_t) T * HC);
    cudaMemset(d_x, 0x38, (size_t) T * D * 2);
    cudaMemset(d_wd, 0x3c, (size_t) LR * D * 2);
    cudaMemset(d_wi, 0x3c, (size_t) HC * D * 2);
    cudaEvent_t e0, e1, em;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&em);
    std::vector<float> tp, td, ti, tf;
    for (int i = 0; i < 23; ++i) {
        const bool fused_first = i & 1;
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == fused_first) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_down_silu_inj(d_x, d_wd, d_wi, d_lo16, d_inj, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 3) tf.push_back(ms);
            } else {
                cudaEventRecord(e0, st);
                gm.bf16(d_x, d_wd, d_lo, T, LR, D);
                strata::prefill::gr_silu(d_lo, d_lo16, T, st);
                cudaEventRecord(em, st);
                gm.bf16(d_x, d_wi, d_inj, T, HC, D);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msd; cudaEventElapsedTime(&ms, e0, e1); cudaEventElapsedTime(&msd, e0, em);
                if (i >= 3) { tp.push_back(ms); td.push_back(msd); ti.push_back(ms - msd); }
            }
        }
    }
    const float p = median(tp), f = median(tf);
    std::printf("  down+inj T=%-6lld default %.3f ms (down+silu %.3f + inj %.3f) | fused %.3f ms: %.2fx (%.1f TFLOPS)\n",
                (long long) T, p, median(td), median(ti), f, p / f, 2.0 * T * D * (LR + HC) / f / 1e9);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(em);
    cudaFree(d_x); cudaFree(d_wd); cudaFree(d_wi); cudaFree(d_lo16); cudaFree(d_lo); cudaFree(d_inj);
}
#endif

// Verify Commit 1's null-mixed path (STRATA_PF_SKIP_DEAD_MIXED=1) and direct BF16/FP16 DFlash2 taps.
int check_null_mixed_and_taps(cudaStream_t st, uint32_t seed) {
    int fails = 0;
    {
        const int64_t T = 65;
        Inputs in(T, seed, false);
        Outputs ref(T), got(T);
        float* d_gated = dalloc<float>((size_t) T * D);
        cudaMemset(d_gated, 0, (size_t) T * D * 4);
        strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, d_gated, ref.mixed, ref.bf, T, st, ref.h);
        strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, d_gated, nullptr, got.bf, T, st, got.h);
        cudaStreamSynchronize(st);
        const size_t n = (size_t) T * N;
        std::vector<uint16_t> abf(n), bbf(n), ah(n), bh(n);
        cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost);
        bool bad = (abf != bbf) || (ah != bh);
        std::printf("%s null-mixed gr_mix_r T=%lld bitwise\n", bad ? "FAIL" : "ok  ", (long long) T);
        if (bad) ++fails;
        if (strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, ref.mixed, ref.bf, ref.h, T, st) &&
            strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, nullptr, got.bf, got.h, T, st)) {
            cudaStreamSynchronize(st);
            cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost);
            bad = (abf != bbf) || (ah != bh);
            std::printf("%s null-mixed gr_upmix T=%lld bitwise\n", bad ? "FAIL" : "ok  ", (long long) T);
            if (bad) ++fails;
        }
        cudaFree(d_gated);
    }
    // Contiguous & strided BF16/FP16 DFlash2 tap checks (0-ULP bitwise exact).
    for (int f16 = 0; f16 < 2; ++f16) {
        const int n_rows = 17, row_stride = 3, dst_slots = 5;
        const int src_rows = (n_rows - 1) * row_stride + 1;
        std::mt19937 g(seed ^ (uint32_t) (0x900d + f16));
        std::normal_distribution<float> nd(0.0f, 3.0f);
        std::vector<uint16_t> src((size_t) src_rows * N);
        for (auto& x : src) x = f16 ? to_f16(nd(g)) : to_bf16(nd(g));
        uint16_t* d_src = dalloc<uint16_t>(src.size());
        float* d_dst = dalloc<float>((size_t) n_rows * dst_slots * N);
        cudaMemcpy(d_src, src.data(), src.size() * 2, cudaMemcpyHostToDevice);
        for (int strided = 0; strided < 2; ++strided) {
            const int stride_r = strided ? row_stride : 1;
            const int slot = 2;
            cudaMemset(d_dst, 0, (size_t) n_rows * dst_slots * N * 4);
            if (f16) {
                if (strided)
                    strata::prefill::df2_tap_rows_strided_f16(d_src, d_dst + (size_t) slot * N,
                                                              (int64_t) dst_slots * N, N, n_rows, stride_r, st);
                else
                    strata::prefill::df2_tap_rows_f16(d_src, d_dst + (size_t) slot * N,
                                                      (int64_t) dst_slots * N, N, n_rows, st);
            } else {
                if (strided)
                    strata::prefill::df2_tap_rows_strided_bf16(d_src, d_dst + (size_t) slot * N,
                                                               (int64_t) dst_slots * N, N, n_rows, stride_r, st);
                else
                    strata::prefill::df2_tap_rows_bf16(d_src, d_dst + (size_t) slot * N,
                                                       (int64_t) dst_slots * N, N, n_rows, st);
            }
            cudaStreamSynchronize(st);
            std::vector<float> got((size_t) n_rows * dst_slots * N);
            cudaMemcpy(got.data(), d_dst, got.size() * 4, cudaMemcpyDeviceToHost);
            size_t diffs = 0;
            for (int r = 0; r < n_rows; ++r) {
                for (int d = 0; d < N; ++d) {
                    const uint16_t h = src[(size_t) r * stride_r * N + d];
                    const float ref_v = f16 ? from_f16(h) : from_bf16(h);
                    const float got_v = got[(size_t) r * dst_slots * N + (size_t) slot * N + d];
                    if (std::memcmp(&ref_v, &got_v, 4) != 0) ++diffs;
                }
            }
            std::printf("%s df2_tap_%s_%s rows=%d diffs=%zu\n", diffs ? "FAIL" : "ok  ",
                        f16 ? "f16" : "bf16", strided ? "strided" : "contig", n_rows, diffs);
            if (diffs) ++fails;
        }
        cudaFree(d_src); cudaFree(d_dst);
    }
    return fails;
}

#if defined(STRATA_HIP_GFX906)
// Host Q8_0 SoA64 packer matching gr_pack_q8_soa64_kernel<false> byte-for-byte.
void pack_q8_soa64_host(const std::vector<float>& w_f32, std::vector<uint8_t>& soa, std::vector<float>& w_deq) {
    constexpr int NB = D / 32;
    constexpr int N_RT = LR / 64;
    soa.assign((size_t) N_RT * NB * 2176u, 0u);
    w_deq.resize((size_t) LR * D);
    for (int row = 0; row < LR; ++row) {
        const int rt = row >> 6;
        const int l = row & 63;
        for (int kb = 0; kb < NB; ++kb) {
            const float* src = w_f32.data() + (size_t) row * D + kb * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(src[k]));
            const uint16_t d_bits = to_f16(amax / 127.0f);
            const float d = from_f16(d_bits);
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* tp = soa.data() + ((size_t) rt * NB + (size_t) kb) * 2176u;
            std::memcpy(tp + (size_t) l * 2u, &d_bits, 2);
            for (int k = 0; k < 32; ++k) {
                int q = (int) std::lrintf(src[k] * id);
                q = std::max(-127, std::min(127, q));
                const int8_t qs = (int8_t) q;
                const size_t off = (k < 16) ? (128u + (size_t) l * 16u + (size_t) k)
                                            : (1152u + (size_t) l * 16u + (size_t) (k - 16));
                tp[off] = (uint8_t) qs;
                w_deq[(size_t) row * D + kb * 32 + k] = d * (float) qs;
            }
        }
    }
}

int check_norm_write_inject_gfx906(cudaStream_t st, int64_t T, uint32_t seed) {
    constexpr float EPS = 1e-6f;
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj_cur((size_t) T * HC), wn(D);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : R) x = nd(g) * 2.5f;
    for (auto& x : bo) x = nd(g) * 1.5f;
    for (auto& x : inj_cur) x = nd(g) * 1.2f;
    for (auto& x : wn) x = 1.0f + 0.1f * nd(g);
    for (auto& x : wi) x = to_bf16(nd(g) * 0.05f);

    float *d_R1 = dalloc<float>(R.size()), *d_R2 = dalloc<float>(R.size());
    float *d_bo = dalloc<float>(bo.size()), *d_inj_cur = dalloc<float>(inj_cur.size());
    float *d_wn = dalloc<float>(wn.size()), *d_rs1 = dalloc<float>((size_t) T * HC), *d_rs2 = dalloc<float>((size_t) T * HC);
    float *d_inj1 = dalloc<float>((size_t) T * HC), *d_inj2 = dalloc<float>((size_t) T * HC);
    uint16_t* d_wi = dalloc<uint16_t>(wi.size());
    cudaMemcpy(d_R1, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R2, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj_cur, inj_cur.data(), inj_cur.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);

    // 1) gr_norm_rs_inject_gfx906 (read-only R)
    if (!strata::prefill::gr_norm_rs_inject_gfx906(d_R1, d_wn, d_wi, EPS, d_rs1, d_inj1, T, st)) {
        std::printf("FAIL norm_rs_inject_gfx906 T=%lld: refused\n", (long long) T);
        return 1;
    }
    // 2) gr_write_norm_rs_inject_gfx906 (updates R2 in place)
    if (!strata::prefill::gr_write_norm_rs_inject_gfx906(d_R2, d_bo, d_inj_cur, HC, d_wn, d_wi, EPS, d_rs2, d_inj2, T, st)) {
        std::printf("FAIL write_norm_rs_inject_gfx906 T=%lld: refused\n", (long long) T);
        return 1;
    }
    cudaStreamSynchronize(st);

    std::vector<float> rs1((size_t) T * HC), inj1((size_t) T * HC);
    std::vector<float> R2_got(R.size()), rs2((size_t) T * HC), inj2((size_t) T * HC);
    cudaMemcpy(rs1.data(), d_rs1, rs1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(inj1.data(), d_inj1, inj1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(R2_got.data(), d_R2, R2_got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rs2.data(), d_rs2, rs2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(inj2.data(), d_inj2, inj2.size() * 4, cudaMemcpyDeviceToHost);

    // FP64 reference check on sampled tokens
    const int ns = (int) std::min<int64_t>(T, 16);
    double e_rs1 = 0, v_rs1 = 0, e_inj1 = 0, v_inj1 = 0;
    double e_R2 = 0, v_R2 = 0, e_rs2 = 0, v_rs2 = 0, e_inj2 = 0, v_inj2 = 0;
    size_t nonfinite = 0;
    for (int s = 0; s < ns; ++s) {
        const int64_t t = (s == ns - 1) ? (T - 1) : (int64_t) ((size_t) s * (size_t) T / (size_t) ns);
        double i1[HC] = {}, i2[HC] = {};
        for (int c = 0; c < HC; ++c) {
            double ss1 = 0.0, ss2 = 0.0;
            const double sc = 2.0 / (1.0 + std::exp(-(double) inj_cur[(size_t) t * HC + c] / (double) HC));
            for (int d = 0; d < N; ++d) {
                const double r0 = R[(size_t) (t * HC + c) * N + d];
                const double r1 = r0 + (double) bo[(size_t) t * N + d] * sc;
                const float rg = R2_got[(size_t) (t * HC + c) * N + d];
                if (!std::isfinite(rg)) ++nonfinite;
                e_R2 = std::max(e_R2, std::fabs((double) rg - r1));
                v_R2 = std::max(v_R2, std::fabs(r1));
                ss1 += r0 * r0;
                ss2 += r1 * r1;
            }
            const double ref_rs1 = 1.0 / std::sqrt(ss1 / (double) N + (double) EPS);
            const double ref_rs2 = 1.0 / std::sqrt(ss2 / (double) N + (double) EPS);
            if (!std::isfinite(rs1[(size_t) t * HC + c]) || !std::isfinite(rs2[(size_t) t * HC + c])) ++nonfinite;
            e_rs1 = std::max(e_rs1, std::fabs((double) rs1[(size_t) t * HC + c] - ref_rs1));
            v_rs1 = std::max(v_rs1, std::fabs(ref_rs1));
            e_rs2 = std::max(e_rs2, std::fabs((double) rs2[(size_t) t * HC + c] - ref_rs2));
            v_rs2 = std::max(v_rs2, std::fabs(ref_rs2));
            for (int d = 0; d < N; ++d) {
                const double r0 = R[(size_t) (t * HC + c) * N + d];
                const double r1 = r0 + (double) bo[(size_t) t * N + d] * sc;
                const double y1 = r0 * ref_rs1 * (double) wn[c * N + d];
                const double y2 = r1 * ref_rs2 * (double) wn[c * N + d];
                for (int j = 0; j < HC; ++j) {
                    const double wj = (double) from_bf16(wi[(size_t) j * D + (size_t) c * N + d]);
                    i1[j] += y1 * wj;
                    i2[j] += y2 * wj;
                }
            }
        }
        for (int j = 0; j < HC; ++j) {
            if (!std::isfinite(inj1[(size_t) t * HC + j]) || !std::isfinite(inj2[(size_t) t * HC + j])) ++nonfinite;
            e_inj1 = std::max(e_inj1, std::fabs((double) inj1[(size_t) t * HC + j] - i1[j]));
            v_inj1 = std::max(v_inj1, std::fabs(i1[j]));
            e_inj2 = std::max(e_inj2, std::fabs((double) inj2[(size_t) t * HC + j] - i2[j]));
            v_inj2 = std::max(v_inj2, std::fabs(i2[j]));
        }
    }
    const double r_rs1 = e_rs1 / std::max(v_rs1, 1e-30), r_inj1 = e_inj1 / std::max(v_inj1, 1e-30);
    const double r_R2 = e_R2 / std::max(v_R2, 1e-30), r_rs2 = e_rs2 / std::max(v_rs2, 1e-30), r_inj2 = e_inj2 / std::max(v_inj2, 1e-30);
    const bool bad = nonfinite != 0 || r_rs1 > 1e-5 || r_inj1 > 1e-5 || r_R2 > 1e-5 || r_rs2 > 1e-5 || r_inj2 > 1e-5;
    std::printf("%s norm/write+inj906 T=%-6lld rs1 %.2e inj1 %.2e | R2 %.2e rs2 %.2e inj2 %.2e\n",
                bad ? "FAIL" : "ok  ", (long long) T, r_rs1, r_inj1, r_R2, r_rs2, r_inj2);
    cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_bo); cudaFree(d_inj_cur); cudaFree(d_wn);
    cudaFree(d_rs1); cudaFree(d_rs2); cudaFree(d_inj1); cudaFree(d_inj2); cudaFree(d_wi);
    return bad ? 1 : 0;
}

int check_norm_down_silu_gfx906(cudaStream_t st, int64_t T, uint32_t seed, bool q8_soa64, bool f16_act) {
    strata::prefill::set_act_f16(f16_act);
    struct Reset { ~Reset() { strata::prefill::set_act_f16(false); } } reset;
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) T * D), rs((size_t) T * HC), wn(D), wd_f32((size_t) LR * D);
    for (auto& x : R) x = nd(g) * 2.0f;
    for (auto& x : rs) x = 0.25f + 0.2f * std::fabs(nd(g));
    for (auto& x : wn) x = 1.0f + 0.1f * nd(g);
    for (auto& x : wd_f32) x = nd(g) * 0.05f;

    std::vector<uint8_t> wd_soa;
    std::vector<uint16_t> wd_bf16;
    std::vector<float> wd_ref((size_t) LR * D);
    void* d_wd = nullptr;
    if (q8_soa64) {
        pack_q8_soa64_host(wd_f32, wd_soa, wd_ref);
        uint8_t* p = dalloc<uint8_t>(wd_soa.size());
        cudaMemcpy(p, wd_soa.data(), wd_soa.size(), cudaMemcpyHostToDevice);
        d_wd = p;
    } else {
        wd_bf16.resize((size_t) LR * D);
        for (size_t i = 0; i < wd_bf16.size(); ++i) {
            wd_bf16[i] = to_bf16(wd_f32[i]);
            wd_ref[i] = from_bf16(wd_bf16[i]);
        }
        uint16_t* p = dalloc<uint16_t>(wd_bf16.size());
        cudaMemcpy(p, wd_bf16.data(), wd_bf16.size() * 2, cudaMemcpyHostToDevice);
        d_wd = p;
    }

    float *d_R = dalloc<float>(R.size()), *d_rs = dalloc<float>(rs.size()), *d_wn = dalloc<float>(wn.size());
    uint16_t* d_lo16 = dalloc<uint16_t>((size_t) T * LR);
    cudaMemcpy(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);

    if (!strata::prefill::gr_norm_down_silu_gfx906(d_R, d_rs, d_wn, d_wd, q8_soa64, d_lo16, T, st)) {
        std::printf("FAIL norm_down_silu906(%s,%s) T=%lld: refused\n", q8_soa64 ? "q8" : "bf16", f16_act ? "f16" : "bf16", (long long) T);
        return 1;
    }
    cudaStreamSynchronize(st);
    std::vector<uint16_t> got((size_t) T * LR);
    cudaMemcpy(got.data(), d_lo16, got.size() * 2, cudaMemcpyDeviceToHost);

    double err = 0.0, ref_max = 0.0;
    size_t nonfinite = 0;
    const int ns = (int) std::min<int64_t>(T, 12);
    for (int s = 0; s < ns; ++s) {
        const int64_t t = (s == ns - 1) ? (T - 1) : (int64_t) ((size_t) s * (size_t) T / (size_t) ns);
        for (int n = 0; n < LR; n += 13) {
            double acc = 0.0;
            for (int c = 0; c < HC; ++c) {
                const double rsc = (double) rs[(size_t) t * HC + c];
                for (int d = 0; d < N; ++d) {
                    const int k = c * N + d;
                    const double x = (double) R[(size_t) t * D + k] * rsc * (double) wn[k];
                    acc += x * (double) wd_ref[(size_t) n * D + k];
                }
            }
            const double x = acc / (double) HC;
            const double ex = x / (1.0 + std::exp(-x));
            const float gv = f16_act ? from_f16(got[(size_t) t * LR + n]) : from_bf16(got[(size_t) t * LR + n]);
            if (!std::isfinite(gv)) ++nonfinite;
            err = std::max(err, std::fabs((double) gv - ex));
            ref_max = std::max(ref_max, std::fabs(ex));
        }
    }
    const double rel = err / std::max(ref_max, 1e-30);
    const double tol = f16_act ? 3e-3 : 1.0e-2;
    const bool bad = nonfinite != 0 || rel > tol;
    std::printf("%s norm_down_silu906(%-4s,%-4s) T=%-6lld vs FP64 rel %.2e (tol %.1e)\n",
                bad ? "FAIL" : "ok  ", q8_soa64 ? "q8" : "bf16", f16_act ? "f16" : "bf16",
                (long long) T, rel, tol);
    cudaFree(d_R); cudaFree(d_rs); cudaFree(d_wn); cudaFree(d_wd); cudaFree(d_lo16);
    return bad ? 1 : 0;
}

void bench_norm_down_silu_gfx906(cudaStream_t st, int64_t T) {
    strata::prefill::set_act_f16(true);
    struct Reset { ~Reset() { strata::prefill::set_act_f16(false); } } reset;
    constexpr float EPS = 1e-6f;
    constexpr int NB = D / 32, N_RT = LR / 64;
    float *d_R = dalloc<float>((size_t) T * D), *d_bo = dalloc<float>((size_t) T * N);
    float *d_wn = dalloc<float>(D), *d_rs = dalloc<float>((size_t) T * HC);
    float *d_inj0 = dalloc<float>((size_t) T * HC), *d_inj1 = dalloc<float>((size_t) T * HC);
    uint16_t *d_xn16 = dalloc<uint16_t>((size_t) T * D), *d_wd_bf16 = dalloc<uint16_t>((size_t) LR * D);
    uint16_t *d_wi = dalloc<uint16_t>((size_t) HC * D), *d_lo16 = dalloc<uint16_t>((size_t) T * LR);
    uint8_t* d_wd_soa = dalloc<uint8_t>((size_t) N_RT * NB * 2176u);
    cudaMemset(d_R, 0x3e, (size_t) T * D * 4);
    cudaMemset(d_bo, 0x3d, (size_t) T * N * 4);
    cudaMemset(d_wn, 0x3f, (size_t) D * 4);
    cudaMemset(d_rs, 0x3f, (size_t) T * HC * 4);
    cudaMemset(d_inj0, 0x00, (size_t) T * HC * 4);
    cudaMemset(d_wd_bf16, 0x3c, (size_t) LR * D * 2);
    cudaMemset(d_wi, 0x3c, (size_t) HC * D * 2);
    cudaMemset(d_wd_soa, 0x30, (size_t) N_RT * NB * 2176u);

    cudaEvent_t e0, e1, em;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&em);
    std::vector<float> t_old, t_old_w, t_old_d, t_new_q8, t_new_w, t_new_d, t_new_bf;
    for (int i = 0; i < 23; ++i) {
        const int order = i % 3;
        for (int step = 0; step < 3; ++step) {
            const int which = (order + step) % 3;
            if (which == 0) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_write_norm_rs(d_R, d_bo, d_inj0, HC, d_wn, EPS, d_rs, d_xn16, T, st);
                cudaEventRecord(em, st);
                strata::prefill::gr_down_silu_inj(d_xn16, d_wd_bf16, d_wi, d_lo16, d_inj1, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msw; cudaEventElapsedTime(&ms, e0, e1); cudaEventElapsedTime(&msw, e0, em);
                if (i >= 3) { t_old.push_back(ms); t_old_w.push_back(msw); t_old_d.push_back(ms - msw); }
            } else if (which == 1) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_write_norm_rs_inject_gfx906(d_R, d_bo, d_inj0, HC, d_wn, d_wi, EPS, d_rs, d_inj1, T, st);
                cudaEventRecord(em, st);
                strata::prefill::gr_norm_down_silu_gfx906(d_R, d_rs, d_wn, d_wd_soa, true, d_lo16, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msw; cudaEventElapsedTime(&ms, e0, e1); cudaEventElapsedTime(&msw, e0, em);
                if (i >= 3) { t_new_q8.push_back(ms); t_new_w.push_back(msw); t_new_d.push_back(ms - msw); }
            } else {
                cudaEventRecord(e0, st);
                strata::prefill::gr_write_norm_rs_inject_gfx906(d_R, d_bo, d_inj0, HC, d_wn, d_wi, EPS, d_rs, d_inj1, T, st);
                strata::prefill::gr_norm_down_silu_gfx906(d_R, d_rs, d_wn, d_wd_bf16, false, d_lo16, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 3) t_new_bf.push_back(ms);
            }
        }
    }
    const float mo = median(t_old), mq = median(t_new_q8), mb = median(t_new_bf);
    std::printf("  hc_write+down T=%-6lld old %.3f ms (wr %.3f + dn_inj %.3f) | new_q8 %.3f ms (wr_inj %.3f + ndn %.3f): %.2fx | new_bf16 %.3f ms (%.2fx)\n",
                (long long) T, mo, median(t_old_w), median(t_old_d),
                mq, median(t_new_w), median(t_new_d), mo / mq, mb, mo / mb);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(em);
    cudaFree(d_R); cudaFree(d_bo); cudaFree(d_wn); cudaFree(d_rs); cudaFree(d_inj0); cudaFree(d_inj1);
    cudaFree(d_xn16); cudaFree(d_wd_bf16); cudaFree(d_wi); cudaFree(d_lo16); cudaFree(d_wd_soa);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    {   // the fused read is sm_80+ (cp.async, BF16 mma): an older card has nothing to compare
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            std::printf("gr_upmix_parity: no CUDA device, skipped\n");
            return 77;
        }
#if defined(__HIPCC__)
        cudaDeviceProp prop;   // HIP: gfx11 WMMA or gfx906 v_dot2_f32_f16
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
            (!strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) &&
             !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx906"))) {
            std::printf("gr_upmix_parity: not a gfx906/gfx11 device, skipped\n");
            return 77;
        }
#else
        if (major < 8) { std::printf("gr_upmix_parity: sm_%d0, the fused read needs sm_80+: skipped\n", major); return 77; }
#endif
    }
    bool do_bench = false;
    int64_t Tmax = 32768;   // --max-t N: smaller sizes only (an iGPU that shares its memory: 2,048 tokens need about 0.4 GB)
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        else if (std::string(argv[i]) == "--max-t" && i + 1 < argc) Tmax = std::atoll(argv[++i]);
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gm;
    std::string err;
    if (!gm.init(st, (int64_t) D * LR, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    float* gated = dalloc<float>((size_t) Tmax * D);
    int fails = 0;
    uint32_t seed = 101;
    for (const int64_t T : {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 96, 126, 127, 128, 129, 600, 1000, 2048, 4099, 8192, 32768}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++); }
    fails += check_null_mixed_and_taps(st, seed++);
#if defined(__HIPCC__)
    // the FP16 prompt path (STRATA_HIP_PROMPT_F16=1): the up-mix reads FP16 images (it read them as BF16 before; the FP64 column is the arbiter)
    for (const int64_t T : {33, 128, 600, 2048, 4099, 8192}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++, true); }
    {
        cudaDeviceProp prop;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx906")) {
            for (const int64_t T : {1, 33, 127, 128, 129, 512, 2048, 4099}) {
                if (T <= Tmax) fails += check_down_silu_inj(gm, st, T, seed++);
            }
#if defined(STRATA_HIP_GFX906)
            for (const int64_t T : {1, 7, 33, 63, 64, 65, 127, 128, 129, 512, 2048, 4099}) {
                if (T <= Tmax) fails += check_norm_write_inject_gfx906(st, T, seed++);
            }
            for (const int64_t T : {1, 33, 63, 64, 65, 127, 128, 129, 512, 2048, 4099}) {
                if (T <= Tmax) {
                    fails += check_norm_down_silu_gfx906(st, T, seed++, true, true);
                    fails += check_norm_down_silu_gfx906(st, T, seed++, false, true);
                }
            }
            for (const int64_t T : {33, 129, 512}) {
                if (T <= Tmax) {
                    fails += check_norm_down_silu_gfx906(st, T, seed++, true, false);
                    fails += check_norm_down_silu_gfx906(st, T, seed++, false, false);
                }
            }
#endif
        }
    }
#endif
    if (do_bench) {
        std::printf("--bench: the hyper-connection read's up projection + mix (FP16 io, medians of 20 alternating runs)\n");
#if defined(__HIPCC__)
        gm.set_f16_io(true);
        strata::prefill::set_act_f16(true);
#endif
        for (const int64_t T : {512, 1024, 2048, 4096, 8192, 16384}) { if (T <= Tmax) bench(gm, st, gated, T, true); }
#if defined(__HIPCC__)
        gm.set_f16_io(false);
        strata::prefill::set_act_f16(false);
        cudaDeviceProp prop;
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx906")) {
            std::printf("--bench: fused HC down + SiLU + inject (FP16 io, medians of 20 alternating runs)\n");
            for (const int64_t T : {256, 512, 1024, 2048, 4096, 8192, 16384}) { if (T <= Tmax) bench_down_silu_inj(gm, st, T); }
#if defined(STRATA_HIP_GFX906)
            std::printf("--bench: Stage Q4-13 fused HC write+norm+inj + norm+down+silu (FP16 io, medians of 20 alternating runs)\n");
            for (const int64_t T : {512, 1024, 2048, 4096, 8192}) { if (T <= Tmax) bench_norm_down_silu_gfx906(st, T); }
#endif
        }
#endif
    }
    cudaFree(gated);
    std::printf("gr_upmix_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
