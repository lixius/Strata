// engine/src/kernels/gfx906_w4a4_prefill_parity.cu
// Stage Q4-21 Pillar 2 Standalone Parity & Microbench for MI50 (gfx906):
//   - Tests `gfx906_dense_w4a4_gemm.cuh` (Q8_0 SoA64 & SoA16 -> FWHT-64 Q4_0_SOA64 + sdot8 64x128 & 128x128)
//   - Tests `gfx906_moe_prefill_w4a4.cuh` (Q5_K & Q6_K SoA64 & Raw -> FWHT-64 Q4_0_SOA64 + sdot8 GU & Down)
//   - Reports cosine similarity, relative RMSE, max error vs exact FP32 reference, AND MI50 repack + GEMM TOP/s!
//
// Build (inside strata714):
//   hipcc -O3 -DNDEBUG --offload-arch=gfx906 -DSTRATA_GFX906_W4A4_STANDALONE \
//     -Iengine/src/kernels/cuda engine/src/kernels/gfx906_w4a4_prefill_parity.cu \
//     -o build-q4lite-mi50/gfx906_w4a4_prefill_parity

#define STRATA_GFX906_W4A4_STANDALONE 1
#include "gfx906_dense_w4a4_gemm.cuh"
#include "gfx906_moe_prefill_w4a4.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels::gfx906_fwht_q40;

static void ck(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", msg, hipGetErrorString(e));
        std::exit(1);
    }
}

static uint16_t f2h(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static float h2f(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

struct Metrics {
    double cos_sim;
    double rel_rmse;
    double max_abs;
};

static Metrics eval_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0, n0 = 0, n1 = 0, err2 = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        dot += a * b;
        n0 += a * a;
        n1 += b * b;
        const double d = std::fabs(a - b);
        err2 += d * d;
        if (d > mx) mx = d;
    }
    return {dot / (std::sqrt(n0 * n1) + 1e-30), std::sqrt(err2 / (n0 + 1e-30)), mx};
}

// Pack [N, K] Q8_0 (float -> Q8_0) into SoA64 (or SoA16) + return exact dequantized FP32 W
static void make_q8_soa(int N, int K, bool soa16, std::mt19937& rng,
                        std::vector<uint8_t>& w_soa, std::vector<float>& w_fp32) {
    std::normal_distribution<float> nd(0.0f, 0.04f);
    w_fp32.assign((size_t)N * K, 0.0f);
    const int nb = K / 32;
    const size_t tile_b = 2176u;
    if (!soa16) {
        w_soa.assign((size_t)(N / 64) * nb * tile_b, 0u);
    } else {
        w_soa.assign((size_t)(N / 16) * (nb / 4) * tile_b, 0u);
    }
    for (int r = 0; r < N; ++r) {
        for (int kb = 0; kb < nb; ++kb) {
            float vals[32];
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = nd(rng);
                am = std::max(am, std::fabs(vals[j]));
            }
            const uint16_t dh = f2h(am / 127.0f);
            const float d = h2f(dh);
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            int8_t qs[32];
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrint(vals[j] * inv);
                q = std::max(-127, std::min(127, q));
                qs[j] = (int8_t)q;
                w_fp32[(size_t)r * K + kb * 32 + j] = d * (float)q;
            }
            if (!soa16) {
                const int rt64 = r / 64, l = r % 64;
                uint8_t* tp = w_soa.data() + ((size_t)rt64 * nb + kb) * tile_b;
                std::memcpy(tp + l * 2, &dh, 2);
                std::memcpy(tp + 128 + l * 16, qs, 16);
                std::memcpy(tp + 1152 + l * 16, qs + 16, 16);
            } else {
                const int rt16 = r / 16, r16 = r % 16;
                const int kt = kb / 4, k4 = kb % 4, lt = k4 * 16 + r16;
                uint8_t* tp = w_soa.data() + ((size_t)rt16 * (nb / 4) + kt) * tile_b;
                std::memcpy(tp + lt * 2, &dh, 2);
                std::memcpy(tp + 128 + lt * 16, qs, 16);
                std::memcpy(tp + 1152 + lt * 16, qs + 16, 16);
            }
        }
    }
}

// Build valid raw Q6_K [N, K] + SoA64 repacked version + exact FP32 dequantized W
static void make_q6k(int N, int K, std::mt19937& rng,
                     std::vector<uint8_t>& raw, std::vector<uint8_t>& soa64, std::vector<float>& w_fp32) {
    std::uniform_int_distribution<int> qd(-32, 31);
    std::uniform_int_distribution<int> sd(-12, 12);
    const int nu = K / 256;
    raw.assign((size_t)N * nu * 210u, 0u);
    soa64.assign((size_t)(N / 64) * nu * 13440u, 0u);
    w_fp32.assign((size_t)N * K, 0.0f);

    for (int r = 0; r < N; ++r) {
        const int rb = r / 64, l = r % 64;
        for (int u = 0; u < nu; ++u) {
            uint8_t* blk = raw.data() + ((size_t)r * nu + u) * 210u;
            uint8_t* ql = blk;
            uint8_t* qh = blk + 128;
            int8_t*  sc = reinterpret_cast<int8_t*>(blk + 192);
            const uint16_t dh = f2h(0.0025f);
            const float d = h2f(dh);
            std::memcpy(blk + 208, &dh, 2);
            for (int i = 0; i < 16; ++i) {
                int s = sd(rng);
                if (s == 0) s = 3;
                sc[i] = (int8_t)s;
            }
            for (int h = 0; h < 2; ++h) {
                for (int j = 0; j < 32; ++j) {
                    const int q0 = qd(rng) + 32;
                    const int q1 = qd(rng) + 32;
                    const int q2 = qd(rng) + 32;
                    const int q3 = qd(rng) + 32;
                    ql[h * 64 + j]      = (uint8_t)((q0 & 0xF) | ((q2 & 0xF) << 4));
                    ql[h * 64 + 32 + j] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                    qh[h * 32 + j]      = (uint8_t)(((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) |
                                                    (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6));
                    const int is = j / 16;
                    w_fp32[(size_t)r * K + u * 256 + h * 128 +  0 + j] = d * sc[h * 8 + is + 0] * (q0 - 32);
                    w_fp32[(size_t)r * K + u * 256 + h * 128 + 32 + j] = d * sc[h * 8 + is + 2] * (q1 - 32);
                    w_fp32[(size_t)r * K + u * 256 + h * 128 + 64 + j] = d * sc[h * 8 + is + 4] * (q2 - 32);
                    w_fp32[(size_t)r * K + u * 256 + h * 128 + 96 + j] = d * sc[h * 8 + is + 6] * (q3 - 32);
                }
            }
            // Pack exact Strata Q6_K SoA64 tile (13,440 B):
            //   [0..128): d[64] (u16), [128..1152): sc4[4][64] (u32), [1152..9344): ql[8][64][16B], [9344..13440): qh[4][64][16B]
            uint8_t* tp = soa64.data() + ((size_t)rb * nu + u) * 13440u;
            std::memcpy(tp + l * 2, blk + 208, 2);
            for (int s4 = 0; s4 < 4; ++s4) std::memcpy(tp + 128 + s4 * 256 + l * 4, blk + 192 + s4 * 4, 4);
            for (int c = 0; c < 8; ++c) std::memcpy(tp + 1152 + c * 1024 + l * 16, blk + c * 16, 16);
            for (int c = 0; c < 4; ++c) std::memcpy(tp + 9344 + c * 1024 + l * 16, blk + 128 + c * 16, 16);
        }
    }
}

// Build valid raw Q5_K [N, K] + SoA64 repacked version + exact FP32 dequantized W
static void make_q5k(int N, int K, std::mt19937& rng,
                     std::vector<uint8_t>& raw, std::vector<uint8_t>& soa64, std::vector<float>& w_fp32) {
    std::uniform_int_distribution<int> qd(0, 31);
    std::uniform_int_distribution<int> sd(4, 24);
    const int nu = K / 256;
    raw.assign((size_t)N * nu * 176u, 0u);
    soa64.assign((size_t)(N / 64) * nu * 11264u, 0u);
    w_fp32.assign((size_t)N * K, 0.0f);

    for (int r = 0; r < N; ++r) {
        const int rb = r / 64, l = r % 64;
        for (int u = 0; u < nu; ++u) {
            uint8_t* blk = raw.data() + ((size_t)r * nu + u) * 176u;
            const uint16_t dh = f2h(0.002f);
            const uint16_t dmh = f2h(0.025f);
            const float d = h2f(dh), dmin = h2f(dmh);
            std::memcpy(blk + 0, &dh, 2);
            std::memcpy(blk + 2, &dmh, 2);
            uint8_t sc[8], mn[8];
            for (int i = 0; i < 8; ++i) { sc[i] = (uint8_t)sd(rng); mn[i] = (uint8_t)sd(rng); }
            uint8_t* scales = blk + 4;
            for (int i = 0; i < 4; ++i) {
                scales[i]     = (sc[i] & 63) | ((sc[i + 4] >> 4) << 6);
                scales[i + 4] = (mn[i] & 63) | ((mn[i + 4] >> 4) << 6);
                scales[i + 8] = (sc[i + 4] & 15) | ((mn[i + 4] & 15) << 4);
            }
            uint8_t* qh = blk + 16;
            uint8_t* ql = blk + 48;
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < 32; ++j) {
                    const int q0 = qd(rng), q1 = qd(rng);
                    ql[s * 32 + j] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                    if (q0 & 16) qh[j] |= (uint8_t)(1u << (2 * s));
                    if (q1 & 16) qh[j] |= (uint8_t)(1u << (2 * s + 1));
                    w_fp32[(size_t)r * K + u * 256 + s * 64 +  0 + j] = d * sc[2 * s]     * q0 - dmin * mn[2 * s];
                    w_fp32[(size_t)r * K + u * 256 + s * 64 + 32 + j] = d * sc[2 * s + 1] * q1 - dmin * mn[2 * s + 1];
                }
            }
            uint8_t* tp = soa64.data() + ((size_t)rb * nu + u) * 11264u;
            for (int h = 0; h < 4; ++h) std::memcpy(tp + h * 256 + l * 4, blk + h * 4, 4);
            for (int c = 0; c < 2; ++c) std::memcpy(tp + 1024 + c * 1024 + l * 16, blk + 16 + c * 16, 16);
            for (int c = 0; c < 8; ++c) std::memcpy(tp + 3072 + c * 1024 + l * 16, blk + 48 + c * 16, 16);
        }
    }
}

static int test_dense(int T, int N, int K, bool soa16, int bench_iters) {
    std::mt19937 rng(1234 + N + (soa16 ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w_soa;
    std::vector<float> w_fp32;
    make_q8_soa(N, K, soa16, rng, w_soa, w_fp32);

    std::vector<uint16_t> x_h((size_t)T * K);
    std::vector<float> x_f((size_t)T * K);
    for (size_t i = 0; i < x_f.size(); ++i) {
        x_h[i] = f2h(nd(rng));
        x_f[i] = h2f(x_h[i]);
    }
    // Check first 32 rows against FP32 reference
    const int chk_m = std::min(T, 32);
    std::vector<float> y_ref((size_t)chk_m * N, 0.0f);
    for (int m = 0; m < chk_m; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)x_f[(size_t)m * K + k] * (double)w_fp32[(size_t)n * K + k];
            y_ref[(size_t)m * N + n] = (float)s;
        }

    uint16_t* d_x = nullptr;
    uint8_t* d_w = nullptr;
    float* d_y = nullptr;
    void* d_scr = nullptr;
    const size_t scr_bytes = 64ull * 1024 * 1024;
    ck(hipMalloc(&d_x, x_h.size() * 2), "dx");
    ck(hipMalloc(&d_w, w_soa.size()), "dw");
    ck(hipMalloc(&d_y, (size_t)T * N * 4), "dy");
    ck(hipMalloc(&d_scr, scr_bytes), "dscr");
    ck(hipMemcpy(d_x, x_h.data(), x_h.size() * 2, hipMemcpyHostToDevice), "cp x");
    ck(hipMemcpy(d_w, w_soa.data(), w_soa.size(), hipMemcpyHostToDevice), "cp w");

    setenv("STRATA_GFX906_DENSE_PF_W4A4", "3", 1);
    const bool ok = strata::prefill::gfx906_dense_w4a4::launch_dense_w4a4_gemm(
        d_x, d_w, soa16, d_y, T, N, K, N, d_scr, scr_bytes, nullptr);
    ck(hipDeviceSynchronize(), "sync dense");
    if (!ok) { std::fprintf(stderr, "FAIL dense launch returned false\n"); return 1; }

    std::vector<float> y_got((size_t)chk_m * N);
    ck(hipMemcpy(y_got.data(), d_y, y_got.size() * 4, hipMemcpyDeviceToHost), "cp y");
    const Metrics m = eval_metrics(y_ref, y_got);

    float ms_rep = 0.0f, ms_q = 0.0f, ms_g = 0.0f;
    if (bench_iters > 0) {
        hipEvent_t e0, e1, e2, e3;
        ck(hipEventCreate(&e0), "e0"); ck(hipEventCreate(&e1), "e1");
        ck(hipEventCreate(&e2), "e2"); ck(hipEventCreate(&e3), "e3");
        const int nu = K >> 8, n_rb = (N + 63) >> 6;
        const size_t w_bytes = ((size_t)n_rb * nu * kQ40SoaFullTileB + 255u) & ~size_t(255u);
        uint8_t* w_q40 = static_cast<uint8_t*>(d_scr);
        PfTile32* a_tiles = reinterpret_cast<PfTile32*>(w_q40 + w_bytes);
        const int n_mt = (T + 63) >> 6, m_pad = n_mt << 6;
        const int num_m128 = (T + 127) >> 7, num_n128 = (N + 127) >> 7;
        for (int it = 0; it < bench_iters; ++it) {
            ck(hipEventRecord(e0), "r0");
            if (!soa16) hipLaunchKernelGGL((strata::prefill::gfx906_dense_w4a4::gfx906_q8_soa_to_fwht_q40_kernel<false>), dim3(nu, n_rb), dim3(256), 0, nullptr, d_w, w_q40, N, K);
            else        hipLaunchKernelGGL((strata::prefill::gfx906_dense_w4a4::gfx906_q8_soa_to_fwht_q40_kernel<true>),  dim3(nu, n_rb), dim3(256), 0, nullptr, d_w, w_q40, N, K);
            ck(hipEventRecord(e1), "r1");
            hipLaunchKernelGGL(strata::prefill::gfx906_dense_w4a4::gfx906_fwht_q40_quant_f16_kernel, dim3(m_pad >> 2, nu), dim3(256), 0, nullptr, reinterpret_cast<const __half*>(d_x), a_tiles, T, K);
            ck(hipEventRecord(e2), "r2");
            if (T >= 128 && N >= 128 && num_m128 * num_n128 >= 120)
                hipLaunchKernelGGL(strata::prefill::gfx906_dense_w4a4::gfx906_dense_w4a4_gemm_128x128_kernel, dim3(num_m128 * num_n128), dim3(256), 0, nullptr, a_tiles, w_q40, d_y, N, T, N, K);
            else
                hipLaunchKernelGGL(strata::prefill::gfx906_dense_w4a4::gfx906_dense_w4a4_gemm_64x128_kernel, dim3(n_mt * num_n128), dim3(256), 0, nullptr, a_tiles, w_q40, d_y, N, T, N, K);
            ck(hipEventRecord(e3), "r3");
            ck(hipEventSynchronize(e3), "sync");
            float a, b, c;
            ck(hipEventElapsedTime(&a, e0, e1), "ea");
            ck(hipEventElapsedTime(&b, e1, e2), "eb");
            ck(hipEventElapsedTime(&c, e2, e3), "ec");
            ms_rep += a; ms_q += b; ms_g += c;
        }
        ms_rep /= bench_iters; ms_q /= bench_iters; ms_g /= bench_iters;
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipEventDestroy(e2); (void)hipEventDestroy(e3);
    }
    const float ms = ms_rep + ms_q + ms_g;
    const double tops = bench_iters > 0 ? (2.0 * T * N * K / (ms * 1e9)) : 0.0;
    const double gtops = bench_iters > 0 ? (2.0 * T * N * K / (ms_g * 1e9)) : 0.0;
    const bool pass = (m.cos_sim > 0.990 && m.rel_rmse < 0.14);
    std::printf("%s Dense Q8 %s T=%d N=%d K=%d: cos=%.6f rel_rmse=%.4f | tot=%.3fms (%.1fT) [rep=%.3f q=%.3f gemm=%.3f (%.1fT)]\n",
                pass ? "PASS" : "FAIL", soa16 ? "SoA16" : "SoA64", T, N, K, m.cos_sim, m.rel_rmse, ms, tops, ms_rep, ms_q, ms_g, gtops);

    (void)hipFree(d_x); (void)hipFree(d_w); (void)hipFree(d_y); (void)hipFree(d_scr);
    return pass ? 0 : 1;
}

static int test_moe(int type_id, bool soa, int n_exp, int tok_per_exp, int bench_iters) {
    const int n_embd = 2048, n_ff = 512;
    std::mt19937 rng(777 + type_id * 17 + (soa ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build 1 prototype expert (reused across n_exp pointers for benchmark; exact check on expert 0)
    std::vector<uint8_t> g_raw, g_soa, u_raw, u_soa, d_raw, d_soa;
    std::vector<float> g_f, u_f, d_f;
    if (type_id == 13) {
        make_q5k(n_ff, n_embd, rng, g_raw, g_soa, g_f);
        make_q5k(n_ff, n_embd, rng, u_raw, u_soa, u_f);
        make_q5k(n_embd, n_ff, rng, d_raw, d_soa, d_f);
    } else {
        make_q6k(n_ff, n_embd, rng, g_raw, g_soa, g_f);
        make_q6k(n_ff, n_embd, rng, u_raw, u_soa, u_f);
        make_q6k(n_embd, n_ff, rng, d_raw, d_soa, d_f);
    }
    const auto& gv = soa ? g_soa : g_raw;
    const auto& uv = soa ? u_soa : u_raw;
    const auto& dv = soa ? d_soa : d_raw;
    const size_t up_off = gv.size();
    const size_t down_off = up_off + uv.size();
    std::vector<uint8_t> blob(down_off + dv.size());
    std::memcpy(blob.data(), gv.data(), gv.size());
    std::memcpy(blob.data() + up_off, uv.data(), uv.size());
    std::memcpy(blob.data() + down_off, dv.data(), dv.size());

    const int n_ent = n_exp * tok_per_exp;
    const int n_tok = std::max(tok_per_exp, 64);
    std::vector<float> x_f((size_t)n_tok * n_embd);
    std::vector<uint8_t> x_q81((size_t)n_tok * (n_embd / 32) * 36u, 0u);
    for (int t = 0; t < n_tok; ++t) {
        for (int kb = 0; kb < n_embd / 32; ++kb) {
            float vals[32], am = 0;
            for (int j = 0; j < 32; ++j) { vals[j] = nd(rng); am = std::max(am, std::fabs(vals[j])); }
            const float d = am / 127.0f, inv = d > 0 ? (1.0f / d) : 0.0f;
            uint8_t* bp = x_q81.data() + ((size_t)t * (n_embd / 32) + kb) * 36u;
            std::memcpy(bp, &d, 4);
            for (int j = 0; j < 32; ++j) {
                int q = std::max(-127, std::min(127, (int)std::lrint(vals[j] * inv)));
                bp[4 + j] = (uint8_t)(int8_t)q;
                x_f[(size_t)t * n_embd + kb * 32 + j] = d * (float)q;
            }
        }
    }

    // Reference for first 16 entries of expert 0: Down(SiLU(Gate(x)) * Up(x))
    const int chk = std::min(tok_per_exp, 16);
    std::vector<float> ref_out((size_t)chk * n_embd, 0.0f);
    for (int e = 0; e < chk; ++e) {
        std::vector<float> h(n_ff);
        for (int r = 0; r < n_ff; ++r) {
            double sg = 0, su = 0;
            for (int k = 0; k < n_embd; ++k) {
                sg += (double)x_f[(size_t)e * n_embd + k] * g_f[(size_t)r * n_embd + k];
                su += (double)x_f[(size_t)e * n_embd + k] * u_f[(size_t)r * n_embd + k];
            }
            const float gf = (float)sg;
            h[r] = (gf / (1.0f + std::exp(-gf))) * (float)su;
        }
        for (int c = 0; c < n_embd; ++c) {
            double sd = 0;
            for (int k = 0; k < n_ff; ++k) sd += (double)h[k] * d_f[(size_t)c * n_ff + k];
            ref_out[(size_t)e * n_embd + c] = (float)sd;
        }
    }

    uint8_t *d_blob = nullptr, *d_xq81 = nullptr, *d_hq = nullptr;
    float *d_out = nullptr;
    unsigned long long *d_gptr = nullptr;
    int32_t *d_gstart = nullptr, *d_ng = nullptr, *d_toff = nullptr, *d_etok = nullptr, *d_edst = nullptr;
    ck(hipMalloc(&d_blob, blob.size()), "dblob");
    ck(hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice), "cp blob");
    ck(hipMalloc(&d_xq81, x_q81.size()), "dxq");
    ck(hipMemcpy(d_xq81, x_q81.data(), x_q81.size(), hipMemcpyHostToDevice), "cp xq");
    ck(hipMalloc(&d_hq, (size_t)n_ent * (n_ff / 32) * 36u), "dhq");
    ck(hipMalloc(&d_out, (size_t)n_ent * n_embd * 4), "dout");

    std::vector<unsigned long long> h_gptr(n_exp, (unsigned long long)(uintptr_t)d_blob);
    std::vector<int32_t> h_gstart(n_exp + 1), h_toff(n_exp + 1);
    std::vector<int32_t> h_etok(n_ent), h_edst(n_ent);
    int tiles = 0;
    for (int g = 0; g < n_exp; ++g) {
        h_gstart[g] = g * tok_per_exp;
        h_toff[g] = tiles;
        tiles += (tok_per_exp + 63) / 64;
        for (int j = 0; j < tok_per_exp; ++j) {
            h_etok[g * tok_per_exp + j] = j % n_tok;
            h_edst[g * tok_per_exp + j] = g * tok_per_exp + j;
        }
    }
    h_gstart[n_exp] = n_ent;
    h_toff[n_exp] = tiles;

    ck(hipMalloc(&d_gptr, h_gptr.size() * 8), "gptr");
    ck(hipMalloc(&d_gstart, h_gstart.size() * 4), "gs");
    ck(hipMalloc(&d_ng, 4), "ng");
    ck(hipMalloc(&d_toff, h_toff.size() * 4), "to");
    ck(hipMalloc(&d_etok, h_etok.size() * 4), "et");
    ck(hipMalloc(&d_edst, h_edst.size() * 4), "ed");
    ck(hipMemcpy(d_gptr, h_gptr.data(), h_gptr.size() * 8, hipMemcpyHostToDevice), "cp gp");
    ck(hipMemcpy(d_gstart, h_gstart.data(), h_gstart.size() * 4, hipMemcpyHostToDevice), "cp gs");
    ck(hipMemcpy(d_ng, &n_exp, 4, hipMemcpyHostToDevice), "cp ng");
    ck(hipMemcpy(d_toff, h_toff.data(), h_toff.size() * 4, hipMemcpyHostToDevice), "cp to");
    ck(hipMemcpy(d_etok, h_etok.data(), h_etok.size() * 4, hipMemcpyHostToDevice), "cp et");
    ck(hipMemcpy(d_edst, h_edst.data(), h_edst.size() * 4, hipMemcpyHostToDevice), "cp ed");

    const uint64_t soa_lo = soa ? (uint64_t)(uintptr_t)d_blob : 0ull;
    const uint64_t soa_hi = soa ? (soa_lo + blob.size()) : 0ull;
    setenv("STRATA_GFX906_MOE_PF_W4A4", "2", 1);

    bool ok = strata::kernels::gfx906_moe_w4a4::launch_gu_64x128(
        type_id, n_embd, n_ff, up_off, down_off, d_gptr, d_gstart, d_ng, d_toff, d_etok, n_exp,
        d_xq81, d_hq, tiles, soa_lo, soa_hi, false, nullptr);
    ok = ok && strata::kernels::gfx906_moe_w4a4::launch_down_64x128(
        type_id, n_embd, n_ff, up_off, down_off, d_gptr, d_gstart, d_ng, d_toff, d_edst, n_exp,
        d_hq, d_out, tiles, soa_lo, soa_hi, false, nullptr);
    ck(hipDeviceSynchronize(), "sync moe");
    if (!ok) { std::fprintf(stderr, "FAIL moe launch returned false\n"); return 1; }

    std::vector<float> got_out((size_t)chk * n_embd);
    ck(hipMemcpy(got_out.data(), d_out, got_out.size() * 4, hipMemcpyDeviceToHost), "cp out");
    const Metrics m = eval_metrics(ref_out, got_out);

    float ms_q = 0.0f, ms_rep = 0.0f, ms_g = 0.0f;
    if (bench_iters > 0) {
        hipEvent_t e0, e1, e2, e3;
        ck(hipEventCreate(&e0), "e0"); ck(hipEventCreate(&e1), "e1");
        ck(hipEventCreate(&e2), "e2"); ck(hipEventCreate(&e3), "e3");
        const int B = std::min(32, n_exp);
        const size_t w_b = ((size_t)B * 16u * 8u * kQ40SoaFullTileB + 255u) & ~size_t(255u);
        const size_t a_b = (size_t)tiles * 8u * sizeof(PfTile32);
        void* ws = strata::kernels::gfx906_moe_w4a4::workspace().ensure(w_b + a_b);
        uint8_t* w_batch = static_cast<uint8_t*>(ws);
        PfTile32* a_tiles = reinterpret_cast<PfTile32*>(w_batch + w_b);
        for (int it = 0; it < bench_iters; ++it) {
            // GU
            ck(hipEventRecord(e0), "r0");
            hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_quant_q81_to_fwht_q40_kernel<true>),
                               dim3(tiles, 8), dim3(256), 0, nullptr, d_gstart, d_ng, d_toff, d_etok, d_xq81, a_tiles, n_embd);
            ck(hipEventRecord(e1), "r1");
            for (int g0 = 0; g0 < n_exp; g0 += B) {
                const int cb = std::min(B, n_exp - g0);
                if (type_id == 13) hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_repack_q56k_to_fwht_q40_kernel<13, true, true>), dim3(8, 16, cb), dim3(256), 0, nullptr, d_gptr, d_ng, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
                else               hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_repack_q56k_to_fwht_q40_kernel<14, true, true>), dim3(8, 16, cb), dim3(256), 0, nullptr, d_gptr, d_ng, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
            }
            ck(hipEventRecord(e2), "r2");
            for (int g0 = 0; g0 < n_exp; g0 += B) {
                const int cb = std::min(B, n_exp - g0);
                hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_pf_w4a4_64x128_kernel<true>), dim3(tiles * 8), dim3(256), 0, nullptr, d_gstart, d_ng, d_toff, d_etok, a_tiles, w_batch, d_hq, nullptr, g0, g0 + cb, n_embd, n_ff);
            }
            ck(hipEventRecord(e3), "r3");
            ck(hipEventSynchronize(e3), "sync");
            float a, b, c;
            ck(hipEventElapsedTime(&a, e0, e1), "ea"); ck(hipEventElapsedTime(&b, e1, e2), "eb"); ck(hipEventElapsedTime(&c, e2, e3), "ec");
            ms_q += a; ms_rep += b; ms_g += c;
            // Down
            ck(hipEventRecord(e0), "r0");
            hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_quant_q81_to_fwht_q40_kernel<false>),
                               dim3(tiles, 2), dim3(256), 0, nullptr, d_gstart, d_ng, d_toff, d_edst, d_hq, a_tiles, n_ff);
            ck(hipEventRecord(e1), "r1");
            for (int g0 = 0; g0 < n_exp; g0 += B) {
                const int cb = std::min(B, n_exp - g0);
                if (type_id == 13) hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_repack_q56k_to_fwht_q40_kernel<13, false, true>), dim3(2, 32, cb), dim3(256), 0, nullptr, d_gptr, d_ng, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
                else               hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_repack_q56k_to_fwht_q40_kernel<14, false, true>), dim3(2, 32, cb), dim3(256), 0, nullptr, d_gptr, d_ng, w_batch, g0, n_embd, n_ff, up_off, down_off, soa_lo, soa_hi, 0);
            }
            ck(hipEventRecord(e2), "r2");
            for (int g0 = 0; g0 < n_exp; g0 += B) {
                const int cb = std::min(B, n_exp - g0);
                hipLaunchKernelGGL((strata::kernels::gfx906_moe_w4a4::gfx906_moe_pf_w4a4_64x128_kernel<false>), dim3(tiles * 16), dim3(256), 0, nullptr, d_gstart, d_ng, d_toff, d_edst, a_tiles, w_batch, nullptr, d_out, g0, g0 + cb, n_embd, n_ff);
            }
            ck(hipEventRecord(e3), "r3");
            ck(hipEventSynchronize(e3), "sync");
            ck(hipEventElapsedTime(&a, e0, e1), "ea"); ck(hipEventElapsedTime(&b, e1, e2), "eb"); ck(hipEventElapsedTime(&c, e2, e3), "ec");
            ms_q += a; ms_rep += b; ms_g += c;
        }
        ms_q /= bench_iters; ms_rep /= bench_iters; ms_g /= bench_iters;
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipEventDestroy(e2); (void)hipEventDestroy(e3);
    }
    const float ms = ms_q + ms_rep + ms_g;
    const double flops = 3.0 * 2.0 * n_ent * n_embd * n_ff;
    const double tops = bench_iters > 0 ? (flops / (ms * 1e9)) : 0.0;
    const double gtops = bench_iters > 0 ? (flops / (ms_g * 1e9)) : 0.0;
    const bool pass = (m.cos_sim > 0.970 && m.rel_rmse < 0.26);
    std::printf("%s MoE %s %s (%d exp x %d tok): cos=%.6f rel_rmse=%.4f | tot=%.3fms (%.1fT) [q=%.3f rep=%.3f gemm=%.3f (%.1fT)]\n",
                pass ? "PASS" : "FAIL", type_id == 13 ? "Q5_K" : "Q6_K", soa ? "SoA64" : "Raw  ",
                n_exp, tok_per_exp, m.cos_sim, m.rel_rmse, ms, tops, ms_q, ms_rep, ms_g, gtops);

    (void)hipFree(d_blob); (void)hipFree(d_xq81); (void)hipFree(d_hq); (void)hipFree(d_out);
    (void)hipFree(d_gptr); (void)hipFree(d_gstart); (void)hipFree(d_ng); (void)hipFree(d_toff); (void)hipFree(d_etok); (void)hipFree(d_edst);
    return pass ? 0 : 1;
}

int main() {
    int fails = 0;
    fails += test_dense(2048, 8192, 2048, false, 10);
    fails += test_dense(2048, 4096, 2048, false, 10);
    fails += test_dense(2048, 2048, 4096, false, 10);
    fails += test_dense(2048, 512,  2048, false, 10);
    fails += test_dense(2048, 512,  2048, true,  5);
    fails += test_moe(13, true,  256, 64, 5);
    fails += test_moe(13, false, 64,  64, 0);
    fails += test_moe(14, true,  256, 64, 5);
    fails += test_moe(14, false, 64,  64, 0);
    std::printf("TOTAL FAILURES: %d\n", fails);
    return fails;
}
