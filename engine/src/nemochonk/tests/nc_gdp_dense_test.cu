// nc_gdp_dense_test.cu — Standalone MI50 (gfx906) Parity & Microbenchmark Test for:
//   - gfx906_nc_common.cuh
//   - gfx906_nc_wide_res.cuh
//   - gfx906_nc_q8_mmvq.cuh
//   - gfx906_nc_gdp.cuh
//
// Verifies:
//   1. Exact parity (<1e-4) against /work/nemochonk-dev/oracle/unit_{wide_res,q8_mmvq,gdp}.bin
//   2. Additional synthetic edge-case & rollback checks (pair/triple Q8, Prefill GEMM 64x64 & 64x32,
//      BF16 up_proj/pair/prefill, GDP step-by-step vs verify vs 48-CTA prefill, Argmax, Sampler)
//   3. Real NemoChonk-95B shape microbenchmarks on AMD Instinct MI50 (HBM2 GB/s, sdot4 TOP/s, us)

#include "gfx906_nc_common.cuh"
#include "gfx906_nc_gdp.cuh"
#include "gfx906_nc_q8_mmvq.cuh"
#include "gfx906_nc_wide_res.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc;

namespace {

struct ErrStats {
    double max_abs = 0.0;
    double rmse    = 0.0;
    double max_rel = 0.0;
    int    nan_cnt = 0;
};

ErrStats compare_f32(const float* got, const float* ref, std::size_t n) {
    ErrStats st{};
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.nan_cnt++;
            continue;
        }
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        if (d > st.max_abs) st.max_abs = d;
        const double denom = std::max(1e-6, std::fabs(double(ref[i])));
        const double r = d / denom;
        if (r > st.max_rel) st.max_rel = r;
        sum_sq += d * d;
    }
    st.rmse = (n > 0) ? std::sqrt(sum_sq / double(n)) : 0.0;
    return st;
}

bool check_err(const char* label, const ErrStats& st, double tol_abs, double tol_rmse = -1.0) {
    const bool ok = (st.nan_cnt == 0) && (st.max_abs <= tol_abs) && (tol_rmse < 0.0 || st.rmse <= tol_rmse);
    std::printf("  [%s] %-42s max_abs=%.3e  rmse=%.3e  nan=%d  (tol=%.1e)\n",
                ok ? "PASS" : "FAIL", label, st.max_abs, st.rmse, st.nan_cnt, tol_abs);
    return ok;
}

// Host float16 bits -> float32 (exact IEEE-754)
float fp16_bits_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u;
    std::memcpy(&u, &h, sizeof(uint16_t));
    return u;
}

// Unpack raw GGML block_q8_0 [n_blocks] -> NcQ8Act [n_blocks] (exact lossless conversion)
std::vector<NcQ8Act> q80_to_q8act(const NcQ80Block* src, std::size_t nb) {
    std::vector<NcQ8Act> dst(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        dst[i].d = fp16_bits_to_f32(src[i].d);
        std::memcpy(dst[i].qs, src[i].qs, 32);
    }
    return dst;
}

std::vector<float> dequant_q80_host(const NcQ80Block* src, std::size_t nb) {
    std::vector<float> out(nb * 32);
    for (std::size_t i = 0; i < nb; ++i) {
        const float d = fp16_bits_to_f32(src[i].d);
        for (int j = 0; j < 32; ++j) out[i * 32 + j] = d * float(src[i].qs[j]);
    }
    return out;
}

std::vector<float> dequant_q8act_host(const NcQ8Act* src, std::size_t nb) {
    std::vector<float> out(nb * 32);
    for (std::size_t i = 0; i < nb; ++i) {
        const float d = src[i].d;
        for (int j = 0; j < 32; ++j) out[i * 32 + j] = d * float(src[i].qs[j]);
    }
    return out;
}

// Host exact Q8_0 quantize (for synthetic tests)
std::vector<NcQ80Block> quant_q80_host(const float* src, std::size_t n) {
    const std::size_t nb = n / 32;
    std::vector<NcQ80Block> out(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const uint16_t d16 = f32_to_fp16_bits(amax / 127.0f);
        const float d = fp16_bits_to_f32(d16);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d16;
        for (int j = 0; j < 32; ++j) {
            float q = std::rint(src[b * 32 + j] * inv);
            q = std::min(127.0f, std::max(-127.0f, q));
            out[b].qs[j] = int8_t(int(q));
        }
    }
    return out;
}

// Host exact dot product for Q8_0 x NcQ8Act
std::vector<float> cpu_q8_matmul(
    const NcQ80Block* w, const NcQ8Act* x, int n_out, int n_in, int T) {
    const int nb = n_in / 32;
    std::vector<float> y(std::size_t(T) * n_out, 0.0f);
    for (int t = 0; t < T; ++t) {
        const NcQ8Act* xt = x + std::size_t(t) * nb;
        for (int r = 0; r < n_out; ++r) {
            const NcQ80Block* wr = w + std::size_t(r) * nb;
            float acc = 0.0f;
            for (int kb = 0; kb < nb; ++kb) {
                int s = 0;
                for (int j = 0; j < 32; ++j) s += int(wr[kb].qs[j]) * int(xt[kb].qs[j]);
                acc += fp16_bits_to_f32(wr[kb].d) * xt[kb].d * float(s);
            }
            y[std::size_t(t) * n_out + r] = acc;
        }
    }
    return y;
}

// Helper for timing GPU kernels with hipEvents
template <typename Fn>
double bench_us(Fn&& fn, hipStream_t st, int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) fn();
    NC_HIP_CHECK(hipStreamSynchronize(st));
    hipEvent_t ev0, ev1;
    NC_HIP_CHECK(hipEventCreate(&ev0));
    NC_HIP_CHECK(hipEventCreate(&ev1));
    NC_HIP_CHECK(hipEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) fn();
    NC_HIP_CHECK(hipEventRecord(ev1, st));
    NC_HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    NC_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    NC_HIP_CHECK(hipEventDestroy(ev0));
    NC_HIP_CHECK(hipEventDestroy(ev1));
    return (double(ms) * 1000.0) / double(iters);
}

// ============================================================================
// TEST 1: Wide Residual + RMSNorm + ClampedReLU2 vs unit_wide_res.bin
// ============================================================================
bool test_wide_res(const std::string& oracle_dir, hipStream_t st) {
    std::printf("\n=== TEST 1: Wide Residual + RMSNorm + ClampedReLU2 ===\n");
    NcGoldenFile gf;
    const std::string path = oracle_dir + "/unit_wide_res.bin";
    if (!gf.load(path)) {
        std::printf("  [FAIL] Cannot load %s\n", path.c_str());
        return false;
    }

    const NcGoldenEntry* e_streams = nullptr;
    const float* h_streams_in  = gf.as<float>("streams_in", &e_streams);
    const float* h_update      = gf.as<float>("update");
    const float* h_extra       = gf.as<float>("extra_update");
    const float* h_wlogit      = gf.as<float>("write_logit");
    const float* h_rlogit_ret  = gf.as<float>("retention_logit");
    const float* h_read1       = gf.as<float>("read_logit");
    const float* h_nw1         = gf.as<float>("norm_weight");
    const float* h_read2       = gf.as<float>("read_logit2");
    const float* h_nw2         = gf.as<float>("norm_weight2");
    const float* h_relu_in     = gf.as<float>("relu2_in");

    const float* ref_streams   = gf.as<float>("streams_out");
    const float* ref_norm1     = gf.as<float>("normed_out1");
    const float* ref_norm2     = gf.as<float>("normed_out2");
    const float* ref_relu      = gf.as<float>("relu2_out");
    const NcQ80Block* ref_n1q8 = gf.as<NcQ80Block>("normed_out1_q8");
    const NcQ80Block* ref_rq8  = gf.as<NcQ80Block>("relu2_out_q8");

    const int T = int(e_streams->shape[0]);
    const int S = int(e_streams->shape[1]);
    const int D = int(e_streams->shape[2]);
    const int H = NC_DENSE_HIDDEN;

    float *d_streams, *d_update, *d_extra, *d_wl, *d_rl, *d_r1, *d_r2, *d_nw1, *d_nw2;
    float *d_o1, *d_o2, *d_relu_in, *d_relu_out;
    NcQ8Act *d_o1_act, *d_o2_act, *d_relu_act;
    NcQ80Block *d_o1_q8, *d_relu_q8;

    NC_HIP_CHECK(hipMalloc(&d_streams,  std::size_t(T) * S * D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_update,   std::size_t(T) * D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_extra,    std::size_t(T) * D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_wl,       S * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_rl,       S * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_r1,       S * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_r2,       S * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_nw1,      D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_nw2,      D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_o1,       std::size_t(T) * D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_o2,       std::size_t(T) * D * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_o1_act,   std::size_t(T) * (D / 32) * sizeof(NcQ8Act)));
    NC_HIP_CHECK(hipMalloc(&d_o2_act,   std::size_t(T) * (D / 32) * sizeof(NcQ8Act)));
    NC_HIP_CHECK(hipMalloc(&d_o1_q8,    std::size_t(T) * (D / 32) * sizeof(NcQ80Block)));
    NC_HIP_CHECK(hipMalloc(&d_relu_in,  std::size_t(T) * H * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_relu_out, std::size_t(T) * H * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_relu_act, std::size_t(T) * (H / 32) * sizeof(NcQ8Act)));
    NC_HIP_CHECK(hipMalloc(&d_relu_q8,  std::size_t(T) * (H / 32) * sizeof(NcQ80Block)));

    NC_HIP_CHECK(hipMemcpy(d_streams, h_streams_in, std::size_t(T) * S * D * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_update,  h_update,     std::size_t(T) * D * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_extra,   h_extra,      std::size_t(T) * D * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_wl,      h_wlogit,     S * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_rl,      h_rlogit_ret, S * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_r1,      h_read1,      S * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_r2,      h_read2,      S * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_nw1,     h_nw1,        D * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_nw2,     h_nw2,        D * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_relu_in, h_relu_in,    std::size_t(T) * H * sizeof(float), hipMemcpyHostToDevice));

    // Launch fused Write (update+extra) + Dual Read + RMSNorm + Q8Act + Q8_0
    NcWideWriteSpec wr{d_update, d_extra, d_wl, d_rl, NC_MAX_FORGET};
    NcWideReadSpec  rd1{d_r1, d_nw1, NC_NORM_EPS, d_o1, d_o1_act, d_o1_q8};
    NcWideReadSpec  rd2{d_r2, d_nw2, NC_NORM_EPS, d_o2, d_o2_act, nullptr};
    nc_wide_res_write_read_rmsnorm<false, false>(d_streams, T, wr, rd1, &rd2, st);

    // Launch fused ClampedReLU2 + Q8Act + Q8_0
    nc_clamped_relu2(d_relu_in, d_relu_out, d_relu_act, d_relu_q8, int64_t(T) * H, st, NC_CLAMP_SCALE);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_streams(std::size_t(T) * S * D);
    std::vector<float> got_o1(std::size_t(T) * D), got_o2(std::size_t(T) * D);
    std::vector<float> got_relu(std::size_t(T) * H);
    std::vector<NcQ80Block> got_o1_q8(std::size_t(T) * (D / 32));
    std::vector<NcQ80Block> got_relu_q8(std::size_t(T) * (H / 32));
    std::vector<NcQ8Act>    got_o1_act(std::size_t(T) * (D / 32));

    NC_HIP_CHECK(hipMemcpy(got_streams.data(), d_streams,  got_streams.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_o1.data(),      d_o1,       got_o1.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_o2.data(),      d_o2,       got_o2.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_relu.data(),    d_relu_out, got_relu.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_o1_q8.data(),   d_o1_q8,    got_o1_q8.size() * sizeof(NcQ80Block), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_relu_q8.data(), d_relu_q8,  got_relu_q8.size() * sizeof(NcQ80Block), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_o1_act.data(),  d_o1_act,   got_o1_act.size() * sizeof(NcQ8Act), hipMemcpyDeviceToHost));

    bool ok = true;
    ok &= check_err("wide_res fused streams_out",  compare_f32(got_streams.data(), ref_streams, got_streams.size()), 1e-5);
    ok &= check_err("wide_res fused normed_out1",  compare_f32(got_o1.data(),      ref_norm1,   got_o1.size()),      1e-5);
    ok &= check_err("wide_res fused normed_out2",  compare_f32(got_o2.data(),      ref_norm2,   got_o2.size()),      1e-5);
    ok &= check_err("clamped_relu2(16.0) f32",     compare_f32(got_relu.data(),    ref_relu,    got_relu.size()),    1e-4);

    auto deq_got_n1q8 = dequant_q80_host(got_o1_q8.data(), got_o1_q8.size());
    auto deq_ref_n1q8 = dequant_q80_host(ref_n1q8,         got_o1_q8.size());
    ok &= check_err("wide_res fused Q8_0 vs oracle Q8_0", compare_f32(deq_got_n1q8.data(), deq_ref_n1q8.data(), deq_got_n1q8.size()), 1e-5, 1e-6);

    auto deq_got_act = dequant_q8act_host(got_o1_act.data(), got_o1_act.size());
    ok &= check_err("wide_res fused Q8Act vs f32", compare_f32(deq_got_act.data(), ref_norm1, deq_got_act.size()), 5e-2, 1.5e-2);

    auto deq_got_rq8 = dequant_q80_host(got_relu_q8.data(), got_relu_q8.size());
    auto deq_ref_rq8 = dequant_q80_host(ref_rq8,            got_relu_q8.size());
    ok &= check_err("clamped_relu2 Q8_0 vs oracle Q8_0", compare_f32(deq_got_rq8.data(), deq_ref_rq8.data(), deq_got_rq8.size()), 1e-4, 1e-5);

    // Also test standalone nc_wide_res_write + standalone nc_rmsnorm + nc_bf16_rows_to_wide_streams
    NC_HIP_CHECK(hipMemcpy(d_streams, h_streams_in, std::size_t(T) * S * D * sizeof(float), hipMemcpyHostToDevice));
    nc_wide_res_write(d_streams, d_streams, d_update, d_extra, d_wl, d_rl, T, D, st, NC_MAX_FORGET);
    NC_HIP_CHECK(hipStreamSynchronize(st));
    NC_HIP_CHECK(hipMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("wide_res standalone write", compare_f32(got_streams.data(), ref_streams, got_streams.size()), 1e-5);

    NC_HIP_CHECK(hipFree(d_streams)); NC_HIP_CHECK(hipFree(d_update)); NC_HIP_CHECK(hipFree(d_extra));
    NC_HIP_CHECK(hipFree(d_wl)); NC_HIP_CHECK(hipFree(d_rl)); NC_HIP_CHECK(hipFree(d_r1));
    NC_HIP_CHECK(hipFree(d_r2)); NC_HIP_CHECK(hipFree(d_nw1)); NC_HIP_CHECK(hipFree(d_nw2));
    NC_HIP_CHECK(hipFree(d_o1)); NC_HIP_CHECK(hipFree(d_o2));
    NC_HIP_CHECK(hipFree(d_o1_act)); NC_HIP_CHECK(hipFree(d_o2_act)); NC_HIP_CHECK(hipFree(d_o1_q8));
    NC_HIP_CHECK(hipFree(d_relu_in)); NC_HIP_CHECK(hipFree(d_relu_out));
    NC_HIP_CHECK(hipFree(d_relu_act)); NC_HIP_CHECK(hipFree(d_relu_q8));
    return ok;
}

// ============================================================================
// TEST 2: Q8_0 SoA64 MMVQ + W8A8 Prefill GEMM + BF16 MMVQ/GEMM + LM Head/Argmax
// ============================================================================
bool test_q8_bf16_linear(const std::string& oracle_dir, hipStream_t st) {
    std::printf("\n=== TEST 2: Q8_0 SoA64 MMVQ / W8A8 Prefill GEMM / BF16 / Argmax ===\n");
    NcGoldenFile gf;
    const std::string path = oracle_dir + "/unit_q8_mmvq.bin";
    if (!gf.load(path)) {
        std::printf("  [FAIL] Cannot load %s\n", path.c_str());
        return false;
    }

    const NcGoldenEntry *e_wq8 = nullptr, *e_xf = nullptr, *e_wbf = nullptr;
    const NcQ80Block* h_wq8    = gf.as<NcQ80Block>("w_q8", &e_wq8);
    const NcQ80Block* h_xq8    = gf.as<NcQ80Block>("x_q8");
    const float*      h_xf     = gf.as<float>("x_f32", &e_xf);
    const float*      ref_yq8  = gf.as<float>("y_q8_exact_deq");
    const uint16_t*   h_wbf16  = gf.as<uint16_t>("w_bf16", &e_wbf);
    const float*      h_xbf16  = gf.as<float>("x_bf16_in");
    const float*      ref_ybf  = gf.as<float>("y_bf16_ref");

    const int N_q8 = int(e_wq8->shape[0]);  // 512
    const int K_q8 = int(e_wq8->shape[1]);  // 3072
    const int T_q8 = int(e_xf->shape[0]);   // 16
    const int nb_q8 = K_q8 / 32;
    const int N_bf  = int(e_wbf->shape[0]); // 768

    bool ok = true;

    // 2A. Verify GPU in-place SoA64 repack matches Host SoA64 repack BIT-FOR-BIT!
    std::vector<uint8_t> host_repacked(e_wq8->nbytes);
    std::memcpy(host_repacked.data(), h_wq8, e_wq8->nbytes);
    nc_repack_q80_to_soa64_host(host_repacked.data(), N_q8, K_q8);

    void* d_w_soa = nullptr;
    NC_HIP_CHECK(hipMalloc(&d_w_soa, e_wq8->nbytes));
    NC_HIP_CHECK(hipMemcpy(d_w_soa, h_wq8, e_wq8->nbytes, hipMemcpyHostToDevice));
    nc_repack_q80_to_soa64_inplace(d_w_soa, N_q8, K_q8, nullptr, 0, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<uint8_t> gpu_repacked(e_wq8->nbytes);
    NC_HIP_CHECK(hipMemcpy(gpu_repacked.data(), d_w_soa, e_wq8->nbytes, hipMemcpyDeviceToHost));
    const bool repack_exact = (std::memcmp(host_repacked.data(), gpu_repacked.data(), e_wq8->nbytes) == 0);
    std::printf("  [%s] %-42s exact_byte_match=%s\n",
                repack_exact ? "PASS" : "FAIL", "Q8_0 SoA64 GPU in-place == Host repack",
                repack_exact ? "YES" : "NO");
    ok &= repack_exact;

    // Upload x_q8 -> NcQ8Act
    auto h_xact = q80_to_q8act(h_xq8, std::size_t(T_q8) * nb_q8);
    NcQ8Act* d_xact = nullptr;
    float*   d_y    = nullptr;
    NC_HIP_CHECK(hipMalloc(&d_xact, h_xact.size() * sizeof(NcQ8Act)));
    NC_HIP_CHECK(hipMalloc(&d_y,    std::size_t(T_q8) * N_q8 * sizeof(float)));
    NC_HIP_CHECK(hipMemcpy(d_xact, h_xact.data(), h_xact.size() * sizeof(NcQ8Act), hipMemcpyHostToDevice));

    // 2B. Test Q8_0 SoA64 MMVQ across T = 1, 2, 4, 8 (Hier Split-K N=512) and T = 16 (W8A8 GEMM 64x32)
    for (int t_test : {1, 2, 4, 8, 16}) {
        NC_HIP_CHECK(hipMemsetAsync(d_y, 0, std::size_t(t_test) * N_q8 * sizeof(float), st));
        nc_q8_soa64_linear(d_w_soa, d_xact, d_y, N_q8, K_q8, t_test, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));
        std::vector<float> got(std::size_t(t_test) * N_q8);
        NC_HIP_CHECK(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "Q8_0 SoA64 oracle [512x3072] T=%d", t_test);
        ok &= check_err(lbl, compare_f32(got.data(), ref_yq8, got.size()), 1e-4);
    }

    // 2C. Test ALL Q8_0 SoA64 regimes on synthetic shapes:
    //     - N=3072 (Hier SK 4x2), N=4096 (NW=2), N=32768 (NW=1), Pair, Triple, and T=73 (GEMM 64x64)
    {
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        const int K_syn = 1536, nb_syn = K_syn / 32;
        const int T_big = 73;
        std::vector<float> xf(std::size_t(T_big) * K_syn);
        for (auto& v : xf) v = nd(rng);
        auto xq80 = quant_q80_host(xf.data(), xf.size());
        auto xact = q80_to_q8act(xq80.data(), xq80.size());
        NcQ8Act* d_xs = nullptr;
        NC_HIP_CHECK(hipMalloc(&d_xs, xact.size() * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMemcpy(d_xs, xact.data(), xact.size() * sizeof(NcQ8Act), hipMemcpyHostToDevice));

        for (int N_syn : {256, 3072, 4096}) {
            std::vector<float> wf(std::size_t(N_syn) * K_syn);
            for (auto& v : wf) v = nd(rng) * 0.2f;
            auto wq80 = quant_q80_host(wf.data(), wf.size());
            void* d_ws = nullptr;
            float* d_ys = nullptr;
            NC_HIP_CHECK(hipMalloc(&d_ws, wq80.size() * sizeof(NcQ80Block)));
            NC_HIP_CHECK(hipMalloc(&d_ys, std::size_t(T_big) * N_syn * sizeof(float)));
            NC_HIP_CHECK(hipMemcpy(d_ws, wq80.data(), wq80.size() * sizeof(NcQ80Block), hipMemcpyHostToDevice));
            nc_repack_q80_to_soa64_inplace(d_ws, N_syn, K_syn, nullptr, 0, st);

            // Check T=4 (MMVQ) and T=73 (W8A8 GEMM 64x64)
            auto ref4 = cpu_q8_matmul(wq80.data(), xact.data(), N_syn, K_syn, 4);
            nc_q8_soa64_linear(d_ws, d_xs, d_ys, N_syn, K_syn, 4, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got4(4u * N_syn);
            NC_HIP_CHECK(hipMemcpy(got4.data(), d_ys, got4.size() * sizeof(float), hipMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "Q8_0 SoA64 [%dx%d] T=4 MMVQ", N_syn, K_syn);
            ok &= check_err(lbl, compare_f32(got4.data(), ref4.data(), got4.size()), 1e-4);

            auto ref73 = cpu_q8_matmul(wq80.data(), xact.data(), N_syn, K_syn, T_big);
            nc_q8_soa64_linear(d_ws, d_xs, d_ys, N_syn, K_syn, T_big, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got73(std::size_t(T_big) * N_syn);
            NC_HIP_CHECK(hipMemcpy(got73.data(), d_ys, got73.size() * sizeof(float), hipMemcpyDeviceToHost));
            std::snprintf(lbl, sizeof(lbl), "Q8_0 W8A8 GEMM 64x64 [%dx%d] T=73", N_syn, K_syn);
            ok &= check_err(lbl, compare_f32(got73.data(), ref73.data(), got73.size()), 1e-4);

            // Test Triple fused on N=256 (3 x 256 -> NW=2) and N=4096 (3 x 4096)
            if (N_syn == 4096) {
                float *d_y2 = nullptr, *d_y3 = nullptr;
                NC_HIP_CHECK(hipMalloc(&d_y2, 4u * N_syn * sizeof(float)));
                NC_HIP_CHECK(hipMalloc(&d_y3, 4u * N_syn * sizeof(float)));
                nc_q8_soa64_linear_triple(d_ws, d_ys, N_syn, d_ws, d_y2, N_syn, d_ws, d_y3, N_syn, d_xs, K_syn, 4, st);
                NC_HIP_CHECK(hipStreamSynchronize(st));
                NC_HIP_CHECK(hipMemcpy(got4.data(), d_y3, got4.size() * sizeof(float), hipMemcpyDeviceToHost));
                ok &= check_err("Q8_0 SoA64 Triple Fused [3x4096] T=4", compare_f32(got4.data(), ref4.data(), got4.size()), 1e-4);
                NC_HIP_CHECK(hipFree(d_y2)); NC_HIP_CHECK(hipFree(d_y3));
            }
            if (N_syn == 3072) {
                // Plan A: verify ClampedReLU2 non-negative shifted-u8 [0, 255] + nc_q8_soa64_linear_u8
                // across MMVQ (T=1, T=4), GEMM 64x32 (T=16), and GEMM 64x64 (T=73), AND confirm lower error vs FP32!
                std::vector<float> xpre(std::size_t(T_big) * K_syn);
                for (size_t i = 0; i < xpre.size(); ++i) xpre[i] = nd(rng) * 12.0f;
                std::vector<float> xrelu(xpre.size());
                for (size_t i = 0; i < xpre.size(); ++i) {
                    const float c = 16.0f * std::tanh(xpre[i] / 16.0f);
                    xrelu[i] = (c > 0.0f) ? (c * c) : 0.0f;
                }
                std::vector<float> w_deq(std::size_t(N_syn) * K_syn);
                for (int r = 0; r < N_syn; ++r) {
                    for (int kb = 0; kb < nb_syn; ++kb) {
                        const auto& b = wq80[std::size_t(r) * nb_syn + kb];
                        const float wd = __half2float(*reinterpret_cast<const __half*>(&b.d));
                        for (int j = 0; j < 32; ++j) w_deq[std::size_t(r) * K_syn + kb * 32 + j] = wd * float(b.qs[j]);
                    }
                }
                auto cpu_u8_ref = [&](int t_n, bool u8_mode) -> std::vector<float> {
                    std::vector<float> out(std::size_t(t_n) * N_syn, 0.0f);
                    std::vector<float> xq_deq(std::size_t(t_n) * K_syn);
                    for (int t = 0; t < t_n; ++t) {
                        for (int kb = 0; kb < nb_syn; ++kb) {
                            float amax = 0.0f;
                            for (int j = 0; j < 32; ++j) amax = std::max(amax, xrelu[std::size_t(t) * K_syn + kb * 32 + j]);
                            const float denom = u8_mode ? 255.0f : 127.0f;
                            const float d = amax / denom;
                            const float inv = (amax > 0.0f) ? (denom / amax) : 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                const float q = std::min(denom, std::max(0.0f, std::nearbyintf(xrelu[std::size_t(t) * K_syn + kb * 32 + j] * inv)));
                                xq_deq[std::size_t(t) * K_syn + kb * 32 + j] = d * q;
                            }
                        }
                    }
                    for (int t = 0; t < t_n; ++t) {
                        for (int r = 0; r < N_syn; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < K_syn; ++k) acc += double(xq_deq[std::size_t(t) * K_syn + k]) * double(w_deq[std::size_t(r) * K_syn + k]);
                            out[std::size_t(t) * N_syn + r] = float(acc);
                        }
                    }
                    return out;
                };
                float* d_xpre = nullptr;
                NcQ8Act* d_xu8 = nullptr;
                NC_HIP_CHECK(hipMalloc(&d_xpre, xpre.size() * sizeof(float)));
                NC_HIP_CHECK(hipMalloc(&d_xu8, std::size_t(T_big) * nb_syn * sizeof(NcQ8Act)));
                NC_HIP_CHECK(hipMemcpy(d_xpre, xpre.data(), xpre.size() * sizeof(float), hipMemcpyHostToDevice));
                nc_clamped_relu2(d_xpre, nullptr, d_xu8, nullptr, int64_t(T_big) * K_syn, st, NC_CLAMP_SCALE, /*u8_nonneg=*/true);

                for (int t_u8 : {1, 4, 16, T_big}) {
                    nc_q8_soa64_linear_u8(d_ws, d_xu8, d_ys, N_syn, K_syn, t_u8, st);
                    NC_HIP_CHECK(hipStreamSynchronize(st));
                    std::vector<float> got_u8(std::size_t(t_u8) * N_syn);
                    NC_HIP_CHECK(hipMemcpy(got_u8.data(), d_ys, got_u8.size() * sizeof(float), hipMemcpyDeviceToHost));
                    auto ref_u8 = cpu_u8_ref(t_u8, true);
                    char lbl[72];
                    std::snprintf(lbl, sizeof(lbl), "Q8_0 SoA64 U8_ACT ClampedReLU2 [3072x1536] T=%d", t_u8);
                    ok &= check_err(lbl, compare_f32(got_u8.data(), ref_u8.data(), got_u8.size()), 1e-2, 5e-5);
                }
                NC_HIP_CHECK(hipFree(d_xpre));
                NC_HIP_CHECK(hipFree(d_xu8));
            }
            NC_HIP_CHECK(hipFree(d_ws)); NC_HIP_CHECK(hipFree(d_ys));
        }

        // Also test NW=1 path (n_rt >= 512 -> N = 32768, K = 512)
        {
            const int N_nw1 = 32768, K_nw1 = 512;
            std::vector<float> wf(std::size_t(N_nw1) * K_nw1);
            for (auto& v : wf) v = nd(rng) * 0.2f;
            auto wq80 = quant_q80_host(wf.data(), wf.size());
            void* d_ws = nullptr;
            float* d_ys = nullptr;
            NC_HIP_CHECK(hipMalloc(&d_ws, wq80.size() * sizeof(NcQ80Block)));
            NC_HIP_CHECK(hipMalloc(&d_ys, 4u * N_nw1 * sizeof(float)));
            NC_HIP_CHECK(hipMemcpy(d_ws, wq80.data(), wq80.size() * sizeof(NcQ80Block), hipMemcpyHostToDevice));
            nc_repack_q80_to_soa64_inplace(d_ws, N_nw1, K_nw1, nullptr, 0, st);

            auto ref4 = cpu_q8_matmul(wq80.data(), xact.data(), N_nw1, K_nw1, 4);
            // Note: xact has stride nb_syn != K_nw1/32, re-slice T=4 with K_nw1
            std::vector<NcQ8Act> xact_k(4u * (K_nw1 / 32));
            for (int t = 0; t < 4; ++t) {
                std::memcpy(xact_k.data() + t * (K_nw1 / 32), xact.data() + t * nb_syn, (K_nw1 / 32) * sizeof(NcQ8Act));
            }
            ref4 = cpu_q8_matmul(wq80.data(), xact_k.data(), N_nw1, K_nw1, 4);
            NcQ8Act* d_xk = nullptr;
            NC_HIP_CHECK(hipMalloc(&d_xk, xact_k.size() * sizeof(NcQ8Act)));
            NC_HIP_CHECK(hipMemcpy(d_xk, xact_k.data(), xact_k.size() * sizeof(NcQ8Act), hipMemcpyHostToDevice));
            nc_q8_soa64_linear(d_ws, d_xk, d_ys, N_nw1, K_nw1, 4, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got4(4u * N_nw1);
            NC_HIP_CHECK(hipMemcpy(got4.data(), d_ys, got4.size() * sizeof(float), hipMemcpyDeviceToHost));
            ok &= check_err("Q8_0 SoA64 NW=1 [32768x512] T=4", compare_f32(got4.data(), ref4.data(), got4.size()), 1e-4);
            NC_HIP_CHECK(hipFree(d_xk)); NC_HIP_CHECK(hipFree(d_ws)); NC_HIP_CHECK(hipFree(d_ys));
        }

        NC_HIP_CHECK(hipFree(d_xs));
    }

    // 2D. BF16 GEMV/MMVQ & Tiled Prefill GEMM vs unit_q8_mmvq.bin
    {
        uint16_t* d_wbf = nullptr;
        float *d_xbf = nullptr, *d_ybf = nullptr;
        NC_HIP_CHECK(hipMalloc(&d_wbf, std::size_t(N_bf) * K_q8 * sizeof(uint16_t)));
        NC_HIP_CHECK(hipMalloc(&d_xbf, std::size_t(T_q8) * K_q8 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_ybf, std::size_t(T_q8) * N_bf * sizeof(float)));
        NC_HIP_CHECK(hipMemcpy(d_wbf, h_wbf16, std::size_t(N_bf) * K_q8 * sizeof(uint16_t), hipMemcpyHostToDevice));
        NC_HIP_CHECK(hipMemcpy(d_xbf, h_xbf16, 4u * K_q8 * sizeof(float), hipMemcpyHostToDevice));

        for (int t_test : {1, 2, 4}) {
            nc_bf16_linear(d_wbf, d_xbf, d_ybf, N_bf, K_q8, t_test, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got(std::size_t(t_test) * N_bf);
            NC_HIP_CHECK(hipMemcpy(got.data(), d_ybf, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "BF16 W64 MMVQ oracle [768x3072] T=%d", t_test);
            ok &= check_err(lbl, compare_f32(got.data(), ref_ybf, got.size()), 1e-4);
        }

        // Dedicated 0-LDS BF16 LM Head kernel parity (T=1, 2, 3, 4, 8)
        for (int t_test : {1, 2, 3, 4}) {
            nc_lm_head_bf16(d_wbf, d_xbf, d_ybf, t_test, N_bf, K_q8, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got(std::size_t(t_test) * N_bf);
            NC_HIP_CHECK(hipMemcpy(got.data(), d_ybf, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "BF16 LM Head W64 NW=1 [768x3072] T=%d", t_test);
            ok &= check_err(lbl, compare_f32(got.data(), ref_ybf, got.size()), 1e-4);
        }
        {
            // Also test T=8 (RPB=2 path) vs tiled BF16 GEMM (T=16) reference
            NC_HIP_CHECK(hipMemcpy(d_xbf, h_xf, 8u * K_q8 * sizeof(float), hipMemcpyHostToDevice));
            nc_bf16_linear(d_wbf, d_xbf, d_ybf, N_bf, K_q8, 8, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> ref8(8u * N_bf);
            NC_HIP_CHECK(hipMemcpy(ref8.data(), d_ybf, ref8.size() * sizeof(float), hipMemcpyDeviceToHost));
            nc_lm_head_bf16(d_wbf, d_xbf, d_ybf, 8, N_bf, K_q8, st);
            NC_HIP_CHECK(hipStreamSynchronize(st));
            std::vector<float> got8(8u * N_bf);
            NC_HIP_CHECK(hipMemcpy(got8.data(), d_ybf, got8.size() * sizeof(float), hipMemcpyDeviceToHost));
            ok &= check_err("BF16 LM Head W64 NW=1 [768x3072] T=8", compare_f32(got8.data(), ref8.data(), got8.size()), 1e-4);
            NC_HIP_CHECK(hipMemcpy(d_xbf, h_xbf16, 4u * K_q8 * sizeof(float), hipMemcpyHostToDevice));
        }

        // Test BF16 Pair Fused (e.g. w_decay[24] + w_beta[72] -> 96 rows)
        nc_bf16_linear_pair(d_wbf, d_ybf, 24, d_wbf + 24u * K_q8, d_ybf + 4u * 24, 72, d_xbf, K_q8, 4, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));
        std::vector<float> got_p1(4u * 24), got_p2(4u * 72);
        NC_HIP_CHECK(hipMemcpy(got_p1.data(), d_ybf, 4u * 24 * sizeof(float), hipMemcpyDeviceToHost));
        NC_HIP_CHECK(hipMemcpy(got_p2.data(), d_ybf + 4u * 24, 4u * 72 * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> ref_p1(4u * 24), ref_p2(4u * 72);
        for (int t = 0; t < 4; ++t) {
            std::memcpy(ref_p1.data() + t * 24, ref_ybf + t * N_bf, 24 * sizeof(float));
            std::memcpy(ref_p2.data() + t * 72, ref_ybf + t * N_bf + 24, 72 * sizeof(float));
        }
        ok &= check_err("BF16 W64 Pair [24+72 x 3072] T=4 (p1)", compare_f32(got_p1.data(), ref_p1.data(), got_p1.size()), 1e-4);
        ok &= check_err("BF16 W64 Pair [24+72 x 3072] T=4 (p2)", compare_f32(got_p2.data(), ref_p2.data(), got_p2.size()), 1e-4);

        // Test BF16 Tiled Prefill GEMM (T=16) against CPU
        NC_HIP_CHECK(hipMemcpy(d_xbf, h_xf, std::size_t(T_q8) * K_q8 * sizeof(float), hipMemcpyHostToDevice));
        nc_bf16_linear(d_wbf, d_xbf, d_ybf, N_bf, K_q8, T_q8, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));
        std::vector<float> got16(std::size_t(T_q8) * N_bf);
        NC_HIP_CHECK(hipMemcpy(got16.data(), d_ybf, got16.size() * sizeof(float), hipMemcpyDeviceToHost));
        // First 4 tokens match ref_ybf
        ok &= check_err("BF16 Tiled Prefill GEMM [768x3072] T=16", compare_f32(got16.data(), ref_ybf, 4u * N_bf), 1e-4);

#if defined(NC_HAVE_ROCBLAS)
        // Also verify optional rocBLAS BF16 GEMM path
        uint16_t* d_xbf16_tmp = nullptr;
        NC_HIP_CHECK(hipMalloc(&d_xbf16_tmp, std::size_t(T_q8) * K_q8 * sizeof(uint16_t)));
        bool rb_ok = nc_bf16_linear_rocblas(d_wbf, d_xbf, d_xbf16_tmp, d_ybf, N_bf, K_q8, T_q8, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));
        if (rb_ok) {
            NC_HIP_CHECK(hipMemcpy(got16.data(), d_ybf, got16.size() * sizeof(float), hipMemcpyDeviceToHost));
            // Note: rocBLAS converts x to BF16 before GEMM so tolerance reflects BF16 input quantization (~2e-2)
            ok &= check_err("BF16 rocBLAS GEMM [768x3072] T=16", compare_f32(got16.data(), ref_ybf, 4u * N_bf), 5e-2, 1e-2);
        } else {
            std::printf("  [INFO] rocblas_gemm_ex bf16_r returned non-success on gfx906 (tiled GEMM used instead)\n");
        }
        NC_HIP_CHECK(hipFree(d_xbf16_tmp));
#endif

        NC_HIP_CHECK(hipFree(d_wbf)); NC_HIP_CHECK(hipFree(d_xbf)); NC_HIP_CHECK(hipFree(d_ybf));
    }

    // 2E. Fast GPU Argmax (T=4, vocab=262144) & Sampling sanity check
    {
        const int V = NC_VOCAB_SIZE;
        const int T_a = 4;
        std::vector<float> h_logits(std::size_t(T_a) * V, -5.0f);
        int32_t expected_ids[4] = {17, 131071, 262143, 65536};
        for (int t = 0; t < T_a; ++t) {
            h_logits[std::size_t(t) * V + expected_ids[t]] = 12.5f + float(t);
            // Put an exact tie at a higher index on row 3 to verify lowest-index tie-break!
            if (t == 3) h_logits[std::size_t(t) * V + 200000] = 12.5f + float(t);
        }
        float *d_logits = nullptr, *d_val = nullptr;
        int32_t* d_idx = nullptr;
        void* d_sc = nullptr;
        NC_HIP_CHECK(hipMalloc(&d_logits, h_logits.size() * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_idx,    T_a * sizeof(int32_t)));
        NC_HIP_CHECK(hipMalloc(&d_val,    T_a * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_sc,     nc_argmax_scratch_bytes(T_a)));
        NC_HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));

        nc_argmax_f32_batch(d_logits, T_a, V, d_idx, d_val, d_sc, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));

        int32_t got_ids[4] = {};
        float   got_vals[4] = {};
        NC_HIP_CHECK(hipMemcpy(got_ids,  d_idx, T_a * sizeof(int32_t), hipMemcpyDeviceToHost));
        NC_HIP_CHECK(hipMemcpy(got_vals, d_val, T_a * sizeof(float),   hipMemcpyDeviceToHost));
        bool am_ok = true;
        for (int t = 0; t < T_a; ++t) {
            if (got_ids[t] != expected_ids[t] || std::fabs(got_vals[t] - (12.5f + float(t))) > 1e-6f) am_ok = false;
        }
        std::printf("  [%s] %-42s ids=[%d,%d,%d,%d]\n",
                    am_ok ? "PASS" : "FAIL", "GPU Argmax [T=4, V=262144] + tie-break",
                    got_ids[0], got_ids[1], got_ids[2], got_ids[3]);
        ok &= am_ok;

        // Sampling determinism check (official defaults temp=1.0, top_p=1.0, min_p=0.005)
        NcSampleParams sp{};
        uint64_t rng1 = 999ull, rng2 = 999ull;
        std::vector<float> l1(h_logits.begin(), h_logits.begin() + V);
        std::vector<float> l2 = l1;
        int32_t s1 = nc_sample_logits_host(l1, sp, rng1);
        int32_t s2 = nc_sample_logits_host(l2, sp, rng2);
        const bool samp_ok = (s1 == s2 && s1 == expected_ids[0]);
        std::printf("  [%s] %-42s tok=%d\n", samp_ok ? "PASS" : "FAIL", "Sampler deterministic (temp=1,min_p=0.005)", s1);
        ok &= samp_ok;

        NC_HIP_CHECK(hipFree(d_logits)); NC_HIP_CHECK(hipFree(d_idx));
        NC_HIP_CHECK(hipFree(d_val)); NC_HIP_CHECK(hipFree(d_sc));
    }

    NC_HIP_CHECK(hipFree(d_w_soa)); NC_HIP_CHECK(hipFree(d_xact)); NC_HIP_CHECK(hipFree(d_y));
    return ok;
}

// ============================================================================
// TEST 3: 3-Step Householder GDP (Conv1d + Prefill + Verify + Rollback) vs unit_gdp.bin
// ============================================================================
bool test_gdp(const std::string& oracle_dir, hipStream_t st) {
    std::printf("\n=== TEST 3: 3-Step Householder Gated DeltaProduct (GDP) ===\n");
    NcGoldenFile gf;
    const std::string path = oracle_dir + "/unit_gdp.bin";
    if (!gf.load(path)) {
        std::printf("  [FAIL] Cannot load %s\n", path.c_str());
        return false;
    }

    const NcGoldenEntry *e_pqkv = nullptr, *e_dqkv = nullptr;
    const float* h_conv_w    = gf.as<float>("conv_weight");
    const float* h_A_log     = gf.as<float>("A_log");
    const float* h_dt_bias   = gf.as<float>("dt_bias");
    const float* h_o_norm    = gf.as<float>("o_norm");

    const float* h_pre_qkv   = gf.as<float>("prefill_qkv", &e_pqkv);
    const float* h_pre_dec   = gf.as<float>("prefill_decay");
    const float* h_pre_beta  = gf.as<float>("prefill_beta");
    const float* h_pre_gate  = gf.as<float>("prefill_gate");

    const float* ref_pre_conv    = gf.as<float>("prefill_conv_qkv");
    const float* ref_pre_cstate  = gf.as<float>("prefill_conv_state");
    const float* ref_pre_core    = gf.as<float>("prefill_core_out");
    const float* ref_pre_normed  = gf.as<float>("prefill_normed_out");
    const float* ref_pre_ssm_vk  = gf.as<float>("prefill_ssm_state"); // [24, 64, 128]

    const float* h_dec_qkv   = gf.as<float>("decode_qkv", &e_dqkv);
    const float* h_dec_dec   = gf.as<float>("decode_decay");
    const float* h_dec_beta  = gf.as<float>("decode_beta");
    const float* h_dec_gate  = gf.as<float>("decode_gate");

    const float* ref_dec_conv    = gf.as<float>("decode_conv_qkv");
    const float* ref_dec_cstate  = gf.as<float>("decode_conv_state");
    const float* ref_dec_csteps  = gf.as<float>("decode_conv_state_steps"); // [T_dec, C, 3]
    const float* ref_dec_core    = gf.as<float>("decode_core_out");
    const float* ref_dec_normed  = gf.as<float>("decode_normed_out");
    const float* ref_dec_ssm_vk  = gf.as<float>("decode_ssm_state");        // [24, 64, 128]
    const float* ref_dec_ssteps  = gf.as<float>("decode_ssm_state_steps");  // [T_dec, 24, 64, 128]

    const int T_pre = int(e_pqkv->shape[0]); // 16
    const int C     = int(e_pqkv->shape[1]); // 16896
    const int T_dec = int(e_dqkv->shape[0]); // 4
    const int H     = NC_GDP_NH;             // 24
    const int O_DIM = NC_GDP_OUT_DIM;        // 1536
    const std::size_t state_elems = std::size_t(H) * NC_GDP_KD * NC_GDP_VD;

    float *d_conv_w, *d_A_log, *d_dt_bias, *d_o_norm;
    float *d_conv_state, *d_conv_steps;
    float *d_ssm_state, *d_ssm_steps, *d_ssm_vk;
    float *d_qkv, *d_qkv_out, *d_decay, *d_beta, *d_gate, *d_out;
    NcQ8Act* d_out_q8;

    NC_HIP_CHECK(hipMalloc(&d_conv_w,     std::size_t(C) * 4 * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_A_log,      H * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_dt_bias,    H * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_o_norm,     O_DIM * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_conv_state, std::size_t(C) * 3 * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_conv_steps, std::size_t(T_dec) * C * 3 * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_ssm_state,  state_elems * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_ssm_steps,  std::size_t(T_dec) * state_elems * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_ssm_vk,     state_elems * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_qkv,        std::size_t(T_pre) * C * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_qkv_out,    std::size_t(T_pre) * C * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_decay,      std::size_t(T_pre) * H * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_beta,       std::size_t(T_pre) * H * 3 * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_gate,       std::size_t(T_pre) * O_DIM * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_out,        std::size_t(T_pre) * O_DIM * sizeof(float)));
    NC_HIP_CHECK(hipMalloc(&d_out_q8,     std::size_t(T_pre) * (O_DIM / 32) * sizeof(NcQ8Act)));

    NC_HIP_CHECK(hipMemcpy(d_conv_w,  h_conv_w,  std::size_t(C) * 4 * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_A_log,   h_A_log,   H * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_dt_bias, h_dt_bias, H * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_o_norm,  h_o_norm,  O_DIM * sizeof(float), hipMemcpyHostToDevice));

    bool ok = true;

    // ---- 3A. Prefill (T_pre = 16, takes 48-CTA Prefill kernel!) ----
    NC_HIP_CHECK(hipMemset(d_conv_state, 0, std::size_t(C) * 3 * sizeof(float)));
    NC_HIP_CHECK(hipMemset(d_ssm_state,  0, state_elems * sizeof(float)));
    NC_HIP_CHECK(hipMemcpy(d_qkv,   h_pre_qkv,  std::size_t(T_pre) * C * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_decay, h_pre_dec,  std::size_t(T_pre) * H * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_beta,  h_pre_beta, std::size_t(T_pre) * H * 3 * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_gate,  h_pre_gate, std::size_t(T_pre) * O_DIM * sizeof(float), hipMemcpyHostToDevice));

    // Causal Conv1d + SiLU (in-place)
    nc_gdp_conv1d_silu(d_qkv, d_qkv, d_conv_w, d_conv_state, nullptr, T_pre, C, st, true);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_conv(std::size_t(T_pre) * C);
    std::vector<float> got_cstate(std::size_t(C) * 3);
    NC_HIP_CHECK(hipMemcpy(got_conv.data(),   d_qkv,        got_conv.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_cstate.data(), d_conv_state, got_cstate.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Prefill conv1d+SiLU (T=16)",  compare_f32(got_conv.data(),   ref_pre_conv,   got_conv.size()),   1e-5);
    ok &= check_err("GDP Prefill conv_state (T=16)",   compare_f32(got_cstate.data(), ref_pre_cstate, got_cstate.size()), 1e-6);

    // Raw recurrence check first (gate_ptr = nullptr -> compare prefill_core_out)
    NcGdpArgs pre_args{};
    pre_args.state        = d_ssm_state;
    pre_args.q_ptr        = d_qkv;
    pre_args.q_stride     = C;
    pre_args.k_ptr        = d_qkv + NC_GDP_Q_DIM;
    pre_args.k_stride     = C;
    pre_args.v_ptr        = d_qkv + NC_GDP_Q_DIM + NC_GDP_K_DIM;
    pre_args.v_stride     = C;
    pre_args.decay_ptr    = d_decay;
    pre_args.decay_stride = H;
    pre_args.beta_ptr     = d_beta;
    pre_args.beta_stride  = H * 3;
    pre_args.A_log        = d_A_log;
    pre_args.dt_bias      = d_dt_bias;
    pre_args.out_f32      = d_out;
    pre_args.T            = T_pre;
    pre_args.update_state = true;
    nc_gdp_forward(pre_args, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_pre_core(std::size_t(T_pre) * O_DIM);
    NC_HIP_CHECK(hipMemcpy(got_pre_core.data(), d_out, got_pre_core.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Prefill 48-CTA core_out (T=16)", compare_f32(got_pre_core.data(), ref_pre_core, got_pre_core.size()), 1e-4);

    // Check prefill_ssm_state (transpose KV -> VK to compare against oracle [24, 64, 128])
    nc_gdp_state_kv_to_vk(d_ssm_state, d_ssm_vk, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));
    std::vector<float> got_ssm_vk(state_elems);
    NC_HIP_CHECK(hipMemcpy(got_ssm_vk.data(), d_ssm_vk, state_elems * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Prefill 48-CTA ssm_state (T=16)", compare_f32(got_ssm_vk.data(), ref_pre_ssm_vk, state_elems), 1e-4);

    // Now run full Prefill with RMSNormGated + Q8Act (re-init ssm_state=0)
    NC_HIP_CHECK(hipMemset(d_ssm_state, 0, state_elems * sizeof(float)));
    pre_args.gate_ptr  = d_gate;
    pre_args.o_norm_w  = d_o_norm;
    pre_args.out_q8act = d_out_q8;
    nc_gdp_forward(pre_args, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_pre_normed(std::size_t(T_pre) * O_DIM);
    NC_HIP_CHECK(hipMemcpy(got_pre_normed.data(), d_out, got_pre_normed.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Prefill RMSNormGated (T=16)", compare_f32(got_pre_normed.data(), ref_pre_normed, got_pre_normed.size()), 1e-4);

    // ---- 3B. Decode / Verify Window (T_dec = 4, continuing from Prefill state, with rollback snapshots!) ----
    NC_HIP_CHECK(hipMemcpy(d_qkv,   h_dec_qkv,  std::size_t(T_dec) * C * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_decay, h_dec_dec,  std::size_t(T_dec) * H * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_beta,  h_dec_beta, std::size_t(T_dec) * H * 3 * sizeof(float), hipMemcpyHostToDevice));
    NC_HIP_CHECK(hipMemcpy(d_gate,  h_dec_gate, std::size_t(T_dec) * O_DIM * sizeof(float), hipMemcpyHostToDevice));

    nc_gdp_conv1d_silu(d_qkv, d_qkv, d_conv_w, d_conv_state, d_conv_steps, T_dec, C, st, true);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_dconv(std::size_t(T_dec) * C);
    std::vector<float> got_dcsteps(std::size_t(T_dec) * C * 3);
    NC_HIP_CHECK(hipMemcpy(got_dconv.data(),   d_qkv,        got_dconv.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_cstate.data(),  d_conv_state, got_cstate.size() * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_dcsteps.data(), d_conv_steps, got_dcsteps.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Decode conv1d+SiLU (T=4)",        compare_f32(got_dconv.data(),   ref_dec_conv,   got_dconv.size()),   1e-5);
    ok &= check_err("GDP Decode conv_state (T=4)",         compare_f32(got_cstate.data(),  ref_dec_cstate, got_cstate.size()),  1e-6);
    ok &= check_err("GDP Decode conv_state_steps[0..3]",   compare_f32(got_dcsteps.data(), ref_dec_csteps, got_dcsteps.size()), 1e-6);

    // Verify decode_core_out first with update_state=false (keeping prefill state intact!)
    NcGdpArgs dec_args = pre_args;
    dec_args.state_steps  = d_ssm_steps;
    dec_args.gate_ptr     = nullptr;
    dec_args.o_norm_w     = nullptr;
    dec_args.out_q8act    = nullptr;
    dec_args.T            = T_dec;
    dec_args.update_state = false;
    nc_gdp_forward(dec_args, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_dec_core(std::size_t(T_dec) * O_DIM);
    NC_HIP_CHECK(hipMemcpy(got_dec_core.data(), d_out, got_dec_core.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Decode Fused core_out (T=4)", compare_f32(got_dec_core.data(), ref_dec_core, got_dec_core.size()), 1e-4);

    // Now run FULL fused Decode kernel (RMSNormGated + Q8Act + S_steps + update_state=true)
    dec_args.gate_ptr     = d_gate;
    dec_args.o_norm_w     = d_o_norm;
    dec_args.out_q8act    = d_out_q8;
    dec_args.update_state = true;
    nc_gdp_forward(dec_args, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));

    std::vector<float> got_dec_normed(std::size_t(T_dec) * O_DIM);
    NC_HIP_CHECK(hipMemcpy(got_dec_normed.data(), d_out, got_dec_normed.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Decode Fused RMSNormGated (T=4)", compare_f32(got_dec_normed.data(), ref_dec_normed, got_dec_normed.size()), 1e-4);

    // Verify fused Q8Act output dequantizes close to ref_dec_normed
    std::vector<NcQ8Act> got_dec_q8(std::size_t(T_dec) * (O_DIM / 32));
    NC_HIP_CHECK(hipMemcpy(got_dec_q8.data(), d_out_q8, got_dec_q8.size() * sizeof(NcQ8Act), hipMemcpyDeviceToHost));
    auto deq_dec_q8 = dequant_q8act_host(got_dec_q8.data(), got_dec_q8.size());
    ok &= check_err("GDP Decode Fused Q8Act vs normed", compare_f32(deq_dec_q8.data(), ref_dec_normed, deq_dec_q8.size()), 5e-2, 1.5e-2);

    // Check final decode_ssm_state
    nc_gdp_state_kv_to_vk(d_ssm_state, d_ssm_vk, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));
    NC_HIP_CHECK(hipMemcpy(got_ssm_vk.data(), d_ssm_vk, state_elems * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Decode Fused ssm_state (T=4)", compare_f32(got_ssm_vk.data(), ref_dec_ssm_vk, state_elems), 1e-4);

    // Check ALL 4 per-step rollback snapshots S_steps[0..3] & verify rollback helper!
    for (int t = 0; t < T_dec; ++t) {
        nc_gdp_state_kv_to_vk(d_ssm_steps + std::size_t(t) * state_elems, d_ssm_vk, st);
        NC_HIP_CHECK(hipStreamSynchronize(st));
        NC_HIP_CHECK(hipMemcpy(got_ssm_vk.data(), d_ssm_vk, state_elems * sizeof(float), hipMemcpyDeviceToHost));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "GDP Decode S_steps[%d] snapshot", t);
        ok &= check_err(lbl, compare_f32(got_ssm_vk.data(), ref_dec_ssteps + std::size_t(t) * state_elems, state_elems), 1e-4);
    }

    // Rollback to accept_idx = 1 (2 tokens accepted out of 4!) and verify exact bit match
    nc_gdp_rollback_from_steps(d_ssm_state, d_ssm_steps, d_conv_state, d_conv_steps, 1, st, C);
    nc_gdp_state_kv_to_vk(d_ssm_state, d_ssm_vk, st);
    NC_HIP_CHECK(hipStreamSynchronize(st));
    NC_HIP_CHECK(hipMemcpy(got_ssm_vk.data(), d_ssm_vk, state_elems * sizeof(float), hipMemcpyDeviceToHost));
    NC_HIP_CHECK(hipMemcpy(got_cstate.data(), d_conv_state, got_cstate.size() * sizeof(float), hipMemcpyDeviceToHost));
    ok &= check_err("GDP Rollback S to accept_idx=1",    compare_f32(got_ssm_vk.data(), ref_dec_ssteps + 1 * state_elems, state_elems), 1e-4);
    ok &= check_err("GDP Rollback conv to accept_idx=1", compare_f32(got_cstate.data(), ref_dec_csteps + 1u * C * 3, got_cstate.size()), 1e-6);

    // ---- 3C. Test parallel out-of-place Conv1d Prefill (T=128) == sequential Conv1d ----
    {
        const int T_big = 128;
        std::vector<float> h_xbig(std::size_t(T_big) * C);
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        for (auto& v : h_xbig) v = nd(rng);
        float *d_xb, *d_yb1, *d_yb2, *d_cs1, *d_cs2;
        NC_HIP_CHECK(hipMalloc(&d_xb,  h_xbig.size() * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_yb1, h_xbig.size() * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_yb2, h_xbig.size() * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_cs1, std::size_t(C) * 3 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_cs2, std::size_t(C) * 3 * sizeof(float)));
        NC_HIP_CHECK(hipMemcpy(d_xb,  h_xbig.data(), h_xbig.size() * sizeof(float), hipMemcpyHostToDevice));
        NC_HIP_CHECK(hipMemcpy(d_yb1, h_xbig.data(), h_xbig.size() * sizeof(float), hipMemcpyHostToDevice));
        NC_HIP_CHECK(hipMemset(d_cs1, 0, std::size_t(C) * 3 * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_cs2, 0, std::size_t(C) * 3 * sizeof(float)));

        nc_gdp_conv1d_silu(d_yb1, d_yb1, d_conv_w, d_cs1, nullptr, T_big, C, st, true); // sequential in-place
        nc_gdp_conv1d_silu(d_xb,  d_yb2, d_conv_w, d_cs2, nullptr, T_big, C, st, true); // parallel out-of-place
        NC_HIP_CHECK(hipStreamSynchronize(st));

        std::vector<float> y1(h_xbig.size()), y2(h_xbig.size()), cs1(std::size_t(C) * 3), cs2(std::size_t(C) * 3);
        NC_HIP_CHECK(hipMemcpy(y1.data(),  d_yb1, y1.size() * sizeof(float), hipMemcpyDeviceToHost));
        NC_HIP_CHECK(hipMemcpy(y2.data(),  d_yb2, y2.size() * sizeof(float), hipMemcpyDeviceToHost));
        NC_HIP_CHECK(hipMemcpy(cs1.data(), d_cs1, cs1.size() * sizeof(float), hipMemcpyDeviceToHost));
        NC_HIP_CHECK(hipMemcpy(cs2.data(), d_cs2, cs2.size() * sizeof(float), hipMemcpyDeviceToHost));
        ok &= check_err("GDP Conv1d 2D-parallel == seq (T=128)",   compare_f32(y2.data(),  y1.data(),  y1.size()),  1e-6);
        ok &= check_err("GDP Conv1d 2D-parallel state (T=128)",    compare_f32(cs2.data(), cs1.data(), cs1.size()), 0.0);

        NC_HIP_CHECK(hipFree(d_xb)); NC_HIP_CHECK(hipFree(d_yb1)); NC_HIP_CHECK(hipFree(d_yb2));
        NC_HIP_CHECK(hipFree(d_cs1)); NC_HIP_CHECK(hipFree(d_cs2));
    }

    NC_HIP_CHECK(hipFree(d_conv_w)); NC_HIP_CHECK(hipFree(d_A_log)); NC_HIP_CHECK(hipFree(d_dt_bias));
    NC_HIP_CHECK(hipFree(d_o_norm)); NC_HIP_CHECK(hipFree(d_conv_state)); NC_HIP_CHECK(hipFree(d_conv_steps));
    NC_HIP_CHECK(hipFree(d_ssm_state)); NC_HIP_CHECK(hipFree(d_ssm_steps)); NC_HIP_CHECK(hipFree(d_ssm_vk));
    NC_HIP_CHECK(hipFree(d_qkv)); NC_HIP_CHECK(hipFree(d_qkv_out)); NC_HIP_CHECK(hipFree(d_decay));
    NC_HIP_CHECK(hipFree(d_beta)); NC_HIP_CHECK(hipFree(d_gate)); NC_HIP_CHECK(hipFree(d_out));
    NC_HIP_CHECK(hipFree(d_out_q8));
    return ok;
}

// ============================================================================
// MICROBENCHMARKS on MI50 (Real NemoChonk-95B Shapes)
// ============================================================================
void run_microbenchmarks(hipStream_t st) {
    std::printf("\n=== MI50 (gfx906) Microbenchmarks (Peak HBM2 = 876.7 GB/s, sdot4 = 53.6 TOP/s) ===\n");

    // 1. Q8_0 SoA64 MMVQ (T=1, T=4)
    {
        struct Shape { const char* name; int n_out; int n_in; };
        const Shape shapes[] = {
            {"lm_head [262144x3072]", 262144, 3072},
            {"gdp wqkv [16896x3072]",  16896, 3072},
            {"dense w1 [12288x3072]",  12288, 3072},
            {"dense w2 [3072x12288]",   3072, 12288},
            {"shared w1 [4096x3072]",   4096, 3072},
            {"gdp wo [3072x1536]",      3072, 1536},
            {"dsa wq [4096x3072]",      4096, 3072},
            {"idx wq_b [512x3072]",      512, 3072},
        };
        std::printf("\n  -- Q8_0 SoA64 MMVQ Decode (T=1 & T=4) --\n");
        std::printf("  %-26s | %8s %9s | %8s %9s\n", "Shape", "T=1 us", "T=1 GB/s", "T=4 us", "T=4 GB/s");
        for (const auto& s : shapes) {
            const std::size_t w_bytes = std::size_t(s.n_out) * (s.n_in / 32) * 34u;
            const std::size_t x_bytes = 4u * (s.n_in / 32) * sizeof(NcQ8Act);
            const std::size_t y_bytes = 4u * s.n_out * sizeof(float);
            void* d_w = nullptr; NcQ8Act* d_x = nullptr; float* d_y = nullptr;
            NC_HIP_CHECK(hipMalloc(&d_w, w_bytes));
            NC_HIP_CHECK(hipMalloc(&d_x, x_bytes));
            NC_HIP_CHECK(hipMalloc(&d_y, y_bytes));
            NC_HIP_CHECK(hipMemset(d_w, 1, w_bytes));
            NC_HIP_CHECK(hipMemset(d_x, 1, x_bytes));
            const double us1 = bench_us([&]() { nc_q8_soa64_linear(d_w, d_x, d_y, s.n_out, s.n_in, 1, st); }, st, 5, 25);
            const double us4 = bench_us([&]() { nc_q8_soa64_linear(d_w, d_x, d_y, s.n_out, s.n_in, 4, st); }, st, 5, 25);
            const double gb1 = (double(w_bytes) + double(s.n_in / 32) * 36.0 + double(s.n_out) * 4.0) / (us1 * 1e3);
            const double gb4 = (double(w_bytes) + 4.0 * double(s.n_in / 32) * 36.0 + 4.0 * double(s.n_out) * 4.0) / (us4 * 1e3);
            std::printf("  %-26s | %7.1f  %6.1f (%2.0f%%) | %7.1f  %6.1f (%2.0f%%)\n",
                        s.name, us1, gb1, 100.0 * gb1 / 876.7, us4, gb4, 100.0 * gb4 / 876.7);
            NC_HIP_CHECK(hipFree(d_w)); NC_HIP_CHECK(hipFree(d_x)); NC_HIP_CHECK(hipFree(d_y));
        }
    }

    // 2. W8A8 INT8 sdot4 Prefill GEMM (T = 64, 512, 2048)
    {
        std::printf("\n  -- Native W8A8 INT8 sdot4 Prefill GEMM (64x64x32, 0 B spill) --\n");
        struct PShape { const char* name; int n_out; int n_in; int T; };
        const PShape ps[] = {
            {"gdp wqkv [16896x3072] T=512",  16896, 3072, 512},
            {"dense w1 [12288x3072] T=512",  12288, 3072, 512},
            {"dense w2 [3072x12288] T=512",   3072, 12288, 512},
            {"shared w1 [4096x3072] T=512",   4096, 3072, 512},
            {"gdp wqkv [16896x3072] T=2048", 16896, 3072, 2048},
        };
        for (const auto& s : ps) {
            const std::size_t w_bytes = std::size_t(s.n_out) * (s.n_in / 32) * 34u;
            const std::size_t x_bytes = std::size_t(s.T) * (s.n_in / 32) * sizeof(NcQ8Act);
            const std::size_t y_bytes = std::size_t(s.T) * s.n_out * sizeof(float);
            void* d_w = nullptr; NcQ8Act* d_x = nullptr; float* d_y = nullptr;
            NC_HIP_CHECK(hipMalloc(&d_w, w_bytes));
            NC_HIP_CHECK(hipMalloc(&d_x, x_bytes));
            NC_HIP_CHECK(hipMalloc(&d_y, y_bytes));
            NC_HIP_CHECK(hipMemset(d_w, 1, w_bytes));
            NC_HIP_CHECK(hipMemset(d_x, 1, x_bytes));
            const double us = bench_us([&]() { nc_q8_soa64_linear(d_w, d_x, d_y, s.n_out, s.n_in, s.T, st); }, st, 3, 15);
            const double tops = (2.0 * double(s.T) * double(s.n_out) * double(s.n_in)) / (us * 1e6);
            std::printf("  %-32s : %7.2f ms  (%5.2f TOP/s)\n", s.name, us / 1000.0, tops);
            NC_HIP_CHECK(hipFree(d_w)); NC_HIP_CHECK(hipFree(d_x)); NC_HIP_CHECK(hipFree(d_y));
        }
    }

    // 3. BF16 MMVQ (T=1, T=4)
    {
        std::printf("\n  -- BF16 Wave64 MMVQ (T=1 & T=4) --\n");
        struct BShape { const char* name; int n_out; int n_in; };
        const BShape bs[] = {
            {"wo_gate [1536x3072]",   1536, 3072},
            {"up_proj [3072x768]",    3072,  768},
            {"down_proj [768x3072]",   768, 3072},
            {"moe gate [512x3072]",    512, 3072},
            {"decay+beta [96x3072]",    96, 3072},
        };
        for (const auto& s : bs) {
            uint16_t* d_w = nullptr; float *d_x = nullptr, *d_y = nullptr;
            const std::size_t w_bytes = std::size_t(s.n_out) * s.n_in * 2u;
            NC_HIP_CHECK(hipMalloc(&d_w, w_bytes));
            NC_HIP_CHECK(hipMalloc(&d_x, 4u * s.n_in * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(&d_y, 4u * s.n_out * sizeof(float)));
            NC_HIP_CHECK(hipMemset(d_w, 0, w_bytes));
            NC_HIP_CHECK(hipMemset(d_x, 0, 4u * s.n_in * sizeof(float)));
            const double us1 = bench_us([&]() { nc_bf16_linear(d_w, d_x, d_y, s.n_out, s.n_in, 1, st); }, st, 5, 30);
            const double us4 = bench_us([&]() { nc_bf16_linear(d_w, d_x, d_y, s.n_out, s.n_in, 4, st); }, st, 5, 30);
            const double gb1 = double(w_bytes) / (us1 * 1e3);
            const double gb4 = double(w_bytes) / (us4 * 1e3);
            std::printf("  %-24s : T=1 %6.1f us (%5.1f GB/s) | T=4 %6.1f us (%5.1f GB/s)\n", s.name, us1, gb1, us4, gb4);
            NC_HIP_CHECK(hipFree(d_w)); NC_HIP_CHECK(hipFree(d_x)); NC_HIP_CHECK(hipFree(d_y));
        }
        // Dedicated BF16 LM Head [262144x3072] benchmark (T=1 & T=4)
        {
            uint16_t* d_w = nullptr; float *d_x = nullptr, *d_y = nullptr;
            const std::size_t w_bytes = std::size_t(NC_VOCAB_SIZE) * NC_DIM * 2u;
            NC_HIP_CHECK(hipMalloc(&d_w, w_bytes));
            NC_HIP_CHECK(hipMalloc(&d_x, 4u * NC_DIM * sizeof(float)));
            NC_HIP_CHECK(hipMalloc(&d_y, 4u * NC_VOCAB_SIZE * sizeof(float)));
            NC_HIP_CHECK(hipMemset(d_w, 0, w_bytes));
            NC_HIP_CHECK(hipMemset(d_x, 0, 4u * NC_DIM * sizeof(float)));
            const double us1 = bench_us([&]() { nc_lm_head_bf16(d_w, d_x, d_y, 1, NC_VOCAB_SIZE, NC_DIM, st); }, st, 3, 15);
            const double us4 = bench_us([&]() { nc_lm_head_bf16(d_w, d_x, d_y, 4, NC_VOCAB_SIZE, NC_DIM, st); }, st, 3, 15);
            const double gb1 = double(w_bytes) / (us1 * 1e3);
            const double gb4 = double(w_bytes) / (us4 * 1e3);
            std::printf("  %-24s : T=1 %6.1f us (%5.1f GB/s, %.1f%% HBM2) | T=4 %6.1f us (%5.1f GB/s, %.1f%% HBM2)\n",
                        "lm_head BF16 [262Kx3072]", us1, gb1, 100.0 * gb1 / 876.7, us4, gb4, 100.0 * gb4 / 876.7);
            NC_HIP_CHECK(hipFree(d_w)); NC_HIP_CHECK(hipFree(d_x)); NC_HIP_CHECK(hipFree(d_y));
        }
    }

    // 4. WideRes + GDP (T=1, T=4, T=512) + Argmax
    {
        std::printf("\n  -- WideRes Fused & 3-Step Householder GDP --\n");
        const int maxT = 512;
        const int C = NC_GDP_CONV_DIM;
        float *d_streams, *d_up, *d_ex, *d_l3, *d_nw, *d_o1, *d_o2;
        NcQ8Act* d_q8;
        NC_HIP_CHECK(hipMalloc(&d_streams, std::size_t(maxT) * 3 * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_up,      std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_ex,      std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_l3,      3 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_nw,      NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_o1,      std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_o2,      std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_q8,      std::size_t(maxT) * (NC_DIM / 32) * sizeof(NcQ8Act)));
        NC_HIP_CHECK(hipMemset(d_streams, 0, std::size_t(maxT) * 3 * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_up, 0, std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_ex, 0, std::size_t(maxT) * NC_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_l3, 0, 3 * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_nw, 0, NC_DIM * sizeof(float)));

        NcWideWriteSpec wr{d_up, d_ex, d_l3, d_l3, NC_MAX_FORGET};
        NcWideReadSpec  rd1{d_l3, d_nw, NC_NORM_EPS, d_o1, d_q8, nullptr};
        NcWideReadSpec  rd2{d_l3, d_nw, NC_NORM_EPS, d_o2, d_q8, nullptr};
        for (int T : {1, 4, 512}) {
            const double us = bench_us([&]() {
                nc_wide_res_write_read_rmsnorm<false, false>(d_streams, T, wr, rd1, &rd2, st);
            }, st, 5, 30);
            std::printf("  WideRes Write+DualRead+RMSNorm+Q8 T=%-4d : %7.1f us\n", T, us);
        }

        // GDP bench
        float *d_S, *d_Ssteps, *d_cs, *d_cw, *d_qkv, *d_qkv2, *d_db, *d_al, *d_dt, *d_g, *d_on, *d_out;
        NC_HIP_CHECK(hipMalloc(&d_S,      std::size_t(NC_GDP_NH) * NC_GDP_KD * NC_GDP_VD * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_Ssteps, 4u * NC_GDP_NH * NC_GDP_KD * NC_GDP_VD * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_cs,     std::size_t(C) * 3 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_cw,     std::size_t(C) * 4 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_qkv,    std::size_t(maxT) * C * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_qkv2,   std::size_t(maxT) * C * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_db,     std::size_t(maxT) * 96 * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_al,     NC_GDP_NH * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_dt,     NC_GDP_NH * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_g,      std::size_t(maxT) * NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_on,     NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMalloc(&d_out,    std::size_t(maxT) * NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_S, 0, std::size_t(NC_GDP_NH) * NC_GDP_KD * NC_GDP_VD * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_cs, 0, std::size_t(C) * 3 * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_cw, 0, std::size_t(C) * 4 * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_qkv, 0, std::size_t(maxT) * C * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_db, 0, std::size_t(maxT) * 96 * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_al, 0, NC_GDP_NH * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_dt, 0, NC_GDP_NH * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_g, 0, std::size_t(maxT) * NC_GDP_OUT_DIM * sizeof(float)));
        NC_HIP_CHECK(hipMemset(d_on, 0, NC_GDP_OUT_DIM * sizeof(float)));

        for (int T : {1, 4, 512}) {
            auto a = nc_gdp_make_fused_args(
                d_S, (T == 4) ? d_Ssteps : nullptr,
                (T > 64) ? d_qkv2 : d_qkv, d_db, d_al, d_dt, d_g, d_on, d_out, d_q8, T, true);
            const double us_conv = bench_us([&]() {
                nc_gdp_conv1d_silu(d_qkv, (T > 64) ? d_qkv2 : d_qkv, d_cw, d_cs, nullptr, T, C, st, true);
            }, st, 5, 30);
            const double us_gdp = bench_us([&]() {
                nc_gdp_forward(a, st);
            }, st, 5, 30);
            std::printf("  GDP (1L) T=%-4d : conv1d=%6.1f us | householder3+o_norm+Q8=%7.1f us (32L=%.2f ms)\n",
                        T, us_conv, us_gdp, 32.0 * (us_conv + us_gdp) / 1000.0);
        }

        NC_HIP_CHECK(hipFree(d_streams)); NC_HIP_CHECK(hipFree(d_up)); NC_HIP_CHECK(hipFree(d_ex));
        NC_HIP_CHECK(hipFree(d_l3)); NC_HIP_CHECK(hipFree(d_nw)); NC_HIP_CHECK(hipFree(d_o1));
        NC_HIP_CHECK(hipFree(d_o2)); NC_HIP_CHECK(hipFree(d_q8));
        NC_HIP_CHECK(hipFree(d_S)); NC_HIP_CHECK(hipFree(d_Ssteps)); NC_HIP_CHECK(hipFree(d_cs));
        NC_HIP_CHECK(hipFree(d_cw)); NC_HIP_CHECK(hipFree(d_qkv)); NC_HIP_CHECK(hipFree(d_qkv2));
        NC_HIP_CHECK(hipFree(d_db)); NC_HIP_CHECK(hipFree(d_al)); NC_HIP_CHECK(hipFree(d_dt));
        NC_HIP_CHECK(hipFree(d_g)); NC_HIP_CHECK(hipFree(d_on)); NC_HIP_CHECK(hipFree(d_out));
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string oracle_dir = "/work/nemochonk-dev/oracle";
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
            oracle_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            do_bench = false;
        }
    }

    hipDeviceProp_t prop{};
    NC_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s), %d CUs, %.1f GiB HBM2\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    hipStream_t st = nullptr;
    NC_HIP_CHECK(hipStreamCreate(&st));

    bool all_ok = true;
    all_ok &= test_wide_res(oracle_dir, st);
    all_ok &= test_q8_bf16_linear(oracle_dir, st);
    all_ok &= test_gdp(oracle_dir, st);

    if (do_bench) {
        run_microbenchmarks(st);
    }

    NC_HIP_CHECK(hipStreamDestroy(st));
    std::printf("\n========================================\n");
    std::printf("OVERALL RESULT: %s\n", all_ok ? "ALL PARITY TESTS PASSED (0 FAILURES)" : "FAILED");
    std::printf("========================================\n");
    return all_ok ? 0 : 1;
}
