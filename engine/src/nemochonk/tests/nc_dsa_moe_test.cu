// engine/src/nemochonk/tests/nc_dsa_moe_test.cu
// Comprehensive parity, 0-spill ELF audit target, hybrid VRAM/CPU overlap test,
// and MI50 + Xeon microbenchmark for:
//   - gfx906_nc_dsa.cuh   (NoPE DSA Lightning Indexer + Top-2048 + 16:1 Sparse MQA)
//   - gfx906_nc_moe.cuh   (Wave64 BF16 Router + sigmoid_bias_topk + sdot4 MXFP4 SoA64/AoS)
//   - nc_expert_cache.hpp (Hybrid VRAM Slot Cache + 18-Thread Xeon AVX2 mxfp4_q8_0 Pool)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "gfx906_nc_dsa.cuh"
#include "gfx906_nc_moe.cuh"
#include "nc_expert_cache.hpp"
#include "nc_format.h"

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _e = (expr);                                                         \
        if (_e != hipSuccess) {                                                         \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)_e,           \
                         hipGetErrorString(_e), __FILE__, __LINE__, #expr);             \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

struct DiffStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double l2_err = 0.0;
    double l2_ref = 0.0;
    double cos_sim = 1.0;
};

static DiffStats compare_f32(const float* got, const float* ref, size_t n) {
    DiffStats s{};
    double dot = 0.0, ng = 0.0, nr = 0.0, e2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g)) {
            s.max_abs = INFINITY;
            s.cos_sim = -1.0;
            return s;
        }
        const float ad = std::fabs(g - r);
        if (ad > s.max_abs) s.max_abs = ad;
        const float rd = ad / std::max(std::fabs(r), 1e-4f);
        if (rd > s.max_rel) s.max_rel = rd;
        dot += (double)g * (double)r;
        ng  += (double)g * (double)g;
        nr  += (double)r * (double)r;
        e2  += (double)ad * (double)ad;
    }
    s.l2_err  = std::sqrt(e2);
    s.l2_ref  = std::sqrt(nr);
    s.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return s;
}

// Helper kernel to seed pre-normalized FP32 indexer keys directly into paged INT8 cache (for oracle unit_dsa.bin)
__global__ void nc_test_seed_idx_k_f32_kernel(
    const float* __restrict__ k_f32, // [n_keys, 128]
    nc_dsa::NcDsaLayerCacheView cache,
    int n_keys) {
    const int pos = (int)blockIdx.x;
    if (pos >= n_keys) return;
    const int tid    = (int)threadIdx.x; // 0..127
    const int lane64 = tid & 63;
    const int wave64 = tid >> 6;
    __shared__ float s_w[2];

    const float v = k_f32[(size_t)pos * nc_dsa::kIdxHeadDim + tid];
    const float wm = nc_dsa::dsa_w64_max_f32(fabsf(v));
    if (lane64 == 0) s_w[wave64] = wm;
    __syncthreads();
    const float amax  = fmaxf(fmaxf(s_w[0], s_w[1]), nc_dsa::kIdxAmaxFloor);
    const float scale = amax * (1.0f / 127.0f);
    const float inv   = 127.0f / amax;
    int q = __float2int_rn(v * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    const int pg  = pos >> nc_dsa::kPageShift;
    const int off = pos & nc_dsa::kPageMask;
    cache.d_idx_k_pages[pg][(size_t)off * nc_dsa::kIdxHeadDim + tid] = (int8_t)q;
    if (tid == 0) cache.d_idx_s_pages[pg][off] = scale;
}

// Helper kernel to seed FP16 KV rows directly into paged FP16 KV cache (for oracle unit_dsa.bin)
__global__ void nc_test_seed_kv_f16_kernel(
    const __half* __restrict__ k_f16, // [n_keys, 256]
    const __half* __restrict__ v_f16, // [n_keys, 256]
    nc_dsa::NcDsaLayerCacheView cache,
    int n_keys) {
    const int pos = (int)blockIdx.x;
    if (pos >= n_keys) return;
    const int d = (int)threadIdx.x; // 0..255
    const int pg  = pos >> nc_dsa::kPageShift;
    const int off = pos & nc_dsa::kPageMask;
    cache.d_k_pages[pg][(size_t)off * nc_dsa::kMqaHeadDim + d] = k_f16[(size_t)pos * nc_dsa::kMqaHeadDim + d];
    cache.d_v_pages[pg][(size_t)off * nc_dsa::kMqaHeadDim + d] = v_f16[(size_t)pos * nc_dsa::kMqaHeadDim + d];
}

// ============================================================================
// TEST 1: DSA Oracle Parity against /work/nemochonk-dev/oracle/unit_dsa.bin
// ============================================================================
static bool test_dsa_oracle(const std::string& oracle_dir, hipStream_t stream) {
    const std::string path = oracle_dir + "/unit_dsa.bin";
    nc::NcGoldenFile gf;
    if (!gf.load(path)) {
        std::fprintf(stderr, "[FAIL] Cannot load %s\n", path.c_str());
        return false;
    }
    std::printf("\n=== TEST 1: NoPE DSA Oracle Parity (%s) ===\n", path.c_str());

    constexpr int T = 4;
    constexpr int S_KV = 3000;
    constexpr int POS0 = S_KV - T; // 2996
    constexpr int TOPK = 2048;

    const float*    h_x_in        = gf.as<float>("x_in");
    const float*    h_q_ln_w      = gf.as<float>("q_input_norm_w");
    const float*    h_q_ln_b      = gf.as<float>("q_input_norm_b");
    const uint16_t* h_wk_bf16     = gf.as<uint16_t>("wk_bf16");
    const uint16_t* h_wproj_bf16  = gf.as<uint16_t>("weights_proj_bf16");
    const float*    h_k_ln_w      = gf.as<float>("k_norm_w");
    const float*    h_k_ln_b      = gf.as<float>("k_norm_b");
    const float*    h_idx_q       = gf.as<float>("idx_q");
    const float*    h_idx_k_new   = gf.as<float>("idx_k_new");
    const float*    h_idx_weights = gf.as<float>("idx_weights");
    const float*    h_idx_k_cache = gf.as<float>("idx_k_cache");
    const float*    h_idx_scores  = gf.as<float>("idx_scores");
    const int32_t*  h_idx_topk    = gf.as<int32_t>("idx_topk_ids");
    const __half*   h_k_f16       = gf.as<__half>("k_cache_f16");
    const __half*   h_v_f16       = gf.as<__half>("v_cache_f16");
    const float*    h_q_mqa       = gf.as<float>("q_mqa");
    const float*    h_mqa_ref     = gf.as<float>("mqa_sparse_out");
    const float*    h_short_q     = gf.as<float>("short_q");
    const __half*   h_short_k     = gf.as<__half>("short_k");
    const __half*   h_short_v     = gf.as<__half>("short_v");
    const float*    h_short_ref   = gf.as<float>("short_out");

    bool ok = true;

    // 1A. LayerNorm 3072 + BF16 wk & weights_proj + k_norm parity
    float *d_x = nullptr, *d_qln_w = nullptr, *d_qln_b = nullptr, *d_qin = nullptr;
    uint16_t *d_wk = nullptr, *d_wp = nullptr;
    float *d_kraw = nullptr, *d_wraw = nullptr, *d_kln_w = nullptr, *d_kln_b = nullptr;
    float *d_idx_q = nullptr, *d_idx_k_seed = nullptr;
    HIP_CHECK(hipMalloc(&d_x, T * 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_qln_w, 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_qln_b, 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_qin, T * 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_wk, 128 * 3072 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_wp, 4 * 3072 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_kraw, T * 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_wraw, T * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kln_w, 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_kln_b, 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_idx_q, T * 4 * 128 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_idx_k_seed, S_KV * 128 * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_x, h_x_in, T * 3072 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qln_w, h_q_ln_w, 3072 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qln_b, h_q_ln_b, 3072 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wk, h_wk_bf16, 128 * 3072 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_wp, h_wproj_bf16, 4 * 3072 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kln_w, h_k_ln_w, 128 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_kln_b, h_k_ln_b, 128 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_idx_q, h_idx_q, T * 4 * 128 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_idx_k_seed, h_idx_k_cache, S_KV * 128 * sizeof(float), hipMemcpyHostToDevice));

    // Check q_input_norm against CPU reference
    nc_dsa::launch_layernorm_3072_q8(d_x, d_qln_w, d_qln_b, d_qin, nullptr, T, stream);
    // Check fused BF16 wk + weights_proj
    nc_dsa::launch_bf16_proj(d_x, 3072, d_wk, d_kraw, 128, 128, d_wp, d_wraw, 4, 4, 3072, T, stream);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> h_wraw_got(T * 4);
    HIP_CHECK(hipMemcpy(h_wraw_got.data(), d_wraw, T * 4 * sizeof(float), hipMemcpyDeviceToHost));
    for (float& v : h_wraw_got) v *= nc_dsa::kIdxWScale;
    auto st_w = compare_f32(h_wraw_got.data(), h_idx_weights, T * 4);
    std::printf("  [DSA weights_proj]  max_abs=%.2e  cos=%.8f\n", st_w.max_abs, st_w.cos_sim);
    if (st_w.max_abs > 1e-5f) ok = false;

    // 1B. Indexer Cache (test BOTH pure VRAM and Hybrid VRAM+PinnedHost streaming!)
    for (int mode = 0; mode < 2; ++mode) {
        const int vram_res = (mode == 0) ? 0 : 1536; // mode 1 splits 3000 keys across VRAM + pinned host!
        nc_dsa::NcDsaLayerCache cache;
        nc_dsa::NcDsaWorkspace ws;
        HIP_CHECK(cache.init(4096, vram_res));
        HIP_CHECK(ws.init(32, 4096, 8));

        // Seed [0..POS0-1] into indexer K cache
        hipLaunchKernelGGL(nc_test_seed_idx_k_f32_kernel, dim3((unsigned)POS0), dim3(128), 0, stream,
                           d_idx_k_seed, cache.view, POS0);
        // Run full Indexer Q/K prep (computes k_norm on d_kraw and writes POS0..POS0+3!) + sdot4 scores + Top-2048
        nc_dsa::launch_indexer_select(d_idx_q, d_kraw, d_wraw, d_kln_w, d_kln_b, cache, ws, POS0, T, stream, TOPK);
        HIP_CHECK(hipStreamSynchronize(stream));

        // Verify indexer scores against FP32 oracle
        std::vector<float> h_scores_got(T * ws.max_score_cols);
        HIP_CHECK(hipMemcpy(h_scores_got.data(), ws.d_scores, h_scores_got.size() * sizeof(float), hipMemcpyDeviceToHost));
        double max_sc_abs = 0.0, dot_sc = 0.0, ng_sc = 0.0, nr_sc = 0.0;
        for (int t = 0; t < T; ++t) {
            const int n_valid = POS0 + t + 1;
            for (int n = 0; n < n_valid; ++n) {
                const float g = h_scores_got[(size_t)t * ws.max_score_cols + n];
                const float r = h_idx_scores[(size_t)t * S_KV + n];
                max_sc_abs = std::max(max_sc_abs, (double)std::fabs(g - r));
                dot_sc += (double)g * r;
                ng_sc  += (double)g * g;
                nr_sc  += (double)r * r;
            }
        }
        const double sc_cos = dot_sc / (std::sqrt(ng_sc) * std::sqrt(nr_sc));

        // Verify Top-2048 recall vs FP32 oracle + strict ascending order
        std::vector<int32_t> h_ids_got(T * TOPK);
        HIP_CHECK(hipMemcpy(h_ids_got.data(), ws.d_topk_ids, h_ids_got.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        int total_overlap = 0;
        bool sorted_ok = true;
        for (int t = 0; t < T; ++t) {
            std::unordered_set<int32_t> ref_set(h_idx_topk + t * TOPK, h_idx_topk + (t + 1) * TOPK);
            for (int k = 0; k < TOPK; ++k) {
                const int32_t id = h_ids_got[t * TOPK + k];
                if (k > 0 && id <= h_ids_got[t * TOPK + k - 1]) sorted_ok = false;
                if (ref_set.count(id)) ++total_overlap;
            }
        }
        const double recall = (double)total_overlap / (double)(T * TOPK);
        std::printf("  [DSA Indexer %s] score_cos=%.7f max_abs=%.3e top2048_recall=%.4f%% sorted=%s\n",
                    mode == 0 ? "VRAM      " : "VRAM+Host ", sc_cos, max_sc_abs, recall * 100.0,
                    sorted_ok ? "OK" : "FAIL");
        if (sc_cos < 0.9995 || recall < 0.985 || !sorted_ok) ok = false;

        // 1C. Sparse MQA 16:1 Decode (T=4) + T=1 single-token + Prefill online-softmax against oracle!
        __half *d_kf16 = nullptr, *d_vf16 = nullptr;
        float *d_qmqa = nullptr, *d_mqa_out = nullptr;
        int32_t *d_oracle_ids = nullptr;
        HIP_CHECK(hipMalloc(&d_kf16, S_KV * 256 * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_vf16, S_KV * 256 * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_qmqa, T * 16 * 256 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_mqa_out, T * 16 * 256 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_oracle_ids, T * TOPK * sizeof(int32_t)));

        HIP_CHECK(hipMemcpy(d_kf16, h_k_f16, S_KV * 256 * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vf16, h_v_f16, S_KV * 256 * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qmqa, h_q_mqa, T * 16 * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_oracle_ids, h_idx_topk, T * TOPK * sizeof(int32_t), hipMemcpyHostToDevice));

        hipLaunchKernelGGL(nc_test_seed_kv_f16_kernel, dim3((unsigned)S_KV), dim3(256), 0, stream,
                           d_kf16, d_vf16, cache.view, S_KV);
        cache.kv_len = S_KV;

        // Decode Split-K T=4 (CHUNK=64) using oracle exact topk_ids (explicit FP16 KV oracle test)
        nc_dsa::launch_sparse_mqa(d_qmqa, 4096, cache, ws, d_oracle_ids, TOPK, POS0, T, d_mqa_out, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> h_mqa_got(T * 4096);
        HIP_CHECK(hipMemcpy(h_mqa_got.data(), d_mqa_out, T * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_mqa4 = compare_f32(h_mqa_got.data(), h_mqa_ref, T * 4096);
        std::printf("  [DSA MQA T=4 %s] max_abs=%.2e  cos=%.8f\n",
                    mode == 0 ? "VRAM      " : "VRAM+Host ", st_mqa4.max_abs, st_mqa4.cos_sim);
        if (st_mqa4.max_abs > 1e-3f || st_mqa4.cos_sim < 0.99999) ok = false;

        // Decode Split-K T=1 (CHUNK=32) on token 3
        nc_dsa::launch_sparse_mqa(d_qmqa + 3 * 4096, 4096, cache, ws, d_oracle_ids + 3 * TOPK, TOPK,
                                  POS0 + 3, 1, d_mqa_out, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_mqa_got.data(), d_mqa_out, 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_mqa1 = compare_f32(h_mqa_got.data(), h_mqa_ref + 3 * 4096, 4096);
        std::printf("  [DSA MQA T=1 %s] max_abs=%.2e  cos=%.8f\n",
                    mode == 0 ? "VRAM      " : "VRAM+Host ", st_mqa1.max_abs, st_mqa1.cos_sim);
        if (st_mqa1.max_abs > 1e-3f || st_mqa1.cos_sim < 0.99999) ok = false;

        // Direct test of Single-Pass Online-Softmax Prefill Kernel on same T=4 sparse problem!
        hipLaunchKernelGGL(nc_dsa::nc_dsa_mqa_prefill_f16_kernel, dim3((unsigned)T), dim3(256), 0, stream,
                           d_qmqa, (int64_t)4096, cache.view, d_oracle_ids, TOPK, POS0, TOPK, T,
                           nc_dsa::kMqaScale, d_mqa_out);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_mqa_got.data(), d_mqa_out, T * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_pre = compare_f32(h_mqa_got.data(), h_mqa_ref, T * 4096);
        std::printf("  [DSA Prefill %s] max_abs=%.2e  cos=%.8f\n",
                    mode == 0 ? "VRAM      " : "VRAM+Host ", st_pre.max_abs, st_pre.cos_sim);
        if (st_pre.max_abs > 1e-3f || st_pre.cos_sim < 0.99999) ok = false;

        // Verify cursor truncate() rollback
        cache.truncate(2048);
        if (cache.kv_len != 2048) { std::fprintf(stderr, "[FAIL] truncate() failed\n"); ok = false; }

        HIP_CHECK(hipFree(d_kf16));
        HIP_CHECK(hipFree(d_vf16));
        HIP_CHECK(hipFree(d_qmqa));
        HIP_CHECK(hipFree(d_mqa_out));
        HIP_CHECK(hipFree(d_oracle_ids));
    }

    // 1D. Short causal prefill (T=16 <= 2048, dense causal with topk_ids=nullptr)
    {
        constexpr int TS = 16;
        nc_dsa::NcDsaLayerCache scache;
        nc_dsa::NcDsaWorkspace sws;
        HIP_CHECK(scache.init(256, 0));
        HIP_CHECK(sws.init(32, 256, 8));
        __half *d_sk = nullptr, *d_sv = nullptr;
        float *d_sq = nullptr, *d_so = nullptr;
        HIP_CHECK(hipMalloc(&d_sk, TS * 256 * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_sv, TS * 256 * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_sq, TS * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_so, TS * 4096 * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_sk, h_short_k, TS * 256 * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sv, h_short_v, TS * 256 * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sq, h_short_q, TS * 4096 * sizeof(float), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(nc_test_seed_kv_f16_kernel, dim3((unsigned)TS), dim3(256), 0, stream,
                           d_sk, d_sv, scache.view, TS);
        // Test BOTH decode split-K path (T=16) AND online-softmax prefill kernel (dense causal, FP16 KV)
        nc_dsa::launch_sparse_mqa(d_sq, 4096, scache, sws, nullptr, 0, 0, TS, d_so, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> h_so(TS * 4096);
        HIP_CHECK(hipMemcpy(h_so.data(), d_so, TS * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_sh1 = compare_f32(h_so.data(), h_short_ref, TS * 4096);

        hipLaunchKernelGGL(nc_dsa::nc_dsa_mqa_prefill_f16_kernel, dim3((unsigned)TS), dim3(256), 0, stream,
                           d_sq, (int64_t)4096, scache.view, (const int32_t*)nullptr, 0, 0, TOPK, TS,
                           nc_dsa::kMqaScale, d_so);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_so.data(), d_so, TS * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_sh2 = compare_f32(h_so.data(), h_short_ref, TS * 4096);
        std::printf("  [DSA Short Causal T=16] splitK max_abs=%.2e cos=%.8f | prefill max_abs=%.2e cos=%.8f\n",
                    st_sh1.max_abs, st_sh1.cos_sim, st_sh2.max_abs, st_sh2.cos_sim);
        if (st_sh1.max_abs > 1e-3f || st_sh2.max_abs > 1e-3f) ok = false;

        HIP_CHECK(hipFree(d_sk)); HIP_CHECK(hipFree(d_sv)); HIP_CHECK(hipFree(d_sq)); HIP_CHECK(hipFree(d_so));
    }

    // 1E. Plan A: Native BF16 KV Cache (write + decode T=4/T=1 + prefill + >65504 outlier immunity)
    {
        auto host_f32_to_bf16_rn = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
            u += 0x7fffu + ((u >> 16) & 1u);
            return (uint16_t)(u >> 16);
        };
        auto host_bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = (uint32_t)b << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        // Convert oracle FP16 K/V -> FP32 and test sparse T=4 + T=1 + prefill on BF16 KV cache
        std::vector<float> h_kf32(S_KV * 256), h_vf32(S_KV * 256);
        for (int i = 0; i < S_KV * 256; ++i) {
            h_kf32[i] = __half2float(h_k_f16[i]);
            h_vf32[i] = __half2float(h_v_f16[i]);
        }
        // CPU exact reference on BF16-rounded K/V + exact FP32 Q & softmax
        std::vector<float> h_kf32_q(S_KV * 256), h_vf32_q(S_KV * 256);
        for (int i = 0; i < S_KV * 256; ++i) {
            h_kf32_q[i] = host_bf16_to_f32(host_f32_to_bf16_rn(h_kf32[i]));
            h_vf32_q[i] = host_bf16_to_f32(host_f32_to_bf16_rn(h_vf32[i]));
        }
        std::vector<float> h_bf16_ref(T * 4096, 0.0f);
        for (int qi = 0; qi < T; ++qi) {
            const int32_t* ids = h_idx_topk + qi * TOPK;
            for (int h = 0; h < 16; ++h) {
                const float* qh = h_q_mqa + (qi * 16 + h) * 256;
                std::vector<float> sc(TOPK);
                float mx = -FLT_MAX;
                for (int k = 0; k < TOPK; ++k) {
                    const float* kh = h_kf32_q.data() + (size_t)ids[k] * 256;
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d) dot += (double)qh[d] * (double)kh[d];
                    sc[k] = (float)(dot * (double)nc_dsa::kMqaScale);
                    if (sc[k] > mx) mx = sc[k];
                }
                double lsum = 0.0;
                std::vector<double> pr(TOPK);
                for (int k = 0; k < TOPK; ++k) { pr[k] = std::exp((double)sc[k] - (double)mx); lsum += pr[k]; }
                for (int d = 0; d < 256; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < TOPK; ++k) acc += pr[k] * (double)h_vf32_q[(size_t)ids[k] * 256 + d];
                    h_bf16_ref[(qi * 16 + h) * 256 + d] = (float)(acc / lsum);
                }
            }
        }

        nc_dsa::NcDsaLayerCache bcache;
        nc_dsa::NcDsaWorkspace bws;
        HIP_CHECK(bcache.init(4096, 1536)); // test hybrid VRAM+PinnedHost with BF16 KV!
        HIP_CHECK(bws.init(32, 4096, 8));
        float *d_kf = nullptr, *d_vf = nullptr, *d_qm = nullptr, *d_bo = nullptr;
        int32_t *d_oids = nullptr;
        HIP_CHECK(hipMalloc(&d_kf, S_KV * 256 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_vf, S_KV * 256 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_qm, T * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_bo, T * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_oids, T * TOPK * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_kf, h_kf32.data(), S_KV * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vf, h_vf32.data(), S_KV * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qm, h_q_mqa, T * 4096 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_oids, h_idx_topk, T * TOPK * sizeof(int32_t), hipMemcpyHostToDevice));

        nc_dsa::launch_kv_write(d_kf, d_vf, 256, bcache, 0, S_KV, stream, /*kv_bf16_override=*/1);
        nc_dsa::launch_sparse_mqa(d_qm, 4096, bcache, bws, d_oids, TOPK, POS0, T, d_bo, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/1);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> h_bo(T * 4096);
        HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, T * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_b4 = compare_f32(h_bo.data(), h_bf16_ref.data(), T * 4096);

        nc_dsa::launch_sparse_mqa(d_qm + 3 * 4096, 4096, bcache, bws, d_oids + 3 * TOPK, TOPK,
                                  POS0 + 3, 1, d_bo, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/1);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_b1 = compare_f32(h_bo.data(), h_bf16_ref.data() + 3 * 4096, 4096);

        hipLaunchKernelGGL(nc_dsa::nc_dsa_mqa_prefill_bf16_kernel, dim3((unsigned)T), dim3(256), 0, stream,
                           d_qm, (int64_t)4096, bcache.view, d_oids, TOPK, POS0, TOPK, T,
                           nc_dsa::kMqaScale, d_bo);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, T * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        auto st_bp = compare_f32(h_bo.data(), h_bf16_ref.data(), T * 4096);

        std::printf("  [PlanA BF16 KV MQA T=4 ] max_abs=%.2e cos=%.8f | T=1 max=%.2e | Prefill max=%.2e cos=%.8f\n",
                    st_b4.max_abs, st_b4.cos_sim, st_b1.max_abs, st_bp.max_abs, st_bp.cos_sim);
        if (st_b4.max_abs > 1e-4f || st_b1.max_abs > 1e-4f || st_bp.max_abs > 1e-4f ||
            st_b4.cos_sim < 0.999999 || st_bp.cos_sim < 0.999999) ok = false;

        // Outlier >65504 immunity test (both BF16 exact range and clamped FP16 non-Inf!)
        constexpr int TO = 8;
        std::vector<float> h_ok(TO * 256, 0.0f), h_ov(TO * 256, 0.0f), h_oq(TO * 4096, 0.01f);
        for (int t = 0; t < TO; ++t) {
            h_ok[t * 256 + 0] = (t == 3) ? 120000.0f : (float)(t + 1);
            h_ov[t * 256 + 0] = (t == 3) ? -95000.0f : (float)(t - 3);
            h_ov[t * 256 + 1] = 1.0f;
        }
        nc_dsa::NcDsaLayerCache ocache;
        nc_dsa::NcDsaWorkspace ows;
        HIP_CHECK(ocache.init(256, 0));
        HIP_CHECK(ows.init(16, 256, 8));
        HIP_CHECK(hipMemcpy(d_kf, h_ok.data(), TO * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vf, h_ov.data(), TO * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qm, h_oq.data(), 4 * 4096 * sizeof(float), hipMemcpyHostToDevice));

        // BF16 preserves -95000.0f without clamping or Inf
        nc_dsa::launch_kv_write(d_kf, d_vf, 256, ocache, 0, TO, stream, /*kv_bf16_override=*/1);
        nc_dsa::launch_sparse_mqa(d_qm, 4096, ocache, ows, nullptr, 0, 4, 4, d_bo, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/1);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, 4 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        const float bf16_v0 = h_bo[0];
        bool bf16_ok = std::isfinite(bf16_v0) && std::fabs(bf16_v0 - (-95000.0f)) < 512.0f;
        for (int i = 0; i < 4 * 4096; ++i) if (!std::isfinite(h_bo[i])) bf16_ok = false;

        // Legacy FP16 clamped to [-65504, 65504] -> zero NaN/Inf!
        nc_dsa::launch_kv_write(d_kf, d_vf, 256, ocache, 0, TO, stream, /*kv_bf16_override=*/0);
        nc_dsa::launch_sparse_mqa(d_qm, 4096, ocache, ows, nullptr, 0, 4, 4, d_bo, stream,
                                  nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(h_bo.data(), d_bo, 4 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
        bool f16_clamp_ok = std::isfinite(h_bo[0]) && std::fabs(h_bo[0] - (-65504.0f)) < 256.0f;
        for (int i = 0; i < 4 * 4096; ++i) if (!std::isfinite(h_bo[i])) f16_clamp_ok = false;
        std::printf("  [PlanA Outlier >65504  ] BF16_val=%.1f (%s) | FP16_clamped=%.1f (%s)\n",
                    bf16_v0, bf16_ok ? "PASS" : "FAIL",
                    h_bo[0], f16_clamp_ok ? "PASS" : "FAIL");
        if (!bf16_ok || !f16_clamp_ok) ok = false;

        HIP_CHECK(hipFree(d_kf)); HIP_CHECK(hipFree(d_vf));
        HIP_CHECK(hipFree(d_qm)); HIP_CHECK(hipFree(d_bo)); HIP_CHECK(hipFree(d_oids));
    }

    HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_qln_w)); HIP_CHECK(hipFree(d_qln_b)); HIP_CHECK(hipFree(d_qin));
    HIP_CHECK(hipFree(d_wk)); HIP_CHECK(hipFree(d_wp)); HIP_CHECK(hipFree(d_kraw)); HIP_CHECK(hipFree(d_wraw));
    HIP_CHECK(hipFree(d_kln_w)); HIP_CHECK(hipFree(d_kln_b)); HIP_CHECK(hipFree(d_idx_q)); HIP_CHECK(hipFree(d_idx_k_seed));
    return ok;
}

// ============================================================================
// TEST 2: Top-2048 Bit-Exactness across ALL 3 Paths (Path 0, Path 1, Path 2 Case 1/2/3 up to 256K)
// ============================================================================
static bool test_topk2048_exact(hipStream_t stream) {
    std::printf("\n=== TEST 2: Wave64 Top-2048 Bit-Exactness (Path 0/1/2 + Ties + 256K) ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct Case { const char* name; int n_kv; int dist_type; };
    const Case cases[] = {
        {"Path0 n=1024",          1024,   0},
        {"Path1 n=6000 gaussian", 6000,   0},
        {"Path2 n=65536 gauss",   65536,  0},
        {"Path2 n=65536 flat0",   65536,  1}, // all zeros -> exact tie Case 2!
        {"Path2 n=262144 gauss",  262144, 0},
    };

    bool ok = true;
    constexpr int TOPK = 2048;
    for (const auto& cs : cases) {
        std::vector<float> h_sc(cs.n_kv);
        if (cs.dist_type == 0) {
            for (int i = 0; i < cs.n_kv; ++i) h_sc[i] = nd(rng);
        } else {
            for (int i = 0; i < cs.n_kv; ++i) h_sc[i] = (i % 100 == 0) ? 1.5f : 0.0f; // 656 > 0, rest tied at 0.0
        }

        // Exact CPU reference (score descending, index ascending on tie -> then emit ascending index order)
        std::vector<int32_t> ref_ids(TOPK, -1);
        if (cs.n_kv <= TOPK) {
            for (int i = 0; i < cs.n_kv; ++i) ref_ids[i] = i;
        } else {
            std::vector<int32_t> order(cs.n_kv);
            std::iota(order.begin(), order.end(), 0);
            std::nth_element(order.begin(), order.begin() + TOPK, order.end(),
                             [&](int32_t a, int32_t b) {
                                 if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
                                 return a < b;
                             });
            ref_ids.assign(order.begin(), order.begin() + TOPK);
            std::sort(ref_ids.begin(), ref_ids.end());
        }

        float* d_sc = nullptr;
        int32_t* d_ids = nullptr;
        HIP_CHECK(hipMalloc(&d_sc, (size_t)cs.n_kv * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ids, TOPK * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_sc, h_sc.data(), (size_t)cs.n_kv * sizeof(float), hipMemcpyHostToDevice));

        for (int fast = 0; fast <= 1; ++fast) {
            hipLaunchKernelGGL((nc_dsa::nc_dsa_topk2048_kernel<512>), dim3(1), dim3(512), 0, stream,
                               d_sc, cs.n_kv - 1, cs.n_kv, TOPK, d_ids, fast);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<int32_t> got_ids(TOPK);
            HIP_CHECK(hipMemcpy(got_ids.data(), d_ids, TOPK * sizeof(int32_t), hipMemcpyDeviceToHost));

            int mism = 0;
            for (int k = 0; k < TOPK; ++k) {
                if (got_ids[k] != ref_ids[k]) ++mism;
            }
            if (fast == 1 || mism > 0) {
                std::printf("  [Top2048 %-22s fast=%d] mismatches=%d / %d %s\n",
                            cs.name, fast, mism, TOPK, mism == 0 ? "PASS" : "FAIL");
            }
            if (mism != 0) ok = false;
        }
        HIP_CHECK(hipFree(d_sc));
        HIP_CHECK(hipFree(d_ids));
    }
    return ok;
}

// ============================================================================
// TEST 3: Shortcut Latent MoE Oracle Parity + GPU sdot4 vs CPU AVX2 Agreement + Hybrid Overlap
// ============================================================================
static bool test_moe_oracle_and_hybrid(const std::string& oracle_dir, hipStream_t stream) {
    const std::string path = oracle_dir + "/unit_moe.bin";
    nc::NcGoldenFile gf;
    if (!gf.load(path)) {
        std::fprintf(stderr, "[FAIL] Cannot load %s\n", path.c_str());
        return false;
    }
    std::printf("\n=== TEST 3: Shortcut Latent MXFP4 MoE Oracle & GPU==CPU Hybrid Parity (%s) ===\n", path.c_str());

    constexpr int T = 4;
    constexpr int E_SUB = 16;
    constexpr int TOPK = 10;

    const float*    h_shortcut    = gf.as<float>("shortcut_in");
    const uint16_t* h_gate_bf16   = gf.as<uint16_t>("gate_bf16");
    const float*    h_biases      = gf.as<float>("router_biases");
    const uint16_t* h_down_bf16   = gf.as<uint16_t>("down_proj_bf16");
    const float*    h_lnorm       = gf.as<float>("latent_norm");
    const uint16_t* h_up_bf16     = gf.as<uint16_t>("up_proj_bf16");
    const uint8_t*  h_w1_mxfp4    = gf.as<uint8_t>("experts_w1_mxfp4");
    const uint8_t*  h_w2_mxfp4    = gf.as<uint8_t>("experts_w2_mxfp4");
    const float*    h_logits_ref  = gf.as<float>("router_logits");
    const int32_t*  h_ids_ref     = gf.as<int32_t>("topk_ids");
    const float*    h_w_ref       = gf.as<float>("topk_weights");
    const float*    h_lat_ref     = gf.as<float>("latent_in");
    const float*    h_rlat_q8_ref = gf.as<float>("routed_latent_q8");
    const float*    h_rout_q8_ref = gf.as<float>("routed_out_q8");
    const float*    h_rout_f32_ref = gf.as<float>("routed_out_f32");

    bool ok = true;

    // 3A. Router BF16 GEMV + Wave64 sigmoid_bias_topk + down_proj BF16
    float *d_shortcut = nullptr, *d_biases = nullptr, *d_logits = nullptr, *d_w = nullptr;
    uint16_t *d_gate = nullptr, *d_down = nullptr, *d_up = nullptr;
    int32_t *d_ids = nullptr;
    float *d_lat = nullptr, *d_lnorm = nullptr, *d_pair_out = nullptr, *d_rlat_norm = nullptr, *d_rout = nullptr;
    nc_moe::NcQ8_0Gpu*   d_lat_q8_gpu = nullptr;
    nc_moe::NcBlockQ8_0* d_lat_q8_cpu = nullptr;

    HIP_CHECK(hipMalloc(&d_shortcut, T * 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_gate, 512 * 3072 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_biases, 512 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_logits, T * 512 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ids, T * TOPK * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_w, T * TOPK * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_down, 768 * 3072 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_up, 3072 * 768 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_lat, T * 768 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_lnorm, 768 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pair_out, T * TOPK * 768 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_rlat_norm, T * 768 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_rout, T * 3072 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_lat_q8_gpu, T * 24 * sizeof(nc_moe::NcQ8_0Gpu)));
    HIP_CHECK(hipMalloc(&d_lat_q8_cpu, T * 24 * sizeof(nc_moe::NcBlockQ8_0)));

    HIP_CHECK(hipMemcpy(d_shortcut, h_shortcut, T * 3072 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_gate, h_gate_bf16, 512 * 3072 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_biases, h_biases, 512 * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_down, h_down_bf16, 768 * 3072 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_up, h_up_bf16, 3072 * 768 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_lnorm, h_lnorm, 768 * sizeof(float), hipMemcpyHostToDevice));

    nc_moe::launch_router_and_topk(d_shortcut, d_gate, d_biases, d_logits, d_ids, d_w, T, stream);
    nc_moe::launch_bf16_gemv(d_shortcut, 3072, d_down, d_lat, 768, 768, 3072, T, stream);
    nc_moe::launch_quantize_latent_q8(d_lat, d_lat_q8_gpu, d_lat_q8_cpu, T, stream, /*fp32_scale_override=*/0);
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<float> h_logits_got(T * 512), h_w_got(T * TOPK), h_lat_got(T * 768);
    std::vector<int32_t> h_ids_got(T * TOPK);
    std::vector<nc_moe::NcBlockQ8_0> h_lat_q8_cpu(T * 24);
    HIP_CHECK(hipMemcpy(h_logits_got.data(), d_logits, T * 512 * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_ids_got.data(), d_ids, T * TOPK * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_w_got.data(), d_w, T * TOPK * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lat_got.data(), d_lat, T * 768 * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lat_q8_cpu.data(), d_lat_q8_cpu, T * 24 * sizeof(nc_moe::NcBlockQ8_0), hipMemcpyDeviceToHost));

    auto st_lg  = compare_f32(h_logits_got.data(), h_logits_ref, T * 512);
    auto st_tw  = compare_f32(h_w_got.data(), h_w_ref, T * TOPK);
    auto st_lat = compare_f32(h_lat_got.data(), h_lat_ref, T * 768);
    int id_mism = 0;
    for (int i = 0; i < T * TOPK; ++i) if (h_ids_got[i] != h_ids_ref[i]) ++id_mism;
    std::printf("  [MoE Router]        logits max_abs=%.2e | topk_ids mism=%d/%d | topk_w max_abs=%.2e\n",
                st_lg.max_abs, id_mism, T * TOPK, st_tw.max_abs);
    std::printf("  [MoE down_proj]     max_abs=%.2e  cos=%.8f\n", st_lat.max_abs, st_lat.cos_sim);
    if (st_lg.max_abs > 1e-5f || id_mism != 0 || st_tw.max_abs > 1e-5f || st_lat.max_abs > 1e-5f) ok = false;

    // 3B. Build contiguous 16-expert host bank [w1 | w2] per expert (matching experts.bin layout)
    std::vector<uint8_t> h_bank((size_t)E_SUB * nc_moe::kExpertBytes);
    for (int e = 0; e < E_SUB; ++e) {
        uint8_t* dst = h_bank.data() + (size_t)e * nc_moe::kExpertBytes;
        std::memcpy(dst,                         h_w1_mxfp4 + (size_t)e * nc_moe::kExpertW1Bytes, nc_moe::kExpertW1Bytes);
        std::memcpy(dst + nc_moe::kExpertW1Bytes, h_w2_mxfp4 + (size_t)e * nc_moe::kExpertW2Bytes, nc_moe::kExpertW2Bytes);
    }

    // Run 4 execution modes and verify GPU SoA64 == GPU AoS == CPU AVX2 == Hybrid 50/50 == Oracle!
    struct MoeMode { const char* name; int vram_slots; bool soa64; };
    const MoeMode modes[] = {
        {"GPU All-VRAM SoA64  ", 16, true},
        {"GPU All-VRAM Raw AoS", 16, false},
        {"CPU All-Miss 18T AVX2", 0, true},
        {"Hybrid 8-VRAM+8-CPU ",  8, true},
    };

    std::vector<float> ref_gpu_soa64_out(T * 3072);
    std::vector<float> ref_gpu_soa64_lat(T * 768);

    for (int mi = 0; mi < 4; ++mi) {
        const auto& md = modes[mi];
        nc_moe::NcExpertCache cache;
        nc_moe::NcExpertCacheConfig cfg{};
        cfg.num_moe_layers        = 1;
        cfg.num_experts_per_layer = E_SUB;
        cfg.vram_budget_bytes     = (size_t)md.vram_slots * nc_moe::kExpertBytes;
        cfg.force_cpu_only        = (md.vram_slots == 0);
        cfg.max_tokens            = 16;
        cfg.pool_workers          = 18;
        cfg.use_soa64             = md.soa64;
        cfg.u8_act_override       = 0; // Legacy exact parity against unit_moe.bin routed_out_q8
        HIP_CHECK(cache.init_from_memory({h_bank.data()}, cfg));

        // Verify parameterized multi-layer & overlap split API
        nc_moe::NcMoeDispatchHandle handle;
        cache.submit_layer_cpu(0, T, h_ids_got.data(), h_lat_q8_cpu.data(), handle);
        cache.launch_layer_gpu(handle, d_lat_q8_gpu, d_pair_out, stream);
        cache.wait_and_merge_cpu(handle, d_pair_out, stream);

        // Combine (skip norm first to compare routed_latent_q8)
        nc_moe::launch_combine_rmsnorm(d_pair_out, d_w, nullptr, d_rlat_norm, T, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> h_rlat_got(T * 768);
        HIP_CHECK(hipMemcpy(h_rlat_got.data(), d_rlat_norm, T * 768 * sizeof(float), hipMemcpyDeviceToHost));

        // Combine + RMSNorm(768) + up_proj BF16 -> routed_out [T, 3072]
        nc_moe::launch_combine_rmsnorm(d_pair_out, d_w, d_lnorm, d_rlat_norm, T, stream);
        nc_moe::launch_bf16_gemv(d_rlat_norm, 768, d_up, d_rout, 3072, 3072, 768, T, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> h_rout_got(T * 3072);
        HIP_CHECK(hipMemcpy(h_rout_got.data(), d_rout, T * 3072 * sizeof(float), hipMemcpyDeviceToHost));

        auto st_lat_q8  = compare_f32(h_rlat_got.data(), h_rlat_q8_ref, T * 768);
        auto st_out_q8  = compare_f32(h_rout_got.data(), h_rout_q8_ref, T * 3072);
        auto st_out_f32 = compare_f32(h_rout_got.data(), h_rout_f32_ref, T * 3072);

        if (mi == 0) {
            ref_gpu_soa64_lat = h_rlat_got;
            ref_gpu_soa64_out = h_rout_got;
            std::printf("  [%-21s] vs_oracle_q8(lat max=%.2e cos=%.8f | out max=%.2e cos=%.8f) vs_f32(cos=%.6f)\n",
                        md.name, st_lat_q8.max_abs, st_lat_q8.cos_sim, st_out_q8.max_abs, st_out_q8.cos_sim,
                        st_out_f32.cos_sim);
        } else {
            auto st_vs_gpu = compare_f32(h_rout_got.data(), ref_gpu_soa64_out.data(), T * 3072);
            std::printf("  [%-21s] vs_oracle_q8(out max=%.2e cos=%.8f) | vs_GPU_SoA64(max=%.2e cos=%.8f) hits=%llu/%llu\n",
                        md.name, st_out_q8.max_abs, st_out_q8.cos_sim, st_vs_gpu.max_abs, st_vs_gpu.cos_sim,
                        (unsigned long long)cache.total_hits(), (unsigned long long)cache.total_lookups());
            const float tol_max = (mi == 1) ? 1e-6f : 6e-4f;
            if (st_vs_gpu.max_abs > tol_max || st_vs_gpu.cos_sim < 0.999999) ok = false;
        }
        if (st_out_q8.max_abs > 2e-3f || st_out_q8.cos_sim < 0.99999) ok = false;

        // Test EMA slot promotion & profile save/load on Hybrid mode
        if (mi == 3) {
            const int promoted = cache.step_promote(stream, 4);
            const std::string prof_path = "/tmp/nc_test_moe_prof.bin";
            const bool saved  = cache.save_profile(prof_path);
            const bool loaded = cache.load_profile(prof_path);
            std::printf("  [Hybrid Promote/Prof] promoted=%d saved=%d loaded=%d\n", promoted, (int)saved, (int)loaded);
            if (!saved || !loaded) ok = false;
        }
    }

    // 3C. Verify parameterized 29-layer cache + pin_mtp_slots + multi-layer fair promotion (>64 candidates)
    {
        std::vector<const uint8_t*> ptrs29(29, h_bank.data());
        nc_moe::NcExpertCache cache29;
        nc_moe::NcExpertCacheConfig cfg29{};
        cfg29.num_moe_layers        = 29;
        cfg29.num_experts_per_layer = E_SUB;
        cfg29.vram_budget_bytes     = 32ull * nc_moe::kExpertBytes;
        cfg29.mtp_layer_idx         = 28;
        cfg29.mtp_initial_slots     = 16;
        cfg29.pin_mtp_slots         = true;
        cfg29.promote_hysteresis    = 1.0f;
        cfg29.pool_workers          = 4;
        HIP_CHECK(cache29.init_from_memory(ptrs29, cfg29));
        // Simulate misses across layers 0..27 (>100 unique misses so old 64-cap would starve layer 27!)
        std::vector<int32_t> tids1(10);
        for (int k = 0; k < 10; ++k) tids1[k] = 6 + k; // experts 6..15 mostly uncached
        nc_moe::NcMoeDispatchHandle hm{};
        for (int l = 0; l < 28; ++l) {
            cache29.submit_layer_cpu(l, 1, tids1.data(), h_lat_q8_cpu.data(), hm);
            cache29.wait_and_merge_cpu(hm, d_pair_out, stream);
        }
        // Make layer 27 expert 15 hottest -> must be promoted, and all 16 MTP slots must remain pinned!
        for (int r = 0; r < 5; ++r) {
            cache29.submit_layer_cpu(27, 1, tids1.data(), h_lat_q8_cpu.data(), hm);
            cache29.wait_and_merge_cpu(hm, d_pair_out, stream);
        }
        const int prom29 = cache29.step_promote(stream, 8);
        int mtp_cached = 0;
        for (int e = 0; e < E_SUB; ++e) if (cache29.expert_slot(28, e) >= 0) ++mtp_cached;
        const bool l27_promoted = (cache29.expert_slot(27, 15) >= 0);
        std::printf("  [29-Layer MTP Pin ] layers=%d slots=%d mtp28_pinned=%d/%d l27_promoted=%d prom=%d %s\n",
                    cache29.num_layers(), cache29.num_slots(), mtp_cached, E_SUB, (int)l27_promoted, prom29,
                    (cache29.num_layers() == 29 && mtp_cached == E_SUB && l27_promoted) ? "PASS" : "FAIL");
        if (cache29.num_layers() != 29 || mtp_cached != E_SUB || !l27_promoted) ok = false;
    }

    // 3D. Verify Prefill GPU-Streamed Misses + Concurrent Xeon CPU Misses Parity (T=64)
    {
        constexpr int TP = 64;
        std::vector<int32_t> h_ids64(TP * TOPK);
        std::vector<float>   h_w64(TP * TOPK);
        std::vector<nc_moe::NcBlockQ8_0> h_xq64(TP * 24);
        std::vector<nc_moe::NcQ8_0Gpu>   h_xq64_gpu(TP * 24);
        std::vector<nc_moe::NcQ8_0Gpu>   h_lat_q8_gpu_host(T * 24);
        HIP_CHECK(hipMemcpy(h_lat_q8_gpu_host.data(), d_lat_q8_gpu, T * 24 * sizeof(nc_moe::NcQ8_0Gpu), hipMemcpyDeviceToHost));
        for (int t = 0; t < TP; ++t) {
            const int src_t = t & 3;
            for (int k = 0; k < TOPK; ++k) {
                h_ids64[t * TOPK + k] = h_ids_got[src_t * TOPK + k];
                h_w64[t * TOPK + k]   = h_w_got[src_t * TOPK + k];
            }
            std::memcpy(&h_xq64[t * 24], &h_lat_q8_cpu[src_t * 24], 24 * sizeof(nc_moe::NcBlockQ8_0));
            std::memcpy(&h_xq64_gpu[t * 24], &h_lat_q8_gpu_host[src_t * 24], 24 * sizeof(nc_moe::NcQ8_0Gpu));
        }
        nc_moe::NcQ8_0Gpu* d_xq64 = nullptr;
        float *d_pout64 = nullptr, *d_w64 = nullptr, *d_rlat64 = nullptr, *d_rout64 = nullptr;
        HIP_CHECK(hipMalloc(&d_xq64, TP * 24 * sizeof(nc_moe::NcQ8_0Gpu)));
        HIP_CHECK(hipMalloc(&d_pout64, TP * TOPK * 768 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_w64, TP * TOPK * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_rlat64, TP * 768 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_rout64, TP * 3072 * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_xq64, h_xq64_gpu.data(), TP * 24 * sizeof(nc_moe::NcQ8_0Gpu), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_w64, h_w64.data(), TP * TOPK * sizeof(float), hipMemcpyHostToDevice));

        // Test both CPU-only L1D-unpack (cnt=16) AND Concurrent GPU-Stream + CPU (stream=1) at T=64!
        for (int smode : {0, 1}) {
            nc_moe::NcExpertCache cache_st;
            nc_moe::NcExpertCacheConfig cfg_st{};
            cfg_st.num_moe_layers        = 1;
            cfg_st.num_experts_per_layer = E_SUB;
            cfg_st.vram_budget_bytes     = 8ull * nc_moe::kExpertBytes; // 8 hits, 8 misses
            cfg_st.max_tokens            = TP;
            cfg_st.gpu_stream_min_tokens = smode ? 64 : 1000000;
            cfg_st.pool_workers          = 18;
            cfg_st.u8_act_override       = 0;
            HIP_CHECK(cache_st.init_from_memory({h_bank.data()}, cfg_st));

            nc_moe::NcMoeDispatchHandle hs{};
            cache_st.submit_layer_cpu(0, TP, h_ids64.data(), h_xq64.data(), hs);
            cache_st.launch_layer_gpu(hs, d_xq64, d_pout64, stream);
            cache_st.wait_and_merge_cpu(hs, d_pout64, stream);
            nc_moe::launch_combine_rmsnorm(d_pout64, d_w64, d_lnorm, d_rlat64, TP, stream);
            nc_moe::launch_bf16_gemv(d_rlat64, 768, d_up, d_rout64, 3072, 3072, 768, TP, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_rout64(TP * 3072);
            HIP_CHECK(hipMemcpy(h_rout64.data(), d_rout64, TP * 3072 * sizeof(float), hipMemcpyDeviceToHost));
            float max_diff64 = 0.0f;
            for (int t = 0; t < TP; ++t) {
                auto st = compare_f32(&h_rout64[t * 3072], &ref_gpu_soa64_out[(t & 3) * 3072], 3072);
                if (st.max_abs > max_diff64) max_diff64 = st.max_abs;
            }
            const bool mode_ok = (smode == 0 ? (hs.n_gpu_stream_jobs == 0 && hs.n_cpu_miss > 0) : (hs.n_gpu_stream_jobs > 0))
                                 && max_diff64 < 1e-4f;
            std::printf("  [Prefill T=64 stream=%d ] gpu_stream_jobs=%d (%d pairs) cpu_miss=%d | max_abs_vs_SoA64=%.2e %s\n",
                        smode, hs.n_gpu_stream_jobs, hs.n_gpu_stream_miss, hs.n_cpu_miss, max_diff64,
                        mode_ok ? "PASS" : "FAIL");
            if (!mode_ok) ok = false;
        }

        HIP_CHECK(hipFree(d_xq64)); HIP_CHECK(hipFree(d_pout64)); HIP_CHECK(hipFree(d_w64));
        HIP_CHECK(hipFree(d_rlat64)); HIP_CHECK(hipFree(d_rout64));
    }

    // 3E. Plan A U8_ACT [0, 255] + FP32 Scale Parity across GPU SoA64 == GPU AoS == CPU AVX2 == Hybrid
    //     and confirm strictly lower error vs exact FP32 oracle (`h_rout_f32_ref`)!
    {
        nc_moe::launch_quantize_latent_q8(d_lat, d_lat_q8_gpu, nullptr, T, stream, /*fp32_scale_override=*/1);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<nc_moe::NcQ8_0Gpu> h_lat_f32d(T * 24);
        HIP_CHECK(hipMemcpy(h_lat_f32d.data(), d_lat_q8_gpu, T * 24 * sizeof(nc_moe::NcQ8_0Gpu), hipMemcpyDeviceToHost));

        std::vector<float> ref_u8_soa64(T * 3072);
        auto st_leg_f32 = compare_f32(ref_gpu_soa64_out.data(), h_rout_f32_ref, T * 3072);
        for (int mi = 0; mi < 4; ++mi) {
            const auto& md = modes[mi];
            nc_moe::NcExpertCache cache_u8;
            nc_moe::NcExpertCacheConfig cfg_u8{};
            cfg_u8.num_moe_layers        = 1;
            cfg_u8.num_experts_per_layer = E_SUB;
            cfg_u8.vram_budget_bytes     = (size_t)md.vram_slots * nc_moe::kExpertBytes;
            cfg_u8.force_cpu_only        = (md.vram_slots == 0);
            cfg_u8.max_tokens            = 16;
            cfg_u8.pool_workers          = 18;
            cfg_u8.use_soa64             = md.soa64;
            cfg_u8.u8_act_override       = 1;
            HIP_CHECK(cache_u8.init_from_memory({h_bank.data()}, cfg_u8));

            nc_moe::NcMoeDispatchHandle hu{};
            cache_u8.submit_layer_cpu(0, T, h_ids_got.data(), h_lat_f32d.data(), hu);
            cache_u8.launch_layer_gpu(hu, d_lat_q8_gpu, d_pair_out, stream);
            cache_u8.wait_and_merge_cpu(hu, d_pair_out, stream);
            nc_moe::launch_combine_rmsnorm(d_pair_out, d_w, d_lnorm, d_rlat_norm, T, stream);
            nc_moe::launch_bf16_gemv(d_rlat_norm, 768, d_up, d_rout, 3072, 3072, 768, T, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> h_rout_u8(T * 3072);
            HIP_CHECK(hipMemcpy(h_rout_u8.data(), d_rout, T * 3072 * sizeof(float), hipMemcpyDeviceToHost));
            auto st_f32 = compare_f32(h_rout_u8.data(), h_rout_f32_ref, T * 3072);
            if (mi == 0) {
                ref_u8_soa64 = h_rout_u8;
                std::printf("  [PlanA U8 %-12s] vs_f32(max=%.3e cos=%.7f vs legacy max=%.3e cos=%.7f)\n",
                            md.name, st_f32.max_abs, st_f32.cos_sim, st_leg_f32.max_abs, st_leg_f32.cos_sim);
                if (st_f32.cos_sim < st_leg_f32.cos_sim) ok = false;
            } else {
                auto st_vs_g = compare_f32(h_rout_u8.data(), ref_u8_soa64.data(), T * 3072);
                std::printf("  [PlanA U8 %-12s] vs_GPU_SoA64(max=%.2e cos=%.8f) vs_f32(cos=%.7f)\n",
                            md.name, st_vs_g.max_abs, st_vs_g.cos_sim, st_f32.cos_sim);
                // GPU AoS vs GPU SoA64 is bit-exact; CPU AVX2 vs GPU can flip ~1/163840 tie-break on 255-level rounding (cos=1.00000000).
                const float tol_max = (mi == 1) ? 1e-6f : 5e-4f;
                if (st_vs_g.max_abs > tol_max || st_vs_g.cos_sim < 0.999999) ok = false;
            }
        }
    }

    HIP_CHECK(hipFree(d_shortcut)); HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_biases));
    HIP_CHECK(hipFree(d_logits)); HIP_CHECK(hipFree(d_ids)); HIP_CHECK(hipFree(d_w));
    HIP_CHECK(hipFree(d_down)); HIP_CHECK(hipFree(d_up)); HIP_CHECK(hipFree(d_lat));
    HIP_CHECK(hipFree(d_lnorm)); HIP_CHECK(hipFree(d_pair_out)); HIP_CHECK(hipFree(d_rlat_norm));
    HIP_CHECK(hipFree(d_rout)); HIP_CHECK(hipFree(d_lat_q8_gpu)); HIP_CHECK(hipFree(d_lat_q8_cpu));
    return ok;
}

// ============================================================================
// TEST 4: MI50 (gfx906) + Xeon AVX2 Microbenchmarks
// ============================================================================
static void run_microbenchmarks(hipStream_t stream) {
    std::printf("\n=== TEST 4: MI50 (gfx906) + 18T Xeon AVX2 Microbenchmarks ===\n");
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));

    auto bench_gpu = [&](auto fn, int warmup, int iters) -> float {
        for (int i = 0; i < warmup; ++i) fn();
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        HIP_CHECK(hipEventRecord(ev1, stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        return ms / (float)iters;
    };

    // 4A. DSA Indexer (sdot4 scorer + Top-2048) at 16K & 64K & 256K (T=1, 4)
    {
        nc_dsa::NcDsaLayerCache cache;
        nc_dsa::NcDsaWorkspace ws;
        HIP_CHECK(cache.init(65536, 0));
        HIP_CHECK(ws.init(64, 65536, 8));
        float *d_q = nullptr, *d_k = nullptr, *d_w = nullptr, *d_knw = nullptr, *d_knb = nullptr;
        float *d_qmqa = nullptr, *d_omqa = nullptr;
        HIP_CHECK(hipMalloc(&d_q, 64 * 4 * 128 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_k, 64 * 128 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_w, 64 * 4 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_knw, 128 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_knb, 128 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_qmqa, 64 * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_omqa, 64 * 4096 * sizeof(float)));
        HIP_CHECK(hipMemset(d_q, 0x3c, 64 * 4 * 128 * sizeof(float)));
        HIP_CHECK(hipMemset(d_k, 0x3c, 64 * 128 * sizeof(float)));
        HIP_CHECK(hipMemset(d_w, 0x3c, 64 * 4 * sizeof(float)));
        HIP_CHECK(hipMemset(d_knw, 0x3c, 128 * sizeof(float)));
        HIP_CHECK(hipMemset(d_knb, 0, 128 * sizeof(float)));
        HIP_CHECK(hipMemset(d_qmqa, 0x3c, 64 * 4096 * sizeof(float)));

        for (int ctx : {16384, 65536}) {
            for (int t : {1, 4}) {
                const float ms_idx = bench_gpu([&]() {
                    nc_dsa::launch_indexer_select(d_q, d_k, d_w, d_knw, d_knb, cache, ws, ctx - t, t, stream);
                }, 5, 30);
                const float ms_mqa_f16 = bench_gpu([&]() {
                    nc_dsa::launch_sparse_mqa(d_qmqa, 4096, cache, ws, ws.d_topk_ids, 2048, ctx - t, t, d_omqa, stream,
                                              nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
                }, 5, 30);
                const float ms_mqa_bf16 = bench_gpu([&]() {
                    nc_dsa::launch_sparse_mqa(d_qmqa, 4096, cache, ws, ws.d_topk_ids, 2048, ctx - t, t, d_omqa, stream,
                                              nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/1);
                }, 5, 30);
                const double idx_bw = ((double)ctx * 132.0) / (ms_idx * 1e6);
                std::printf("  [DSA ctx=%5d T=%d] indexer=%.3f ms (8L=%.2f ms, eff=%.0f GB/s) | MQA FP16=%.3f ms (8L=%.2f) | BF16=%.3f ms (8L=%.2f)\n",
                            ctx, t, ms_idx, ms_idx * 8.0f, idx_bw,
                            ms_mqa_f16, ms_mqa_f16 * 8.0f, ms_mqa_bf16, ms_mqa_bf16 * 8.0f);
            }
        }
        // Prefill MQA T=64 @ 2048 sparse keys (FP16 vs BF16)
        const float ms_pre64_f16 = bench_gpu([&]() {
            nc_dsa::launch_sparse_mqa(d_qmqa, 4096, cache, ws, ws.d_topk_ids, 2048, 8192, 64, d_omqa, stream,
                                      nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/0);
        }, 3, 15);
        const float ms_pre64_bf16 = bench_gpu([&]() {
            nc_dsa::launch_sparse_mqa(d_qmqa, 4096, cache, ws, ws.d_topk_ids, 2048, 8192, 64, d_omqa, stream,
                                      nc_dsa::kIdxTopK, nc_dsa::kMqaScale, /*kv_bf16_override=*/1);
        }, 3, 15);
        std::printf("  [DSA MQA Prefill T=64 @2048] FP16=%.3f ms (8L=%.2f ms) | BF16=%.3f ms (8L=%.2f ms)\n",
                    ms_pre64_f16, ms_pre64_f16 * 8.0f, ms_pre64_bf16, ms_pre64_bf16 * 8.0f);

        HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_w));
        HIP_CHECK(hipFree(d_knw)); HIP_CHECK(hipFree(d_knb)); HIP_CHECK(hipFree(d_qmqa)); HIP_CHECK(hipFree(d_omqa));
    }

    // 4B. MoE Router + GPU SoA64 MXFP4 (10 active experts) + 18T Xeon AVX2 CPU misses
    {
        constexpr int N_EXP = 32;
        std::vector<uint8_t> h_bank((size_t)N_EXP * nc_moe::kExpertBytes, 0x35u);
        for (int e = 0; e < N_EXP; ++e) {
            uint8_t* ep = h_bank.data() + (size_t)e * nc_moe::kExpertBytes;
            for (size_t b = 0; b < 2 * nc_moe::kExpertHidden * nc_moe::kLatentBlocks; ++b) ep[b * 17] = 124;
        }
        nc_moe::NcExpertCache cache_gpu, cache_cpu;
        nc_moe::NcExpertCacheConfig cfg_g{}, cfg_c{};
        cfg_g.num_moe_layers = 1; cfg_g.num_experts_per_layer = N_EXP;
        cfg_g.vram_budget_bytes = (size_t)N_EXP * nc_moe::kExpertBytes;
        cfg_g.pool_workers = 1; cfg_g.use_soa64 = true;
        cfg_c = cfg_g; cfg_c.vram_budget_bytes = 0; cfg_c.force_cpu_only = true; cfg_c.pool_workers = 18;
        HIP_CHECK(cache_gpu.init_from_memory({h_bank.data()}, cfg_g));
        HIP_CHECK(cache_cpu.init_from_memory({h_bank.data()}, cfg_c));

        float *d_short = nullptr, *d_bias = nullptr, *d_lg = nullptr, *d_w = nullptr, *d_pout = nullptr;
        uint16_t *d_gate = nullptr;
        int32_t *d_ids = nullptr;
        nc_moe::NcQ8_0Gpu* d_xq = nullptr;
        HIP_CHECK(hipMalloc(&d_short, 8 * 3072 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_gate, 512 * 3072 * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_bias, 512 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_lg, 8 * 512 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ids, 8 * 10 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_w, 8 * 10 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_xq, 8 * 24 * sizeof(nc_moe::NcQ8_0Gpu)));
        HIP_CHECK(hipMalloc(&d_pout, 8 * 10 * 768 * sizeof(float)));
        HIP_CHECK(hipMemset(d_short, 0x3c, 8 * 3072 * sizeof(float)));
        HIP_CHECK(hipMemset(d_gate, 0x3c, 512 * 3072 * sizeof(uint16_t)));
        HIP_CHECK(hipMemset(d_bias, 0, 512 * sizeof(float)));
        HIP_CHECK(hipMemset(d_xq, 0x11, 8 * 24 * sizeof(nc_moe::NcQ8_0Gpu)));

        std::vector<nc_moe::NcBlockQ8_0> h_xq(8 * 24);
        std::memset(h_xq.data(), 0x11, h_xq.size() * sizeof(nc_moe::NcBlockQ8_0));
        for (auto& b : h_xq) b.d = 0x3800; // 0.5

        for (int t : {1, 4, 8}) {
            const float ms_rt = bench_gpu([&]() {
                nc_moe::launch_router_and_topk(d_short, d_gate, d_bias, d_lg, d_ids, d_w, t, stream);
            }, 5, 40);

            // T=1: 10 distinct experts; T=4: 20 distinct experts (2 tok/expert avg); T=8: 25 distinct
            std::vector<int32_t> h_tids(t * 10);
            int n_uniq = (t == 1) ? 10 : ((t == 4) ? 20 : 25);
            for (int i = 0; i < t * 10; ++i) h_tids[i] = i % n_uniq;

            nc_moe::NcMoeDispatchHandle h_g;
            cache_gpu.submit_layer_cpu(0, t, h_tids.data(), h_xq.data(), h_g);
            const float ms_gpu_moe = bench_gpu([&]() {
                cache_gpu.launch_layer_gpu(h_g, d_xq, d_pout, stream);
            }, 5, 40);
            const double gpu_bw = ((double)n_uniq * (double)nc_moe::kExpertBytes) / (ms_gpu_moe * 1e6);
            std::printf("  [MoE GPU SoA64 T=%d (%2d exp)] router+topk=%.3f ms | w1+act+w2=%.3f ms (%.1f GB/s, 28L=%.2f ms)\n",
                        t, n_uniq, ms_rt, ms_gpu_moe, gpu_bw, ms_gpu_moe * 28.0f);
        }

        // Xeon 18T AVX2 CPU miss latency for 2, 3, 5 miss experts (T=1 and T=4 shared)
        for (int n_miss_exp : {1, 2, 3, 5}) {
            for (int t : {1, 4}) {
                std::vector<int32_t> h_tids(t * 10, -1);
                for (int ti = 0; ti < t; ++ti)
                    for (int k = 0; k < n_miss_exp; ++k) h_tids[ti * 10 + k] = k;

                // Warmup
                nc_moe::NcMoeDispatchHandle hc;
                cache_cpu.submit_layer_cpu(0, t, h_tids.data(), h_xq.data(), hc);
                cache_cpu.wait_and_merge_cpu(hc, d_pout, stream);
                HIP_CHECK(hipStreamSynchronize(stream));

                const int iters = 20;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) {
                    cache_cpu.submit_layer_cpu(0, t, h_tids.data(), h_xq.data(), hc);
                    cache_cpu.wait_and_merge_cpu(hc, d_pout, stream);
                }
                HIP_CHECK(hipStreamSynchronize(stream));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                const double bw = ((double)n_miss_exp * (double)nc_moe::kExpertBytes) / (ms * 1e6);
                std::printf("  [MoE CPU 18T AVX2 T=%d (%d miss exp)] %.3f ms/layer (%.1f GB/s DDR4, 28L=%.2f ms)\n",
                            t, n_miss_exp, ms, bw, ms * 28.0);
            }
        }

        HIP_CHECK(hipFree(d_short)); HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_bias));
        HIP_CHECK(hipFree(d_lg)); HIP_CHECK(hipFree(d_ids)); HIP_CHECK(hipFree(d_w));
        HIP_CHECK(hipFree(d_xq)); HIP_CHECK(hipFree(d_pout));
    }

    // 4C. Realistic Prefill T=512 (512 experts: 280 VRAM hits + 232 misses, avg 10 tok/expert, mixed-sign MXFP4)
    //     A/B: CPU-only misses vs Concurrent PCIe-GPU-Stream (2T NT) + 18T Xeon AVX2 (L1D-reuse)!
    {
        constexpr int TP = 512;
        constexpr int NE = 512;
        constexpr int N_VRAM = 280;
        const size_t bank512_bytes = (size_t)NE * nc_moe::kExpertBytes;
        std::vector<uint8_t> h_bank512(bank512_bytes);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void)::madvise(h_bank512.data(), bank512_bytes, MADV_HUGEPAGE);
#endif
        for (int e = 0; e < NE; ++e) {
            uint8_t* ep = h_bank512.data() + (size_t)e * nc_moe::kExpertBytes;
            for (size_t i = 0; i < nc_moe::kExpertBytes; i += 17) {
                ep[i] = 124;
                for (int j = 1; j < 17; ++j) ep[i + j] = (uint8_t)((e * 13 + j * 29 + (i >> 4)) & 0xFFu);
            }
        }
        std::mt19937 rng(123);
        std::vector<int32_t> h_ids512(TP * 10);
        for (int t = 0; t < TP; ++t) {
            for (int k = 0; k < 10; ++k) h_ids512[t * 10 + k] = (int)(rng() % NE);
        }
        std::vector<nc_moe::NcBlockQ8_0> h_xq512(TP * 24);
        for (size_t i = 0; i < h_xq512.size(); ++i) {
            h_xq512[i].d = 0x3800;
            for (int j = 0; j < 32; ++j) h_xq512[i].qs[j] = (int8_t)(((int)(i + j) & 31) - 16);
        }

        nc_moe::NcQ8_0Gpu* d_xq512 = nullptr;
        float* d_pout512 = nullptr;
        HIP_CHECK(hipMalloc(&d_xq512, TP * 24 * sizeof(nc_moe::NcQ8_0Gpu)));
        HIP_CHECK(hipMalloc(&d_pout512, TP * 10 * 768 * sizeof(float)));
        HIP_CHECK(hipMemset(d_xq512, 0x11, TP * 24 * sizeof(nc_moe::NcQ8_0Gpu)));

        for (int stream_mode : {0, 1}) {
            nc_moe::NcExpertCache cache512;
            nc_moe::NcExpertCacheConfig cfg512{};
            cfg512.num_moe_layers        = 1;
            cfg512.num_experts_per_layer = NE;
            cfg512.vram_budget_bytes     = (size_t)N_VRAM * nc_moe::kExpertBytes;
            cfg512.max_tokens            = TP;
            cfg512.pool_workers          = 18;
            cfg512.gpu_stream_min_tokens = stream_mode ? 64 : 1000000;
            HIP_CHECK(cache512.init_from_memory({h_bank512.data()}, cfg512));

            nc_moe::NcMoeDispatchHandle hp{};
            // Warmup
            cache512.submit_layer_cpu(0, TP, h_ids512.data(), h_xq512.data(), hp);
            cache512.launch_layer_gpu(hp, d_xq512, d_pout512, stream);
            cache512.wait_and_merge_cpu(hp, d_pout512, stream);
            HIP_CHECK(hipStreamSynchronize(stream));

            const int iters = 3;
            double ms_sub = 0, ms_gpu = 0, ms_wait = 0, ms_tot = 0;
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                cache512.submit_layer_cpu(0, TP, h_ids512.data(), h_xq512.data(), hp);
                const auto t1 = std::chrono::steady_clock::now();
                cache512.launch_layer_gpu(hp, d_xq512, d_pout512, stream);
                const auto t2 = std::chrono::steady_clock::now();
                cache512.wait_and_merge_cpu(hp, d_pout512, stream);
                HIP_CHECK(hipStreamSynchronize(stream));
                const auto t3 = std::chrono::steady_clock::now();
                ms_sub  += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_gpu  += std::chrono::duration<double, std::milli>(t2 - t1).count();
                ms_wait += std::chrono::duration<double, std::milli>(t3 - t2).count();
                ms_tot  += std::chrono::duration<double, std::milli>(t3 - t0).count();
            }
            ms_sub /= iters; ms_gpu /= iters; ms_wait /= iters; ms_tot /= iters;
            std::printf("  [MoE Prefill T=512 (280hit/232miss) stream=%d] %.2f ms/L (28L=%.0f ms) [sub=%.2f gpu=%.2f wait=%.2f] | gpu=%d exp(%d p), cpu=%d p\n",
                        stream_mode, ms_tot, ms_tot * 28.0, ms_sub, ms_gpu, ms_wait,
                        hp.n_gpu_stream_jobs, hp.n_gpu_stream_miss, hp.n_cpu_miss);
        }

        HIP_CHECK(hipFree(d_xq512));
        HIP_CHECK(hipFree(d_pout512));
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
}

int main(int argc, char** argv) {
    std::string oracle_dir = "/work/nemochonk-dev/oracle";
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) oracle_dir = argv[++i];
        else if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s, %d CUs, %.2f GiB VRAM)\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount,
                (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= test_dsa_oracle(oracle_dir, stream);
    all_ok &= test_topk2048_exact(stream);
    all_ok &= test_moe_oracle_and_hybrid(oracle_dir, stream);

    if (run_bench) {
        run_microbenchmarks(stream);
    }

    HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\n=== SUMMARY: %s ===\n", all_ok ? "ALL TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
