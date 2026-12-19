// Stage 12 comprehensive multi-slot parity test (1, 4, 8, 12, 16 slots):
//   1. qsa_decode_attn_slots (fp16 gfx906 fast + k8t4 gfx906 opt + int8 gfx906 opt) vs per-slot qsa_decode_attn_batch
//   2. gdn_conv_l2_groups (commit=false/true) vs per-slot gdn_conv_l2_multi
//   3. gdn_step_norm_groups (RG=8 + QFUSE + FP16_STATE + half-size canary guard) vs per-slot reference + native_quantize_q8_1
//   4. native_qsa_indexer_append_groups (with & without tail_snap) vs per-slot native_qsa_indexer_append_steps
//   5. kv_append_fp16_slots / kv_append_k8t4_slots / kv_append_q8_slots / kv_append_q4_slots / kv_append_turbo4_slots
//      (VRAM + host mirror, resident + non-resident pages) vs per-slot appends
//   6. kv_stream_resolve_groups (n_slots=64, 128, 512, 1024; 1..16 slots) vs per-slot kv_stream_resolve
//   7. native_ple_postops_slots_snap (with & without snap; 1..16 slots) vs per-slot native_ple_postops_batch_snap
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
static cudaStream_t g_stream = nullptr;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

int bad = 0;
void check(const char* what, bool ok) {
    std::printf("  %-68s %s\n", what, ok ? "PASS" : "*** FAIL ***");
    if (!ok) ++bad;
}

// 1. qsa_decode_attn_slots: fp16 (fmt=0), int8 (fmt=1), & k8t4 (fmt=5) across 1..16 slots
void test_qsa_attn_slots(int nq, int fmt) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx = 4096, pages = ctx / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(1000000, s);
    const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 rng(101 + nq * 17 + fmt * 7);
    std::normal_distribution<float> nd(0.f, 0.5f);

    std::vector<float> q((size_t) nq * NH * HD);
    for (auto& x : q) x = nd(rng);
    std::vector<int32_t> ids((size_t) nq * cap, 0), steps((size_t) nq * k::kStepCount, 0);
    k::QsaAttnSlotPools sp{};
    std::vector<void*> allocs;
    for (int r = 0; r < nq; ++r) {
        const int64_t pos = 500 + (r * 211) % 3000;
        const int64_t nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
        for (int64_t i = 0; i < w; ++i) ids[(size_t) r * cap + i] = (int32_t) ((i * 3 + r) % nkv);
        std::vector<int32_t> pt((size_t) pages);
        for (int64_t p = 0; p < pages; ++p) pt[(size_t) p] = (int32_t) ((p * 7 + r * 13) % pages);
        if (fmt == 1) {
            // Exercise non-resident (-1) page holes in INT8 multi-slot attention.
            for (int64_t p = 0; p < pages; p += 29) pt[(size_t) p] = -1;
        }
        auto* d_pt = up(pt); allocs.push_back(d_pt);
        sp.p[r].page_table = d_pt;
        if (fmt == 5) {
            std::vector<int8_t> kq((size_t) prow * HD);
            std::vector<uint16_t> ks((size_t) prow * (HD / k::KV_Q8_GROUP));
            std::vector<uint8_t> vq4((size_t) prow * k::kv_turbo4_bytes_per_head((int) HD));
            for (auto& x : kq) x = (int8_t) ((int)(rng() % 251) - 125);
            for (auto& x : ks) x = f2h(0.01f + 0.02f * (float)(rng() % 50) / 50.0f);
            for (size_t i = 0; i < vq4.size(); ++i) vq4[i] = (uint8_t) (rng() & 0xff);
            auto* d_kq = up(kq); auto* d_ks = up(ks); auto* d_vq = up(vq4);
            allocs.push_back(d_kq); allocs.push_back(d_ks); allocs.push_back(d_vq);
            sp.p[r].k_q = d_kq; sp.p[r].k_scale = d_ks; sp.p[r].v_q4 = d_vq; sp.p[r].kv_turbo4 = true;
        } else if (fmt == 1) {
            std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
            std::vector<uint16_t> ks((size_t) prow * (HD / k::KV_Q8_GROUP)), vs((size_t) prow * (HD / k::KV_Q8_GROUP));
            for (auto& x : kq) x = (int8_t) ((int)(rng() % 255) - 127);
            for (auto& x : vq) x = (int8_t) ((int)(rng() % 255) - 127);
            for (auto& x : ks) x = f2h(0.005f + 0.03f * (float)(rng() % 50) / 50.0f);
            for (auto& x : vs) x = f2h(0.005f + 0.03f * (float)(rng() % 50) / 50.0f);
            auto* d_kq = up(kq); auto* d_vq = up(vq); auto* d_ks = up(ks); auto* d_vs = up(vs);
            allocs.push_back(d_kq); allocs.push_back(d_vq); allocs.push_back(d_ks); allocs.push_back(d_vs);
            sp.p[r].k_q = d_kq; sp.p[r].v_q = d_vq; sp.p[r].k_scale = d_ks; sp.p[r].v_scale = d_vs;
        } else {
            std::vector<uint16_t> kp((size_t) prow * HD), vp((size_t) prow * HD);
            for (auto& x : kp) x = f2h(nd(rng));
            for (auto& x : vp) x = f2h(nd(rng));
            auto* d_kp = up(kp); auto* d_vp = up(vp);
            allocs.push_back(d_kp); allocs.push_back(d_vp);
            sp.p[r].k_pool = d_kp; sp.p[r].v_pool = d_vp;
        }
    }
    const float* d_q = up(q);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    float *d_scr = nullptr, *d_out = nullptr, *d_ref = nullptr;
    ck(cudaMalloc(&d_scr, (size_t) nq * stride * 4), "scr");
    ck(cudaMalloc(&d_out, (size_t) nq * NH * HD * 4), "out");
    ck(cudaMalloc(&d_ref, (size_t) nq * NH * HD * 4), "ref");
    ck(cudaMemset(d_out, 0, (size_t) nq * NH * HD * 4), "zero");
    ck(cudaMemset(d_ref, 0, (size_t) nq * NH * HD * 4), "zero");
    bool ran = k::qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_out, nq, g_stream);
    for (int r = 0; r < nq; ++r) {
        k::qsa_decode_attn_batch(d_q + (size_t) r * NH * HD, sp.p[r], d_ids + (size_t) r * cap,
                                 d_steps + (size_t) r * k::kStepCount, cap, s,
                                 d_scr + (size_t) r * stride, d_ref + (size_t) r * NH * HD, 1, g_stream);
    }
    ck(cudaDeviceSynchronize(), "sync");
    auto a = down(d_out, (size_t) nq * NH * HD), b = down(d_ref, (size_t) nq * NH * HD);
    bool same = ran && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    const char* fname = fmt == 5 ? "k8t4" : (fmt == 1 ? "int8" : "fp16");
    char msg[96];
    std::snprintf(msg, sizeof msg, "qsa_decode_attn_slots %s nq=%d (bitwise vs per-slot)", fname, nq);
    check(msg, same);
    cudaFree((void*) d_q); cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    cudaFree(d_scr); cudaFree(d_out); cudaFree(d_ref);
    for (void* p : allocs) cudaFree(p);
}

// 2. gdn_conv_l2_groups (commit=false/true) across 1..16 slots
void test_gdn_conv_groups(int nq, bool commit) {
    const int S = 128, h_k = 16, h_v = 48, C = 2 * S * h_k + S * h_v;
    std::mt19937 rng(202 + nq * 11 + (commit ? 3 : 0));
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> qkv((size_t) nq * C), w((size_t) C * 4);
    for (auto& x : qkv) x = nd(rng);
    for (auto& x : w) x = nd(rng);
    std::vector<float*> hg(nq), hr(nq);
    k::GdnConvGroups cg{};
    cg.n = nq;
    for (int i = 0; i < nq; ++i) {
        std::vector<float> h0((size_t) C * 3);
        for (auto& x : h0) x = nd(rng);
        hg[i] = up(h0); hr[i] = up(h0);
        cg.history[i] = hg[i]; cg.first[i] = i; cg.ntok[i] = 1;
    }
    const float* d_qkv = up(qkv); const float* d_w = up(w);
    float *d_hg = nullptr, *d_hr = nullptr;
    ck(cudaMalloc(&d_hg, (size_t) nq * C * 4), "hg");
    ck(cudaMalloc(&d_hr, (size_t) nq * C * 4), "hr");
    k::gdn_conv_l2_groups(cg, d_qkv, d_w, d_hg, C, 2 * h_k, 1e-6f, commit, g_stream);
    for (int i = 0; i < nq; ++i)
        k::gdn_conv_l2_multi(hr[i], d_qkv + (size_t) i * C, d_w, d_hr + (size_t) i * C, C, 2 * h_k, 1e-6f, 1, g_stream, 0, commit);
    ck(cudaDeviceSynchronize(), "sync");
    auto a = down(d_hg, (size_t) nq * C), b = down(d_hr, (size_t) nq * C);
    bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    for (int i = 0; i < nq; ++i) {
        auto ha = down(hg[i], (size_t) C * 3), hb = down(hr[i], (size_t) C * 3);
        same = same && std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0;
        cudaFree(hg[i]); cudaFree(hr[i]);
    }
    char msg[96];
    std::snprintf(msg, sizeof msg, "gdn_conv_l2_groups commit=%d nq=%d (bitwise)", commit ? 1 : 0, nq);
    check(msg, same);
    cudaFree((void*) d_qkv); cudaFree((void*) d_w); cudaFree(d_hg); cudaFree(d_hr);
}

// 3. gdn_step_norm_groups + QFUSE + half-size FP16 state canary guard
void test_gdn_step_qfuse_and_canary(int nq, bool commit) {
    const int S = 128, h_k = 16, h_v = 48, C = 2 * S * h_k + S * h_v, vd = S * h_v;
    const size_t mat_floats = (size_t) k::gdn_state_matrix_floats(S, h_v);
    const size_t canary_n = 256;
    const float canary_val = 12345.625f;
    std::mt19937 rng(303 + nq * 13 + (commit ? 5 : 0));
    std::normal_distribution<float> nd(0.f, 0.2f);
    std::vector<float> h((size_t) nq * C), gate((size_t) nq * h_v), beta((size_t) nq * h_v), z((size_t) nq * vd), gamma(S);
    for (auto& x : h) x = nd(rng);
    for (auto& x : gate) x = -(0.5f + 2.0f * (float)(rng() % 100) / 100.0f);
    for (auto& x : beta) x = (float)(rng() % 100) / 100.0f;
    for (auto& x : z) x = nd(rng);
    for (auto& x : gamma) x = 1.0f + 0.1f * nd(rng);

    std::vector<float*> st_g(nq), st_r(nq);
    std::vector<int32_t*> keep(nq);
    k::GdnGroups gg{};
    gg.n = nq;
    for (int i = 0; i < nq; ++i) {
        std::vector<float> st_f32((size_t) S * h_v * S);
        for (auto& x : st_f32) x = nd(rng);
        std::vector<float> buf(mat_floats + canary_n, canary_val);
        if (k::gdn_state_fp16_enabled()) {
            float* d_tmp = up(st_f32);
            st_g[i] = up(buf);
            st_r[i] = up(buf);
            k::gdn_state_pack_fp16_from(d_tmp, st_g[i], h_v, g_stream);
            k::gdn_state_pack_fp16_from(d_tmp, st_r[i], h_v, g_stream);
            ck(cudaDeviceSynchronize(), "pack");
            cudaFree(d_tmp);
        } else {
            std::copy(st_f32.begin(), st_f32.end(), buf.begin());
            st_g[i] = up(buf);
            st_r[i] = up(buf);
        }
        keep[i] = up(std::vector<int32_t>{1});
        gg.state[i] = st_g[i]; gg.keep[i] = commit ? keep[i] : nullptr; gg.first[i] = i; gg.ntok[i] = 1;
    }
    const float* d_h = up(h); const float* d_gate = up(gate); const float* d_beta = up(beta);
    const float* d_z = up(z); const float* d_gm = up(gamma);
    const size_t xq_bytes = (size_t) nq * (vd / 32) * 36;
    float *d_y = nullptr, *d_yr = nullptr;
    uint8_t *d_xq = nullptr, *d_xqr = nullptr;
    ck(cudaMalloc(&d_y, (size_t) nq * vd * 4), "y");
    ck(cudaMalloc(&d_yr, (size_t) nq * vd * 4), "yr");
    ck(cudaMalloc(&d_xq, xq_bytes), "xq");
    ck(cudaMalloc(&d_xqr, xq_bytes), "xqr");
    ck(cudaMemset(d_xq, 0xaa, xq_bytes), "xq");
    ck(cudaMemset(d_xqr, 0x55, xq_bytes), "xqr");

    k::gdn_step_norm_groups(gg, d_h, C, d_gate, d_beta, d_z, d_gm, 1e-6f, d_y, h_k, h_v, commit, g_stream, d_xq);
    k::native_quantize_q8_1(d_y, d_xqr, vd, nq, g_stream);
    for (int i = 0; i < nq; ++i)
        k::gdn_step_norm_multi(st_r[i], d_h + (size_t) i * C, C, d_gate + (size_t) i * h_v, d_beta + (size_t) i * h_v,
                               d_z + (size_t) i * vd, d_gm, 1e-6f, d_yr + (size_t) i * vd, h_k, h_v, 1,
                               commit ? keep[i] : nullptr, g_stream, 0);
    ck(cudaDeviceSynchronize(), "sync");

    auto ya = down(d_y, (size_t) nq * vd), yb = down(d_yr, (size_t) nq * vd);
    float max_y_diff = 0.0f;
    for (size_t i = 0; i < ya.size(); ++i) max_y_diff = std::max(max_y_diff, std::fabs(ya[i] - yb[i]));
    auto xqa = down(d_xq, xq_bytes), xqb = down(d_xqr, xq_bytes);
    int qs_diff = 0, d_diff = 0;
    float max_s_diff = 0.0f;
    for (size_t bi = 0; bi < xq_bytes / 36; ++bi) {
        const uint16_t dg = *(const uint16_t*)(xqa.data() + bi * 36);
        const uint16_t dr = *(const uint16_t*)(xqb.data() + bi * 36);
        const __half sg = *(const __half*)(xqa.data() + bi * 36 + 2);
        const __half sr = *(const __half*)(xqb.data() + bi * 36 + 2);
        if (dg != dr) ++d_diff;
        max_s_diff = std::max(max_s_diff, std::fabs(__half2float(sg) - __half2float(sr)));
        for (int j = 4; j < 36; ++j)
            if (xqa[bi * 36 + j] != xqb[bi * 36 + j]) ++qs_diff;
    }
    if (qs_diff || d_diff || max_s_diff > 0.0f) {
        int shown = 0;
        for (size_t bi = 0; bi < xq_bytes / 36 && shown < 5; ++bi) {
            const uint16_t sg_u = *(const uint16_t*)(xqa.data() + bi * 36 + 2);
            const uint16_t sr_u = *(const uint16_t*)(xqb.data() + bi * 36 + 2);
            if (sg_u != sr_u) {
                float fg = __half2float(*(const __half*)(xqa.data() + bi * 36 + 2));
                float fr = __half2float(*(const __half*)(xqb.data() + bi * 36 + 2));
                std::printf("    [blk %zu: sg=0x%04x (%.6g) sr=0x%04x (%.6g) diff=%.3e]\n", bi, sg_u, fg, sr_u, fr, std::fabs(fg - fr));
                ++shown;
            }
        }
    }
    bool xq_exact = (qs_diff == 0 && d_diff == 0 && max_s_diff <= 1e-2f);
    bool canary_ok = true;
    float max_st_diff = 0.0f;
    for (int i = 0; i < nq; ++i) {
        auto sa = down(st_g[i], mat_floats + canary_n), sb = down(st_r[i], mat_floats + canary_n);
        for (size_t c = 0; c < canary_n; ++c)
            if (sa[mat_floats + c] != canary_val || sb[mat_floats + c] != canary_val) canary_ok = false;
        if (k::gdn_state_fp16_enabled()) {
            if (std::memcmp(sa.data(), sb.data(), mat_floats * 4) != 0) max_st_diff = 1.0f;
        } else {
            for (size_t j = 0; j < mat_floats; ++j) max_st_diff = std::max(max_st_diff, std::fabs(sa[j] - sb[j]));
        }
        cudaFree(st_g[i]); cudaFree(st_r[i]); cudaFree(keep[i]);
    }
    char msg[112];
    std::snprintf(msg, sizeof msg, "gdn_groups+QFUSE(%s) commit=%d nq=%d (y=%.1e st=%.1e xq=%d can=%d)",
                  k::gdn_state_fp16_enabled() ? "FP16" : "FP32", commit ? 1 : 0, nq,
                  max_y_diff, max_st_diff, xq_exact ? 1 : 0, canary_ok ? 1 : 0);
    check(msg, xq_exact && canary_ok && max_y_diff < 1e-5f && max_st_diff < 1e-5f);
    cudaFree((void*) d_h); cudaFree((void*) d_gate); cudaFree((void*) d_beta);
    cudaFree((void*) d_z); cudaFree((void*) d_gm);
    cudaFree(d_y); cudaFree(d_yr); cudaFree(d_xq); cudaFree(d_xqr);
}

// 4. native_qsa_indexer_append_groups (with & without tail_snap)
void test_indexer_groups(int nq, bool with_snap) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int ID = (int) s.idx_dim, R = (int) s.idx_block, TS = (R - 1) * ID;
    const int max_cells = 4096, max_blks = max_cells / R + 2;
    std::mt19937 rng(404 + nq * 19 + (with_snap ? 1 : 0));
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> raw((size_t) nq * ID), gamma(ID);
    for (auto& x : raw) x = nd(rng);
    for (auto& x : gamma) x = 1.0f + 0.1f * nd(rng);
    std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
    for (int i = 0; i < nq; ++i) steps[(size_t) i * k::kStepCount + k::kStepPos] = (i == 0 ? 0 : (3 + i * 5));

    k::QsaIndexerGroups grp{};
    grp.n = nq;
    std::vector<float*> tg(nq), tr(nq), dg(nq), dr(nq), pg(nq), pr(nq), sg(nq), sr(nq);
    std::vector<int32_t*> bg(nq), br(nq);
    for (int i = 0; i < nq; ++i) {
        std::vector<float> t0(TS), d0(ID), p0((size_t) max_blks * ID, 0.0f);
        for (auto& x : t0) x = nd(rng);
        for (auto& x : d0) x = nd(rng);
        std::vector<int32_t> b0{0};
        tg[i] = up(t0); tr[i] = up(t0);
        dg[i] = up(d0); dr[i] = up(d0);
        pg[i] = up(p0); pr[i] = up(p0);
        bg[i] = up(b0); br[i] = up(b0);
        sg[i] = with_snap ? up(std::vector<float>(TS, 0.0f)) : nullptr;
        sr[i] = with_snap ? up(t0) : nullptr;
        grp.tail[i] = tg[i]; grp.dead[i] = dg[i]; grp.pooled[i] = pg[i]; grp.block_pos[i] = bg[i];
        grp.tail_snap[i] = sg[i]; grp.first[i] = i; grp.ntok[i] = 1; grp.max_cells[i] = max_cells;
    }
    cudaStream_t st = nullptr; ck(cudaStreamCreate(&st), "stream");
    const float* d_raw = up(raw); const float* d_gam = up(gamma); const int32_t* d_steps = up(steps);
    k::RopeScaling sc{};
    k::native_qsa_indexer_append_groups(d_raw, d_steps + k::kStepPos, k::kStepCount, 0, d_gam, 1e-6f, grp, s, sc, st);
    for (int i = 0; i < nq; ++i) {
        k::QsaIndexerBuffers ib{tr[i], dr[i], pr[i], br[i]};
        k::native_qsa_indexer_append(d_raw + (size_t) i * ID, d_steps + (size_t) i * k::kStepCount + k::kStepPos, 0,
                                     d_gam, 1e-6f, ib, s, max_cells, sc, st);
    }
    ck(cudaStreamSynchronize(st), "sync");
    bool same = true;
    for (int i = 0; i < nq; ++i) {
        auto ta = down(tg[i], TS), tb = down(tr[i], TS);
        auto da = down(dg[i], ID), db = down(dr[i], ID);
        auto pa = down(pg[i], (size_t) max_blks * ID), pb = down(pr[i], (size_t) max_blks * ID);
        auto ba = down(bg[i], 1), bb = down(br[i], 1);
        same = same && std::memcmp(ta.data(), tb.data(), TS * 4) == 0 &&
               std::memcmp(da.data(), db.data(), ID * 4) == 0 &&
               std::memcmp(pa.data(), pb.data(), pa.size() * 4) == 0 && ba[0] == bb[0];
        if (with_snap) {
            auto sa = down(sg[i], TS), sb = down(sr[i], TS);
            same = same && std::memcmp(sa.data(), sb.data(), TS * 4) == 0;
            cudaFree(sg[i]); cudaFree(sr[i]);
        }
        cudaFree(tg[i]); cudaFree(tr[i]); cudaFree(dg[i]); cudaFree(dr[i]);
        cudaFree(pg[i]); cudaFree(pr[i]); cudaFree(bg[i]); cudaFree(br[i]);
    }
    char msg[96];
    std::snprintf(msg, sizeof msg, "native_qsa_indexer_append_groups snap=%d nq=%d (bitwise)", with_snap ? 1 : 0, nq);
    check(msg, same);
    (void)st; cudaFree((void*) d_raw); cudaFree((void*) d_gam); cudaFree((void*) d_steps);
}

// 5. kv_append_fp16_slots, kv_append_q8_slots & kv_append_k8t4_slots (with VRAM + host mirror + page=-1!)
void test_kv_append_slots(int nq, int fmt) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, PS = s.page_size;
    const int64_t pages = 64, vslots = 32, hrows = pages * NKV * PS, vrows = vslots * NKV * PS;
    std::mt19937 rng(505 + nq * 23 + fmt * 7);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> kc((size_t) nq * NKV * HD), vc((size_t) nq * NKV * HD);
    for (auto& x : kc) x = nd(rng);
    for (auto& x : vc) x = nd(rng);
    std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
    for (int i = 0; i < nq; ++i) steps[(size_t) i * k::kStepCount + k::kStepPos] = 3 + i * 11;
    const float* d_kc = up(kc); const float* d_vc = up(vc); const int32_t* d_steps = up(steps);

    bool same = true;
    if (fmt == 0) {
        k::KvAppendFp16Slots fs{}; fs.n = nq;
        std::vector<uint16_t*> kg(nq), vg(nq), hkg(nq), hvg(nq), kr(nq), vr(nq), hkr(nq), hvr(nq);
        std::vector<int32_t*> pts(nq);
        for (int i = 0; i < nq; ++i) {
            std::vector<int32_t> pt((size_t) pages, -1);
            if (i % 3 != 0) pt[(size_t) ((3 + i * 11) / PS)] = (i * 5) % vslots;  // mix resident & non-resident!
            pts[i] = up(pt);
            std::vector<uint16_t> zv((size_t) vrows * HD, 0), zh((size_t) hrows * HD, 0);
            kg[i] = up(zv); vg[i] = up(zv); hkg[i] = up(zh); hvg[i] = up(zh);
            kr[i] = up(zv); vr[i] = up(zv); hkr[i] = up(zh); hvr[i] = up(zh);
            fs.k_pool[i] = kg[i]; fs.v_pool[i] = vg[i]; fs.page_table[i] = pts[i];
            fs.host_k[i] = hkg[i]; fs.host_v[i] = hvg[i];
        }
        k::kv_append_fp16_slots(fs, d_steps, k::kStepCount, d_kc, d_vc, (int) (NKV * HD), s, g_stream);
        for (int i = 0; i < nq; ++i) {
            k::KvHostPools hp{}; hp.k_pool = hkr[i]; hp.v_pool = hvr[i];
            k::kv_append_step(kr[i], vr[i], pts[i], d_steps + (size_t) i * k::kStepCount,
                              d_kc + (size_t) i * NKV * HD, d_vc + (size_t) i * NKV * HD, s, g_stream, &hp);
        }
        ck(cudaDeviceSynchronize(), "sync");
        for (int i = 0; i < nq; ++i) {
            auto a = down(kg[i], (size_t) vrows * HD), b = down(kr[i], (size_t) vrows * HD);
            auto c = down(vg[i], (size_t) vrows * HD), d = down(vr[i], (size_t) vrows * HD);
            auto ha = down(hkg[i], (size_t) hrows * HD), hb = down(hkr[i], (size_t) hrows * HD);
            auto hc = down(hvg[i], (size_t) hrows * HD), hd = down(hvr[i], (size_t) hrows * HD);
            same = same && std::memcmp(a.data(), b.data(), a.size() * 2) == 0 &&
                   std::memcmp(c.data(), d.data(), c.size() * 2) == 0 &&
                   std::memcmp(ha.data(), hb.data(), ha.size() * 2) == 0 &&
                   std::memcmp(hc.data(), hd.data(), hc.size() * 2) == 0;
            cudaFree(kg[i]); cudaFree(vg[i]); cudaFree(hkg[i]); cudaFree(hvg[i]);
            cudaFree(kr[i]); cudaFree(vr[i]); cudaFree(hkr[i]); cudaFree(hvr[i]); cudaFree(pts[i]);
        }
    } else if (fmt == 1) {
        k::KvAppendQ8Slots qs{}; qs.n = nq;
        const size_t q_vsz = (size_t) vrows * HD, s_vsz = (size_t) vrows * (HD / k::KV_Q8_GROUP);
        const size_t q_hsz = (size_t) hrows * HD, s_hsz = (size_t) hrows * (HD / k::KV_Q8_GROUP);
        std::vector<int8_t*> kqg(nq), vqg(nq), hkqg(nq), hvqg(nq), kqr(nq), vqr(nq), hkqr(nq), hvqr(nq);
        std::vector<uint16_t*> ksg(nq), vsg(nq), hksg(nq), hvsg(nq), ksr(nq), vsr(nq), hksr(nq), hvsr(nq);
        std::vector<int32_t*> pts(nq);
        for (int i = 0; i < nq; ++i) {
            std::vector<int32_t> pt((size_t) pages, -1);
            if (i % 3 != 0) pt[(size_t) ((3 + i * 11) / PS)] = (i * 5) % vslots;
            pts[i] = up(pt);
            kqg[i] = up(std::vector<int8_t>(q_vsz, 0)); kqr[i] = up(std::vector<int8_t>(q_vsz, 0));
            vqg[i] = up(std::vector<int8_t>(q_vsz, 0)); vqr[i] = up(std::vector<int8_t>(q_vsz, 0));
            ksg[i] = up(std::vector<uint16_t>(s_vsz, 0)); ksr[i] = up(std::vector<uint16_t>(s_vsz, 0));
            vsg[i] = up(std::vector<uint16_t>(s_vsz, 0)); vsr[i] = up(std::vector<uint16_t>(s_vsz, 0));
            hkqg[i] = up(std::vector<int8_t>(q_hsz, 0)); hkqr[i] = up(std::vector<int8_t>(q_hsz, 0));
            hvqg[i] = up(std::vector<int8_t>(q_hsz, 0)); hvqr[i] = up(std::vector<int8_t>(q_hsz, 0));
            hksg[i] = up(std::vector<uint16_t>(s_hsz, 0)); hksr[i] = up(std::vector<uint16_t>(s_hsz, 0));
            hvsg[i] = up(std::vector<uint16_t>(s_hsz, 0)); hvsr[i] = up(std::vector<uint16_t>(s_hsz, 0));
            qs.k_q[i] = kqg[i]; qs.v_q[i] = vqg[i]; qs.k_scale[i] = ksg[i]; qs.v_scale[i] = vsg[i];
            qs.page_table[i] = pts[i];
            qs.host_k_q[i] = hkqg[i]; qs.host_v_q[i] = hvqg[i];
            qs.host_k_scale[i] = hksg[i]; qs.host_v_scale[i] = hvsg[i];
        }
        k::kv_append_q8_slots(qs, d_steps, k::kStepCount, d_kc, d_vc, (int) (NKV * HD), false, s, g_stream);
        for (int i = 0; i < nq; ++i) {
            k::KvHostPools hp{};
            hp.k_q = hkqr[i]; hp.v_q = hvqr[i]; hp.k_scale = hksr[i]; hp.v_scale = hvsr[i];
            k::kv_append_q8_step(kqr[i], vqr[i], ksr[i], vsr[i], pts[i], d_steps + (size_t) i * k::kStepCount,
                                 d_kc + (size_t) i * NKV * HD, d_vc + (size_t) i * NKV * HD, s, g_stream, &hp);
        }
        ck(cudaDeviceSynchronize(), "sync");
        for (int i = 0; i < nq; ++i) {
            same = same &&
                down(kqg[i], q_vsz) == down(kqr[i], q_vsz) &&
                down(vqg[i], q_vsz) == down(vqr[i], q_vsz) &&
                down(ksg[i], s_vsz) == down(ksr[i], s_vsz) &&
                down(vsg[i], s_vsz) == down(vsr[i], s_vsz) &&
                down(hkqg[i], q_hsz) == down(hkqr[i], q_hsz) &&
                down(hvqg[i], q_hsz) == down(hvqr[i], q_hsz) &&
                down(hksg[i], s_hsz) == down(hksr[i], s_hsz) &&
                down(hvsg[i], s_hsz) == down(hvsr[i], s_hsz);
            cudaFree(kqg[i]); cudaFree(vqg[i]); cudaFree(ksg[i]); cudaFree(vsg[i]);
            cudaFree(hkqg[i]); cudaFree(hvqg[i]); cudaFree(hksg[i]); cudaFree(hvsg[i]);
            cudaFree(kqr[i]); cudaFree(vqr[i]); cudaFree(ksr[i]); cudaFree(vsr[i]);
            cudaFree(hkqr[i]); cudaFree(hvqr[i]); cudaFree(hksr[i]); cudaFree(hvsr[i]);
            cudaFree(pts[i]);
        }
    } else {
        k::KvAppendK8T4Slots ks{}; ks.n = nq;
        const size_t k_vsz = (size_t) vrows * HD, ks_vsz = (size_t) vrows * (HD / k::KV_Q8_GROUP);
        const size_t v_vsz = (size_t) vrows * k::kv_turbo4_bytes_per_head((int) HD);
        const size_t k_hsz = (size_t) hrows * HD, ks_hsz = (size_t) hrows * (HD / k::KV_Q8_GROUP);
        const size_t v_hsz = (size_t) hrows * k::kv_turbo4_bytes_per_head((int) HD);
        std::vector<int8_t*> kqg(nq), hkqg(nq), kqr(nq), hkqr(nq);
        std::vector<uint16_t*> ksg(nq), hksg(nq), ksr(nq), hksr(nq);
        std::vector<uint8_t*> vqg(nq), hvqg(nq), vqr(nq), hvqr(nq);
        std::vector<int32_t*> pts(nq);
        for (int i = 0; i < nq; ++i) {
            std::vector<int32_t> pt((size_t) pages, -1);
            if (i % 3 != 0) pt[(size_t) ((3 + i * 11) / PS)] = (i * 5) % vslots;
            pts[i] = up(pt);
            kqg[i] = up(std::vector<int8_t>(k_vsz, 0)); kqr[i] = up(std::vector<int8_t>(k_vsz, 0));
            ksg[i] = up(std::vector<uint16_t>(ks_vsz, 0)); ksr[i] = up(std::vector<uint16_t>(ks_vsz, 0));
            vqg[i] = up(std::vector<uint8_t>(v_vsz, 0)); vqr[i] = up(std::vector<uint8_t>(v_vsz, 0));
            hkqg[i] = up(std::vector<int8_t>(k_hsz, 0)); hkqr[i] = up(std::vector<int8_t>(k_hsz, 0));
            hksg[i] = up(std::vector<uint16_t>(ks_hsz, 0)); hksr[i] = up(std::vector<uint16_t>(ks_hsz, 0));
            hvqg[i] = up(std::vector<uint8_t>(v_hsz, 0)); hvqr[i] = up(std::vector<uint8_t>(v_hsz, 0));
            ks.k_q[i] = kqg[i]; ks.k_scale[i] = ksg[i]; ks.v_q4[i] = vqg[i]; ks.page_table[i] = pts[i];
            ks.host_k_q[i] = hkqg[i]; ks.host_k_scale[i] = hksg[i]; ks.host_v_q4[i] = hvqg[i];
        }
        k::kv_append_k8t4_slots(ks, d_steps, k::kStepCount, d_kc, d_vc, s, g_stream);
        for (int i = 0; i < nq; ++i) {
            k::KvHostPools hk{}; hk.k_q = hkqr[i]; hk.v_q = hkqr[i]; hk.k_scale = hksr[i]; hk.v_scale = hksr[i];
            k::KvHostPools hv{}; hv.k_q4 = hvqr[i]; hv.v_q4 = hvqr[i];
            k::kv_append_q8_step(kqr[i], kqr[i], ksr[i], ksr[i], pts[i], d_steps + (size_t) i * k::kStepCount,
                                 d_kc + (size_t) i * NKV * HD, d_kc + (size_t) i * NKV * HD, s, g_stream, &hk);
            k::kv_append_turbo4_step(vqr[i], vqr[i], pts[i], d_steps + (size_t) i * k::kStepCount,
                                     d_vc + (size_t) i * NKV * HD, d_vc + (size_t) i * NKV * HD, s, g_stream, &hv);
        }
        ck(cudaDeviceSynchronize(), "sync");
        for (int i = 0; i < nq; ++i) {
            same = same &&
                down(kqg[i], k_vsz) == down(kqr[i], k_vsz) &&
                down(ksg[i], ks_vsz) == down(ksr[i], ks_vsz) &&
                down(vqg[i], v_vsz) == down(vqr[i], v_vsz) &&
                down(hkqg[i], k_hsz) == down(hkqr[i], k_hsz) &&
                down(hksg[i], ks_hsz) == down(hksr[i], ks_hsz) &&
                down(hvqg[i], v_hsz) == down(hvqr[i], v_hsz);
            cudaFree(kqg[i]); cudaFree(kqr[i]); cudaFree(ksg[i]); cudaFree(ksr[i]);
            cudaFree(vqg[i]); cudaFree(vqr[i]); cudaFree(hkqg[i]); cudaFree(hkqr[i]);
            cudaFree(hksg[i]); cudaFree(hksr[i]); cudaFree(hvqg[i]); cudaFree(hvqr[i]); cudaFree(pts[i]);
        }
    }
    const char* fname = fmt == 5 ? "k8t4" : (fmt == 1 ? "q8" : "fp16");
    char msg[96];
    std::snprintf(msg, sizeof msg, "kv_append_%s_slots nq=%d (VRAM+host mirror, bitwise)", fname, nq);
    check(msg, same);
    cudaFree((void*) d_kc); cudaFree((void*) d_vc); cudaFree((void*) d_steps);
}

// 6. kv_stream_resolve_groups (FP16 & INT8, including n_slots < 1024!)
void test_kv_resolve_groups(int nq, int n_slots, int fmt = k::kKvF16) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, PS = s.page_size, NG = HD / k::KV_Q8_GROUP;
    const int64_t n_blocks = std::max(n_slots * 2, 256);
    const int64_t cap = std::min<int64_t>((n_slots - 8) * PS, 256);
    std::mt19937 rng(606 + nq * 31 + n_slots + fmt * 13);
    std::vector<int32_t> ids((size_t) nq * cap, 0), steps((size_t) nq * k::kStepCount, 0);
    for (int i = 0; i < nq; ++i) {
        const int64_t w = std::min<int64_t>(cap, (n_slots / 2) * PS);
        steps[(size_t) i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        std::vector<int32_t> blk_list;
        for (int64_t b = 0; b < n_blocks; ++b) blk_list.push_back((int32_t) b);
        std::shuffle(blk_list.begin(), blk_list.end(), rng);
        int64_t nb = std::min<int64_t>(w / PS, n_slots - 4);
        std::sort(blk_list.begin(), blk_list.begin() + nb);
        int64_t out = 0;
        for (int64_t bi = 0; bi < nb && out < w; ++bi)
            for (int64_t off = 0; off < PS && out < w; ++off)
                ids[(size_t) i * cap + out++] = (int32_t) (blk_list[(size_t) bi] * PS + off);
        steps[(size_t) i * k::kStepCount + k::kStepWidth] = (int32_t) out;
    }
    const int32_t* d_ids = up(ids); const int32_t* d_steps = up(steps);
    k::KvResolveGroups rg{}; rg.ng = nq;
    std::vector<k::KvStreamMap> mr(nq);
    std::vector<k::QsaAttnPools> sr_p(nq);
    std::vector<k::KvHostPools> hr_p(nq);
    std::vector<void*> allocs;
    const size_t h_elems = (size_t) n_blocks * NKV * PS * HD;
    const size_t v_elems = (size_t) n_slots * NKV * PS * HD;
    const size_t h_sc = (size_t) n_blocks * NKV * PS * NG;
    const size_t v_sc = (size_t) n_slots * NKV * PS * NG;
    for (int i = 0; i < nq; ++i) {
        auto make_map = [&]() -> k::KvStreamMap {
            k::KvStreamMap m{};
            m.page_table = up(std::vector<int32_t>((size_t) n_blocks, -1));
            m.slot_block = up(std::vector<int32_t>((size_t) n_slots, -1));
            m.slot_stamp = up(std::vector<int32_t>((size_t) n_slots, 0));
            m.slot_ref = up(std::vector<int32_t>((size_t) n_slots, 0));
            m.ctl = up(std::vector<int32_t>(k::kKvCtlInts, 0));
            m.miss_block = up(std::vector<int32_t>((size_t) n_slots, 0));
            m.miss_slot = up(std::vector<int32_t>((size_t) n_slots, 0));
            m.n_blocks = n_blocks; m.n_slots = n_slots;
            allocs.insert(allocs.end(), {m.page_table, m.slot_block, m.slot_stamp, m.slot_ref, m.ctl, m.miss_block, m.miss_slot});
            return m;
        };
        rg.map[i] = make_map();
        mr[i] = make_map();
        rg.fmt[i] = fmt; rg.first[i] = i; rg.ntok[i] = 1;
        if (fmt == k::kKvInt8) {
            std::vector<int8_t> hk(h_elems), hv(h_elems);
            std::vector<uint16_t> hks(h_sc), hvs(h_sc);
            for (size_t j = 0; j < h_elems; ++j) { hk[j] = (int8_t) ((j + i * 7) & 0xff); hv[j] = (int8_t) ((j * 3 + i) & 0xff); }
            for (size_t j = 0; j < h_sc; ++j) { hks[j] = (uint16_t) ((j * 5 + i) & 0xffff); hvs[j] = (uint16_t) ((j * 11 + i) & 0xffff); }
            auto* d_hk = up(hk); auto* d_hv = up(hv); auto* d_hks = up(hks); auto* d_hvs = up(hvs);
            auto* d_vkg = up(std::vector<int8_t>(v_elems, 0)); auto* d_vvg = up(std::vector<int8_t>(v_elems, 0));
            auto* d_vksg = up(std::vector<uint16_t>(v_sc, 0)); auto* d_vvsg = up(std::vector<uint16_t>(v_sc, 0));
            auto* d_vkr = up(std::vector<int8_t>(v_elems, 0)); auto* d_vvr = up(std::vector<int8_t>(v_elems, 0));
            auto* d_vksr = up(std::vector<uint16_t>(v_sc, 0)); auto* d_vvsr = up(std::vector<uint16_t>(v_sc, 0));
            allocs.insert(allocs.end(), {d_hk, d_hv, d_hks, d_hvs, d_vkg, d_vvg, d_vksg, d_vvsg, d_vkr, d_vvr, d_vksr, d_vvsr});
            rg.slots[i].k_q = d_vkg; rg.slots[i].v_q = d_vvg; rg.slots[i].k_scale = d_vksg; rg.slots[i].v_scale = d_vvsg;
            rg.slots[i].page_table = rg.map[i].page_table;
            rg.host[i].k_q = d_hk; rg.host[i].v_q = d_hv; rg.host[i].k_scale = d_hks; rg.host[i].v_scale = d_hvs;
            sr_p[i].k_q = d_vkr; sr_p[i].v_q = d_vvr; sr_p[i].k_scale = d_vksr; sr_p[i].v_scale = d_vvsr;
            sr_p[i].page_table = mr[i].page_table;
            hr_p[i].k_q = d_hk; hr_p[i].v_q = d_hv; hr_p[i].k_scale = d_hks; hr_p[i].v_scale = d_hvs;
        } else {
            std::vector<uint16_t> hk(h_elems), hv(h_elems);
            for (size_t j = 0; j < h_elems; ++j) { hk[j] = (uint16_t)((j + i * 7) & 0xffff); hv[j] = (uint16_t)((j * 3 + i) & 0xffff); }
            uint16_t* d_hk = up(hk); uint16_t* d_hv = up(hv);
            uint16_t* d_vkg = up(std::vector<uint16_t>(v_elems, 0)); uint16_t* d_vvg = up(std::vector<uint16_t>(v_elems, 0));
            uint16_t* d_vkr = up(std::vector<uint16_t>(v_elems, 0)); uint16_t* d_vvr = up(std::vector<uint16_t>(v_elems, 0));
            allocs.insert(allocs.end(), {d_hk, d_hv, d_vkg, d_vvg, d_vkr, d_vvr});
            rg.slots[i].k_pool = d_vkg; rg.slots[i].v_pool = d_vvg; rg.slots[i].page_table = rg.map[i].page_table;
            rg.host[i].k_pool = d_hk; rg.host[i].v_pool = d_hv;
            sr_p[i].k_pool = d_vkr; sr_p[i].v_pool = d_vvr; sr_p[i].page_table = mr[i].page_table;
            hr_p[i].k_pool = d_hk; hr_p[i].v_pool = d_hv;
        }
    }
    k::kv_stream_resolve_groups(rg, d_ids, d_steps, cap, s, g_stream);
    for (int i = 0; i < nq; ++i)
        k::kv_stream_resolve(mr[i], sr_p[i], hr_p[i], fmt, d_ids + (size_t) i * cap,
                             d_steps + (size_t) i * k::kStepCount, 1, cap, s, g_stream);
    ck(cudaDeviceSynchronize(), "sync");
    bool same = true;
    const size_t blk_elems = (size_t) NKV * PS * HD;
    const size_t blk_sc = (size_t) NKV * PS * NG;
    for (int i = 0; i < nq; ++i) {
        auto pt_g = down(rg.map[i].page_table, (size_t) n_blocks);
        auto pt_r = down(mr[i].page_table, (size_t) n_blocks);
        auto sb_g = down(rg.map[i].slot_block, (size_t) n_slots);
        auto ctl_g = down(rg.map[i].ctl, k::kKvCtlInts);
        auto ctl_r = down(mr[i].ctl, k::kKvCtlInts);
        if (ctl_g != ctl_r) { same = false; break; }
        std::vector<int> used((size_t) n_slots, 0);
        if (fmt == k::kKvInt8) {
            auto vk_g = down(rg.slots[i].k_q, v_elems), vv_g = down(rg.slots[i].v_q, v_elems);
            auto vks_g = down(rg.slots[i].k_scale, v_sc), vvs_g = down(rg.slots[i].v_scale, v_sc);
            auto hk_g = down(rg.host[i].k_q, h_elems), hv_g = down(rg.host[i].v_q, h_elems);
            auto hks_g = down(rg.host[i].k_scale, h_sc), hvs_g = down(rg.host[i].v_scale, h_sc);
            for (int64_t b = 0; b < n_blocks; ++b) {
                if ((pt_g[(size_t) b] >= 0) != (pt_r[(size_t) b] >= 0)) { same = false; break; }
                const int sl = pt_g[(size_t) b];
                if (sl >= 0) {
                    if (sl >= n_slots || used[(size_t) sl]++ != 0 || sb_g[(size_t) sl] != b) { same = false; break; }
                    if (std::memcmp(vk_g.data() + (size_t) sl * blk_elems, hk_g.data() + (size_t) b * blk_elems, blk_elems) != 0 ||
                        std::memcmp(vv_g.data() + (size_t) sl * blk_elems, hv_g.data() + (size_t) b * blk_elems, blk_elems) != 0 ||
                        std::memcmp(vks_g.data() + (size_t) sl * blk_sc, hks_g.data() + (size_t) b * blk_sc, blk_sc * 2) != 0 ||
                        std::memcmp(vvs_g.data() + (size_t) sl * blk_sc, hvs_g.data() + (size_t) b * blk_sc, blk_sc * 2) != 0) {
                        same = false; break;
                    }
                }
            }
        } else {
            auto vk_g = down(rg.slots[i].k_pool, v_elems);
            auto vv_g = down(rg.slots[i].v_pool, v_elems);
            auto hk_g = down(rg.host[i].k_pool, h_elems);
            auto hv_g = down(rg.host[i].v_pool, h_elems);
            for (int64_t b = 0; b < n_blocks; ++b) {
                if ((pt_g[(size_t) b] >= 0) != (pt_r[(size_t) b] >= 0)) { same = false; break; }
                const int sl = pt_g[(size_t) b];
                if (sl >= 0) {
                    if (sl >= n_slots || used[(size_t) sl]++ != 0 || sb_g[(size_t) sl] != b) { same = false; break; }
                    if (std::memcmp(vk_g.data() + (size_t) sl * blk_elems, hk_g.data() + (size_t) b * blk_elems, blk_elems * 2) != 0 ||
                        std::memcmp(vv_g.data() + (size_t) sl * blk_elems, hv_g.data() + (size_t) b * blk_elems, blk_elems * 2) != 0) {
                        same = false; break;
                    }
                }
            }
        }
        if (!same) break;
    }
    char msg[96];
    std::snprintf(msg, sizeof msg, "kv_stream_resolve_groups %s n_slots=%d nq=%d (bitwise)",
                  fmt == k::kKvInt8 ? "int8" : "fp16", n_slots, nq);
    check(msg, same);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    for (void* p : allocs) cudaFree(p);
}

// 7. native_ple_postops_slots_snap (1..16 slots)
void test_ple_slots(int nq, bool with_snap) {
    const int N = 2560, H = 4, D = 10240, HIST = 9;
    std::mt19937 rng(707 + nq * 29 + (with_snap ? 1 : 0));
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<float> key((size_t) nq * D), hid((size_t) nq * D), val((size_t) nq * N);
    std::vector<float> nk(D), nq_w(D), nc(D);
    std::vector<uint16_t> conv_w((size_t) 4 * D);
    for (auto& x : key) x = nd(rng);
    for (auto& x : hid) x = nd(rng);
    for (auto& x : val) x = nd(rng);
    for (auto& x : nk) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : nq_w) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : nc) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : conv_w) x = f2h(nd(rng));

    k::PleWeights pw{};
    pw.norm_key = up(nk); pw.norm_query = up(nq_w); pw.norm_conv = up(nc); pw.conv1d_f16 = up(conv_w);
    float *dk_g = up(key), *dh_g = up(hid), *dv = up(val);
    float *dk_r = up(key), *dh_r = up(hid);
    float *dqn = nullptr, *dgated = nullptr, *dgate = nullptr, *dsnap_g = nullptr, *dsnap_r = nullptr;
    ck(cudaMalloc(&dqn, (size_t) nq * D * 4), "qn");
    ck(cudaMalloc(&dgated, (size_t) nq * D * 4), "gated");
    ck(cudaMalloc(&dgate, (size_t) nq * H * 4), "gate");
    ck(cudaMalloc(&dsnap_g, (size_t) nq * HIST * D * 4), "sg");
    ck(cudaMalloc(&dsnap_r, (size_t) nq * HIST * D * 4), "sr");

    k::PleSlotGroups pg{}; pg.n = nq;
    std::vector<float*> hist_g(nq), hist_r(nq);
    for (int i = 0; i < nq; ++i) {
        std::vector<float> h0((size_t) HIST * D);
        for (auto& x : h0) x = nd(rng);
        hist_g[i] = up(h0); hist_r[i] = up(h0);
        pg.history[i] = hist_g[i]; pg.first[i] = i; pg.ntok[i] = 1;
    }
    cudaStream_t st = nullptr; ck(cudaStreamCreate(&st), "stream");
    k::native_ple_postops_slots_snap(dk_g, dh_g, dv, pg, pw, dqn, dgated, dgate, nq, with_snap ? dsnap_g : nullptr, st);
    for (int i = 0; i < nq; ++i)
        k::native_ple_postops_batch_snap(dk_r + (size_t) i * D, dh_r + (size_t) i * D, dv + (size_t) i * N,
                                         hist_r[i], pw, dqn, dgated, dgate, 1, dsnap_r + (size_t) i * HIST * D, st);
    ck(cudaStreamSynchronize(st), "sync");
    bool same = down(dh_g, (size_t) nq * D) == down(dh_r, (size_t) nq * D);
    for (int i = 0; i < nq; ++i) {
        same = same && down(hist_g[i], (size_t) HIST * D) == down(hist_r[i], (size_t) HIST * D);
        cudaFree(hist_g[i]); cudaFree(hist_r[i]);
    }
    if (with_snap) same = same && down(dsnap_g, (size_t) nq * HIST * D) == down(dsnap_r, (size_t) nq * HIST * D);
    char msg[96];
    std::snprintf(msg, sizeof msg, "native_ple_postops_slots_snap snap=%d nq=%d (bitwise)", with_snap ? 1 : 0, nq);
    check(msg, same);
    (void)st;
    cudaFree((void*) pw.norm_key); cudaFree((void*) pw.norm_query); cudaFree((void*) pw.norm_conv); cudaFree((void*) pw.conv1d_f16);
    cudaFree(dk_g); cudaFree(dh_g); cudaFree(dv); cudaFree(dk_r); cudaFree(dh_r);
    cudaFree(dqn); cudaFree(dgated); cudaFree(dgate); cudaFree(dsnap_g); cudaFree(dsnap_r);
}

// 8. Stage 13: gdn_commit_layers_groups (FP32 / FP16 half-size+canary / BIT_EXACT) vs per-layer per-slot reference
void test_gdn_commit_layers_groups(int ng, int ntok, int n_layers) {
    const int C = 10240, HK = 16, HV = 48, S = 128, ZV = HV * S;
    const int T = ng * ntok;
    const uint64_t mat_floats = k::gdn_state_matrix_floats(S, HV);
    const uint64_t conv_floats = (uint64_t) C * 3;
    const uint64_t layer_floats = mat_floats + conv_floats;
    const uint64_t canary_floats = 256;
    const float kCanary = -1337.25f;

    std::mt19937 rng(1301 + ng * 41 + ntok * 13);
    std::normal_distribution<float> nd(0.f, 0.25f);

    std::vector<float> qkv((size_t) n_layers * T * C), h((size_t) n_layers * T * C);
    std::vector<float> gate((size_t) n_layers * T * HV), beta((size_t) n_layers * T * HV);
    std::vector<float> z((size_t) T * ZV, 0.1f), gamma(S, 1.0f);
    for (auto& x : qkv) x = nd(rng);
    for (auto& x : h) x = nd(rng);
    for (auto& x : gate) x = std::exp(-std::abs(nd(rng)));
    for (auto& x : beta) x = 0.2f + 0.3f * std::abs(nd(rng));

    float *dqkv = up(qkv), *dh = up(h), *dgate = up(gate), *dbeta = up(beta);
    float *dz = up(z), *dgamma = up(gamma);
    float *dy_dummy = nullptr;
    ck(cudaMalloc(&dy_dummy, (size_t) T * ZV * sizeof(float)), "y_dummy");

    k::GdnCommitGroups gcg{};
    gcg.n = ng;
    std::vector<float*> st_g(ng), st_r(ng);
    std::vector<int32_t*> dkeep(ng);
    std::vector<int> keep_vals(ng);

    const bool fp16 = k::gdn_state_fp16_enabled();
    std::vector<float> init_f32((size_t) HV * S * S);
    for (int g0 = 0; g0 < ng; ++g0) {
        keep_vals[g0] = 1 + (int) (rng() % (unsigned) ntok);
        std::vector<int32_t> kv = {keep_vals[g0], keep_vals[g0] - 1};
        dkeep[g0] = up(kv);
        std::vector<float> buf((size_t) n_layers * layer_floats + canary_floats, kCanary);
        for (int l = 0; l < n_layers; ++l) {
            for (auto& x : init_f32) x = 0.05f * nd(rng);
            float* dst_conv = buf.data() + (size_t) l * layer_floats + mat_floats;
            for (uint64_t j = 0; j < conv_floats; ++j) dst_conv[j] = nd(rng);
        }
        st_g[g0] = up(buf);
        st_r[g0] = up(buf);
        for (int l = 0; l < n_layers; ++l) {
            for (auto& x : init_f32) x = 0.05f * nd(rng);
            float* df32 = up(init_f32);
            if (fp16) {
                k::gdn_state_pack_fp16_from(df32, st_g[g0] + (size_t) l * layer_floats, HV, g_stream);
                k::gdn_state_pack_fp16_from(df32, st_r[g0] + (size_t) l * layer_floats, HV, g_stream);
            } else {
                ck(cudaMemcpyAsync(st_g[g0] + (size_t) l * layer_floats, df32, (size_t) mat_floats * 4,
                                   cudaMemcpyDeviceToDevice, g_stream), "cp_g");
                ck(cudaMemcpyAsync(st_r[g0] + (size_t) l * layer_floats, df32, (size_t) mat_floats * 4,
                                   cudaMemcpyDeviceToDevice, g_stream), "cp_r");
            }
            ck(cudaStreamSynchronize(g_stream), "init_sync");
            cudaFree(df32);
        }
        gcg.state0[g0] = st_g[g0];
        gcg.keep[g0] = dkeep[g0];
        gcg.first[g0] = g0 * ntok;
    }

    const bool launched = k::gdn_commit_layers_groups(
        gcg, (int64_t) layer_floats, (int64_t) mat_floats,
        dqkv, (int64_t) T * C, dh, (int64_t) T * C,
        dgate, dbeta, (int64_t) T * HV,
        C, HK, HV, n_layers, g_stream);
    for (int l = 0; l < n_layers; ++l) {
        for (int g0 = 0; g0 < ng; ++g0) {
            const int first = g0 * ntok;
            float* st = st_r[g0] + (size_t) l * layer_floats;
            k::gdn_conv_commit(st + mat_floats, dqkv + ((size_t) l * T + first) * C, C, dkeep[g0], g_stream);
            k::gdn_step_norm_multi(st, dh + ((size_t) l * T + first) * C, C,
                                   dgate + ((size_t) l * T + first) * HV,
                                   dbeta + ((size_t) l * T + first) * HV,
                                   dz + (size_t) first * ZV, dgamma, 1e-6f,
                                   dy_dummy + (size_t) first * ZV, HK, HV, ntok, dkeep[g0], g_stream, ntok);
        }
    }
    ck(cudaStreamSynchronize(g_stream), "gdn_commit_sync");

    bool same = launched;
    bool canary_ok = true;
    for (int g0 = 0; g0 < ng; ++g0) {
        auto vg = down(st_g[g0], (size_t) n_layers * layer_floats + canary_floats);
        auto vr = down(st_r[g0], (size_t) n_layers * layer_floats + canary_floats);
        for (size_t i = 0; i < (size_t) n_layers * layer_floats; ++i) {
            if (std::memcmp(&vg[i], &vr[i], 4) != 0) { same = false; break; }
        }
        for (size_t i = (size_t) n_layers * layer_floats; i < vg.size(); ++i) {
            if (vg[i] != kCanary) { canary_ok = false; break; }
        }
        cudaFree(st_g[g0]); cudaFree(st_r[g0]); cudaFree(dkeep[g0]);
    }
    char msg[96];
    std::snprintf(msg, sizeof msg, "gdn_commit_layers_groups ng=%d ntok=%d L=%d (bitwise+canary)", ng, ntok, n_layers);
    check(msg, same && canary_ok);
    cudaFree(dqkv); cudaFree(dh); cudaFree(dgate); cudaFree(dbeta); cudaFree(dz); cudaFree(dgamma); cudaFree(dy_dummy);
}

// 9. Stage 13: native_qsa_indexer_commit_groups (restore tail + prefix append skipping -1) vs per-slot reference
void test_indexer_commit_groups(int ng, int ntok) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int ID = (int) s.idx_dim, IB = (int) s.idx_block, TS = (IB - 1) * ID;
    const int T = ng * ntok;
    const int64_t max_cells = 128;
    const int64_t max_blocks = max_cells / IB + 2;
    std::mt19937 rng(1399 + ng * 31 + ntok * 7);
    std::normal_distribution<float> nd(0.f, 0.4f);

    std::vector<float> raw((size_t) T * ID), gamma(ID, 1.0f);
    for (auto& x : raw) x = nd(rng);
    for (auto& x : gamma) x = 0.8f + 0.2f * nd(rng);
    float *draw = up(raw), *dgamma = up(gamma);

    k::QsaIndexerCommitGroups qcg{};
    qcg.n = ng;
    std::vector<float*> tg(ng), tr(ng), ts(ng), dg(ng), dr(ng), pg(ng), pr(ng);
    std::vector<int32_t*> bg(ng), br(ng), dp(ng);
    for (int g0 = 0; g0 < ng; ++g0) {
        const int base_pos = 16 + g0 * 7;
        const int n_keep = 1 + (int) (rng() % (unsigned) ntok);
        std::vector<int32_t> pos(ntok, -1);
        for (int j = 0; j < n_keep; ++j) pos[j] = base_pos + j;
        dp[g0] = up(pos);

        std::vector<float> tail_init(TS), tail_dirty(TS, 99.0f), dead_init(ID), pool_init((size_t) max_blocks * ID, 0.f);
        for (auto& x : tail_init) x = nd(rng);
        for (auto& x : dead_init) x = nd(rng);
        std::vector<int32_t> bp_init((size_t) max_blocks, -1);
        tg[g0] = up(tail_dirty); tr[g0] = up(tail_dirty); ts[g0] = up(tail_init);
        dg[g0] = up(dead_init);  dr[g0] = up(dead_init);
        pg[g0] = up(pool_init);  pr[g0] = up(pool_init);
        bg[g0] = up(bp_init);    br[g0] = up(bp_init);

        qcg.tail[g0] = tg[g0];
        qcg.tail_src[g0] = ts[g0];
        qcg.dead[g0] = dg[g0];
        qcg.pooled[g0] = pg[g0];
        qcg.block_pos[g0] = bg[g0];
        qcg.pos_dev[g0] = dp[g0];
        qcg.first[g0] = g0 * ntok;
        qcg.ntok[g0] = ntok;
        qcg.max_cells[g0] = (int) max_cells;
    }

    const k::RopeScaling rs{};
    k::native_qsa_indexer_commit_groups(draw, 0, dgamma, 1e-6f, qcg, s, rs, g_stream);
    for (int g0 = 0; g0 < ng; ++g0) {
        ck(cudaMemcpyAsync(tr[g0], ts[g0], (size_t) TS * 4, cudaMemcpyDeviceToDevice, g_stream), "tail_cp");
        const k::QsaIndexerBuffers ib{tr[g0], dr[g0], pr[g0], br[g0]};
        for (int u = 0; u < ntok; ++u) {
            k::native_qsa_indexer_append(draw + (size_t) (g0 * ntok + u) * ID, dp[g0] + u, 0, dgamma, 1e-6f,
                                         ib, s, max_cells, rs, g_stream);
        }
    }
    ck(cudaStreamSynchronize(g_stream), "idx_commit_sync");

    bool same = true;
    for (int g0 = 0; g0 < ng; ++g0) {
        same = same && down(tg[g0], TS) == down(tr[g0], TS)
                    && down(dg[g0], ID) == down(dr[g0], ID)
                    && down(pg[g0], (size_t) max_blocks * ID) == down(pr[g0], (size_t) max_blocks * ID)
                    && down(bg[g0], (size_t) max_blocks) == down(br[g0], (size_t) max_blocks);
        cudaFree(tg[g0]); cudaFree(tr[g0]); cudaFree(ts[g0]);
        cudaFree(dg[g0]); cudaFree(dr[g0]);
        cudaFree(pg[g0]); cudaFree(pr[g0]);
        cudaFree(bg[g0]); cudaFree(br[g0]);
        cudaFree(dp[g0]);
    }
    char msg[96];
    std::snprintf(msg, sizeof msg, "native_qsa_indexer_commit_groups ng=%d ntok=%d (bitwise)", ng, ntok);
    check(msg, same);
    cudaFree(draw); cudaFree(dgamma);
}
}  // namespace

int main() {
    ck(cudaStreamCreate(&g_stream), "stream");
    std::printf("=== Stage 12+13 Multi-Slot Parity Suite (kWindowMaxT=%d, GDN_STATE_FP16=%d) ===\n",
                k::kWindowMaxT, k::gdn_state_fp16_enabled() ? 1 : 0);
    for (int nq : {1, 4, 8, 12, 16}) {
        if (nq > k::kWindowMaxT) continue;
        test_qsa_attn_slots(nq, 0);
        test_qsa_attn_slots(nq, 1);
        test_qsa_attn_slots(nq, 5);
        test_gdn_conv_groups(nq, false);
        test_gdn_conv_groups(nq, true);
        test_gdn_step_qfuse_and_canary(nq, false);
        test_gdn_step_qfuse_and_canary(nq, true);
        test_indexer_groups(nq, false);
        test_indexer_groups(nq, true);
        test_kv_append_slots(nq, 0);
        test_kv_append_slots(nq, 1);
        test_kv_append_slots(nq, 5);
        test_ple_slots(nq, false);
        test_ple_slots(nq, true);
    }
    for (int ns : {64, 128, 512, 1024}) {
        test_kv_resolve_groups(8, ns, k::kKvF16);
        test_kv_resolve_groups(8, ns, k::kKvInt8);
        if (k::kWindowMaxT >= 16) {
            test_kv_resolve_groups(16, ns, k::kKvF16);
            test_kv_resolve_groups(16, ns, k::kKvInt8);
        }
    }
    // Stage 13: speculative multi-row per-slot commit kernels (C=1x8, C=2x8, C=4x4, C=8x2)
    for (auto [ng, ntok] : std::vector<std::pair<int, int>>{{1, 8}, {2, 8}, {4, 4}, {8, 2}, {4, 2}}) {
        if (ng * ntok > k::kWindowMaxT) continue;
        test_gdn_commit_layers_groups(ng, ntok, 4);
        test_indexer_commit_groups(ng, ntok);
    }
    std::printf("=== %s (failures=%d) ===\n", bad ? "STAGE12_PARITY: FAILED" : "STAGE12_PARITY: ALL PASS", bad);
    return bad ? 1 : 0;
}
