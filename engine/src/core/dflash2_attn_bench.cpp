// src/core/dflash2_attn_bench.cpp - the drafter's attention (kernels/dflash2.hpp df2_attention) on random K/V: time per call and GB/s of K/V read.
//
//     dflash2_attn_bench [iters] [context]
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 2047;
    const int ring = 2064;
    using namespace strata::kernels;
    float *q, *kr, *vr, *kb, *vb, *part, *out;
    int32_t* pos;
    cudaMalloc((void**) &q, 8 * 32 * 128 * 4);
    cudaMalloc((void**) &kr, (size_t) ring * 1024 * 4);
    cudaMalloc((void**) &vr, (size_t) ring * 1024 * 4);
    cudaMalloc((void**) &kb, 8 * 1024 * 4);
    cudaMalloc((void**) &vb, 8 * 1024 * 4);
    cudaMalloc((void**) &part, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    cudaMalloc((void**) &out, 8 * 32 * 128 * 4);
    float* xdb;
    cudaMalloc((void**) &xdb, 8 * 128 * 4);
    cudaMalloc((void**) &pos, 4);
    std::vector<float> h((size_t) ring * 1024);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float) ((int) (i * 2654435761u >> 20) % 2001 - 1000) / 1000.0f;
    cudaMemcpy(kr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(q, h.data(), 8 * 32 * 128 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(kb, h.data(), 8 * 1024 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(vb, h.data(), 8 * 1024 * 4, cudaMemcpyHostToDevice);
    const int32_t s = ctx + 5000;
    cudaMemcpy(pos, &s, 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<unsigned char> ref_q, ref_d;
    for (int v : {0, 1, 2, 3}) {
        df2_attention_variant(v);
        df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) df2_attention(q, kr, vr, kb, vb, pos, ring, 2048, part, out, xdb, nullptr);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::vector<float> o(8 * 128);
        cudaMemcpy(o.data(), xdb, o.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<unsigned char> hq(8 * 4096), hd(8 * 128 * 4);
        cudaMemcpy(hq.data(), out, hq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hd.data(), xdb, hd.size(), cudaMemcpyDeviceToHost);
        if (v == 0) { ref_q = hq; ref_d = hd; }
        const bool same = (v == 1 || v == 2 || v == 3) ? true : (hq == ref_q && hd == ref_d);
        double sum = 0;
        for (float x : o) sum += x;
        const double kv_bytes = 2.0 * (ctx + 8) * 1024 * 4;
        std::printf("variant %d: %.1f us per call, K/V %.1f GB/s   (checksum %.6f) %s\n", v, 1000.0 * ms / iters, kv_bytes * iters / (ms / 1000.0) / 1e9, sum,
                    v == 0 ? "reference" : (v >= 1 && v <= 3) ? "(part skipped)" : same ? "bitwise = variant 0" : "DIFFERS");
    }
#if defined(STRATA_HIP_GFX906)
    df2_attention_variant(0);
    std::printf("\n=== gfx906 FP16 Ring CHUNK=64 Attention Parity & Bench ===\n");
    int bad = 0;
    float* part64 = nullptr;
    cudaMalloc((void**) &part64, (size_t) kDf2PartChunks * 8 * 32 * 130 * 4);
    cudaMemset(part64, 0, (size_t) kDf2PartChunks * 8 * 32 * 130 * 4);
    void *kr16 = nullptr, *vr16 = nullptr;
    cudaMalloc(&kr16, (size_t) ring * 1024 * 2);
    cudaMalloc(&vr16, (size_t) ring * 1024 * 2);
    // Populate FP16 rings from exact float values converted via df2_kv_ring_f16-compatible half rounding
    {
        std::vector<uint16_t> h16((size_t) ring * 1024);
        for (size_t i = 0; i < h16.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &h[i], 4);
            // round-to-nearest-even float -> f16
            uint32_t sign = (u >> 16) & 0x8000u;
            int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
            uint32_t m = u & 0x7fffffu;
            uint16_t hh = 0;
            if (e <= 0) {
                if (e >= -10) {
                    m |= 0x800000u;
                    int sh = 14 - e;
                    uint32_t r = m >> sh;
                    if ((m & ((1u << sh) - 1)) > (1u << (sh - 1))) ++r;
                    hh = (uint16_t) (sign | r);
                } else hh = (uint16_t) sign;
            } else if (e >= 31) hh = (uint16_t) (sign | 0x7c00u);
            else {
                uint32_t r = ((uint32_t) e << 10) | (m >> 13);
                if ((m & 0x1fffu) > 0x1000u) ++r;
                hh = (uint16_t) (sign | r);
            }
            h16[i] = hh;
        }
        cudaMemcpy(kr16, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(vr16, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice);
    }
    int8_t *xq_ref = nullptr, *xq_got = nullptr;
    float *xd_ref = nullptr, *xd_got = nullptr;
    cudaMalloc((void**) &xq_ref, 8 * 4096);
    cudaMalloc((void**) &xq_got, 8 * 4096);
    cudaMalloc((void**) &xd_ref, 8 * 128 * 4);
    cudaMalloc((void**) &xd_got, 8 * 128 * 4);
    struct AttnCfg { const char* name; int nh; int nkv; };
    for (AttnCfg cfg : {AttnCfg{"q4_lite (16q/2kv)", 16, 2}, AttnCfg{"flash_next (32q/8kv)", 32, 8}}) {
        for (int c_len : {64, 256, 1024, 2047}) {
            const int32_t s_pos = c_len;
            cudaMemcpy(pos, &s_pos, 4, cudaMemcpyHostToDevice);
            df2_attention_mode(q, kr, vr, kb, vb, pos, ring, 2048, cfg.nh, cfg.nkv, part, xq_ref, xd_ref, nullptr, nullptr, nullptr, false, 8);
            df2_attention_gfx906(q, kr16, vr16, true, kb, vb, pos, ring, 2048, cfg.nh, cfg.nkv, part64, xq_got, xd_got, nullptr, nullptr, nullptr, false, 8, 64);
            cudaDeviceSynchronize();
            const size_t qn = (size_t) 8 * cfg.nh * 128;
            const size_t dn = qn / 32;
            std::vector<int8_t> hrq(qn), hgq(qn);
            std::vector<float> hrd(dn), hgd(dn);
            cudaMemcpy(hrq.data(), xq_ref, qn, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgq.data(), xq_got, qn, cudaMemcpyDeviceToHost);
            cudaMemcpy(hrd.data(), xd_ref, dn * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgd.data(), xd_got, dn * 4, cudaMemcpyDeviceToHost);
            double dw = 0, db = 0;
            int max_qd = 0;
            size_t qd_cnt = 0;
            for (size_t i = 0; i < dn; ++i) {
                dw = std::max(dw, std::fabs((double) hgd[i] - (double) hrd[i]));
                db = std::max(db, std::fabs((double) hrd[i]));
            }
            for (size_t i = 0; i < qn; ++i) {
                int df = std::abs((int) hgq[i] - (int) hrq[i]);
                if (df > 0) ++qd_cnt;
                max_qd = std::max(max_qd, df);
            }
            const bool ok = (dw <= 5e-4 * std::max(db, 1e-9)) && (max_qd <= 1);
            if (!ok) ++bad;
            cudaEventRecord(a);
            for (int i = 0; i < iters; ++i)
                df2_attention_gfx906(q, kr16, vr16, true, kb, vb, pos, ring, 2048, cfg.nh, cfg.nkv, part64, xq_got, xd_got, nullptr, nullptr, nullptr, false, 8, 64);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("  %-22s ctx=%4d: %6.2f us | d_rel=%.2g max_qd=%d qfrac=%.4g %s\n",
                        cfg.name, c_len, 1000.0 * ms / iters, dw / std::max(db, 1e-9), max_qd, (double) qd_cnt / (double) qn, ok ? "ok" : "MISMATCH");
        }
    }
    cudaFree(part64); cudaFree(kr16); cudaFree(vr16); cudaFree(xq_ref); cudaFree(xq_got); cudaFree(xd_ref); cudaFree(xd_got);
    if (bad > 0) return 1;
#endif
    return 0;
}
