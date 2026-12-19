// src/core/dflash2_q4_parity.cpp - the drafter's Q4_0 GEMM (kernels/dflash2.hpp df2_gemm with Df2Mat::q4, after df2_q4_tile) against a CPU reference,
// plus gfx906 fused Gate+Up+SwiGLU+Quant, 5-layer Ctx K+V GEMM, and multi-layer FP16 KV ring parity & --bench microbench.
//
//     dflash2_q4_parity [--bench] [--bench-only]
//
// Random float matrices are quantized to ggml Q4_0 blocks on the CPU (the reference of tools/dflash2_pack.py quant_q4_0), tiled on the device, and multiplied by
// random planar-int8 activations (df2_quant_rows).  The reference reads the same blocks and the same activation codes back and sums per block in integers,
// so the only difference to the kernel is the float order of the sum over blocks.  Exit 0 when every output matches within tolerance, 1 otherwise.
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f2h(float f) {   // IEEE half, round to nearest even (the d of a block is stored this way)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (sign | r);
}

float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            int s = 0;
            uint32_t mm = m;
            while (!(mm & 0x400)) { mm <<= 1; ++s; }
            x = sign | ((uint32_t) (127 - 15 - s + 1) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ggml quantize_row_q4_0_ref: 18 bytes a block
void quant_q4_0(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; ++i)
            if (std::fabs(x[b * 32 + i]) > amax) { amax = std::fabs(x[b * 32 + i]); mx = x[b * 32 + i]; }
        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        out[b * 18] = (uint8_t) (dh & 0xff);
        out[b * 18 + 1] = (uint8_t) (dh >> 8);
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::min(15, (int) (x[b * 32 + i] * id + 8.5f)), q1 = std::min(15, (int) (x[b * 32 + 16 + i] * id + 8.5f));
            out[b * 18 + 2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

uint8_t* make_tiled_q4(std::mt19937& rng, std::normal_distribution<float>& nd,
                       int n_out, int n_in, std::vector<uint8_t>* cpu_blocks = nullptr) {
    const int nb = n_in / 32;
    std::vector<float> w((size_t) n_out * n_in);
    for (float& v : w) v = nd(rng);
    std::vector<uint8_t> blocks((size_t) n_out * nb * 18);
    for (int r = 0; r < n_out; ++r) quant_q4_0(&w[(size_t) r * n_in], n_in, &blocks[(size_t) r * nb * 18]);
    uint8_t* tmp = nullptr;
    uint8_t* dev_w = nullptr;
    cudaMalloc((void**) &tmp, blocks.size());
    cudaMemcpy(tmp, blocks.data(), blocks.size(), cudaMemcpyHostToDevice);
    cudaMalloc((void**) &dev_w, blocks.size());
    strata::kernels::df2_q4_tile(tmp, dev_w, dev_w + (size_t) n_out * n_in / 2, n_in, (int64_t) n_out * nb, nullptr);
    cudaDeviceSynchronize();
    cudaFree(tmp);
    if (cpu_blocks) *cpu_blocks = std::move(blocks);
    return dev_w;
}

double cpu_q4_dot(const uint8_t* blocks, int r, int c, int n_in, const int8_t* xq, const float* xd) {
    const int nb = n_in / 32;
    double ref = 0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = &blocks[((size_t) r * nb + b) * 18];
        const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        long isum = 0;
        for (int i = 0; i < 16; ++i) {
            isum += (long) ((blk[2 + i] & 15) - 8) * xq[(size_t) c * n_in + b * 32 + i];
            isum += (long) ((blk[2 + i] >> 4) - 8) * xq[(size_t) c * n_in + b * 32 + 16 + i];
        }
        ref += (double) h2f(dh) * (double) xd[(size_t) c * nb + b] * (double) isum;
    }
    return ref;
}

struct Case { int n_in; std::vector<int> n_out; };

template <typename Fn>
float time_us(Fn&& fn, int warmup = 40, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (ms * 1000.0f) / (float) iters;
}

void run_bench() {
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::printf("\n=== DFlash2 Q4_0 SoA64 Microbenchmark (q4_lite shapes, ncols=8 P=1 & ncols=16 P=2) ===\n");

    auto bench_gemm = [&](const char* name, int n_in, const std::vector<int>& outs, int ncols) {
        const int nm = (int) outs.size();
        const int nb = n_in / 32;
        std::vector<uint8_t*> dev_w(nm);
        std::vector<float*> dev_y(nm);
        size_t w_bytes = 0;
        for (int m = 0; m < nm; ++m) {
            dev_w[m] = make_tiled_q4(rng, nd, outs[m], n_in);
            cudaMalloc((void**) &dev_y[m], (size_t) ncols * outs[m] * 4);
            w_bytes += (size_t) outs[m] * nb * 18;
        }
        int8_t* dxq = nullptr;
        float* dxd = nullptr;
        cudaMalloc((void**) &dxq, (size_t) ncols * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) ncols * nb * 4 + 64);
        cudaMemset(dxq, 1, (size_t) ncols * n_in);
        cudaMemset(dxd, 0, (size_t) ncols * nb * 4);
        strata::kernels::Df2Mat mats[3];
        for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y[m], outs[m], true};
        const float us = time_us([&] { strata::kernels::df2_gemm(mats, nm, dxq, dxd, n_in, ncols, nullptr); });
        const double gbps = (double) w_bytes / (us * 1e-6) / 1e9;
        std::printf("  %-26s nc=%2d : %7.2f us  (%5.1f GB/s, %.2f MB W)\n", name, ncols, us, gbps, w_bytes / 1e6);
        for (int m = 0; m < nm; ++m) { cudaFree(dev_w[m]); cudaFree(dev_y[m]); }
        cudaFree(dxq); cudaFree(dxd);
    };

    bench_gemm("fc (10240->2048)", 10240, {2048}, 8);
    bench_gemm("akp/mkp (2048->256)", 2048, {256}, 8);
    bench_gemm("qkv (2048->2048+256+256)", 2048, {2048, 256, 256}, 8);
    bench_gemm("qkv (2048->4096+512+512)", 2048, {4096, 512, 512}, 8);
    bench_gemm("o_proj (2048->2048)", 2048, {2048}, 8);
    bench_gemm("down_proj (6144->2048)", 6144, {2048}, 8);
    bench_gemm("down_proj (7680->2048)", 7680, {2048}, 8);
    bench_gemm("down_proj (6144->2048)", 6144, {2048}, 16);

#if defined(STRATA_HIP_GFX906)
    for (int n_out : {6144, 7680}) {
        const int n_in = 2048, nb = n_in / 32;
        uint8_t* wg = make_tiled_q4(rng, nd, n_out, n_in);
        uint8_t* wu = make_tiled_q4(rng, nd, n_out, n_in);
        float *dg = nullptr, *du = nullptr, *dxd = nullptr, *doxd = nullptr;
        int8_t *dxq = nullptr, *doxq = nullptr;
        cudaMalloc((void**) &dg, (size_t) 16 * n_out * 4);
        cudaMalloc((void**) &du, (size_t) 16 * n_out * 4);
        cudaMalloc((void**) &dxq, (size_t) 16 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 16 * nb * 4 + 64);
        cudaMalloc((void**) &doxq, (size_t) 16 * n_out + 4096);
        cudaMalloc((void**) &doxd, (size_t) 16 * (n_out / 32) * 4 + 64);
        cudaMemset(dxq, 1, (size_t) 16 * n_in);
        cudaMemset(dxd, 0, (size_t) 16 * nb * 4);
        for (int nc : {8, 16}) {
            strata::kernels::Df2Mat mats[2] = {{wg, dg, n_out, true}, {wu, du, n_out, true}};
            const float us_unfused = time_us([&] {
                strata::kernels::df2_gemm(mats, 2, dxq, dxd, n_in, nc, nullptr);
                strata::kernels::df2_swiglu_quant(dg, du, nc, n_out, doxq, doxd, nullptr);
            });
            const float us_fused = time_us([&] {
                strata::kernels::df2_gu_swiglu_q4_gfx906(wg, wu, dxq, dxd, dg, du, n_in, n_out, nc, nullptr);
            });
            const double w_mb = (2.0 * (double) n_out * nb * 18.0) / 1e6;
            std::printf("  gu+swiglu (2048->%d) nc=%2d : unfused %6.2f us -> fused %6.2f us (%+.1f%%, %.1f GB/s, %.2f MB W)\n",
                        n_out, nc, us_unfused, us_fused, 100.0 * (us_fused - us_unfused) / us_unfused,
                        (w_mb * 1e6) / (us_fused * 1e-6) / 1e9, w_mb);
        }
        cudaFree(wg); cudaFree(wu); cudaFree(dg); cudaFree(du); cudaFree(dxq); cudaFree(dxd); cudaFree(doxq); cudaFree(doxd);
    }

    // 5-layer ctx_kv + kv_ring_f16 unfused vs fused
    for (int heads : {2, 4, 8}) {
        constexpr int L = 5;
        const int n_in = 2048, n_kv = heads * 128, nb = n_in / 32, ncols = 5, slots = 2048;
        strata::kernels::Df2CtxKvMats km{};
        strata::kernels::Df2KvRingMulti rm{};
        km.n_layers = L; km.n_kv_out = n_kv; rm.n_layers = L;
        std::vector<uint8_t*> kp(L), vp(L);
        std::vector<float*> gk(L);
        std::vector<void*> kr(L), vr(L);
        for (int l = 0; l < L; ++l) {
            kp[l] = make_tiled_q4(rng, nd, n_kv, n_in);
            vp[l] = make_tiled_q4(rng, nd, n_kv, n_in);
            km.kp[l] = kp[l]; km.vp[l] = vp[l];
            cudaMalloc((void**) &gk[l], 128 * 4);
            cudaMemset(gk[l], 0, 128 * 4);
            cudaMalloc(&kr[l], (size_t) heads * slots * 128 * 2);
            cudaMalloc(&vr[l], (size_t) heads * slots * 128 * 2);
            rm.gk[l] = gk[l]; rm.kring_f16[l] = kr[l]; rm.vring_f16[l] = vr[l];
        }
        int8_t* dxq = nullptr; float *dxd = nullptr, *dy_all = nullptr, *dvc = nullptr, *dtbl = nullptr;
        int32_t *dpos = nullptr, *depoch = nullptr; int64_t* dtag = nullptr;
        cudaMalloc((void**) &dxq, (size_t) 8 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 8 * nb * 4 + 64);
        cudaMalloc((void**) &dy_all, (size_t) 2 * L * 8 * n_kv * 4);
        cudaMalloc((void**) &dvc, (size_t) 8 * n_kv * 4);
        cudaMalloc((void**) &dtbl, (size_t) 8 * 128 * 4);
        cudaMalloc((void**) &dpos, 8 * 4);
        cudaMalloc((void**) &depoch, 4);
        cudaMalloc((void**) &dtag, (size_t) slots * 8);
        cudaMemset(dxq, 1, (size_t) 8 * n_in); cudaMemset(dxd, 0, (size_t) 8 * nb * 4);
        cudaMemset(dtbl, 0, (size_t) 8 * 128 * 4); cudaMemset(depoch, 0, 4);
        int32_t hpos[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        cudaMemcpy(dpos, hpos, sizeof(hpos), cudaMemcpyHostToDevice);

        const float us_unfused = time_us([&] {
            for (int l = 0; l < L; ++l) {
                strata::kernels::Df2Mat m[2] = {{kp[l], dy_all, n_kv, true}, {vp[l], dvc, n_kv, true}};
                strata::kernels::df2_gemm(m, 2, dxq, dxd, n_in, ncols, nullptr);
                strata::kernels::df2_kv_ring_f16(dy_all, dvc, gk[l], dpos, dtbl, kr[l], vr[l], slots, ncols, heads, 1e-6f, nullptr, dtag, depoch);
            }
        });
        const float us_fused = time_us([&] {
            strata::kernels::df2_ctx_kv_q4_gfx906(km, dxq, dxd, dy_all, n_in, ncols, nullptr);
            strata::kernels::df2_kv_ring_f16_multi_gfx906(rm, dy_all, ncols, 0, dpos, dtbl, slots, ncols, heads, 1e-6f, nullptr, dtag, depoch);
        });
        std::printf("  5L ctx_kv+ring (h=%d, nc=%d): unfused %6.2f us -> fused %6.2f us (%+.1f%%)\n",
                    heads, ncols, us_unfused, us_fused, 100.0 * (us_fused - us_unfused) / us_unfused);

        for (int l = 0; l < L; ++l) { cudaFree(kp[l]); cudaFree(vp[l]); cudaFree(gk[l]); cudaFree(kr[l]); cudaFree(vr[l]); }
        cudaFree(dxq); cudaFree(dxd); cudaFree(dy_all); cudaFree(dvc); cudaFree(dtbl); cudaFree(dpos); cudaFree(depoch); cudaFree(dtag);
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) { do_bench = true; bench_only = true; }
    }
    if (bench_only) {
        run_bench();
        return 0;
    }

    std::mt19937 rng(20261031);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    constexpr int kMaxCols = 16;
    const Case cases[] = {
        {2560, {64}},
        {2560, {64, 32}},
        {2560, {4096, 1024, 1024}},
        {4096, {2560}},
        {7680, {2560}},
        {12800, {2560}},
        {2560, {7680, 7680}},
        {2560, {16}},
        // q4_lite (Qwen4-35B-A3B DFlash2) shapes
        {2048, {256}},
        {2048, {2048, 256, 256}},
        {2048, {6144, 6144}},
        {6144, {2048}},
        {10240, {2048}},
    };
    int bad = 0, total = 0;
    for (const Case& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32, nm = (int) cs.n_out.size();
        std::vector<std::vector<uint8_t>> blocks(nm);
        std::vector<uint8_t*> dev_w(nm);
        std::vector<float*> dev_y(nm);
        for (int m = 0; m < nm; ++m) {
            dev_w[m] = make_tiled_q4(rng, nd, cs.n_out[m], n_in, &blocks[m]);
            cudaMalloc((void**) &dev_y[m], (size_t) kMaxCols * cs.n_out[m] * 4);
        }
        std::vector<float> x((size_t) kMaxCols * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float* dx = nullptr;
        int8_t* dxq = nullptr;
        float* dxd = nullptr;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) kMaxCols * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) kMaxCols * nb * 4 + 64);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, kMaxCols, dxq, dxd, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> xq((size_t) kMaxCols * n_in);
        std::vector<float> xd((size_t) kMaxCols * nb);
        cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
#if defined(STRATA_HIP_GFX906)
        const char* be_env = std::getenv("STRATA_BIT_EXACT");
        const char* soa_env = std::getenv("STRATA_DF2_Q4_SOA64");
        const bool soa_active = !(be_env && be_env[0] == '1' && be_env[1] == '\0') && !(soa_env && soa_env[0] == '0');
#else
        const bool soa_active = false;
#endif
        for (int ncols : {1, 2, 3, 5, 8, 9, 16}) {
            // Skip >8 cols on shapes with non-SoA64 mats or when SoA64 is off (legacy gemm4 only supports ncols <= 8)
            bool all_soa_elig = soa_active && (n_in % 512 == 0);
            for (int r : cs.n_out) all_soa_elig = all_soa_elig && (r >= 64) && ((r & 63) == 0);
            if (ncols > 8 && !all_soa_elig) continue;

            strata::kernels::Df2Mat mats[3];
            for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y[m], cs.n_out[m], true};
            strata::kernels::df2_gemm(mats, nm, dxq, dxd, n_in, ncols, nullptr);
            cudaDeviceSynchronize();
            double worst = 0, big = 0;
            for (int m = 0; m < nm; ++m) {
                const int n_out = cs.n_out[m];
                std::vector<float> y((size_t) ncols * n_out);
                cudaMemcpy(y.data(), dev_y[m], y.size() * 4, cudaMemcpyDeviceToHost);
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < n_out; ++r) {
                        const double ref = cpu_q4_dot(blocks[m].data(), r, c, n_in, xq.data(), xd.data());
                        const double got = y[(size_t) c * n_out + r];
                        worst = std::max(worst, std::fabs(got - ref));
                        big = std::max(big, std::fabs(ref));
                    }
            }
            const bool ok = worst <= 2e-5 * std::max(big, 1e-9);
            ++total;
            if (!ok) ++bad;
            std::printf("n_in %5d mats %d rows %5d cols %2d: max |kernel - cpu| %.3g of %.3g (%.2g)  %s\n",
                        n_in, nm, cs.n_out[0], ncols, worst, big, worst / std::max(big, 1e-9), ok ? "ok" : "MISMATCH");
        }
        for (int m = 0; m < nm; ++m) { cudaFree(dev_w[m]); cudaFree(dev_y[m]); }
        cudaFree(dx); cudaFree(dxq); cudaFree(dxd);
    }

#if defined(STRATA_HIP_GFX906)
    // Stage Q4-15: Parity for fused df2_gu_swiglu_q4_gfx906 vs unfused df2_gemm + df2_swiglu_quant
    for (auto [n_in, n_out] : std::vector<std::pair<int, int>>{{2048, 6144}, {2560, 7680}}) {
        const int nb = n_in / 32, nbo = n_out / 32;
        uint8_t* wg = make_tiled_q4(rng, nd, n_out, n_in);
        uint8_t* wu = make_tiled_q4(rng, nd, n_out, n_in);
        std::vector<float> x((size_t) kMaxCols * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float *dx = nullptr, *dxd = nullptr, *dg = nullptr, *du = nullptr;
        int8_t *dxq = nullptr, *drq = nullptr, *dfq = nullptr;
        float *drd = nullptr, *dfd = nullptr;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) kMaxCols * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) kMaxCols * nb * 4 + 64);
        cudaMalloc((void**) &dg, (size_t) kMaxCols * n_out * 4);
        cudaMalloc((void**) &du, (size_t) kMaxCols * n_out * 4);
        cudaMalloc((void**) &drq, (size_t) kMaxCols * n_out + 4096);
        cudaMalloc((void**) &drd, (size_t) kMaxCols * nbo * 4 + 64);
        cudaMalloc((void**) &dfq, (size_t) kMaxCols * n_out + 4096);
        cudaMalloc((void**) &dfd, (size_t) kMaxCols * nbo * 4 + 64);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, kMaxCols, dxq, dxd, nullptr);
        cudaDeviceSynchronize();
        for (int ncols : {1, 4, 5, 8, 9, 16}) {
            strata::kernels::Df2Mat mats[2] = {{wg, dg, n_out, true}, {wu, du, n_out, true}};
            strata::kernels::df2_gemm(mats, 2, dxq, dxd, n_in, ncols, nullptr);
            strata::kernels::df2_swiglu_quant(dg, du, ncols, n_out, drq, drd, nullptr);
            const bool ran = strata::kernels::df2_gu_swiglu_q4_gfx906(wg, wu, dxq, dxd, dfq, dfd, n_in, n_out, ncols, nullptr);
            cudaDeviceSynchronize();
            if (!ran) {
                std::printf("gu_swiglu (%d->%d) cols %2d: SKIPPED (disabled)\n", n_in, n_out, ncols);
                continue;
            }
            std::vector<int8_t> rq((size_t) ncols * n_out), fq((size_t) ncols * n_out);
            std::vector<float> rd((size_t) ncols * nbo), fd((size_t) ncols * nbo);
            cudaMemcpy(rq.data(), drq, rq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(fq.data(), dfq, fq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(rd.data(), drd, rd.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(fd.data(), dfd, fd.size() * 4, cudaMemcpyDeviceToHost);
            double d_worst = 0, d_big = 0;
            int max_qdiff = 0;
            size_t qdiff_cnt = 0;
            for (size_t i = 0; i < rd.size(); ++i) {
                d_worst = std::max(d_worst, std::fabs((double) fd[i] - (double) rd[i]));
                d_big = std::max(d_big, std::fabs((double) rd[i]));
            }
            for (size_t i = 0; i < rq.size(); ++i) {
                const int df = std::abs((int) fq[i] - (int) rq[i]);
                if (df > 0) ++qdiff_cnt;
                max_qdiff = std::max(max_qdiff, df);
            }
            const double qfrac = (double) qdiff_cnt / (double) rq.size();
            const bool ok = (d_worst <= 2e-5 * std::max(d_big, 1e-9)) && (max_qdiff <= 1) && (qfrac <= 0.005);
            ++total;
            if (!ok) ++bad;
            std::printf("gu_swiglu (%d->%d) cols %2d: d_rel %.2g, max_qdiff %d, qdiff_frac %.4g  %s\n",
                        n_in, n_out, ncols, d_worst / std::max(d_big, 1e-9), max_qdiff, qfrac, ok ? "ok" : "MISMATCH");
        }
        cudaFree(wg); cudaFree(wu); cudaFree(dx); cudaFree(dxq); cudaFree(dxd);
        cudaFree(dg); cudaFree(du); cudaFree(drq); cudaFree(drd); cudaFree(dfq); cudaFree(dfd);
    }

    // Stage Q4-15: Parity for 5-layer df2_ctx_kv_q4_gfx906 + df2_kv_ring_f16_multi_gfx906
    for (auto [n_in, heads] : std::vector<std::pair<int, int>>{{2048, 2}, {2048, 4}, {2560, 8}}) {
        constexpr int L = 5, slots = 256;
        const int n_kv = heads * 128, nb = n_in / 32;
        strata::kernels::Df2CtxKvMats km{};
        strata::kernels::Df2KvRingMulti rm{};
        km.n_layers = L; km.n_kv_out = n_kv; rm.n_layers = L;
        std::vector<std::vector<uint8_t>> blk_k(L), blk_v(L);
        std::vector<uint8_t*> dkp(L), dvp(L);
        std::vector<float*> dgk(L);
        std::vector<void*> kr_ref(L), vr_ref(L), kr_got(L), vr_got(L);
        const size_t ring_bytes = (size_t) heads * slots * 128 * 2;
        for (int l = 0; l < L; ++l) {
            dkp[l] = make_tiled_q4(rng, nd, n_kv, n_in, &blk_k[l]);
            dvp[l] = make_tiled_q4(rng, nd, n_kv, n_in, &blk_v[l]);
            km.kp[l] = dkp[l]; km.vp[l] = dvp[l];
            std::vector<float> gk(128);
            for (float& v : gk) v = 0.8f + nd(rng);
            cudaMalloc((void**) &dgk[l], 128 * 4);
            cudaMemcpy(dgk[l], gk.data(), 128 * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&kr_ref[l], ring_bytes); cudaMalloc(&vr_ref[l], ring_bytes);
            cudaMalloc(&kr_got[l], ring_bytes); cudaMalloc(&vr_got[l], ring_bytes);
            rm.gk[l] = dgk[l]; rm.kring_f16[l] = kr_got[l]; rm.vring_f16[l] = vr_got[l];
        }
        std::vector<float> x((size_t) 8 * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float *dx = nullptr, *dxd = nullptr, *dy_all = nullptr, *dtbl = nullptr;
        int8_t* dxq = nullptr;
        int32_t *dpos = nullptr, *depoch = nullptr;
        int64_t *dtag_ref = nullptr, *dtag_got = nullptr;
        double* dinv = nullptr;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) 8 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 8 * nb * 4 + 64);
        cudaMalloc((void**) &dy_all, (size_t) 2 * L * 8 * n_kv * 4);
        cudaMalloc((void**) &dtbl, (size_t) 8 * 128 * 4);
        cudaMalloc((void**) &dpos, 8 * 4);
        cudaMalloc((void**) &depoch, 4);
        cudaMalloc((void**) &dinv, 64 * 8);
        cudaMalloc((void**) &dtag_ref, (size_t) slots * 8);
        cudaMalloc((void**) &dtag_got, (size_t) slots * 8);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, 8, dxq, dxd, nullptr);
        strata::kernels::df2_rope_inv(1000000.0f, dinv, nullptr);
        int32_t hpos[8] = {17, 18, 19, 42, 43, 44, 45, 46};
        int32_t hepoch = 7;
        cudaMemcpy(dpos, hpos, sizeof(hpos), cudaMemcpyHostToDevice);
        cudaMemcpy(depoch, &hepoch, 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_rope_table_inv(dpos, 8, dinv, dtbl, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> xq((size_t) 8 * n_in);
        std::vector<float> xd((size_t) 8 * nb);
        cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);

        for (int ncols : {1, 4, 7, 8}) {
            const bool ran = strata::kernels::df2_ctx_kv_q4_gfx906(km, dxq, dxd, dy_all, n_in, ncols, nullptr);
            cudaDeviceSynchronize();
            if (!ran) continue;
            std::vector<float> y_all((size_t) 2 * L * ncols * n_kv);
            cudaMemcpy(y_all.data(), dy_all, y_all.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0, big = 0;
            for (int l = 0; l < L; ++l) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const uint8_t* blk = is_v ? blk_v[l].data() : blk_k[l].data();
                    const float* ym = y_all.data() + (size_t) (2 * l + is_v) * ncols * n_kv;
                    for (int c = 0; c < ncols; ++c)
                        for (int r = 0; r < n_kv; ++r) {
                            const double ref = cpu_q4_dot(blk, r, c, n_in, xq.data(), xd.data());
                            const double got = ym[(size_t) c * n_kv + r];
                            worst = std::max(worst, std::fabs(got - ref));
                            big = std::max(big, std::fabs(ref));
                        }
                }
            }
            const bool ok_g = worst <= 2e-5 * std::max(big, 1e-9);
            ++total;
            if (!ok_g) ++bad;
            std::printf("ctx_kv_5L (%d->h%d) cols %d: max |kernel - cpu| %.3g of %.3g (%.2g)  %s\n",
                        n_in, heads, ncols, worst, big, worst / std::max(big, 1e-9), ok_g ? "ok" : "MISMATCH");

            // Test kv_ring_f16_multi bitwise match (both full row_off=0 and P=2 split row_off=3 when ncols==7)
            const int row_off = (ncols == 7) ? 3 : 0;
            const int r_cnt = ncols - row_off;
            for (int l = 0; l < L; ++l) {
                cudaMemset(kr_ref[l], 0, ring_bytes); cudaMemset(vr_ref[l], 0, ring_bytes);
                cudaMemset(kr_got[l], 0, ring_bytes); cudaMemset(vr_got[l], 0, ring_bytes);
            }
            cudaMemset(dtag_ref, 0xff, (size_t) slots * 8);
            cudaMemset(dtag_got, 0xff, (size_t) slots * 8);
            const size_t mat_stride = (size_t) ncols * n_kv;
            for (int l = 0; l < L; ++l) {
                const float* kin = dy_all + (size_t) (2 * l + 0) * mat_stride + (size_t) row_off * n_kv;
                const float* vin = dy_all + (size_t) (2 * l + 1) * mat_stride + (size_t) row_off * n_kv;
                strata::kernels::df2_kv_ring_f16(kin, vin, dgk[l], dpos + row_off, dtbl + (size_t) row_off * 128,
                                                 kr_ref[l], vr_ref[l], slots, r_cnt, heads, 1e-6f, nullptr, dtag_ref, depoch);
            }
            strata::kernels::df2_kv_ring_f16_multi_gfx906(rm, dy_all, ncols, row_off, dpos + row_off,
                                                          dtbl + (size_t) row_off * 128, slots, r_cnt, heads, 1e-6f, nullptr, dtag_got, depoch);
            cudaDeviceSynchronize();
            size_t ring_diffs = 0;
            std::vector<uint8_t> b_ref(ring_bytes), b_got(ring_bytes);
            for (int l = 0; l < L; ++l) {
                cudaMemcpy(b_ref.data(), kr_ref[l], ring_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(b_got.data(), kr_got[l], ring_bytes, cudaMemcpyDeviceToHost);
                if (std::memcmp(b_ref.data(), b_got.data(), ring_bytes) != 0) ++ring_diffs;
                cudaMemcpy(b_ref.data(), vr_ref[l], ring_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(b_got.data(), vr_got[l], ring_bytes, cudaMemcpyDeviceToHost);
                if (std::memcmp(b_ref.data(), b_got.data(), ring_bytes) != 0) ++ring_diffs;
            }
            std::vector<int64_t> t_ref(slots), t_got(slots);
            cudaMemcpy(t_ref.data(), dtag_ref, (size_t) slots * 8, cudaMemcpyDeviceToHost);
            cudaMemcpy(t_got.data(), dtag_got, (size_t) slots * 8, cudaMemcpyDeviceToHost);
            if (t_ref != t_got) ++ring_diffs;
            const bool ok_r = (ring_diffs == 0);
            ++total;
            if (!ok_r) ++bad;
            std::printf("kv_ring_multi (h%d, off=%d, n=%d): bitwise diffs %zu  %s\n",
                        heads, row_off, r_cnt, ring_diffs, ok_r ? "ok" : "MISMATCH");
        }
        for (int l = 0; l < L; ++l) {
            cudaFree(dkp[l]); cudaFree(dvp[l]); cudaFree(dgk[l]);
            cudaFree(kr_ref[l]); cudaFree(vr_ref[l]); cudaFree(kr_got[l]); cudaFree(vr_got[l]);
        }
        cudaFree(dx); cudaFree(dxq); cudaFree(dxd); cudaFree(dy_all); cudaFree(dtbl);
        cudaFree(dpos); cudaFree(depoch); cudaFree(dinv); cudaFree(dtag_ref); cudaFree(dtag_got);
    }
#endif

    std::printf("%s: %d of %d cases match the CPU/unfused reference\n", bad == 0 ? "PASS" : "FAIL", total - bad, total);
    if (do_bench && bad == 0) run_bench();
    return bad == 0 ? 0 : 1;
}
