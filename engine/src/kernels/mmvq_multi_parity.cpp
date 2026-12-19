// src/kernels/mmvq_multi_parity.cpp - the multi_exact contract of native_mmvq, tested bitwise.
//
//     build/mmvq_multi_parity
//
// WHY IT EXISTS.  `include/strata/kernels/native_mmvq.hpp` says of `native_mmvq_set_multi_exact`:
//
//     "true (default): the ncols == 1 layout, every column bitwise equal to a single-column call"
//
// and `include/strata/core/verify.hpp` counts "multi-column MMVQ in exact mode" among the reasons the verify window
// produces what greedy decode would, bit for bit.  Nothing tested that sentence: `iq_parity` calls `native_mmvq`
// with two columns and compares against a float64 reference at 2e-2, which cannot see a difference between one
// column and T columns.
//
// WHAT IT COMPARES.  The SAME Q8_1 bytes: one T-column call against T single-column calls, each reading column j
// from the same buffer (the header: "its Q8_1 blocks at j * n_in / 32").  The quantization is shared, so the only
// thing under test is how the columns are laid out.
//
// THE DATA.  The weights are random bytes, except each block's fp16 scales (`d`, and `dmin` where the format has
// one), which are rewritten as normal fp16 values in +-[2^-10, 2^-5): random bytes there would put inf and NaN in
// the outputs, and on the GPU every NaN comes out as the same canonical bit pattern, so a NaN output compares equal
// whatever operations produced it and proves nothing.  With finite scales and finite normal activations (the
// precondition the header puts on the input) every output is finite, and a non-finite one fails the test.
//
// THE NEGATIVE CONTROL.  The same comparison with `multi_exact` off must find differences, or the test has no power
// and its pass means nothing.  Where it has power depends on T: in `native_mmvq.cu` the generic layout uses
// `NW = NCOLS <= 4 ? 4 : 2` warps, and with `WARPS = 4` and `BPI = F::BPI * NW / WARPS` it coincides with the
// exact layout at T <= 4.  So the control is ASSERTED on T > 4 for every case, and at T <= 4 its silence is
// reported as that coincidence rather than skipped.  The control needs a row long enough for the two layouts to
// group blocks differently: IQ4_XS takes 16 blocks per iteration with 4 warps and 8 with 2, so at n_in = 2048 (8
// blocks of 256) each thread holds at most one block in both layouts and they coincide; its case uses n_in = 4096.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case {
    const char* name;
    int type;          // stable GGML type id, from the list in native_mmvq.hpp
    int n_in;
    int n_out;
    int block_elems;   // elements per weight block
    int block_bytes;
    int scale_at[2];   // byte offsets of the block's fp16 scales in native_mmvq.cu's block structs; -1 = none
};

// the types a head or a projection can have in this model
const Case CASES[] = {
    {"Q4_0", 2, 2048, 512, 32, 18, {0, -1}},          // Q40Block: half d
    {"Q8_0", 8, 2048, 512, 32, 34, {0, -1}},          // Q80Block: half d
    {"Q4_K", 12, 2048, 512, 256, 144, {0, 2}},        // Q4KBlock: half2 dm
    {"Q5_K", 13, 2048, 512, 256, 176, {0, 2}},        // Q5KBlock: half2 dm
    {"Q6_K", 14, 2048, 512, 256, 210, {208, -1}},     // Q6KBlock: half d after ql, qh, scales
    {"IQ4_XS", 23, 4096, 512, 256, 136, {0, -1}},     // IQ4XSBlock: half d; n_in 4096, see THE NEGATIVE CONTROL
    {"Q5_K wide", 13, 4096, 2048, 256, 176, {0, 2}},
};

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

// T = 4 is the last width where the two layouts coincide, T = 5 the first where they differ
const int WIDTHS[] = {1, 2, 3, 4, 5, 6, 8};
constexpr int COINCIDE_MAX_T = 4;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// Returns the number of outputs that differ bit for bit; counts the non-finite outputs and the differences on
// outputs that are finite in both paths.
long long compare(const Case& c, int T, cudaStream_t s, long long& nonfinite, long long& diff_finite, bool& ran) {
    ran = false;
    if (!strata::kernels::native_mmvq_supported(c.type)) return -1;

    const std::size_t wbytes = strata::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    const std::size_t qcol = strata::kernels::native_q8_1_bytes(c.n_in, 1);   // Q8_1 bytes of ONE column
    const std::size_t qall = strata::kernels::native_q8_1_bytes(c.n_in, T);
    if (qall != qcol * (std::size_t) T) {
        std::printf("%-12s T=%d: the Q8_1 bytes of T columns (%zu) are not T times those of one (%zu): the test "
                    "assumes contiguous columns and they are not\n", c.name, T, qall, qcol);
        return -1;
    }

    std::mt19937 rng(1234u + (unsigned) c.type * 97u + (unsigned) T);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const std::size_t n_blocks = (std::size_t) c.n_out * (std::size_t) (c.n_in / c.block_elems);
    if (n_blocks * (std::size_t) c.block_bytes != wbytes) {
        std::printf("%-12s T=%d: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq expects\n", c.name,
                    T, n_blocks, c.block_bytes, wbytes);
        return -1;
    }
    for (std::size_t k = 0; k < n_blocks; ++k)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    std::vector<float> x((std::size_t) T * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    void* dw = nullptr;
    void* xq = nullptr;
    float* dx = nullptr;
    float* dmulti = nullptr;
    float* dsingle = nullptr;
    const std::size_t ybytes = (std::size_t) T * c.n_out * 4;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc w") || !ck(cudaMalloc(&xq, qall), "malloc xq") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc x") || !ck(cudaMalloc(&dmulti, ybytes), "malloc multi") ||
        !ck(cudaMalloc(&dsingle, ybytes), "malloc single"))
        return -1;
    if (!ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return -1;

    // ONE quantization, shared by both paths: the quantization is not under test
    strata::kernels::quantize_q8_1_rows(dx, T, c.n_in, xq, s);
    if (!ck(cudaStreamSynchronize(s), "quantize")) return -1;

    try {
        strata::kernels::native_mmvq(c.type, dw, xq, dmulti, c.n_in, c.n_out, T, s);
        for (int j = 0; j < T; ++j)
            strata::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + (std::size_t) j * qcol,
                                         dsingle + (std::size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("%-12s T=%d: %s\n", c.name, T, e.what());
        return -1;
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return -1;

    std::vector<uint32_t> a((std::size_t) T * c.n_out), b(a.size());
    if (!ck(cudaMemcpy(a.data(), dmulti, ybytes, cudaMemcpyDeviceToHost), "read multi") ||
        !ck(cudaMemcpy(b.data(), dsingle, ybytes, cudaMemcpyDeviceToHost), "read single"))
        return -1;

    long long diff = 0;
    nonfinite = 0;
    diff_finite = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        const bool both_finite = std::isfinite(fa) && std::isfinite(fb);
        if (!both_finite) ++nonfinite;
        if (a[i] != b[i]) {
            ++diff;
            if (both_finite) ++diff_finite;
        }
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(dmulti); cudaFree(dsingle);
    ran = true;
    return diff;
}

struct Totals {
    long long checked = 0, diff = 0, diff_finite = 0, nonfinite = 0;   // all widths
    long long diff_finite_wide = 0;                                     // T > COINCIDE_MAX_T only
    int powerless_cases = 0;   // cases where the control found no difference at any T > COINCIDE_MAX_T
};

int sweep(bool exact, cudaStream_t s, Totals& t) {
    strata::kernels::native_mmvq_set_multi_exact(exact);
    if (strata::kernels::native_mmvq_multi_exact() != exact) {
        std::printf("native_mmvq_multi_exact() does not reflect what was set\n");
        return 1;
    }
    std::printf("\n=== multi_exact %s ===\n", exact ? "ON (the default)" : "off (negative control)");
    std::printf("%-12s %3s %10s %10s %14s %10s\n", "type", "T", "outputs", "bits diff", "finite diff", "nonfinite");
    int bad = 0;
    for (const Case& c : CASES) {
        long long case_wide = 0;
        for (int T : WIDTHS) {
            long long nf = 0, dfin = 0;
            bool ran = false;
            const long long diff = compare(c, T, s, nf, dfin, ran);
            if (!ran) { ++bad; continue; }
            const long long n = (long long) T * c.n_out;
            t.checked += n;
            t.diff += diff;
            t.diff_finite += dfin;
            t.nonfinite += nf;
            if (T > COINCIDE_MAX_T) { t.diff_finite_wide += dfin; case_wide += dfin; }
            const char* verdict;
            if (exact) verdict = diff == 0 ? "ok" : "FAIL";
            else if (dfin > 0) verdict = "control sees it";
            else verdict = T <= COINCIDE_MAX_T ? "layouts coincide here (NW = 4)" : "no power at this T";
            std::printf("%-12s %3d %10lld %10lld %14lld %10lld  %s\n", c.name, T, n, diff, dfin, nf, verdict);
            if (exact && diff != 0) ++bad;
        }
        if (!exact && case_wide == 0) ++t.powerless_cases;
    }
    return bad;
}

#if defined(STRATA_HIP_GFX906)
bool test_split4(cudaStream_t s, bool do_bench) {
    if (!strata::kernels::native_head_split4_enabled()) return true;
    const int n_in = 2048, n_out = 4096, nb = n_in / 32, n_tiles = n_out / 64;
    const std::size_t tile_bytes = std::size_t(nb) * 2176u;
    std::mt19937 rng(20261219u);
    std::vector<uint8_t> gguf((std::size_t) n_out * nb * 34u);
    for (std::size_t i = 0; i < gguf.size(); ++i) gguf[i] = uint8_t(rng() & 0xffu);
    for (std::size_t b = 0; b < (std::size_t) n_out * nb; ++b) {
        const uint16_t dh = sane_half(rng);
        std::memcpy(&gguf[b * 34u], &dh, 2);
    }
    // Give 48 spread-out rows larger scales (realistic peaked LM-head distribution) so Top-16 test exercises
    // Stage 1 pruning (64 -> 32 tiles) deterministically with 100% recall across all 8 columns.
    for (int k = 0; k < 48; ++k) {
        const int r = (k * 83 + 7) % n_out;
        for (int kb = 0; kb < nb; ++kb) {
            const uint16_t dh = uint16_t((11u << 10) | (rng() & 0x3ffu));
            std::memcpy(&gguf[((std::size_t) r * nb + kb) * 34u], &dh, 2);
        }
    }
    std::vector<uint8_t> s4((std::size_t) n_tiles * tile_bytes);
    std::vector<float> rho(n_out);
    for (int tg = 0; tg < n_tiles; ++tg) {
        uint8_t* dst = s4.data() + std::size_t(tg) * tile_bytes;
        strata::kernels::native_head_split4_pack_tile_host(
            gguf.data() + std::size_t(tg) * 64u * nb * 34u,
            dst, dst + std::size_t(nb) * 1152u, rho.data() + tg * 64, n_in);
    }
    std::vector<float> hx(8u * n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : hx) v = nd(rng);

    void *dw = nullptr, *dw_ref = nullptr, *dx_q8 = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_s4 = nullptr, *d_tv = nullptr;
    int32_t* d_tt = nullptr;
    if (!ck(cudaMalloc(&dw, s4.size()), "s4 dw") || !ck(cudaMalloc(&dw_ref, gguf.size()), "s4 ref") ||
        !ck(cudaMalloc(&dx, hx.size() * 4), "s4 dx") ||
        !ck(cudaMalloc(&dx_q8, strata::kernels::native_q8_1_bytes(n_in, 8)), "s4 xq") ||
        !ck(cudaMalloc(&dy_ref, 8u * n_out * 4), "s4 yref") ||
        !ck(cudaMalloc(&dy_s4, 8u * n_out * 4), "s4 ys4") ||
        !ck(cudaMalloc(&d_tv, 8u * 16u * 4), "s4 tv") ||
        !ck(cudaMalloc(&d_tt, 8u * 16u * 4), "s4 tt"))
        return false;
    cudaMemcpy(dw, s4.data(), s4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw_ref, gguf.data(), gguf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    strata::kernels::native_quantize_q8_1(dx, dx_q8, n_in, 8, s);
    strata::kernels::native_head_split4_register(dw, rho.data(), n_in, n_out);

    bool ok = true;
    const std::size_t qcol = strata::kernels::native_q8_1_bytes(n_in, 1);
    std::vector<float> y1_all(8u * n_out);
    for (int j = 0; j < 8; ++j) {
        strata::kernels::native_mmvq(8, dw, static_cast<const uint8_t*>(dx_q8) + std::size_t(j) * qcol,
                                     dy_ref + std::size_t(j) * n_out, n_in, n_out, 1, s);
    }
    cudaStreamSynchronize(s);
    cudaMemcpy(y1_all.data(), dy_ref, y1_all.size() * 4, cudaMemcpyDeviceToHost);

    // 1. Check Split4 Full T=1..8 bitwise exact vs T=1 single-column calls + reference GGUF Q8_0
    for (int T : {1, 4, 5, 7, 8}) {
        strata::kernels::native_mmvq(8, dw, dx_q8, dy_s4, n_in, n_out, T, s);
        cudaStreamSynchronize(s);
        std::vector<float> ys((std::size_t) T * n_out);
        cudaMemcpy(ys.data(), dy_s4, ys.size() * 4, cudaMemcpyDeviceToHost);
        long long bit_diffs = 0;
        for (std::size_t i = 0; i < ys.size(); ++i) {
            uint32_t a, b;
            std::memcpy(&a, &ys[i], 4);
            std::memcpy(&b, &y1_all[i], 4);
            if (a != b) ++bit_diffs;
        }
        if (bit_diffs != 0) ok = false;
        std::printf("Split4 Full (4096x2048) T=%d: %lld bitwise diffs vs T=1  %s\n",
                    T, bit_diffs, bit_diffs == 0 ? "ok" : "MISMATCH");
    }
    // Check T=1 Split4 Full vs unregistered GGUF Q8_0 (0-ULP on wave64, <=1e-5 on CUDA layout)
    strata::kernels::native_mmvq(8, dw_ref, dx_q8, dy_s4, n_in, n_out, 1, s);
    cudaStreamSynchronize(s);
    std::vector<float> ygg(n_out);
    cudaMemcpy(ygg.data(), dy_s4, ygg.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0, big = 0;
    for (int i = 0; i < n_out; ++i) {
        worst = std::max(worst, std::fabs((double) y1_all[i] - (double) ygg[i]));
        big = std::max(big, std::fabs((double) ygg[i]));
    }
    const bool ok_gg = worst <= 1e-5 * std::max(big, 1e-9);
    if (!ok_gg) ok = false;
    std::printf("Split4 Full vs GGUF Q8_0 T=1: max diff %.3g of %.3g (%.2g)  %s\n",
                worst, big, worst / std::max(big, 1e-9), ok_gg ? "ok" : "MISMATCH");

    // 2. Check Split4 Top16 exactness vs CPU Top-16 over exact logits
    for (int nc : {1, 4, 7, 8}) {
        const bool ran = strata::kernels::native_head_split4_topk16(dw, dx_q8, nullptr, n_in, n_out, nc, d_tv, d_tt, s);
        cudaStreamSynchronize(s);
        if (!ran) { ok = false; continue; }
        std::vector<float> tv(nc * 16);
        std::vector<int32_t> tt(nc * 16);
        cudaMemcpy(tv.data(), d_tv, tv.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(tt.data(), d_tt, tt.size() * 4, cudaMemcpyDeviceToHost);
        int miss = 0;
        for (int j = 0; j < nc; ++j) {
            std::vector<std::pair<float, int>> v(n_out);
            for (int r = 0; r < n_out; ++r) v[r] = {y1_all[(std::size_t) j * n_out + r], r};
            std::partial_sort(v.begin(), v.begin() + 16, v.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < 16; ++k) {
                uint32_t a, b;
                std::memcpy(&a, &tv[j * 16 + k], 4);
                std::memcpy(&b, &v[k].first, 4);
                if (tt[j * 16 + k] != v[k].second || a != b) ++miss;
            }
        }
        if (miss != 0) ok = false;
        std::printf("Split4 Top16 (4096x2048) nc=%d: %d/%d exact 0-ULP Top-16  %s\n",
                    nc, nc * 16 - miss, nc * 16, miss == 0 ? "ok" : "MISMATCH");
    }

    strata::kernels::native_head_soa_unregister(dw);
    cudaFree(dw); cudaFree(dw_ref); cudaFree(dx); cudaFree(dx_q8);
    cudaFree(dy_ref); cudaFree(dy_s4); cudaFree(d_tv); cudaFree(d_tt);

    if (do_bench && ok) {
        // Real Qwen4-35B-A3B LM head shape: 248,320 x 2,048 (3,880 tiles, 540.3 MB full / 286.1 MB Plane A)
        const int bn_out = 248320, bn_tiles = bn_out / 64;
        const std::size_t bbytes = std::size_t(bn_tiles) * tile_bytes;
        void *bw = nullptr, *bx_q8 = nullptr;
        float *by = nullptr, *btv = nullptr;
        int32_t* btt = nullptr;
        if (cudaMalloc(&bw, bbytes) == cudaSuccess &&
            cudaMalloc(&bx_q8, strata::kernels::native_q8_1_bytes(n_in, 8)) == cudaSuccess &&
            cudaMalloc(&by, 8u * bn_out * 4) == cudaSuccess &&
            cudaMalloc(&btv, 8u * 16u * 4) == cudaSuccess &&
            cudaMalloc(&btt, 8u * 16u * 4) == cudaSuccess) {
            cudaMemset(bw, 0x3c, bbytes);
            cudaMemset(bx_q8, 0x11, strata::kernels::native_q8_1_bytes(n_in, 8));
            std::vector<float> brho(bn_out, 1.0f);
            strata::kernels::native_head_split4_register(bw, brho.data(), n_in, bn_out);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            auto bench = [&](const char* label, double bytes_mb, auto fn) {
                for (int i = 0; i < 15; ++i) fn();
                cudaStreamSynchronize(s);
                cudaEventRecord(e0, s);
                for (int i = 0; i < 80; ++i) fn();
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                const double us = (ms * 1000.0) / 80.0;
                std::printf("  %-30s: %7.2f us  (%5.1f GB/s)\n", label, us, (bytes_mb * 1e6) / (us * 1e-6) / 1e9);
            };
            std::printf("\n=== Split4 LM Head Bench (248,320 x 2,048: 540.3 MB Full / 286.1 MB Plane A) ===\n");
            for (int T : {1, 4, 5, 7, 8}) {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "Split4 Full  (Verify) T=%d", T);
                bench(buf, (double) bbytes / 1e6, [&] { strata::kernels::native_mmvq(8, bw, bx_q8, by, n_in, bn_out, T, s); });
            }
            for (int nc : {4, 7, 8}) {
                char buf[48];
                std::snprintf(buf, sizeof(buf), "Split4 Top16 (Draft)  nc=%d", nc);
                bench(buf, (double) bn_tiles * nb * 1152.0 / 1e6, [&] {
                    strata::kernels::native_head_split4_topk16(bw, bx_q8, nullptr, n_in, bn_out, nc, btv, btt, s);
                });
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            strata::kernels::native_head_soa_unregister(bw);
        }
        if (bw) cudaFree(bw); if (bx_q8) cudaFree(bx_q8);
        if (by) cudaFree(by); if (btv) cudaFree(btv); if (btt) cudaFree(btt);
    }
    return ok;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    bool split4_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--split4-bench") == 0) split4_bench = true;
    }
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;

    Totals on, off;
    const int bad = sweep(true, s, on);
    const int bad_off = sweep(false, s, off);
    strata::kernels::native_mmvq_set_multi_exact(true);   // back to the default

    std::printf("\nmulti_exact on:   %lld outputs compared, %lld differ bitwise, %lld non-finite\n",
                on.checked, on.diff, on.nonfinite);
    std::printf("multi_exact off:  %lld outputs compared, %lld differ bitwise (%lld on finite outputs, %lld at T > %d)\n",
                off.checked, off.diff, off.diff_finite, off.diff_finite_wide, COINCIDE_MAX_T);

    if (on.nonfinite != 0 || off.nonfinite != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %lld non-finite outputs from finite scales and activations: the "
                    "bit comparison is only meaningful on finite outputs.\n", on.nonfinite + off.nonfinite);
        return 1;
    }
    if (bad != 0 || bad_off != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d case(s) with multi_exact on differ from single-column calls "
                    "or did not run, %d case(s) did not run with it off. If they differ, the sentence in "
                    "native_mmvq.hpp does not hold, and neither does the bit-exactness verify.hpp claims.\n",
                    bad, bad_off);
        return 1;
    }
#if defined(STRATA_HIP_GFX906)
    if (!test_split4(s, split4_bench)) {
        std::printf("\nmmvq_multi_parity: FAILED (Split4 parity mismatch).\n");
        return 1;
    }
#else
    (void) split4_bench;
#endif
    // THE NEGATIVE CONTROL, asserted where it can see something: past T = 4 the generic layout is a different one,
    // so if it still finds no difference the comparison cannot tell the layouts apart and the pass proves nothing.
#if defined(STRATA_HIP_GFX906)
    // gfx906: the wave64 layout (one wavefront per row) is the same kernel for every column count, so multi_exact
    // has nothing to switch and the control cannot see a difference.  The control with power is the CUDA layout:
    // ctest's mmvq_multi_parity_cuda_layout runs this with STRATA_MMVQ_WAVE=0.
    if (off.powerless_cases != 0 && !(std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0")) {
        std::printf("\nmmvq_multi_parity: ok (gfx906 wave64 layout: every column count runs the same exact kernel, "
                    "so the negative control has no other layout to find; mmvq_multi_parity_cuda_layout checks it).\n");
        return 0;
    }
#endif
    if (off.powerless_cases != 0) {
        std::printf("\nmmvq_multi_parity: FAILED (no power). In %d case(s) no output differs with multi_exact off at "
                    "any T > %d, where the generic layout is not the exact one: for those cases this comparison "
                    "cannot tell the two layouts apart, so their pass above proves nothing.\n", off.powerless_cases,
                    COINCIDE_MAX_T);
        return 1;
    }
    std::printf("\nmmvq_multi_parity: ok. With multi_exact on every column is bitwise equal to a single-column "
                "call; with it off the control finds differences at T > %d in every case, so the comparison has "
                "power.\n",
                COINCIDE_MAX_T);
    return 0;
}
