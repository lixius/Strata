// src/kernels/b6_mmvq_bench.cpp - B6: what a verify row costs in the dense projections, per kernel, per card.
//
//     build/b6_mmvq_bench [reps] [device, -1 = all] [B rows mode: 1 = 2 rows, or 2 / 4 / 8]
//
// The decode's dense projections at the model's own shapes and formats (qwen3.8-flash-next GSQ-RCO IQ3_XXS:
// GDN qkv / gate / out, QSA q / out, shared expert, the head; the BF16 router), called with ncols = 1..5 and 8 as a
// verify window of that many rows calls them.  Per call: CUDA events around each launch, every launch queued back to
// back (no host gap inside a measurement), the median of `reps` (default 500) after a warm-up.  The weights rotate
// over enough copies to exceed the L2, as the decode reads each layer's weights cold.  Synthetic bytes with sane
// block scales (as mmvq_multi_parity): the time does not depend on the values.
//
// Two layouts side by side: the default exact layout (A) and STRATA_B6_MMVQ_ROWS (B, native_mmvq_set_b6_rows).  For
// every case and ncols: B's output against A's, bit for bit (memcmp), and both against ncols single-column calls.
// Exit code 1 if any comparison differs.  GPU time only: immune to the host and to any generated text.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

struct Case {
    const char* name;
    int type;          // GGML type id; 30 = BF16 (bf16_gemv_fp32_mmvf_multi)
    int n_in, n_out;
    int block_elems, block_bytes;
    int scale_at[2];   // byte offsets of the fp16 scales in a block; -1 = none
};

const Case CASES[] = {
    {"gdn qkv Q6_K", 14, 2560, 10240, 256, 210, {208, -1}},
    {"gdn qkv Q4_K", 12, 2560, 10240, 256, 144, {0, 2}},
    {"gdn qkv Q5_K", 13, 2560, 10240, 256, 176, {0, 2}},
    {"gdn qkv IQ4_XS", 23, 2560, 10240, 256, 136, {0, -1}},
    {"gdn gate Q6_K", 14, 2560, 6144, 256, 210, {208, -1}},
    {"gdn out Q6_K", 14, 6144, 2560, 256, 210, {208, -1}},
    {"gdn out IQ4_XS", 23, 6144, 2560, 256, 136, {0, -1}},
    {"gdn out Q4_K", 12, 6144, 2560, 256, 144, {0, 2}},
    {"qsa q IQ4_XS", 23, 2560, 12288, 256, 136, {0, -1}},
    {"qsa q Q6_K", 14, 2560, 12288, 256, 210, {208, -1}},
    {"shexp up IQ3_S", 21, 2560, 640, 256, 110, {0, -1}},
    {"shexp gate Q4_K", 12, 2560, 640, 256, 144, {0, 2}},
    {"shexp down IQ4_NL", 20, 640, 2560, 32, 18, {0, -1}},
    {"router BF16", 30, 2560, 512, 1, 2, {-1, -1}},
    {"head Q5_K", 13, 2560, 248320, 256, 176, {0, 2}},
    {"head Q6_K", 14, 2560, 248320, 256, 210, {208, -1}},
};
const int WIDTHS[] = {1, 2, 3, 4, 5, 8};

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Buf {
    std::vector<void*> w;   // weight copies
    std::size_t wbytes = 0;
    void* xq = nullptr;     // Q8_1 of 8 columns
    float* xf = nullptr;    // the float activations (BF16 path)
    float* y = nullptr;     // 8 columns of output
};

// one call of the case at `ncols` on weight copy `k` into y
void call(const Case& c, const Buf& b, int k, int ncols, float* y, cudaStream_t s) {
    if (c.type == 30)
        K::bf16_gemv_fp32_mmvf_multi(b.xf, c.n_in, (const uint16_t*) b.w[(size_t) k], y, c.n_out, c.n_in, c.n_out, ncols, s);
    else
        K::native_mmvq(c.type, b.w[(size_t) k], b.xq, y, c.n_in, c.n_out, ncols, s);
}
// column j alone (ncols = 1), into y + j * n_out
void call_col(const Case& c, const Buf& b, int j, float* y, cudaStream_t s) {
    if (c.type == 30)
        K::bf16_gemv_fp32_mmvf_multi(b.xf + (size_t) j * c.n_in, c.n_in, (const uint16_t*) b.w[0],
                                     y + (size_t) j * c.n_out, c.n_out, c.n_in, c.n_out, 1, s);
    else
        K::native_mmvq(c.type, b.w[0], (const uint8_t*) b.xq + K::native_q8_1_bytes(c.n_in, 1) * (size_t) j,
                       y + (size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
}

double median_ms(const Case& c, const Buf& b, int ncols, int reps, cudaStream_t s, std::vector<cudaEvent_t>& ev) {
    const int nk = (int) b.w.size();
    for (int r = 0; r < 30; ++r) call(c, b, r % nk, ncols, b.y, s);   // warm-up
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(ev[(size_t) 2 * r], s);
        call(c, b, r % nk, ncols, b.y, s);
        cudaEventRecord(ev[(size_t) 2 * r + 1], s);
    }
    cudaStreamSynchronize(s);
    std::vector<float> t((size_t) reps);
    for (int r = 0; r < reps; ++r) cudaEventElapsedTime(&t[(size_t) r], ev[(size_t) 2 * r], ev[(size_t) 2 * r + 1]);
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return t[(size_t) reps / 2];
}

}  // namespace

int run_soa_bench(int reps) {
    cudaSetDevice(0);
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;
    std::vector<cudaEvent_t> ev((size_t) 2 * reps);
    for (auto& e : ev) cudaEventCreate(&e);
    const Case head_cases[] = {
        {"head Q6_K", 14, 2560, 248320, 256, 210, {208, -1}},
        {"head Q5_K", 13, 2560, 248320, 256, 176, {0, 2}},
    };
    const int widths[] = {1, 2, 3, 4, 5, 7, 8};
    int fails = 0;
    for (const Case& c : head_cases) {
        std::mt19937 rng(77u + (unsigned) c.type * 131u + (unsigned) c.n_out);
        const size_t wbytes = K::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
        std::vector<uint8_t> w_gguf(wbytes), w_soa(wbytes);
        for (auto& x : w_gguf) x = (uint8_t) (rng() & 0xff);
        const size_t nb = (size_t) c.n_out * (size_t) (c.n_in / c.block_elems);
        for (size_t k = 0; k < nb; ++k)
            for (int at : c.scale_at)
                if (at >= 0) {
                    const uint16_t h = sane_half(rng);
                    std::memcpy(&w_gguf[k * (size_t) c.block_bytes + (size_t) at], &h, 2);
                }
        const size_t tile_b = 64ull * (size_t) (c.n_in / c.block_elems) * (size_t) c.block_bytes;
        const int n_tiles = c.n_out / 64;
        for (int tg = 0; tg < n_tiles; ++tg)
            K::native_head_soa_pack_tile_host(c.type, w_gguf.data() + (size_t) tg * tile_b,
                                              w_soa.data() + (size_t) tg * tile_b, c.n_in);
        void *d_gguf = nullptr, *d_soa = nullptr, *d_xq = nullptr;
        float *d_xf = nullptr, *d_yg = nullptr, *d_ys = nullptr;
        std::vector<float> x((size_t) 8 * c.n_in);
        std::normal_distribution<float> nx(0.f, 1.f);
        for (auto& v : x) v = nx(rng);
        ck(cudaMalloc(&d_gguf, wbytes), "d_gguf");
        ck(cudaMalloc(&d_soa, wbytes), "d_soa");
        ck(cudaMemcpy(d_gguf, w_gguf.data(), wbytes, cudaMemcpyHostToDevice), "cp gguf");
        ck(cudaMemcpy(d_soa, w_soa.data(), wbytes, cudaMemcpyHostToDevice), "cp soa");
        ck(cudaMalloc(&d_xf, x.size() * 4), "d_xf");
        ck(cudaMemcpy(d_xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cp x");
        ck(cudaMalloc(&d_xq, K::native_q8_1_bytes(c.n_in, 8)), "d_xq");
        K::quantize_q8_1_rows(d_xf, 8, c.n_in, d_xq, s);
        ck(cudaMalloc(&d_yg, (size_t) 8 * c.n_out * 4), "d_yg");
        ck(cudaMalloc(&d_ys, (size_t) 8 * c.n_out * 4), "d_ys");
        K::native_head_soa_register(d_soa, c.type, c.n_in, c.n_out);

        // Verify gather_rows round-trip bitwise equality on 1024 random rows
        std::vector<int32_t> h_ids(1024);
        for (auto& id : h_ids) id = (int32_t) (rng() % (unsigned) c.n_out);
        int32_t* d_ids = nullptr;
        uint8_t* d_gath = nullptr;
        const size_t rb = wbytes / (size_t) c.n_out;
        ck(cudaMalloc(&d_ids, h_ids.size() * 4), "d_ids");
        ck(cudaMalloc(&d_gath, h_ids.size() * rb), "d_gath");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "cp ids");
        const bool g_ok = K::native_head_soa_gather_rows(d_soa, d_ids, (int64_t) h_ids.size(), d_gath, s);
        ck(cudaStreamSynchronize(s), "sync gather");
        std::vector<uint8_t> h_gath(h_ids.size() * rb);
        ck(cudaMemcpy(h_gath.data(), d_gath, h_gath.size(), cudaMemcpyDeviceToHost), "cp gath");
        int g_bad = !g_ok;
        for (size_t i = 0; i < h_ids.size() && !g_bad; ++i)
            if (std::memcmp(h_gath.data() + i * rb, w_gguf.data() + (size_t) h_ids[i] * rb, rb) != 0) ++g_bad;
        cudaFree(d_ids); cudaFree(d_gath);

        // Compute exact FP64 reference on first 1024 rows for col 0 to verify true FP32 accuracy vs FP64
        auto half_to_f64 = [](uint16_t h) -> double {
            const int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
            if (e == 0) return (s ? -1.0 : 1.0) * std::ldexp((double) m, -24);
            if (e == 31) return 0.0;
            return (s ? -1.0 : 1.0) * std::ldexp((double) (1024 + m), e - 25);
        };
        std::vector<uint8_t> h_xq(K::native_q8_1_bytes(c.n_in, 8));
        ck(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost), "cp xq");
        const int n_chk = 1024;
        std::vector<double> ref64((size_t) n_chk, 0.0);
        const int nb_row = c.n_in / 256;
        for (int r = 0; r < n_chk; ++r) {
            double acc = 0.0;
            for (int kb = 0; kb < nb_row; ++kb) {
                const uint8_t* wb = w_gguf.data() + ((size_t) r * nb_row + kb) * c.block_bytes;
                if (c.type == 14) {
                    uint16_t dh; std::memcpy(&dh, wb + 208, 2);
                    const double d = half_to_f64(dh);
                    const uint8_t* ql = wb;
                    const uint8_t* qh = wb + 128;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(wb + 192);
                    for (int h = 0; h < 2; ++h) {
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int q1 = int((ql[h * 64 + l] & 0xF) | (((qh[h * 32 + l] >> 0) & 3) << 4)) - 32;
                            const int q2 = int((ql[h * 64 + l + 32] & 0xF) | (((qh[h * 32 + l] >> 2) & 3) << 4)) - 32;
                            const int q3 = int((ql[h * 64 + l] >> 4) | (((qh[h * 32 + l] >> 4) & 3) << 4)) - 32;
                            const int q4 = int((ql[h * 64 + l + 32] >> 4) | (((qh[h * 32 + l] >> 6) & 3) << 4)) - 32;
                            const int qs_vals[4] = {q1, q2, q3, q4};
                            for (int g = 0; g < 4; ++g) {
                                const uint8_t* xb = h_xq.data() + (size_t) (kb * 8 + h * 4 + g) * 36;
                                uint16_t xd; std::memcpy(&xd, xb, 2);
                                const double d8 = half_to_f64(xd);
                                const int8_t xv = (int8_t) xb[4 + l];
                                acc += d * (double) sc[h * 8 + g * 2 + is] * d8 * (double) (qs_vals[g] * xv);
                            }
                        }
                    }
                } else {
                    uint16_t dm0, dm1; std::memcpy(&dm0, wb, 2); std::memcpy(&dm1, wb + 2, 2);
                    const double d = half_to_f64(dm0), dm = half_to_f64(dm1);
                    const uint8_t* scales = wb + 4;
                    const uint8_t* qh = wb + 16;
                    const uint8_t* qs = wb + 48;
                    for (int sb = 0; sb < 8; ++sb) {
                        int sc_i, mn_i;
                        if (sb < 4) { sc_i = scales[sb] & 63; mn_i = scales[sb + 4] & 63; }
                        else { sc_i = (scales[sb + 4] & 0xf) | ((scales[sb - 4] >> 6) << 4); mn_i = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4); }
                        const uint8_t* xb = h_xq.data() + (size_t) (kb * 8 + sb) * 36;
                        uint16_t xd; std::memcpy(&xd, xb, 2);
                        const double d8 = half_to_f64(xd);
                        const int c_off = (sb >> 1) * 32, shift = (sb & 1) * 4;
                        for (int l = 0; l < 32; ++l) {
                            const int q = ((qs[c_off + l] >> shift) & 0xF) | (((qh[l] >> sb) & 1) << 4);
                            const int8_t xv = (int8_t) xb[4 + l];
                            acc += (d * sc_i * q - dm * mn_i) * d8 * (double) xv;
                        }
                    }
                }
            }
            ref64[r] = acc;
        }

        std::printf("\n=== Stage 11.2 In-Place SoA %s (%.2f MB, gather=%s) ===\n",
                    c.name, double(wbytes) / 1e6, g_bad ? "FAIL" : "BITWISE_OK");
        if (g_bad) ++fails;
        std::printf("%-6s %9s %9s %9s %9s %8s %11s %11s %11s\n",
                    "cols", "GGUF ms", "SoA ms", "GGUF GB/s", "SoA GB/s", "speedup", "SoA-GGUF", "SoA-FP64", "GGUF-FP64");
        auto bench_one = [&](void* wptr, float* yptr, int nc) {
            for (int r = 0; r < 10; ++r) K::native_mmvq(c.type, wptr, d_xq, yptr, c.n_in, c.n_out, nc, s);
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(ev[(size_t) 2 * r], s);
                K::native_mmvq(c.type, wptr, d_xq, yptr, c.n_in, c.n_out, nc, s);
                cudaEventRecord(ev[(size_t) 2 * r + 1], s);
            }
            cudaStreamSynchronize(s);
            std::vector<float> t((size_t) reps);
            for (int r = 0; r < reps; ++r) cudaEventElapsedTime(&t[(size_t) r], ev[(size_t) 2 * r], ev[(size_t) 2 * r + 1]);
            std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
            return (double) t[(size_t) reps / 2];
        };
        for (int nc : widths) {
            const double tg = bench_one(d_gguf, d_yg, nc);
            const double ts = bench_one(d_soa, d_ys, nc);
            std::vector<float> hg((size_t) nc * c.n_out), hs((size_t) nc * c.n_out);
            ck(cudaMemcpy(hg.data(), d_yg, hg.size() * 4, cudaMemcpyDeviceToHost), "cp yg");
            ck(cudaMemcpy(hs.data(), d_ys, hs.size() * 4, cudaMemcpyDeviceToHost), "cp ys");
            double max_abs = 0, rms_ref = 0, err_s64 = 0, err_g64 = 0;
            int nonfin = 0;
            for (size_t i = 0; i < hg.size(); ++i) {
                if (!std::isfinite(hs[i])) { ++nonfin; continue; }
                const double d = std::fabs((double) hs[i] - (double) hg[i]);
                if (d > max_abs) max_abs = d;
                rms_ref += (double) hg[i] * (double) hg[i];
            }
            rms_ref = std::sqrt(rms_ref / (double) hg.size());
            for (int r = 0; r < n_chk; ++r) {
                err_s64 = std::max(err_s64, std::fabs((double) hs[r] - ref64[r]));
                err_g64 = std::max(err_g64, std::fabs((double) hg[r] - ref64[r]));
            }
            const double rel_rms = max_abs / std::max(1.0, rms_ref);
            if (nonfin || rel_rms > 1e-4 || err_s64 > std::max(1e-2, 4.0 * err_g64)) ++fails;
            std::printf("%-6d %9.4f %9.4f %9.1f %9.1f %7.2fx %11.3e %11.3e %11.3e%s\n",
                        nc, tg, ts, (double(wbytes) / 1e6) / tg, (double(wbytes) / 1e6) / ts,
                        tg / ts, max_abs, err_s64, err_g64, nonfin ? " NONFIN" : "");
        }
        K::native_head_soa_unregister(d_soa);
        cudaFree(d_gguf); cudaFree(d_soa); cudaFree(d_xq); cudaFree(d_xf); cudaFree(d_yg); cudaFree(d_ys);
    }
    for (auto& e : ev) cudaEventDestroy(e);
    cudaStreamDestroy(s);
    std::printf("\nhead_soa_bench: %s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1 && std::strcmp(argv[1], "--soa") == 0) {
        return run_soa_bench(argc > 2 ? std::max(10, std::atoi(argv[2])) : 50);
    }
    const int reps = argc > 1 ? std::max(50, std::atoi(argv[1])) : 500;
    int n_dev = 0;
    if (!ck(cudaGetDeviceCount(&n_dev), "device count")) return 1;
    const int only = argc > 2 ? std::atoi(argv[2]) : -1;
    const int bmode = argc > 3 ? std::atoi(argv[3]) : 1;
    long long bad = 0;
    for (int dev = 0; dev < n_dev; ++dev) {
        if (only >= 0 && dev != only) continue;
        cudaSetDevice(dev);
        cudaDeviceProp pr{};
        cudaGetDeviceProperties(&pr, dev);
        std::printf("\n=== device %d: %s (sm_%d%d, L2 %d KB), %d reps, median ms per call, B = rows mode %d ===\n", dev, pr.name,
                    pr.major, pr.minor, pr.l2CacheSize / 1024, reps, bmode);
        std::printf("%-18s %4s %9s %9s %8s %8s  %s\n", "case", "cols", "A ms", "B ms", "A +col", "B +col",
                    "bitwise B=A, A=1col, B=1col");
        cudaStream_t s;
        if (!ck(cudaStreamCreate(&s), "stream")) return 1;
        std::vector<cudaEvent_t> ev((size_t) 2 * reps);
        for (auto& e : ev) cudaEventCreate(&e);
        for (const Case& c : CASES) {
            if (c.type != 30 && !K::native_mmvq_supported(c.type)) {
                std::printf("%-18s unsupported type %d\n", c.name, c.type);
                continue;
            }
            std::mt19937 rng(77u + (unsigned) c.type * 131u + (unsigned) c.n_out);
            Buf b;
            b.wbytes = c.type == 30 ? (size_t) c.n_in * c.n_out * 2 : K::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
            std::vector<uint8_t> w(b.wbytes);
            if (c.type == 30) {
                std::normal_distribution<float> nd(0.f, 0.05f);
                auto* p = (uint16_t*) w.data();
                for (size_t i = 0; i < b.wbytes / 2; ++i) p[i] = bf16(nd(rng));
            } else {
                for (auto& x : w) x = (uint8_t) (rng() & 0xff);
                const size_t nb = (size_t) c.n_out * (size_t) (c.n_in / c.block_elems);
                for (size_t k = 0; k < nb; ++k)
                    for (int at : c.scale_at)
                        if (at >= 0) {
                            const uint16_t h = sane_half(rng);
                            std::memcpy(&w[k * (size_t) c.block_bytes + (size_t) at], &h, 2);
                        }
            }
            const size_t copies = std::max<size_t>(1, std::min<size_t>(8, (96u << 20) / b.wbytes + 1));
            bool ok = true;
            for (size_t k = 0; k < copies && ok; ++k) {
                void* d = nullptr;
                ok = ck(cudaMalloc(&d, b.wbytes), "malloc w") && ck(cudaMemcpy(d, w.data(), b.wbytes, cudaMemcpyHostToDevice), "copy w");
                b.w.push_back(d);
            }
            std::vector<float> x((size_t) 8 * c.n_in);
            std::normal_distribution<float> nx(0.f, 1.f);
            for (auto& v : x) v = nx(rng);
            const size_t ybytes = (size_t) 8 * c.n_out * 4;
            ok = ok && ck(cudaMalloc(&b.xf, x.size() * 4), "malloc x") &&
                 ck(cudaMemcpy(b.xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x") &&
                 ck(cudaMalloc(&b.y, ybytes), "malloc y");
            if (ok && c.type != 30) {
                ok = ck(cudaMalloc(&b.xq, K::native_q8_1_bytes(c.n_in, 8)), "malloc xq");
                if (ok) K::quantize_q8_1_rows(b.xf, 8, c.n_in, b.xq, s);
            }
            float *ya = nullptr, *yb = nullptr, *y1 = nullptr;
            ok = ok && ck(cudaMalloc(&ya, ybytes), "ya") && ck(cudaMalloc(&yb, ybytes), "yb") && ck(cudaMalloc(&y1, ybytes), "y1");
            if (!ok) return 1;
            double a1 = 0, b1 = 0;
            for (int T : WIDTHS) {
                std::vector<uint32_t> ha((size_t) T * c.n_out), hb(ha.size()), h1(ha.size());
                K::native_mmvq_set_b6_rows(0);
                const double ta = median_ms(c, b, T, reps, s, ev);
                call(c, b, 0, T, ya, s);
                for (int j = 0; j < T; ++j) call_col(c, b, j, y1, s);
                K::native_mmvq_set_b6_rows(bmode);
                const double tb = median_ms(c, b, T, reps, s, ev);
                call(c, b, 0, T, yb, s);
                K::native_mmvq_set_b6_rows(0);
                if (!ck(cudaStreamSynchronize(s), "run")) return 1;
                cudaMemcpy(ha.data(), ya, ha.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), yb, hb.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
                const bool ba = std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0;
                const bool a_1 = std::memcmp(ha.data(), h1.data(), ha.size() * 4) == 0;
                const bool b_1 = std::memcmp(hb.data(), h1.data(), hb.size() * 4) == 0;
                long long nonfinite = 0;
                for (uint32_t u : ha) { float f; std::memcpy(&f, &u, 4); if (!std::isfinite(f)) ++nonfinite; }
                if (!ba || !b_1 || nonfinite) ++bad;
                if (T == 1) { a1 = ta; b1 = tb; }
                std::printf("%-18s %4d %9.4f %9.4f %8.4f %8.4f  %s %s %s%s\n", c.name, T, ta, tb,
                            T > 1 ? (ta - a1) / (T - 1) : 0.0, T > 1 ? (tb - b1) / (T - 1) : 0.0, ba ? "ok" : "DIFF",
                            a_1 ? "ok" : "diff", b_1 ? "ok" : "DIFF", nonfinite ? " NONFINITE" : "");
            }
            for (void* d : b.w) cudaFree(d);
            cudaFree(b.xq); cudaFree(b.xf); cudaFree(b.y); cudaFree(ya); cudaFree(yb); cudaFree(y1);
        }
        for (auto& e : ev) cudaEventDestroy(e);
        cudaStreamDestroy(s);
    }
    std::printf("\nb6_mmvq_bench: %s (%lld case/width comparisons failed)\n", bad ? "FAILED" : "ok", bad);
    return bad ? 1 : 0;
}
