// engine/src/kernels/gfx906_moe_prefill_parity.cu
// Stage Q4-17 Pillar A: Fast standalone parity + microbenchmark (~10s compile, zero iq_kernels.cu dependency)
// for gfx906_moe_prefill_soa64.cuh (Q5_K & Q6_K MoE FFN Prefill, SoA64 + Raw GGUF + Mixed Loan).
#define STRATA_GFX906_MOE_PF_STANDALONE 1

#include "gfx906_moe_prefill_soa64.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::gfx906_moe_pf;

#define HIP_CK(call)                                                                                    \
    do {                                                                                                \
        hipError_t _e = (call);                                                                         \
        if (_e != hipSuccess) {                                                                         \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e));   \
            std::exit(2);                                                                               \
        }                                                                                               \
    } while (0)

__global__ void tiles_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, int bm,
                             int32_t* __restrict__ tile_off) {
    __shared__ int s[256];
    const int ng = *n_groups, tid = threadIdx.x;
    const int per = (ng + 255) / 256;
    const int g0 = min(ng, tid * per), g1 = min(ng, g0 + per);
    int sum = 0;
    for (int g = g0; g < g1; ++g) sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    s[tid] = sum;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = tid >= o ? s[tid - o] : 0;
        __syncthreads();
        s[tid] += v;
        __syncthreads();
    }
    int run = s[tid] - sum;
    for (int g = g0; g < g1; ++g) {
        tile_off[g] = run;
        run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    }
    if (tid == 255) tile_off[ng] = s[255];
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static std::vector<uint8_t> make_random_kquant_raw(int t, int n_rows, int K, std::mt19937& rng) {
    const int nb = K / 256;
    const size_t blk = (t == 13) ? 176u : 210u;
    std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * nb * blk);
    std::uniform_int_distribution<int> byte_d(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : raw) b = static_cast<uint8_t>(byte_d(rng));
    for (size_t o = 0; o < raw.size(); o += blk) {
        const uint16_t h0 = static_cast<uint16_t>((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        if (t == 14) {
            std::memcpy(&raw[o + 208], &h0, 2);
        } else {
            const uint16_t h1 = static_cast<uint16_t>((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&raw[o + 0], &h0, 2);
            std::memcpy(&raw[o + 2], &h1, 2);
        }
    }
    return raw;
}

// Host repack matching gfx906_repack_q5k_soa64_kernel / gfx906_repack_q6k_soa64_kernel byte-for-byte
static std::vector<uint8_t> repack_to_soa64(int t, const std::vector<uint8_t>& raw, int n_rows, int K) {
    const int nb = K / 256;
    const size_t blk = (t == 13) ? 176u : 210u;
    const size_t tile_b = (t == 13) ? 11264u : 13440u;
    std::vector<uint8_t> dst(raw.size(), 0);
    for (int row = 0; row < n_rows; ++row) {
        const int rt = row >> 6;
        const int l  = row & 63;
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* sp = raw.data() + (static_cast<size_t>(row) * nb + kb) * blk;
            uint8_t* tp = dst.data() + (static_cast<size_t>(rt) * nb + kb) * tile_b;
            if (t == 13) {
                std::memcpy(tp + static_cast<size_t>(l) * 4u, sp, 4u);
                for (int i = 0; i < 3; ++i)
                    std::memcpy(tp + 256u + static_cast<size_t>(i) * 256u + static_cast<size_t>(l) * 4u, sp + 4u + i * 4u, 4u);
                for (int i = 0; i < 2; ++i)
                    std::memcpy(tp + 1024u + static_cast<size_t>(i) * 1024u + static_cast<size_t>(l) * 16u, sp + 16u + i * 16u, 16u);
                for (int i = 0; i < 8; ++i)
                    std::memcpy(tp + 3072u + static_cast<size_t>(i) * 1024u + static_cast<size_t>(l) * 16u, sp + 48u + i * 16u, 16u);
            } else {
                std::memcpy(tp + static_cast<size_t>(l) * 2u, sp + 208u, 2u);
                for (int i = 0; i < 4; ++i)
                    std::memcpy(tp + 128u + static_cast<size_t>(i) * 256u + static_cast<size_t>(l) * 4u, sp + 192u + i * 4u, 4u);
                for (int i = 0; i < 8; ++i)
                    std::memcpy(tp + 1152u + static_cast<size_t>(i) * 1024u + static_cast<size_t>(l) * 16u, sp + i * 16u, 16u);
                for (int i = 0; i < 4; ++i)
                    std::memcpy(tp + 9344u + static_cast<size_t>(i) * 1024u + static_cast<size_t>(l) * 16u, sp + 128u + i * 16u, 16u);
            }
        }
    }
    return dst;
}

static std::vector<double> dequant_raw_row_f64(int t, const uint8_t* row_ptr, int K) {
    const int nb = K / 256;
    std::vector<double> out(K, 0.0);
    for (int sb = 0; sb < nb; ++sb) {
        if (t == 13) {
            const uint8_t* b = row_ptr + static_cast<size_t>(sb) * 176u;
            uint16_t d16 = 0, dm16 = 0;
            std::memcpy(&d16, b, 2);
            std::memcpy(&dm16, b + 2, 2);
            const double d = f16_to_f32(d16);
            const double dmin = f16_to_f32(dm16);
            const uint8_t* scb = b + 4;
            const uint8_t* qh  = b + 16;
            const uint8_t* qs  = b + 48;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t sc, m;
                if (ib < 4) { sc = scb[ib] & 63u; m = scb[ib + 4] & 63u; }
                else {
                    sc = (scb[ib + 4] & 15u) | ((scb[ib - 4] >> 6) << 4);
                    m  = (scb[ib + 4] >> 4)  | ((scb[ib] >> 6) << 4);
                }
                const double ds = d * static_cast<double>(sc);
                const double dm = dmin * static_cast<double>(m);
                const uint8_t* q = qs + 32 * (ib >> 1);
                for (int j = 0; j < 32; ++j) {
                    const int nib = (ib & 1) ? (q[j] >> 4) : (q[j] & 15);
                    const int hi  = ((qh[j] >> ib) & 1) << 4;
                    out[sb * 256 + ib * 32 + j] = ds * static_cast<double>(nib | hi) - dm;
                }
            }
        } else {
            const uint8_t* b = row_ptr + static_cast<size_t>(sb) * 210u;
            const uint8_t* ql = b;
            const uint8_t* qh = b + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
            uint16_t d16 = 0;
            std::memcpy(&d16, b + 208, 2);
            const double d = f16_to_f32(d16);
            for (int h = 0; h < 2; ++h) {
                for (int pair = 0; pair < 2; ++pair) {
                    const uint8_t* qlp = ql + 64 * h + 32 * pair;
                    const uint8_t* qhp = qh + 32 * h;
                    const int ib0 = 4 * h + pair;
                    const int ib1 = 4 * h + pair + 2;
                    for (int j = 0; j < 32; ++j) {
                        const int s0 = sc[ib0 * 2 + (j >> 4)];
                        const int s1 = sc[ib1 * 2 + (j >> 4)];
                        const int q0 = ((qlp[j] & 15) | (((qhp[j] >> (2 * pair)) & 3) << 4)) - 32;
                        const int q1 = ((qlp[j] >> 4) | (((qhp[j] >> (2 * pair + 4)) & 3) << 4)) - 32;
                        out[sb * 256 + ib0 * 32 + j] = d * static_cast<double>(s0 * q0);
                        out[sb * 256 + ib1 * 32 + j] = d * static_cast<double>(s1 * q1);
                    }
                }
            }
        }
    }
    return out;
}

static void quantize_f32_to_i8q81(const std::vector<float>& x, int n_rows, int K, std::vector<uint8_t>& out,
                                  std::vector<double>& deq_out) {
    const int nb = K / 32;
    out.assign(static_cast<size_t>(n_rows) * nb * 36u, 0);
    deq_out.assign(static_cast<size_t>(n_rows) * K, 0.0);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
                amax = std::max(amax, std::fabs(x[static_cast<size_t>(r) * K + b * 32 + i]));
            const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const float d     = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 36u;
            std::memcpy(dst, &d, 4);
            for (int i = 0; i < 32; ++i) {
                int q = amax > 0.0f ? static_cast<int>(std::nearbyint(x[static_cast<size_t>(r) * K + b * 32 + i] * d_inv)) : 0;
                q = std::max(-127, std::min(127, q));
                dst[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                deq_out[static_cast<size_t>(r) * K + b * 32 + i] = static_cast<double>(d) * static_cast<double>(q);
            }
        }
    }
}

static uint64_t hash_bytes(const void* p, size_t n) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static bool test_parity_case(int gu_type, int d_type, int n_embd, int n_ff,
                             const std::vector<int>& grp_sizes, int base_off,
                             int mode, bool outlier_act, uint32_t seed, hipStream_t stream) {
    // mode: 0 = pure Raw GGUF, 1 = pure SoA64, 2 = mixed 50% SoA64 + 50% Raw GGUF (has_loan=true)
    std::mt19937 rng(seed);
    const int ng = static_cast<int>(grp_sizes.size());
    int total_ent = 0;
    for (int s : grp_sizes) total_ent += s;
    const int cap = base_off + total_ent + 19;
    const int n_tok = std::max(32, total_ent / 2 + 13);
    const int n_blobs = std::max(4, ng);

    const size_t gu_blk = (gu_type == 13) ? 176u : 210u;
    const size_t d_blk  = (d_type  == 13) ? 176u : 210u;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk;
    const size_t d_bytes  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * d_blk;
    const size_t up_off   = gu_bytes;
    const size_t down_off = 2u * gu_bytes;
    const size_t blob_bytes = down_off + d_bytes;
    const size_t slot_stride = (blob_bytes + 255u) & ~size_t(255u);

    std::vector<std::vector<uint8_t>> raw_gate(n_blobs), raw_up(n_blobs), raw_down(n_blobs);
    std::vector<uint8_t> dev_soa_host(static_cast<size_t>(n_blobs) * slot_stride, 0);
    std::vector<uint8_t> dev_raw_host(static_cast<size_t>(n_blobs) * slot_stride, 0);
    for (int b = 0; b < n_blobs; ++b) {
        raw_gate[b] = make_random_kquant_raw(gu_type, n_ff, n_embd, rng);
        raw_up[b]   = make_random_kquant_raw(gu_type, n_ff, n_embd, rng);
        raw_down[b] = make_random_kquant_raw(d_type,  n_embd, n_ff, rng);
        auto sg = repack_to_soa64(gu_type, raw_gate[b], n_ff, n_embd);
        auto su = repack_to_soa64(gu_type, raw_up[b],   n_ff, n_embd);
        auto sd = repack_to_soa64(d_type,  raw_down[b], n_embd, n_ff);
        std::memcpy(dev_soa_host.data() + b * slot_stride,            sg.data(), gu_bytes);
        std::memcpy(dev_soa_host.data() + b * slot_stride + up_off,   su.data(), gu_bytes);
        std::memcpy(dev_soa_host.data() + b * slot_stride + down_off, sd.data(), d_bytes);
        std::memcpy(dev_raw_host.data() + b * slot_stride,            raw_gate[b].data(), gu_bytes);
        std::memcpy(dev_raw_host.data() + b * slot_stride + up_off,   raw_up[b].data(),   gu_bytes);
        std::memcpy(dev_raw_host.data() + b * slot_stride + down_off, raw_down[b].data(), d_bytes);
    }

    uint8_t *d_soa = nullptr, *d_raw = nullptr;
    HIP_CK(hipMalloc(&d_soa, dev_soa_host.size()));
    HIP_CK(hipMalloc(&d_raw, dev_raw_host.size()));
    HIP_CK(hipMemcpy(d_soa, dev_soa_host.data(), dev_soa_host.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_raw, dev_raw_host.data(), dev_raw_host.size(), hipMemcpyHostToDevice));

    // Activations X
    std::normal_distribution<float> nd(0.0f, 0.75f);
    std::vector<float> x_f32(static_cast<size_t>(n_tok) * n_embd);
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_embd; ++k) {
            float v = nd(rng);
            if (outlier_act && (k % 64 == 7 || k % 128 == 91)) v *= 60.0f;
            if (t == 0) v = 0.0f;   // all-zero token edge case
            x_f32[static_cast<size_t>(t) * n_embd + k] = v;
        }
    }
    std::vector<uint8_t> x_q8_h;
    std::vector<double> x_deq;
    quantize_f32_to_i8q81(x_f32, n_tok, n_embd, x_q8_h, x_deq);

    // Build routing tables
    std::vector<unsigned long long> h_ptr(std::max(1, ng), 0);
    std::vector<int32_t> h_start(ng + 1, base_off);
    std::vector<int> h_blob_id(ng, 0);
    for (int g = 0; g < ng; ++g) {
        h_start[g + 1] = h_start[g] + grp_sizes[g];
        const int b = g % n_blobs;
        h_blob_id[g] = b;
        const bool use_soa = (mode == 1) || (mode == 2 && (g % 2 == 0));
        uint8_t* ptr = (use_soa ? d_soa : d_raw) + static_cast<size_t>(b) * slot_stride;
        h_ptr[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr));
    }
    std::vector<int32_t> h_tok(cap), h_dst(cap);
    std::uniform_int_distribution<int> tk_d(0, n_tok - 1);
    for (int e = 0; e < cap; ++e) h_tok[e] = tk_d(rng);
    std::iota(h_dst.begin(), h_dst.end(), 0);
    std::shuffle(h_dst.begin(), h_dst.end(), rng);

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_tile_off = nullptr, *d_tok = nullptr, *d_dst = nullptr;
    uint8_t *d_xq = nullptr, *d_hq = nullptr;
    float* d_out = nullptr;
    HIP_CK(hipMalloc(&d_ptr, std::max(1, ng) * sizeof(unsigned long long)));
    HIP_CK(hipMalloc(&d_start, (ng + 1) * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_ng, sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_tile_off, (ng + 1) * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_tok, cap * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_dst, cap * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_xq, x_q8_h.size()));
    const size_t hq_bytes = static_cast<size_t>(cap) * static_cast<size_t>(n_ff / 32) * 36u;
    HIP_CK(hipMalloc(&d_hq, hq_bytes));
    const size_t out_floats = static_cast<size_t>(cap) * static_cast<size_t>(n_embd);
    HIP_CK(hipMalloc(&d_out, out_floats * sizeof(float)));

    if (ng > 0) HIP_CK(hipMemcpy(d_ptr, h_ptr.data(), ng * sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_start, h_start.data(), (ng + 1) * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_ng, &ng, sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_tok, h_tok.data(), cap * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_dst, h_dst.data(), cap * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_xq, x_q8_h.data(), x_q8_h.size(), hipMemcpyHostToDevice));

    const uint64_t soa_lo = (mode == 0) ? 0ull : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_soa));
    const uint64_t soa_hi = (mode == 0) ? 0ull : (soa_lo + static_cast<uint64_t>(dev_soa_host.size()));
    const bool has_loan   = (mode == 2);
    const int64_t tiles_ub = cap / 64 + std::max(1, ng);

    std::vector<float> out_run[2];
    for (int run = 0; run < 2; ++run) {
        HIP_CK(hipMemsetAsync(d_out, 0xFF, out_floats * sizeof(float), stream));
        HIP_CK(hipMemsetAsync(d_hq, run == 0 ? 0x00 : 0x7F, hq_bytes, stream));
        hipLaunchKernelGGL(tiles_kernel, dim3(1), dim3(256), 0, stream, d_start, d_ng, 64, d_tile_off);
        const bool ok1 = launch_gu_64x128(gu_type, n_embd, n_ff, up_off, down_off,
                                          d_ptr, d_start, d_ng, d_tile_off, d_tok,
                                          d_xq, d_hq, tiles_ub, soa_lo, soa_hi, has_loan, stream);
        const bool ok2 = launch_down_64x128(d_type, n_embd, n_ff, up_off, down_off,
                                            d_ptr, d_start, d_ng, d_tile_off, d_dst,
                                            d_hq, d_out, tiles_ub, soa_lo, soa_hi, has_loan, stream);
        if (!ok1 || !ok2) { std::fprintf(stderr, "launch returned false\n"); return false; }
        HIP_CK(hipStreamSynchronize(stream));
        out_run[run].resize(out_floats);
        HIP_CK(hipMemcpy(out_run[run].data(), d_out, out_floats * sizeof(float), hipMemcpyDeviceToHost));
    }

    bool pass = true;
    if (hash_bytes(out_run[0].data(), out_floats * 4) != hash_bytes(out_run[1].data(), out_floats * 4)) {
        std::printf("  FAIL determinism mismatch (gu=%d d=%d mode=%d)\n", gu_type, d_type, mode);
        pass = false;
    }

    // Check untouched sentinel rows
    std::vector<uint8_t> active_dst(cap, 0);
    for (int e = base_off; e < base_off + total_ent; ++e) active_dst[h_dst[e]] = 1;
    for (int r = 0; r < cap && pass; ++r) {
        if (active_dst[r]) continue;
        for (int c = 0; c < n_embd; ++c) {
            uint32_t u = 0;
            std::memcpy(&u, &out_run[0][static_cast<size_t>(r) * n_embd + c], 4);
            if (u != 0xFFFFFFFFu) {
                std::printf("  FAIL inactive dst row %d col %d overwritten (0x%08x)\n", r, c, u);
                pass = false;
                break;
            }
        }
    }

    // FP64 reference on all active entries (sample up to 64 entries if large)
    // Pre-dequantize blobs used
    std::vector<std::vector<double>> wg_f64(n_blobs), wu_f64(n_blobs), wd_f64(n_blobs);
    for (int b = 0; b < n_blobs; ++b) {
        wg_f64[b].resize(static_cast<size_t>(n_ff) * n_embd);
        wu_f64[b].resize(static_cast<size_t>(n_ff) * n_embd);
        wd_f64[b].resize(static_cast<size_t>(n_embd) * n_ff);
        for (int r = 0; r < n_ff; ++r) {
            auto vg = dequant_raw_row_f64(gu_type, raw_gate[b].data() + static_cast<size_t>(r) * (n_embd / 256) * gu_blk, n_embd);
            auto vu = dequant_raw_row_f64(gu_type, raw_up[b].data()   + static_cast<size_t>(r) * (n_embd / 256) * gu_blk, n_embd);
            std::memcpy(&wg_f64[b][static_cast<size_t>(r) * n_embd], vg.data(), n_embd * sizeof(double));
            std::memcpy(&wu_f64[b][static_cast<size_t>(r) * n_embd], vu.data(), n_embd * sizeof(double));
        }
        for (int r = 0; r < n_embd; ++r) {
            auto vd = dequant_raw_row_f64(d_type, raw_down[b].data() + static_cast<size_t>(r) * (n_ff / 256) * d_blk, n_ff);
            std::memcpy(&wd_f64[b][static_cast<size_t>(r) * n_ff], vd.data(), n_ff * sizeof(double));
        }
    }

    double se = 0.0, sr = 0.0;
    int64_t nonfinite = 0;
    std::vector<float> h_ref_f32(n_ff);
    std::vector<uint8_t> h_q8_dummy;
    std::vector<double> h_deq_f64;
    for (int g = 0; g < ng; ++g) {
        const int b = h_blob_id[g];
        const int e0 = h_start[g], e1 = h_start[g + 1];
        const int step = std::max(1, (e1 - e0) / 8);
        for (int e = e0; e < e1; e += step) {
            const int tok = h_tok[e];
            const int dst_r = h_dst[e];
            const double* xv = &x_deq[static_cast<size_t>(tok) * n_embd];
            for (int f = 0; f < n_ff; ++f) {
                double gv = 0.0, uv = 0.0;
                const double* gr = &wg_f64[b][static_cast<size_t>(f) * n_embd];
                const double* ur = &wu_f64[b][static_cast<size_t>(f) * n_embd];
                for (int k = 0; k < n_embd; ++k) { gv += gr[k] * xv[k]; uv += ur[k] * xv[k]; }
                h_ref_f32[f] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            quantize_f32_to_i8q81(h_ref_f32, 1, n_ff, h_q8_dummy, h_deq_f64);
            for (int c = 0; c < n_embd; ++c) {
                double ref = 0.0;
                const double* dr = &wd_f64[b][static_cast<size_t>(c) * n_ff];
                for (int f = 0; f < n_ff; ++f) ref += dr[f] * h_deq_f64[f];
                const float got = out_run[0][static_cast<size_t>(dst_r) * n_embd + c];
                if (!std::isfinite(got)) { ++nonfinite; continue; }
                const double diff = static_cast<double>(got) - ref;
                se += diff * diff;
                sr += ref * ref;
            }
        }
    }
    const double rel = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
    if (nonfinite > 0 || rel > 5e-4) {
        std::printf("  FAIL gu=%d d=%d %dx%d mode=%d out=%d: rel_l2=%.3e nonfinite=%lld\n",
                    gu_type, d_type, n_embd, n_ff, mode, (int)outlier_act, rel, (long long)nonfinite);
        pass = false;
    } else {
        std::printf("  PASS gu=%d d=%d %dx%d mode=%d out=%d: rel_l2=%.3e\n",
                    gu_type, d_type, n_embd, n_ff, mode, (int)outlier_act, rel);
    }

    HIP_CK(hipFree(d_soa)); HIP_CK(hipFree(d_raw));
    HIP_CK(hipFree(d_ptr)); HIP_CK(hipFree(d_start)); HIP_CK(hipFree(d_ng));
    HIP_CK(hipFree(d_tile_off)); HIP_CK(hipFree(d_tok)); HIP_CK(hipFree(d_dst));
    HIP_CK(hipFree(d_xq)); HIP_CK(hipFree(d_hq)); HIP_CK(hipFree(d_out));
    return pass;
}

static void bench_shape(int gu_type, int d_type, int n_embd, int n_ff, int M_per_exp, int ng,
                        bool soa, hipStream_t stream) {
    // 16-expert group (exact i8grp::kGroupMax = 16)
    const int total_ent = ng * M_per_exp;
    const int n_tok = std::max(1024, total_ent);
    const size_t gu_blk = (gu_type == 13) ? 176u : 210u;
    const size_t d_blk  = (d_type  == 13) ? 176u : 210u;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk;
    const size_t d_bytes  = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * d_blk;
    const size_t up_off   = gu_bytes;
    const size_t down_off = 2u * gu_bytes;
    const size_t slot_stride = (down_off + d_bytes + 255u) & ~size_t(255u);

    uint8_t *d_blobs = nullptr, *d_xq = nullptr, *d_hq = nullptr;
    float* d_out = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_tile_off = nullptr, *d_tok = nullptr, *d_dst = nullptr;

    HIP_CK(hipMalloc(&d_blobs, static_cast<size_t>(ng) * slot_stride));
    HIP_CK(hipMemset(d_blobs, 0x25, static_cast<size_t>(ng) * slot_stride));
    HIP_CK(hipMalloc(&d_xq, static_cast<size_t>(n_tok) * (n_embd / 32) * 36u));
    HIP_CK(hipMemset(d_xq, 0x3B, static_cast<size_t>(n_tok) * (n_embd / 32) * 36u));
    HIP_CK(hipMalloc(&d_hq, static_cast<size_t>(total_ent) * (n_ff / 32) * 36u));
    HIP_CK(hipMalloc(&d_out, static_cast<size_t>(total_ent) * n_embd * sizeof(float)));
    HIP_CK(hipMalloc(&d_ptr, ng * sizeof(unsigned long long)));
    HIP_CK(hipMalloc(&d_start, (ng + 1) * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_ng, sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_tile_off, (ng + 1) * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_tok, total_ent * sizeof(int32_t)));
    HIP_CK(hipMalloc(&d_dst, total_ent * sizeof(int32_t)));

    std::vector<unsigned long long> h_ptr(ng);
    std::vector<int32_t> h_start(ng + 1), h_tok(total_ent), h_dst(total_ent);
    for (int g = 0; g < ng; ++g) {
        h_ptr[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs + static_cast<size_t>(g) * slot_stride));
        h_start[g] = g * M_per_exp;
    }
    h_start[ng] = total_ent;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> tk_d(0, n_tok - 1);
    for (int e = 0; e < total_ent; ++e) { h_tok[e] = tk_d(rng); h_dst[e] = e; }

    HIP_CK(hipMemcpy(d_ptr, h_ptr.data(), ng * sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_start, h_start.data(), (ng + 1) * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_ng, &ng, sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_tok, h_tok.data(), total_ent * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_dst, h_dst.data(), total_ent * sizeof(int32_t), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(tiles_kernel, dim3(1), dim3(256), 0, stream, d_start, d_ng, 64, d_tile_off);
    HIP_CK(hipStreamSynchronize(stream));

    const uint64_t soa_lo = soa ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_blobs)) : 0ull;
    const uint64_t soa_hi = soa ? (soa_lo + static_cast<uint64_t>(ng) * slot_stride) : 0ull;
    const int64_t tiles_ub = total_ent / 64 + ng;

    // Warmup
    for (int i = 0; i < 5; ++i) {
        launch_gu_64x128(gu_type, n_embd, n_ff, up_off, down_off, d_ptr, d_start, d_ng, d_tile_off, d_tok,
                         d_xq, d_hq, tiles_ub, soa_lo, soa_hi, false, stream);
        launch_down_64x128(d_type, n_embd, n_ff, up_off, down_off, d_ptr, d_start, d_ng, d_tile_off, d_dst,
                           d_hq, d_out, tiles_ub, soa_lo, soa_hi, false, stream);
    }
    HIP_CK(hipStreamSynchronize(stream));

    const int iters = (M_per_exp >= 256) ? 20 : 50;
    hipEvent_t e0, e1, e2;
    HIP_CK(hipEventCreate(&e0)); HIP_CK(hipEventCreate(&e1)); HIP_CK(hipEventCreate(&e2));

    HIP_CK(hipEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) {
        launch_gu_64x128(gu_type, n_embd, n_ff, up_off, down_off, d_ptr, d_start, d_ng, d_tile_off, d_tok,
                         d_xq, d_hq, tiles_ub, soa_lo, soa_hi, false, stream);
    }
    HIP_CK(hipEventRecord(e1, stream));
    for (int i = 0; i < iters; ++i) {
        launch_down_64x128(d_type, n_embd, n_ff, up_off, down_off, d_ptr, d_start, d_ng, d_tile_off, d_dst,
                           d_hq, d_out, tiles_ub, soa_lo, soa_hi, false, stream);
    }
    HIP_CK(hipEventRecord(e2, stream));
    HIP_CK(hipEventSynchronize(e2));

    float ms_gu = 0.0f, ms_dn = 0.0f;
    HIP_CK(hipEventElapsedTime(&ms_gu, e0, e1));
    HIP_CK(hipEventElapsedTime(&ms_dn, e1, e2));
    ms_gu /= iters;
    ms_dn /= iters;

    const double flops_gu = 2.0 * 2.0 * static_cast<double>(total_ent) * n_embd * n_ff;
    const double flops_dn = 2.0 * static_cast<double>(total_ent) * n_ff * n_embd;
    const double tops_gu  = flops_gu / (ms_gu * 1e9);
    const double tops_dn  = flops_dn / (ms_dn * 1e9);
    const double tops_tot = (flops_gu + flops_dn) / ((ms_gu + ms_dn) * 1e9);
    const double proj_41k_ms = 83.436e12 / (tops_tot * 1e9);

    std::printf("BENCH 64x128 gu=T%d d=T%d %-5s ng=%2d M=%3d | GU=%6.3f ms (%5.2f TOP/s) | DN=%6.3f ms (%5.2f TOP/s) | TOT=%6.3f ms (%5.2f TOP/s) | proj_41K=%5.0f ms\n",
                gu_type, d_type, soa ? "SoA64" : "Raw", ng, M_per_exp,
                ms_gu, tops_gu, ms_dn, tops_dn, ms_gu + ms_dn, tops_tot, proj_41k_ms);

    HIP_CK(hipEventDestroy(e0)); HIP_CK(hipEventDestroy(e1)); HIP_CK(hipEventDestroy(e2));
    HIP_CK(hipFree(d_blobs)); HIP_CK(hipFree(d_xq)); HIP_CK(hipFree(d_hq)); HIP_CK(hipFree(d_out));
    HIP_CK(hipFree(d_ptr)); HIP_CK(hipFree(d_start)); HIP_CK(hipFree(d_ng));
    HIP_CK(hipFree(d_tile_off)); HIP_CK(hipFree(d_tok)); HIP_CK(hipFree(d_dst));
}

}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("No HIP GPU found\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    HIP_CK(hipGetDeviceProperties(&prop, 0));
    std::printf("=== gfx906_moe_prefill_parity on %s (%s) ===\n", prop.name, prop.gcnArchName);

    hipStream_t stream;
    HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    int fails = 0, total = 0;
    const std::vector<std::pair<int, int>> pairs = {{13, 14}, {14, 14}, {13, 13}, {14, 13}};
    const std::vector<std::vector<int>> plans = {
        {},
        {0, 1, 15, 31, 32, 33},
        {63, 64, 65, 0, 127, 128, 129},
        {17, 200, 5, 64},
    };
    std::printf("--- Parity Tests (FP64 Reference, 64x128, SoA64 / Raw / Mixed Loan) ---\n");
    uint32_t seed = 20261219u;
    for (const auto& pr : pairs) {
        for (int mode = 0; mode < 3; ++mode) {
            for (const auto& plan : plans) {
                ++total;
                if (!test_parity_case(pr.first, pr.second, 512, 256, plan, (mode == 2) ? 7 : 0, mode, mode == 1, seed++, stream))
                    ++fails;
            }
            ++total;
            if (!test_parity_case(pr.first, pr.second, 2048, 512, {0, 1, 15, 63, 64, 65, 129, 640}, 5, mode, true, seed++, stream))
                ++fails;
        }
    }
    std::printf("PARITY SUMMARY: %d/%d PASS (%d FAIL)\n", total - fails, total, fails);

    std::printf("\n--- Microbenchmark (Qwen4-35B-A3B 2048 x 512, 16-expert group: 64x128) ---\n");
    for (const auto& pr : std::vector<std::pair<int, int>>{{13, 14}, {14, 14}}) {
        for (bool soa : {true, false}) {
            for (int M : {32, 64, 128, 256, 320, 640}) {
                bench_shape(pr.first, pr.second, 2048, 512, M, 16, soa, stream);
            }
        }
    }

    HIP_CK(hipStreamDestroy(stream));
    return fails ? 1 : 0;
}
