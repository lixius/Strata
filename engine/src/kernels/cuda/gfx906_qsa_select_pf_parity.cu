// engine/src/kernels/cuda/gfx906_qsa_select_pf_parity.cu
// Standalone Rule 6 parity & per-stage microbench for Stage Q4-17 Step 2 (MI50 gfx906 exact 2-pass QSA scorer).
// Compares Baseline FP32 simt2<32,128> vs Scaled FP16 128x64 (BK2=16) vs Scaled FP16 128x128 (BK2=8).

#include "gfx906_qsa_select_pf.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::gfx906_qsa_sel;

#define HIP_CK(call)                                                                                      \
    do {                                                                                                  \
        hipError_t _e = (call);                                                                           \
        if (_e != hipSuccess) {                                                                           \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int) _e, hipGetErrorString(_e),         \
                         __FILE__, __LINE__);                                                             \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

// Exact baseline reference: copy of block_scores_simt2_kernel<32, 128> from qsa_select.cu
constexpr int S2_KC = 32;
template <int QT, int NB>
__global__ void __launch_bounds__(256, 1) ref_block_scores_simt2_kernel(
    const float* __restrict__ pooled,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t nq,
    int64_t max_blocks,
    int64_t reach,
    float* __restrict__ out) {
    constexpr int ROWS = QT * kIdxHeads, RI = ROWS / 16, CJ = NB / 16, QS = ROWS + 4, KS = NB + 4;
    constexpr int QL = ROWS * S2_KC / 4 / 256, KL = NB * S2_KC / 4 / 256;
    __shared__ alignas(16) float Qs[S2_KC][QS];
    __shared__ alignas(16) float Ks[S2_KC][KS];
    const int64_t q0 = static_cast<int64_t>(blockIdx.y) * QT, b0 = static_cast<int64_t>(blockIdx.x) * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;
    const int tid = static_cast<int>(threadIdx.x), tx = tid & 15, ty = tid >> 4;
    float acc[RI][CJ];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < CJ; ++j) acc[i][j] = 0.0f;
    float4 qv[QL], kv[KL];
    auto load = [&](int kc) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            qv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                qv[i] = *reinterpret_cast<const float4*>(q_idx + (q0 * kIdxHeads + r) * kIdxDim + kc + k4 * 4);
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach)
                kv[i] = *reinterpret_cast<const float4*>(pooled + (b0 + c) * kIdxDim + kc + k4 * 4);
        }
    };
    load(0);
#pragma unroll 1
    for (int kc = 0; kc < kIdxDim; kc += S2_KC) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            Qs[k4 * 4 + 0][r] = qv[i].x; Qs[k4 * 4 + 1][r] = qv[i].y;
            Qs[k4 * 4 + 2][r] = qv[i].z; Qs[k4 * 4 + 3][r] = qv[i].w;
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            Ks[k4 * 4 + 0][c] = kv[i].x; Ks[k4 * 4 + 1][c] = kv[i].y;
            Ks[k4 * 4 + 2][c] = kv[i].z; Ks[k4 * 4 + 3][c] = kv[i].w;
        }
        __syncthreads();
        if (kc + S2_KC < kIdxDim) load(kc + S2_KC);
#pragma unroll 4
        for (int k = 0; k < S2_KC; ++k) {
            float qr[RI], kr[CJ];
#pragma unroll
            for (int i = 0; i < RI; i += 4)
                *reinterpret_cast<float4*>(&qr[i]) = *reinterpret_cast<const float4*>(&Qs[k][ty * RI + i]);
#pragma unroll
            for (int j = 0; j < CJ; j += 4)
                *reinterpret_cast<float4*>(&kr[j]) = *reinterpret_cast<const float4*>(&Ks[k][tx * CJ + j]);
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < CJ; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RI / kIdxHeads; ++i) {
        const int64_t q = q0 + ty * (RI / kIdxHeads) + i;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < CJ; ++j) {
            const int64_t b = b0 + tx * CJ + j;
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float d = acc[i * kIdxHeads + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

static uint32_t order_key_cpu(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static void topk_cpu(const float* sc, int64_t n_kv, int64_t n_bid, int64_t width, std::vector<int32_t>& out) {
    out.clear();
    if (n_kv <= width) {
        out.resize(static_cast<size_t>(n_kv));
        for (int64_t j = 0; j < n_kv; ++j) out[static_cast<size_t>(j)] = static_cast<int32_t>(j);
        return;
    }
    const int64_t nb = n_bid + 1;
    const int w_tail = static_cast<int>(n_kv - n_bid * kBlockR);
    std::vector<std::pair<uint32_t, int>> kv(static_cast<size_t>(nb));
    for (int64_t b = 0; b < nb; ++b) {
        kv[static_cast<size_t>(b)] = {order_key_cpu(sc[b]), (b < n_bid) ? kBlockR : w_tail};
    }
    std::sort(kv.begin(), kv.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    uint32_t thr = 0u;
    int64_t cum = 0;
    for (const auto& p : kv) {
        cum += p.second;
        if (cum >= width) { thr = p.first; break; }
    }
    int64_t gt_cells = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const int w = (b < n_bid) ? kBlockR : w_tail;
        if (order_key_cpu(sc[b]) > thr) gt_cells += w;
    }
    int64_t eq_left = width - gt_cells;
    out.reserve(static_cast<size_t>(width));
    for (int64_t b = 0; b < nb; ++b) {
        const int w = (b < n_bid) ? kBlockR : w_tail;
        if (w <= 0) continue;
        const uint32_t k = order_key_cpu(sc[b]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = static_cast<int>(std::min<int64_t>(w, eq_left));
            eq_left -= take;
        }
        for (int j = 0; j < take; ++j) out.push_back(static_cast<int32_t>(b * kBlockR + j));
    }
}

enum DistKind { kNormal = 0, kRealistic = 1, kOutlier = 2, kTies = 3, kEdgeNaN = 4, kTinyFTZ = 5 };

static const char* dist_name(DistKind d) {
    switch (d) {
        case kNormal:    return "normal";
        case kRealistic: return "realistic";
        case kOutlier:   return "outlier30x";
        case kTies:      return "ties_flat";
        case kEdgeNaN:   return "edge_nan";
        case kTinyFTZ:   return "tiny_2e-50";
    }
    return "?";
}

static void fill_data(
    DistKind dk, int64_t nq, int64_t n_blocks, int64_t max_blocks, int64_t width, uint32_t seed,
    std::vector<float>& pooled, std::vector<float>& dead, std::vector<float>& q_idx, std::vector<int32_t>& steps) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    pooled.resize(static_cast<size_t>(n_blocks) * kIdxDim);
    dead.resize(kIdxDim);
    q_idx.resize(static_cast<size_t>(nq) * kIdxHeads * kIdxDim);
    steps.resize(static_cast<size_t>(nq) * kStepCount);

    for (auto& v : dead) v = nd(rng) * 0.5f;

    if (dk == kNormal) {
        for (auto& v : pooled) v = nd(rng) * 0.5f;
        for (auto& v : q_idx)  v = nd(rng) * 0.5f;
    } else if (dk == kTinyFTZ) {
        // Verifier #160 FTZ corner: q, k ~ 2^-50 so qs * ks ~ 2^-128 would FTZ unless (acc * qs) * ks!
        const float s = std::ldexp(1.0f, -50);
        for (auto& v : pooled) v = nd(rng) * s;
        for (auto& v : q_idx)  v = nd(rng) * s;
        for (auto& v : dead)   v = nd(rng) * s;
    } else if (dk == kRealistic) {
        constexpr int R_DIM = 16;
        std::vector<float> basis(R_DIM * kIdxDim);
        for (auto& v : basis) v = nd(rng) / std::sqrt(static_cast<float>(kIdxDim));
        for (int64_t b = 0; b < n_blocks; ++b) {
            float c[R_DIM];
            for (int r = 0; r < R_DIM; ++r) c[r] = nd(rng) * (r < 4 ? 1.5f : 0.6f);
            float* dst = pooled.data() + b * kIdxDim;
            double ss = 0.0;
            for (int d = 0; d < kIdxDim; ++d) {
                float s = nd(rng) * 0.35f;
                for (int r = 0; r < R_DIM; ++r) s += c[r] * basis[r * kIdxDim + d];
                dst[d] = s;
                ss += static_cast<double>(s) * s;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / kIdxDim + 1e-6));
            // Model real Qwen4 attention-sink block 0 (25x larger norm than normal blocks!)
            const float sink_mul = (b < 2) ? 25.0f : 1.0f;
            for (int d = 0; d < kIdxDim; ++d) dst[d] *= inv * sink_mul;
        }
        for (int64_t q = 0; q < nq * kIdxHeads; ++q) {
            float c[R_DIM];
            for (int r = 0; r < R_DIM; ++r) c[r] = nd(rng) * (r < 4 ? 1.8f : 0.7f);
            float* dst = q_idx.data() + q * kIdxDim;
            double ss = 0.0;
            for (int d = 0; d < kIdxDim; ++d) {
                float s = nd(rng) * 0.35f;
                for (int r = 0; r < R_DIM; ++r) s += c[r] * basis[r * kIdxDim + d];
                dst[d] = s;
                ss += static_cast<double>(s) * s;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / kIdxDim + 1e-6));
            for (int d = 0; d < kIdxDim; ++d) dst[d] *= inv;
        }
    } else if (dk == kOutlier) {
        for (auto& v : pooled) v = nd(rng) * 0.5f;
        for (auto& v : q_idx)  v = nd(rng) * 0.5f;
        for (int64_t b = 0; b < n_blocks; ++b) {
            pooled[b * kIdxDim + (b % 7)] *= 30.0f;
            pooled[b * kIdxDim + 64 + (b % 5)] *= 25.0f;
        }
        for (int64_t q = 0; q < nq * kIdxHeads; ++q) {
            q_idx[q * kIdxDim + (q % 7)] *= 30.0f;
        }
    } else if (dk == kTies) {
        for (auto& v : pooled) v = static_cast<float>(static_cast<int>(std::round(nd(rng) * 2.0f))) * 0.25f;
        for (auto& v : q_idx)  v = static_cast<float>(static_cast<int>(std::round(nd(rng) * 2.0f))) * 0.25f;
        for (int d = 0; d < kIdxDim; ++d) pooled[d] = 0.0f;
    } else {
        for (auto& v : pooled) v = nd(rng) * 0.5f;
        for (auto& v : q_idx)  v = nd(rng) * 0.5f;
        if (nq > 5) q_idx[(5 * kIdxHeads + 2) * kIdxDim + 13] = std::nanf("");
    }

    // Match qsa_step_fill (strata/kernels/qsa.hpp): 4-int record (pos, n_kv = pos+1, n_bid = n_kv / R, width).
    // Covers BOTH n_kv % 4 == 0 (w_tail == 0) AND n_kv % 4 in {1,2,3} (w_tail > 0 with +1e9f tail bias)!
    const int64_t base_kv = (dk == kEdgeNaN) ? (width - 128) : ((n_blocks - 1) * kBlockR - nq);
    for (int64_t qi = 0; qi < nq; ++qi) {
        int64_t n_kv = std::max<int64_t>(4, base_kv + qi);
        if (n_kv > (n_blocks - 1) * kBlockR + 3) n_kv = (n_blocks - 1) * kBlockR + 3;
        if (n_kv > (max_blocks - 1) * kBlockR + 3) n_kv = (max_blocks - 1) * kBlockR + 3;
        const int64_t n_bid = n_kv / kBlockR;
        steps[qi * kStepCount + kStepPos]   = static_cast<int32_t>(n_kv - 1);
        steps[qi * kStepCount + kStepNKv]   = static_cast<int32_t>(n_kv);
        steps[qi * kStepCount + kStepNBid]  = static_cast<int32_t>(n_bid);
        steps[qi * kStepCount + kStepWidth] = static_cast<int32_t>(width);
    }
}

static bool test_case(DistKind dk, bool use_128x128, int64_t nq, int64_t n_blocks, int64_t max_blocks,
                      int64_t width, uint32_t seed) {
    std::vector<float> h_pooled, h_dead, h_q;
    std::vector<int32_t> h_steps;
    fill_data(dk, nq, n_blocks, max_blocks, width, seed, h_pooled, h_dead, h_q, h_steps);

    const int64_t last_nbid = h_steps[(nq - 1) * kStepCount + kStepNBid];
    const int64_t active = last_nbid + 1;
    // Test key_cap == last_nbid (strictly smaller than max_blocks, matching prefill.cpp tp_nbid!)
    const int64_t key_cap = std::max<int64_t>(1, last_nbid);
    const ScratchLayout L = make_layout_f16(nq, key_cap);

    float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_ref = nullptr, *d_got = nullptr;
    int32_t* d_steps = nullptr;
    void* d_scratch = nullptr;
    unsigned long long* d_stats = nullptr;

    HIP_CK(hipMalloc(&d_pooled, h_pooled.size() * 4));
    HIP_CK(hipMalloc(&d_dead, h_dead.size() * 4));
    HIP_CK(hipMalloc(&d_q, h_q.size() * 4));
    HIP_CK(hipMalloc(&d_steps, h_steps.size() * 4));
    HIP_CK(hipMalloc(&d_ref, static_cast<size_t>(nq) * max_blocks * 4));
    HIP_CK(hipMalloc(&d_got, static_cast<size_t>(nq) * max_blocks * 4));
    HIP_CK(hipMalloc(&d_scratch, L.total));
    HIP_CK(hipMalloc(&d_stats, 18 * sizeof(unsigned long long)));

    HIP_CK(hipMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_dead, h_dead.data(), h_dead.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemset(d_ref, 0x77, static_cast<size_t>(nq) * max_blocks * 4));
    HIP_CK(hipMemset(d_got, 0x77, static_cast<size_t>(nq) * max_blocks * 4));
    HIP_CK(hipMemset(d_stats, 0, 18 * sizeof(unsigned long long)));

    hipStream_t st = nullptr;
    hipLaunchKernelGGL((ref_block_scores_simt2_kernel<32, 128>),
                       dim3(static_cast<unsigned>((active + 127) / 128), static_cast<unsigned>((nq + 31) / 32)),
                       dim3(256), 0, st, d_pooled, d_q, d_steps, nq, max_blocks, active, d_ref);
    hipLaunchKernelGGL(gfx906_qsa_tp_tail_kernel, dim3(static_cast<unsigned>((nq + 15) / 16)), dim3(64), 0, st,
                       d_dead, d_q, d_steps, nq, max_blocks, d_ref);

    bool ok_l = true;
    ok_l &= launch_keys_f16(d_pooled, last_nbid, nq, key_cap, d_scratch, L.total, st);
    ok_l &= launch_scores_two_pass_f16(d_pooled, d_dead, d_q, d_steps, nq, nq, max_blocks, key_cap, d_got,
                                       d_scratch, L.total, st, active, use_128x128, d_stats);
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> h_ref(static_cast<size_t>(nq) * max_blocks);
    std::vector<float> h_got(static_cast<size_t>(nq) * max_blocks);
    unsigned long long h_stats[18] = {};
    HIP_CK(hipMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_got.data(), d_got, h_got.size() * 4, hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(h_stats, d_stats, sizeof(h_stats), hipMemcpyDeviceToHost));

    int64_t id_diff_q = 0, id_diff_entries = 0;
    std::vector<int32_t> ref_ids, got_ids;
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t n_kv  = h_steps[qi * kStepCount + kStepNKv];
        const int64_t n_bid = h_steps[qi * kStepCount + kStepNBid];
        const int64_t w     = h_steps[qi * kStepCount + kStepWidth];
        topk_cpu(h_ref.data() + qi * max_blocks, n_kv, n_bid, w, ref_ids);
        topk_cpu(h_got.data() + qi * max_blocks, n_kv, n_bid, w, got_ids);
        if (ref_ids != got_ids) {
            ++id_diff_q;
            const size_t n = std::min(ref_ids.size(), got_ids.size());
            for (size_t i = 0; i < n; ++i) id_diff_entries += (ref_ids[i] != got_ids[i]);
            id_diff_entries += static_cast<int64_t>(std::max(ref_ids.size(), got_ids.size()) - n);
        }
    }

    const double q_cnt = std::max(1.0, static_cast<double>(h_stats[1] - h_stats[3]));
    const double avg_band = static_cast<double>(h_stats[5]) / q_cnt;
    const bool ok = ok_l && (id_diff_q == 0);
    std::printf("  [%s] %-10s %-7s nq=%-3lld nb=%-5lld | id_diff=%lld/%lld | band=%.1f (max=%llu) cand_max=%llu full=%llu\n",
                ok ? "PASS" : "FAIL", dist_name(dk), use_128x128 ? "128x128" : "128x64",
                (long long) nq, (long long) n_blocks, (long long) id_diff_q, (long long) nq,
                avg_band, h_stats[6], h_stats[8], h_stats[3]);

    HIP_CK(hipFree(d_pooled)); HIP_CK(hipFree(d_dead)); HIP_CK(hipFree(d_q));
    HIP_CK(hipFree(d_steps)); HIP_CK(hipFree(d_ref)); HIP_CK(hipFree(d_got));
    HIP_CK(hipFree(d_scratch)); HIP_CK(hipFree(d_stats));
    return ok;
}

static void run_bench(DistKind dk, int64_t nq, int64_t n_blocks, int64_t max_blocks, int64_t width) {
    std::vector<float> h_pooled, h_dead, h_q;
    std::vector<int32_t> h_steps;
    fill_data(dk, nq, n_blocks, max_blocks, width, 9901u, h_pooled, h_dead, h_q, h_steps);
    const int64_t last_nbid = h_steps[(nq - 1) * kStepCount + kStepNBid];
    const int64_t active = last_nbid + 1;
    const int64_t key_cap = last_nbid;
    const ScratchLayout L = make_layout_f16(nq, key_cap);

    float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_sc = nullptr;
    int32_t* d_steps = nullptr;
    void* d_scratch = nullptr;
    unsigned long long* d_stats = nullptr;

    HIP_CK(hipMalloc(&d_pooled, h_pooled.size() * 4));
    HIP_CK(hipMalloc(&d_dead, h_dead.size() * 4));
    HIP_CK(hipMalloc(&d_q, h_q.size() * 4));
    HIP_CK(hipMalloc(&d_steps, h_steps.size() * 4));
    HIP_CK(hipMalloc(&d_sc, static_cast<size_t>(nq) * max_blocks * 4));
    HIP_CK(hipMalloc(&d_scratch, L.total));
    HIP_CK(hipMalloc(&d_stats, 18 * sizeof(unsigned long long)));

    HIP_CK(hipMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_dead, h_dead.data(), h_dead.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, hipMemcpyHostToDevice));

    hipEvent_t e0, e1;
    HIP_CK(hipEventCreate(&e0));
    HIP_CK(hipEventCreate(&e1));
    hipStream_t st = nullptr;

    auto time_fn = [&](auto fn, int iters) -> double {
        for (int i = 0; i < 3; ++i) fn();
        HIP_CK(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) fn();
        HIP_CK(hipEventRecord(e1, st));
        HIP_CK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CK(hipEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) / iters;
    };

    const int iters = (n_blocks >= 25000) ? 10 : 20;
    const double flops = 2.0 * static_cast<double>(nq) * static_cast<double>(active) * kIdxHeads * kIdxDim;

    const double ms_base = time_fn([&]() {
        hipLaunchKernelGGL((ref_block_scores_simt2_kernel<32, 128>),
                           dim3(static_cast<unsigned>((active + 127) / 128), static_cast<unsigned>((nq + 31) / 32)),
                           dim3(256), 0, st, d_pooled, d_q, d_steps, nq, max_blocks, active, d_sc);
        hipLaunchKernelGGL(gfx906_qsa_tp_tail_kernel, dim3(static_cast<unsigned>((nq + 15) / 16)), dim3(64), 0, st,
                           d_dead, d_q, d_steps, nq, max_blocks, d_sc);
    }, iters);

    std::printf("\n[Bench %-10s nq=%lld nb=%lld maxb=%lld (ctx=%lldK, scratch=%.2f MiB)] Baseline simt2<32,128>: %.3f ms (%.1f TFLOPS)\n",
                dist_name(dk), (long long) nq, (long long) n_blocks, (long long) max_blocks,
                (long long) (n_blocks * 4 / 1000),
                static_cast<double>(L.total) / (1024.0 * 1024.0), ms_base, flops / (ms_base * 1e9));

    uint8_t* base = static_cast<uint8_t*>(d_scratch);
    const KeyHeader* hdr     = reinterpret_cast<const KeyHeader*>(base + L.hdr);
    const float2*    kn      = reinterpret_cast<const float2*>(base + L.kn);
    const float*     k_scale = reinterpret_cast<const float*>(base + L.k_scale);
    const uint16_t*  k_f16   = reinterpret_cast<const uint16_t*>(base + L.k_data);
    uint16_t*        q_f16   = reinterpret_cast<uint16_t*>(base + L.q_data);
    float*           q_scale = reinterpret_cast<float*>(base + L.q_scale);
    float2*          qc      = reinterpret_cast<float2*>(base + L.qc);
    int*             mode    = reinterpret_cast<int*>(base + L.mode);
    int*             cnt     = reinterpret_cast<int*>(base + L.cnt);
    int32_t*         ids     = reinterpret_cast<int32_t*>(base + L.ids);
    int*             tiles   = reinterpret_cast<int*>(base + L.tiles);
    const unsigned qtiles = static_cast<unsigned>((nq + 31) / 32);
    const unsigned bt64   = static_cast<unsigned>((key_cap + 63) / 64);
    const unsigned bt128  = static_cast<unsigned>((key_cap + 127) / 128);

    launch_keys_f16(d_pooled, last_nbid, nq, key_cap, d_scratch, L.total, st);
    HIP_CK(hipDeviceSynchronize());
    const double ms_keys = time_fn([&]() {
        launch_keys_f16(d_pooled, last_nbid, nq, key_cap, d_scratch, L.total, st);
    }, iters);

    struct Cfg { bool use_128; bool b_fast; const char* tag; };
    for (Cfg cfg : {Cfg{false, false, "64_qf "}, Cfg{false, true, "64_bf "}, Cfg{true, false, "128_qf"}, Cfg{true, true, "128_bf"}}) {
        HIP_CK(hipMemset(d_stats, 0, 18 * sizeof(unsigned long long)));
        launch_scores_two_pass_f16(d_pooled, d_dead, d_q, d_steps, nq, nq, max_blocks, key_cap, d_sc,
                                   d_scratch, L.total, st, active, cfg.use_128, d_stats, cfg.b_fast);
        HIP_CK(hipDeviceSynchronize());
        unsigned long long h_st[18] = {};
        HIP_CK(hipMemcpy(h_st, d_stats, sizeof(h_st), hipMemcpyDeviceToHost));

        const double ms_s1 = time_fn([&]() {
            if (cfg.use_128) {
                if (cfg.b_fast)
                    hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x128_kernel<true>), dim3(bt128, qtiles), dim3(256), 0, st,
                                       k_f16, k_scale, q_f16, q_scale, d_steps, nq, max_blocks, key_cap, d_sc);
                else
                    hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x128_kernel<false>), dim3(qtiles, bt128), dim3(256), 0, st,
                                       k_f16, k_scale, q_f16, q_scale, d_steps, nq, max_blocks, key_cap, d_sc);
            } else {
                if (cfg.b_fast)
                    hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x64_kernel<true>), dim3(bt64, qtiles), dim3(256), 0, st,
                                       k_f16, k_scale, q_f16, q_scale, d_steps, nq, max_blocks, key_cap, d_sc);
                else
                    hipLaunchKernelGGL((gfx906_qsa_tp_score1_f16_128x64_kernel<false>), dim3(qtiles, bt64), dim3(256), 0, st,
                                       k_f16, k_scale, q_f16, q_scale, d_steps, nq, max_blocks, key_cap, d_sc);
            }
        }, iters);
        const double ms_band = time_fn([&]() {
            hipLaunchKernelGGL(gfx906_qsa_tp_band_kernel, dim3(static_cast<unsigned>(nq)), dim3(kBandThreads), 0, st,
                               d_sc, d_steps, max_blocks, hdr, kn, qc, mode, cnt, ids, tiles, nullptr);
        }, iters);
        const double ms_res = time_fn([&]() {
            hipLaunchKernelGGL(gfx906_qsa_tp_rescore_kernel, dim3(static_cast<unsigned>(nq)), dim3(256), 0, st,
                               d_pooled, d_q, max_blocks, mode, cnt, ids, tiles, d_sc);
        }, iters);
        const double ms_tot = time_fn([&]() {
            launch_scores_two_pass_f16(d_pooled, d_dead, d_q, d_steps, nq, nq, max_blocks, key_cap, d_sc,
                                       d_scratch, L.total, st, active, cfg.use_128, nullptr, cfg.b_fast);
        }, iters);

        const double avg_band = static_cast<double>(h_st[5]) / std::max(1.0, static_cast<double>(h_st[1] - h_st[3]));
        std::printf("  F16_%s | tot=%5.3fms (%4.1fT, %4.2fx) | s1=%5.3f (%4.1fT) band=%.3f res=%.3f | keys=%.3f | band=%.1f cand_max=%llu full=%llu\n",
                    cfg.tag, ms_tot, flops / (ms_tot * 1e9), ms_base / ms_tot,
                    ms_s1, flops / (ms_s1 * 1e9), ms_band, ms_res, ms_keys,
                    avg_band, h_st[8], h_st[3]);
    }

    HIP_CK(hipEventDestroy(e0));
    HIP_CK(hipEventDestroy(e1));
    HIP_CK(hipFree(d_pooled)); HIP_CK(hipFree(d_dead)); HIP_CK(hipFree(d_q));
    HIP_CK(hipFree(d_steps)); HIP_CK(hipFree(d_sc)); HIP_CK(hipFree(d_scratch));
    HIP_CK(hipFree(d_stats));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No HIP device; skipping\n");
        return 77;
    }

    std::printf("=== Stage Q4-17 Step 2 Iter 2: gfx906 Exact 2-Pass F16 QSA Select Parity ===\n");
    bool ok = true;
    uint32_t seed = 7200u;

    for (bool use_128 : {false, true}) {
        ok &= test_case(kNormal,    use_128, 256, 6000,  6013,  2048, seed++);
        ok &= test_case(kRealistic, use_128, 256, 12000, 12017, 2048, seed++);
        ok &= test_case(kOutlier,   use_128, 128, 12000, 12005, 2048, seed++);
        ok &= test_case(kTies,      use_128, 128, 6000,  6003,  2048, seed++);
        ok &= test_case(kEdgeNaN,   use_128, 160, 4096,  4099,  2048, seed++);
        ok &= test_case(kTinyFTZ,   use_128, 128, 6000,  6007,  2048, seed++);
    }

    std::printf("\nParity summary: %s\n", ok ? "ALL PASS (0/N differing Top-K cell IDs)" : "FAILED");
    if (!ok) return 1;

    if (do_bench) {
        std::printf("\n=== MI50 Stage Q4-17 Step 2 Iter 4 Bench (LIVE max_blocks=131074 + 25x Sink b=0..1) ===\n");
        run_bench(kRealistic, 256, 4096,  131074, 2048);  // 16K
        run_bench(kRealistic, 256, 7200,  131074, 2048);  // 41K triangle avg
        run_bench(kRealistic, 256, 10362, 131074, 2048);  // 41K peak
        run_bench(kRealistic, 256, 25042, 131074, 2048);  // 200K triangle avg (x 6489 calls!)
        run_bench(kRealistic, 256, 50085, 131074, 2048);  // 200K peak
    }
    return 0;
}
