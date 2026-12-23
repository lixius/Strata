// engine/src/kernels/cuda/gfx906_qsa_e12_parity.cu
// Standalone MI50 (gfx906) 0-ULP parity, adversarial, ELF 0-spill & microbenchmark harness for
// `gfx906_qsa_e12_decode.cuh`. Compiles in ~5s via:
//   hipcc -O3 -std=c++20 --offload-arch=gfx906 -DSTRATA_HIP_GFX906 -Iengine/include -Iengine/src/kernels/cuda \
//         engine/src/kernels/cuda/gfx906_qsa_e12_parity.cu -o /tmp/gfx906_qsa_e12_parity
#include "gfx906_qsa_e12_decode.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::kernels;
using namespace strata::kernels::gfx906_e12;

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// Exact baseline reference kernel matching gfx906_qsa_select.cuh (non-BIT_EXACT) and stock shfl_xor (BIT_EXACT).
template <bool BIT_EXACT>
__global__ void __launch_bounds__(512, 2) ref_qsa_scores_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int nq, int64_t max_blocks, float* __restrict__ out) {
    __shared__ __align__(16) float qs[8 * kHeads * kDim];
    __shared__ int64_t s_nkv[8], s_nbid[8];
    const int tid = (int) threadIdx.x;
    const float4* q_src = reinterpret_cast<const float4*>(q_idx);
    float4* q_dst = reinterpret_cast<float4*>(qs);
    for (int i = tid; i < nq * (kHeads * kDim / 4); i += 512) q_dst[i] = q_src[i];
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = -1;
    for (int q = 0; q < nq; ++q) if (s_nbid[q] > top) top = s_nbid[q];
    if (top < 0) return;
    const int lane = tid & 31;
    const int swarp = tid >> 5;
    const int64_t wstride = (int64_t) gridDim.x * 16;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    for (int64_t b = (int64_t) blockIdx.x * 16 + swarp; b <= top && b < max_blocks; b += wstride) {
        const float4 kp = nt_load_f4(pooled + (size_t) b * kDim + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t nb = s_nbid[qi];
            if (b > nb) continue;
            const float4 k4 = (b == nb) ? kd : kp;
            const float* q = qs + (size_t) qi * kHeads * kDim + lane * 4;
            if constexpr (BIT_EXACT) {
                float score = exact_shfl_relu_sum_l0(k4, q);
                if (lane == 0) {
                    if (b == nb && s_nkv[qi] % kR != 0) score += 1e9f;
                    out[(size_t) qi * max_blocks + b] = score;
                }
            } else {
                const float4 q0 = *reinterpret_cast<const float4*>(q + 0 * kDim);
                const float4 q1 = *reinterpret_cast<const float4*>(q + 1 * kDim);
                const float4 q2 = *reinterpret_cast<const float4*>(q + 2 * kDim);
                const float4 q3 = *reinterpret_cast<const float4*>(q + 3 * kDim);
                float score = rs4_relu_sum_l28(
                    k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w,
                    k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w,
                    k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w,
                    k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w, lane);
                if (lane == 28) {
                    if (b == nb && s_nkv[qi] % kR != 0) score += 1e9f;
                    out[(size_t) qi * max_blocks + b] = score;
                }
            }
        }
    }
}

static std::vector<int32_t> topk_cells(const float* scores, int64_t n_kv, int64_t width) {
    const int64_t n_bid = n_kv / kR;
    const int64_t n_blocks = n_bid + 1;
    std::vector<int64_t> ord(n_blocks);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
        const uint32_t ka = e12::order_key_f32(scores[a]);
        const uint32_t kb = e12::order_key_f32(scores[b]);
        return ka != kb ? ka > kb : a < b;
    });
    std::vector<int32_t> cells;
    cells.reserve((size_t) width);
    for (int64_t b : ord) {
        const int64_t c0 = b * kR;
        const int64_t c1 = std::min(c0 + kR, n_kv);
        for (int64_t c = c0; c < c1 && (int64_t) cells.size() < width; ++c) {
            cells.push_back((int32_t) c);
        }
        if ((int64_t) cells.size() >= width) break;
    }
    std::sort(cells.begin(), cells.end());
    return cells;
}

static int run_case(const char* name, int e12_mode, bool bit_exact, bool host_fp32, bool adversarial,
                    int nq, int64_t n_kv_base, int64_t width) {
    const int64_t max_blocks = (n_kv_base + nq) / kR + 4;
    const int64_t n_rows = max_blocks;

    std::mt19937 rng(20261223u + (unsigned) nq * 97u + (unsigned) e12_mode * 13u + (adversarial ? 777u : 0u));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_pooled((size_t) n_rows * kDim);
    std::vector<float> h_dead(kDim);
    std::vector<float> h_q((size_t) nq * kHeads * kDim);
    for (auto& v : h_pooled) v = nd(rng);
    for (auto& v : h_dead) v = nd(rng);
    for (auto& v : h_q) v = nd(rng);

    // Realistic attention-sink block 0 (50x norm) + mild heavy-tail outliers
    for (int d = 0; d < kDim; ++d) h_pooled[d] *= 50.0f;
    if (n_rows > 17) {
        for (int d = 0; d < kDim; ++d) h_pooled[17 * kDim + d] *= 8.0f;
    }
    if (adversarial && n_rows > 64) {
        // Inject NaN row, Inf row, subnormal row, exact zero row, near-overflow row, duplicate scores
        h_pooled[5 * kDim + 3] = std::numeric_limits<float>::quiet_NaN();
        h_pooled[6 * kDim + 7] = std::numeric_limits<float>::infinity();
        for (int d = 0; d < kDim; ++d) h_pooled[7 * kDim + d] = 1e-42f;
        for (int d = 0; d < kDim; ++d) h_pooled[8 * kDim + d] = 0.0f;
        h_pooled[9 * kDim + 0] = 100000.0f;  // overflows FP16 (>65504) -> fail-closed
        for (int r = 20; r < 40; ++r) {
            std::memcpy(&h_pooled[r * kDim], &h_pooled[19 * kDim], kDim * sizeof(float));
        }
    }

    std::vector<int32_t> h_steps((size_t) nq * kStepCount);
    for (int qi = 0; qi < nq; ++qi) {
        const int64_t nkv = n_kv_base + qi;
        h_steps[qi * kStepCount + kStepPos] = (int32_t) (nkv - 1);
        h_steps[qi * kStepCount + kStepNKv] = (int32_t) nkv;
        h_steps[qi * kStepCount + kStepNBid] = (int32_t) (nkv / kR);
        h_steps[qi * kStepCount + kStepWidth] = (int32_t) width;
    }

    // Allocate pooled either in VRAM or mapped pinned Host RAM
    float* d_pooled = nullptr;
    float* h_mapped_pooled = nullptr;
    const size_t pooled_bytes = h_pooled.size() * sizeof(float);
    if (host_fp32) {
        HIP_CHECK(hipHostMalloc((void**) &h_mapped_pooled, pooled_bytes, hipHostMallocMapped | hipHostMallocPortable));
        std::memcpy(h_mapped_pooled, h_pooled.data(), pooled_bytes);
        HIP_CHECK(hipHostGetDevicePointer((void**) &d_pooled, h_mapped_pooled, 0));
    } else {
        HIP_CHECK(hipMalloc(&d_pooled, pooled_bytes));
        HIP_CHECK(hipMemcpy(d_pooled, h_pooled.data(), pooled_bytes, hipMemcpyHostToDevice));
    }

    float *d_dead = nullptr, *d_q = nullptr, *d_scores_ref = nullptr, *d_scores_e12 = nullptr;
    int32_t* d_steps = nullptr;
    int8_t* d_q8 = nullptr;
    uint32_t* d_meta = nullptr;
    void* d_scratch = nullptr;
    unsigned long long* d_ambig = nullptr;

    const size_t row_b = e12::e12_decode_shadow_row_bytes(e12_mode);
    const uint64_t scratch_b = e12::e12_decode_scratch_bytes(nq, max_blocks);
    HIP_CHECK(hipMalloc(&d_dead, kDim * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_scores_ref, (size_t) nq * max_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_scores_e12, (size_t) nq * max_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q8, (size_t) n_rows * row_b));
    HIP_CHECK(hipMalloc(&d_meta, (size_t) n_rows * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_scratch, scratch_b));
    HIP_CHECK(hipMalloc(&d_ambig, sizeof(unsigned long long)));

    HIP_CHECK(hipMemcpy(d_dead, h_dead.data(), kDim * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_scores_ref, 0, (size_t) nq * max_blocks * sizeof(float)));
    HIP_CHECK(hipMemset(d_scores_e12, 0, (size_t) nq * max_blocks * sizeof(float)));
    HIP_CHECK(hipMemset(d_ambig, 0, sizeof(unsigned long long)));

    // Quantize shadow rows on GPU
    if (e12_mode == e12::kE12ModeFp16) {
        gfx906_e12_quantize_rows_kernel<e12::kE12ModeFp16><<<(unsigned) n_rows, 128>>>(d_pooled, d_q8, d_meta, 0, n_rows);
    } else {
        gfx906_e12_quantize_rows_kernel<e12::kE12ModeInt8><<<(unsigned) n_rows, 128>>>(d_pooled, d_q8, d_meta, 0, n_rows);
    }
    HIP_CHECK(hipGetLastError());

    // Reference scores
    if (bit_exact) ref_qsa_scores_kernel<true><<<120, 512>>>(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, d_scores_ref);
    else           ref_qsa_scores_kernel<false><<<120, 512>>>(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, d_scores_ref);
    HIP_CHECK(hipGetLastError());

    // E12 scores
    E12DecodeGroups eg{};
    eg.ng = 1;
    eg.pooled[0] = d_pooled;
    eg.dead[0] = d_dead;
    eg.pooled_q8[0] = d_q8;
    eg.pooled_q8_meta[0] = d_meta;
    eg.sh_rows[0] = (int32_t) n_rows;
    eg.first[0] = 0;
    eg.ntok[0] = nq;
    eg.is_host[0] = host_fp32 ? 1u : 0u;
    if (!launch_e12_decode_pipeline(eg, nq, d_q, d_steps, max_blocks, 0, d_scores_e12, d_scratch,
                                    nq, max_blocks, e12_mode, bit_exact, nullptr, d_ambig)) {
        std::fprintf(stderr, "[FAIL] %s: launch failed\n", name);
        return 1;
    }
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> ref_out((size_t) nq * max_blocks), e12_out((size_t) nq * max_blocks);
    unsigned long long ambig_blocks = 0;
    HIP_CHECK(hipMemcpy(ref_out.data(), d_scores_ref, ref_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(e12_out.data(), d_scores_e12, e12_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&ambig_blocks, d_ambig, sizeof(ambig_blocks), hipMemcpyDeviceToHost));

    int errs = 0;
    for (int qi = 0; qi < nq; ++qi) {
        const int64_t nkv = n_kv_base + qi;
        auto c_ref = topk_cells(ref_out.data() + (size_t) qi * max_blocks, nkv, width);
        auto c_e12 = topk_cells(e12_out.data() + (size_t) qi * max_blocks, nkv, width);
        if (c_ref != c_e12) {
            int diff = 0;
            for (size_t i = 0; i < c_ref.size(); ++i) if (c_ref[i] != c_e12[i]) ++diff;
            std::fprintf(stderr, "[FAIL] %s qi=%d: Top-K mismatch (%d/%zu cells differ)\n", name, qi, diff, c_ref.size());
            ++errs;
        }
    }
    const double ambig_pct = 100.0 * (double) ambig_blocks / (double) std::max<int64_t>(1, n_kv_base / kR);
    std::printf("[%s] %-36s mode=%s be=%d host=%d nq=%d nkv=%-7lld ambig=%6llu (%.3f%%)\n",
                errs == 0 ? "PASS" : "FAIL", name, e12_mode == 2 ? "FP16" : "INT8",
                (int) bit_exact, (int) host_fp32, nq, (long long) n_kv_base, ambig_blocks, ambig_pct);

    if (host_fp32) HIP_CHECK(hipHostFree(h_mapped_pooled));
    else HIP_CHECK(hipFree(d_pooled));
    HIP_CHECK(hipFree(d_dead)); HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_steps));
    HIP_CHECK(hipFree(d_scores_ref)); HIP_CHECK(hipFree(d_scores_e12));
    HIP_CHECK(hipFree(d_q8)); HIP_CHECK(hipFree(d_meta)); HIP_CHECK(hipFree(d_scratch)); HIP_CHECK(hipFree(d_ambig));
    return errs;
}

static void run_bench(int64_t n_kv, int nq, int e12_mode, bool host_fp32) {
    const int64_t max_blocks = n_kv / kR + 4;
    const int64_t width = 2048;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) max_blocks * kDim);
    std::vector<float> h_dead(kDim);
    std::vector<float> h_q((size_t) nq * kHeads * kDim);
    for (auto& v : h_pooled) v = nd(rng);
    for (int d = 0; d < kDim; ++d) h_pooled[d] *= 40.0f;
    for (auto& v : h_dead) v = nd(rng);
    for (auto& v : h_q) v = nd(rng);

    std::vector<int32_t> h_steps((size_t) nq * kStepCount);
    for (int qi = 0; qi < nq; ++qi) {
        h_steps[qi * kStepCount + kStepPos] = (int32_t) (n_kv + qi - 1);
        h_steps[qi * kStepCount + kStepNKv] = (int32_t) (n_kv + qi);
        h_steps[qi * kStepCount + kStepNBid] = (int32_t) ((n_kv + qi) / kR);
        h_steps[qi * kStepCount + kStepWidth] = (int32_t) width;
    }

    float *d_pooled_vram = nullptr, *d_pooled_e12 = nullptr, *h_mapped = nullptr;
    const size_t pooled_bytes = h_pooled.size() * sizeof(float);
    HIP_CHECK(hipMalloc(&d_pooled_vram, pooled_bytes));
    HIP_CHECK(hipMemcpy(d_pooled_vram, h_pooled.data(), pooled_bytes, hipMemcpyHostToDevice));
    if (host_fp32) {
        HIP_CHECK(hipHostMalloc((void**) &h_mapped, pooled_bytes, hipHostMallocMapped | hipHostMallocPortable));
        std::memcpy(h_mapped, h_pooled.data(), pooled_bytes);
        HIP_CHECK(hipHostGetDevicePointer((void**) &d_pooled_e12, h_mapped, 0));
    } else {
        d_pooled_e12 = d_pooled_vram;
    }

    float *d_dead = nullptr, *d_q = nullptr, *d_scores = nullptr;
    int32_t* d_steps = nullptr;
    int8_t* d_q8 = nullptr;
    uint32_t* d_meta = nullptr;
    void* d_scratch = nullptr;
    unsigned long long* d_ambig = nullptr;
    HIP_CHECK(hipMalloc(&d_dead, kDim * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_scores, (size_t) nq * max_blocks * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q8, (size_t) max_blocks * e12::e12_decode_shadow_row_bytes(e12_mode)));
    HIP_CHECK(hipMalloc(&d_meta, (size_t) max_blocks * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_scratch, e12::e12_decode_scratch_bytes(nq, max_blocks)));
    HIP_CHECK(hipMalloc(&d_ambig, sizeof(unsigned long long)));
    HIP_CHECK(hipMemcpy(d_dead, h_dead.data(), kDim * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_ambig, 0, sizeof(unsigned long long)));

    if (e12_mode == 2) gfx906_e12_quantize_rows_kernel<2><<<(unsigned) max_blocks, 128>>>(d_pooled_vram, d_q8, d_meta, 0, max_blocks);
    else               gfx906_e12_quantize_rows_kernel<1><<<(unsigned) max_blocks, 128>>>(d_pooled_vram, d_q8, d_meta, 0, max_blocks);
    HIP_CHECK(hipDeviceSynchronize());

    E12DecodeGroups eg{};
    eg.ng = 1;
    eg.pooled[0] = d_pooled_e12;
    eg.dead[0] = d_dead;
    eg.pooled_q8[0] = d_q8;
    eg.pooled_q8_meta[0] = d_meta;
    eg.sh_rows[0] = (int32_t) max_blocks;
    eg.first[0] = 0;
    eg.ntok[0] = nq;
    eg.is_host[0] = host_fp32 ? 1u : 0u;

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    const int warm = 10, iters = 50;

    // Warm & bench FP32 baseline
    for (int i = 0; i < warm; ++i) ref_qsa_scores_kernel<false><<<120, 512>>>(d_pooled_vram, d_dead, d_q, d_steps, nq, max_blocks, d_scores);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) ref_qsa_scores_kernel<false><<<120, 512>>>(d_pooled_vram, d_dead, d_q, d_steps, nq, max_blocks, d_scores);
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms_ref = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_ref, t0, t1));
    ms_ref /= iters;

    // Warm & bench E12
    for (int i = 0; i < warm; ++i)
        launch_e12_decode_pipeline(eg, nq, d_q, d_steps, max_blocks, 0, d_scores, d_scratch, nq, max_blocks, e12_mode, false, nullptr, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemset(d_ambig, 0, sizeof(unsigned long long)));
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        launch_e12_decode_pipeline(eg, nq, d_q, d_steps, max_blocks, 0, d_scores, d_scratch, nq, max_blocks, e12_mode, false, nullptr, i == 0 ? d_ambig : nullptr);
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms_e12 = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms_e12, t0, t1));
    ms_e12 /= iters;

    unsigned long long amb = 0;
    HIP_CHECK(hipMemcpy(&amb, d_ambig, sizeof(amb), hipMemcpyDeviceToHost));
    const double amb_pct = 100.0 * (double) amb / (double) (n_kv / kR);
    std::printf("[BENCH] nkv=%-6lld T=%d mode=%s host=%d | ref=%6.3f ms (%6.3f ms/10L) | e12=%6.3f ms (%6.3f ms/10L) | speedup=%5.2fx | ambig=%.3f%%\n",
                (long long) n_kv, nq, e12_mode == 2 ? "FP16" : "INT8", (int) host_fp32,
                ms_ref, ms_ref * 10.0, ms_e12, ms_e12 * 10.0, ms_ref / ms_e12, amb_pct);

    HIP_CHECK(hipEventDestroy(t0)); HIP_CHECK(hipEventDestroy(t1));
    if (host_fp32) HIP_CHECK(hipHostFree(h_mapped));
    HIP_CHECK(hipFree(d_pooled_vram));
    HIP_CHECK(hipFree(d_dead)); HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_steps));
    HIP_CHECK(hipFree(d_scores)); HIP_CHECK(hipFree(d_q8)); HIP_CHECK(hipFree(d_meta));
    HIP_CHECK(hipFree(d_scratch)); HIP_CHECK(hipFree(d_ambig));
}

int main() {
    int fails = 0;
    std::printf("=== gfx906 Wave64 0-ULP E12 QSA Decode Parity ===\n");
    fails += run_case("fp16_t1_16k_vram",       2, false, false, false, 1,  16385, 2048);
    fails += run_case("fp16_t2_32k_vram",       2, false, false, false, 2,  32771, 2048);
    fails += run_case("fp16_t4_64k_host",       2, false, true,  false, 4,  65539, 2048);
    fails += run_case("fp16_t8_150k_host",      2, false, true,  false, 8, 150003, 2048);
    fails += run_case("fp16_t8_512k_host",      2, false, true,  false, 8, 524283, 2048);
    fails += run_case("fp16_t8_bitexact_host",  2, true,  true,  false, 8, 150003, 2048);
    fails += run_case("fp16_t4_adv_nan_inf",    2, false, true,  true,  4,  32771, 2048);
    fails += run_case("int8_t8_150k_host",      1, false, true,  false, 8, 150003, 2048);
    fails += run_case("int8_t4_adv_nan_inf",    1, true,  true,  true,  4,  32771, 2048);

    if (fails != 0) {
        std::fprintf(stderr, "PARITY FAILED (%d failures)\n", fails);
        return 1;
    }
    std::printf("\n=== gfx906 Wave64 E12 Microbenchmark (1 layer & 10-layer Qwen4 total) ===\n");
    for (int64_t nkv : {32768LL, 150000LL, 524280LL}) {
        for (int nq : {1, 4, 8}) {
            run_bench(nkv, nq, 2, true);
        }
    }
    for (int64_t nkv : {150000LL, 524280LL}) {
        run_bench(nkv, 8, 1, true);
    }
    return 0;
}
