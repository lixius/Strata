// engine/src/nemochonk/nc_expert_cache.hpp
// Hybrid MI50 HBM2 Adaptive Slot Cache (~21.5 GiB) + 18-Thread Xeon AVX2 mxfp4_q8_0 Host Pool
// for NemoChonk-Nano-95B-A7B-Preview (28 trunk MoE layers + 1 MTP MoE layer = 29 parameterized layers).
//
// Features:
//   - Maps `experts.bin` (44.625 GiB) with MADV_HUGEPAGE (+ optional mlock2(MLOCK_ONFAULT))
//     and supports an additional MTP expert bank (layer 28, 512 experts = 1.594 GiB)
//   - Parameterized `num_moe_layers` (default 29 = 28 trunk + 1 MTP; works with any N >= 1)
//   - Repacks VRAM-resident experts into 64-row SoA (`SoA64`, +0 B VRAM) for peak gfx906 bandwidth
//   - Persistent 18-thread Xeon AVX2+FMA+F16C worker pool pinned to physical cores 0..17,
//     hybrid spin/futex wakeup (<1 us latency), row-chunk parallelism (even 1 miss saturates 18 cores!),
//     and multi-token shared-weight AVX2 `mxfp4_q8_0` batching (3-4x less DDR4 traffic on MTP verify & prefill!)
//   - True GPU/CPU overlap via split `submit_layer_cpu(...)` / `launch_layer_gpu(...)` / `wait_and_merge_cpu(...)`
//     (leverages NemoChonk's `shortcut_moe_pos1 = true` so CPU misses overlap with mixer + shared + GPU hits!)
//   - Async EMA frequency slot promotion + binary profile save/load
//
// Opt-out env flags:
//   STRATA_NC_MOE_AVX2_MT=0  -> forces single-token strata::quant::dot_kernel(MXFP4) per pair on CPU
//   STRATA_NC_MOE_PIN_CPU=0  -> disables pthread CPU affinity pinning
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "gfx906_nc_moe.cuh"
#include "nc_format.h"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

namespace nc_moe {

// ============================================================================
// Exact CPU MXFP4 x Q8_0 Kernels (Bit-aligned with strata::quant & gfx906 GPU)
// ============================================================================

inline constexpr int8_t kCpuFp4Table[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline float cpu_e8m0_to_fp32_half(uint8_t e) noexcept {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t)(e - 1u) << 23);
    float r;
    std::memcpy(&r, &bits, sizeof(float));
    return r;
}

static inline float cpu_fp16_to_fp32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

static inline uint16_t cpu_fp32_to_fp16(float f) noexcept {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

static inline float cpu_clamped_relu2(float x) noexcept {
    if (x <= 0.0f) return 0.0f;
    if (x >= 160.0f) return kClampScale * kClampScale;
    const float c = kClampScale * std::tanh(x * kInvClampScale);
    return c * c;
}

static inline void cpu_quantize_q8_0_block32(const float* src32, NcBlockQ8_0* dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(src32[i]);
        if (a > amax) amax = a;
    }
    const uint16_t dh = cpu_fp32_to_fp16(amax * (1.0f / 127.0f));
    const float d_f16 = cpu_fp16_to_fp32(dh);
    const float inv   = (d_f16 > 0.0f) ? (1.0f / d_f16) : 0.0f;
    dst->d = dh;
    for (int i = 0; i < 32; ++i) {
        int q = (int)std::nearbyintf(src32[i] * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        dst->qs[i] = (int8_t)q;
    }
}

#if defined(__AVX2__)
static inline __m256i cpu_avx2_mul_add_epi8(__m256i a, __m256i b) noexcept {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i sy = _mm256_sign_epi8(b, a);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline float cpu_avx2_hsum8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Multi-token shared-weight AVX2 MXFP4 x Q8_0 dot product (2x unrolled + prefetch):
// Loads each weight row ONCE, unpacks E2M1 nibbles ONCE via vpshufb, dots against M = 1..4
// L1-resident activation rows simultaneously (exact same arithmetic as strata::quant::dot_mxfp4_q8_0!).
template <int MT>
static inline void cpu_dot_mxfp4_q8_0_mt_avx2(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const NcBlockQ8_0* const (&xrows)[MT],
    float (&out)[MT]) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kCpuFp4Table));
    const __m128i m4b    = _mm_set1_epi8(0x0f);
    const __m256i mone   = _mm256_set1_epi16(1);

    __m256 acc0[MT], acc1[MT];
    for (int m = 0; m < MT; ++m) {
        acc0[m] = _mm256_setzero_ps();
        acc1[m] = _mm256_setzero_ps();
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&wrow[ib + 6]), _MM_HINT_T0);
        }
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 0].qs));
        const __m128i q4b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib + 1].qs));
        const __m256i q4v0 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        const __m256i q4v1 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4b, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4b, 4), m4b)), 1);
        const float sw0 = cpu_e8m0_to_fp32_half(wrow[ib + 0].e);
        const float sw1 = cpu_e8m0_to_fp32_half(wrow[ib + 1].e);

        for (int m = 0; m < MT; ++m) {
            const __m256i q8v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[m][ib + 0].qs));
            const __m256i q8v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[m][ib + 1].qs));
            const __m256i p0 = _mm256_madd_epi16(cpu_avx2_mul_add_epi8(q4v0, q8v0), mone);
            const __m256i p1 = _mm256_madd_epi16(cpu_avx2_mul_add_epi8(q4v1, q8v1), mone);
            const __m256 sc0 = _mm256_set1_ps(cpu_fp16_to_fp32(xrows[m][ib + 0].d) * sw0);
            const __m256 sc1 = _mm256_set1_ps(cpu_fp16_to_fp32(xrows[m][ib + 1].d) * sw1);
            acc0[m] = _mm256_fmadd_ps(sc0, _mm256_cvtepi32_ps(p0), acc0[m]);
            acc1[m] = _mm256_fmadd_ps(sc1, _mm256_cvtepi32_ps(p1), acc1[m]);
        }
    }
    for (; ib < nb; ++ib) {
        const __m128i q4a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow[ib].qs));
        const __m256i q4v = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(lut128, _mm_and_si128(q4a, m4b))),
            _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4a, 4), m4b)), 1);
        const float sw = cpu_e8m0_to_fp32_half(wrow[ib].e);
        for (int m = 0; m < MT; ++m) {
            const __m256i q8v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xrows[m][ib].qs));
            const __m256i p   = _mm256_madd_epi16(cpu_avx2_mul_add_epi8(q4v, q8v), mone);
            const __m256 sc   = _mm256_set1_ps(cpu_fp16_to_fp32(xrows[m][ib].d) * sw);
            acc0[m] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p), acc0[m]);
        }
    }

    for (int m = 0; m < MT; ++m) out[m] = cpu_avx2_hsum8(_mm256_add_ps(acc0[m], acc1[m]));
}
#endif

static inline void cpu_dot_mxfp4_q8_0_scalar(
    int nb,
    const NcBlockMxfp4* __restrict__ wrow,
    const NcBlockQ8_0* __restrict__ xrow,
    float* out) noexcept {
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float d = cpu_fp16_to_fp32(xrow[ib].d) * cpu_e8m0_to_fp32_half(wrow[ib].e);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = wrow[ib].qs[j];
            sumi += (int)xrow[ib].qs[j]      * (int)kCpuFp4Table[b & 0x0Fu];
            sumi += (int)xrow[ib].qs[j + 16] * (int)kCpuFp4Table[b >> 4];
        }
        sumf += d * (float)sumi;
    }
    *out = sumf;
}

inline bool moe_cpu_avx2_mt_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_AVX2_MT");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool moe_cpu_pin_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NC_MOE_PIN_CPU");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// ============================================================================
// Persistent 18-Thread Xeon AVX2 Worker Pool (row-chunked W1 -> barrier -> W2)
// ============================================================================
struct CpuMissGroup {
    const uint8_t* expert_ptr = nullptr; // raw AoS [w1 | w2], kExpertBytes
    int32_t count             = 0;       // 1..4 tokens sharing this expert
    int32_t tok_idx[4]        = {};      // index into x_latent_q8 [T, 24]
    int32_t miss_out_idx[4]   = {};      // index into miss_out [n_miss, 768]
};

class NcCpuExpertPool {
public:
    static constexpr int kW1ChunkRows = 64;  // 4096 / 64 = 64 chunks/expert (2 Q8_0 blocks/chunk -> finer balance!)
    static constexpr int kW1Chunks    = kExpertHidden / kW1ChunkRows; // 64
    static constexpr int kW2ChunkRows = 32;  // 768 / 32 = 24 chunks/expert (>= 18 cores even for 1 miss expert!)
    static constexpr int kW2Chunks    = kLatentDim / kW2ChunkRows;    // 24

    NcCpuExpertPool() = default;
    ~NcCpuExpertPool() { shutdown(); }
    NcCpuExpertPool(const NcCpuExpertPool&) = delete;
    NcCpuExpertPool& operator=(const NcCpuExpertPool&) = delete;

    void init(int num_workers = 18) {
        shutdown();
        if (num_workers < 1) num_workers = 1;
        n_workers_ = num_workers;

        // Resolve strata::quant AVX2 mxfp4_q8_0 dot function for single-token / fallback verification
        const auto* dk = strata::quant::dot_kernel(strata::quant::Type::MXFP4, strata::quant::Arith::Avx2);
        if (!dk) dk = strata::quant::dot_kernel(strata::quant::Type::MXFP4, strata::quant::Arith::Generic);
        strata_dot_fn_ = dk ? dk->fn : nullptr;

        stop_.store(false, std::memory_order_release);
        gen_.store(0, std::memory_order_release);
        workers_.reserve((size_t)n_workers_);
        for (int w = 0; w < n_workers_; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        n_workers_ = 0;
    }

    // Asynchronous submission: returns immediately while 18 Xeon threads compute W1 + ClampedReLU2 + Q8_0 + W2!
    void submit(
        const CpuMissGroup* groups, int n_groups,
        const NcBlockQ8_0* x_latent_q8,
        float* miss_out) {
        if (n_groups <= 0) {
            in_flight_ = false;
            return;
        }
        // Ensure scratch intermediate Q8_0 buffer for all active miss pairs
        int total_pairs = 0;
        for (int g = 0; g < n_groups; ++g) total_pairs += groups[g].count;
        if ((int)mid_q8_buf_.size() < total_pairs * kHiddenBlocks) {
            mid_q8_buf_.resize((size_t)total_pairs * kHiddenBlocks);
        }

        cur_groups_    = groups;
        cur_n_groups_  = n_groups;
        cur_x_q8_      = x_latent_q8;
        cur_miss_out_  = miss_out;
        cur_use_mt_    = moe_cpu_avx2_mt_on();

        w1_next_.store(0, std::memory_order_relaxed);
        w1_done_chunks_.store(0, std::memory_order_relaxed);
        w2_next_.store(0, std::memory_order_relaxed);
        workers_done_.store(0, std::memory_order_release);

        in_flight_ = true;
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    void wait() {
        if (!in_flight_) return;
        // Brief spin then yield/wait for all workers to finish
        while (workers_done_.load(std::memory_order_acquire) < n_workers_) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        in_flight_ = false;
    }

    int num_workers() const noexcept { return n_workers_; }
    strata::quant::DotFn strata_dot_fn() const noexcept { return strata_dot_fn_; }

private:
    void run_w1_chunk(int chunk_global) noexcept {
        const int g     = chunk_global / kW1Chunks;
        const int c     = chunk_global - g * kW1Chunks;
        const int row0  = c * kW1ChunkRows;
        const auto& grp = cur_groups_[g];
        const int cnt   = grp.count;
        const auto* w1  = reinterpret_cast<const NcBlockMxfp4*>(grp.expert_ptr)
                        + (size_t)row0 * kLatentBlocks;

        float vals[4][32];
        for (int blk2 = 0; blk2 < 2; ++blk2) {
            const int rbase = blk2 * 32;
            const int out_blk = (row0 >> 5) + blk2;
#if defined(__AVX2__)
            if (cur_use_mt_ && cnt >= 2) {
                if (cnt == 2) {
                    const NcBlockQ8_0* xs[2] = {
                        cur_x_q8_ + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[1] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out2[2];
                        cpu_dot_mxfp4_q8_0_mt_avx2<2>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, out2);
                        vals[0][r] = cpu_clamped_relu2(out2[0]);
                        vals[1][r] = cpu_clamped_relu2(out2[1]);
                    }
                } else if (cnt == 3) {
                    const NcBlockQ8_0* xs[3] = {
                        cur_x_q8_ + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[1] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[2] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out3[3];
                        cpu_dot_mxfp4_q8_0_mt_avx2<3>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, out3);
                        vals[0][r] = cpu_clamped_relu2(out3[0]);
                        vals[1][r] = cpu_clamped_relu2(out3[1]);
                        vals[2][r] = cpu_clamped_relu2(out3[2]);
                    }
                } else {
                    const NcBlockQ8_0* xs[4] = {
                        cur_x_q8_ + (size_t)grp.tok_idx[0] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[1] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[2] * kLatentBlocks,
                        cur_x_q8_ + (size_t)grp.tok_idx[3] * kLatentBlocks
                    };
                    for (int r = 0; r < 32; ++r) {
                        float out4[4];
                        cpu_dot_mxfp4_q8_0_mt_avx2<4>(kLatentBlocks, w1 + (size_t)(rbase + r) * kLatentBlocks, xs, out4);
                        vals[0][r] = cpu_clamped_relu2(out4[0]);
                        vals[1][r] = cpu_clamped_relu2(out4[1]);
                        vals[2][r] = cpu_clamped_relu2(out4[2]);
                        vals[3][r] = cpu_clamped_relu2(out4[3]);
                    }
                }
            } else
#endif
            {
                for (int r = 0; r < 32; ++r) {
                    const NcBlockMxfp4* wr = w1 + (size_t)(rbase + r) * kLatentBlocks;
                    for (int m = 0; m < cnt; ++m) {
                        float dot = 0.0f;
                        const NcBlockQ8_0* xr = cur_x_q8_ + (size_t)grp.tok_idx[m] * kLatentBlocks;
                        if (strata_dot_fn_) strata_dot_fn_(kLatentDim, &dot, wr, xr);
                        else cpu_dot_mxfp4_q8_0_scalar(kLatentBlocks, wr, xr, &dot);
                        vals[m][r] = cpu_clamped_relu2(dot);
                    }
                }
            }

            for (int m = 0; m < cnt; ++m) {
                cpu_quantize_q8_0_block32(
                    vals[m],
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[m] * kHiddenBlocks + out_blk);
            }
        }
    }

    void run_w2_chunk(int chunk_global) noexcept {
        const int g     = chunk_global / kW2Chunks;
        const int c     = chunk_global - g * kW2Chunks;
        const int row0  = c * kW2ChunkRows;
        const auto& grp = cur_groups_[g];
        const int cnt   = grp.count;
        const auto* w2  = reinterpret_cast<const NcBlockMxfp4*>(grp.expert_ptr + kExpertW1Bytes)
                        + (size_t)row0 * kHiddenBlocks;

#if defined(__AVX2__)
        if (cur_use_mt_ && cnt >= 2) {
            if (cnt == 2) {
                const NcBlockQ8_0* xs[2] = {
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[0] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[1] * kHiddenBlocks
                };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out2[2];
                    cpu_dot_mxfp4_q8_0_mt_avx2<2>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xs, out2);
                    o0[r] = out2[0]; o1[r] = out2[1];
                }
            } else if (cnt == 3) {
                const NcBlockQ8_0* xs[3] = {
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[0] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[1] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[2] * kHiddenBlocks
                };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                float* o2 = cur_miss_out_ + (size_t)grp.miss_out_idx[2] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out3[3];
                    cpu_dot_mxfp4_q8_0_mt_avx2<3>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xs, out3);
                    o0[r] = out3[0]; o1[r] = out3[1]; o2[r] = out3[2];
                }
            } else {
                const NcBlockQ8_0* xs[4] = {
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[0] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[1] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[2] * kHiddenBlocks,
                    mid_q8_buf_.data() + (size_t)grp.miss_out_idx[3] * kHiddenBlocks
                };
                float* o0 = cur_miss_out_ + (size_t)grp.miss_out_idx[0] * kLatentDim + row0;
                float* o1 = cur_miss_out_ + (size_t)grp.miss_out_idx[1] * kLatentDim + row0;
                float* o2 = cur_miss_out_ + (size_t)grp.miss_out_idx[2] * kLatentDim + row0;
                float* o3 = cur_miss_out_ + (size_t)grp.miss_out_idx[3] * kLatentDim + row0;
                for (int r = 0; r < kW2ChunkRows; ++r) {
                    float out4[4];
                    cpu_dot_mxfp4_q8_0_mt_avx2<4>(kHiddenBlocks, w2 + (size_t)r * kHiddenBlocks, xs, out4);
                    o0[r] = out4[0]; o1[r] = out4[1]; o2[r] = out4[2]; o3[r] = out4[3];
                }
            }
            return;
        }
#endif
        for (int r = 0; r < kW2ChunkRows; ++r) {
            const NcBlockMxfp4* wr = w2 + (size_t)r * kHiddenBlocks;
            for (int m = 0; m < cnt; ++m) {
                float dot = 0.0f;
                const NcBlockQ8_0* xr = mid_q8_buf_.data() + (size_t)grp.miss_out_idx[m] * kHiddenBlocks;
                if (strata_dot_fn_) strata_dot_fn_(kExpertHidden, &dot, wr, xr);
                else cpu_dot_mxfp4_q8_0_scalar(kHiddenBlocks, wr, xr, &dot);
                cur_miss_out_[(size_t)grp.miss_out_idx[m] * kLatentDim + row0 + r] = dot;
            }
        }
    }

    void worker_loop(int worker_id) {
#if defined(__linux__)
        if (moe_cpu_pin_on()) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(worker_id, &cpuset); // Physical cores 0..17 on Xeon E5-2673 v4
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        }
#endif
        uint64_t seen_gen = 0;
        for (;;) {
            // Hybrid spin (~2 ms on Broadwell ~4 ns/pause -> 0 futex wakeups across 28 layers,
            // 0% idle CPU after 2 ms quiescence!)
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 400000) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                } else {
                    sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return gen_.load(std::memory_order_seq_cst) != seen_gen ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) break;
            seen_gen = gen_.load(std::memory_order_acquire);

            const int tot_w1 = cur_n_groups_ * kW1Chunks;
            for (;;) {
                const int idx = w1_next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tot_w1) break;
                run_w1_chunk(idx);
                w1_done_chunks_.fetch_add(1, std::memory_order_release);
            }

            // Wait until all W1 chunks complete before starting W2
            while (w1_done_chunks_.load(std::memory_order_acquire) < tot_w1) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }

            const int tot_w2 = cur_n_groups_ * kW2Chunks;
            for (;;) {
                const int idx = w2_next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tot_w2) break;
                run_w2_chunk(idx);
            }

            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_workers_ = 0;
    strata::quant::DotFn strata_dot_fn_ = nullptr;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_workers_{0};

    const CpuMissGroup* cur_groups_   = nullptr;
    int                 cur_n_groups_ = 0;
    const NcBlockQ8_0*  cur_x_q8_     = nullptr;
    float*              cur_miss_out_ = nullptr;
    bool                cur_use_mt_   = true;
    bool                in_flight_    = false;

    std::atomic<int> w1_next_{0};
    std::atomic<int> w1_done_chunks_{0};
    std::atomic<int> w2_next_{0};
    std::atomic<int> workers_done_{0};
    std::vector<NcBlockQ8_0> mid_q8_buf_;
};

// ============================================================================
// Hybrid VRAM Adaptive Slot Cache + Overlap Dispatcher (28 trunk + 1 MTP = 29 layers)
// ============================================================================
struct NcExpertCacheConfig {
    int32_t num_moe_layers       = nc::NC_NUM_MOE_LAYERS; // Set to 29 when MTP layer 28 is attached
    int32_t num_experts_per_layer = kNumExperts;          // 512
    size_t  vram_budget_bytes    = 0;                     // 0 = auto (free_vram - vram_reserve_bytes), unless force_cpu_only=true
    size_t  vram_reserve_bytes   = 1024ull * 1024 * 1024; // 1 GiB reserve when auto-sizing
    int32_t max_tokens           = 512;                   // workspace sizing for prefill chunks
    int32_t pool_workers         = 18;
    int32_t mtp_layer_idx        = -1;                    // e.g. 28 if num_moe_layers == 29
    int32_t mtp_initial_slots    = 256;                   // initial slots reserved for MTP layer on startup
    bool    force_cpu_only       = false;                 // true = 0 VRAM slots (all experts on CPU AVX2 pool)
    bool    mlock_experts        = false;
    bool    use_soa64            = true;
    float   ema_decay            = 0.995f;
    float   promote_hysteresis   = 1.25f;
    int32_t max_promote_per_step = 4;
    std::string profile_path;
};

// Per-layer in-flight dispatch handle enabling true GPU/CPU overlap
struct NcMoeDispatchHandle {
    int32_t layer_idx      = -1;
    int32_t n_tok          = 0;
    int32_t n_gpu_tiles    = 0;
    int32_t max_tile_count = 0;
    int32_t n_cpu_groups   = 0;
    int32_t n_cpu_miss     = 0;
    bool    cpu_submitted  = false;
};

class NcExpertCache {
public:
    NcExpertCache() = default;
    ~NcExpertCache() { destroy(); }
    NcExpertCache(const NcExpertCache&) = delete;
    NcExpertCache& operator=(const NcExpertCache&) = delete;

    // Initialize from `experts.bin` (trunk layers 0..27) + optional `mtp.bin` experts (layer 28).
    hipError_t init_from_files(
        const std::string& experts_bin_path,
        const NcExpertCacheConfig& cfg,
        const std::string& mtp_bin_path = "",
        uint64_t mtp_experts_offset = 0) {
        destroy();
        cfg_ = cfg;
        use_soa64_ = cfg.use_soa64 && moe_soa64_on();

        // Map trunk experts.bin
        if (!mmap_file(experts_bin_path, trunk_fd_, trunk_map_, trunk_map_bytes_, cfg.mlock_experts)) {
            return hipErrorFileNotFound;
        }
        if (trunk_map_bytes_ < sizeof(nc::NcExpertsHeader)) { destroy(); return hipErrorInvalidValue; }
        nc::NcExpertsHeader hdr{};
        std::memcpy(&hdr, trunk_map_, sizeof(hdr));
        if (std::memcmp(hdr.magic, nc::NC_EXPERTS_MAGIC, 8) != 0 ||
            hdr.version != nc::NC_PACK_VERSION ||
            hdr.expert_stride_bytes != kExpertBytes) {
            destroy();
            return hipErrorInvalidValue;
        }

        const int32_t trunk_layers = (int32_t)hdr.num_moe_layers;
        const bool has_mtp = !mtp_bin_path.empty() && mtp_experts_offset > 0;
        num_layers_ = has_mtp ? (trunk_layers + 1) : trunk_layers;
        if (cfg_.num_moe_layers > 0 && cfg_.num_moe_layers <= num_layers_) {
            num_layers_ = cfg_.num_moe_layers;
        }
        num_experts_ = (int32_t)hdr.num_experts_per_layer;
        if (has_mtp) {
            if (!mmap_file(mtp_bin_path, mtp_fd_, mtp_map_, mtp_map_bytes_, cfg.mlock_experts)) {
                destroy();
                return hipErrorFileNotFound;
            }
            if (mtp_experts_offset + (uint64_t)num_experts_ * kExpertBytes > mtp_map_bytes_) {
                destroy();
                return hipErrorInvalidValue;
            }
        }

        layer_host_bases_.resize((size_t)num_layers_, nullptr);
        for (int32_t l = 0; l < std::min(trunk_layers, num_layers_); ++l) {
            layer_host_bases_[l] = trunk_map_ + hdr.data_offset + (size_t)l * (size_t)num_experts_ * kExpertBytes;
        }
        if (has_mtp && trunk_layers < num_layers_) {
            layer_host_bases_[trunk_layers] = mtp_map_ + mtp_experts_offset;
            if (cfg_.mtp_layer_idx < 0) cfg_.mtp_layer_idx = trunk_layers;
        }

        return init_runtime_resources();
    }

    // Initialize from caller-owned host pointers (ideal for unit tests & synthetic benchmarks!).
    hipError_t init_from_memory(
        const std::vector<const uint8_t*>& layer_host_ptrs,
        const NcExpertCacheConfig& cfg) {
        destroy();
        cfg_ = cfg;
        use_soa64_ = cfg.use_soa64 && moe_soa64_on();
        num_layers_  = (int32_t)layer_host_ptrs.size();
        num_experts_ = cfg.num_experts_per_layer;
        layer_host_bases_ = layer_host_ptrs;
        return init_runtime_resources();
    }

    // ---- Step 1: Partition hits/misses & asynchronously dispatch CPU misses to 18 Xeon threads! ----
    // Call right after router topk + latent_q8 D2H (BEFORE mixer if using shortcut_moe_pos1 overlap!).
    void submit_layer_cpu(
        int32_t layer_idx,
        int32_t n_tok,
        const int32_t* h_topk_ids,      // [n_tok * 10]
        const NcBlockQ8_0* h_x_q8,      // [n_tok * 24]
        NcMoeDispatchHandle& h) {
        h = {};
        h.layer_idx = layer_idx;
        h.n_tok     = n_tok;
        if (n_tok <= 0 || layer_idx < 0 || layer_idx >= num_layers_) return;

        ++step_counter_;
        if ((step_counter_ & 127ull) == 0ull) decay_all_ema();

        // Bucket active pairs by expert id (O(T * 10) flat buckets — zero heap allocs!)
        active_experts_.clear();
        for (int32_t t = 0; t < n_tok; ++t) {
            for (int32_t k = 0; k < kTopK; ++k) {
                const int32_t p = t * kTopK + k;
                const int32_t e = h_topk_ids[p];
                if (e < 0 || e >= num_experts_) continue;
                auto& b = exp_buckets_[e];
                if (b.empty()) active_experts_.push_back(e);
                b.push_back({t, p});
            }
        }

        const int32_t layer_off = layer_idx * num_experts_;
        h_tiles_buf_.clear();
        cpu_groups_.clear();
        h_miss_pair_idx_.clear();
        int32_t max_tc = 0;
        int32_t miss_cursor = 0;

        for (int32_t e : active_experts_) {
            auto& pairs = exp_buckets_[e];
            const int32_t gidx = layer_off + e;
            auto& meta = exp_meta_[gidx];
            meta.ema += (float)pairs.size();
            meta.last_step = step_counter_;

            total_lookups_ += (uint64_t)pairs.size();
            if (meta.slot >= 0) {
                total_hits_ += (uint64_t)pairs.size();
                // Tile into groups of up to 8 tokens sharing this VRAM slot
                for (size_t i = 0; i < pairs.size(); i += 8) {
                    NcMoeTile tile{};
                    tile.slot  = meta.slot;
                    const int32_t c = (int32_t)std::min<size_t>(8, pairs.size() - i);
                    tile.count = c;
                    if (c > max_tc) max_tc = c;
                    for (int32_t m = 0; m < c; ++m) {
                        tile.tok_idx[m]  = pairs[i + m].first;
                        tile.pair_idx[m] = pairs[i + m].second;
                    }
                    h_tiles_buf_.push_back(tile);
                }
            } else {
                // VRAM miss -> queue for 18-thread Xeon AVX2 pool (grouped up to 4 tokens per batch)
                const uint8_t* eptr = host_expert_ptr(layer_idx, e);
                for (size_t i = 0; i < pairs.size(); i += 4) {
                    CpuMissGroup grp{};
                    grp.expert_ptr = eptr;
                    const int32_t c = (int32_t)std::min<size_t>(4, pairs.size() - i);
                    grp.count = c;
                    for (int32_t m = 0; m < c; ++m) {
                        grp.tok_idx[m]      = pairs[i + m].first;
                        grp.miss_out_idx[m] = miss_cursor;
                        h_miss_pair_idx_.push_back(pairs[i + m].second);
                        ++miss_cursor;
                    }
                    cpu_groups_.push_back(grp);
                }
                // Record promotion candidate
                if ((int)promote_candidates_.size() < 64) {
                    promote_candidates_.push_back(gidx);
                }
            }
            pairs.clear();
        }

        h.n_gpu_tiles    = (int32_t)h_tiles_buf_.size();
        h.max_tile_count = max_tc;
        h.n_cpu_groups   = (int32_t)cpu_groups_.size();
        h.n_cpu_miss     = miss_cursor;

        if (h.n_cpu_groups > 0) {
            ensure_miss_buffers(miss_cursor);
            cpu_pool_.submit(cpu_groups_.data(), h.n_cpu_groups, h_x_q8, h_miss_out_pinned_);
            h.cpu_submitted = true;
        }
    }

    // ---- Step 2: Launch VRAM-hit experts on MI50 GPU (runs CONCURRENTLY with Xeon CPU!) ----
    void launch_layer_gpu(
        const NcMoeDispatchHandle& h,
        const NcQ8_0Gpu* d_x_latent_q8,
        float* d_pair_out,
        hipStream_t stream) {
        if (h.n_gpu_tiles <= 0) return;
        ensure_gpu_tile_buffers(h.n_gpu_tiles, h.n_tok);
        const int rslot = tile_ring_idx_++ & 3;
        NcMoeTile* h_dst = h_tiles_pinned_ + (size_t)rslot * (size_t)cap_tiles_;
        std::memcpy(h_dst, h_tiles_buf_.data(), (size_t)h.n_gpu_tiles * sizeof(NcMoeTile));
        (void)hipMemcpyAsync(d_tiles_, h_dst, (size_t)h.n_gpu_tiles * sizeof(NcMoeTile),
                             hipMemcpyHostToDevice, stream);
        launch_grouped_mxfp4_experts(
            d_vram_pool_, d_x_latent_q8, d_tiles_, h.n_gpu_tiles, h.max_tile_count,
            d_h_mid_q8_, d_pair_out, stream, use_soa64_);
    }

    // ---- Step 3: Join Xeon CPU misses, H2D tiny [n_miss, 768] outputs, scatter into d_pair_out! ----
    void wait_and_merge_cpu(
        NcMoeDispatchHandle& h,
        float* d_pair_out,
        hipStream_t stream) {
        if (!h.cpu_submitted || h.n_cpu_miss <= 0) return;
        cpu_pool_.wait();
        h.cpu_submitted = false;
        const size_t out_bytes = (size_t)h.n_cpu_miss * kLatentDim * sizeof(float);
        const size_t idx_bytes = (size_t)h.n_cpu_miss * sizeof(int32_t);
        std::memcpy(h_miss_idx_pinned_, h_miss_pair_idx_.data(), idx_bytes);
        (void)hipMemcpyAsync(d_miss_out_, h_miss_out_pinned_, out_bytes, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_miss_pair_idx_, h_miss_idx_pinned_, idx_bytes, hipMemcpyHostToDevice, stream);
        launch_scatter_miss(d_miss_out_, d_miss_pair_idx_, d_pair_out, h.n_cpu_miss, stream);
    }

    // Convenience synchronous wrapper (when caller doesn't split across mixer/shared_experts).
    void run_layer_sync(
        int32_t layer_idx, int32_t n_tok,
        const int32_t* h_topk_ids, const NcBlockQ8_0* h_x_q8,
        const NcQ8_0Gpu* d_x_latent_q8, float* d_pair_out, hipStream_t stream) {
        NcMoeDispatchHandle h;
        submit_layer_cpu(layer_idx, n_tok, h_topk_ids, h_x_q8, h);
        launch_layer_gpu(h, d_x_latent_q8, d_pair_out, stream);
        wait_and_merge_cpu(h, d_pair_out, stream);
    }

    // ---- Async EMA Frequency Slot Promotion (call between decode steps) ----
    int32_t step_promote(hipStream_t stream = nullptr, int32_t max_promotes = -1) {
        if (num_slots_ <= 0 || promote_candidates_.empty()) return 0;
        if (max_promotes < 0) max_promotes = cfg_.max_promote_per_step;
        if (max_promotes <= 0) return 0;

        // Deduplicate & sort candidates descending by EMA
        std::sort(promote_candidates_.begin(), promote_candidates_.end(),
                  [&](int32_t a, int32_t b) { return exp_meta_[a].ema > exp_meta_[b].ema; });
        promote_candidates_.erase(std::unique(promote_candidates_.begin(), promote_candidates_.end()),
                                  promote_candidates_.end());

        hipStream_t st = stream ? stream : promote_stream_;
        int32_t promoted = 0;
        for (int32_t cand_gidx : promote_candidates_) {
            if (promoted >= max_promotes) break;
            if (exp_meta_[cand_gidx].slot >= 0) continue;

            // Find coldest resident slot via random/strided sampling of 32 slots (O(1), <200 ns!)
            int32_t victim_slot = -1;
            float   victim_ema  = 1e30f;
            const int32_t sample_n = std::min(num_slots_, 32);
            for (int32_t s = 0; s < sample_n; ++s) {
                const int32_t sl = (int32_t)((promote_probe_ + (uint64_t)s * 2654435761ull) % (uint64_t)num_slots_);
                const int32_t owner = slot_owner_[sl];
                if (owner < 0) { victim_slot = sl; victim_ema = -1.0f; break; }
                const float e = exp_meta_[owner].ema;
                if (e < victim_ema) { victim_ema = e; victim_slot = sl; }
            }
            promote_probe_ += 31ull;
            if (victim_slot < 0) continue;

            if (victim_ema >= 0.0f && exp_meta_[cand_gidx].ema <= victim_ema * cfg_.promote_hysteresis) {
                continue;
            }

            const int32_t old_owner = slot_owner_[victim_slot];
            if (old_owner >= 0) exp_meta_[old_owner].slot = -1;

            const int32_t l = cand_gidx / num_experts_;
            const int32_t e = cand_gidx % num_experts_;
            upload_expert_to_slot(l, e, victim_slot, st);
            slot_owner_[victim_slot] = cand_gidx;
            exp_meta_[cand_gidx].slot = victim_slot;
            ++promoted;
            ++total_promotions_;
        }
        promote_candidates_.clear();
        if (promoted > 0 && st == promote_stream_) (void)hipStreamSynchronize(promote_stream_);
        return promoted;
    }

    // ---- Frequency Profile Save / Load ----
    bool save_profile(const std::string& path) const {
        if (path.empty() || exp_meta_.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const uint32_t hdr[4] = {0x4E435052u, 1u, (uint32_t)num_layers_, (uint32_t)num_experts_};
        std::vector<float> emas(exp_meta_.size());
        for (size_t i = 0; i < exp_meta_.size(); ++i) emas[i] = exp_meta_[i].ema;
        const bool ok = (std::fwrite(hdr, sizeof(uint32_t), 4, f) == 4) &&
                        (std::fwrite(emas.data(), sizeof(float), emas.size(), f) == emas.size());
        std::fclose(f);
        return ok;
    }

    bool load_profile(const std::string& path) {
        if (path.empty() || exp_meta_.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[4] = {};
        if (std::fread(hdr, sizeof(uint32_t), 4, f) != 4 ||
            hdr[0] != 0x4E435052u || hdr[1] != 1u ||
            (int32_t)hdr[2] != num_layers_ || (int32_t)hdr[3] != num_experts_) {
            std::fclose(f);
            return false;
        }
        std::vector<float> emas(exp_meta_.size());
        const bool ok = (std::fread(emas.data(), sizeof(float), emas.size(), f) == emas.size());
        std::fclose(f);
        if (!ok) return false;
        for (size_t i = 0; i < exp_meta_.size(); ++i) exp_meta_[i].ema = emas[i];
        return true;
    }

    // Force-pin specific expert (l, e) into VRAM slot (useful for tests & warmup)
    bool pin_expert_to_slot(int32_t layer_idx, int32_t expert_id, int32_t slot, hipStream_t stream = nullptr) {
        if (layer_idx < 0 || layer_idx >= num_layers_ || expert_id < 0 || expert_id >= num_experts_ ||
            slot < 0 || slot >= num_slots_) return false;
        const int32_t old_owner = slot_owner_[slot];
        if (old_owner >= 0) exp_meta_[old_owner].slot = -1;
        const int32_t gidx = layer_idx * num_experts_ + expert_id;
        if (exp_meta_[gidx].slot >= 0) slot_owner_[exp_meta_[gidx].slot] = -1;
        hipStream_t st = stream ? stream : promote_stream_;
        upload_expert_to_slot(layer_idx, expert_id, slot, st);
        (void)hipStreamSynchronize(st);
        slot_owner_[slot] = gidx;
        exp_meta_[gidx].slot = slot;
        return true;
    }

    void evict_all_slots() noexcept {
        std::fill(slot_owner_.begin(), slot_owner_.end(), -1);
        for (auto& m : exp_meta_) m.slot = -1;
    }

    // Accessors & stats
    int32_t num_layers()  const noexcept { return num_layers_; }
    int32_t num_experts() const noexcept { return num_experts_; }
    int32_t num_slots()   const noexcept { return num_slots_; }
    int32_t total_logical_experts() const noexcept { return num_layers_ * num_experts_; }
    bool    is_soa64()    const noexcept { return use_soa64_; }
    int32_t pool_workers() const noexcept { return cpu_pool_.num_workers(); }
    uint64_t total_hits() const noexcept { return total_hits_; }
    uint64_t total_lookups() const noexcept { return total_lookups_; }
    uint64_t total_promotions() const noexcept { return total_promotions_; }
    double   hit_rate() const noexcept { return total_lookups_ ? (double)total_hits_ / (double)total_lookups_ : 0.0; }
    void     reset_stats() noexcept { total_hits_ = 0; total_lookups_ = 0; total_promotions_ = 0; }
    int32_t  expert_slot(int32_t layer_idx, int32_t expert_id) const noexcept {
        return exp_meta_[(size_t)layer_idx * num_experts_ + expert_id].slot;
    }
    const uint8_t* host_expert_ptr(int32_t layer_idx, int32_t expert_id) const noexcept {
        return layer_host_bases_[layer_idx] + (size_t)expert_id * kExpertBytes;
    }
    uint8_t* d_vram_pool() const noexcept { return d_vram_pool_; }

    void destroy() noexcept {
        cpu_pool_.shutdown();
        if (promote_stream_)   { (void)hipStreamDestroy(promote_stream_); promote_stream_ = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (copy_done_[b])        { (void)hipEventDestroy(copy_done_[b]);    copy_done_[b] = nullptr; }
            if (d_staging_[b])        { (void)hipFree(d_staging_[b]);            d_staging_[b] = nullptr; }
            if (h_staging_pinned_[b]) { (void)hipHostFree(h_staging_pinned_[b]); h_staging_pinned_[b] = nullptr; }
        }
        if (d_vram_pool_)      { (void)hipFree(d_vram_pool_);             d_vram_pool_ = nullptr; }
        if (d_tiles_)          { (void)hipFree(d_tiles_);                 d_tiles_ = nullptr; }
        if (h_tiles_pinned_)   { (void)hipHostFree(h_tiles_pinned_);      h_tiles_pinned_ = nullptr; }
        if (d_h_mid_q8_)       { (void)hipFree(d_h_mid_q8_);              d_h_mid_q8_ = nullptr; }
        if (d_miss_out_)       { (void)hipFree(d_miss_out_);              d_miss_out_ = nullptr; }
        if (d_miss_pair_idx_)  { (void)hipFree(d_miss_pair_idx_);         d_miss_pair_idx_ = nullptr; }
        if (h_miss_out_pinned_){ (void)hipHostFree(h_miss_out_pinned_);   h_miss_out_pinned_ = nullptr; }
        if (h_miss_idx_pinned_){ (void)hipHostFree(h_miss_idx_pinned_);   h_miss_idx_pinned_ = nullptr; }
        unmap_file(trunk_fd_, trunk_map_, trunk_map_bytes_);
        unmap_file(mtp_fd_, mtp_map_, mtp_map_bytes_);
        layer_host_bases_.clear();
        exp_meta_.clear();
        slot_owner_.clear();
        num_layers_ = 0; num_experts_ = 0; num_slots_ = 0;
        cap_tiles_ = 0; cap_mid_tok_ = 0; cap_miss_ = 0;
    }

private:
    struct ExpertMeta {
        int32_t  slot      = -1;
        float    ema       = 0.0f;
        uint64_t last_step = 0;
    };

    static bool mmap_file(const std::string& path, int& fd, const uint8_t*& ptr, size_t& bytes, bool do_mlock) {
#if defined(__linux__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); fd = -1; return false; }
        bytes = (size_t)st.st_size;
        void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; bytes = 0; return false; }
#ifdef MADV_HUGEPAGE
        (void)::madvise(p, bytes, MADV_HUGEPAGE);
#endif
        if (do_mlock) {
            struct rlimit rl{};
            if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                (void)::setrlimit(RLIMIT_MEMLOCK, &rl);
            }
#if defined(SYS_mlock2) && defined(MLOCK_ONFAULT)
            (void)::syscall(SYS_mlock2, p, bytes, MLOCK_ONFAULT);
#else
            (void)::mlock(p, bytes);
#endif
        }
        ptr = reinterpret_cast<const uint8_t*>(p);
        return true;
#else
        (void)path; (void)fd; (void)ptr; (void)bytes; (void)do_mlock;
        return false;
#endif
    }

    static void unmap_file(int& fd, const uint8_t*& ptr, size_t& bytes) noexcept {
#if defined(__linux__)
        if (ptr && bytes > 0) (void)::munmap(const_cast<uint8_t*>(ptr), bytes);
        if (fd >= 0) (void)::close(fd);
#endif
        ptr = nullptr; bytes = 0; fd = -1;
    }

    hipError_t init_runtime_resources() {
        const int32_t total_exp = num_layers_ * num_experts_;
        exp_meta_.assign((size_t)total_exp, ExpertMeta{});
        exp_buckets_.assign((size_t)num_experts_, {});
        active_experts_.reserve((size_t)num_experts_);
        promote_candidates_.reserve(64);

        size_t budget = 0;
        if (!cfg_.force_cpu_only) {
            if (cfg_.vram_budget_bytes == 0) {
                size_t free_b = 0, tot_b = 0;
                if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess && free_b > cfg_.vram_reserve_bytes) {
                    budget = free_b - cfg_.vram_reserve_bytes;
                }
            } else {
                budget = cfg_.vram_budget_bytes;
            }
        }
        const int32_t max_slots = (int32_t)(budget / kExpertBytes);
        num_slots_ = std::min(total_exp, std::max(0, max_slots));
        slot_owner_.assign((size_t)num_slots_, -1);

        hipError_t err = hipStreamCreate(&promote_stream_);
        if (err != hipSuccess) { destroy(); return err; }

        if (num_slots_ > 0) {
            if ((err = hipMalloc((void**)&d_vram_pool_, (size_t)num_slots_ * kExpertBytes)) != hipSuccess) { destroy(); return err; }
            for (int b = 0; b < 2; ++b) {
                if ((err = hipMalloc((void**)&d_staging_[b], kExpertBytes)) != hipSuccess) { destroy(); return err; }
                if ((err = hipHostMalloc((void**)&h_staging_pinned_[b], kExpertBytes, hipHostMallocDefault)) != hipSuccess) { destroy(); return err; }
                if ((err = hipEventCreateWithFlags(&copy_done_[b], hipEventDisableTiming)) != hipSuccess) { destroy(); return err; }
                // Mark events initially signaled so first upload does not block
                (void)hipEventRecord(copy_done_[b], promote_stream_);
            }
            staging_idx_ = 0;
        }

        ensure_gpu_tile_buffers(std::max(64, cfg_.max_tokens * kTopK), cfg_.max_tokens);
        ensure_miss_buffers(std::max(64, cfg_.max_tokens * kTopK));

        cpu_pool_.init(cfg_.pool_workers);

        // Pre-populate VRAM slots (profile-guided if available, else balanced across layers)
        if (num_slots_ > 0) {
            const bool loaded_prof = !cfg_.profile_path.empty() && load_profile(cfg_.profile_path);
            std::vector<int32_t> order((size_t)total_exp);
            for (int32_t i = 0; i < total_exp; ++i) order[i] = i;
            if (loaded_prof) {
                std::stable_sort(order.begin(), order.end(),
                                 [&](int32_t a, int32_t b) { return exp_meta_[a].ema > exp_meta_[b].ema; });
            } else {
                // Prioritize MTP initial slots if present, then round-robin across all layers
                std::vector<int32_t> rr;
                rr.reserve((size_t)total_exp);
                if (cfg_.mtp_layer_idx >= 0 && cfg_.mtp_layer_idx < num_layers_) {
                    const int32_t n_mtp = std::min(cfg_.mtp_initial_slots, num_experts_);
                    for (int32_t e = 0; e < n_mtp; ++e) rr.push_back(cfg_.mtp_layer_idx * num_experts_ + e);
                }
                for (int32_t e = 0; e < num_experts_; ++e) {
                    for (int32_t l = 0; l < num_layers_; ++l) {
                        if (l == cfg_.mtp_layer_idx && e < cfg_.mtp_initial_slots) continue;
                        rr.push_back(l * num_experts_ + e);
                    }
                }
                order.swap(rr);
            }

            for (int32_t sl = 0; sl < num_slots_; ++sl) {
                const int32_t gidx = order[sl];
                const int32_t l = gidx / num_experts_;
                const int32_t e = gidx % num_experts_;
                upload_expert_to_slot(l, e, sl, promote_stream_);
                slot_owner_[sl] = gidx;
                exp_meta_[gidx].slot = sl;
            }
            (void)hipStreamSynchronize(promote_stream_);
        }
        return hipSuccess;
    }

    void upload_expert_to_slot(int32_t layer_idx, int32_t expert_id, int32_t slot, hipStream_t stream) {
        const uint8_t* src = host_expert_ptr(layer_idx, expert_id);
        uint8_t* dst_slot  = d_vram_pool_ + (size_t)slot * kExpertBytes;
        const int b = staging_idx_ & 1;
        staging_idx_ ^= 1;
        // Wait until previous DMA/repack on this staging buffer finishes before overwriting it!
        (void)hipEventSynchronize(copy_done_[b]);
        std::memcpy(h_staging_pinned_[b], src, kExpertBytes);
        if (use_soa64_) {
            (void)hipMemcpyAsync(d_staging_[b], h_staging_pinned_[b], kExpertBytes, hipMemcpyHostToDevice, stream);
            launch_repack_expert_soa64(d_staging_[b], dst_slot, stream);
        } else {
            (void)hipMemcpyAsync(dst_slot, h_staging_pinned_[b], kExpertBytes, hipMemcpyHostToDevice, stream);
        }
        (void)hipEventRecord(copy_done_[b], stream);
    }

    void ensure_gpu_tile_buffers(int32_t n_tiles, int32_t n_tok) {
        if (n_tiles > cap_tiles_) {
            if (d_tiles_)        (void)hipFree(d_tiles_);
            if (h_tiles_pinned_) (void)hipHostFree(h_tiles_pinned_);
            cap_tiles_ = std::max(n_tiles, cap_tiles_ * 2);
            (void)hipMalloc((void**)&d_tiles_, (size_t)cap_tiles_ * sizeof(NcMoeTile));
            (void)hipHostMalloc((void**)&h_tiles_pinned_, (size_t)cap_tiles_ * 4u * sizeof(NcMoeTile), hipHostMallocDefault);
        }
        if (n_tok > cap_mid_tok_) {
            if (d_h_mid_q8_) (void)hipFree(d_h_mid_q8_);
            cap_mid_tok_ = std::max(n_tok, cap_mid_tok_ * 2);
            (void)hipMalloc((void**)&d_h_mid_q8_, (size_t)cap_mid_tok_ * kTopK * kHiddenBlocks * sizeof(NcQ8_0Gpu));
        }
    }

    void ensure_miss_buffers(int32_t n_miss) {
        if (n_miss <= cap_miss_) return;
        if (d_miss_out_)        (void)hipFree(d_miss_out_);
        if (d_miss_pair_idx_)   (void)hipFree(d_miss_pair_idx_);
        if (h_miss_out_pinned_) (void)hipHostFree(h_miss_out_pinned_);
        if (h_miss_idx_pinned_) (void)hipHostFree(h_miss_idx_pinned_);
        cap_miss_ = std::max(n_miss, cap_miss_ * 2);
        (void)hipMalloc((void**)&d_miss_out_, (size_t)cap_miss_ * kLatentDim * sizeof(float));
        (void)hipMalloc((void**)&d_miss_pair_idx_, (size_t)cap_miss_ * sizeof(int32_t));
        (void)hipHostMalloc((void**)&h_miss_out_pinned_, (size_t)cap_miss_ * kLatentDim * sizeof(float), hipHostMallocDefault);
        (void)hipHostMalloc((void**)&h_miss_idx_pinned_, (size_t)cap_miss_ * sizeof(int32_t), hipHostMallocDefault);
    }

    void decay_all_ema() noexcept {
        const float dec = cfg_.ema_decay;
        for (auto& m : exp_meta_) m.ema *= dec;
    }

    NcExpertCacheConfig cfg_{};
    bool    use_soa64_   = true;
    int32_t num_layers_  = 0;
    int32_t num_experts_ = 0;
    int32_t num_slots_   = 0;

    int trunk_fd_ = -1;
    const uint8_t* trunk_map_ = nullptr;
    size_t trunk_map_bytes_ = 0;

    int mtp_fd_ = -1;
    const uint8_t* mtp_map_ = nullptr;
    size_t mtp_map_bytes_ = 0;

    std::vector<const uint8_t*> layer_host_bases_;
    std::vector<ExpertMeta> exp_meta_;
    std::vector<int32_t> slot_owner_;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> exp_buckets_;
    std::vector<int32_t> active_experts_;
    std::vector<int32_t> promote_candidates_;

    uint8_t*   d_vram_pool_          = nullptr;
    uint8_t*   d_staging_[2]         = {nullptr, nullptr};
    uint8_t*   h_staging_pinned_[2]  = {nullptr, nullptr};
    hipEvent_t copy_done_[2]         = {nullptr, nullptr};
    int        staging_idx_          = 0;
    hipStream_t promote_stream_      = nullptr;

    NcMoeTile* d_tiles_          = nullptr;
    NcMoeTile* h_tiles_pinned_   = nullptr;
    int32_t    cap_tiles_        = 0;
    int32_t    tile_ring_idx_    = 0;
    NcQ8_0Gpu* d_h_mid_q8_       = nullptr;
    int32_t    cap_mid_tok_      = 0;

    float*     d_miss_out_        = nullptr;
    int32_t*   d_miss_pair_idx_   = nullptr;
    float*     h_miss_out_pinned_ = nullptr;
    int32_t*   h_miss_idx_pinned_ = nullptr;
    int32_t    cap_miss_          = 0;

    std::vector<NcMoeTile>    h_tiles_buf_;
    std::vector<CpuMissGroup> cpu_groups_;
    std::vector<int32_t>      h_miss_pair_idx_;
    NcCpuExpertPool           cpu_pool_;

    uint64_t step_counter_     = 0;
    uint64_t promote_probe_    = 0;
    uint64_t total_hits_       = 0;
    uint64_t total_lookups_    = 0;
    uint64_t total_promotions_ = 0;
};

} // namespace nc_moe
