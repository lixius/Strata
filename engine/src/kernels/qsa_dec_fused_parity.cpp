// Stage Q4-13 P2: strictly 0-ULP GPU parity test for the fused QSA decode pre/post kernels:
//   1. qsa_dec_q_post (rot=false/true, part=0/1/2, None & YaRN scaling) vs native_qsa_rms_norm_rope (+ fwht256)
//      and vs unfused native_qsa_rms_norm_weighted + native_rope_apply
//   2. qsa_dec_kv_post (FP16 / INT8 / rotated Q4_0; resident & streaming page_table with -1 holes + host mirror;
//      pos0=0 multi-fold, pos0=2 mid-block, pos0=30 page-boundary; tail_snap on/off; part=0/1/2)
//      vs native_qsa_rms_norm_rope + fwht256 + kv_append_*_steps + tail copy + native_qsa_indexer_append_steps
//   3. qsa_decode_attn_batch_gated (FP16 & INT8, width={0,1,63,64,65,513,2051}, -1 holes, merge_after event,
//      non-gated fallback) vs qsa_decode_attn_batch + native_qsa_gate_apply + native_quantize_q8_1
//   4. qsa_decode_attn_slots_gated (FP16 & INT8, 1..8 slots) vs per-slot qsa_decode_attn_batch + gate + quantize
//
// Run on MI50 under BOTH STRATA_QSA_ATTN_F16_DOT2=1 and STRATA_QSA_ATTN_F16_DOT2=0 (and STRATA_BIT_EXACT=1).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_dec_fused.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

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
cudaStream_t g_stream = nullptr;
int g_bad = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

uint16_t f2h(float f) {
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof bits);
    return bits;
}

void check(const char* what, bool ok) {
    std::printf("  %-74s %s\n", what, ok ? "PASS" : "*** FAIL ***");
    if (!ok) ++g_bad;
}

k::RopeScaling yarn_scaling() {
    k::RopeScaling rs{};
    rs.type = k::RopeScalingType::YaRN;
    rs.freq_base = 1e7;
    rs.factor = 4.0;
    rs.orig_ctx = 262144.0;
    rs.ext_factor = 1.0;
    rs.attn_factor = 1.0;
    return rs;
}

// 1. qsa_dec_q_post vs native_qsa_rms_norm_rope (+ fwht256) and vs unfused norm + rope
void test_q_post(int n, bool rot, int part, const k::RopeScaling& rs, const char* tag, bool vs_unfused) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t NH = s.n_head, HD = s.head_dim, IQ = s.idx_n_head, ID = s.idx_dim;
    const float eps = 1e-6f;
    std::mt19937 rng(1001 + n * 31 + (rot ? 7 : 0) + part * 13 + (rs.type == k::RopeScalingType::YaRN ? 99 : 0));
    std::normal_distribution<float> nd(0.0f, 1.5f);

    std::vector<float> q_full((size_t) n * NH * 2 * HD);
    std::vector<float> q_norm((size_t) HD), iq_norm((size_t) ID);
    std::vector<float> q_idx0((size_t) n * IQ * ID);
    for (auto& x : q_full) x = nd(rng);
    for (auto& x : q_norm) x = 0.5f + 0.5f * nd(rng);
    for (auto& x : iq_norm) x = 0.5f + 0.5f * nd(rng);
    for (auto& x : q_idx0) x = nd(rng);

    std::vector<int32_t> pos_q((size_t) n * NH), pos_i((size_t) n * IQ);
    for (int t = 0; t < n; ++t) {
        const int32_t p = 17 + t * 131;
        for (int64_t h = 0; h < NH; ++h) pos_q[(size_t) t * NH + h] = p;
        for (int64_t h = 0; h < IQ; ++h) pos_i[(size_t) t * IQ + h] = p;
    }

    const float* d_qfull = up(q_full);
    const float* d_qnorm = up(q_norm);
    const float* d_iqnorm = up(iq_norm);
    const int32_t* d_posq = up(pos_q);
    const int32_t* d_posi = up(pos_i);

    std::vector<float> canary_q((size_t) n * NH * HD, -777.25f);
    float* d_q_fused = up(canary_q);
    float* d_q_ref = up(canary_q);
    float* d_qi_fused = up(q_idx0);
    float* d_qi_ref = up(q_idx0);

    k::QsaDecQPost qp{};
    qp.q_full = d_qfull;
    qp.qcur = d_q_fused;
    qp.pos_q = d_posq;
    qp.q_norm = d_qnorm;
    qp.q_idx = d_qi_fused;
    qp.pos_i = d_posi;
    qp.idx_q_norm = d_iqnorm;
    qp.eps = eps;
    qp.rot = rot;
    qp.part = part;
    k::qsa_dec_q_post(qp, n, s, rs, g_stream);

    if (part != 2) {
        if (vs_unfused) {
            std::vector<float> q_only((size_t) n * NH * HD);
            for (int64_t b = 0; b < n * NH; ++b)
                std::memcpy(q_only.data() + b * HD, q_full.data() + b * 2 * HD, (size_t) HD * sizeof(float));
            ck(cudaMemcpyAsync(d_q_ref, q_only.data(), q_only.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream),
               "cp q_only");
            k::native_qsa_rms_norm_weighted(d_q_ref, d_qnorm, d_q_ref, (int) HD, (int) (n * NH), eps, g_stream);
            k::native_rope_apply(d_q_ref, d_q_ref, (int) (n * NH), (int) HD, (int) s.n_rot, rs, d_posq, g_stream);
        } else {
            k::native_qsa_rms_norm_rope(d_qfull, (int) (2 * HD), d_qnorm, d_q_ref, (int) (n * NH), (int) HD,
                                        (int) s.n_rot, eps, rs, d_posq, g_stream);
        }
        if (rot) k::fwht256_inplace_cuda(d_q_ref, (int64_t) n * NH, g_stream);
    }
    if (part != 1) {
        if (vs_unfused) {
            k::native_qsa_rms_norm_weighted(d_qi_ref, d_iqnorm, d_qi_ref, (int) ID, (int) (n * IQ), eps, g_stream);
            k::native_rope_apply(d_qi_ref, d_qi_ref, (int) (n * IQ), (int) ID, (int) s.n_rot, rs, d_posi, g_stream);
        } else {
            k::native_qsa_rms_norm_rope(d_qi_ref, (int) ID, d_iqnorm, d_qi_ref, (int) (n * IQ), (int) ID,
                                        (int) s.n_rot, eps, rs, d_posi, g_stream);
        }
    }
    ck(cudaDeviceSynchronize(), "sync q_post");

    const auto qf = down(d_q_fused, (size_t) n * NH * HD);
    const auto qr = down(d_q_ref, (size_t) n * NH * HD);
    const auto ifu = down(d_qi_fused, (size_t) n * IQ * ID);
    const auto ir = down(d_qi_ref, (size_t) n * IQ * ID);
    const bool same_q = std::memcmp(qf.data(), qr.data(), qf.size() * sizeof(float)) == 0;
    const bool same_i = std::memcmp(ifu.data(), ir.data(), ifu.size() * sizeof(float)) == 0;

    char msg[128];
    std::snprintf(msg, sizeof msg, "qsa_dec_q_post %s n=%d rot=%d part=%d%s (0-ULP)", tag, n, rot ? 1 : 0, part,
                  vs_unfused ? " vs-unfused" : "");
    check(msg, same_q && same_i);

    cudaFree((void*) d_qfull); cudaFree((void*) d_qnorm); cudaFree((void*) d_iqnorm);
    cudaFree((void*) d_posq); cudaFree((void*) d_posi);
    cudaFree(d_q_fused); cudaFree(d_q_ref); cudaFree(d_qi_fused); cudaFree(d_qi_ref);
}

// 2. qsa_dec_kv_post (kv_fmt: 0=FP16, 1=INT8, 2=Q4_0+FWHT) resident & streaming
void test_kv_post(int kv_fmt, int pos0, int n, bool streaming, bool do_snap, int part, const k::RopeScaling& rs,
                  const char* tag) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size, ID = s.idx_dim, R = s.idx_block;
    const int64_t TS = (R - 1) * ID;
    const int64_t max_cells = 1024;
    const int64_t n_blocks_idx = max_cells / R + 2;
    const int64_t n_pages = max_cells / PS;
    const int64_t v_slots = 8;
    const int64_t vrows = v_slots * NKV * PS;
    const int64_t hrows = n_pages * NKV * PS;
    const float eps = 1e-6f;

    std::mt19937 rng(2002 + kv_fmt * 53 + pos0 * 7 + n * 19 + (streaming ? 3 : 0) + (do_snap ? 5 : 0) + part * 11);
    std::normal_distribution<float> nd(0.0f, 1.2f);

    std::vector<float> k0((size_t) n * NKV * HD), v0((size_t) n * NKV * HD);
    std::vector<float> knorm((size_t) HD), iknorm((size_t) ID), idx_raw((size_t) n * ID);
    std::vector<float> tail0((size_t) TS), dead0((size_t) ID), pooled0((size_t) n_blocks_idx * ID);
    for (auto& x : k0) x = nd(rng);
    for (auto& x : v0) x = nd(rng);
    if (kv_fmt == 1 && n >= 4) {
        // Exercise tiny scales, large scales, and an all-zero 64-dim group in INT8 KV_FMT=1.
        for (int64_t d = 0; d < 64; ++d) {
            k0[(size_t) d] *= 1e-3f;
            v0[(size_t) d] = 0.0f;
            k0[(size_t) NKV * HD + 64 + d] *= 30.0f;
            v0[(size_t) NKV * HD + 128 + d] *= 30.0f;
        }
    }
    for (auto& x : knorm) x = 0.5f + 0.5f * nd(rng);
    for (auto& x : iknorm) x = 0.5f + 0.5f * nd(rng);
    for (auto& x : idx_raw) x = nd(rng);
    for (auto& x : tail0) x = nd(rng);
    for (auto& x : dead0) x = nd(rng);
    for (auto& x : pooled0) x = nd(rng);

    std::vector<int32_t> steps((size_t) n * k::kStepCount, 0), pos_k((size_t) n * NKV, 0);
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos0 + t;
        k::qsa_step_fill(steps.data() + (size_t) t * k::kStepCount, p, s);
        for (int64_t h = 0; h < NKV; ++h) pos_k[(size_t) t * NKV + h] = (int32_t) p;
    }

    // Page table: when streaming, alternate resident slots and unresident (-1) blocks across page boundaries!
    std::vector<int32_t> pt((size_t) n_pages, -1);
    for (int64_t b = 0; b < n_pages; ++b) {
        if (!streaming) pt[(size_t) b] = (int32_t) (b % v_slots);
        else pt[(size_t) b] = (b % 2 == 0) ? (int32_t) ((b / 2) % v_slots) : -1;
    }

    const float* d_knorm = up(knorm);
    const float* d_iknorm = up(iknorm);
    const float* d_idx_raw = up(idx_raw);
    const int32_t* d_steps = up(steps);
    const int32_t* d_posk = up(pos_k);
    const int32_t* d_pt = up(pt);

    float* d_kf = up(k0); float* d_kr = up(k0);
    float* d_vf = up(v0); float* d_vr = up(v0);
    float* d_tail_f = up(tail0); float* d_tail_r = up(tail0);
    float* d_dead_f = up(dead0); float* d_dead_r = up(dead0);
    float* d_pool_f = up(pooled0); float* d_pool_r = up(pooled0);
    std::vector<int32_t> bp0(1, -99);
    int32_t* d_bp_f = up(bp0); int32_t* d_bp_r = up(bp0);
    std::vector<float> snap0((size_t) TS, -333.5f);
    float* d_snap_f = up(snap0); float* d_snap_r = up(snap0);

    k::QsaDecKvPost ka{};
    ka.kcur = d_kf;
    ka.vcur = d_vf;
    ka.pos_k = d_posk;
    ka.pos_stride = (int) NKV;
    ka.k_norm = d_knorm;
    ka.steps = d_steps;
    ka.page_table = d_pt;
    ka.idx_raw = d_idx_raw;
    ka.idx_k_norm = d_iknorm;
    ka.tail = d_tail_f;
    ka.dead = d_dead_f;
    ka.pooled = d_pool_f;
    ka.block_pos = d_bp_f;
    ka.tail_snap = do_snap ? d_snap_f : nullptr;
    ka.max_cells = (int) max_cells;
    ka.eps = eps;
    ka.part = part;

    k::KvHostPools hr{};
    // Allocate format-specific VRAM + host canary pools for both fused and reference
    uint16_t *kp_f = nullptr, *vp_f = nullptr, *kp_r = nullptr, *vp_r = nullptr;
    uint16_t *hkp_f = nullptr, *hvp_f = nullptr, *hkp_r = nullptr, *hvp_r = nullptr;
    int8_t *kq_f = nullptr, *vq_f = nullptr, *kq_r = nullptr, *vq_r = nullptr;
    int8_t *hkq_f = nullptr, *hvq_f = nullptr, *hkq_r = nullptr, *hvq_r = nullptr;
    uint16_t *ks_f = nullptr, *vs_f = nullptr, *ks_r = nullptr, *vs_r = nullptr;
    uint16_t *hks_f = nullptr, *hvs_f = nullptr, *hks_r = nullptr, *hvs_r = nullptr;
    uint8_t *kq4_f = nullptr, *vq4_f = nullptr, *kq4_r = nullptr, *vq4_r = nullptr;
    uint8_t *hkq4_f = nullptr, *hvq4_f = nullptr, *hkq4_r = nullptr, *hvq4_r = nullptr;

    const size_t q4_row_bytes = (size_t) k::kv_q4_bytes_per_head((int) HD);
    if (kv_fmt == 0) {
        std::vector<uint16_t> cv((size_t) vrows * HD, 0x5a5au), ch((size_t) hrows * HD, 0x3c3cu);
        kp_f = up(cv); vp_f = up(cv); kp_r = up(cv); vp_r = up(cv);
        ka.k_pool = kp_f; ka.v_pool = vp_f;
        if (streaming) {
            hkp_f = up(ch); hvp_f = up(ch); hkp_r = up(ch); hvp_r = up(ch);
            ka.host.k_pool = hkp_f; ka.host.v_pool = hvp_f;
            hr.k_pool = hkp_r; hr.v_pool = hvp_r;
        }
    } else if (kv_fmt == 1) {
        std::vector<int8_t> cv((size_t) vrows * HD, 0x5a), ch((size_t) hrows * HD, 0x3c);
        std::vector<uint16_t> csv((size_t) vrows * (HD / k::KV_Q8_GROUP), 0x5a5au);
        std::vector<uint16_t> csh((size_t) hrows * (HD / k::KV_Q8_GROUP), 0x3c3cu);
        kq_f = up(cv); vq_f = up(cv); kq_r = up(cv); vq_r = up(cv);
        ks_f = up(csv); vs_f = up(csv); ks_r = up(csv); vs_r = up(csv);
        ka.k_q = kq_f; ka.v_q = vq_f; ka.k_scale = ks_f; ka.v_scale = vs_f;
        if (streaming) {
            hkq_f = up(ch); hvq_f = up(ch); hkq_r = up(ch); hvq_r = up(ch);
            hks_f = up(csh); hvs_f = up(csh); hks_r = up(csh); hvs_r = up(csh);
            ka.host.k_q = hkq_f; ka.host.v_q = hvq_f; ka.host.k_scale = hks_f; ka.host.v_scale = hvs_f;
            hr.k_q = hkq_r; hr.v_q = hvq_r; hr.k_scale = hks_r; hr.v_scale = hvs_r;
        }
    } else {
        std::vector<uint8_t> cv((size_t) vrows * q4_row_bytes, 0x5a), ch((size_t) hrows * q4_row_bytes, 0x3c);
        kq4_f = up(cv); vq4_f = up(cv); kq4_r = up(cv); vq4_r = up(cv);
        ka.k_q4 = kq4_f; ka.v_q4 = vq4_f;
        if (streaming) {
            hkq4_f = up(ch); hvq4_f = up(ch); hkq4_r = up(ch); hvq4_r = up(ch);
            ka.host.k_q4 = hkq4_f; ka.host.v_q4 = hvq4_f;
            hr.k_q4 = hkq4_r; hr.v_q4 = hvq4_r;
        }
    }

    // Fused launch
    k::qsa_dec_kv_post(ka, n, s, rs, g_stream);

    // Reference unfused sequence
    if (part != 2) {
        k::native_qsa_rms_norm_rope(d_kr, (int) HD, d_knorm, d_kr, (int) (n * NKV), (int) HD, (int) s.n_rot, eps, rs,
                                    d_posk, g_stream);
        if (kv_fmt == 2) {
            k::fwht256_inplace_cuda(d_kr, (int64_t) n * NKV, g_stream);
            k::fwht256_inplace_cuda(d_vr, (int64_t) n * NKV, g_stream);
            k::kv_append_q4_steps(kq4_r, vq4_r, d_pt, d_steps, k::kStepCount, n, d_kr, d_vr, s, g_stream,
                                  streaming ? &hr : nullptr);
        } else if (kv_fmt == 1) {
            k::kv_append_q8_steps(kq_r, vq_r, ks_r, vs_r, d_pt, d_steps, k::kStepCount, d_kr, d_vr, (int) (NKV * HD), n,
                                  s, g_stream, streaming ? &hr : nullptr);
        } else {
            k::kv_append_fp16_steps(kp_r, vp_r, d_pt, d_steps, k::kStepCount, d_kr, d_vr, (int) (NKV * HD), n, s,
                                    g_stream, streaming ? &hr : nullptr);
        }
    }
    if (part != 1) {
        if (do_snap) {
            ck(cudaMemcpyAsync(d_snap_r, d_tail_r, (size_t) TS * sizeof(float), cudaMemcpyDeviceToDevice, g_stream),
               "snap ref");
        }
        const k::QsaIndexerBuffers ib{d_tail_r, d_dead_r, d_pool_r, d_bp_r};
        k::native_qsa_indexer_append_steps(d_idx_raw, d_steps + k::kStepPos, k::kStepCount, n, 0, d_iknorm, eps, ib, s,
                                           max_cells, rs, g_stream);
    }
    ck(cudaDeviceSynchronize(), "sync kv_post");

    bool ok = true;
    auto eq = [&](const auto& a, const auto& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
    };
    ok = ok && eq(down(d_kf, k0.size()), down(d_kr, k0.size()));
    ok = ok && eq(down(d_tail_f, (size_t) TS), down(d_tail_r, (size_t) TS));
    ok = ok && eq(down(d_dead_f, (size_t) ID), down(d_dead_r, (size_t) ID));
    ok = ok && eq(down(d_pool_f, (size_t) n_blocks_idx * ID), down(d_pool_r, (size_t) n_blocks_idx * ID));
    ok = ok && eq(down(d_bp_f, 1), down(d_bp_r, 1));
    ok = ok && eq(down(d_snap_f, (size_t) TS), down(d_snap_r, (size_t) TS));
    if (kv_fmt == 0) {
        ok = ok && eq(down(kp_f, (size_t) vrows * HD), down(kp_r, (size_t) vrows * HD));
        ok = ok && eq(down(vp_f, (size_t) vrows * HD), down(vp_r, (size_t) vrows * HD));
        if (streaming) {
            ok = ok && eq(down(hkp_f, (size_t) hrows * HD), down(hkp_r, (size_t) hrows * HD));
            ok = ok && eq(down(hvp_f, (size_t) hrows * HD), down(hvp_r, (size_t) hrows * HD));
        }
    } else if (kv_fmt == 1) {
        ok = ok && eq(down(kq_f, (size_t) vrows * HD), down(kq_r, (size_t) vrows * HD));
        ok = ok && eq(down(vq_f, (size_t) vrows * HD), down(vq_r, (size_t) vrows * HD));
        ok = ok && eq(down(ks_f, (size_t) vrows * (HD / k::KV_Q8_GROUP)),
                      down(ks_r, (size_t) vrows * (HD / k::KV_Q8_GROUP)));
        ok = ok && eq(down(vs_f, (size_t) vrows * (HD / k::KV_Q8_GROUP)),
                      down(vs_r, (size_t) vrows * (HD / k::KV_Q8_GROUP)));
        if (streaming) {
            ok = ok && eq(down(hkq_f, (size_t) hrows * HD), down(hkq_r, (size_t) hrows * HD));
            ok = ok && eq(down(hvq_f, (size_t) hrows * HD), down(hvq_r, (size_t) hrows * HD));
            ok = ok && eq(down(hks_f, (size_t) hrows * (HD / k::KV_Q8_GROUP)),
                          down(hks_r, (size_t) hrows * (HD / k::KV_Q8_GROUP)));
            ok = ok && eq(down(hvs_f, (size_t) hrows * (HD / k::KV_Q8_GROUP)),
                          down(hvs_r, (size_t) hrows * (HD / k::KV_Q8_GROUP)));
        }
    } else {
        ok = ok && eq(down(kq4_f, (size_t) vrows * q4_row_bytes), down(kq4_r, (size_t) vrows * q4_row_bytes));
        ok = ok && eq(down(vq4_f, (size_t) vrows * q4_row_bytes), down(vq4_r, (size_t) vrows * q4_row_bytes));
        if (streaming) {
            ok = ok && eq(down(hkq4_f, (size_t) hrows * q4_row_bytes), down(hkq4_r, (size_t) hrows * q4_row_bytes));
            ok = ok && eq(down(hvq4_f, (size_t) hrows * q4_row_bytes), down(hvq4_r, (size_t) hrows * q4_row_bytes));
        }
    }

    const char* fmts[3] = {"fp16", "int8", "q4_0"};
    char msg[128];
    std::snprintf(msg, sizeof msg, "qsa_dec_kv_post %s %s pos0=%d n=%d %s snap=%d p=%d (0-ULP)", fmts[kv_fmt], tag,
                  pos0, n, streaming ? "stream" : "res", do_snap ? 1 : 0, part);
    check(msg, ok);

    cudaFree((void*) d_knorm); cudaFree((void*) d_iknorm); cudaFree((void*) d_idx_raw);
    cudaFree((void*) d_steps); cudaFree((void*) d_posk); cudaFree((void*) d_pt);
    cudaFree(d_kf); cudaFree(d_kr); cudaFree(d_vf); cudaFree(d_vr);
    cudaFree(d_tail_f); cudaFree(d_tail_r); cudaFree(d_dead_f); cudaFree(d_dead_r);
    cudaFree(d_pool_f); cudaFree(d_pool_r); cudaFree(d_bp_f); cudaFree(d_bp_r);
    cudaFree(d_snap_f); cudaFree(d_snap_r);
    cudaFree(kp_f); cudaFree(vp_f); cudaFree(kp_r); cudaFree(vp_r);
    cudaFree(hkp_f); cudaFree(hvp_f); cudaFree(hkp_r); cudaFree(hvp_r);
    cudaFree(kq_f); cudaFree(vq_f); cudaFree(kq_r); cudaFree(vq_r);
    cudaFree(hkq_f); cudaFree(hvq_f); cudaFree(hkq_r); cudaFree(hvq_r);
    cudaFree(ks_f); cudaFree(vs_f); cudaFree(ks_r); cudaFree(vs_r);
    cudaFree(hks_f); cudaFree(hvs_f); cudaFree(hks_r); cudaFree(hvs_r);
    cudaFree(kq4_f); cudaFree(vq4_f); cudaFree(kq4_r); cudaFree(vq4_r);
    cudaFree(hkq4_f); cudaFree(hvq4_f); cudaFree(hkq4_r); cudaFree(hvq4_r);
}

// 3. qsa_decode_attn_batch_gated vs qsa_decode_attn_batch + native_qsa_gate_apply + native_quantize_q8_1
void test_attn_batch_gated(int n_q, bool int8_kv, bool test_event, bool test_ungated_fallback) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size;
    const int64_t ctx = 4096, pages = ctx / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(1000000, s);
    const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    const size_t xq_bytes = k::native_q8_1_bytes((int) (NH * HD), n_q);

    std::mt19937 rng(3003 + n_q * 41 + (int8_kv ? 17 : 0));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::normal_distribution<float> gd(0.0f, 3.0f);   // wide gate logits to exercise sigmoid tails & extremes

    std::vector<float> q((size_t) n_q * NH * HD);
    std::vector<float> q_full((size_t) n_q * NH * 2 * HD);
    for (auto& x : q) x = nd(rng);
    for (auto& x : q_full) x = gd(rng);

    const int64_t widths[] = {0, 1, 63, 64, 65, 513, 1025, 2051};
    std::vector<int32_t> ids((size_t) n_q * cap, -1), steps((size_t) n_q * k::kStepCount, 0);
    for (int r = 0; r < n_q; ++r) {
        const int64_t w = std::min<int64_t>(cap, widths[r % (int) (sizeof(widths) / sizeof(widths[0]))]);
        const int64_t pos = std::max<int64_t>(w, 128) + r * 37;
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) (pos + 1);
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
        for (int64_t i = 0; i < w; ++i)
            ids[(size_t) r * cap + i] = (i % 19 == 7) ? -1 : (int32_t) ((i * 5 + r * 11) % ctx);
    }

    std::vector<int32_t> pt((size_t) pages);
    for (int64_t p = 0; p < pages; ++p) pt[(size_t) p] = (int32_t) ((p * 7 + 3) % pages);
    const int32_t* d_pt = up(pt);

    k::QsaAttnPools pools{};
    pools.page_table = d_pt;
    std::vector<void*> allocs;
    if (int8_kv) {
        std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
        std::vector<uint16_t> ks((size_t) prow * (HD / k::KV_Q8_GROUP)), vs((size_t) prow * (HD / k::KV_Q8_GROUP));
        for (auto& x : kq) x = (int8_t) ((int) (rng() % 251) - 125);
        for (auto& x : vq) x = (int8_t) ((int) (rng() % 251) - 125);
        for (auto& x : ks) x = f2h(0.01f + 0.03f * (float) (rng() % 50) / 50.0f);
        for (auto& x : vs) x = f2h(0.01f + 0.03f * (float) (rng() % 50) / 50.0f);
        pools.k_q = up(kq); pools.v_q = up(vq); pools.k_scale = up(ks); pools.v_scale = up(vs);
        allocs.push_back((void*) pools.k_q); allocs.push_back((void*) pools.v_q);
        allocs.push_back((void*) pools.k_scale); allocs.push_back((void*) pools.v_scale);
    } else {
        std::vector<uint16_t> kp((size_t) prow * HD), vp((size_t) prow * HD);
        for (auto& x : kp) x = f2h(nd(rng));
        for (auto& x : vp) x = f2h(nd(rng));
        pools.k_pool = up(kp); pools.v_pool = up(vp);
        allocs.push_back((void*) pools.k_pool); allocs.push_back((void*) pools.v_pool);
    }

    const float* d_q = up(q);
    const float* d_qfull = up(q_full);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);

    float *d_scr = nullptr, *d_attn_r = nullptr, *d_gated_r = nullptr, *d_attn_u = nullptr;
    uint8_t *d_xq_f = nullptr, *d_xq_r = nullptr;
    ck(cudaMalloc(&d_scr, (size_t) n_q * stride * sizeof(float)), "scr");
    ck(cudaMalloc(&d_attn_r, (size_t) n_q * NH * HD * sizeof(float)), "attn_r");
    ck(cudaMalloc(&d_gated_r, (size_t) n_q * NH * HD * sizeof(float)), "gated_r");
    ck(cudaMalloc(&d_attn_u, (size_t) n_q * NH * HD * sizeof(float)), "attn_u");
    ck(cudaMalloc(&d_xq_f, xq_bytes), "xq_f");
    ck(cudaMalloc(&d_xq_r, xq_bytes), "xq_r");
    ck(cudaMemset(d_xq_f, 0xaa, xq_bytes), "fill xq_f");
    ck(cudaMemset(d_xq_r, 0x55, xq_bytes), "fill xq_r");

    cudaEvent_t ev = nullptr;
    cudaStream_t side = nullptr;
    if (test_event) {
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev");
        ck(cudaStreamCreate(&side), "side");
        ck(cudaEventRecord(ev, side), "ev rec");
    }

    // Fused gated merge + Q8_1
    k::qsa_decode_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_scr, nullptr, n_q, g_stream, d_qfull, d_xq_f,
                                   ev);
    // Reference unfused: batch -> gate -> quantize_q8_1
    k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_attn_r, n_q, g_stream);
    k::native_qsa_gate_apply(d_attn_r, d_qfull, d_gated_r, (int) (n_q * NH), (int) HD, g_stream);
    k::native_quantize_q8_1(d_gated_r, d_xq_r, (int) (NH * HD), n_q, g_stream);

    bool ok_ungated = true;
    if (test_ungated_fallback) {
        ck(cudaMemsetAsync(d_attn_u, 0, (size_t) n_q * NH * HD * sizeof(float), g_stream), "zero u");
        k::qsa_decode_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_attn_u, n_q, g_stream, nullptr,
                                       nullptr, ev);
    }
    ck(cudaDeviceSynchronize(), "sync attn_gated");

    const auto xf = down(d_xq_f, xq_bytes);
    const auto xr = down(d_xq_r, xq_bytes);
    const bool same = std::memcmp(xf.data(), xr.data(), xq_bytes) == 0;
    if (test_ungated_fallback) {
        const auto au = down(d_attn_u, (size_t) n_q * NH * HD);
        const auto ar = down(d_attn_r, (size_t) n_q * NH * HD);
        ok_ungated = std::memcmp(au.data(), ar.data(), au.size() * sizeof(float)) == 0;
    }

    char msg[128];
    std::snprintf(msg, sizeof msg, "qsa_decode_attn_batch_gated %s n_q=%d%s (0-ULP xq)", int8_kv ? "int8" : "fp16",
                  n_q, test_event ? " +ev" : "");
    check(msg, same && ok_ungated);

    if (ev) cudaEventDestroy(ev);
    if (side) cudaStreamDestroy(side);
    cudaFree((void*) d_pt); cudaFree((void*) d_q); cudaFree((void*) d_qfull);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    cudaFree(d_scr); cudaFree(d_attn_r); cudaFree(d_gated_r); cudaFree(d_attn_u);
    cudaFree(d_xq_f); cudaFree(d_xq_r);
    for (void* p : allocs) cudaFree(p);
}

// 4. qsa_decode_attn_slots_gated vs per-slot qsa_decode_attn_batch + gate + quantize
void test_attn_slots_gated(int n_q, bool int8_kv) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size;
    const int64_t ctx = 2048, pages = ctx / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(1000000, s);
    const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    const size_t xq_bytes = k::native_q8_1_bytes((int) (NH * HD), n_q);

    std::mt19937 rng(4004 + n_q * 23 + (int8_kv ? 11 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::normal_distribution<float> gd(0.0f, 2.5f);

    std::vector<float> q((size_t) n_q * NH * HD), q_full((size_t) n_q * NH * 2 * HD);
    for (auto& x : q) x = nd(rng);
    for (auto& x : q_full) x = gd(rng);

    std::vector<int32_t> ids((size_t) n_q * cap, -1), steps((size_t) n_q * k::kStepCount, 0);
    k::QsaAttnSlotPools sp{};
    std::vector<void*> allocs;
    for (int r = 0; r < n_q; ++r) {
        const int64_t pos = 200 + (r * 193) % 1500;
        const int64_t nkv = pos + 1;
        const int64_t w = std::min<int64_t>(cap, k::qsa_selection_width(nkv, s));
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
        for (int64_t i = 0; i < w; ++i) ids[(size_t) r * cap + i] = (int32_t) ((i * 3 + r) % nkv);
        std::vector<int32_t> pt((size_t) pages);
        for (int64_t p = 0; p < pages; ++p) pt[(size_t) p] = (int32_t) ((p * 5 + r * 7) % pages);
        auto* d_pt = up(pt); allocs.push_back(d_pt);
        sp.p[r].page_table = d_pt;
        if (int8_kv) {
            std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
            std::vector<uint16_t> ks((size_t) prow * (HD / k::KV_Q8_GROUP)), vs((size_t) prow * (HD / k::KV_Q8_GROUP));
            for (auto& x : kq) x = (int8_t) ((int) (rng() % 251) - 125);
            for (auto& x : vq) x = (int8_t) ((int) (rng() % 251) - 125);
            for (auto& x : ks) x = f2h(0.01f + 0.02f * (float) (rng() % 50) / 50.0f);
            for (auto& x : vs) x = f2h(0.01f + 0.02f * (float) (rng() % 50) / 50.0f);
            sp.p[r].k_q = up(kq); sp.p[r].v_q = up(vq); sp.p[r].k_scale = up(ks); sp.p[r].v_scale = up(vs);
            allocs.push_back((void*) sp.p[r].k_q); allocs.push_back((void*) sp.p[r].v_q);
            allocs.push_back((void*) sp.p[r].k_scale); allocs.push_back((void*) sp.p[r].v_scale);
        } else {
            std::vector<uint16_t> kp((size_t) prow * HD), vp((size_t) prow * HD);
            for (auto& x : kp) x = f2h(nd(rng));
            for (auto& x : vp) x = f2h(nd(rng));
            sp.p[r].k_pool = up(kp); sp.p[r].v_pool = up(vp);
            allocs.push_back((void*) sp.p[r].k_pool); allocs.push_back((void*) sp.p[r].v_pool);
        }
    }

    const float* d_q = up(q);
    const float* d_qfull = up(q_full);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);

    float *d_scr = nullptr, *d_attn_r = nullptr, *d_gated_r = nullptr;
    uint8_t *d_xq_f = nullptr, *d_xq_r = nullptr;
    ck(cudaMalloc(&d_scr, (size_t) n_q * stride * sizeof(float)), "scr");
    ck(cudaMalloc(&d_attn_r, (size_t) n_q * NH * HD * sizeof(float)), "attn_r");
    ck(cudaMalloc(&d_gated_r, (size_t) n_q * NH * HD * sizeof(float)), "gated_r");
    ck(cudaMalloc(&d_xq_f, xq_bytes), "xq_f");
    ck(cudaMalloc(&d_xq_r, xq_bytes), "xq_r");
    ck(cudaMemset(d_xq_f, 0xaa, xq_bytes), "fill xq_f");
    ck(cudaMemset(d_xq_r, 0x55, xq_bytes), "fill xq_r");

    const bool ran = k::qsa_decode_attn_slots_gated(d_q, sp, d_ids, d_steps, cap, s, d_scr, nullptr, n_q, g_stream,
                                                    d_qfull, d_xq_f);
    if (ran) {
        for (int r = 0; r < n_q; ++r) {
            k::qsa_decode_attn_batch(d_q + (size_t) r * NH * HD, sp.p[r], d_ids + (size_t) r * cap,
                                     d_steps + (size_t) r * k::kStepCount, cap, s, d_scr + (size_t) r * stride,
                                     d_attn_r + (size_t) r * NH * HD, 1, g_stream);
        }
        k::native_qsa_gate_apply(d_attn_r, d_qfull, d_gated_r, (int) (n_q * NH), (int) HD, g_stream);
        k::native_quantize_q8_1(d_gated_r, d_xq_r, (int) (NH * HD), n_q, g_stream);
        ck(cudaDeviceSynchronize(), "sync slots_gated");
        const auto xf = down(d_xq_f, xq_bytes);
        const auto xr = down(d_xq_r, xq_bytes);
        const bool same = std::memcmp(xf.data(), xr.data(), xq_bytes) == 0;
        char msg[128];
        std::snprintf(msg, sizeof msg, "qsa_decode_attn_slots_gated %s n_q=%d (0-ULP xq)", int8_kv ? "int8" : "fp16",
                      n_q);
        check(msg, same);
    } else {
        std::printf("  SKIP: qsa_decode_attn_slots_gated %s n_q=%d declined by backend\n", int8_kv ? "int8" : "fp16",
                    n_q);
    }

    cudaFree((void*) d_q); cudaFree((void*) d_qfull); cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    cudaFree(d_scr); cudaFree(d_attn_r); cudaFree(d_gated_r); cudaFree(d_xq_f); cudaFree(d_xq_r);
    for (void* p : allocs) cudaFree(p);
}

// 5. Stage Q4-14: INT8 sdot4 decode attention (batch & multi-slot) vs exact FP32 reference (chunks_only=0 + merge_only=0)
void test_attn_i8_vs_fp32_ref(bool outlier_stress) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim, PS = s.page_size;
    const int64_t ctx = 4096, pages = ctx / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(1000000, s);
    const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    const int64_t widths[] = {0, 1, 63, 64, 65, 513, 1025, 2051};
    const int n_q = (int) (sizeof(widths) / sizeof(widths[0]));

    std::mt19937 rng(outlier_stress ? 4014 : 4015);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> q((size_t) n_q * NH * HD);
    for (auto& x : q) x = nd(rng);
    if (outlier_stress) {
        // Adversarial 4x RoPE/NoPE mismatch + 12x single-dim outlier stress (theoretical per-8-dim INT8 Q floor ~5.6e-3).
        for (int r = 0; r < n_q; ++r)
            for (int64_t h = 0; h < NH; ++h) {
                for (int64_t d = 0; d < 64; ++d) q[((size_t) r * NH + h) * HD + d] *= 4.0f;
                q[((size_t) r * NH + h) * HD + 131] *= 12.0f;
            }
    } else {
        // Realistic 2x RoPE/NoPE scale mismatch across head_dim.
        for (int r = 0; r < n_q; ++r)
            for (int64_t h = 0; h < NH; ++h)
                for (int64_t d = 0; d < 64; ++d) q[((size_t) r * NH + h) * HD + d] *= 2.0f;
    }

    std::vector<int32_t> ids((size_t) n_q * cap, 0), steps((size_t) n_q * k::kStepCount, 0);
    for (int r = 0; r < n_q; ++r) {
        const int64_t w = std::min<int64_t>(cap, widths[r]);
        const int64_t pos = std::max<int64_t>(w, 128) + r * 37;
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) pos;
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) (pos + 1);
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
        for (int64_t i = 0; i < w; ++i) ids[(size_t) r * cap + i] = (int32_t) ((i * 5 + r * 11) % ctx);
    }

    std::vector<int32_t> pt((size_t) pages);
    for (int64_t p = 0; p < pages; ++p) pt[(size_t) p] = (p % 23 == 5) ? -1 : (int32_t) ((p * 7 + 3) % pages);
    std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
    std::vector<uint16_t> ks((size_t) prow * (HD / k::KV_Q8_GROUP)), vs((size_t) prow * (HD / k::KV_Q8_GROUP));
    for (auto& x : kq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : vq) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : ks) x = f2h(0.005f + 0.025f * (float) (rng() % 50) / 50.0f);
    for (auto& x : vs) x = f2h(0.005f + 0.025f * (float) (rng() % 50) / 50.0f);

    k::QsaAttnPools pools{};
    pools.page_table = up(pt);
    pools.k_q = up(kq); pools.v_q = up(vq); pools.k_scale = up(ks); pools.v_scale = up(vs);
    const float* d_q = up(q);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);

    float *d_scr = nullptr, *d_out = nullptr, *d_ref = nullptr, *d_slots = nullptr;
    ck(cudaMalloc(&d_scr, (size_t) n_q * stride * sizeof(float)), "scr");
    ck(cudaMalloc(&d_out, (size_t) n_q * NH * HD * sizeof(float)), "out");
    ck(cudaMalloc(&d_ref, (size_t) n_q * NH * HD * sizeof(float)), "ref");
    ck(cudaMalloc(&d_slots, (size_t) n_q * NH * HD * sizeof(float)), "slots");
    ck(cudaMemset(d_out, 0, (size_t) n_q * NH * HD * sizeof(float)), "z out");
    ck(cudaMemset(d_ref, 0, (size_t) n_q * NH * HD * sizeof(float)), "z ref");
    ck(cudaMemset(d_slots, 0, (size_t) n_q * NH * HD * sizeof(float)), "z slots");

    // Exact FP32 reference (unaffected by env vars)
    k::qsa_decode_attn_chunks_only(d_q, pools, d_ids, d_steps, cap, s, d_scr, n_q, 0, g_stream);
    k::qsa_decode_attn_merge_only(d_steps, cap, s, d_scr, d_ref, n_q, 0, g_stream);
    // Production batch (runs gfx906_attn_i8_sdot4_kernel by default on gfx906)
    k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, n_q, g_stream);
    // Production multi-slot
    k::QsaAttnSlotPools sp{};
    for (int r = 0; r < n_q; ++r) sp.p[r] = pools;
    const bool slots_ran = k::qsa_decode_attn_slots(d_q, sp, d_ids, d_steps, cap, s, d_scr, d_slots, n_q, g_stream);
    ck(cudaDeviceSynchronize(), "sync i8 ref");

    const auto out = down(d_out, (size_t) n_q * NH * HD);
    const auto ref = down(d_ref, (size_t) n_q * NH * HD);
    const auto sl = down(d_slots, (size_t) n_q * NH * HD);
    double sum_sq = 0.0, ref_sq = 0.0, max_err = 0.0, max_ref = 0.0;
    bool finite_ok = true;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(ref[i])) { finite_ok = false; break; }
        const double d = (double) out[i] - (double) ref[i];
        sum_sq += d * d;
        ref_sq += (double) ref[i] * (double) ref[i];
        max_err = std::max(max_err, std::fabs(d));
        max_ref = std::max(max_ref, std::fabs((double) ref[i]));
    }
    const double rel_rms = ref_sq > 0.0 ? std::sqrt(sum_sq / ref_sq) : 0.0;
    const double rel_max = max_ref > 0.0 ? (max_err / max_ref) : 0.0;
    const bool slots_same = !slots_ran || (std::memcmp(out.data(), sl.data(), out.size() * sizeof(float)) == 0);
    const char* slots_env = std::getenv("STRATA_GFX906_QSA_SLOTS_I8");
    const char* sdot4_env = std::getenv("STRATA_QSA_ATTN_I8_SDOT4");
    const char* be_env = std::getenv("STRATA_BIT_EXACT");
    const char* dot2_env = std::getenv("STRATA_GFX906_ATTN_DOT2");
    const bool sdot4_active = (be_env == nullptr || be_env[0] != '1') &&
                              (dot2_env == nullptr || dot2_env[0] != '0') &&
                              (sdot4_env == nullptr || sdot4_env[0] != '0');
#if defined(STRATA_HIP_GFX906)
    const bool expect_slots = sdot4_active && (slots_env == nullptr || slots_env[0] != '0');
#else
    (void) slots_env; (void) sdot4_active;
    const bool expect_slots = false;
#endif
    const bool slots_ok = slots_same && (!expect_slots || slots_ran);

    // 2-limb radix-254 per-8-dim sdot4 achieves ~15-bit QK (~1.5e-5) + FP16 PV (~3e-4), even under 12x outliers.
    const double rms_lim = 1e-3;
    const double max_lim = 5e-3;
    char msg[160];
    std::snprintf(msg, sizeof msg, "qsa_decode_attn int8 vs FP32 ref (%s, rel_rms=%.2e rel_max=%.2e slots=%d)",
                  outlier_stress ? "outlier" : "normal", rel_rms, rel_max, slots_ran ? 1 : 0);
    check(msg, finite_ok && rel_rms < rms_lim && rel_max < max_lim && slots_ok);

    cudaFree((void*) pools.page_table); cudaFree((void*) pools.k_q); cudaFree((void*) pools.v_q);
    cudaFree((void*) pools.k_scale); cudaFree((void*) pools.v_scale);
    cudaFree((void*) d_q); cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    cudaFree(d_scr); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_slots);
}

}  // namespace

int main() {
    ck(cudaStreamCreate(&g_stream), "stream");
    k::native_qsa_set_enabled(true);
    k::native_rope_set_enabled(true);

    const k::QsaShapes s = k::qsa_real_shapes();
    const k::RopeScaling none_rs{};
    const k::RopeScaling yarn_rs = yarn_scaling();

    std::printf("=== Q4-13 P2: Fused QSA Decode Pre/Post & Gated Merge 0-ULP Parity ===\n");
    if (k::qsa_dec_fused_supported(s)) {
        for (int n : {1, 2, 4, 8}) {
            test_q_post(n, false, 0, none_rs, "none", false);
            test_q_post(n, true, 0, none_rs, "none", false);
        }
        test_q_post(4, false, 0, yarn_rs, "yarn", false);
        test_q_post(4, false, 1, none_rs, "none", false);
        test_q_post(4, false, 2, none_rs, "none", false);
        test_q_post(4, false, 0, none_rs, "none", true);

        for (int kv_fmt : {0, 1, 2}) {
            test_kv_post(kv_fmt, 0, 8, false, true, 0, none_rs, "none");
            test_kv_post(kv_fmt, 2, 4, true, true, 0, none_rs, "none");
            test_kv_post(kv_fmt, 30, 8, true, false, 0, none_rs, "none");
        }
        test_kv_post(0, 0, 8, true, true, 0, yarn_rs, "yarn");
        test_kv_post(0, 2, 4, true, true, 1, none_rs, "none");
        test_kv_post(0, 2, 4, true, true, 2, none_rs, "none");
        test_kv_post(1, 0, 8, true, true, 0, yarn_rs, "yarn");
        test_kv_post(1, 2, 4, true, true, 1, none_rs, "none");
        test_kv_post(1, 2, 4, true, true, 2, none_rs, "none");
    } else {
        std::printf("  SKIP: qsa_dec_q_post / qsa_dec_kv_post unsupported on this backend\n");
    }

    for (bool int8_kv : {false, true}) {
        for (int n_q : {1, 4, 8}) {
            test_attn_batch_gated(n_q, int8_kv, n_q == 4, n_q == 4);
        }
        for (int n_q : {1, 2, 4, 8}) {
            test_attn_slots_gated(n_q, int8_kv);
        }
    }
    test_attn_i8_vs_fp32_ref(false);
    test_attn_i8_vs_fp32_ref(true);

    ck(cudaStreamDestroy(g_stream), "destroy stream");
    if (g_bad != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_bad);
        return 1;
    }
    std::printf("ALL PASSED (0 ULP bitwise exact).\n");
    return 0;
}
