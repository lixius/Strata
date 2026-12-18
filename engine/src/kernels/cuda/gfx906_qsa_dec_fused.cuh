// engine/src/kernels/cuda/gfx906_qsa_dec_fused.cuh
// Stage Q4-13 P2: MI50 (gfx906) Strictly 0-ULP Wave64 Fused QSA Decode Pre/Post Kernels.
//
// Fuses per-layer QSA decode elementwise / append steps into 2 Wave64 kernels (0 B spill, VGPR <= 64):
//   1. `gfx906_qsa_dec_q_post_kernel<TAB, ROT_Q>`:
//      Extracts Q heads from `q_full` ([n][NH][2*HD]) + RMSNorm + RoPE (+ optional FWHT-256)
//      and `q_idx` ([n][IQ][ID]) in-place RMSNorm + RoPE in 1 launch.
//   2. `gfx906_qsa_dec_kv_post_kernel<TAB, KV_FMT>`:
//      K RMSNorm + RoPE + KV append (FP16 / INT8 / rotated Q4_0, supporting streaming `page_table`
//      with unresident `-1` pages and pinned `host` mirror) + indexer tail snapshot + sequential
//      indexer key append in 1 launch.
//
// Wave64 hardware design:
//   - 256 threads = 4 Wave64s, ZERO hardcoded 32-lane warp masks, ZERO LDS WAR hazards.
//   - Exact 0-ULP 32-element XOR butterfly via native DPP (0xb1, 0x4e) + ds_swizzle (0x101f, 0x201f, 0x401f)
//     followed by exact 8-way XOR-tree combine ((s04+s26)+(s15+s37)) matching native_qsa / native_rope /
//     native_qsa_indexer bit-for-bit.
//   - RoPE (n_rot == 64 == 1 Wave64) executes in-register inside Wave 0 via `__shfl_xor(y, 32, 64)`
//     with HIP-exact `fmaf(a, c, -__fmul_rn(b, s))` / `fmaf(b, c, __fmul_rn(a, s))` (zero LDS, zero barrier).
//   - INT8 KV (KV_Q8_GROUP == 64 == 1 Wave64) reduces amax purely in-wave via DPP/swizzle + `v_readlane_b32`
//     (zero LDS, zero barrier).
//   - Cross-geometry safe (`q4_lite` and `flash_next`: HD=256, ID=128, R=4, ROT=64).
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_dec_fused.cu`
// under `#if defined(STRATA_HIP_GFX906)`. Do not put `#include` directives here.

#pragma once

// Native gfx906 Wave64 intra-half-wave XOR exchange (operates independently on lanes 0..31 and 32..63).
template <int MASK>
__device__ __forceinline__ float qsa906_xor32_f32(float v) {
    const int vi = __builtin_bit_cast(int, v);
    int r = vi;
    if constexpr (MASK == 1) {
        r = __builtin_amdgcn_mov_dpp(vi, 0xb1, 0xf, 0xf, true);
    } else if constexpr (MASK == 2) {
        r = __builtin_amdgcn_mov_dpp(vi, 0x4e, 0xf, 0xf, true);
    } else if constexpr (MASK == 4) {
        r = __builtin_amdgcn_ds_swizzle(vi, 0x101f);
    } else if constexpr (MASK == 8) {
        r = __builtin_amdgcn_ds_swizzle(vi, 0x201f);
    } else if constexpr (MASK == 16) {
        r = __builtin_amdgcn_ds_swizzle(vi, 0x401f);
    }
    return __builtin_bit_cast(float, r);
}

// Exact 0-ULP 32-element XOR butterfly sum (16 -> 8 -> 4 -> 2 -> 1), no FMA contraction with caller's product.
__device__ __forceinline__ float qsa906_xor32_sum(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    v += qsa906_xor32_f32<16>(v);
    v += qsa906_xor32_f32<8>(v);
    v += qsa906_xor32_f32<4>(v);
    v += qsa906_xor32_f32<2>(v);
    v += qsa906_xor32_f32<1>(v);
    return v;
}

// Exact 0-ULP 32-element XOR butterfly max (16 -> 8 -> 4 -> 2 -> 1).
__device__ __forceinline__ float qsa906_xor32_max(float v) {
    v = fmaxf(v, qsa906_xor32_f32<16>(v));
    v = fmaxf(v, qsa906_xor32_f32<8>(v));
    v = fmaxf(v, qsa906_xor32_f32<4>(v));
    v = fmaxf(v, qsa906_xor32_f32<2>(v));
    v = fmaxf(v, qsa906_xor32_f32<1>(v));
    return v;
}

// Wave64 RMSNorm scale matching native_rope.cu::norm_rope_kernel / native_qsa.cu::norm<256> /
// native_qsa_indexer.cu::norm_scale bit-for-bit (0-ULP).
// When POST_SYNC is true, a trailing __syncthreads() prevents LDS WAR hazards across loop iterations.
template <bool POST_SYNC = false>
__device__ __forceinline__ float qsa906_norm_scale256(float x, int d, int n_cols, float epsilon, float* s_half) {
    float partial = (d < n_cols) ? __fmul_rn(x, x) : 0.0f;
    partial = qsa906_xor32_sum(partial);
    const int lane64 = d & 63;
    const int wave64 = __builtin_amdgcn_readfirstlane(d >> 6);   // 0..3
    if (lane64 == 0) s_half[wave64 * 2] = partial;
    if (lane64 == 32) s_half[wave64 * 2 + 1] = partial;
    __syncthreads();
    // Exact 8-element XOR butterfly tree: (0+4)+(2+6) + (1+5)+(3+7)
    const float s04 = s_half[0] + s_half[4];
    const float s15 = s_half[1] + s_half[5];
    const float s26 = s_half[2] + s_half[6];
    const float s37 = s_half[3] + s_half[7];
    if constexpr (POST_SYNC) __syncthreads();
    const float total = (s04 + s26) + (s15 + s37);
    const float mean = total / (float) n_cols;
    return rsqrtf(mean + epsilon);
}

// In-wave Wave 0 RoPE for n_rot == 64 (zero LDS, zero barrier, 0-ULP match to native_rope.cu on HIP).
template <bool TAB>
__device__ __forceinline__ void qsa906_rope_wave0(float& y, int pos, int d, const RopeArgs& ra,
                                                  bool zero_pos = false) {
    static_assert(ROT == 64, "qsa906_rope_wave0 expects n_rot == 64 (1 Wave64)");
    if (d < ROT) {
        const float peer = __shfl_xor(y, 32, 64);
        const int pair = d & 31;
        const float va = (d < 32) ? y : peer;
        const float vb = (d < 32) ? peer : y;
        const int rpos = zero_pos ? 0 : mrope_pos(ra.mtab, pos, pair);
        float c, s;
        if (!(TAB && rope_tab_cs(ra.rt, rpos, pair, c, s))) {
            const float theta_extrap = (float) rpos * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high,
                              ra.ext_factor, ra.mscale, pair, c, s);
        }
        if (d < 32) {
            const float bs = __fmul_rn(vb, s);
            y = fmaf(va, c, -bs);
        } else {
            // Matches native_rope.cu on HIP: fmaf(b, c, a * s)
            const float as = __fmul_rn(va, s);
            y = fmaf(vb, c, as);
        }
    }
}

template <int BIT, int N_VEC>
__device__ __forceinline__ void qsa906_fwht_step_low(float (&value)[N_VEC], int d) {
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) {
        const float peer = qsa906_xor32_f32<BIT>(value[i]);
        value[i] = (d & BIT) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
    }
}

// Orthonormal 256-point FWHT matching kv_q4.cu::fwht256_kernel (scale 1/16, ascending bits 1..128).
// Bits 1..16 run via Wave64 DPP/swizzle, bit 32 via intra-Wave64 __shfl_xor(32, 64), bits 64 & 128 via LDS.
template <int N_VEC>
__device__ __forceinline__ void qsa906_fwht_row(float (&value)[N_VEC], float* scratch, int d) {
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) value[i] = __fmul_rn(value[i], 1.0f / 16.0f);

    qsa906_fwht_step_low<1>(value, d);
    qsa906_fwht_step_low<2>(value, d);
    qsa906_fwht_step_low<4>(value, d);
    qsa906_fwht_step_low<8>(value, d);
    qsa906_fwht_step_low<16>(value, d);

    // Bit 32: intra-Wave64 exchange (zero LDS, zero barrier).
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) {
        const float peer = __shfl_xor(value[i], 32, 64);
        value[i] = (d & 32) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
    }

    // Bit 64
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) scratch[i * HD + d] = value[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) {
        const float peer = scratch[i * HD + (d ^ 64)];
        value[i] = (d & 64) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
    }
    __syncthreads();   // Prevents WAR on scratch before bit 128 writes.

    // Bit 128
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) scratch[i * HD + d] = value[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N_VEC; ++i) {
        const float peer = scratch[i * HD + (d ^ 128)];
        value[i] = (d & 128) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
    }
}

// INT8 KV append matching kv_q8.cu::kv_append_q8_kernel bit-for-bit (0-ULP).
// Each Wave64 (64 lanes) owns exactly one KV_Q8_GROUP == 64 group: zero LDS, zero barriers.
__device__ __forceinline__ void qsa906_append_q8_row(float x, int d, long long blk, long long off, long long page,
                                                     int h, int n_kv, int page_size, int8_t* codes, uint16_t* scales,
                                                     int8_t* host_codes, uint16_t* host_scales) {
    static_assert(KV_Q8_GROUP == 64, "qsa906_append_q8_row expects KV_Q8_GROUP == 64 (1 Wave64)");
    constexpr int groups = HD / KV_Q8_GROUP;
    const int g = __builtin_amdgcn_readfirstlane(d >> 6);
    const int lane64 = d & 63;
    const float a = qsa906_xor32_max(fabsf(x));
    const int ai = __builtin_bit_cast(int, a);
    const float m0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(ai, 0));
    const float m1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(ai, 32));
    const float amax = fmaxf(m0, m1);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    if (page >= 0) {
        const long long row = (page * n_kv + h) * page_size + off;
        codes[row * HD + d] = (int8_t) q;
        if (lane64 == 0) scales[row * groups + g] = sbits;
    }
    if (host_codes != nullptr) {
        const long long row = (blk * n_kv + h) * page_size + off;
        host_codes[row * HD + d] = (int8_t) q;
        if (lane64 == 0) host_scales[row * groups + g] = sbits;
    }
}

template <int O>
__device__ __forceinline__ void qsa906_q4_reduce_step(float& amax, float& mval) {
    const float a = qsa906_xor32_f32<O>(amax);
    const float v = qsa906_xor32_f32<O>(mval);
    if (a > amax || (a == amax && v > mval)) {
        amax = a;
        mval = v;
    }
}

// Q4_0 KV append matching kv_q4.cu::q4_group + q4_store bit-for-bit (0-ULP).
// Each Wave64 processes two independent 32-element blocks in parallel with zero LDS and zero barriers.
__device__ __forceinline__ void qsa906_append_q4_row(float x, int d, long long blk, long long off, long long page,
                                                     int h, int n_kv, int page_size, uint8_t* pool,
                                                     uint8_t* host_pool) {
    const int lane32 = d & 31;
    const int b32 = d >> 5;
    float amax = fabsf(x), mval = x;
    qsa906_q4_reduce_step<16>(amax, mval);
    qsa906_q4_reduce_step<8>(amax, mval);
    qsa906_q4_reduce_step<4>(amax, mval);
    qsa906_q4_reduce_step<2>(amax, mval);
    qsa906_q4_reduce_step<1>(amax, mval);
    const float d_sc = mval / -8.0f;
    const float id = d_sc != 0.0f ? 1.0f / d_sc : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    // For lane32 < 16, lane32 ^ 16 == lane32 + 16 inside each 32-lane half-wave.
    const int qhi = __builtin_amdgcn_ds_swizzle((int) qc, 0x401f);
    const uint8_t byte = (uint8_t) (qc | ((uint8_t) (qhi & 0x0F) << 4));
    const uint16_t sbits = f16_from_f32(d_sc);
    constexpr int bytes = (HD / QK4_0) * (int) sizeof(block_q4_0);
    if (page >= 0) {
        const long long row = (page * n_kv + h) * page_size + off;
        block_q4_0* dst = reinterpret_cast<block_q4_0*>(pool + row * bytes) + b32;
        if (lane32 == 0) dst->d = sbits;
        if (lane32 < 16) dst->qs[lane32] = byte;
    }
    if (host_pool != nullptr) {
        const long long row = (blk * n_kv + h) * page_size + off;
        block_q4_0* dst = reinterpret_cast<block_q4_0*>(host_pool + row * bytes) + b32;
        if (lane32 == 0) dst->d = sbits;
        if (lane32 < 16) dst->qs[lane32] = byte;
    }
}

// Kernel 1: Fused Q extraction + RMSNorm + RoPE (+ optional FWHT) and q_idx RMSNorm + RoPE.
template <bool TAB, bool ROT_Q>
__global__ void __launch_bounds__(THREADS, 4) gfx906_qsa_dec_q_post_kernel(
    QsaDecQPost a, int n, int n_head, RopeArgs ra) {
    __shared__ float s_half[8];
    __shared__ float s_fwht[ROT_Q ? HD : 1];
    const int d = (int) threadIdx.x;
    const int b = (int) blockIdx.x + (a.part == 2 ? n * n_head : 0);
    if (b < n * n_head) {
        const float x = a.q_full[(size_t) b * (2 * HD) + d];
        const float scale = qsa906_norm_scale256<false>(x, d, HD, a.eps, s_half);
        float y = (scale * x) * a.q_norm[d];
        const int qpos = __builtin_amdgcn_readfirstlane(__ldg(a.pos_q + b));
        qsa906_rope_wave0<TAB>(y, qpos, d, ra, false);
        if constexpr (ROT_Q) {
            float qv[1] = {y};
            qsa906_fwht_row<1>(qv, s_fwht, d);
            y = qv[0];
        }
        a.qcur[(size_t) b * HD + d] = y;
        return;
    }
    const int ib = b - n * n_head;
    float* const qp = a.q_idx + (size_t) ib * ID;
    const float x = (d < ID) ? qp[d] : 0.0f;
    const float scale = qsa906_norm_scale256<false>(x, d, ID, a.eps, s_half);
    float y = (d < ID) ? ((scale * x) * a.idx_q_norm[d]) : 0.0f;
    const int ipos = __builtin_amdgcn_readfirstlane(__ldg(a.pos_i + ib));
    qsa906_rope_wave0<TAB>(y, ipos, d, ra, false);
    if (d < ID) qp[d] = y;
}

// Kernel 2: Fused K RMSNorm + RoPE + KV append (KV_FMT: 0=FP16, 1=INT8, 2=Q4_0+FWHT) +
//           indexer tail snapshot + sequential indexer key append.
template <bool TAB, int KV_FMT>
__global__ void __launch_bounds__(THREADS, 4) gfx906_qsa_dec_kv_post_kernel(
    QsaDecKvPost a, int n, int n_kv, int page_size, RopeArgs ra) {
    __shared__ float s_half[8];
    __shared__ float s_fwht[(KV_FMT == 2) ? (2 * HD) : 1];
    const int d = (int) threadIdx.x;
    const int b = (int) blockIdx.x + (a.part == 2 ? n * n_kv : 0);
    if (b < n * n_kv) {
        const int t = __builtin_amdgcn_readfirstlane(b / n_kv);
        const int h = __builtin_amdgcn_readfirstlane(b - t * n_kv);
        const long long pos = (long long) __builtin_amdgcn_readfirstlane(__ldg(a.steps + (size_t) t * kStepCount + kStepPos));
        float* const kp = a.kcur + ((size_t) t * n_kv + h) * HD;
        const float x = kp[d];
        const float scale = qsa906_norm_scale256<false>(x, d, HD, a.eps, s_half);
        float y = (scale * x) * a.k_norm[d];
        const int pstride = a.pos_stride > 0 ? a.pos_stride : n_kv;
        const int kpos = __builtin_amdgcn_readfirstlane(__ldg(a.pos_k + (size_t) t * pstride + h));
        qsa906_rope_wave0<TAB>(y, kpos, d, ra, false);
        const float v = a.vcur[((size_t) t * n_kv + h) * HD + d];
        const long long blk = pos / page_size;
        const long long off = pos - blk * page_size;
        const long long page = (long long) __builtin_amdgcn_readfirstlane(__ldg(a.page_table + blk));
        if constexpr (KV_FMT == 2) {
            float kv[2] = {y, v};
            qsa906_fwht_row<2>(kv, s_fwht, d);
            kp[d] = kv[0];
            qsa906_append_q4_row(kv[0], d, blk, off, page, h, n_kv, page_size, a.k_q4, a.host.k_q4);
            qsa906_append_q4_row(kv[1], d, blk, off, page, h, n_kv, page_size, a.v_q4, a.host.v_q4);
        } else if constexpr (KV_FMT == 1) {
            kp[d] = y;
            qsa906_append_q8_row(y, d, blk, off, page, h, n_kv, page_size, a.k_q, a.k_scale, a.host.k_q, a.host.k_scale);
            qsa906_append_q8_row(v, d, blk, off, page, h, n_kv, page_size, a.v_q, a.v_scale, a.host.v_q, a.host.v_scale);
        } else {
            kp[d] = y;
            const uint16_t kh = f16_from_f32(y);
            const uint16_t vh = f16_from_f32(v);
            if (page >= 0) {
                const long long rowp = (page * n_kv + h) * page_size + off;
                a.k_pool[rowp * HD + d] = kh;
                a.v_pool[rowp * HD + d] = vh;
            }
            if (a.host.k_pool != nullptr) {
                const long long rowh = (blk * n_kv + h) * page_size + off;
                a.host.k_pool[rowh * HD + d] = kh;
                a.host.v_pool[rowh * HD + d] = vh;
            }
        }
        return;
    }

    // Indexer block: tail snapshot (before row 0 mutates tail), then sequential append for t = 0..n-1.
    // Thread d owns column d of tail/dead/pooled exclusively across all steps.
    if (a.tail_snap != nullptr && d < ID) {
#pragma unroll
        for (int j = 0; j < R - 1; ++j)
            a.tail_snap[j * ID + d] = a.tail[j * ID + d];
    }
    for (int t = 0; t < n; ++t) {
        const int pos = __builtin_amdgcn_readfirstlane(__ldg(a.steps + (size_t) t * kStepCount + kStepPos));
        if (pos < 0 || pos >= a.max_cells) continue;
        const int slot = pos % R;
        const bool fold = (pos == 0 || slot == R - 1);
        float incoming = 0.0f;
        if (d < ID) {
            incoming = __half2float(__float2half_rn(a.idx_raw[(size_t) t * ID + d]));
            if (slot < R - 1) a.tail[slot * ID + d] = incoming;
        }
        if (!fold) continue;
        float mean = 0.0f;
        if (d < ID) {
            float sum = (pos == 0) ? incoming : a.tail[d];
#pragma unroll
            for (int j = 1; j < R; ++j) {
                const float term = (pos == 0 || j == R - 1) ? incoming : a.tail[j * ID + d];
                sum = __fadd_rn(sum, term);
            }
            mean = __fmaf_rn(0.25f, sum, 0.0f);
        }
        // POST_SYNC = true prevents LDS WAR hazard on s_half across multiple folds in the same window.
        const float scale = qsa906_norm_scale256<true>(mean, d, ID, a.eps, s_half);
        const int blk_id = pos / R;
        const int rope_pos = (pos == 0) ? 0 : R * blk_id;
        float y = (d < ID) ? ((scale * mean) * a.idx_k_norm[d]) : 0.0f;
        qsa906_rope_wave0<TAB>(y, rope_pos, d, ra, pos == 0);
        if (d < ID) {
            a.pooled[(size_t) blk_id * ID + d] = y;
            if (pos == 0) a.dead[d] = y;
            else a.pooled[(size_t) (blk_id + 1) * ID + d] = a.dead[d];
            if (d == 0 && pos != 0) *a.block_pos = rope_pos;
        }
    }
}
