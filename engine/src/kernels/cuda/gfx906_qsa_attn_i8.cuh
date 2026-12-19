// engine/src/kernels/cuda/gfx906_qsa_attn_i8.cuh
// Stage Q4-14 Direction 1: MI50 (gfx906) Native sdot4 (v_dot4_i32_i8) + v_dot2_f32_f16
// INT8-KV (`kv_mode == 1`) QSA Decode Attention (batch, single-step, and P>=2 multi-slot).
//
// Upgrades INT8-KV (`kv_mode == 1`) decode attention on gfx906 for both single-slot
// (`qsa_decode_attn_batch` / `qsa_decode_attn_batch_gated` / `qsa_decode_attn_step`) and
// multi-slot (`qsa_decode_attn_slots` / `qsa_decode_attn_slots_gated` / `qsa_decode_attn_batch_rows`):
//   - Single-pass per-8-dim 2-limb radix-254 INT8 Q quantization in prologue (3-op pure-DPP max
//     over each 8-dim octet, 0 extra barriers, 1x global Q read, 15-bit Q precision `~1.5e-5`
//     — 30x tighter than FP16-Q `dm=2` & 250x tighter than 1-byte Q — bank-conflict-free
//     `sq_sc[32][G+1]` with `1/sqrt(HD)` folded in)
//   - Software-pipelined `uint2` K code + `uint16_t` K scale global loads + native `v_dot4_i32_i8`
//     (zero K unpack ALU) + 2-cell packing for `G == 8` (`q4_lite`) and cross-geometry support
//     for `G = 4, 8, 12, 16` (`flash_next`)
//   - DPP-first 16-value reduce-scatter (`attn906_reduce16_dpp`, 1x `ds_bpermute` vs 16x)
//   - Pure-DPP softmax (`attn906_dpp_max32` / `attn906_dpp_sum32`, 0 `ds_bpermute`) folding
//     per-group `v_scale * vup[vg]` (dynamic range normalized to 16384.0f) into unioned
//     `sph_t[CHUNK/2][4][G]` (reuses dead Q LDS -> 8.66 KB total LDS on `q4_lite`, 12.16 KB on `flash_next`)
//   - 4-way software-pipelined `uint8_t` V loads (zero `v_scale` global reads in V loop) +
//     3-cycle exact `v_pk_add_f16` int8x2 -> half2 unpack + `uint4` (`ds_read_b128`) broadcasts +
//     native `v_dot2_f32_f16` accumulation (`__launch_bounds__(256, 4)`, 0 B spill)
//
// Opt-out flags:
//   - `STRATA_QSA_ATTN_I8_SDOT4=0` (or `STRATA_BIT_EXACT=1` or `STRATA_GFX906_ATTN_DOT2=0`):
//     disables this kernel globally (falls back to legacy dispatch / FP32 reference).
//   - `STRATA_GFX906_QSA_SLOTS_I8=0`: declines multi-slot INT8 kernel in `qsa_decode_attn_slots*`
//     so callers loop per-slot with 0-ULP consistency.
//
// Included inside `namespace strata::kernels { namespace { ... } }` in `qsa_decode_attn.cu`
// right after `gfx906_qsa_attn_f16.cuh` under `#if defined(STRATA_HIP_GFX906)`.
// Do not put `#include` directives here.

#pragma once

inline bool gfx906_i8_sdot4_attn_on() {
    static const bool on = [] {
        const char* be = std::getenv("STRATA_BIT_EXACT");
        if (be && be[0] == '1' && be[1] == '\0') return false;
        const char* dot2 = std::getenv("STRATA_GFX906_ATTN_DOT2");
        if (dot2 && dot2[0] == '0' && dot2[1] == '\0') return false;
        const char* v = std::getenv("STRATA_QSA_ATTN_I8_SDOT4");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline bool gfx906_qsa_slots_i8_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GFX906_QSA_SLOTS_I8");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

// Max over each aligned 8-lane octet ({0..7}, {8..15}, ..., {56..63}) in Wave64: 3x single-cycle DPP (0 LDS ops).
__device__ __forceinline__ float attn906_dpp_max8(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    return v;
}

// Max across all 64 lanes of Wave64: 4x DPP + 4x readlane (zero LDS, zero barriers).
__device__ __forceinline__ float attn906_dpp_max64(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xf, 0xf, false)));
    const int b = __builtin_bit_cast(int, v);
    const float r0  = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 0));
    const float r16 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 16));
    const float r32 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 32));
    const float r48 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(b, 48));
    return fmaxf(fmaxf(r0, r16), fmaxf(r32, r48));
}

// Exact 3-cycle gfx906 conversion of two signed int8 bytes (as uint8_t bit patterns) -> packed half2.
// Maps signed c in [-128, 127] to FP16 1024 + (c + 128) via bit-toggle 0x6480, then adds -1152.0h (0xe480).
__device__ __forceinline__ uint32_t attn906_i8pair_to_h2(uint8_t v0, uint8_t v1) {
    const uint32_t y = ((uint32_t) v0 | ((uint32_t) v1 << 16)) ^ 0x64806480u;
    uint32_t r;
    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(y), "v"(0xe480e480u));
    return r;
}

struct Attn906I8QBuf {
    alignas(16) int8_t sq0[G][HD];
    alignas(16) int8_t sq1[G][HD];
    alignas(16) float sq_sc[32][G + 1];   // odd stride G+1 -> 0 bank conflicts across 32 lanes
};

union alignas(16) Attn906I8Smem {
    Attn906I8QBuf qbuf;
    alignas(16) uint32_t sph_t[CHUNK / 2][HD / KV_Q8_GROUP][G];
};

__device__ __forceinline__ void gfx906_attn_i8_sdot4_body(
    const float* __restrict__ q, const QsaAttnPools& p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    static_assert(HD == 256 && KV_Q8_GROUP == 64 && CHUNK == 64 && THREADS == 256 &&
                  G >= 4 && G <= 16 && (G % 4) == 0,
                  "gfx906_attn_i8_sdot4_body expects HD=256, KV_Q8_GROUP=64, CHUNK=64, THREADS=256, G in {4,8,12,16}");
    constexpr int NG = HD / KV_Q8_GROUP;   // 4 scale groups of 64 dims

    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    // Q buffer (`sq8` + `sq_sc`) is live only through barrier #2 (end of QK);
    // `sph_t` is written after barrier #2 (softmax) and read after barrier #3 (V loop).
    // Unioning them keeps total LDS at 7.5 KB (G=8) / 10.5 KB (G=12) -> 4 blocks/CU.
    __shared__ __align__(16) Attn906I8Smem u;
    __shared__ __align__(16) float sp[G][CHUNK];
    __shared__ __align__(16) float vs[NG][CHUNK];
    __shared__ long long srow[CHUNK];
    __shared__ float vup[NG];
    __shared__ float vdown[NG];

    const int n_ids = __builtin_amdgcn_readfirstlane(__ldg(step + kStepWidth));
    const int chunk = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, lane64 = t & 63;
    const int vg_t = __builtin_amdgcn_readfirstlane(t >> 6);   // 0..3, Wave64-uniform
    const int c0_base = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0_base);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }

    // Phase 1: Single-pass per-8-dim 2-limb radix-254 INT8 Q quantization (15-bit precision) + row/V-scale staging.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float qv = q[(size_t) (kvh * G + h) * HD + t];
        const float amax = attn906_dpp_max8(fabsf(qv));
        const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;
        const float v0 = qv * inv;
        int i0 = __float2int_rn(v0);
        i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
        const float v1 = (v0 - (float) i0) * 254.0f;
        int i1 = __float2int_rn(v1);
        i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
        u.qbuf.sq0[h][t] = (int8_t) i0;
        u.qbuf.sq1[h][t] = (int8_t) i1;
        if ((t & 7) == 0) u.qbuf.sq_sc[t >> 3][h] = (amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f) * scale;
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0_base + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
        if (r >= 0) {
            const uint2 vsc4 = __ldg(reinterpret_cast<const uint2*>(p.v_scale + r * NG));
            vs[0][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.x & 0xffffu)));
            vs[1][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.x >> 16)));
            vs[2][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.y & 0xffffu)));
            vs[3][t] = __half2float(__ushort_as_half((uint16_t) (vsc4.y >> 16)));
        } else {
            vs[0][t] = 0.0f; vs[1][t] = 0.0f; vs[2][t] = 0.0f; vs[3][t] = 0.0f;
        }
    }
    __syncthreads();   // Barrier #1: sq8, sq_sc, srow, vs ready.

    // Per-group V scale normalization (Wave64 `vg_t` owns group `vg_t` across all 64 cells; ready after barrier #2).
    {
        const float vm = attn906_dpp_max64(fabsf(vs[vg_t][lane64]));
        if (lane64 == 0) {
            vup[vg_t]   = vm > 1e-30f ? (16384.0f / vm) : 0.0f;
            vdown[vg_t] = vm > 1e-30f ? (vm * (1.0f / 16384.0f)) : 0.0f;
        }
    }

    // Phase 2: Software-pipelined K loads + native sdot4 QK + DPP-first 16-value reduce-scatter.
    auto load_k = [&](int c, uint2& kr, uint16_t& ks) {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        if (r >= 0) {
            kr = __ldg(reinterpret_cast<const uint2*>(p.k_q + r * HD + lane * 8));
            ks = __ldg(p.k_scale + r * NG + (lane >> 3));
        } else {
            kr = make_uint2(0u, 0u);
            ks = 0u;
        }
    };

    if constexpr (G == 8) {
        uint2 nk0, nk1;
        uint16_t nks0, nks1;
        load_k(warp, nk0, nks0);
        load_k(warp + WARPS, nk1, nks1);
        for (int ic = 0; ic < CHUNK / WARPS; ic += 2) {
            const int c0 = warp + ic * WARPS, c1 = c0 + WARPS;
            const uint2 raw0 = nk0, raw1 = nk1;
            const uint16_t ksu0 = nks0, ksu1 = nks1;
            if (ic + 2 < CHUNK / WARPS) {
                load_k(c0 + 2 * WARPS, nk0, nks0);
                load_k(c1 + 2 * WARPS, nk1, nks1);
            }
            const bool ok0 = (c0 < n_here && srow[c0] >= 0);
            const bool ok1 = (c1 < n_here && srow[c1] >= 0);
            if (!ok0 && !ok1) {
                if (lane < G) { sp[lane][c0] = -FLT_MAX; sp[lane][c1] = -FLT_MAX; }
                continue;
            }
            const float ksc0 = __half2float(__ushort_as_half(ksu0));
            const float ksc1 = __half2float(__ushort_as_half(ksu1));
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint2 qr0 = *reinterpret_cast<const uint2*>(&u.qbuf.sq0[h][lane * 8]);
                int a0 = strata_dot4_i32_i8_zero(qr0.x, raw0.x); a0 = strata_dot4_i32_i8_acc(qr0.y, raw0.y, a0);
                int b0 = strata_dot4_i32_i8_zero(qr0.x, raw1.x); b0 = strata_dot4_i32_i8_acc(qr0.y, raw1.y, b0);
                const uint2 qr1 = *reinterpret_cast<const uint2*>(&u.qbuf.sq1[h][lane * 8]);
                int a1 = strata_dot4_i32_i8_zero(qr1.x, raw0.x); a1 = strata_dot4_i32_i8_acc(qr1.y, raw0.y, a1);
                int b1 = strata_dot4_i32_i8_zero(qr1.x, raw1.x); b1 = strata_dot4_i32_i8_acc(qr1.y, raw1.y, b1);
                const float qsh = u.qbuf.sq_sc[lane][h];
                part[h]     = fmaf((float) a1, (1.0f / 254.0f), (float) a0) * (ksc0 * qsh);
                part[h + 8] = fmaf((float) b1, (1.0f / 254.0f), (float) b0) * (ksc1 * qsh);
            }
            const float score = attn906_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int sid = attn906_reduce16_slot(lane);
                if (sid < 8) sp[sid][c0]     = ok0 ? score : -FLT_MAX;
                else         sp[sid - 8][c1] = ok1 ? score : -FLT_MAX;
            }
        }
    } else {
        uint2 nk;
        uint16_t nks;
        load_k(warp, nk, nks);
        for (int ic = 0; ic < CHUNK / WARPS; ++ic) {
            const int c = warp + ic * WARPS;
            const uint2 raw = nk;
            const uint16_t ksu = nks;
            if (ic + 1 < CHUNK / WARPS) load_k(c + WARPS, nk, nks);
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) sp[lane][c] = -FLT_MAX;
                continue;
            }
            const float ksc = __half2float(__ushort_as_half(ksu));
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint2 qr0 = *reinterpret_cast<const uint2*>(&u.qbuf.sq0[h][lane * 8]);
                int a0 = strata_dot4_i32_i8_zero(qr0.x, raw.x); a0 = strata_dot4_i32_i8_acc(qr0.y, raw.y, a0);
                const uint2 qr1 = *reinterpret_cast<const uint2*>(&u.qbuf.sq1[h][lane * 8]);
                int a1 = strata_dot4_i32_i8_zero(qr1.x, raw.x); a1 = strata_dot4_i32_i8_acc(qr1.y, raw.y, a1);
                const float qsh = u.qbuf.sq_sc[lane][h];
                part[h] = fmaf((float) a1, (1.0f / 254.0f), (float) a0) * (ksc * qsh);
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float score = attn906_reduce16_dpp(part, lane);
            if (lane < 16) {
                const int head = attn906_reduce16_slot(lane);
                if (head < G) sp[head][c] = score;
            }
        }
    }
    __syncthreads();   // Barrier #2: sp, vup, vdown ready; u.qbuf dead -> u.sph_t safe to write.

    // Phase 3: Pure-DPP Softmax + in-register 0xb1 pairing folding `v_scale * vup[vg]` into `u.sph_t`.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = attn906_dpp_max32(fmaxf(a, b), lane64);
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        const float l = attn906_dpp_sum32(ea + eb, lane64);
        const float ea_p = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, ea), 0xb1, 0xf, 0xf, false));
        const float eb_p = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, eb), 0xb1, 0xf, 0xf, false));
        if ((lane & 1) == 0) {
            const int p0 = lane >> 1;
            const int p1 = 16 + p0;
#pragma unroll
            for (int vg = 0; vg < NG; ++vg) {
                const float vu = vup[vg];
                const __half2 pa = __floats2half2_rn(ea * (vs[vg][lane] * vu), ea_p * (vs[vg][lane + 1] * vu));
                const __half2 pb = __floats2half2_rn(eb * (vs[vg][lane + 32] * vu), eb_p * (vs[vg][lane + 33] * vu));
                u.sph_t[p0][vg][h] = *reinterpret_cast<const uint32_t*>(&pa);
                u.sph_t[p1][vg][h] = *reinterpret_cast<const uint32_t*>(&pb);
            }
        }
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();   // Barrier #3: u.sph_t ready.

    // Phase 4: 4-way software-pipelined int8 V loads + 3-cycle v_pk_add_f16 unpack + v_dot2_f32_f16 accum.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    auto load_v8 = [&](int c) -> uint8_t {
        const long long r = (c < n_here) ? srow[c] : -1LL;
        return r >= 0 ? (uint8_t) __ldg(p.v_q + r * HD + t) : (uint8_t) 0u;
    };
    auto accum_pair = [&](int p_idx, uint8_t va, uint8_t vb) {
        const uint32_t vpair = attn906_i8pair_to_h2(va, vb);
        const uint4* pw = reinterpret_cast<const uint4*>(&u.sph_t[p_idx][vg_t][0]);
#pragma unroll
        for (int i = 0; i < G / 4; ++i) {
            const uint4 p4 = pw[i];
            acc[4 * i + 0] = strata_dot2_f32_f16(p4.x, vpair, acc[4 * i + 0]);
            acc[4 * i + 1] = strata_dot2_f32_f16(p4.y, vpair, acc[4 * i + 1]);
            acc[4 * i + 2] = strata_dot2_f32_f16(p4.z, vpair, acc[4 * i + 2]);
            acc[4 * i + 3] = strata_dot2_f32_f16(p4.w, vpair, acc[4 * i + 3]);
        }
    };

    const int n_pairs = (n_here + 1) >> 1;
    uint8_t v0 = load_v8(0), v1 = load_v8(1), v2 = load_v8(2), v3 = load_v8(3);
    int pi = 0;
    for (; pi + 1 < n_pairs; pi += 2) {
        const uint8_t c0 = v0, c1 = v1, c2 = v2, c3 = v3;
        const int next_c = (pi + 2) * 2;
        if (next_c < n_here) {
            v0 = load_v8(next_c + 0); v1 = load_v8(next_c + 1);
            v2 = load_v8(next_c + 2); v3 = load_v8(next_c + 3);
        }
        accum_pair(pi + 0, c0, c1);
        accum_pair(pi + 1, c2, c3);
    }
    if (pi < n_pairs) accum_pair(pi, v0, v1);

    const float vd = vdown[vg_t];
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h] * vd;
}

__global__ void __launch_bounds__(THREADS, 4) gfx906_attn_i8_sdot4_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap = 0, long long scratch_stride = 0) {
    gfx906_attn_i8_sdot4_body(q, p, ids, step, n_kv_heads, page_size, scale,
                              part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(THREADS, 4) gfx906_attn_i8_sdot4_slots_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc, float* __restrict__ part_m,
    float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    gfx906_attn_i8_sdot4_body(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                              part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}
