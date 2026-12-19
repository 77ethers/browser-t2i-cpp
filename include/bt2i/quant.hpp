#pragma once

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"

#if BT2I_WASM
#include <wasm_simd128.h>
#endif

#if BT2I_NATIVE
#include <cmath>
#include <vector>
#endif

namespace bt2i {
namespace quant {

// Largest power-of-2 block size <= 256 that evenly divides dim.
// Block-diagonal FWHT is strictly orthogonal (H * H^T = I) for any dim divisible by block_size.
BT2I_INLINE uint32_t fwht_block_size(uint32_t dim) {
    uint32_t b = 1u;
    while (b < 256u && (dim % (b * 2u) == 0u)) b *= 2u;
    return b;
}

// In-place normalized block-diagonal Fast Walsh-Hadamard Transform.
// O(dim * log2(B)), add/sub only. Spreads outlier spikes across all channels.
inline void fwht_inplace(float* BT2I_RESTRICT x, uint32_t dim) {
    uint32_t B = fwht_block_size(dim);
    if (B <= 1u) return;
    float scale = math::rsqrtf(static_cast<float>(B));

    for (uint32_t off = 0; off < dim; off += B) {
        float* blk = x + off;
        for (uint32_t step = 1u; step < B; step <<= 1u) {
            uint32_t jump = step << 1u;
#if BT2I_WASM
            if (step >= 4u) {
                for (uint32_t i = 0; i < B; i += jump) {
                    for (uint32_t j = 0; j < step; j += 4u) {
                        v128_t a = wasm_v128_load(blk + i + j);
                        v128_t b = wasm_v128_load(blk + i + j + step);
                        wasm_v128_store(blk + i + j, wasm_f32x4_add(a, b));
                        wasm_v128_store(blk + i + j + step, wasm_f32x4_sub(a, b));
                    }
                }
                continue;
            }
#endif
            for (uint32_t i = 0; i < B; i += jump) {
                for (uint32_t j = 0; j < step; ++j) {
                    float a = blk[i + j];
                    float b = blk[i + j + step];
                    blk[i + j] = a + b;
                    blk[i + j + step] = a - b;
                }
            }
        }
#if BT2I_WASM
        v128_t vs = wasm_f32x4_splat(scale);
        uint32_t i = 0;
        for (; i + 4u <= B; i += 4u) {
            wasm_v128_store(blk + i, wasm_f32x4_mul(wasm_v128_load(blk + i), vs));
        }
        for (; i < B; ++i) blk[i] *= scale;
#else
        for (uint32_t i = 0; i < B; ++i) blk[i] *= scale;
#endif
    }
}

inline void fwht_rows(float* x, uint32_t rows, uint32_t dim) {
    for (uint32_t r = 0; r < rows; ++r) {
        fwht_inplace(x + static_cast<size_t>(r) * dim, dim);
    }
}

// -----------------------------------------------------------------------------
// Tier 1 FP32 weight panel packer: [N, K] -> [N/8, K, 8]
// -----------------------------------------------------------------------------
inline void pack_f32_panel8(const float* src, uint32_t N, uint32_t K, float* dst) {
    uint32_t nb = N / 8u;
    for (uint32_t g = 0; g < nb; ++g) {
        for (uint32_t k = 0; k < K; ++k) {
            float* out = dst + (static_cast<size_t>(g) * K + k) * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                out[j] = src[static_cast<size_t>(g * 8u + j) * K + k];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Tier 2 W8A7: Online activation quantizer + offline weight packer
// -----------------------------------------------------------------------------
// Quantizes M rows of FP32 activations [M, K] into non-negative 7-bit [0, 127]:
//   u[m, k] = clamp(round(x[m, k] / s_x[m]) + 64, 0, 127)
// Guarantees exact compliance with wasm_i32x4_relaxed_dot_i8x16_i7x16_add.
BT2I_INLINE float quantize_act_i7_row(const float* BT2I_RESTRICT x, int8_t* BT2I_RESTRICT u, uint32_t K, float clip_max = 0.0f) {
    float max_abs = 0.0f;
#if BT2I_WASM
    v128_t vmax = wasm_f32x4_splat(0.0f);
    uint32_t k = 0;
    for (; k + 4u <= K; k += 4u) {
        v128_t v = wasm_f32x4_abs(wasm_v128_load(x + k));
        vmax = wasm_f32x4_max(vmax, v);
    }
    float tmp[4];
    wasm_v128_store(tmp, vmax);
    max_abs = math::maxf(math::maxf(tmp[0], tmp[1]), math::maxf(tmp[2], tmp[3]));
    for (; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(x[k]));
#else
    for (uint32_t k = 0; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(x[k]));
#endif
    if (clip_max > 0.0f && max_abs > clip_max) max_abs = clip_max;
    float scale = max_abs / 63.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    float inv_scale = 1.0f / scale;

#if BT2I_WASM
    v128_t vinv = wasm_f32x4_splat(inv_scale);
    v128_t v64 = wasm_i32x4_splat(64);
    v128_t v0 = wasm_i32x4_splat(0);
    v128_t v127 = wasm_i32x4_splat(127);
    k = 0;
    for (; k + 16u <= K; k += 16u) {
        v128_t a0 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + k + 0), vinv)));
        v128_t a1 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + k + 4), vinv)));
        v128_t a2 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + k + 8), vinv)));
        v128_t a3 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + k + 12), vinv)));
        a0 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(a0, v64), v0), v127);
        a1 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(a1, v64), v0), v127);
        a2 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(a2, v64), v0), v127);
        a3 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(a3, v64), v0), v127);
        v128_t b01 = wasm_i16x8_narrow_i32x4(a0, a1);
        v128_t b23 = wasm_i16x8_narrow_i32x4(a2, a3);
        wasm_v128_store(u + k, wasm_i8x16_narrow_i16x8(b01, b23));
    }
    for (; k < K; ++k) {
        int32_t q = math::round_to_int(x[k] * inv_scale) + 64;
        u[k] = static_cast<int8_t>(math::clampi(q, 0, 127));
    }
#else
    for (uint32_t k = 0; k < K; ++k) {
        int32_t q = math::round_to_int(x[k] * inv_scale) + 64;
        u[k] = static_cast<int8_t>(math::clampi(q, 0, 127));
    }
#endif
    return scale;
}

// Packs FP32 weights [N, K] into W8A7 panel [N/4, K/16, 4, 16] + scales[N] + w_sum[N]
// Requires N % 4 == 0 and K % 16 == 0.
inline void pack_w8a7(const float* src, uint32_t N, uint32_t K,
                      int8_t* dst_panel, float* dst_scale, int32_t* dst_wsum) {
    uint32_t kb = K / 16u;
    for (uint32_t n = 0; n < N; ++n) {
        const float* row = src + static_cast<size_t>(n) * K;
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(row[k]));
        float s = max_abs / 127.0f;
        if (s < 1e-12f) s = 1e-12f;
        float inv = 1.0f / s;
        dst_scale[n] = s;

        int32_t sum = 0;
        uint32_t g = n >> 2;
        uint32_t r = n & 3u;
        for (uint32_t k = 0; k < K; ++k) {
            int32_t q = math::clampi(math::round_to_int(row[k] * inv), -127, 127);
            sum += q;
            uint32_t kp = k >> 4;
            uint32_t c  = k & 15u;
            size_t idx = (((static_cast<size_t>(g) * kb + kp) * 4u) + r) * 16u + c;
            dst_panel[idx] = static_cast<int8_t>(q);
        }
        dst_wsum[n] = sum * 64;
    }
}

// -----------------------------------------------------------------------------
// Tier 3 1.58-bit Ternary T-MAC: Online activation LUT builder + weight packer
// -----------------------------------------------------------------------------
// Quantizes one token row x[K] into signed 6-bit int8 a[k] in [-31, 31] and builds
// 16-byte LUT per consecutive pair (a[2p], a[2p+1]).
// Codes: -1 -> 0, 0 -> 1, +1 -> 2. Nibble idx = c0 + 3*c1 in [0..8].
// Max LUT magnitude: 31 + 31 = 62, so summing TWO swizzled LUT lookups in int8
// yields max magnitude 124 <= 127 (ZERO i8 overflow — halves i16 widen/add ops!).
BT2I_INLINE float build_ternary_lut_row(const float* BT2I_RESTRICT x, int8_t* BT2I_RESTRICT lut, uint32_t K, float clip_max = 0.0f) {
    float max_abs = 0.0f;
#if BT2I_WASM
    v128_t vmax = wasm_f32x4_splat(0.0f);
    uint32_t k = 0;
    for (; k + 4u <= K; k += 4u) {
        vmax = wasm_f32x4_max(vmax, wasm_f32x4_abs(wasm_v128_load(x + k)));
    }
    float tmp[4];
    wasm_v128_store(tmp, vmax);
    max_abs = math::maxf(math::maxf(tmp[0], tmp[1]), math::maxf(tmp[2], tmp[3]));
    for (; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(x[k]));
#else
    for (uint32_t k = 0; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(x[k]));
#endif
    if (clip_max > 0.0f && max_abs > clip_max) max_abs = clip_max;
    float scale = max_abs / 31.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    float inv_scale = 1.0f / scale;

    uint32_t pairs = K / 2u;
    for (uint32_t p = 0; p < pairs; ++p) {
        int32_t a0 = math::clampi(math::round_to_int(x[2u * p + 0u] * inv_scale), -31, 31);
        int32_t a1 = math::clampi(math::round_to_int(x[2u * p + 1u] * inv_scale), -31, 31);
        int8_t* e = lut + static_cast<size_t>(p) * 16u;
        e[0]  = static_cast<int8_t>(-a0 - a1);
        e[1]  = static_cast<int8_t>(    - a1);
        e[2]  = static_cast<int8_t>( a0 - a1);
        e[3]  = static_cast<int8_t>(-a0     );
        e[4]  = 0;
        e[5]  = static_cast<int8_t>( a0     );
        e[6]  = static_cast<int8_t>(-a0 + a1);
        e[7]  = static_cast<int8_t>(      a1);
        e[8]  = static_cast<int8_t>( a0 + a1);
        e[9]  = 0; e[10] = 0; e[11] = 0;
        e[12] = 0; e[13] = 0; e[14] = 0; e[15] = 0;
    }
    return scale;
}

// Quantizes FP32 weights [N, K] into BitNet b1.58 ternary {-1, 0, +1}, packs 2 weights
// per nibble / 4 weights per byte into [N/16, K/4, 16] panel + scales[N].
// Requires N % 16 == 0 and K % 4 == 0.
inline void pack_ternary_tmac(const float* src, uint32_t N, uint32_t K,
                              uint8_t* dst_panel, float* dst_scale) {
    uint32_t nb = N / 16u;
    uint32_t kbytes = K / 4u;
    mem_zero(dst_panel, static_cast<size_t>(nb) * kbytes * 16u);

    for (uint32_t n = 0; n < N; ++n) {
        const float* row = src + static_cast<size_t>(n) * K;
        float sum_abs = 0.0f;
        for (uint32_t k = 0; k < K; ++k) sum_abs += math::absf(row[k]);
        float gamma = sum_abs / static_cast<float>(K);
        if (gamma < 1e-12f) gamma = 1e-12f;
        float inv_g = 1.0f / gamma;
        dst_scale[n] = gamma;

        uint32_t g = n >> 4;
        uint32_t r = n & 15u;
        for (uint32_t b = 0; b < kbytes; ++b) {
            uint32_t k0 = b * 4u;
            auto qcode = [&](uint32_t k) -> uint8_t {
                int32_t q = math::clampi(math::round_to_int(row[k] * inv_g), -1, 1);
                return static_cast<uint8_t>(q + 1); // -1->0, 0->1, +1->2
            };
            uint8_t lo = static_cast<uint8_t>(qcode(k0 + 0u) + 3u * qcode(k0 + 1u));
            uint8_t hi = static_cast<uint8_t>(qcode(k0 + 2u) + 3u * qcode(k0 + 3u));
            size_t idx = (static_cast<size_t>(g) * kbytes + b) * 16u + r;
            dst_panel[idx] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// Also allow direct ternary packing from already-ternary float values {-scale, 0, +scale}
// or integer codes {-1, 0, +1} with explicit per-channel scales.
inline void pack_ternary_codes(const int8_t* codes_m1_0_p1, const float* scales,
                               uint32_t N, uint32_t K, uint8_t* dst_panel, float* dst_scale) {
    uint32_t kbytes = K / 4u;
    for (uint32_t n = 0; n < N; ++n) {
        dst_scale[n] = scales[n];
        uint32_t g = n >> 4;
        uint32_t r = n & 15u;
        const int8_t* row = codes_m1_0_p1 + static_cast<size_t>(n) * K;
        for (uint32_t b = 0; b < kbytes; ++b) {
            uint32_t k0 = b * 4u;
            uint8_t c0 = static_cast<uint8_t>(row[k0 + 0u] + 1);
            uint8_t c1 = static_cast<uint8_t>(row[k0 + 1u] + 1);
            uint8_t c2 = static_cast<uint8_t>(row[k0 + 2u] + 1);
            uint8_t c3 = static_cast<uint8_t>(row[k0 + 3u] + 1);
            uint8_t lo = static_cast<uint8_t>(c0 + 3u * c1);
            uint8_t hi = static_cast<uint8_t>(c2 + 3u * c3);
            dst_panel[(static_cast<size_t>(g) * kbytes + b) * 16u + r] =
                static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// -----------------------------------------------------------------------------
// Tier 4 W4_PACKED (Naive Roofline-trap proof: 2 signed int4 [-7,7] per byte)
// -----------------------------------------------------------------------------
inline void pack_w4_naive(const float* src, uint32_t N, uint32_t K,
                          uint8_t* dst_u4, float* dst_scale) {
    uint32_t kb = K / 2u;
    for (uint32_t n = 0; n < N; ++n) {
        const float* row = src + static_cast<size_t>(n) * K;
        float max_abs = 0.0f;
        for (uint32_t k = 0; k < K; ++k) max_abs = math::maxf(max_abs, math::absf(row[k]));
        float s = max_abs / 7.0f;
        if (s < 1e-12f) s = 1e-12f;
        float inv = 1.0f / s;
        dst_scale[n] = s;
        for (uint32_t p = 0; p < kb; ++p) {
            int32_t q0 = math::clampi(math::round_to_int(row[2u * p + 0u] * inv), -7, 7);
            int32_t q1 = math::clampi(math::round_to_int(row[2u * p + 1u] * inv), -7, 7);
            uint8_t b0 = static_cast<uint8_t>(q0 + 8); // [1..15]
            uint8_t b1 = static_cast<uint8_t>(q1 + 8);
            dst_u4[static_cast<size_t>(n) * kb + p] = static_cast<uint8_t>(b0 | (b1 << 4));
        }
    }
}

#if BT2I_NATIVE
// Deterministic top-r truncated SVD via orthogonalized power iteration + deflation.
// Factorizes R_in[N, K] ~ sum_{j=0}^{r-1} out_u_t[j, :]^T * out_v[j, :],
// where out_v[rank, K] holds unit right singular vectors and out_u_t[rank, N] holds sigma_j * u_j.
inline void svd_top_r(const float* R_in, uint32_t N, uint32_t K, uint32_t rank,
                      float* out_v, float* out_u_t, uint32_t power_iters = 14u) {
    uint32_t max_r = (N < K) ? N : K;
    if (rank > max_r) rank = max_r;
    std::vector<float> R(R_in, R_in + static_cast<size_t>(N) * K);
    std::vector<float> u_dirs(static_cast<size_t>(rank) * N, 0.0f);
    std::vector<float> v(K), u(N);

    for (uint32_t j = 0; j < rank; ++j) {
        // Pick deterministic starting vector from max-norm residual row
        uint32_t best_row = 0;
        double best_norm2 = -1.0;
        for (uint32_t n = 0; n < N; ++n) {
            const float* rr = R.data() + static_cast<size_t>(n) * K;
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) s += double(rr[k]) * double(rr[k]);
            if (s > best_norm2) { best_norm2 = s; best_row = n; }
        }
        if (best_norm2 < 1e-20) {
            for (uint32_t k = 0; k < K; ++k) out_v[static_cast<size_t>(j) * K + k] = 0.0f;
            for (uint32_t n = 0; n < N; ++n) out_u_t[static_cast<size_t>(j) * N + n] = 0.0f;
            continue;
        }
        const float* rr0 = R.data() + static_cast<size_t>(best_row) * K;
        for (uint32_t k = 0; k < K; ++k) v[k] = rr0[k];

        auto ortho_norm = [](float* vec, uint32_t len, const float* basis, uint32_t nbasis) -> float {
            for (uint32_t b = 0; b < nbasis; ++b) {
                const float* bv = basis + static_cast<size_t>(b) * len;
                double d = 0.0;
                for (uint32_t i = 0; i < len; ++i) d += double(vec[i]) * double(bv[i]);
                float df = static_cast<float>(d);
                for (uint32_t i = 0; i < len; ++i) vec[i] -= df * bv[i];
            }
            double s = 0.0;
            for (uint32_t i = 0; i < len; ++i) s += double(vec[i]) * double(vec[i]);
            float nrm = static_cast<float>(std::sqrt(s));
            if (nrm < 1e-12f) return 0.0f;
            float inv = 1.0f / nrm;
            for (uint32_t i = 0; i < len; ++i) vec[i] *= inv;
            return nrm;
        };

        if (ortho_norm(v.data(), K, out_v, j) < 1e-12f) {
            for (uint32_t k = 0; k < K; ++k) v[k] = math::sinf(static_cast<float>((j + 1u) * (k + 1u)) * 0.731f);
            if (ortho_norm(v.data(), K, out_v, j) < 1e-12f) {
                for (uint32_t k = 0; k < K; ++k) out_v[static_cast<size_t>(j) * K + k] = 0.0f;
                for (uint32_t n = 0; n < N; ++n) out_u_t[static_cast<size_t>(j) * N + n] = 0.0f;
                continue;
            }
        }

        for (uint32_t it = 0; it < power_iters; ++it) {
            for (uint32_t n = 0; n < N; ++n) {
                const float* rr = R.data() + static_cast<size_t>(n) * K;
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += double(rr[k]) * double(v[k]);
                u[n] = static_cast<float>(s);
            }
            if (ortho_norm(u.data(), N, u_dirs.data(), j) < 1e-12f) break;
            for (uint32_t k = 0; k < K; ++k) v[k] = 0.0f;
            for (uint32_t n = 0; n < N; ++n) {
                float un = u[n];
                const float* rr = R.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0; k < K; ++k) v[k] += un * rr[k];
            }
            if (ortho_norm(v.data(), K, out_v, j) < 1e-12f) break;
        }

        double sigma = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            const float* rr = R.data() + static_cast<size_t>(n) * K;
            double s = 0.0;
            for (uint32_t k = 0; k < K; ++k) s += double(rr[k]) * double(v[k]);
            sigma += double(u[n]) * s;
        }
        float sigf = static_cast<float>(sigma);
        if (sigf < 1e-10f) {
            for (uint32_t k = 0; k < K; ++k) out_v[static_cast<size_t>(j) * K + k] = 0.0f;
            for (uint32_t n = 0; n < N; ++n) out_u_t[static_cast<size_t>(j) * N + n] = 0.0f;
            continue;
        }

        float* vj = out_v + static_cast<size_t>(j) * K;
        float* uj = out_u_t + static_cast<size_t>(j) * N;
        float* ud = u_dirs.data() + static_cast<size_t>(j) * N;
        for (uint32_t k = 0; k < K; ++k) vj[k] = v[k];
        for (uint32_t n = 0; n < N; ++n) {
            ud[n] = u[n];
            uj[n] = sigf * u[n];
            float su = uj[n];
            float* rr = R.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0; k < K; ++k) rr[k] -= su * v[k];
        }
    }
}

// Iterative SVDQuant decomposition: W[N, K] ~ Q_ternary(W_base) + U * V^T.
// Stores residual-subtracted W_base_out[N, K], out_v[rank, K], and out_u_t[rank, N].
inline void svdquant_decompose_ternary(const float* W, uint32_t N, uint32_t K, uint32_t rank,
                                       float* W_base_out, float* out_v, float* out_u_t,
                                       uint32_t alt_iters = 2u) {
    size_t sz = static_cast<size_t>(N) * K;
    std::vector<float> W_base(W, W + sz);
    std::vector<float> R(sz);

    for (uint32_t it = 0; it < alt_iters; ++it) {
        // Compute residual R = W - Q_ternary(W_base)
        for (uint32_t n = 0; n < N; ++n) {
            const float* br = W_base.data() + static_cast<size_t>(n) * K;
            const float* wr = W + static_cast<size_t>(n) * K;
            float* rr = R.data() + static_cast<size_t>(n) * K;
            float sum_abs = 0.0f;
            for (uint32_t k = 0; k < K; ++k) sum_abs += math::absf(br[k]);
            float gamma = sum_abs / static_cast<float>(K);
            if (gamma < 1e-12f) gamma = 1e-12f;
            float inv_g = 1.0f / gamma;
            for (uint32_t k = 0; k < K; ++k) {
                int32_t q = math::clampi(math::round_to_int(br[k] * inv_g), -1, 1);
                rr[k] = wr[k] - static_cast<float>(q) * gamma;
            }
        }
        svd_top_r(R.data(), N, K, rank, out_v, out_u_t, 14u);
        // Reconstruct residual-subtracted base weight W_base = W - U * V^T
        for (uint32_t n = 0; n < N; ++n) {
            const float* wr = W + static_cast<size_t>(n) * K;
            float* br = W_base.data() + static_cast<size_t>(n) * K;
            for (uint32_t k = 0; k < K; ++k) {
                float approx = 0.0f;
                for (uint32_t r = 0; r < rank; ++r) {
                    approx += out_u_t[static_cast<size_t>(r) * N + n] * out_v[static_cast<size_t>(r) * K + k];
                }
                br[k] = wr[k] - approx;
            }
        }
    }
    mem_copy(W_base_out, W_base.data(), sz * sizeof(float));
}
#endif // BT2I_NATIVE

} // namespace quant
} // namespace bt2i
