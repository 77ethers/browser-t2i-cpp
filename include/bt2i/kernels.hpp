#pragma once

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/format.hpp"
#include "bt2i/quant.hpp"
#include "bt2i/thread_pool.hpp"

#if BT2I_WASM
#include <wasm_simd128.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bt2i {
namespace kernels {

// =============================================================================
// SIMD Helper Wrappers (horizontal sum, fast dot product, fast exp2)
// =============================================================================
#if BT2I_WASM
BT2I_INLINE float hsum_f32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v = wasm_f32x4_add(v, shuf);
    shuf = wasm_i32x4_shuffle(v, v, 1, 0, 3, 2);
    return wasm_f32x4_extract_lane(wasm_f32x4_add(v, shuf), 0);
}

BT2I_INLINE int32_t hsum_i32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v = wasm_i32x4_add(v, shuf);
    shuf = wasm_i32x4_shuffle(v, v, 1, 0, 3, 2);
    return wasm_i32x4_extract_lane(wasm_i32x4_add(v, shuf), 0);
}

BT2I_INLINE v128_t fma_f32x4(v128_t a, v128_t b, v128_t c) {
#if defined(__wasm_relaxed_simd__)
    return wasm_f32x4_relaxed_madd(a, b, c);
#else
    return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
#endif
}

BT2I_INLINE v128_t swizzle_i8x16(v128_t lut, v128_t idx) {
#if defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(lut, idx);
#else
    return wasm_i8x16_swizzle(lut, idx);
#endif
}

BT2I_INLINE v128_t dot_i8x16_i7x16_add(v128_t w, v128_t x, v128_t acc) {
#if defined(__wasm_relaxed_simd__)
    return wasm_i32x4_relaxed_dot_i8x16_i7x16_add(w, x, acc);
#else
    v128_t p_lo = wasm_i16x8_mul(wasm_i16x8_extend_low_i8x16(w), wasm_i16x8_extend_low_i8x16(x));
    v128_t p_hi = wasm_i16x8_mul(wasm_i16x8_extend_high_i8x16(w), wasm_i16x8_extend_high_i8x16(x));
    v128_t ones = wasm_i16x8_splat(1);
    v128_t d_lo = wasm_i32x4_dot_i16x8(p_lo, ones);
    v128_t d_hi = wasm_i32x4_dot_i16x8(p_hi, ones);
    v128_t even = wasm_i32x4_shuffle(d_lo, d_hi, 0, 2, 4, 6);
    v128_t odd  = wasm_i32x4_shuffle(d_lo, d_hi, 1, 3, 5, 7);
    return wasm_i32x4_add(acc, wasm_i32x4_add(even, odd));
#endif
}

BT2I_INLINE v128_t exp2_f32x4(v128_t x) {
    v128_t lo = wasm_f32x4_splat(-126.0f);
    v128_t hi = wasm_f32x4_splat(127.0f);
    x = wasm_f32x4_max(wasm_f32x4_min(x, hi), lo);
    v128_t k_f = wasm_f32x4_floor(wasm_f32x4_add(x, wasm_f32x4_splat(0.5f)));
    v128_t f = wasm_f32x4_sub(x, k_f);
    v128_t t = wasm_f32x4_mul(f, wasm_f32x4_splat(math::kLn2));
    v128_t p = wasm_f32x4_splat(0.0013888889f);
    p = fma_f32x4(p, t, wasm_f32x4_splat(0.0083333338f));
    p = fma_f32x4(p, t, wasm_f32x4_splat(0.041666668f));
    p = fma_f32x4(p, t, wasm_f32x4_splat(0.16666667f));
    p = fma_f32x4(p, t, wasm_f32x4_splat(0.5f));
    p = fma_f32x4(p, t, wasm_f32x4_splat(1.0f));
    p = fma_f32x4(p, t, wasm_f32x4_splat(1.0f));
    v128_t k_i = wasm_i32x4_trunc_sat_f32x4(k_f);
    v128_t pow2k = wasm_i32x4_shl(wasm_i32x4_add(k_i, wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, pow2k);
}
#elif defined(__AVX2__)
BT2I_INLINE float hsum_m256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
BT2I_INLINE int32_t hsum_m128i(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}
#endif

// =============================================================================
// TIER 0: Naive Scalar FP32 GEMM (baseline reference)
// C[M, N] = A[M, K] * B^T[N, K] + bias[N]
// =============================================================================
inline void gemm_f32_scalar_range(
    const float* BT2I_RESTRICT A, const float* BT2I_RESTRICT B, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t M, uint32_t N, uint32_t K, uint32_t m_begin, uint32_t m_end)
{
    for (uint32_t m = m_begin; m < m_end; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row = C + static_cast<size_t>(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const float* b_row = B + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += a_row[k] * b_row[k];
            }
            c_row[n] = acc;
        }
    }
}

inline void gemm_f32_scalar(
    const float* A, const float* B, const float* bias, float* C,
    uint32_t M, uint32_t N, uint32_t K, ThreadPool* pool = nullptr)
{
    if (pool && pool->num_threads() > 1 && M >= 8) {
        pool->for_each(M, 2, [&](uint32_t, uint32_t mb, uint32_t me) {
            gemm_f32_scalar_range(A, B, bias, C, M, N, K, mb, me);
        });
    } else {
        gemm_f32_scalar_range(A, B, bias, C, M, N, K, 0, M);
    }
}

// =============================================================================
// TIER 1: Register-Blocked SIMD FP32 GEMM (pre-packed B panel [N/8, K, 8])
// Fallback to row-major SIMD dot if B_panel is null or N % 8 != 0.
// =============================================================================
inline void gemm_f32_simd_rowmajor_range(
    const float* BT2I_RESTRICT A, const float* BT2I_RESTRICT B, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t N, uint32_t K, uint32_t m_begin, uint32_t m_end)
{
    for (uint32_t m = m_begin; m < m_end; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * K;
        float* c_row = C + static_cast<size_t>(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const float* b_row = B + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            uint32_t k = 0;
#if BT2I_WASM
            v128_t vacc0 = wasm_f32x4_splat(0.0f);
            v128_t vacc1 = wasm_f32x4_splat(0.0f);
            for (; k + 8u <= K; k += 8u) {
                vacc0 = fma_f32x4(wasm_v128_load(a_row + k),     wasm_v128_load(b_row + k),     vacc0);
                vacc1 = fma_f32x4(wasm_v128_load(a_row + k + 4), wasm_v128_load(b_row + k + 4), vacc1);
            }
            for (; k + 4u <= K; k += 4u) {
                vacc0 = fma_f32x4(wasm_v128_load(a_row + k), wasm_v128_load(b_row + k), vacc0);
            }
            acc += hsum_f32x4(wasm_f32x4_add(vacc0, vacc1));
#elif defined(__AVX2__)
            __m256 vacc = _mm256_setzero_ps();
            for (; k + 8u <= K; k += 8u) {
                vacc = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(b_row + k), vacc);
            }
            acc += hsum_m256(vacc);
#endif
            for (; k < K; ++k) acc += a_row[k] * b_row[k];
            c_row[n] = acc;
        }
    }
}

inline void gemm_f32_packed8_range(
    const float* BT2I_RESTRICT A, const float* BT2I_RESTRICT B_panel, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t M, uint32_t N, uint32_t K, uint32_t nb_begin, uint32_t nb_end)
{
    for (uint32_t nb = nb_begin; nb < nb_end; ++nb) {
        const uint32_t n0 = nb * 8u;
        const float* panel_base = B_panel + static_cast<size_t>(nb) * K * 8u;

        uint32_t m = 0;
#if BT2I_WASM
        constexpr uint32_t KC = 64u;
        // 4x8 micro-kernel (8 v128 accumulators)
        for (; m + 4u <= M; m += 4u) {
            const float* a0 = A + static_cast<size_t>(m + 0u) * K;
            const float* a1 = A + static_cast<size_t>(m + 1u) * K;
            const float* a2 = A + static_cast<size_t>(m + 2u) * K;
            const float* a3 = A + static_cast<size_t>(m + 3u) * K;
            v128_t b0 = bias ? wasm_v128_load(bias + n0)     : wasm_f32x4_splat(0.0f);
            v128_t b1 = bias ? wasm_v128_load(bias + n0 + 4) : wasm_f32x4_splat(0.0f);
            v128_t c00 = b0, c01 = b1;
            v128_t c10 = b0, c11 = b1;
            v128_t c20 = b0, c21 = b1;
            v128_t c30 = b0, c31 = b1;

            const float* bp = panel_base;
            for (uint32_t k0 = 0; k0 < K; k0 += KC) {
                uint32_t k_end = (k0 + KC < K) ? (k0 + KC) : K;
                for (uint32_t k = k0; k < k_end; ++k, bp += 8u) {
                    v128_t w0 = wasm_v128_load(bp);
                    v128_t w1 = wasm_v128_load(bp + 4u);
                    v128_t x0 = wasm_f32x4_splat(a0[k]);
                    v128_t x1 = wasm_f32x4_splat(a1[k]);
                    v128_t x2 = wasm_f32x4_splat(a2[k]);
                    v128_t x3 = wasm_f32x4_splat(a3[k]);
                    c00 = fma_f32x4(x0, w0, c00); c01 = fma_f32x4(x0, w1, c01);
                    c10 = fma_f32x4(x1, w0, c10); c11 = fma_f32x4(x1, w1, c11);
                    c20 = fma_f32x4(x2, w0, c20); c21 = fma_f32x4(x2, w1, c21);
                    c30 = fma_f32x4(x3, w0, c30); c31 = fma_f32x4(x3, w1, c31);
                }
            }
            wasm_v128_store(C + static_cast<size_t>(m + 0u) * N + n0,     c00);
            wasm_v128_store(C + static_cast<size_t>(m + 0u) * N + n0 + 4, c01);
            wasm_v128_store(C + static_cast<size_t>(m + 1u) * N + n0,     c10);
            wasm_v128_store(C + static_cast<size_t>(m + 1u) * N + n0 + 4, c11);
            wasm_v128_store(C + static_cast<size_t>(m + 2u) * N + n0,     c20);
            wasm_v128_store(C + static_cast<size_t>(m + 2u) * N + n0 + 4, c21);
            wasm_v128_store(C + static_cast<size_t>(m + 3u) * N + n0,     c30);
            wasm_v128_store(C + static_cast<size_t>(m + 3u) * N + n0 + 4, c31);
        }
        for (; m < M; ++m) {
            const float* a0 = A + static_cast<size_t>(m) * K;
            v128_t c00 = bias ? wasm_v128_load(bias + n0)     : wasm_f32x4_splat(0.0f);
            v128_t c01 = bias ? wasm_v128_load(bias + n0 + 4) : wasm_f32x4_splat(0.0f);
            const float* bp = panel_base;
            for (uint32_t k = 0; k < K; ++k, bp += 8u) {
                v128_t x0 = wasm_f32x4_splat(a0[k]);
                c00 = fma_f32x4(x0, wasm_v128_load(bp),      c00);
                c01 = fma_f32x4(x0, wasm_v128_load(bp + 4u), c01);
            }
            wasm_v128_store(C + static_cast<size_t>(m) * N + n0,     c00);
            wasm_v128_store(C + static_cast<size_t>(m) * N + n0 + 4, c01);
        }
#elif defined(__AVX2__)
        for (; m + 4u <= M; m += 4u) {
            const float* a0 = A + static_cast<size_t>(m + 0u) * K;
            const float* a1 = A + static_cast<size_t>(m + 1u) * K;
            const float* a2 = A + static_cast<size_t>(m + 2u) * K;
            const float* a3 = A + static_cast<size_t>(m + 3u) * K;
            __m256 b = bias ? _mm256_loadu_ps(bias + n0) : _mm256_setzero_ps();
            __m256 c0 = b, c1 = b, c2 = b, c3 = b;
            const float* bp = panel_base;
            for (uint32_t k = 0; k < K; ++k, bp += 8u) {
                __m256 w = _mm256_loadu_ps(bp);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), w, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), w, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), w, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), w, c3);
            }
            _mm256_storeu_ps(C + static_cast<size_t>(m + 0u) * N + n0, c0);
            _mm256_storeu_ps(C + static_cast<size_t>(m + 1u) * N + n0, c1);
            _mm256_storeu_ps(C + static_cast<size_t>(m + 2u) * N + n0, c2);
            _mm256_storeu_ps(C + static_cast<size_t>(m + 3u) * N + n0, c3);
        }
        for (; m < M; ++m) {
            const float* a0 = A + static_cast<size_t>(m) * K;
            __m256 c0 = bias ? _mm256_loadu_ps(bias + n0) : _mm256_setzero_ps();
            const float* bp = panel_base;
            for (uint32_t k = 0; k < K; ++k, bp += 8u) {
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), _mm256_loadu_ps(bp), c0);
            }
            _mm256_storeu_ps(C + static_cast<size_t>(m) * N + n0, c0);
        }
#else
        gemm_f32_scalar_range(A, panel_base, bias, C, M, 8, K, 0, M); // unused fallback
#endif
    }
}

inline void gemm_f32_simd(
    const float* A, const float* B_rowmajor, const float* B_panel, const float* bias,
    float* C, uint32_t M, uint32_t N, uint32_t K, ThreadPool* pool = nullptr)
{
    if (B_panel && (N % 8u == 0u)) {
        uint32_t nb = N / 8u;
        if (pool && pool->num_threads() > 1 && nb >= 4u) {
            pool->for_each(nb, 2, [&](uint32_t, uint32_t b, uint32_t e) {
                gemm_f32_packed8_range(A, B_panel, bias, C, M, N, K, b, e);
            });
        } else {
            gemm_f32_packed8_range(A, B_panel, bias, C, M, N, K, 0, nb);
        }
    } else if (B_rowmajor) {
        if (pool && pool->num_threads() > 1 && M >= 4u) {
            pool->for_each(M, 2, [&](uint32_t, uint32_t mb, uint32_t me) {
                gemm_f32_simd_rowmajor_range(A, B_rowmajor, bias, C, N, K, mb, me);
            });
        } else {
            gemm_f32_simd_rowmajor_range(A, B_rowmajor, bias, C, N, K, 0, M);
        }
    }
}

// =============================================================================
// TIER 4: Naive Weight-Only 4-bit -> FP32 Dequant GEMM (Roofline Trap Proof!)
// =============================================================================
inline void gemm_w4_fp32_dequant_range(
    const float* BT2I_RESTRICT A, const uint8_t* BT2I_RESTRICT W_u4,
    const float* BT2I_RESTRICT W_scale, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t M, uint32_t N, uint32_t K, uint32_t n_begin, uint32_t n_end)
{
    uint32_t kb = K / 2u;
    for (uint32_t n = n_begin; n < n_end; ++n) {
        const uint8_t* w_row = W_u4 + static_cast<size_t>(n) * kb;
        float sw = W_scale[n];
        float b = bias ? bias[n] : 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            const float* a_row = A + static_cast<size_t>(m) * K;
            float acc = 0.0f;
            for (uint32_t p = 0; p < kb; ++p) {
                uint8_t byte = w_row[p];
                float w0 = static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 8);
                float w1 = static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
                acc += a_row[2u * p + 0u] * w0 + a_row[2u * p + 1u] * w1;
            }
            C[static_cast<size_t>(m) * N + n] = acc * sw + b;
        }
    }
}

inline void gemm_w4_fp32_dequant(
    const float* A, const uint8_t* W_u4, const float* W_scale, const float* bias,
    float* C, uint32_t M, uint32_t N, uint32_t K, ThreadPool* pool = nullptr)
{
    if (pool && pool->num_threads() > 1 && N >= 16u) {
        pool->for_each(N, 8, [&](uint32_t, uint32_t nb, uint32_t ne) {
            gemm_w4_fp32_dequant_range(A, W_u4, W_scale, bias, C, M, N, K, nb, ne);
        });
    } else {
        gemm_w4_fp32_dequant_range(A, W_u4, W_scale, bias, C, M, N, K, 0, N);
    }
}

// =============================================================================
// TIER 2: W8A7 Relaxed SIMD GEMM
// Panel layout: [N/4, K/16, 4, 16] int8_t (signed [-127, 127])
// Activations:  u_i7[M, K] int8_t (strictly [0, 127]), s_x[M]
// Exact dequant: Y[m, n] = (dot_i32 - W_sum[n]) * (s_w[n] * s_x[m]) + bias[n]
// =============================================================================
inline void gemm_w8a7_i32_scalar_ref(
    const int8_t* u_i7, const int8_t* W_panel, int32_t* out_i32,
    uint32_t M, uint32_t N, uint32_t K)
{
    uint32_t nb = N / 4u;
    uint32_t kb = K / 16u;
    for (uint32_t m = 0; m < M; ++m) {
        const int8_t* a = u_i7 + static_cast<size_t>(m) * K;
        for (uint32_t g = 0; g < nb; ++g) {
            for (uint32_t r = 0; r < 4u; ++r) {
                int32_t acc = 0;
                for (uint32_t kp = 0; kp < kb; ++kp) {
                    const int8_t* w = W_panel + (((static_cast<size_t>(g) * kb + kp) * 4u) + r) * 16u;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        acc += static_cast<int32_t>(w[c]) * static_cast<int32_t>(a[kp * 16u + c]);
                    }
                }
                out_i32[static_cast<size_t>(m) * N + g * 4u + r] = acc;
            }
        }
    }
}

inline void gemm_w8a7_range(
    const int8_t* BT2I_RESTRICT u_i7, const float* BT2I_RESTRICT s_x,
    const int8_t* BT2I_RESTRICT W_panel, const float* BT2I_RESTRICT s_w,
    const int32_t* BT2I_RESTRICT w_sum, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t M, uint32_t N, uint32_t K,
    uint32_t g_begin, uint32_t g_end, int32_t* raw_i32_opt = nullptr)
{
    const uint32_t kb = K / 16u;
#if BT2I_WASM
    // L1-resident blocking: MC=32 tokens * K=768 = 24 KB stays 100% locked inside 32 KB L1d
    // across all g panels in [g_begin, g_end).
    constexpr uint32_t MC = 32u;
    for (uint32_t m_blk = 0; m_blk < M; m_blk += MC) {
        const uint32_t m_end = (m_blk + MC < M) ? (m_blk + MC) : M;
        for (uint32_t g = g_begin; g < g_end; ++g) {
            const uint32_t n0 = g * 4u;
            const int8_t* wp_base = W_panel + static_cast<size_t>(g) * kb * 64u;
            const float sw0 = s_w[n0 + 0u], sw1 = s_w[n0 + 1u], sw2 = s_w[n0 + 2u], sw3 = s_w[n0 + 3u];
            const int32_t ws0 = w_sum[n0 + 0u], ws1 = w_sum[n0 + 1u], ws2 = w_sum[n0 + 2u], ws3 = w_sum[n0 + 3u];
            const float b0 = bias ? bias[n0 + 0u] : 0.0f;
            const float b1 = bias ? bias[n0 + 1u] : 0.0f;
            const float b2 = bias ? bias[n0 + 2u] : 0.0f;
            const float b3 = bias ? bias[n0 + 3u] : 0.0f;

            uint32_t m = m_blk;
            // Zero-spill 2x4 micro-kernel (8 acc + 2 x + 4 w = 14 regs; avoids TurboFan XMM scratch spills!)
            for (; m + 2u <= m_end; m += 2u) {
                const int8_t* a0 = u_i7 + static_cast<size_t>(m + 0u) * K;
                const int8_t* a1 = u_i7 + static_cast<size_t>(m + 1u) * K;
                v128_t c00 = wasm_i32x4_splat(0), c01 = c00, c02 = c00, c03 = c00;
                v128_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
                const int8_t* wp = wp_base;
                for (uint32_t kp = 0; kp < kb; ++kp, wp += 64u) {
                    v128_t x0 = wasm_v128_load(a0 + kp * 16u);
                    v128_t x1 = wasm_v128_load(a1 + kp * 16u);
                    v128_t w0 = wasm_v128_load(wp + 0u);
                    v128_t w1 = wasm_v128_load(wp + 16u);
                    v128_t w2 = wasm_v128_load(wp + 32u);
                    v128_t w3 = wasm_v128_load(wp + 48u);
                    c00 = dot_i8x16_i7x16_add(w0, x0, c00);
                    c01 = dot_i8x16_i7x16_add(w1, x0, c01);
                    c02 = dot_i8x16_i7x16_add(w2, x0, c02);
                    c03 = dot_i8x16_i7x16_add(w3, x0, c03);
                    c10 = dot_i8x16_i7x16_add(w0, x1, c10);
                    c11 = dot_i8x16_i7x16_add(w1, x1, c11);
                    c12 = dot_i8x16_i7x16_add(w2, x1, c12);
                    c13 = dot_i8x16_i7x16_add(w3, x1, c13);
                }
                int32_t d00 = hsum_i32x4(c00), d01 = hsum_i32x4(c01), d02 = hsum_i32x4(c02), d03 = hsum_i32x4(c03);
                int32_t d10 = hsum_i32x4(c10), d11 = hsum_i32x4(c11), d12 = hsum_i32x4(c12), d13 = hsum_i32x4(c13);
                if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                    int32_t* r0 = raw_i32_opt + static_cast<size_t>(m + 0u) * N + n0;
                    int32_t* r1 = raw_i32_opt + static_cast<size_t>(m + 1u) * N + n0;
                    r0[0] = d00; r0[1] = d01; r0[2] = d02; r0[3] = d03;
                    r1[0] = d10; r1[1] = d11; r1[2] = d12; r1[3] = d13;
                }
                if (C) {
                    float sx0 = s_x[m + 0u], sx1 = s_x[m + 1u];
                    float* o0 = C + static_cast<size_t>(m + 0u) * N + n0;
                    float* o1 = C + static_cast<size_t>(m + 1u) * N + n0;
                    o0[0] = static_cast<float>(d00 - ws0) * (sw0 * sx0) + b0;
                    o0[1] = static_cast<float>(d01 - ws1) * (sw1 * sx0) + b1;
                    o0[2] = static_cast<float>(d02 - ws2) * (sw2 * sx0) + b2;
                    o0[3] = static_cast<float>(d03 - ws3) * (sw3 * sx0) + b3;
                    o1[0] = static_cast<float>(d10 - ws0) * (sw0 * sx1) + b0;
                    o1[1] = static_cast<float>(d11 - ws1) * (sw1 * sx1) + b1;
                    o1[2] = static_cast<float>(d12 - ws2) * (sw2 * sx1) + b2;
                    o1[3] = static_cast<float>(d13 - ws3) * (sw3 * sx1) + b3;
                }
            }
            for (; m < m_end; ++m) {
                const int8_t* a0 = u_i7 + static_cast<size_t>(m) * K;
                v128_t c00 = wasm_i32x4_splat(0), c01 = c00, c02 = c00, c03 = c00;
                const int8_t* wp = wp_base;
                for (uint32_t kp = 0; kp < kb; ++kp, wp += 64u) {
                    v128_t x0 = wasm_v128_load(a0 + kp * 16u);
                    c00 = dot_i8x16_i7x16_add(wasm_v128_load(wp + 0u),  x0, c00);
                    c01 = dot_i8x16_i7x16_add(wasm_v128_load(wp + 16u), x0, c01);
                    c02 = dot_i8x16_i7x16_add(wasm_v128_load(wp + 32u), x0, c02);
                    c03 = dot_i8x16_i7x16_add(wasm_v128_load(wp + 48u), x0, c03);
                }
                int32_t d00 = hsum_i32x4(c00), d01 = hsum_i32x4(c01), d02 = hsum_i32x4(c02), d03 = hsum_i32x4(c03);
                if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                    int32_t* r0 = raw_i32_opt + static_cast<size_t>(m) * N + n0;
                    r0[0] = d00; r0[1] = d01; r0[2] = d02; r0[3] = d03;
                }
                if (C) {
                    float sx0 = s_x[m];
                    float* o0 = C + static_cast<size_t>(m) * N + n0;
                    o0[0] = static_cast<float>(d00 - ws0) * (sw0 * sx0) + b0;
                    o0[1] = static_cast<float>(d01 - ws1) * (sw1 * sx0) + b1;
                    o0[2] = static_cast<float>(d02 - ws2) * (sw2 * sx0) + b2;
                    o0[3] = static_cast<float>(d03 - ws3) * (sw3 * sx0) + b3;
                }
            }
        }
    }
#else
    for (uint32_t g = g_begin; g < g_end; ++g) {
        const uint32_t n0 = g * 4u;
        const int8_t* wp_base = W_panel + static_cast<size_t>(g) * kb * 64u;
        const float sw0 = s_w[n0 + 0u], sw1 = s_w[n0 + 1u], sw2 = s_w[n0 + 2u], sw3 = s_w[n0 + 3u];
        const int32_t ws0 = w_sum[n0 + 0u], ws1 = w_sum[n0 + 1u], ws2 = w_sum[n0 + 2u], ws3 = w_sum[n0 + 3u];
        const float b0 = bias ? bias[n0 + 0u] : 0.0f;
        const float b1 = bias ? bias[n0 + 1u] : 0.0f;
        const float b2 = bias ? bias[n0 + 2u] : 0.0f;
        const float b3 = bias ? bias[n0 + 3u] : 0.0f;

        uint32_t m = 0;
#if defined(__AVX2__)
        const __m128i ones = _mm_set1_epi16(1);
        for (; m + 2u <= M; m += 2u) {
            const int8_t* a0 = u_i7 + static_cast<size_t>(m + 0u) * K;
            const int8_t* a1 = u_i7 + static_cast<size_t>(m + 1u) * K;
            __m128i c00 = _mm_setzero_si128(), c01 = c00, c02 = c00, c03 = c00;
            __m128i c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            const int8_t* wp = wp_base;
            for (uint32_t kp = 0; kp < kb; ++kp, wp += 64u) {
                __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0 + kp * 16u));
                __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1 + kp * 16u));
                __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 0u));
                __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u));
                __m128i w2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u));
                __m128i w3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u));
                // u in [0,127], w in [-127,127] => pairwise sum in [-32258, 32258], zero i16 overflow
                c00 = _mm_add_epi32(c00, _mm_madd_epi16(_mm_maddubs_epi16(x0, w0), ones));
                c01 = _mm_add_epi32(c01, _mm_madd_epi16(_mm_maddubs_epi16(x0, w1), ones));
                c02 = _mm_add_epi32(c02, _mm_madd_epi16(_mm_maddubs_epi16(x0, w2), ones));
                c03 = _mm_add_epi32(c03, _mm_madd_epi16(_mm_maddubs_epi16(x0, w3), ones));
                c10 = _mm_add_epi32(c10, _mm_madd_epi16(_mm_maddubs_epi16(x1, w0), ones));
                c11 = _mm_add_epi32(c11, _mm_madd_epi16(_mm_maddubs_epi16(x1, w1), ones));
                c12 = _mm_add_epi32(c12, _mm_madd_epi16(_mm_maddubs_epi16(x1, w2), ones));
                c13 = _mm_add_epi32(c13, _mm_madd_epi16(_mm_maddubs_epi16(x1, w3), ones));
            }
            int32_t d00 = hsum_m128i(c00), d01 = hsum_m128i(c01), d02 = hsum_m128i(c02), d03 = hsum_m128i(c03);
            int32_t d10 = hsum_m128i(c10), d11 = hsum_m128i(c11), d12 = hsum_m128i(c12), d13 = hsum_m128i(c13);
            if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                int32_t* r0 = raw_i32_opt + static_cast<size_t>(m + 0u) * N + n0;
                int32_t* r1 = raw_i32_opt + static_cast<size_t>(m + 1u) * N + n0;
                r0[0] = d00; r0[1] = d01; r0[2] = d02; r0[3] = d03;
                r1[0] = d10; r1[1] = d11; r1[2] = d12; r1[3] = d13;
            }
            if (C) {
                float sx0 = s_x[m + 0u], sx1 = s_x[m + 1u];
                float* o0 = C + static_cast<size_t>(m + 0u) * N + n0;
                float* o1 = C + static_cast<size_t>(m + 1u) * N + n0;
                o0[0] = static_cast<float>(d00 - ws0) * (sw0 * sx0) + b0;
                o0[1] = static_cast<float>(d01 - ws1) * (sw1 * sx0) + b1;
                o0[2] = static_cast<float>(d02 - ws2) * (sw2 * sx0) + b2;
                o0[3] = static_cast<float>(d03 - ws3) * (sw3 * sx0) + b3;
                o1[0] = static_cast<float>(d10 - ws0) * (sw0 * sx1) + b0;
                o1[1] = static_cast<float>(d11 - ws1) * (sw1 * sx1) + b1;
                o1[2] = static_cast<float>(d12 - ws2) * (sw2 * sx1) + b2;
                o1[3] = static_cast<float>(d13 - ws3) * (sw3 * sx1) + b3;
            }
        }
        for (; m < M; ++m) {
            const int8_t* a0 = u_i7 + static_cast<size_t>(m) * K;
            __m128i c00 = _mm_setzero_si128(), c01 = c00, c02 = c00, c03 = c00;
            const int8_t* wp = wp_base;
            for (uint32_t kp = 0; kp < kb; ++kp, wp += 64u) {
                __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0 + kp * 16u));
                c00 = _mm_add_epi32(c00, _mm_madd_epi16(_mm_maddubs_epi16(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 0u))),  ones));
                c01 = _mm_add_epi32(c01, _mm_madd_epi16(_mm_maddubs_epi16(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 16u))), ones));
                c02 = _mm_add_epi32(c02, _mm_madd_epi16(_mm_maddubs_epi16(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 32u))), ones));
                c03 = _mm_add_epi32(c03, _mm_madd_epi16(_mm_maddubs_epi16(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp + 48u))), ones));
            }
            int32_t d00 = hsum_m128i(c00), d01 = hsum_m128i(c01), d02 = hsum_m128i(c02), d03 = hsum_m128i(c03);
            if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                int32_t* r0 = raw_i32_opt + static_cast<size_t>(m) * N + n0;
                r0[0] = d00; r0[1] = d01; r0[2] = d02; r0[3] = d03;
            }
            if (C) {
                float sx0 = s_x[m];
                float* o0 = C + static_cast<size_t>(m) * N + n0;
                o0[0] = static_cast<float>(d00 - ws0) * (sw0 * sx0) + b0;
                o0[1] = static_cast<float>(d01 - ws1) * (sw1 * sx0) + b1;
                o0[2] = static_cast<float>(d02 - ws2) * (sw2 * sx0) + b2;
                o0[3] = static_cast<float>(d03 - ws3) * (sw3 * sx0) + b3;
            }
        }
#else
        for (; m < M; ++m) {
            const int8_t* a0 = u_i7 + static_cast<size_t>(m) * K;
            for (uint32_t r = 0; r < 4u; ++r) {
                int32_t acc = 0;
                for (uint32_t kp = 0; kp < kb; ++kp) {
                    const int8_t* w = wp_base + (static_cast<size_t>(kp) * 4u + r) * 16u;
                    for (uint32_t c = 0; c < 16u; ++c) acc += int32_t(w[c]) * int32_t(a0[kp * 16u + c]);
                }
                if (raw_i32_opt) raw_i32_opt[static_cast<size_t>(m) * N + n0 + r] = acc;
                if (C) C[static_cast<size_t>(m) * N + n0 + r] =
                    static_cast<float>(acc - w_sum[n0 + r]) * (s_w[n0 + r] * s_x[m]) + (bias ? bias[n0 + r] : 0.0f);
            }
        }
#endif
    }
#endif
}

inline void gemm_w8a7(
    const int8_t* u_i7, const float* s_x,
    const int8_t* W_panel, const float* s_w, const int32_t* w_sum, const float* bias,
    float* C, uint32_t M, uint32_t N, uint32_t K, ThreadPool* pool = nullptr, int32_t* raw_i32_opt = nullptr)
{
    uint32_t nb = N / 4u;
    if (pool && pool->num_threads() > 1 && nb >= 8u) {
        pool->for_each(nb, 4, [&](uint32_t, uint32_t b, uint32_t e) {
            gemm_w8a7_range(u_i7, s_x, W_panel, s_w, w_sum, bias, C, M, N, K, b, e, raw_i32_opt);
        });
    } else {
        gemm_w8a7_range(u_i7, s_x, W_panel, s_w, w_sum, bias, C, M, N, K, 0, nb, raw_i32_opt);
    }
}

// =============================================================================
// TIER 3: 1.58-bit Ternary T-MAC Swizzle LUT GEMM (zero hardware multiplies!)
// Panel layout: [N/16, K/4, 16] uint8_t (2 ternary weights/nibble, 4 weights/byte)
// Activation LUT: [M, K/2, 16] int8_t (max abs 126 per entry)
// =============================================================================
inline void gemm_ternary_lut_i32_scalar_ref(
    const int8_t* lut, const uint8_t* W_panel, int32_t* out_i32,
    uint32_t M, uint32_t N, uint32_t K)
{
    uint32_t nb = N / 16u;
    uint32_t kbytes = K / 4u;
    uint32_t pairs = K / 2u;
    for (uint32_t m = 0; m < M; ++m) {
        const int8_t* lut_m = lut + static_cast<size_t>(m) * pairs * 16u;
        for (uint32_t g = 0; g < nb; ++g) {
            for (uint32_t r = 0; r < 16u; ++r) {
                int32_t acc = 0;
                for (uint32_t b = 0; b < kbytes; ++b) {
                    uint8_t byte = W_panel[(static_cast<size_t>(g) * kbytes + b) * 16u + r];
                    uint32_t lo = byte & 0x0Fu;
                    uint32_t hi = byte >> 4;
                    acc += static_cast<int32_t>(lut_m[(2u * b + 0u) * 16u + lo]);
                    acc += static_cast<int32_t>(lut_m[(2u * b + 1u) * 16u + hi]);
                }
                out_i32[static_cast<size_t>(m) * N + g * 16u + r] = acc;
            }
        }
    }
}

inline void gemm_ternary_lut_range(
    const int8_t* BT2I_RESTRICT lut, const float* BT2I_RESTRICT s_x,
    const uint8_t* BT2I_RESTRICT W_panel, const float* BT2I_RESTRICT s_w, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT C, uint32_t M, uint32_t N, uint32_t K,
    uint32_t g_begin, uint32_t g_end, int32_t* raw_i32_opt = nullptr)
{
    const uint32_t kbytes = K / 4u;
    const uint32_t pairs = K / 2u;
    constexpr uint32_t kFlushBytes = 128u; // 128 bytes * (62 + 62 = 124) = 15,872 < 32,767 (zero i16/i8 overflow!)

#if BT2I_WASM
    const v128_t mask0f = wasm_u8x16_splat(0x0Fu);
    // L1-RESIDENT LOOP ORDER: MC=4 tokens OUTSIDE the g panel loop!
    // 4 * (K/2=384) * 16 = 24 KB stays 100% locked inside 32 KB L1d across all g panels!
    uint32_t m = 0;
    for (; m + 4u <= M; m += 4u) {
        const int8_t* l0 = lut + static_cast<size_t>(m + 0u) * pairs * 16u;
        const int8_t* l1 = lut + static_cast<size_t>(m + 1u) * pairs * 16u;
        const int8_t* l2 = lut + static_cast<size_t>(m + 2u) * pairs * 16u;
        const int8_t* l3 = lut + static_cast<size_t>(m + 3u) * pairs * 16u;

        for (uint32_t g = g_begin; g < g_end; ++g) {
            const uint32_t n0 = g * 16u;
            const uint8_t* wp_base = W_panel + static_cast<size_t>(g) * kbytes * 16u;

            v128_t acc32[4][4];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) acc32[r][c] = wasm_i32x4_splat(0);
            }

            for (uint32_t b0 = 0; b0 < kbytes; b0 += kFlushBytes) {
                uint32_t b_end = (b0 + kFlushBytes < kbytes) ? (b0 + kFlushBytes) : kbytes;
                v128_t a0_lo = wasm_i16x8_splat(0), a0_hi = a0_lo;
                v128_t a1_lo = a0_lo, a1_hi = a0_lo;
                v128_t a2_lo = a0_lo, a2_hi = a0_lo;
                v128_t a3_lo = a0_lo, a3_hi = a0_lo;

                for (uint32_t b = b0; b < b_end; ++b) {
                    v128_t w = wasm_v128_load(wp_base + b * 16u);
                    v128_t idx_lo = wasm_v128_and(w, mask0f);
                    v128_t idx_hi = wasm_u8x16_shr(w, 4);
                    size_t lo_off = static_cast<size_t>(2u * b) * 16u;
                    size_t hi_off = lo_off + 16u;

                    // Zero-overflow i8 sum of two swizzles (|t0|<=62, |t1|<=62 => |s|<=124 <= 127)
                    v128_t s0 = wasm_i8x16_add(
                        swizzle_i8x16(wasm_v128_load(l0 + lo_off), idx_lo),
                        swizzle_i8x16(wasm_v128_load(l0 + hi_off), idx_hi));
                    a0_lo = wasm_i16x8_add(a0_lo, wasm_i16x8_extend_low_i8x16(s0));
                    a0_hi = wasm_i16x8_add(a0_hi, wasm_i16x8_extend_high_i8x16(s0));

                    v128_t s1 = wasm_i8x16_add(
                        swizzle_i8x16(wasm_v128_load(l1 + lo_off), idx_lo),
                        swizzle_i8x16(wasm_v128_load(l1 + hi_off), idx_hi));
                    a1_lo = wasm_i16x8_add(a1_lo, wasm_i16x8_extend_low_i8x16(s1));
                    a1_hi = wasm_i16x8_add(a1_hi, wasm_i16x8_extend_high_i8x16(s1));

                    v128_t s2 = wasm_i8x16_add(
                        swizzle_i8x16(wasm_v128_load(l2 + lo_off), idx_lo),
                        swizzle_i8x16(wasm_v128_load(l2 + hi_off), idx_hi));
                    a2_lo = wasm_i16x8_add(a2_lo, wasm_i16x8_extend_low_i8x16(s2));
                    a2_hi = wasm_i16x8_add(a2_hi, wasm_i16x8_extend_high_i8x16(s2));

                    v128_t s3 = wasm_i8x16_add(
                        swizzle_i8x16(wasm_v128_load(l3 + lo_off), idx_lo),
                        swizzle_i8x16(wasm_v128_load(l3 + hi_off), idx_hi));
                    a3_lo = wasm_i16x8_add(a3_lo, wasm_i16x8_extend_low_i8x16(s3));
                    a3_hi = wasm_i16x8_add(a3_hi, wasm_i16x8_extend_high_i8x16(s3));
                }
                acc32[0][0] = wasm_i32x4_add(acc32[0][0], wasm_i32x4_extend_low_i16x8(a0_lo));
                acc32[0][1] = wasm_i32x4_add(acc32[0][1], wasm_i32x4_extend_high_i16x8(a0_lo));
                acc32[0][2] = wasm_i32x4_add(acc32[0][2], wasm_i32x4_extend_low_i16x8(a0_hi));
                acc32[0][3] = wasm_i32x4_add(acc32[0][3], wasm_i32x4_extend_high_i16x8(a0_hi));

                acc32[1][0] = wasm_i32x4_add(acc32[1][0], wasm_i32x4_extend_low_i16x8(a1_lo));
                acc32[1][1] = wasm_i32x4_add(acc32[1][1], wasm_i32x4_extend_high_i16x8(a1_lo));
                acc32[1][2] = wasm_i32x4_add(acc32[1][2], wasm_i32x4_extend_low_i16x8(a1_hi));
                acc32[1][3] = wasm_i32x4_add(acc32[1][3], wasm_i32x4_extend_high_i16x8(a1_hi));

                acc32[2][0] = wasm_i32x4_add(acc32[2][0], wasm_i32x4_extend_low_i16x8(a2_lo));
                acc32[2][1] = wasm_i32x4_add(acc32[2][1], wasm_i32x4_extend_high_i16x8(a2_lo));
                acc32[2][2] = wasm_i32x4_add(acc32[2][2], wasm_i32x4_extend_low_i16x8(a2_hi));
                acc32[2][3] = wasm_i32x4_add(acc32[2][3], wasm_i32x4_extend_high_i16x8(a2_hi));

                acc32[3][0] = wasm_i32x4_add(acc32[3][0], wasm_i32x4_extend_low_i16x8(a3_lo));
                acc32[3][1] = wasm_i32x4_add(acc32[3][1], wasm_i32x4_extend_high_i16x8(a3_lo));
                acc32[3][2] = wasm_i32x4_add(acc32[3][2], wasm_i32x4_extend_low_i16x8(a3_hi));
                acc32[3][3] = wasm_i32x4_add(acc32[3][3], wasm_i32x4_extend_high_i16x8(a3_hi));
            }

            if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                for (uint32_t r = 0; r < 4u; ++r) {
                    int32_t* dst = raw_i32_opt + static_cast<size_t>(m + r) * N + n0;
                    for (uint32_t c = 0; c < 4u; ++c) wasm_v128_store(dst + c * 4u, acc32[r][c]);
                }
            }
            if (C) {
                v128_t sw0 = wasm_v128_load(s_w + n0 + 0u);
                v128_t sw1 = wasm_v128_load(s_w + n0 + 4u);
                v128_t sw2 = wasm_v128_load(s_w + n0 + 8u);
                v128_t sw3 = wasm_v128_load(s_w + n0 + 12u);
                v128_t bv0 = bias ? wasm_v128_load(bias + n0 + 0u)  : wasm_f32x4_splat(0.0f);
                v128_t bv1 = bias ? wasm_v128_load(bias + n0 + 4u)  : wasm_f32x4_splat(0.0f);
                v128_t bv2 = bias ? wasm_v128_load(bias + n0 + 8u)  : wasm_f32x4_splat(0.0f);
                v128_t bv3 = bias ? wasm_v128_load(bias + n0 + 12u) : wasm_f32x4_splat(0.0f);
                for (uint32_t r = 0; r < 4u; ++r) {
                    v128_t sx = wasm_f32x4_splat(s_x[m + r]);
                    float* dst = C + static_cast<size_t>(m + r) * N + n0;
                    wasm_v128_store(dst + 0u,  fma_f32x4(wasm_f32x4_convert_i32x4(acc32[r][0]), wasm_f32x4_mul(sw0, sx), bv0));
                    wasm_v128_store(dst + 4u,  fma_f32x4(wasm_f32x4_convert_i32x4(acc32[r][1]), wasm_f32x4_mul(sw1, sx), bv1));
                    wasm_v128_store(dst + 8u,  fma_f32x4(wasm_f32x4_convert_i32x4(acc32[r][2]), wasm_f32x4_mul(sw2, sx), bv2));
                    wasm_v128_store(dst + 12u, fma_f32x4(wasm_f32x4_convert_i32x4(acc32[r][3]), wasm_f32x4_mul(sw3, sx), bv3));
                }
            }
        }
    }
    for (; m < M; ++m) {
        const int8_t* l0 = lut + static_cast<size_t>(m) * pairs * 16u;
        for (uint32_t g = g_begin; g < g_end; ++g) {
            const uint32_t n0 = g * 16u;
            const uint8_t* wp_base = W_panel + static_cast<size_t>(g) * kbytes * 16u;
            v128_t acc32[4] = { wasm_i32x4_splat(0), wasm_i32x4_splat(0), wasm_i32x4_splat(0), wasm_i32x4_splat(0) };
            for (uint32_t b0 = 0; b0 < kbytes; b0 += kFlushBytes) {
                uint32_t b_end = (b0 + kFlushBytes < kbytes) ? (b0 + kFlushBytes) : kbytes;
                v128_t a0_lo = wasm_i16x8_splat(0), a0_hi = a0_lo;
                for (uint32_t b = b0; b < b_end; ++b) {
                    v128_t w = wasm_v128_load(wp_base + b * 16u);
                    v128_t idx_lo = wasm_v128_and(w, mask0f);
                    v128_t idx_hi = wasm_u8x16_shr(w, 4);
                    size_t lo_off = static_cast<size_t>(2u * b) * 16u;
                    v128_t s0 = wasm_i8x16_add(
                        swizzle_i8x16(wasm_v128_load(l0 + lo_off), idx_lo),
                        swizzle_i8x16(wasm_v128_load(l0 + lo_off + 16u), idx_hi));
                    a0_lo = wasm_i16x8_add(a0_lo, wasm_i16x8_extend_low_i8x16(s0));
                    a0_hi = wasm_i16x8_add(a0_hi, wasm_i16x8_extend_high_i8x16(s0));
                }
                acc32[0] = wasm_i32x4_add(acc32[0], wasm_i32x4_extend_low_i16x8(a0_lo));
                acc32[1] = wasm_i32x4_add(acc32[1], wasm_i32x4_extend_high_i16x8(a0_lo));
                acc32[2] = wasm_i32x4_add(acc32[2], wasm_i32x4_extend_low_i16x8(a0_hi));
                acc32[3] = wasm_i32x4_add(acc32[3], wasm_i32x4_extend_high_i16x8(a0_hi));
            }
            if (BT2I_UNLIKELY(raw_i32_opt != nullptr)) {
                int32_t* dst = raw_i32_opt + static_cast<size_t>(m) * N + n0;
                for (uint32_t c = 0; c < 4u; ++c) wasm_v128_store(dst + c * 4u, acc32[c]);
            }
            if (C) {
                v128_t sx = wasm_f32x4_splat(s_x[m]);
                float* dst = C + static_cast<size_t>(m) * N + n0;
                for (uint32_t c = 0; c < 4u; ++c) {
                    v128_t sw = wasm_v128_load(s_w + n0 + c * 4u);
                    v128_t bv = bias ? wasm_v128_load(bias + n0 + c * 4u) : wasm_f32x4_splat(0.0f);
                    wasm_v128_store(dst + c * 4u, fma_f32x4(wasm_f32x4_convert_i32x4(acc32[c]), wasm_f32x4_mul(sw, sx), bv));
                }
            }
        }
    }
#elif defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    uint32_t m = 0;
    for (; m + 4u <= M; m += 4u) {
        const int8_t* l0 = lut + static_cast<size_t>(m + 0u) * pairs * 16u;
        const int8_t* l1 = lut + static_cast<size_t>(m + 1u) * pairs * 16u;
        const int8_t* l2 = lut + static_cast<size_t>(m + 2u) * pairs * 16u;
        const int8_t* l3 = lut + static_cast<size_t>(m + 3u) * pairs * 16u;
        for (uint32_t g = g_begin; g < g_end; ++g) {
            const uint32_t n0 = g * 16u;
            const uint8_t* wp_base = W_panel + static_cast<size_t>(g) * kbytes * 16u;
            __m128i acc32[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) acc32[r][c] = _mm_setzero_si128();
            for (uint32_t b0 = 0; b0 < kbytes; b0 += kFlushBytes) {
                uint32_t b_end = (b0 + kFlushBytes < kbytes) ? (b0 + kFlushBytes) : kbytes;
                __m128i a0_lo = _mm_setzero_si128(), a0_hi = a0_lo;
                __m128i a1_lo = a0_lo, a1_hi = a0_lo;
                __m128i a2_lo = a0_lo, a2_hi = a0_lo;
                __m128i a3_lo = a0_lo, a3_hi = a0_lo;
                for (uint32_t b = b0; b < b_end; ++b) {
                    __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp_base + b * 16u));
                    __m128i idx_lo = _mm_and_si128(w, mask0f);
                    __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(w, 4), mask0f);
                    size_t lo_off = static_cast<size_t>(2u * b) * 16u;
                    auto accum = [&](const int8_t* lptr, __m128i& alo, __m128i& ahi) {
                        __m128i t0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lptr + lo_off)), idx_lo);
                        __m128i t1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lptr + lo_off + 16u)), idx_hi);
                        __m128i s = _mm_add_epi8(t0, t1);
                        alo = _mm_add_epi16(alo, _mm_cvtepi8_epi16(s));
                        ahi = _mm_add_epi16(ahi, _mm_cvtepi8_epi16(_mm_srli_si128(s, 8)));
                    };
                    accum(l0, a0_lo, a0_hi);
                    accum(l1, a1_lo, a1_hi);
                    accum(l2, a2_lo, a2_hi);
                    accum(l3, a3_lo, a3_hi);
                }
                auto flush = [&](int r, __m128i alo, __m128i ahi) {
                    acc32[r][0] = _mm_add_epi32(acc32[r][0], _mm_cvtepi16_epi32(alo));
                    acc32[r][1] = _mm_add_epi32(acc32[r][1], _mm_cvtepi16_epi32(_mm_srli_si128(alo, 8)));
                    acc32[r][2] = _mm_add_epi32(acc32[r][2], _mm_cvtepi16_epi32(ahi));
                    acc32[r][3] = _mm_add_epi32(acc32[r][3], _mm_cvtepi16_epi32(_mm_srli_si128(ahi, 8)));
                };
                flush(0, a0_lo, a0_hi);
                flush(1, a1_lo, a1_hi);
                flush(2, a2_lo, a2_hi);
                flush(3, a3_lo, a3_hi);
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                if (raw_i32_opt) {
                    int32_t* dst = raw_i32_opt + static_cast<size_t>(m + r) * N + n0;
                    for (uint32_t c = 0; c < 4u; ++c) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c * 4u), acc32[r][c]);
                }
                if (C) {
                    __m128 sx = _mm_set1_ps(s_x[m + r]);
                    float* dst = C + static_cast<size_t>(m + r) * N + n0;
                    for (uint32_t c = 0; c < 4u; ++c) {
                        __m128 sw = _mm_loadu_ps(s_w + n0 + c * 4u);
                        __m128 bv = bias ? _mm_loadu_ps(bias + n0 + c * 4u) : _mm_setzero_ps();
                        _mm_storeu_ps(dst + c * 4u, _mm_fmadd_ps(_mm_cvtepi32_ps(acc32[r][c]), _mm_mul_ps(sw, sx), bv));
                    }
                }
            }
        }
    }
    for (; m < M; ++m) {
        const int8_t* l0 = lut + static_cast<size_t>(m) * pairs * 16u;
        for (uint32_t g = g_begin; g < g_end; ++g) {
            const uint32_t n0 = g * 16u;
            const uint8_t* wp_base = W_panel + static_cast<size_t>(g) * kbytes * 16u;
            __m128i acc32[4] = { _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128() };
            for (uint32_t b0 = 0; b0 < kbytes; b0 += kFlushBytes) {
                uint32_t b_end = (b0 + kFlushBytes < kbytes) ? (b0 + kFlushBytes) : kbytes;
                __m128i alo = _mm_setzero_si128(), ahi = alo;
                for (uint32_t b = b0; b < b_end; ++b) {
                    __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp_base + b * 16u));
                    __m128i idx_lo = _mm_and_si128(w, mask0f);
                    __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(w, 4), mask0f);
                    size_t lo_off = static_cast<size_t>(2u * b) * 16u;
                    __m128i t0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l0 + lo_off)), idx_lo);
                    __m128i t1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l0 + lo_off + 16u)), idx_hi);
                    __m128i s = _mm_add_epi8(t0, t1);
                    alo = _mm_add_epi16(alo, _mm_cvtepi8_epi16(s));
                    ahi = _mm_add_epi16(ahi, _mm_cvtepi8_epi16(_mm_srli_si128(s, 8)));
                }
                acc32[0] = _mm_add_epi32(acc32[0], _mm_cvtepi16_epi32(alo));
                acc32[1] = _mm_add_epi32(acc32[1], _mm_cvtepi16_epi32(_mm_srli_si128(alo, 8)));
                acc32[2] = _mm_add_epi32(acc32[2], _mm_cvtepi16_epi32(ahi));
                acc32[3] = _mm_add_epi32(acc32[3], _mm_cvtepi16_epi32(_mm_srli_si128(ahi, 8)));
            }
            if (raw_i32_opt) {
                int32_t* dst = raw_i32_opt + static_cast<size_t>(m) * N + n0;
                for (uint32_t c = 0; c < 4u; ++c) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c * 4u), acc32[c]);
            }
            if (C) {
                __m128 sx = _mm_set1_ps(s_x[m]);
                float* dst = C + static_cast<size_t>(m) * N + n0;
                for (uint32_t c = 0; c < 4u; ++c) {
                    __m128 sw = _mm_loadu_ps(s_w + n0 + c * 4u);
                    __m128 bv = bias ? _mm_loadu_ps(bias + n0 + c * 4u) : _mm_setzero_ps();
                    _mm_storeu_ps(dst + c * 4u, _mm_fmadd_ps(_mm_cvtepi32_ps(acc32[c]), _mm_mul_ps(sw, sx), bv));
                }
            }
        }
    }
#else
    for (uint32_t g = g_begin; g < g_end; ++g) {
        const uint32_t n0 = g * 16u;
        const uint8_t* wp_base = W_panel + static_cast<size_t>(g) * kbytes * 16u;
        for (uint32_t m = 0; m < M; ++m) {
            const int8_t* l0 = lut + static_cast<size_t>(m) * pairs * 16u;
            for (uint32_t r = 0; r < 16u; ++r) {
                int32_t acc = 0;
                for (uint32_t b = 0; b < kbytes; ++b) {
                    uint8_t byte = wp_base[b * 16u + r];
                    acc += int32_t(l0[(2u * b) * 16u + (byte & 0x0Fu)]);
                    acc += int32_t(l0[(2u * b + 1u) * 16u + (byte >> 4)]);
                }
                if (raw_i32_opt) raw_i32_opt[static_cast<size_t>(m) * N + n0 + r] = acc;
                if (C) C[static_cast<size_t>(m) * N + n0 + r] =
                    static_cast<float>(acc) * (s_w[n0 + r] * s_x[m]) + (bias ? bias[n0 + r] : 0.0f);
            }
        }
    }
#endif
}

inline void gemm_ternary_lut(
    const int8_t* lut, const float* s_x,
    const uint8_t* W_panel, const float* s_w, const float* bias,
    float* C, uint32_t M, uint32_t N, uint32_t K, ThreadPool* pool = nullptr, int32_t* raw_i32_opt = nullptr)
{
    uint32_t nb = N / 16u;
    if (pool && pool->num_threads() > 1 && nb >= 4u) {
        pool->for_each(nb, 2, [&](uint32_t, uint32_t b, uint32_t e) {
            gemm_ternary_lut_range(lut, s_x, W_panel, s_w, bias, C, M, N, K, b, e, raw_i32_opt);
        });
    } else {
        gemm_ternary_lut_range(lut, s_x, W_panel, s_w, bias, C, M, N, K, 0, nb, raw_i32_opt);
    }
}

// =============================================================================
// SVDQuant Low-Rank FP32 Residual Branch: Y[M, N] += (X[M, K] * V^T[K, r]) * U^T[r, N]
// =============================================================================
inline void add_lowrank_residual_f32(
    const float* X, const float* lr_v, const float* lr_u_t,
    float* Y, uint32_t M, uint32_t N, uint32_t K, uint32_t rank,
    Arena& scratch, ThreadPool* pool = nullptr)
{
    if (rank == 0u || !lr_v || !lr_u_t || M == 0u) return;
    ArenaScope scope(scratch);
    float* T = scratch.alloc<float>(static_cast<size_t>(M) * rank);
    if (!T) return;

    auto worker = [&](uint32_t, uint32_t mb, uint32_t me) {
        for (uint32_t m = mb; m < me; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            float* tr = T + static_cast<size_t>(m) * rank;
            for (uint32_t r = 0; r < rank; ++r) {
                const float* vr = lr_v + static_cast<size_t>(r) * K;
                float dot = 0.0f;
                uint32_t k = 0;
#if BT2I_WASM
                v128_t vs = wasm_f32x4_splat(0.0f);
                for (; k + 4u <= K; k += 4u) {
                    vs = fma_f32x4(wasm_v128_load(xr + k), wasm_v128_load(vr + k), vs);
                }
                dot = hsum_f32x4(vs);
#elif defined(__AVX2__)
                __m256 vs = _mm256_setzero_ps();
                for (; k + 8u <= K; k += 8u) {
                    vs = _mm256_fmadd_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(vr + k), vs);
                }
                dot = hsum_m256(vs);
#endif
                for (; k < K; ++k) dot += xr[k] * vr[k];
                tr[r] = dot;
            }
            float* yr = Y + static_cast<size_t>(m) * N;
            for (uint32_t r = 0; r < rank; ++r) {
                float tv = tr[r];
                const float* ur = lr_u_t + static_cast<size_t>(r) * N;
                uint32_t n = 0;
#if BT2I_WASM
                v128_t vt = wasm_f32x4_splat(tv);
                for (; n + 4u <= N; n += 4u) {
                    wasm_v128_store(yr + n, fma_f32x4(vt, wasm_v128_load(ur + n), wasm_v128_load(yr + n)));
                }
#elif defined(__AVX2__)
                __m256 vt = _mm256_set1_ps(tv);
                for (; n + 8u <= N; n += 8u) {
                    _mm256_storeu_ps(yr + n, _mm256_fmadd_ps(vt, _mm256_loadu_ps(ur + n), _mm256_loadu_ps(yr + n)));
                }
#endif
                for (; n < N; ++n) yr[n] += tv * ur[n];
            }
        }
    };

    if (pool && pool->num_threads() > 1 && M >= 16u) {
        pool->for_each(M, 8, worker);
    } else {
        worker(0, 0, M);
    }
}

// =============================================================================
// Unified PackedLinear Dispatch (handles FP32/W8A7/Ternary/W4 + optional FWHT + SVDQuant)
// =============================================================================
inline void linear_forward(
    const PackedLinear& lin, const float* X, float* Y, uint32_t M,
    PrecisionTier tier, Arena& scratch, ThreadPool* pool = nullptr, float act_clip = 0.0f)
{
    const uint32_t N = lin.N;
    const uint32_t K = lin.K;

    if (lin.dtype == DType::FP32) {
        if (tier == PrecisionTier::FP32_SCALAR) {
            gemm_f32_scalar(X, lin.w_f32, lin.bias, Y, M, N, K, pool);
        } else {
            gemm_f32_simd(X, lin.w_f32, lin.w_panel_f32, lin.bias, Y, M, N, K, pool);
        }
        if (lin.lr_rank > 0u && lin.lr_v && lin.lr_u_t) {
            add_lowrank_residual_f32(X, lin.lr_v, lin.lr_u_t, Y, M, N, K, lin.lr_rank, scratch, pool);
        }
        return;
    }

    ArenaScope scope(scratch);
    const float* X_in = X;
    if (lin.fwht) {
        float* X_rot = scratch.alloc<float>(static_cast<size_t>(M) * K);
        mem_copy(X_rot, X, static_cast<size_t>(M) * K * sizeof(float));
        if (pool && pool->num_threads() > 1 && M >= 8u) {
            pool->for_each(M, 4, [&](uint32_t, uint32_t mb, uint32_t me) {
                quant::fwht_rows(X_rot + static_cast<size_t>(mb) * K, me - mb, K);
            });
        } else {
            quant::fwht_rows(X_rot, M, K);
        }
        X_in = X_rot;
    }

    if (lin.dtype == DType::W8A7_PACKED) {
        int8_t* u = scratch.alloc<int8_t>(static_cast<size_t>(M) * K);
        float* sx = scratch.alloc<float>(M);
        if (pool && pool->num_threads() > 1 && M >= 16u) {
            pool->for_each(M, 8, [&](uint32_t, uint32_t mb, uint32_t me) {
                for (uint32_t m = mb; m < me; ++m)
                    sx[m] = quant::quantize_act_i7_row(X_in + static_cast<size_t>(m) * K, u + static_cast<size_t>(m) * K, K, act_clip);
            });
        } else {
            for (uint32_t m = 0; m < M; ++m)
                sx[m] = quant::quantize_act_i7_row(X_in + static_cast<size_t>(m) * K, u + static_cast<size_t>(m) * K, K, act_clip);
        }
        gemm_w8a7(u, sx, lin.w_i8, lin.w_scale, lin.w_sum, lin.bias, Y, M, N, K, pool);
    } else if (lin.dtype == DType::TERNARY_LUT) {
        size_t lut_bytes = static_cast<size_t>(M) * (K / 2u) * 16u;
        int8_t* lut = scratch.alloc<int8_t>(lut_bytes);
        float* sx = scratch.alloc<float>(M);
        if (pool && pool->num_threads() > 1 && M >= 8u) {
            pool->for_each(M, 4, [&](uint32_t, uint32_t mb, uint32_t me) {
                for (uint32_t m = mb; m < me; ++m)
                    sx[m] = quant::build_ternary_lut_row(X_in + static_cast<size_t>(m) * K, lut + static_cast<size_t>(m) * (K / 2u) * 16u, K, act_clip);
            });
        } else {
            for (uint32_t m = 0; m < M; ++m)
                sx[m] = quant::build_ternary_lut_row(X_in + static_cast<size_t>(m) * K, lut + static_cast<size_t>(m) * (K / 2u) * 16u, K, act_clip);
        }
        gemm_ternary_lut(lut, sx, lin.w_tern, lin.w_scale, lin.bias, Y, M, N, K, pool);
    } else if (lin.dtype == DType::W4_PACKED) {
        gemm_w4_fp32_dequant(X_in, lin.w_u4, lin.w_scale, lin.bias, Y, M, N, K, pool);
    }
    if (lin.lr_rank > 0u && lin.lr_v && lin.lr_u_t) {
        add_lowrank_residual_f32(X_in, lin.lr_v, lin.lr_u_t, Y, M, N, K, lin.lr_rank, scratch, pool);
    }
}

// Fast variant accepting pre-quantized W8A7 or pre-built Ternary LUT activations
// so callers (e.g. QKV projections or FFN gate+up sharing input X) quantize X ONCE!
inline void linear_forward_prequant_w8a7(
    const PackedLinear& lin, const int8_t* u_i7, const float* s_x,
    float* Y, uint32_t M, ThreadPool* pool = nullptr)
{
    gemm_w8a7(u_i7, s_x, lin.w_i8, lin.w_scale, lin.w_sum, lin.bias, Y, M, lin.N, lin.K, pool);
}

inline void linear_forward_prequant_ternary(
    const PackedLinear& lin, const int8_t* lut, const float* s_x,
    float* Y, uint32_t M, ThreadPool* pool = nullptr)
{
    gemm_ternary_lut(lut, s_x, lin.w_tern, lin.w_scale, lin.bias, Y, M, lin.N, lin.K, pool);
}

// =============================================================================
// Elementwise / Norm / Modulation / RoPE-2D / SwiGLU Primitives
// =============================================================================
inline void rmsnorm_f32(const float* X, const float* gamma, float* Y,
                        uint32_t M, uint32_t D, float eps = 1e-6f)
{
    for (uint32_t m = 0; m < M; ++m) {
        const float* x = X + static_cast<size_t>(m) * D;
        float* y = Y + static_cast<size_t>(m) * D;
        float ss = 0.0f;
        uint32_t d = 0;
#if BT2I_WASM
        v128_t vs = wasm_f32x4_splat(0.0f);
        for (; d + 4u <= D; d += 4u) {
            v128_t v = wasm_v128_load(x + d);
            vs = fma_f32x4(v, v, vs);
        }
        ss = hsum_f32x4(vs);
#elif defined(__AVX2__)
        __m256 vs = _mm256_setzero_ps();
        for (; d + 8u <= D; d += 8u) {
            __m256 v = _mm256_loadu_ps(x + d);
            vs = _mm256_fmadd_ps(v, v, vs);
        }
        ss = hsum_m256(vs);
#endif
        for (; d < D; ++d) ss += x[d] * x[d];
        float inv_rms = math::rsqrtf(ss / static_cast<float>(D) + eps);
        d = 0;
#if BT2I_WASM
        v128_t vr = wasm_f32x4_splat(inv_rms);
        if (gamma) {
            for (; d + 4u <= D; d += 4u) {
                wasm_v128_store(y + d, wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(x + d), vr), wasm_v128_load(gamma + d)));
            }
        } else {
            for (; d + 4u <= D; d += 4u) {
                wasm_v128_store(y + d, wasm_f32x4_mul(wasm_v128_load(x + d), vr));
            }
        }
#elif defined(__AVX2__)
        __m256 vr = _mm256_set1_ps(inv_rms);
        if (gamma) {
            for (; d + 8u <= D; d += 8u) {
                _mm256_storeu_ps(y + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + d), vr), _mm256_loadu_ps(gamma + d)));
            }
        } else {
            for (; d + 8u <= D; d += 8u) {
                _mm256_storeu_ps(y + d, _mm256_mul_ps(_mm256_loadu_ps(x + d), vr));
            }
        }
#endif
        for (; d < D; ++d) y[d] = x[d] * inv_rms * (gamma ? gamma[d] : 1.0f);
    }
}

// Fused RMSNorm + AdaLN modulation: y = rmsnorm(x) * (1 + scale) + shift
inline void adaln_rmsnorm_f32(const float* X, const float* shift, const float* scale,
                              float* Y, uint32_t M, uint32_t D, float eps = 1e-6f)
{
    for (uint32_t m = 0; m < M; ++m) {
        const float* x = X + static_cast<size_t>(m) * D;
        float* y = Y + static_cast<size_t>(m) * D;
        float ss = 0.0f;
        for (uint32_t d = 0; d < D; ++d) ss += x[d] * x[d];
        float inv_rms = math::rsqrtf(ss / static_cast<float>(D) + eps);
        uint32_t d = 0;
#if BT2I_WASM
        v128_t vr = wasm_f32x4_splat(inv_rms);
        v128_t v1 = wasm_f32x4_splat(1.0f);
        for (; d + 4u <= D; d += 4u) {
            v128_t xn = wasm_f32x4_mul(wasm_v128_load(x + d), vr);
            v128_t sc = wasm_f32x4_add(v1, wasm_v128_load(scale + d));
            wasm_v128_store(y + d, fma_f32x4(xn, sc, wasm_v128_load(shift + d)));
        }
#elif defined(__AVX2__)
        __m256 vr = _mm256_set1_ps(inv_rms);
        __m256 v1 = _mm256_set1_ps(1.0f);
        for (; d + 8u <= D; d += 8u) {
            __m256 xn = _mm256_mul_ps(_mm256_loadu_ps(x + d), vr);
            __m256 sc = _mm256_add_ps(v1, _mm256_loadu_ps(scale + d));
            _mm256_storeu_ps(y + d, _mm256_fmadd_ps(xn, sc, _mm256_loadu_ps(shift + d)));
        }
#endif
        for (; d < D; ++d) y[d] = (x[d] * inv_rms) * (1.0f + scale[d]) + shift[d];
    }
}

inline void residual_gate_add(float* X, const float* delta, const float* gate, uint32_t M, uint32_t D) {
    for (uint32_t m = 0; m < M; ++m) {
        float* x = X + static_cast<size_t>(m) * D;
        const float* dptr = delta + static_cast<size_t>(m) * D;
        uint32_t d = 0;
#if BT2I_WASM
        for (; d + 4u <= D; d += 4u) {
            wasm_v128_store(x + d, fma_f32x4(wasm_v128_load(dptr + d), wasm_v128_load(gate + d), wasm_v128_load(x + d)));
        }
#elif defined(__AVX2__)
        for (; d + 8u <= D; d += 8u) {
            _mm256_storeu_ps(x + d, _mm256_fmadd_ps(_mm256_loadu_ps(dptr + d), _mm256_loadu_ps(gate + d), _mm256_loadu_ps(x + d)));
        }
#endif
        for (; d < D; ++d) x[d] += dptr[d] * gate[d];
    }
}

inline void residual_add(float* X, const float* delta, uint32_t count) {
    uint32_t i = 0;
#if BT2I_WASM
    for (; i + 4u <= count; i += 4u) {
        wasm_v128_store(X + i, wasm_f32x4_add(wasm_v128_load(X + i), wasm_v128_load(delta + i)));
    }
#elif defined(__AVX2__)
    for (; i + 8u <= count; i += 8u) {
        _mm256_storeu_ps(X + i, _mm256_add_ps(_mm256_loadu_ps(X + i), _mm256_loadu_ps(delta + i)));
    }
#endif
    for (; i < count; ++i) X[i] += delta[i];
}

inline void swiglu_f32(const float* gate, const float* up, float* out, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        out[i] = math::silu(gate[i]) * up[i];
    }
}

inline void silu_inplace(float* x, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) x[i] = math::silu(x[i]);
}

// In-place 2D Rotary Position Embedding on Q or K shaped [H*W, n_heads, head_dim].
// First half of head_dim encodes Y position, second half encodes X position.
// Precomputes (cos, sin) frequency table ONCE per call (stack-allocated for qtr <= 64)
// so zero exp2f/sincosf calls run per head!
inline void rope_2d_inplace(float* T, uint32_t H, uint32_t W, uint32_t n_heads, uint32_t head_dim) {
    uint32_t half = head_dim / 2u;   // Y dims vs X dims
    uint32_t qtr  = half / 2u;       // sin/cos pairs per axis
    if (qtr == 0u || qtr > 64u) return;
    uint32_t D = n_heads * head_dim;

    float freqs[64];
    for (uint32_t i = 0; i < qtr; ++i) {
        freqs[i] = math::exp2f(-13.287712f * (static_cast<float>(i) / static_cast<float>(qtr)));
    }
    float cos_y[32 * 64], sin_y[32 * 64]; // Supports H <= 32
    float cos_x[32 * 64], sin_x[32 * 64]; // Supports W <= 32
    if (BT2I_LIKELY(H <= 32u && W <= 32u)) {
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t i = 0; i < qtr; ++i) {
                math::sincosf(static_cast<float>(y) * freqs[i], &sin_y[y * qtr + i], &cos_y[y * qtr + i]);
            }
        }
        for (uint32_t x = 0; x < W; ++x) {
            for (uint32_t i = 0; i < qtr; ++i) {
                math::sincosf(static_cast<float>(x) * freqs[i], &sin_x[x * qtr + i], &cos_x[x * qtr + i]);
            }
        }
        for (uint32_t y = 0; y < H; ++y) {
            const float* cy = cos_y + y * qtr;
            const float* sy = sin_y + y * qtr;
            for (uint32_t x = 0; x < W; ++x) {
                const float* cx = cos_x + x * qtr;
                const float* sx = sin_x + x * qtr;
                float* tok_ptr = T + static_cast<size_t>(y * W + x) * D;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    float* v = tok_ptr + h * head_dim;
                    for (uint32_t i = 0; i < qtr; ++i) {
                        float a = v[2u * i + 0u], b = v[2u * i + 1u];
                        v[2u * i + 0u] = a * cy[i] - b * sy[i];
                        v[2u * i + 1u] = a * sy[i] + b * cy[i];
                    }
                    for (uint32_t i = 0; i < qtr; ++i) {
                        float a = v[half + 2u * i + 0u], b = v[half + 2u * i + 1u];
                        v[half + 2u * i + 0u] = a * cx[i] - b * sx[i];
                        v[half + 2u * i + 1u] = a * sx[i] + b * cx[i];
                    }
                }
            }
        }
        return;
    }

    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            float* tok_ptr = T + static_cast<size_t>(y * W + x) * D;
            for (uint32_t i = 0; i < qtr; ++i) {
                float sy, cy, sx, cx;
                math::sincosf(static_cast<float>(y) * freqs[i], &sy, &cy);
                math::sincosf(static_cast<float>(x) * freqs[i], &sx, &cx);
                for (uint32_t h = 0; h < n_heads; ++h) {
                    float* v = tok_ptr + h * head_dim;
                    float a = v[2u * i + 0u], b = v[2u * i + 1u];
                    v[2u * i + 0u] = a * cy - b * sy;
                    v[2u * i + 1u] = a * sy + b * cy;
                    float a2 = v[half + 2u * i + 0u], b2 = v[half + 2u * i + 1u];
                    v[half + 2u * i + 0u] = a2 * cx - b2 * sx;
                    v[half + 2u * i + 1u] = a2 * sx + b2 * cx;
                }
            }
        }
    }
}

// =============================================================================
// Attention: Naive Materialized N x N (Baseline) vs Cache-Tiled Flash CPU Attn
// Shapes: Q[Nq, D], K[Nk, D], V[Nk, D], O[Nq, D], D = n_heads * head_dim
// =============================================================================
inline void attention_naive_f32(
    const float* Q, const float* K, const float* V, float* O,
    uint32_t Nq, uint32_t Nk, uint32_t n_heads, uint32_t head_dim, Arena& scratch)
{
    ArenaScope scope(scratch);
    const uint32_t D = n_heads * head_dim;
    const float scale = math::rsqrtf(static_cast<float>(head_dim));
    // Deliberately materializes full [Nq, Nk] score matrix per head (cache thrasher at large N!)
    float* scores = scratch.alloc<float>(static_cast<size_t>(Nq) * Nk);
    if (!scores) return;

    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t hoff = h * head_dim;
        for (uint32_t i = 0; i < Nq; ++i) {
            const float* q = Q + static_cast<size_t>(i) * D + hoff;
            float* srow = scores + static_cast<size_t>(i) * Nk;
            float mx = -1e30f;
            for (uint32_t j = 0; j < Nk; ++j) {
                const float* k = K + static_cast<size_t>(j) * D + hoff;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                float v = dot * scale;
                srow[j] = v;
                if (v > mx) mx = v;
            }
            float l = 0.0f;
            for (uint32_t j = 0; j < Nk; ++j) {
                float p = math::expf(srow[j] - mx);
                srow[j] = p;
                l += p;
            }
            float inv_l = 1.0f / l;
            for (uint32_t j = 0; j < Nk; ++j) srow[j] *= inv_l;
        }
        for (uint32_t i = 0; i < Nq; ++i) {
            const float* srow = scores + static_cast<size_t>(i) * Nk;
            float* o = O + static_cast<size_t>(i) * D + hoff;
            for (uint32_t d = 0; d < head_dim; ++d) o[d] = 0.0f;
            for (uint32_t j = 0; j < Nk; ++j) {
                float p = srow[j];
                const float* v = V + static_cast<size_t>(j) * D + hoff;
                for (uint32_t d = 0; d < head_dim; ++d) o[d] += p * v[d];
            }
        }
    }
}

// Cache-tiled online-softmax Flash CPU Attention (zero N x N allocation!)
// Tiled Bc=32 keeps scores completely in L1 registers/stack. Parallelized across (head, q_tile).
inline void attention_flash_tiled_f32(
    const float* Q, const float* K, const float* V, float* O,
    uint32_t Nq, uint32_t Nk, uint32_t n_heads, uint32_t head_dim, ThreadPool* pool = nullptr)
{
    constexpr uint32_t Br = 16u;
    constexpr uint32_t Bc = 32u;
    const uint32_t D = n_heads * head_dim;
    const float scale_log2 = math::rsqrtf(static_cast<float>(head_dim)) * math::kInvLn2;
    const uint32_t q_tiles = (Nq + Br - 1u) / Br;
    const uint32_t total_jobs = n_heads * q_tiles;

    auto run_job = [&](uint32_t, uint32_t j_begin, uint32_t j_end) {
        // L1-resident scratch (for head_dim <= 160: supports SDXS C=1280, 8 heads x 160)
        constexpr uint32_t MAX_FAST_HD = 160u;
        float acc_all[Br * MAX_FAST_HD];
        float m_all[Br], l_all[Br];
        float k_tile[Bc * MAX_FAST_HD];
        float v_tile[Bc * MAX_FAST_HD];
        float scores[Bc];
        float probs[Bc];

        // Fallback if head_dim > 160
        if (BT2I_UNLIKELY(head_dim > MAX_FAST_HD)) {
            float acc_buf[256];
            for (uint32_t job = j_begin; job < j_end; ++job) {
                uint32_t h = job / q_tiles, qt = job % q_tiles;
                uint32_t i0 = qt * Br, i1 = (i0 + Br < Nq) ? (i0 + Br) : Nq, hoff = h * head_dim;
                for (uint32_t i = i0; i < i1; ++i) {
                    const float* q = Q + static_cast<size_t>(i) * D + hoff;
                    for (uint32_t d = 0; d < head_dim; ++d) acc_buf[d] = 0.0f;
                    float m_i = -1e30f, l_i = 0.0f;
                    for (uint32_t c0 = 0; c0 < Nk; c0 += Bc) {
                        uint32_t c_len = (c0 + Bc < Nk) ? Bc : (Nk - c0);
                        float m_ij = -1e30f;
                        for (uint32_t j = 0; j < c_len; ++j) {
                            const float* k = K + static_cast<size_t>(c0 + j) * D + hoff;
                            float dot = 0.0f;
                            for (uint32_t d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                            scores[j] = dot * scale_log2; if (scores[j] > m_ij) m_ij = scores[j];
                        }
                        if (m_ij > m_i) {
                            float alpha = math::exp2f(m_i - m_ij); l_i *= alpha;
                            for (uint32_t d = 0; d < head_dim; ++d) acc_buf[d] *= alpha;
                            m_i = m_ij;
                        }
                        for (uint32_t j = 0; j < c_len; ++j) {
                            float p = math::exp2f(scores[j] - m_i); l_i += p;
                            const float* v = V + static_cast<size_t>(c0 + j) * D + hoff;
                            for (uint32_t d = 0; d < head_dim; ++d) acc_buf[d] += p * v[d];
                        }
                    }
                    float inv_l = 1.0f / l_i;
                    float* o = O + static_cast<size_t>(i) * D + hoff;
                    for (uint32_t d = 0; d < head_dim; ++d) o[d] = acc_buf[d] * inv_l;
                }
            }
            return;
        }

        for (uint32_t job = j_begin; job < j_end; ++job) {
            uint32_t h = job / q_tiles;
            uint32_t qt = job % q_tiles;
            uint32_t i0 = qt * Br;
            uint32_t r_len = (i0 + Br < Nq) ? Br : (Nq - i0);
            uint32_t hoff = h * head_dim;

            mem_zero(acc_all, static_cast<size_t>(r_len) * head_dim * sizeof(float));
            for (uint32_t r = 0; r < r_len; ++r) { m_all[r] = -1e30f; l_all[r] = 0.0f; }

            for (uint32_t c0 = 0; c0 < Nk; c0 += Bc) {
                uint32_t c_len = (c0 + Bc < Nk) ? Bc : (Nk - c0);
                // Pack K & V tile ONCE into contiguous L1 arrays (eliminates 16x strided DRAM/TLB hits!)
                for (uint32_t j = 0; j < c_len; ++j) {
                    const float* ks = K + static_cast<size_t>(c0 + j) * D + hoff;
                    const float* vs = V + static_cast<size_t>(c0 + j) * D + hoff;
                    mem_copy(k_tile + j * head_dim, ks, head_dim * sizeof(float));
                    mem_copy(v_tile + j * head_dim, vs, head_dim * sizeof(float));
                }

                for (uint32_t r = 0; r < r_len; ++r) {
                    const float* q = Q + static_cast<size_t>(i0 + r) * D + hoff;
                    float* acc_buf = acc_all + r * head_dim;
                    float m_i = m_all[r];
                    float l_i = l_all[r];
                    float m_ij = -1e30f;

                    for (uint32_t j = 0; j < c_len; ++j) {
                        const float* k = k_tile + j * head_dim;
                        float dot = 0.0f;
                        uint32_t d = 0;
#if BT2I_WASM
                        v128_t vd0 = wasm_f32x4_splat(0.0f), vd1 = vd0;
                        for (; d + 8u <= head_dim; d += 8u) {
                            vd0 = fma_f32x4(wasm_v128_load(q + d),      wasm_v128_load(k + d),      vd0);
                            vd1 = fma_f32x4(wasm_v128_load(q + d + 4u), wasm_v128_load(k + d + 4u), vd1);
                        }
                        for (; d + 4u <= head_dim; d += 4u) {
                            vd0 = fma_f32x4(wasm_v128_load(q + d), wasm_v128_load(k + d), vd0);
                        }
                        dot = hsum_f32x4(wasm_f32x4_add(vd0, vd1));
#elif defined(__AVX2__)
                        __m256 vd = _mm256_setzero_ps();
                        for (; d + 8u <= head_dim; d += 8u) {
                            vd = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), vd);
                        }
                        dot = hsum_m256(vd);
#endif
                        for (; d < head_dim; ++d) dot += q[d] * k[d];
                        float s = dot * scale_log2;
                        scores[j] = s;
                        if (s > m_ij) m_ij = s;
                    }

                    float m_new = m_i > m_ij ? m_i : m_ij;
                    if (m_ij > m_i) {
                        float alpha = math::exp2f(m_i - m_new);
                        l_i *= alpha;
                        uint32_t d = 0;
#if BT2I_WASM
                        v128_t va = wasm_f32x4_splat(alpha);
                        for (; d + 4u <= head_dim; d += 4u) {
                            wasm_v128_store(acc_buf + d, wasm_f32x4_mul(wasm_v128_load(acc_buf + d), va));
                        }
#elif defined(__AVX2__)
                        __m256 va = _mm256_set1_ps(alpha);
                        for (; d + 8u <= head_dim; d += 8u) {
                            _mm256_storeu_ps(acc_buf + d, _mm256_mul_ps(_mm256_loadu_ps(acc_buf + d), va));
                        }
#endif
                        for (; d < head_dim; ++d) acc_buf[d] *= alpha;
                        m_i = m_new;
                    }

                    {
                        uint32_t j = 0;
#if BT2I_WASM
                        v128_t vm = wasm_f32x4_splat(m_new);
                        v128_t vl = wasm_f32x4_splat(0.0f);
                        for (; j + 4u <= c_len; j += 4u) {
                            v128_t pv = exp2_f32x4(wasm_f32x4_sub(wasm_v128_load(scores + j), vm));
                            wasm_v128_store(probs + j, pv);
                            vl = wasm_f32x4_add(vl, pv);
                        }
                        l_i += hsum_f32x4(vl);
#endif
                        for (; j < c_len; ++j) {
                            float p = math::exp2f(scores[j] - m_new);
                            probs[j] = p;
                            l_i += p;
                        }
                    }

                    for (uint32_t j = 0; j < c_len; ++j) {
                        float p = probs[j];
                        const float* v = v_tile + j * head_dim;
                        uint32_t d = 0;
#if BT2I_WASM
                        v128_t vp = wasm_f32x4_splat(p);
                        for (; d + 4u <= head_dim; d += 4u) {
                            wasm_v128_store(acc_buf + d, fma_f32x4(vp, wasm_v128_load(v + d), wasm_v128_load(acc_buf + d)));
                        }
#elif defined(__AVX2__)
                        __m256 vp = _mm256_set1_ps(p);
                        for (; d + 8u <= head_dim; d += 8u) {
                            _mm256_storeu_ps(acc_buf + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(v + d), _mm256_loadu_ps(acc_buf + d)));
                        }
#endif
                        for (; d < head_dim; ++d) acc_buf[d] += p * v[d];
                    }
                    m_all[r] = m_i;
                    l_all[r] = l_i;
                }
            }

            for (uint32_t r = 0; r < r_len; ++r) {
                float inv_l = 1.0f / l_all[r];
                const float* acc_buf = acc_all + r * head_dim;
                float* o = O + static_cast<size_t>(i0 + r) * D + hoff;
                uint32_t d = 0;
#if BT2I_WASM
                v128_t vil = wasm_f32x4_splat(inv_l);
                for (; d + 4u <= head_dim; d += 4u) {
                    wasm_v128_store(o + d, wasm_f32x4_mul(wasm_v128_load(acc_buf + d), vil));
                }
#elif defined(__AVX2__)
                __m256 vil = _mm256_set1_ps(inv_l);
                for (; d + 8u <= head_dim; d += 8u) {
                    _mm256_storeu_ps(o + d, _mm256_mul_ps(_mm256_loadu_ps(acc_buf + d), vil));
                }
#endif
                for (; d < head_dim; ++d) o[d] = acc_buf[d] * inv_l;
            }
        }
    };

    if (pool && pool->num_threads() > 1 && total_jobs >= 4u) {
        pool->for_each(total_jobs, 1, run_job);
    } else {
        run_job(0, 0, total_jobs);
    }
}

// =============================================================================
// Direct Depthwise 3x3 Conv2D (NHWC layout, zero im2col!) + PixelShuffle 2x2
// Input:  X[H, W, C], weights W[C, 9], bias[C]
// Output: Y[H, W, C] (same padding with zero border)
// =============================================================================
inline void depthwise_conv3x3_nhwc(
    const float* BT2I_RESTRICT X, const float* BT2I_RESTRICT W, const float* BT2I_RESTRICT bias,
    float* BT2I_RESTRICT Y, uint32_t H, uint32_t W_sz, uint32_t C, bool apply_silu = false)
{
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W_sz; ++x) {
            float* out = Y + (static_cast<size_t>(y) * W_sz + x) * C;
            for (uint32_t c = 0; c < C; ++c) out[c] = bias ? bias[c] : 0.0f;

            for (int32_t ky = -1; ky <= 1; ++ky) {
                int32_t iy = static_cast<int32_t>(y) + ky;
                if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    int32_t ix = static_cast<int32_t>(x) + kx;
                    if (ix < 0 || ix >= static_cast<int32_t>(W_sz)) continue;
                    const float* in = X + (static_cast<size_t>(iy) * W_sz + ix) * C;
                    const uint32_t kidx = static_cast<uint32_t>((ky + 1) * 3 + (kx + 1));
                    const float* w = W + static_cast<size_t>(kidx) * C; // Stored [9, C] for contiguous SIMD!
                    uint32_t c = 0;
#if BT2I_WASM
                    for (; c + 4u <= C; c += 4u) {
                        wasm_v128_store(out + c, fma_f32x4(wasm_v128_load(in + c), wasm_v128_load(w + c), wasm_v128_load(out + c)));
                    }
#elif defined(__AVX2__)
                    for (; c + 8u <= C; c += 8u) {
                        _mm256_storeu_ps(out + c, _mm256_fmadd_ps(_mm256_loadu_ps(in + c), _mm256_loadu_ps(w + c), _mm256_loadu_ps(out + c)));
                    }
#endif
                    for (; c < C; ++c) out[c] += in[c] * w[c];
                }
            }
            if (apply_silu) {
                for (uint32_t c = 0; c < C; ++c) out[c] = math::silu(out[c]);
            }
        }
    }
}

// PixelShuffle 2x2 in NHWC: [H, W, 4*C_out] -> [2*H, 2*W, C_out]
// Channel ordering: (dy*2 + dx)*C_out + c
inline void pixel_shuffle_2x_nhwc(
    const float* BT2I_RESTRICT X, float* BT2I_RESTRICT Y,
    uint32_t H, uint32_t W_sz, uint32_t C_out)
{
    uint32_t C_in = C_out * 4u;
    uint32_t W_out = W_sz * 2u;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W_sz; ++x) {
            const float* in = X + (static_cast<size_t>(y) * W_sz + x) * C_in;
            float* y00 = Y + (static_cast<size_t>(2u * y + 0u) * W_out + (2u * x + 0u)) * C_out;
            float* y01 = Y + (static_cast<size_t>(2u * y + 0u) * W_out + (2u * x + 1u)) * C_out;
            float* y10 = Y + (static_cast<size_t>(2u * y + 1u) * W_out + (2u * x + 0u)) * C_out;
            float* y11 = Y + (static_cast<size_t>(2u * y + 1u) * W_out + (2u * x + 1u)) * C_out;
            mem_copy(y00, in + 0u * C_out, C_out * sizeof(float));
            mem_copy(y01, in + 1u * C_out, C_out * sizeof(float));
            mem_copy(y10, in + 2u * C_out, C_out * sizeof(float));
            mem_copy(y11, in + 3u * C_out, C_out * sizeof(float));
        }
    }
}

// Direct RGB Conv2D 3x3 -> RGBA8888 clamp [0..255] (with tanh/sigmoid-free linear clamp)
inline void conv3x3_to_rgba(
    const float* BT2I_RESTRICT X, const float* BT2I_RESTRICT W_rgb, const float* BT2I_RESTRICT b_rgb,
    uint8_t* BT2I_RESTRICT out_rgba, uint32_t H, uint32_t W_sz, uint32_t C_in,
    uint32_t y_out_offset, uint32_t y_valid_start, uint32_t y_valid_end, uint32_t full_W)
{
    // W_rgb layout: [3, 9, C_in]
    for (uint32_t y = y_valid_start; y < y_valid_end; ++y) {
        for (uint32_t x = 0; x < W_sz; ++x) {
            float rgb[3] = { b_rgb[0], b_rgb[1], b_rgb[2] };
            for (int32_t ky = -1; ky <= 1; ++ky) {
                int32_t iy = static_cast<int32_t>(y) + ky;
                if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    int32_t ix = static_cast<int32_t>(x) + kx;
                    if (ix < 0 || ix >= static_cast<int32_t>(W_sz)) continue;
                    const float* in = X + (static_cast<size_t>(iy) * W_sz + ix) * C_in;
                    uint32_t kidx = static_cast<uint32_t>((ky + 1) * 3 + (kx + 1));
                    for (uint32_t oc = 0; oc < 3u; ++oc) {
                        const float* w = W_rgb + (static_cast<size_t>(oc) * 9u + kidx) * C_in;
                        float s = 0.0f;
                        for (uint32_t c = 0; c < C_in; ++c) s += in[c] * w[c];
                        rgb[oc] += s;
                    }
                }
            }
            uint32_t gy = y_out_offset + (y - y_valid_start);
            uint8_t* p = out_rgba + (static_cast<size_t>(gy) * full_W + x) * 4u;
            p[0] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[0] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
            p[1] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[1] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
            p[2] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[2] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
            p[3] = 255u;
        }
    }
}

} // namespace kernels
} // namespace bt2i
