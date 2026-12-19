#pragma once

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/thread_pool.hpp"
#include "bt2i/format.hpp"
#include "bt2i/quant.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/text_encoder.hpp"
#include "bt2i/clip_bpe.hpp"

namespace bt2i {
namespace sdxs_ops {

// Abramowitz-Stegun 7.1.26 fast erf approximation (max abs err ~ 1.5e-7)
BT2I_INLINE float erff_fast(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = math::absf(x);
    if (ax > 6.0f) return sign;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * math::expf(-ax * ax);
    return sign * y;
}

BT2I_INLINE float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff_fast(x * math::kInvSqrt2));
}

BT2I_INLINE float quick_gelu(float x) {
    return x * math::sigmoidf(1.702f * x);
}

inline void layer_norm_f32(const float* x, const float* w, const float* b, float* out,
                           uint32_t M, uint32_t D, float eps, ThreadPool* pool = nullptr) {
    auto do_rows = [&](uint32_t, uint32_t m0, uint32_t m1) {
        for (uint32_t m = m0; m < m1; ++m) {
            const float* xr = x + static_cast<size_t>(m) * D;
            float* yr = out + static_cast<size_t>(m) * D;
            double sum = 0.0;
            for (uint32_t d = 0; d < D; ++d) sum += xr[d];
            float mean = static_cast<float>(sum / static_cast<double>(D));
            double vsum = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                float df = xr[d] - mean;
                vsum += static_cast<double>(df) * df;
            }
            float inv = math::rsqrtf(static_cast<float>(vsum / static_cast<double>(D)) + eps);
            for (uint32_t d = 0; d < D; ++d) {
                float v = (xr[d] - mean) * inv;
                if (w) v *= w[d];
                if (b) v += b[d];
                yr[d] = v;
            }
        }
    };
    if (pool && pool->num_threads() > 1 && M >= 32u) pool->for_each(M, 16u, do_rows);
    else do_rows(0, 0, M);
}

// NHWC GroupNorm: normalizes over all H*W*(C/G) elements per group g in [0, G).
inline void group_norm_nhwc_f32(const float* x, const float* w, const float* b, float* out,
                                uint32_t H, uint32_t W, uint32_t C, uint32_t G, float eps,
                                bool silu_after, ThreadPool* pool = nullptr) {
    const uint32_t HW = H * W;
    const uint32_t cpg = C / G;
    const double denom = static_cast<double>(HW) * static_cast<double>(cpg);
    auto do_groups = [&](uint32_t, uint32_t g0, uint32_t g1) {
        for (uint32_t g = g0; g < g1; ++g) {
            const uint32_t c_start = g * cpg;
            double sum = 0.0;
            for (uint32_t p = 0; p < HW; ++p) {
                const float* xp = x + static_cast<size_t>(p) * C + c_start;
                for (uint32_t c = 0; c < cpg; ++c) sum += xp[c];
            }
            float mean = static_cast<float>(sum / denom);
            double vsum = 0.0;
            for (uint32_t p = 0; p < HW; ++p) {
                const float* xp = x + static_cast<size_t>(p) * C + c_start;
                for (uint32_t c = 0; c < cpg; ++c) {
                    float df = xp[c] - mean;
                    vsum += static_cast<double>(df) * df;
                }
            }
            float inv = math::rsqrtf(static_cast<float>(vsum / denom) + eps);
            for (uint32_t p = 0; p < HW; ++p) {
                const float* xp = x + static_cast<size_t>(p) * C + c_start;
                float* yp = out + static_cast<size_t>(p) * C + c_start;
                for (uint32_t c = 0; c < cpg; ++c) {
                    float v = (xp[c] - mean) * inv * w[c_start + c] + b[c_start + c];
                    yp[c] = silu_after ? math::silu(v) : v;
                }
            }
        }
    };
    if (pool && pool->num_threads() > 1) pool->for_each(G, 1u, do_groups);
    else do_groups(0, 0, G);
}

// Quantizes a tile of NHWC 3x3 im2col rows into offset-64 [0, 127] int8!
// CRITICAL: out-of-bounds padded slices MUST be filled with int8_t(64), NEVER 0!
inline void im2col_quantize_i7_tile(const float* in, uint32_t H, uint32_t W, uint32_t C_in,
                                    uint32_t W_out, uint32_t stride, uint32_t m0, uint32_t tm,
                                    int8_t* u_i7, float* s_x, ThreadPool* pool = nullptr) {
    const uint32_t K = 9u * C_in;
    auto do_rows = [&](uint32_t, uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            uint32_t m = m0 + r;
            int32_t oy = static_cast<int32_t>(m / W_out);
            int32_t ox = static_cast<int32_t>(m % W_out);
            int32_t iy0 = oy * static_cast<int32_t>(stride) - 1;
            int32_t ix0 = ox * static_cast<int32_t>(stride) - 1;

            float max_abs = 0.0f;
            for (int32_t ky = 0; ky < 3; ++ky) {
                int32_t iy = iy0 + ky;
                if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    int32_t ix = ix0 + kx;
                    if (ix < 0 || ix >= static_cast<int32_t>(W)) continue;
                    const float* sp = in + (static_cast<size_t>(iy) * W + static_cast<size_t>(ix)) * C_in;
#if BT2I_WASM
                    v128_t vmax = wasm_f32x4_splat(max_abs);
                    uint32_t c = 0;
                    for (; c + 4u <= C_in; c += 4u) vmax = wasm_f32x4_max(vmax, wasm_f32x4_abs(wasm_v128_load(sp + c)));
                    float tmp[4]; wasm_v128_store(tmp, vmax);
                    max_abs = math::maxf(math::maxf(tmp[0], tmp[1]), math::maxf(tmp[2], tmp[3]));
                    for (; c < C_in; ++c) max_abs = math::maxf(max_abs, math::absf(sp[c]));
#else
                    for (uint32_t c = 0; c < C_in; ++c) max_abs = math::maxf(max_abs, math::absf(sp[c]));
#endif
                }
            }
            float scale = max_abs / 63.0f;
            if (scale < 1e-12f) scale = 1e-12f;
            float inv = 1.0f / scale;
            s_x[r] = scale;

            int8_t* dst = u_i7 + static_cast<size_t>(r) * K;
            for (int32_t ky = 0; ky < 3; ++ky) {
                int32_t iy = iy0 + ky;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    int32_t ix = ix0 + kx;
                    int8_t* d = dst + static_cast<size_t>(ky * 3 + kx) * C_in;
                    if (iy < 0 || iy >= static_cast<int32_t>(H) || ix < 0 || ix >= static_cast<int32_t>(W)) {
                        for (uint32_t c = 0; c < C_in; ++c) d[c] = 64; // Exact zero in offset-64 encoding!
                    } else {
                        const float* sp = in + (static_cast<size_t>(iy) * W + static_cast<size_t>(ix)) * C_in;
#if BT2I_WASM
                        v128_t vinv = wasm_f32x4_splat(inv);
                        v128_t v64 = wasm_i32x4_splat(64), v0 = wasm_i32x4_splat(0), v127 = wasm_i32x4_splat(127);
                        uint32_t c = 0;
                        for (; c + 16u <= C_in; c += 16u) {
                            v128_t a0 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(sp + c + 0),  vinv))), v64), v0), v127);
                            v128_t a1 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(sp + c + 4),  vinv))), v64), v0), v127);
                            v128_t a2 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(sp + c + 8),  vinv))), v64), v0), v127);
                            v128_t a3 = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(sp + c + 12), vinv))), v64), v0), v127);
                            wasm_v128_store(d + c, wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(a0, a1), wasm_i16x8_narrow_i32x4(a2, a3)));
                        }
                        for (; c < C_in; ++c) {
                            d[c] = static_cast<int8_t>(math::clampi(math::round_to_int(sp[c] * inv) + 64, 0, 127));
                        }
#else
                        for (uint32_t c = 0; c < C_in; ++c) {
                            d[c] = static_cast<int8_t>(math::clampi(math::round_to_int(sp[c] * inv) + 64, 0, 127));
                        }
#endif
                    }
                }
            }
        }
    };
    if (pool && pool->num_threads() > 1 && tm >= 16u) pool->for_each(tm, 8u, do_rows);
    else do_rows(0, 0, tm);
}

inline void im2col_f32_tile(const float* in, uint32_t H, uint32_t W, uint32_t C_in,
                            uint32_t W_out, uint32_t stride, uint32_t m0, uint32_t tm,
                            float* col) {
    const uint32_t K = 9u * C_in;
    for (uint32_t r = 0; r < tm; ++r) {
        uint32_t m = m0 + r;
        int32_t oy = static_cast<int32_t>(m / W_out);
        int32_t ox = static_cast<int32_t>(m % W_out);
        int32_t iy0 = oy * static_cast<int32_t>(stride) - 1;
        int32_t ix0 = ox * static_cast<int32_t>(stride) - 1;
        float* dst = col + static_cast<size_t>(r) * K;
        for (int32_t ky = 0; ky < 3; ++ky) {
            int32_t iy = iy0 + ky;
            for (int32_t kx = 0; kx < 3; ++kx) {
                int32_t ix = ix0 + kx;
                float* d = dst + static_cast<size_t>(ky * 3 + kx) * C_in;
                if (iy < 0 || iy >= static_cast<int32_t>(H) || ix < 0 || ix >= static_cast<int32_t>(W)) {
                    mem_zero(d, C_in * sizeof(float));
                } else {
                    mem_copy(d, in + (static_cast<size_t>(iy) * W + static_cast<size_t>(ix)) * C_in, C_in * sizeof(float));
                }
            }
        }
    }
}

inline void conv2d_3x3_nhwc(const float* in, uint32_t H, uint32_t W, uint32_t C_in,
                            float* out, uint32_t H_out, uint32_t W_out, uint32_t C_out,
                            uint32_t stride, const PackedLinear& w,
                            Arena& scratch, ThreadPool* pool, uint64_t* out_macs = nullptr) {
    ArenaScope scope(scratch);
    const uint32_t M = H_out * W_out;
    const uint32_t K = 9u * C_in;
    if (out_macs) *out_macs += static_cast<uint64_t>(M) * K * C_out;

    if (w.dtype == DType::W8A7_PACKED) {
        if (w.fwht) {
            const uint32_t TILE_M = (K >= 16384u) ? 32u : ((K >= 8192u) ? 64u : 128u);
            float* col = scratch.alloc<float>(static_cast<size_t>(TILE_M) * K);
            int8_t* u_i7 = scratch.alloc<int8_t>(static_cast<size_t>(TILE_M) * K);
            float* s_x = scratch.alloc<float>(TILE_M);
            for (uint32_t m0 = 0; m0 < M; m0 += TILE_M) {
                uint32_t tm = (m0 + TILE_M < M) ? TILE_M : (M - m0);
                auto prep_rows = [&](uint32_t, uint32_t r0, uint32_t r1) {
                    for (uint32_t r = r0; r < r1; ++r) {
                        uint32_t m = m0 + r;
                        int32_t oy = static_cast<int32_t>(m / W_out);
                        int32_t ox = static_cast<int32_t>(m % W_out);
                        int32_t iy0 = oy * static_cast<int32_t>(stride) - 1;
                        int32_t ix0 = ox * static_cast<int32_t>(stride) - 1;
                        float* dst = col + static_cast<size_t>(r) * K;
                        for (int32_t ky = 0; ky < 3; ++ky) {
                            int32_t iy = iy0 + ky;
                            for (int32_t kx = 0; kx < 3; ++kx) {
                                int32_t ix = ix0 + kx;
                                float* d = dst + static_cast<size_t>(ky * 3 + kx) * C_in;
                                if (iy < 0 || iy >= static_cast<int32_t>(H) || ix < 0 || ix >= static_cast<int32_t>(W)) {
                                    mem_zero(d, C_in * sizeof(float));
                                } else {
                                    mem_copy(d, in + (static_cast<size_t>(iy) * W + static_cast<size_t>(ix)) * C_in, C_in * sizeof(float));
                                }
                            }
                        }
                        quant::fwht_inplace(dst, K);
                        s_x[r] = quant::quantize_act_i7_row(dst, u_i7 + static_cast<size_t>(r) * K, K, 0.0f);
                    }
                };
                if (pool && pool->num_threads() > 1 && tm >= 8u) pool->for_each(tm, 4u, prep_rows);
                else prep_rows(0, 0, tm);
                kernels::gemm_w8a7(u_i7, s_x, w.w_i8, w.w_scale, w.w_sum, w.bias,
                                   out + static_cast<size_t>(m0) * C_out, tm, C_out, K, pool);
            }
        } else {
            const uint32_t TILE_M = (K >= 16384u) ? 64u : ((K >= 8192u) ? 128u : 256u);
            int8_t* u_i7 = scratch.alloc<int8_t>(static_cast<size_t>(TILE_M) * K);
            float* s_x = scratch.alloc<float>(TILE_M);
            for (uint32_t m0 = 0; m0 < M; m0 += TILE_M) {
                uint32_t tm = (m0 + TILE_M < M) ? TILE_M : (M - m0);
                im2col_quantize_i7_tile(in, H, W, C_in, W_out, stride, m0, tm, u_i7, s_x, pool);
                kernels::gemm_w8a7(u_i7, s_x, w.w_i8, w.w_scale, w.w_sum, w.bias,
                                   out + static_cast<size_t>(m0) * C_out, tm, C_out, K, pool);
            }
        }
    } else {
        const uint32_t TILE_M = (K >= 2048u) ? 128u : 256u;
        float* col = scratch.alloc<float>(static_cast<size_t>(TILE_M) * K);
        for (uint32_t m0 = 0; m0 < M; m0 += TILE_M) {
            uint32_t tm = (m0 + TILE_M < M) ? TILE_M : (M - m0);
            im2col_f32_tile(in, H, W, C_in, W_out, stride, m0, tm, col);
            if ((C_out & 7u) == 0u && w.w_panel_f32 != nullptr) {
                kernels::gemm_f32_simd(col, w.w_f32, w.w_panel_f32, w.bias,
                                       out + static_cast<size_t>(m0) * C_out, tm, C_out, K, pool);
            } else {
                kernels::gemm_f32_scalar(col, w.w_f32, w.bias,
                                         out + static_cast<size_t>(m0) * C_out, tm, C_out, K, pool);
            }
        }
    }
}

inline void conv2d_1x1_nhwc(const float* in, uint32_t M, uint32_t C_in,
                            float* out, uint32_t C_out, const PackedLinear& w,
                            Arena& scratch, ThreadPool* pool, uint64_t* out_macs = nullptr) {
    PrecisionTier tier = (w.dtype == DType::W8A7_PACKED) ? PrecisionTier::W8A7_DOT : PrecisionTier::FP32_SIMD;
    if (out_macs) *out_macs += static_cast<uint64_t>(M) * C_in * C_out;
    kernels::linear_forward(w, in, out, M, tier, scratch, pool, 0.0f);
}

inline void upsample_nearest_2x_nhwc(const float* in, uint32_t H, uint32_t W, uint32_t C,
                                     float* out, ThreadPool* pool = nullptr) {
    const uint32_t W2 = W * 2u;
    auto do_rows = [&](uint32_t, uint32_t y0, uint32_t y1) {
        for (uint32_t y = y0; y < y1; ++y) {
            const float* src_row = in + static_cast<size_t>(y) * W * C;
            float* dst0 = out + static_cast<size_t>(2u * y) * W2 * C;
            float* dst1 = out + static_cast<size_t>(2u * y + 1u) * W2 * C;
            for (uint32_t x = 0; x < W; ++x) {
                const float* s = src_row + static_cast<size_t>(x) * C;
                mem_copy(dst0 + static_cast<size_t>(2u * x) * C, s, C * sizeof(float));
                mem_copy(dst0 + static_cast<size_t>(2u * x + 1u) * C, s, C * sizeof(float));
            }
            mem_copy(dst1, dst0, static_cast<size_t>(W2) * C * sizeof(float));
        }
    };
    if (pool && pool->num_threads() > 1 && H >= 16u) pool->for_each(H, 8u, do_rows);
    else do_rows(0, 0, H);
}

inline void attention_causal_f32(const float* Q, const float* K, const float* V, float* O,
                                 uint32_t N, uint32_t n_heads, uint32_t head_dim) {
    const uint32_t D = n_heads * head_dim;
    const float scale = math::rsqrtf(static_cast<float>(head_dim));
    float scores[128];
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t hoff = h * head_dim;
        for (uint32_t i = 0; i < N; ++i) {
            const float* q = Q + static_cast<size_t>(i) * D + hoff;
            float mx = -1e30f;
            for (uint32_t j = 0; j <= i; ++j) {
                const float* k = K + static_cast<size_t>(j) * D + hoff;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                float s = dot * scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j <= i; ++j) {
                float p = math::expf(scores[j] - mx);
                scores[j] = p;
                sum += p;
            }
            float inv = 1.0f / sum;
            float* o = O + static_cast<size_t>(i) * D + hoff;
            for (uint32_t d = 0; d < head_dim; ++d) o[d] = 0.0f;
            for (uint32_t j = 0; j <= i; ++j) {
                float p = scores[j] * inv;
                const float* v = V + static_cast<size_t>(j) * D + hoff;
                for (uint32_t d = 0; d < head_dim; ++d) o[d] += p * v[d];
            }
        }
    }
}

inline void add_inplace(float* dst, const float* src, size_t n) {
    size_t i = 0;
#if BT2I_WASM
    for (; i + 4u <= n; i += 4u) {
        wasm_v128_store(dst + i, wasm_f32x4_add(wasm_v128_load(dst + i), wasm_v128_load(src + i)));
    }
#elif defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

inline void concat_nhwc_channels(const float* a, uint32_t Ca, const float* b, uint32_t Cb,
                                 float* out, uint32_t HW) {
    const uint32_t C = Ca + Cb;
    for (uint32_t p = 0; p < HW; ++p) {
        float* dst = out + static_cast<size_t>(p) * C;
        mem_copy(dst, a + static_cast<size_t>(p) * Ca, Ca * sizeof(float));
        mem_copy(dst + Ca, b + static_cast<size_t>(p) * Cb, Cb * sizeof(float));
    }
}

} // namespace sdxs_ops

// =============================================================================
// 1. OpenAI CLIP-ViT-L/14 Text Encoder (77 tokens, 12 layers, d=768, quick_gelu)
// =============================================================================
struct SdxsClipEncoder {
    static constexpr uint32_t kSeq = 77u;
    static constexpr uint32_t kDim = 768u;
    static constexpr uint32_t kFF = 3072u;
    static constexpr uint32_t kHeads = 12u;
    static constexpr uint32_t kLayers = 12u;

    struct Layer {
        const float *ln1_w = nullptr, *ln1_b = nullptr;
        const float *ln2_w = nullptr, *ln2_b = nullptr;
        PackedLinear q, k, v, o, fc1, fc2;
    };

    ModelView view;
    ClipBpeTokenizer bpe;
    const float*  tok_f32 = nullptr;
    const int8_t* tok_i8 = nullptr;
    const float*  tok_scale = nullptr;
    uint32_t      vocab_size = 49408u;
    const float*  pos_emb = nullptr;
    const float*  ln_out_w = nullptr;
    const float*  ln_out_b = nullptr;
    Layer layers[kLayers];
    bool loaded = false;

    bool load_from_memory(const uint8_t* ptr, size_t size) {
        loaded = false;
        if (!view.bind(ptr, size)) return false;
        const TensorEntry* eb = view.find("clip.bpe");
        if (!eb || !bpe.bind(view.data_ptr(eb), eb->dims[0])) return false;

        const TensorEntry* et = view.find("clip.tok_emb");
        if (!et) return false;
        vocab_size = et->dims[0];
        if (static_cast<DType>(et->dtype) == DType::FP32) {
            tok_f32 = reinterpret_cast<const float*>(view.data_ptr(et));
            tok_i8 = nullptr; tok_scale = nullptr;
        } else {
            const uint8_t* p = view.data_ptr(et);
            tok_i8 = reinterpret_cast<const int8_t*>(p);
            tok_scale = reinterpret_cast<const float*>(p + align_up(static_cast<size_t>(vocab_size) * kDim, 64));
            tok_f32 = nullptr;
        }
        pos_emb  = view.f32_ptr("clip.pos_emb");
        ln_out_w = view.f32_ptr("clip.ln_out.w");
        ln_out_b = view.f32_ptr("clip.ln_out.b");
        if (!pos_emb || !ln_out_w || !ln_out_b) return false;

        const uint32_t fwht = view.cfg ? view.cfg->use_fwht : 0u;
        char nm[64];
        for (uint32_t l = 0; l < kLayers; ++l) {
            auto& ly = layers[l];
            make_name(nm, "clip.l", static_cast<int>(l), ".ln1.w"); ly.ln1_w = view.f32_ptr(nm);
            make_name(nm, "clip.l", static_cast<int>(l), ".ln1.b"); ly.ln1_b = view.f32_ptr(nm);
            make_name(nm, "clip.l", static_cast<int>(l), ".ln2.w"); ly.ln2_w = view.f32_ptr(nm);
            make_name(nm, "clip.l", static_cast<int>(l), ".ln2.b"); ly.ln2_b = view.f32_ptr(nm);
            make_name(nm, "clip.l", static_cast<int>(l), ".q");   if (!ly.q.bind_from_entry(view, view.find(nm), kDim, kDim, fwht)) return false;
            make_name(nm, "clip.l", static_cast<int>(l), ".k");   if (!ly.k.bind_from_entry(view, view.find(nm), kDim, kDim, fwht)) return false;
            make_name(nm, "clip.l", static_cast<int>(l), ".v");   if (!ly.v.bind_from_entry(view, view.find(nm), kDim, kDim, fwht)) return false;
            make_name(nm, "clip.l", static_cast<int>(l), ".o");   if (!ly.o.bind_from_entry(view, view.find(nm), kDim, kDim, fwht)) return false;
            make_name(nm, "clip.l", static_cast<int>(l), ".fc1"); if (!ly.fc1.bind_from_entry(view, view.find(nm), kFF, kDim, fwht)) return false;
            make_name(nm, "clip.l", static_cast<int>(l), ".fc2"); if (!ly.fc2.bind_from_entry(view, view.find(nm), kDim, kFF, fwht)) return false;
            if (!ly.ln1_w || !ly.ln1_b || !ly.ln2_w || !ly.ln2_b) return false;
        }
        loaded = true;
        return true;
    }

    void forward(const char* prompt, float* out_emb, Arena& scratch, ThreadPool* pool, uint64_t* out_macs = nullptr) const {
        ArenaScope scope(scratch);
        uint32_t ids[kSeq];
        bpe.encode(prompt, ids);

        float* h = out_emb;
        for (uint32_t t = 0; t < kSeq; ++t) {
            uint32_t id = ids[t] < vocab_size ? ids[t] : bpe.eos_id;
            float* dst = h + static_cast<size_t>(t) * kDim;
            const float* pe = pos_emb + static_cast<size_t>(t) * kDim;
            if (tok_f32) {
                const float* src = tok_f32 + static_cast<size_t>(id) * kDim;
                for (uint32_t i = 0; i < kDim; ++i) dst[i] = src[i] + pe[i];
            } else {
                const int8_t* src = tok_i8 + static_cast<size_t>(id) * kDim;
                float s = tok_scale[id];
                for (uint32_t i = 0; i < kDim; ++i) dst[i] = static_cast<float>(src[i]) * s + pe[i];
            }
        }

        float* hn = scratch.alloc<float>(kSeq * kDim);
        float* q  = scratch.alloc<float>(kSeq * kDim);
        float* k  = scratch.alloc<float>(kSeq * kDim);
        float* v  = scratch.alloc<float>(kSeq * kDim);
        float* ao = scratch.alloc<float>(kSeq * kDim);
        float* ff = scratch.alloc<float>(kSeq * kFF);
        uint64_t macs = 0;

        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& ly = layers[l];
            PrecisionTier tier = (ly.q.dtype == DType::W8A7_PACKED) ? PrecisionTier::W8A7_DOT : PrecisionTier::FP32_SIMD;

            sdxs_ops::layer_norm_f32(h, ly.ln1_w, ly.ln1_b, hn, kSeq, kDim, 1e-5f, pool);
            kernels::linear_forward(ly.q, hn, q, kSeq, tier, scratch, pool, 0.0f);
            kernels::linear_forward(ly.k, hn, k, kSeq, tier, scratch, pool, 0.0f);
            kernels::linear_forward(ly.v, hn, v, kSeq, tier, scratch, pool, 0.0f);
            sdxs_ops::attention_causal_f32(q, k, v, ao, kSeq, kHeads, kDim / kHeads);
            kernels::linear_forward(ly.o, ao, hn, kSeq, tier, scratch, pool, 0.0f);
            sdxs_ops::add_inplace(h, hn, kSeq * kDim);
            macs += static_cast<uint64_t>(kSeq) * kDim * kDim * 4u + static_cast<uint64_t>(kSeq) * kSeq * kDim;

            sdxs_ops::layer_norm_f32(h, ly.ln2_w, ly.ln2_b, hn, kSeq, kDim, 1e-5f, pool);
            kernels::linear_forward(ly.fc1, hn, ff, kSeq, tier, scratch, pool, 0.0f);
            for (uint32_t i = 0; i < kSeq * kFF; ++i) ff[i] = sdxs_ops::quick_gelu(ff[i]);
            kernels::linear_forward(ly.fc2, ff, hn, kSeq, tier, scratch, pool, 0.0f);
            sdxs_ops::add_inplace(h, hn, kSeq * kDim);
            macs += static_cast<uint64_t>(kSeq) * kDim * kFF * 2u;
        }
        sdxs_ops::layer_norm_f32(h, ln_out_w, ln_out_b, h, kSeq, kDim, 1e-5f, pool);
        if (out_macs) *out_macs += macs;
    }
};

// =============================================================================
// 2. Pruned 3-Stage SDXS-512-DreamShaper UNet (no mid-block, t=999 pre-folded)
// =============================================================================
struct SdxsUnet {
    struct ResBlock {
        uint32_t C_in = 0, C_out = 0;
        const float *n1_w = nullptr, *n1_b = nullptr;
        const float *n2_w = nullptr, *n2_b = nullptr;
        const float *t_add = nullptr;
        PackedLinear c1, c2, sc;
        bool has_sc = false;
    };
    struct AttnBlock {
        uint32_t C = 0;
        const float *gn_w = nullptr, *gn_b = nullptr;
        const float *n1_w = nullptr, *n1_b = nullptr;
        const float *n2_w = nullptr, *n2_b = nullptr;
        const float *n3_w = nullptr, *n3_b = nullptr;
        PackedLinear pin, pout;
        PackedLinear a1_q, a1_k, a1_v, a1_o;
        PackedLinear a2_q, a2_k, a2_v, a2_o;
        PackedLinear ff0, ff2;
    };

    ModelView view;
    PackedLinear conv_in, conv_out;
    const float *norm_out_w = nullptr, *norm_out_b = nullptr;

    ResBlock  d0_r0, d1_r0, d2_r0;
    PackedLinear d0_ds, d1_ds;
    AttnBlock d1_a0, d2_a0;

    ResBlock  u0_r0, u0_r1, u1_r0, u1_r1, u2_r0, u2_r1;
    PackedLinear u0_us, u1_us;
    AttnBlock u0_a0, u0_a1, u1_a0, u1_a1;
    bool loaded = false;

    static void join_name(char* out, const char* a, const char* b) {
        while (*a) *out++ = *a++;
        while (*b) *out++ = *b++;
        *out = '\0';
    }

    bool bind_res(ResBlock& r, const char* pfx, uint32_t cin, uint32_t cout, uint32_t fwht) {
        r.C_in = cin; r.C_out = cout; r.has_sc = (cin != cout);
        char nm[64];
        join_name(nm, pfx, ".n1.w"); r.n1_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".n1.b"); r.n1_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".n2.w"); r.n2_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".n2.b"); r.n2_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".t_add"); r.t_add = view.f32_ptr(nm);
        join_name(nm, pfx, ".c1"); if (!r.c1.bind_from_entry(view, view.find(nm), cout, 9u * cin, fwht)) return false;
        join_name(nm, pfx, ".c2"); if (!r.c2.bind_from_entry(view, view.find(nm), cout, 9u * cout, fwht)) return false;
        if (r.has_sc) {
            join_name(nm, pfx, ".sc");
            if (!r.sc.bind_from_entry(view, view.find(nm), cout, cin, fwht)) return false;
        }
        return r.n1_w && r.n1_b && r.n2_w && r.n2_b && r.t_add;
    }

    bool bind_attn(AttnBlock& a, const char* pfx, uint32_t C, uint32_t fwht) {
        a.C = C;
        char nm[64];
        join_name(nm, pfx, ".gn.w"); a.gn_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".gn.b"); a.gn_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".n1.w"); a.n1_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".n1.b"); a.n1_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".n2.w"); a.n2_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".n2.b"); a.n2_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".n3.w"); a.n3_w = view.f32_ptr(nm);
        join_name(nm, pfx, ".n3.b"); a.n3_b = view.f32_ptr(nm);
        join_name(nm, pfx, ".pin");  if (!a.pin.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".pout"); if (!a.pout.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a1.q"); if (!a.a1_q.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a1.k"); if (!a.a1_k.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a1.v"); if (!a.a1_v.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a1.o"); if (!a.a1_o.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a2.q"); if (!a.a2_q.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".a2.k"); if (!a.a2_k.bind_from_entry(view, view.find(nm), C, 768u, fwht)) return false;
        join_name(nm, pfx, ".a2.v"); if (!a.a2_v.bind_from_entry(view, view.find(nm), C, 768u, fwht)) return false;
        join_name(nm, pfx, ".a2.o"); if (!a.a2_o.bind_from_entry(view, view.find(nm), C, C, fwht)) return false;
        join_name(nm, pfx, ".ff0");  if (!a.ff0.bind_from_entry(view, view.find(nm), 8u * C, C, fwht)) return false;
        join_name(nm, pfx, ".ff2");  if (!a.ff2.bind_from_entry(view, view.find(nm), C, 4u * C, fwht)) return false;
        return a.gn_w && a.gn_b && a.n1_w && a.n1_b && a.n2_w && a.n2_b && a.n3_w && a.n3_b;
    }

    bool load_from_memory(const uint8_t* ptr, size_t size) {
        loaded = false;
        if (!view.bind(ptr, size)) return false;
        const uint32_t fwht = view.cfg ? view.cfg->use_fwht : 0u;
        if (!conv_in.bind_from_entry(view, view.find("u.conv_in"), 320u, 36u, 0)) return false;
        norm_out_w = view.f32_ptr("u.norm_out.w");
        norm_out_b = view.f32_ptr("u.norm_out.b");
        if (!norm_out_w || !norm_out_b) return false;
        if (!conv_out.bind_from_entry(view, view.find("u.conv_out"), 4u, 2880u, 0)) return false;

        if (!bind_res(d0_r0, "u.d0.r0", 320u, 320u, fwht)) return false;
        if (!d0_ds.bind_from_entry(view, view.find("u.d0.ds"), 320u, 2880u, fwht)) return false;

        if (!bind_res(d1_r0, "u.d1.r0", 320u, 640u, fwht)) return false;
        if (!bind_attn(d1_a0, "u.d1.a0", 640u, fwht)) return false;
        if (!d1_ds.bind_from_entry(view, view.find("u.d1.ds"), 640u, 5760u, fwht)) return false;

        if (!bind_res(d2_r0, "u.d2.r0", 640u, 1280u, fwht)) return false;
        if (!bind_attn(d2_a0, "u.d2.a0", 1280u, fwht)) return false;

        if (!bind_res(u0_r0, "u.u0.r0", 2560u, 1280u, fwht)) return false;
        if (!bind_attn(u0_a0, "u.u0.a0", 1280u, fwht)) return false;
        if (!bind_res(u0_r1, "u.u0.r1", 1920u, 1280u, fwht)) return false;
        if (!bind_attn(u0_a1, "u.u0.a1", 1280u, fwht)) return false;
        if (!u0_us.bind_from_entry(view, view.find("u.u0.us"), 1280u, 11520u, fwht)) return false;

        if (!bind_res(u1_r0, "u.u1.r0", 1920u, 640u, fwht)) return false;
        if (!bind_attn(u1_a0, "u.u1.a0", 640u, fwht)) return false;
        if (!bind_res(u1_r1, "u.u1.r1", 960u, 640u, fwht)) return false;
        if (!bind_attn(u1_a1, "u.u1.a1", 640u, fwht)) return false;
        if (!u1_us.bind_from_entry(view, view.find("u.u1.us"), 640u, 5760u, fwht)) return false;

        if (!bind_res(u2_r0, "u.u2.r0", 960u, 320u, fwht)) return false;
        if (!bind_res(u2_r1, "u.u2.r1", 640u, 320u, fwht)) return false;

        loaded = true;
        return true;
    }

    void run_res(const ResBlock& r, const float* x, uint32_t H, uint32_t W,
                 float* out, Arena& scratch, ThreadPool* pool, uint64_t* macs) const {
        ArenaScope scope(scratch);
        const uint32_t HW = H * W;
        float* h1 = scratch.alloc<float>(static_cast<size_t>(HW) * (r.C_in > r.C_out ? r.C_in : r.C_out));
        float* h2 = scratch.alloc<float>(static_cast<size_t>(HW) * r.C_out);

        sdxs_ops::group_norm_nhwc_f32(x, r.n1_w, r.n1_b, h1, H, W, r.C_in, 32u, 1e-5f, true, pool);
        sdxs_ops::conv2d_3x3_nhwc(h1, H, W, r.C_in, h2, H, W, r.C_out, 1u, r.c1, scratch, pool, macs);
        for (uint32_t p = 0; p < HW; ++p) {
            sdxs_ops::add_inplace(h2 + static_cast<size_t>(p) * r.C_out, r.t_add, r.C_out);
        }
        sdxs_ops::group_norm_nhwc_f32(h2, r.n2_w, r.n2_b, h1, H, W, r.C_out, 32u, 1e-5f, true, pool);
        sdxs_ops::conv2d_3x3_nhwc(h1, H, W, r.C_out, h2, H, W, r.C_out, 1u, r.c2, scratch, pool, macs);
        if (r.has_sc) {
            sdxs_ops::conv2d_1x1_nhwc(x, HW, r.C_in, out, r.C_out, r.sc, scratch, pool, macs);
            sdxs_ops::add_inplace(out, h2, static_cast<size_t>(HW) * r.C_out);
        } else {
            for (size_t i = 0; i < static_cast<size_t>(HW) * r.C_out; ++i) out[i] = x[i] + h2[i];
        }
    }

    void run_attn(const AttnBlock& a, const float* x, uint32_t H, uint32_t W,
                  const float* text_emb, float* out, Arena& scratch, ThreadPool* pool, uint64_t* macs) const {
        ArenaScope scope(scratch);
        const uint32_t M = H * W;
        const uint32_t C = a.C;
        const uint32_t n_heads = 8u;
        const uint32_t hd = C / n_heads;

        float* h  = scratch.alloc<float>(static_cast<size_t>(M) * C);
        float* hn = scratch.alloc<float>(static_cast<size_t>(M) * C);
        float* q  = scratch.alloc<float>(static_cast<size_t>(M) * C);
        float* k  = scratch.alloc<float>(static_cast<size_t>(M) * C);
        float* v  = scratch.alloc<float>(static_cast<size_t>(M) * C);
        float* ao = scratch.alloc<float>(static_cast<size_t>(M) * C);

        sdxs_ops::group_norm_nhwc_f32(x, a.gn_w, a.gn_b, hn, H, W, C, 32u, 1e-6f, false, pool);
        sdxs_ops::conv2d_1x1_nhwc(hn, M, C, h, C, a.pin, scratch, pool, macs);

        // Self-attention
        sdxs_ops::layer_norm_f32(h, a.n1_w, a.n1_b, hn, M, C, 1e-5f, pool);
        sdxs_ops::conv2d_1x1_nhwc(hn, M, C, q, C, a.a1_q, scratch, pool, macs);
        sdxs_ops::conv2d_1x1_nhwc(hn, M, C, k, C, a.a1_k, scratch, pool, macs);
        sdxs_ops::conv2d_1x1_nhwc(hn, M, C, v, C, a.a1_v, scratch, pool, macs);
        kernels::attention_flash_tiled_f32(q, k, v, ao, M, M, n_heads, hd, pool);
        if (macs) *macs += static_cast<uint64_t>(M) * M * C;
        sdxs_ops::conv2d_1x1_nhwc(ao, M, C, hn, C, a.a1_o, scratch, pool, macs);
        sdxs_ops::add_inplace(h, hn, static_cast<size_t>(M) * C);

        // Cross-attention (text_emb: [77, 768])
        sdxs_ops::layer_norm_f32(h, a.n2_w, a.n2_b, hn, M, C, 1e-5f, pool);
        sdxs_ops::conv2d_1x1_nhwc(hn, M, C, q, C, a.a2_q, scratch, pool, macs);
        sdxs_ops::conv2d_1x1_nhwc(text_emb, 77u, 768u, k, C, a.a2_k, scratch, pool, macs);
        sdxs_ops::conv2d_1x1_nhwc(text_emb, 77u, 768u, v, C, a.a2_v, scratch, pool, macs);
        kernels::attention_flash_tiled_f32(q, k, v, ao, M, 77u, n_heads, hd, pool);
        if (macs) *macs += static_cast<uint64_t>(M) * 77u * C;
        sdxs_ops::conv2d_1x1_nhwc(ao, M, C, hn, C, a.a2_o, scratch, pool, macs);
        sdxs_ops::add_inplace(h, hn, static_cast<size_t>(M) * C);

        // Tiled GEGLU FFN (TILE_M = 256 keeps scratch < 10 MB even at C=1280, 8C=10240)
        sdxs_ops::layer_norm_f32(h, a.n3_w, a.n3_b, hn, M, C, 1e-5f, pool);
        {
            ArenaScope fscope(scratch);
            constexpr uint32_t TILE_M = 256u;
            const uint32_t C4 = 4u * C;
            const uint32_t C8 = 8u * C;
            float* fbuf = scratch.alloc<float>(static_cast<size_t>(TILE_M) * C8);
            float* gbuf = scratch.alloc<float>(static_cast<size_t>(TILE_M) * C4);
            for (uint32_t m0 = 0; m0 < M; m0 += TILE_M) {
                uint32_t tm = (m0 + TILE_M < M) ? TILE_M : (M - m0);
                sdxs_ops::conv2d_1x1_nhwc(hn + static_cast<size_t>(m0) * C, tm, C, fbuf, C8, a.ff0, scratch, pool, macs);
                for (uint32_t r = 0; r < tm; ++r) {
                    const float* val = fbuf + static_cast<size_t>(r) * C8;
                    const float* gate = val + C4;
                    float* dst = gbuf + static_cast<size_t>(r) * C4;
                    for (uint32_t c = 0; c < C4; ++c) dst[c] = val[c] * sdxs_ops::gelu_exact(gate[c]);
                }
                sdxs_ops::conv2d_1x1_nhwc(gbuf, tm, C4, ao + static_cast<size_t>(m0) * C, C, a.ff2, scratch, pool, macs);
            }
        }
        sdxs_ops::add_inplace(h, ao, static_cast<size_t>(M) * C);

        sdxs_ops::conv2d_1x1_nhwc(h, M, C, out, C, a.pout, scratch, pool, macs);
        sdxs_ops::add_inplace(out, x, static_cast<size_t>(M) * C);
    }

    void forward(const float* z_nhwc, const float* text_emb, float* out_eps_nhwc,
                 Arena& scratch, ThreadPool* pool, uint64_t* out_macs = nullptr) const {
        ArenaScope scope(scratch);
        uint64_t macs = 0;

        // Skip stack (exact LIFO sizes):
        float* s0 = scratch.alloc<float>(64u * 64u * 320u);  // 5.2 MB
        float* s1 = scratch.alloc<float>(64u * 64u * 320u);  // 5.2 MB
        float* s2 = scratch.alloc<float>(32u * 32u * 320u);  // 1.3 MB
        float* s3 = scratch.alloc<float>(32u * 32u * 640u);  // 2.6 MB
        float* s4 = scratch.alloc<float>(16u * 16u * 640u);  // 0.65 MB
        float* s5 = scratch.alloc<float>(16u * 16u * 1280u); // 1.3 MB

        // Down 0 (64x64, 320)
        sdxs_ops::conv2d_3x3_nhwc(z_nhwc, 64u, 64u, 4u, s0, 64u, 64u, 320u, 1u, conv_in, scratch, pool, &macs);
        run_res(d0_r0, s0, 64u, 64u, s1, scratch, pool, &macs);
        sdxs_ops::conv2d_3x3_nhwc(s1, 64u, 64u, 320u, s2, 32u, 32u, 320u, 2u, d0_ds, scratch, pool, &macs);

        // Down 1 (32x32, 640)
        {
            ArenaScope d1s(scratch);
            float* tmp = scratch.alloc<float>(32u * 32u * 640u);
            run_res(d1_r0, s2, 32u, 32u, tmp, scratch, pool, &macs);
            run_attn(d1_a0, tmp, 32u, 32u, text_emb, s3, scratch, pool, &macs);
        }
        sdxs_ops::conv2d_3x3_nhwc(s3, 32u, 32u, 640u, s4, 16u, 16u, 640u, 2u, d1_ds, scratch, pool, &macs);

        // Down 2 (16x16, 1280)
        {
            ArenaScope d2s(scratch);
            float* tmp = scratch.alloc<float>(16u * 16u * 1280u);
            run_res(d2_r0, s4, 16u, 16u, tmp, scratch, pool, &macs);
            run_attn(d2_a0, tmp, 16u, 16u, text_emb, s5, scratch, pool, &macs);
        }

        // Up 0 (16x16 -> 32x32, 1280)
        float* cur = scratch.alloc<float>(32u * 32u * 1280u);
        {
            ArenaScope u0s(scratch);
            float* cat = scratch.alloc<float>(16u * 16u * 2560u);
            float* a = scratch.alloc<float>(16u * 16u * 1280u);
            float* b = scratch.alloc<float>(16u * 16u * 1280u);
            sdxs_ops::concat_nhwc_channels(s5, 1280u, s5, 1280u, cat, 16u * 16u);
            run_res(u0_r0, cat, 16u, 16u, a, scratch, pool, &macs);
            run_attn(u0_a0, a, 16u, 16u, text_emb, b, scratch, pool, &macs);

            sdxs_ops::concat_nhwc_channels(b, 1280u, s4, 640u, cat, 16u * 16u);
            run_res(u0_r1, cat, 16u, 16u, a, scratch, pool, &macs);
            run_attn(u0_a1, a, 16u, 16u, text_emb, b, scratch, pool, &macs);

            float* up = scratch.alloc<float>(32u * 32u * 1280u);
            sdxs_ops::upsample_nearest_2x_nhwc(b, 16u, 16u, 1280u, up, pool);
            sdxs_ops::conv2d_3x3_nhwc(up, 32u, 32u, 1280u, cur, 32u, 32u, 1280u, 1u, u0_us, scratch, pool, &macs);
        }

        // Up 1 (32x32 -> 64x64, 640)
        float* cur64 = scratch.alloc<float>(64u * 64u * 640u);
        {
            ArenaScope u1s(scratch);
            float* cat = scratch.alloc<float>(32u * 32u * 1920u);
            float* a = scratch.alloc<float>(32u * 32u * 640u);
            float* b = scratch.alloc<float>(32u * 32u * 640u);
            sdxs_ops::concat_nhwc_channels(cur, 1280u, s3, 640u, cat, 32u * 32u);
            run_res(u1_r0, cat, 32u, 32u, a, scratch, pool, &macs);
            run_attn(u1_a0, a, 32u, 32u, text_emb, b, scratch, pool, &macs);

            sdxs_ops::concat_nhwc_channels(b, 640u, s2, 320u, cat, 32u * 32u);
            run_res(u1_r1, cat, 32u, 32u, a, scratch, pool, &macs);
            run_attn(u1_a1, a, 32u, 32u, text_emb, b, scratch, pool, &macs);

            float* up = scratch.alloc<float>(64u * 64u * 640u);
            sdxs_ops::upsample_nearest_2x_nhwc(b, 32u, 32u, 640u, up, pool);
            sdxs_ops::conv2d_3x3_nhwc(up, 64u, 64u, 640u, cur64, 64u, 64u, 640u, 1u, u1_us, scratch, pool, &macs);
        }

        // Up 2 (64x64, 320)
        float* final_h = scratch.alloc<float>(64u * 64u * 320u);
        {
            ArenaScope u2s(scratch);
            float* cat = scratch.alloc<float>(64u * 64u * 960u);
            float* a = scratch.alloc<float>(64u * 64u * 320u);
            sdxs_ops::concat_nhwc_channels(cur64, 640u, s1, 320u, cat, 64u * 64u);
            run_res(u2_r0, cat, 64u, 64u, a, scratch, pool, &macs);

            sdxs_ops::concat_nhwc_channels(a, 320u, s0, 320u, cat, 64u * 64u);
            run_res(u2_r1, cat, 64u, 64u, final_h, scratch, pool, &macs);
        }

        // Output head
        float* gn_out = scratch.alloc<float>(64u * 64u * 320u);
        sdxs_ops::group_norm_nhwc_f32(final_h, norm_out_w, norm_out_b, gn_out, 64u, 64u, 320u, 32u, 1e-5f, true, pool);
        sdxs_ops::conv2d_3x3_nhwc(gn_out, 64u, 64u, 320u, out_eps_nhwc, 64u, 64u, 4u, 1u, conv_out, scratch, pool, &macs);
        if (out_macs) *out_macs += macs;
    }
};

// =============================================================================
// 3. TAESD Tiny Autoencoder Decoder (4x64x64 -> 3x512x512, strip-tiled final)
// =============================================================================
struct SdxsTaesdDecoder {
    struct TBlock {
        PackedLinear c0, c2, c4;
    };

    ModelView view;
    PackedLinear l0, l6, l11, l16, l18;
    TBlock r2, r3, r4, r7, r8, r9, r12, r13, r14, r17;
    bool loaded = false;

    bool bind_tb(TBlock& t, const char* pfx) {
        char nm[64];
        SdxsUnet::join_name(nm, pfx, ".c0"); if (!t.c0.bind_from_entry(view, view.find(nm), 64u, 576u, 0)) return false;
        SdxsUnet::join_name(nm, pfx, ".c2"); if (!t.c2.bind_from_entry(view, view.find(nm), 64u, 576u, 0)) return false;
        SdxsUnet::join_name(nm, pfx, ".c4"); if (!t.c4.bind_from_entry(view, view.find(nm), 64u, 576u, 0)) return false;
        return true;
    }

    bool load_from_memory(const uint8_t* ptr, size_t size) {
        loaded = false;
        if (!view.bind(ptr, size)) return false;
        if (!l0.bind_from_entry(view, view.find("t.l0"), 64u, 36u, 0)) return false;
        if (!bind_tb(r2, "t.r2") || !bind_tb(r3, "t.r3") || !bind_tb(r4, "t.r4")) return false;
        if (!l6.bind_from_entry(view, view.find("t.l6"), 64u, 576u, 0)) return false;
        if (!bind_tb(r7, "t.r7") || !bind_tb(r8, "t.r8") || !bind_tb(r9, "t.r9")) return false;
        if (!l11.bind_from_entry(view, view.find("t.l11"), 64u, 576u, 0)) return false;
        if (!bind_tb(r12, "t.r12") || !bind_tb(r13, "t.r13") || !bind_tb(r14, "t.r14")) return false;
        if (!l16.bind_from_entry(view, view.find("t.l16"), 64u, 576u, 0)) return false;
        if (!bind_tb(r17, "t.r17")) return false;
        if (!l18.bind_from_entry(view, view.find("t.l18"), 3u, 576u, 0)) return false;
        loaded = true;
        return true;
    }

    static BT2I_INLINE void relu_inplace(float* x, size_t n) {
        size_t i = 0;
#if BT2I_WASM
        v128_t z = wasm_f32x4_splat(0.0f);
        for (; i + 4u <= n; i += 4u) wasm_v128_store(x + i, wasm_f32x4_max(wasm_v128_load(x + i), z));
#elif defined(__AVX2__)
        __m256 z = _mm256_setzero_ps();
        for (; i + 8u <= n; i += 8u) _mm256_storeu_ps(x + i, _mm256_max_ps(_mm256_loadu_ps(x + i), z));
#endif
        for (; i < n; ++i) if (x[i] < 0.0f) x[i] = 0.0f;
    }

    static void run_tb(const TBlock& t, const float* x, uint32_t H, uint32_t W,
                       float* out, float* tmp, Arena& scratch, ThreadPool* pool, uint64_t* macs) {
        const size_t n = static_cast<size_t>(H) * W * 64u;
        sdxs_ops::conv2d_3x3_nhwc(x, H, W, 64u, tmp, H, W, 64u, 1u, t.c0, scratch, pool, macs);
        relu_inplace(tmp, n);
        sdxs_ops::conv2d_3x3_nhwc(tmp, H, W, 64u, out, H, W, 64u, 1u, t.c2, scratch, pool, macs);
        relu_inplace(out, n);
        sdxs_ops::conv2d_3x3_nhwc(out, H, W, 64u, tmp, H, W, 64u, 1u, t.c4, scratch, pool, macs);
        for (size_t i = 0; i < n; ++i) {
            float v = tmp[i] + x[i];
            out[i] = v > 0.0f ? v : 0.0f;
        }
    }

    // Exact 3x3 convolution for a padded strip without modifying top/bottom edge semantics.
    static void conv3x3_strip_f32(const float* in, uint32_t H_in, uint32_t W, uint32_t C_in,
                                  float* out, uint32_t C_out, const PackedLinear& w,
                                  bool pad_top_zero, bool pad_bot_zero,
                                  float* col_buf, uint64_t* macs) {
        const uint32_t K = 9u * C_in;
        const uint32_t M = H_in * W;
        if (macs) *macs += static_cast<uint64_t>(M) * K * C_out;
        constexpr uint32_t TILE_M = 256u;
        for (uint32_t m0 = 0; m0 < M; m0 += TILE_M) {
            uint32_t tm = (m0 + TILE_M < M) ? TILE_M : (M - m0);
            for (uint32_t r = 0; r < tm; ++r) {
                uint32_t m = m0 + r;
                int32_t oy = static_cast<int32_t>(m / W);
                int32_t ox = static_cast<int32_t>(m % W);
                float* dst = col_buf + static_cast<size_t>(r) * K;
                for (int32_t ky = 0; ky < 3; ++ky) {
                    int32_t iy = oy + ky - 1;
                    bool oob_y = (iy < 0 && pad_top_zero) || (iy >= static_cast<int32_t>(H_in) && pad_bot_zero);
                    int32_t cy = iy < 0 ? 0 : (iy >= static_cast<int32_t>(H_in) ? static_cast<int32_t>(H_in) - 1 : iy);
                    for (int32_t kx = 0; kx < 3; ++kx) {
                        int32_t ix = ox + kx - 1;
                        float* d = dst + static_cast<size_t>(ky * 3 + kx) * C_in;
                        if (oob_y || ix < 0 || ix >= static_cast<int32_t>(W)) {
                            mem_zero(d, C_in * sizeof(float));
                        } else {
                            mem_copy(d, in + (static_cast<size_t>(cy) * W + static_cast<size_t>(ix)) * C_in, C_in * sizeof(float));
                        }
                    }
                }
            }
            if ((C_out & 7u) == 0u && w.w_panel_f32 != nullptr) {
                kernels::gemm_f32_simd(col_buf, w.w_f32, w.w_panel_f32, w.bias,
                                       out + static_cast<size_t>(m0) * C_out, tm, C_out, K, nullptr);
            } else {
                kernels::gemm_f32_scalar(col_buf, w.w_f32, w.bias,
                                         out + static_cast<size_t>(m0) * C_out, tm, C_out, K, nullptr);
            }
        }
    }

    // Decodes z_nhwc[64*64*4] into out_rgba[512*512*4] (exact strip-tiled final 512x512 stage).
    void decode(const float* z_nhwc, uint8_t* out_rgba, Arena& scratch, ThreadPool* pool,
                bool use_strip_tiling = true, uint64_t* out_macs = nullptr) const {
        ArenaScope scope(scratch);
        uint64_t macs = 0;

        // Only f256a[256*256*64] (16.8 MB) persists into the strip-tiled 512x512 stage.
        float* f256a = scratch.alloc<float>(256u * 256u * 64u);
        {
            ArenaScope st_scope(scratch);
            float* f128a = scratch.alloc<float>(128u * 128u * 64u);
            {
                ArenaScope s64_scope(scratch);
                float* zc = scratch.alloc<float>(64u * 64u * 4u);
                for (uint32_t i = 0; i < 64u * 64u * 4u; ++i) {
                    zc[i] = math::tanhf(z_nhwc[i] * (1.0f / 3.0f)) * 3.0f;
                }
                float* f64a = scratch.alloc<float>(64u * 64u * 64u);
                float* f64b = scratch.alloc<float>(64u * 64u * 64u);
                float* tmp64 = scratch.alloc<float>(64u * 64u * 64u);
                sdxs_ops::conv2d_3x3_nhwc(zc, 64u, 64u, 4u, f64a, 64u, 64u, 64u, 1u, l0, scratch, pool, &macs);
                relu_inplace(f64a, 64u * 64u * 64u);
                run_tb(r2, f64a, 64u, 64u, f64b, tmp64, scratch, pool, &macs);
                run_tb(r3, f64b, 64u, 64u, f64a, tmp64, scratch, pool, &macs);
                run_tb(r4, f64a, 64u, 64u, f64b, tmp64, scratch, pool, &macs);
                sdxs_ops::upsample_nearest_2x_nhwc(f64b, 64u, 64u, 64u, f128a, pool);
            }
            {
                ArenaScope s128_scope(scratch);
                float* f128b = scratch.alloc<float>(128u * 128u * 64u);
                float* tmp128 = scratch.alloc<float>(128u * 128u * 64u);
                sdxs_ops::conv2d_3x3_nhwc(f128a, 128u, 128u, 64u, f128b, 128u, 128u, 64u, 1u, l6, scratch, pool, &macs);
                run_tb(r7, f128b, 128u, 128u, f128a, tmp128, scratch, pool, &macs);
                run_tb(r8, f128a, 128u, 128u, f128b, tmp128, scratch, pool, &macs);
                run_tb(r9, f128b, 128u, 128u, f128a, tmp128, scratch, pool, &macs);
                sdxs_ops::upsample_nearest_2x_nhwc(f128a, 128u, 128u, 64u, f256a, pool);
            }
        }
        {
            ArenaScope s256_scope(scratch);
            float* f256b = scratch.alloc<float>(256u * 256u * 64u);
            float* tmp256 = scratch.alloc<float>(256u * 256u * 64u);
            sdxs_ops::conv2d_3x3_nhwc(f256a, 256u, 256u, 64u, f256b, 256u, 256u, 64u, 1u, l11, scratch, pool, &macs);
            run_tb(r12, f256b, 256u, 256u, f256a, tmp256, scratch, pool, &macs);
            run_tb(r13, f256a, 256u, 256u, f256b, tmp256, scratch, pool, &macs);
            run_tb(r14, f256b, 256u, 256u, f256a, tmp256, scratch, pool, &macs);
        }

        if (!use_strip_tiling) {
            float* f512a = scratch.alloc<float>(512u * 512u * 64u);
            float* f512b = scratch.alloc<float>(512u * 512u * 64u);
            float* tmp512 = scratch.alloc<float>(512u * 512u * 64u);
            float* rgb = scratch.alloc<float>(512u * 512u * 3u);
            sdxs_ops::upsample_nearest_2x_nhwc(f256a, 256u, 256u, 64u, f512a, pool);
            sdxs_ops::conv2d_3x3_nhwc(f512a, 512u, 512u, 64u, f512b, 512u, 512u, 64u, 1u, l16, scratch, pool, &macs);
            run_tb(r17, f512b, 512u, 512u, f512a, tmp512, scratch, pool, &macs);
            sdxs_ops::conv2d_3x3_nhwc(f512a, 512u, 512u, 64u, rgb, 512u, 512u, 3u, 1u, l18, scratch, pool, &macs);
            for (uint32_t p = 0; p < 512u * 512u; ++p) {
                out_rgba[p * 4u + 0] = static_cast<uint8_t>(math::round_to_int(math::clampf(rgb[p * 3u + 0], 0.0f, 1.0f) * 255.0f));
                out_rgba[p * 4u + 1] = static_cast<uint8_t>(math::round_to_int(math::clampf(rgb[p * 3u + 1], 0.0f, 1.0f) * 255.0f));
                out_rgba[p * 4u + 2] = static_cast<uint8_t>(math::round_to_int(math::clampf(rgb[p * 3u + 2], 0.0f, 1.0f) * 255.0f));
                out_rgba[p * 4u + 3] = 255u;
            }
            if (out_macs) *out_macs += macs;
            return;
        }

        // Exact Strip-Tiled final 512x512 stage (l15 up2x -> l16 -> r17(c0,c2,c4) -> l18).
        // Total 3x3 conv radius = 5 rows at 512 res => exact 5-row halo on top and bottom!
        // kStripRows=16 => kMaxExtH=26 => ~10.2 MB/thread => ~58 MB peak Arena total on 4T!
        constexpr uint32_t kStripRows = 16u;
        constexpr uint32_t kNumStrips = 512u / kStripRows;
        constexpr uint32_t kHalo = 5u;
        constexpr uint32_t kMaxExtH = kStripRows + 2u * kHalo; // 26 rows
        const uint32_t nt = pool ? pool->num_threads() : 1u;
        const size_t per_thread_floats = static_cast<size_t>(kMaxExtH) * 512u * 64u;
        float* s_up  = scratch.alloc<float>(static_cast<size_t>(nt) * per_thread_floats);
        float* s_a   = scratch.alloc<float>(static_cast<size_t>(nt) * per_thread_floats);
        float* s_b   = scratch.alloc<float>(static_cast<size_t>(nt) * per_thread_floats);
        float* s_col = scratch.alloc<float>(static_cast<size_t>(nt) * 256u * 576u);
        float* s_rgb = scratch.alloc<float>(static_cast<size_t>(nt) * kMaxExtH * 512u * 3u);

        uint64_t strip_macs[MAX_THREADS] = {0};
        auto do_strips = [&](uint32_t tid, uint32_t st0, uint32_t st1) {
            uint32_t t = tid < nt ? tid : 0u;
            float* up  = s_up  + static_cast<size_t>(t) * per_thread_floats;
            float* a   = s_a   + static_cast<size_t>(t) * per_thread_floats;
            float* b   = s_b   + static_cast<size_t>(t) * per_thread_floats;
            float* col = s_col + static_cast<size_t>(t) * 256u * 576u;
            float* rgb = s_rgb + static_cast<size_t>(t) * kMaxExtH * 512u * 3u;
            uint64_t lm = 0;

            for (uint32_t st = st0; st < st1; ++st) {
                uint32_t oy0 = st * kStripRows;
                uint32_t oy1 = oy0 + kStripRows;
                uint32_t ey0 = oy0 > kHalo ? (oy0 - kHalo) : 0u;
                uint32_t ey1 = (oy1 + kHalo < 512u) ? (oy1 + kHalo) : 512u;
                uint32_t eh  = ey1 - ey0;
                bool pad_top = (ey0 == 0u);
                bool pad_bot = (ey1 == 512u);

                // Upsample 2x directly from f256a into extended strip buffer
                for (uint32_t y = 0; y < eh; ++y) {
                    uint32_t src_y = (ey0 + y) >> 1;
                    const float* srow = f256a + static_cast<size_t>(src_y) * 256u * 64u;
                    float* drow = up + static_cast<size_t>(y) * 512u * 64u;
                    for (uint32_t x = 0; x < 256u; ++x) {
                        const float* sp = srow + static_cast<size_t>(x) * 64u;
                        mem_copy(drow + static_cast<size_t>(2u * x) * 64u, sp, 64u * sizeof(float));
                        mem_copy(drow + static_cast<size_t>(2u * x + 1u) * 64u, sp, 64u * sizeof(float));
                    }
                }
                const size_t n64 = static_cast<size_t>(eh) * 512u * 64u;
                // l16 -> a
                conv3x3_strip_f32(up, eh, 512u, 64u, a, 64u, l16, pad_top, pad_bot, col, &lm);
                // r17: c0 -> relu -> b -> c2 -> relu -> up -> c4 -> b -> relu(b + a) -> a
                conv3x3_strip_f32(a,  eh, 512u, 64u, b,  64u, r17.c0, pad_top, pad_bot, col, &lm);
                relu_inplace(b, n64);
                conv3x3_strip_f32(b,  eh, 512u, 64u, up, 64u, r17.c2, pad_top, pad_bot, col, &lm);
                relu_inplace(up, n64);
                conv3x3_strip_f32(up, eh, 512u, 64u, b,  64u, r17.c4, pad_top, pad_bot, col, &lm);
                for (size_t i = 0; i < n64; ++i) {
                    float v = b[i] + a[i];
                    a[i] = v > 0.0f ? v : 0.0f;
                }
                // l18 -> rgb (only need valid inner rows [oy0-ey0 .. oy1-ey0))
                conv3x3_strip_f32(a, eh, 512u, 64u, rgb, 3u, l18, pad_top, pad_bot, col, &lm);
                uint32_t valid_off = oy0 - ey0;
                for (uint32_t y = 0; y < kStripRows; ++y) {
                    const float* srgb_r = rgb + static_cast<size_t>(valid_off + y) * 512u * 3u;
                    uint8_t* dst = out_rgba + static_cast<size_t>(oy0 + y) * 512u * 4u;
                    for (uint32_t x = 0; x < 512u; ++x) {
                        dst[x * 4u + 0] = static_cast<uint8_t>(math::round_to_int(math::clampf(srgb_r[x * 3u + 0], 0.0f, 1.0f) * 255.0f));
                        dst[x * 4u + 1] = static_cast<uint8_t>(math::round_to_int(math::clampf(srgb_r[x * 3u + 1], 0.0f, 1.0f) * 255.0f));
                        dst[x * 4u + 2] = static_cast<uint8_t>(math::round_to_int(math::clampf(srgb_r[x * 3u + 2], 0.0f, 1.0f) * 255.0f));
                        dst[x * 4u + 3] = 255u;
                    }
                }
            }
            if (tid < MAX_THREADS) strip_macs[tid] += lm;
        };
        if (pool && pool->num_threads() > 1) pool->for_each(kNumStrips, 1u, do_strips);
        else do_strips(0, 0, kNumStrips);
        for (uint32_t t = 0; t < MAX_THREADS; ++t) macs += strip_macs[t];
        if (out_macs) *out_macs += macs;
    }
};

// =============================================================================
// 4. Unified SDXS-512-DreamShaper 1-Step Open-Vocabulary Pipeline
// =============================================================================
struct SdxsPipeline {
    static constexpr float kSampleCoeff = 14.642591f;
    static constexpr float kNoiseCoeff  = -14.579279f;

    SdxsClipEncoder clip;
    SdxsUnet        unet;
    SdxsTaesdDecoder taesd;

    bool all_loaded() const { return clip.loaded && unet.loaded && taesd.loaded; }

    bool generate(const char* prompt, uint64_t seed, uint8_t* out_rgba_512,
                  Arena& arena, ThreadPool* pool, StageProfile* prof, double (*now_us_fn)()) const {
        if (!all_loaded() || !out_rgba_512) return false;
        arena.reset();
        arena.reset_peak();
        if (prof) mem_zero(prof, sizeof(StageProfile));

        double t_start = now_us_fn ? now_us_fn() : 0.0;
        double t0 = t_start, t1 = t_start;
        uint64_t m_clip = 0, m_unet = 0, m_dec = 0;

        float* text_emb = arena.alloc<float>(77u * 768u);
        float* z_nhwc   = arena.alloc<float>(64u * 64u * 4u);
        float* eps_nhwc = arena.alloc<float>(64u * 64u * 4u);
        if (!text_emb || !z_nhwc || !eps_nhwc) return false;

        // 1. CLIP text encoding
        clip.forward(prompt, text_emb, arena, pool, &m_clip);
        t1 = now_us_fn ? now_us_fn() : 0.0;
        if (prof) {
            prof->time_us[static_cast<size_t>(StageId::TextEncoder)] = static_cast<uint64_t>(t1 - t0);
            prof->macs[static_cast<size_t>(StageId::TextEncoder)] = m_clip;
        }
        t0 = t1;

        // 2. Initial standard normal latent noise [64, 64, 4] (NCHW order for exact parity with PyTorch randn!)
        {
            math::Rng rng; rng.seed(seed);
            float* z_nchw = arena.alloc<float>(4u * 64u * 64u);
            if (!z_nchw) return false;
            rng.fill_normal(z_nchw, 4u * 64u * 64u, 1.0f);
            for (uint32_t c = 0; c < 4u; ++c)
                for (uint32_t p = 0; p < 64u * 64u; ++p)
                    z_nhwc[p * 4u + c] = z_nchw[c * 64u * 64u + p];
        }

        // 3. Single-step distilled UNet forward
        unet.forward(z_nhwc, text_emb, eps_nhwc, arena, pool, &m_unet);
        for (uint32_t i = 0; i < 64u * 64u * 4u; ++i) {
            z_nhwc[i] = kSampleCoeff * z_nhwc[i] + kNoiseCoeff * eps_nhwc[i];
        }
        t1 = now_us_fn ? now_us_fn() : 0.0;
        if (prof) {
            prof->time_us[static_cast<size_t>(StageId::DiT_FFN)] = static_cast<uint64_t>(t1 - t0);
            prof->macs[static_cast<size_t>(StageId::DiT_FFN)] = m_unet;
        }
        t0 = t1;

        // 4. TAESD decode -> 512x512 RGBA
        taesd.decode(z_nhwc, out_rgba_512, arena, pool, true, &m_dec);
        t1 = now_us_fn ? now_us_fn() : 0.0;
        if (prof) {
            prof->time_us[static_cast<size_t>(StageId::Decoder_Strips)] = static_cast<uint64_t>(t1 - t0);
            prof->macs[static_cast<size_t>(StageId::Decoder_Strips)] = m_dec;
            prof->total_us = static_cast<uint64_t>(t1 - t_start);
            prof->total_macs = m_clip + m_unet + m_dec;
            prof->peak_arena_bytes = arena.peak;
            prof->steps_run = 1u;
            prof->cfg_passes = 1u;
            prof->threads_used = pool ? pool->num_threads() : 1u;
            prof->precision_tier = static_cast<uint32_t>(PrecisionTier::W8A7_DOT);
            prof->output_w = 512u;
            prof->output_h = 512u;
            prof->latent_w = 64u;
            prof->latent_h = 64u;
            prof->weight_bytes = static_cast<uint32_t>(clip.view.total_bytes + unet.view.total_bytes + taesd.view.total_bytes);
        }
        return true;
    }
};

} // namespace bt2i
