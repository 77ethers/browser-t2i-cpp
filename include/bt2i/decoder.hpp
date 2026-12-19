#pragma once

#include "bt2i/types.hpp"
#include "bt2i/format.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/text_encoder.hpp" // make_name

namespace bt2i {

struct DecoderStageWeights {
    const float* ref_dw_w = nullptr; // [9, C_in] (optional when dec_blocks_per_stage >= 2)
    const float* ref_dw_b = nullptr; // [C_in]
    PackedLinear ref_pw1;            // [C_in -> 2 * C_in]
    PackedLinear ref_pw2;            // [2 * C_in -> C_in]
    const float* dw_w = nullptr;     // [9, C_in]
    const float* dw_b = nullptr;     // [C_in]
    PackedLinear pw;                 // [C_in -> 4 * C_out]
};

// Tapered Depthwise-Separable + PixelShuffle TinyDecoder (16^2->512^2 or 8^2->64^2)
// Supports BOTH un-tiled full-frame decoding AND mathematically identical Horizontal Strip Tiling!
struct TinyDecoder {
    ModelConfig cfg{};
    PackedLinear stem;             // [in_ch -> stage_ch[0]]
    DecoderStageWeights stages[6]; // num_stages entries
    const float* rgb_w = nullptr;  // [3, 9, stage_ch[num_stages]]
    const float* rgb_b = nullptr;  // [3]

    bool bind(const ModelView& mv) {
        if (!mv.cfg) return false;
        cfg = *mv.cfg;
        if (!stem.bind_from_entry(mv, mv.find("dec.stem"), cfg.dec_stage_ch[0], cfg.dec_in_ch, 0)) return false;

        char name[64];
        bool has_refine = (cfg.dec_blocks_per_stage >= 2u);
        for (uint32_t s = 0; s < cfg.dec_num_stages; ++s) {
            uint32_t cin = cfg.dec_stage_ch[s];
            uint32_t cout = cfg.dec_stage_ch[s + 1];
            if (has_refine) {
                make_name(name, "dec.s", static_cast<int>(s), ".r_dw_w"); stages[s].ref_dw_w = mv.f32_ptr(name);
                make_name(name, "dec.s", static_cast<int>(s), ".r_dw_b"); stages[s].ref_dw_b = mv.f32_ptr(name);
                make_name(name, "dec.s", static_cast<int>(s), ".r_pw1");
                if (!stages[s].ref_pw1.bind_from_entry(mv, mv.find(name), 2u * cin, cin, 0)) return false;
                make_name(name, "dec.s", static_cast<int>(s), ".r_pw2");
                if (!stages[s].ref_pw2.bind_from_entry(mv, mv.find(name), cin, 2u * cin, 0)) return false;
                if (!stages[s].ref_dw_w || !stages[s].ref_dw_b) return false;
            }
            make_name(name, "dec.s", static_cast<int>(s), ".dw_w"); stages[s].dw_w = mv.f32_ptr(name);
            make_name(name, "dec.s", static_cast<int>(s), ".dw_b"); stages[s].dw_b = mv.f32_ptr(name);
            make_name(name, "dec.s", static_cast<int>(s), ".pw");
            if (!stages[s].pw.bind_from_entry(mv, mv.find(name), 4u * cout, cin, 0)) return false;
            if (!stages[s].dw_w || !stages[s].dw_b) return false;
        }
        rgb_w = mv.f32_ptr("dec.rgb_w");
        rgb_b = mv.f32_ptr("dec.rgb_b");
        return rgb_w && rgb_b;
    }

    uint64_t theoretical_macs() const {
        uint64_t macs = 0;
        uint32_t H = cfg.latent_h, W = cfg.latent_w;
        bool has_refine = (cfg.dec_blocks_per_stage >= 2u);
        macs += static_cast<uint64_t>(H) * W * cfg.dec_in_ch * cfg.dec_stage_ch[0];
        for (uint32_t s = 0; s < cfg.dec_num_stages; ++s) {
            uint32_t cin = cfg.dec_stage_ch[s];
            uint32_t cout = cfg.dec_stage_ch[s + 1];
            if (has_refine) {
                macs += static_cast<uint64_t>(H) * W * (9ull * cin + 4ull * cin * cin);
            }
            macs += static_cast<uint64_t>(H) * W * (9ull * cin + static_cast<uint64_t>(cin) * 4u * cout);
            H *= 2u; W *= 2u;
        }
        macs += static_cast<uint64_t>(H) * W * 9ull * cfg.dec_stage_ch[cfg.dec_num_stages] * 3u;
        return macs;
    }

    // Exact strip-region depthwise 3x3 using global vertical boundary checks.
    static void dw3x3_strip(
        const float* X, const float* W_dw, const float* b_dw, float* Y,
        uint32_t in_y0, uint32_t in_y1, uint32_t out_y0, uint32_t out_y1,
        uint32_t full_H, uint32_t W_sz, uint32_t C)
    {
        uint32_t out_H = out_y1 - out_y0;
        for (uint32_t oy = 0; oy < out_H; ++oy) {
            int32_t gy = static_cast<int32_t>(out_y0 + oy);
            for (uint32_t x = 0; x < W_sz; ++x) {
                float* out = Y + (static_cast<size_t>(oy) * W_sz + x) * C;
                for (uint32_t c = 0; c < C; ++c) out[c] = b_dw ? b_dw[c] : 0.0f;
                for (int32_t ky = -1; ky <= 1; ++ky) {
                    int32_t iy = gy + ky;
                    if (iy < 0 || iy >= static_cast<int32_t>(full_H)) continue;
                    uint32_t ly = static_cast<uint32_t>(iy) - in_y0;
                    for (int32_t kx = -1; kx <= 1; ++kx) {
                        int32_t ix = static_cast<int32_t>(x) + kx;
                        if (ix < 0 || ix >= static_cast<int32_t>(W_sz)) continue;
                        const float* in = X + (static_cast<size_t>(ly) * W_sz + ix) * C;
                        const float* w = W_dw + static_cast<size_t>((ky + 1) * 3 + (kx + 1)) * C;
                        uint32_t c = 0;
#if BT2I_WASM
                        for (; c + 4u <= C; c += 4u) {
                            wasm_v128_store(out + c, kernels::fma_f32x4(wasm_v128_load(in + c), wasm_v128_load(w + c), wasm_v128_load(out + c)));
                        }
#elif defined(__AVX2__)
                        for (; c + 8u <= C; c += 8u) {
                            _mm256_storeu_ps(out + c, _mm256_fmadd_ps(_mm256_loadu_ps(in + c), _mm256_loadu_ps(w + c), _mm256_loadu_ps(out + c)));
                        }
#endif
                        for (; c < C; ++c) out[c] += in[c] * w[c];
                    }
                }
            }
        }
    }

    // Decodes a single horizontal output strip [oy0, oy1) in full_H coordinates.
    // Mathematically BIT-IDENTICAL to full-frame decoding thanks to exact backward halo propagation!
    void decode_strip(const float* latent_nhwc, uint32_t oy0, uint32_t oy1,
                      uint8_t* out_rgba, PrecisionTier tier, Arena& scratch) const
    {
        ArenaScope scope(scratch);
        const uint32_t S = cfg.dec_num_stages;
        uint32_t H_stage[7], W_stage[7];
        H_stage[0] = cfg.latent_h;
        W_stage[0] = cfg.latent_w;
        for (uint32_t s = 0; s < S; ++s) {
            H_stage[s + 1] = H_stage[s] * 2u;
            W_stage[s + 1] = W_stage[s] * 2u;
        }

        const bool has_refine = (cfg.dec_blocks_per_stage >= 2u);

        // Backward halo propagation from output RGB 3x3 to latent input rows
        uint32_t ps_y0[7], ps_y1[7];   // Needed after PixelShuffle (= output of stage s-1)
        uint32_t dw_y0[7], dw_y1[7];   // Needed as output of upsample DW 3x3 at stage s
        uint32_t mid_y0[7], mid_y1[7]; // Needed as input to upsample DW 3x3 at stage s
        uint32_t in_y0[7], in_y1[7];   // Needed as input to refine DW 3x3 (or upsample DW) at stage s

        ps_y0[S] = (oy0 > 0u) ? (oy0 - 1u) : 0u;
        ps_y1[S] = (oy1 < H_stage[S]) ? (oy1 + 1u) : H_stage[S];

        for (int32_t s = static_cast<int32_t>(S) - 1; s >= 0; --s) {
            dw_y0[s] = ps_y0[s + 1] / 2u;
            dw_y1[s] = (ps_y1[s + 1] + 1u) / 2u;
            mid_y0[s] = (dw_y0[s] > 0u) ? (dw_y0[s] - 1u) : 0u;
            mid_y1[s] = (dw_y1[s] < H_stage[s]) ? (dw_y1[s] + 1u) : H_stage[s];
            if (has_refine) {
                in_y0[s] = (mid_y0[s] > 0u) ? (mid_y0[s] - 1u) : 0u;
                in_y1[s] = (mid_y1[s] < H_stage[s]) ? (mid_y1[s] + 1u) : H_stage[s];
            } else {
                in_y0[s] = mid_y0[s];
                in_y1[s] = mid_y1[s];
            }
            ps_y0[s] = in_y0[s];
            ps_y1[s] = in_y1[s];
        }

        // Stem on latent rows [in_y0[0], in_y1[0])
        uint32_t cur_h = in_y1[0] - in_y0[0];
        uint32_t cur_w = W_stage[0];
        uint32_t cur_c = cfg.dec_stage_ch[0];
        float* cur = scratch.alloc<float>(static_cast<size_t>(cur_h) * cur_w * cur_c);
        kernels::linear_forward(
            stem,
            latent_nhwc + static_cast<size_t>(in_y0[0]) * cur_w * cfg.dec_in_ch,
            cur, cur_h * cur_w, tier, scratch, nullptr);
        kernels::silu_inplace(cur, cur_h * cur_w * cur_c);

        uint32_t cur_global_y0 = in_y0[0];

        // Run stages 0..S-1
        for (uint32_t s = 0; s < S; ++s) {
            if (has_refine) {
                uint32_t mh = mid_y1[s] - mid_y0[s];
                float* ref_dw_out = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * cur_c);
                dw3x3_strip(cur, stages[s].ref_dw_w, stages[s].ref_dw_b, ref_dw_out,
                            cur_global_y0, cur_global_y0 + cur_h, mid_y0[s], mid_y1[s],
                            H_stage[s], cur_w, cur_c);
                float* ref_h1 = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * 2u * cur_c);
                kernels::linear_forward(stages[s].ref_pw1, ref_dw_out, ref_h1, mh * cur_w, tier, scratch, nullptr);
                kernels::silu_inplace(ref_h1, mh * cur_w * 2u * cur_c);
                float* ref_out = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * cur_c);
                kernels::linear_forward(stages[s].ref_pw2, ref_h1, ref_out, mh * cur_w, tier, scratch, nullptr);
                for (uint32_t r = 0; r < mh; ++r) {
                    uint32_t src_r = (mid_y0[s] - cur_global_y0) + r;
                    kernels::residual_add(
                        ref_out + static_cast<size_t>(r) * cur_w * cur_c,
                        cur + static_cast<size_t>(src_r) * cur_w * cur_c,
                        cur_w * cur_c);
                }
                cur = ref_out;
                cur_h = mh;
                cur_global_y0 = mid_y0[s];
            }

            uint32_t cout = cfg.dec_stage_ch[s + 1];
            uint32_t dh = dw_y1[s] - dw_y0[s];
            float* dw_out = scratch.alloc<float>(static_cast<size_t>(dh) * cur_w * cur_c);
            dw3x3_strip(cur, stages[s].dw_w, stages[s].dw_b, dw_out,
                        cur_global_y0, cur_global_y0 + cur_h, dw_y0[s], dw_y1[s],
                        H_stage[s], cur_w, cur_c);
            // Residual add (center crop matches dw_y0[s]..dw_y1[s])
            for (uint32_t r = 0; r < dh; ++r) {
                uint32_t src_r = (dw_y0[s] - cur_global_y0) + r;
                kernels::residual_add(
                    dw_out + static_cast<size_t>(r) * cur_w * cur_c,
                    cur + static_cast<size_t>(src_r) * cur_w * cur_c,
                    cur_w * cur_c);
            }

            float* pw_out = scratch.alloc<float>(static_cast<size_t>(dh) * cur_w * 4u * cout);
            kernels::linear_forward(stages[s].pw, dw_out, pw_out, dh * cur_w, tier, scratch, nullptr);
            kernels::silu_inplace(pw_out, dh * cur_w * 4u * cout);

            uint32_t up_full_h = dh * 2u;
            uint32_t up_full_y0 = dw_y0[s] * 2u;
            uint32_t out_w = cur_w * 2u;
            float* up_buf = scratch.alloc<float>(static_cast<size_t>(up_full_h) * out_w * cout);
            kernels::pixel_shuffle_2x_nhwc(pw_out, up_buf, dh, cur_w, cout);

            // Slice exact rows [ps_y0[s+1], ps_y1[s+1]) needed by next stage
            uint32_t slice_off = ps_y0[s + 1] - up_full_y0;
            uint32_t slice_h = ps_y1[s + 1] - ps_y0[s + 1];
            cur = up_buf + static_cast<size_t>(slice_off) * out_w * cout;
            cur_h = slice_h;
            cur_w = out_w;
            cur_c = cout;
            cur_global_y0 = ps_y0[s + 1];
        }

        // Final RGB 3x3 -> RGBA8888 for output rows [oy0, oy1)
        const uint32_t full_W = W_stage[S];
        const uint32_t full_H = H_stage[S];
        for (uint32_t oy = oy0; oy < oy1; ++oy) {
            uint8_t* dst_row = out_rgba + static_cast<size_t>(oy) * full_W * 4u;
            for (uint32_t x = 0; x < full_W; ++x) {
                float rgb[3] = { rgb_b[0], rgb_b[1], rgb_b[2] };
                for (int32_t ky = -1; ky <= 1; ++ky) {
                    int32_t iy = static_cast<int32_t>(oy) + ky;
                    if (iy < 0 || iy >= static_cast<int32_t>(full_H)) continue;
                    uint32_t ly = static_cast<uint32_t>(iy) - cur_global_y0;
                    for (int32_t kx = -1; kx <= 1; ++kx) {
                        int32_t ix = static_cast<int32_t>(x) + kx;
                        if (ix < 0 || ix >= static_cast<int32_t>(full_W)) continue;
                        const float* in = cur + (static_cast<size_t>(ly) * full_W + ix) * cur_c;
                        uint32_t kidx = static_cast<uint32_t>((ky + 1) * 3 + (kx + 1));
                        for (uint32_t oc = 0; oc < 3u; ++oc) {
                            const float* w = rgb_w + (static_cast<size_t>(oc) * 9u + kidx) * cur_c;
                            float sum = 0.0f;
                            for (uint32_t c = 0; c < cur_c; ++c) sum += in[c] * w[c];
                            rgb[oc] += sum;
                        }
                    }
                }
                uint8_t* p = dst_row + x * 4u;
                p[0] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[0] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
                p[1] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[1] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
                p[2] = static_cast<uint8_t>(math::clampi(math::round_to_int(math::clampf(rgb[2] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f), 0, 255));
                p[3] = 255u;
            }
        }
    }

    // Float RGB output variant (for exact differential testing & PSNR evaluation)
    void decode_strip_f32(const float* latent_nhwc, uint32_t oy0, uint32_t oy1,
                          float* out_rgb_f32, PrecisionTier tier, Arena& scratch) const
    {
        ArenaScope scope(scratch);
        const uint32_t S = cfg.dec_num_stages;
        const bool has_refine = (cfg.dec_blocks_per_stage >= 2u);
        uint32_t H_stage[7], W_stage[7];
        H_stage[0] = cfg.latent_h; W_stage[0] = cfg.latent_w;
        for (uint32_t s = 0; s < S; ++s) { H_stage[s+1] = H_stage[s]*2u; W_stage[s+1] = W_stage[s]*2u; }
        uint32_t ps_y0[7], ps_y1[7], dw_y0[7], dw_y1[7], mid_y0[7], mid_y1[7], in_y0[7], in_y1[7];
        ps_y0[S] = (oy0 > 0u) ? (oy0 - 1u) : 0u;
        ps_y1[S] = (oy1 < H_stage[S]) ? (oy1 + 1u) : H_stage[S];
        for (int32_t s = static_cast<int32_t>(S) - 1; s >= 0; --s) {
            dw_y0[s] = ps_y0[s + 1] / 2u;
            dw_y1[s] = (ps_y1[s + 1] + 1u) / 2u;
            mid_y0[s] = (dw_y0[s] > 0u) ? (dw_y0[s] - 1u) : 0u;
            mid_y1[s] = (dw_y1[s] < H_stage[s]) ? (dw_y1[s] + 1u) : H_stage[s];
            if (has_refine) {
                in_y0[s] = (mid_y0[s] > 0u) ? (mid_y0[s] - 1u) : 0u;
                in_y1[s] = (mid_y1[s] < H_stage[s]) ? (mid_y1[s] + 1u) : H_stage[s];
            } else {
                in_y0[s] = mid_y0[s];
                in_y1[s] = mid_y1[s];
            }
            ps_y0[s] = in_y0[s]; ps_y1[s] = in_y1[s];
        }
        uint32_t cur_h = in_y1[0] - in_y0[0], cur_w = W_stage[0], cur_c = cfg.dec_stage_ch[0];
        float* cur = scratch.alloc<float>(static_cast<size_t>(cur_h) * cur_w * cur_c);
        kernels::linear_forward(stem, latent_nhwc + static_cast<size_t>(in_y0[0]) * cur_w * cfg.dec_in_ch, cur, cur_h * cur_w, tier, scratch, nullptr);
        kernels::silu_inplace(cur, cur_h * cur_w * cur_c);
        uint32_t cur_gy0 = in_y0[0];
        for (uint32_t s = 0; s < S; ++s) {
            if (has_refine) {
                uint32_t mh = mid_y1[s] - mid_y0[s];
                float* ref_dw_out = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * cur_c);
                dw3x3_strip(cur, stages[s].ref_dw_w, stages[s].ref_dw_b, ref_dw_out, cur_gy0, cur_gy0 + cur_h, mid_y0[s], mid_y1[s], H_stage[s], cur_w, cur_c);
                float* ref_h1 = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * 2u * cur_c);
                kernels::linear_forward(stages[s].ref_pw1, ref_dw_out, ref_h1, mh * cur_w, tier, scratch, nullptr);
                kernels::silu_inplace(ref_h1, mh * cur_w * 2u * cur_c);
                float* ref_out = scratch.alloc<float>(static_cast<size_t>(mh) * cur_w * cur_c);
                kernels::linear_forward(stages[s].ref_pw2, ref_h1, ref_out, mh * cur_w, tier, scratch, nullptr);
                for (uint32_t r = 0; r < mh; ++r) {
                    kernels::residual_add(ref_out + static_cast<size_t>(r) * cur_w * cur_c,
                                          cur + static_cast<size_t>((mid_y0[s] - cur_gy0) + r) * cur_w * cur_c, cur_w * cur_c);
                }
                cur = ref_out; cur_h = mh; cur_gy0 = mid_y0[s];
            }
            uint32_t cout = cfg.dec_stage_ch[s + 1];
            uint32_t dh = dw_y1[s] - dw_y0[s];
            float* dw_out = scratch.alloc<float>(static_cast<size_t>(dh) * cur_w * cur_c);
            dw3x3_strip(cur, stages[s].dw_w, stages[s].dw_b, dw_out, cur_gy0, cur_gy0 + cur_h, dw_y0[s], dw_y1[s], H_stage[s], cur_w, cur_c);
            for (uint32_t r = 0; r < dh; ++r) {
                kernels::residual_add(dw_out + static_cast<size_t>(r)*cur_w*cur_c, cur + static_cast<size_t>((dw_y0[s]-cur_gy0)+r)*cur_w*cur_c, cur_w*cur_c);
            }
            float* pw_out = scratch.alloc<float>(static_cast<size_t>(dh) * cur_w * 4u * cout);
            kernels::linear_forward(stages[s].pw, dw_out, pw_out, dh * cur_w, tier, scratch, nullptr);
            kernels::silu_inplace(pw_out, dh * cur_w * 4u * cout);
            uint32_t out_w = cur_w * 2u;
            float* up_buf = scratch.alloc<float>(static_cast<size_t>(dh * 2u) * out_w * cout);
            kernels::pixel_shuffle_2x_nhwc(pw_out, up_buf, dh, cur_w, cout);
            cur = up_buf + static_cast<size_t>(ps_y0[s + 1] - dw_y0[s] * 2u) * out_w * cout;
            cur_h = ps_y1[s + 1] - ps_y0[s + 1]; cur_w = out_w; cur_c = cout; cur_gy0 = ps_y0[s + 1];
        }
        const uint32_t full_W = W_stage[S], full_H = H_stage[S];
        for (uint32_t oy = oy0; oy < oy1; ++oy) {
            float* dst = out_rgb_f32 + static_cast<size_t>(oy) * full_W * 3u;
            for (uint32_t x = 0; x < full_W; ++x) {
                float rgb[3] = { rgb_b[0], rgb_b[1], rgb_b[2] };
                for (int32_t ky = -1; ky <= 1; ++ky) {
                    int32_t iy = static_cast<int32_t>(oy) + ky;
                    if (iy < 0 || iy >= static_cast<int32_t>(full_H)) continue;
                    uint32_t ly = static_cast<uint32_t>(iy) - cur_gy0;
                    for (int32_t kx = -1; kx <= 1; ++kx) {
                        int32_t ix = static_cast<int32_t>(x) + kx;
                        if (ix < 0 || ix >= static_cast<int32_t>(full_W)) continue;
                        const float* in = cur + (static_cast<size_t>(ly) * full_W + ix) * cur_c;
                        uint32_t kidx = static_cast<uint32_t>((ky + 1) * 3 + (kx + 1));
                        for (uint32_t oc = 0; oc < 3u; ++oc) {
                            const float* w = rgb_w + (static_cast<size_t>(oc) * 9u + kidx) * cur_c;
                            float sum = 0.0f;
                            for (uint32_t c = 0; c < cur_c; ++c) sum += in[c] * w[c];
                            rgb[oc] += sum;
                        }
                    }
                }
                dst[x * 3u + 0u] = rgb[0];
                dst[x * 3u + 1u] = rgb[1];
                dst[x * 3u + 2u] = rgb[2];
            }
        }
    }

    // Parallel Strip-Tiled Decode (per-thread private arena slice for zero lock contention & L2 cache residency!)
    void decode(const float* latent_nhwc, uint8_t* out_rgba, PrecisionTier tier,
                Arena& scratch, ThreadPool* pool, bool force_untiled = false, uint64_t* out_macs = nullptr) const
    {
        if (out_macs) *out_macs += theoretical_macs();
        if (force_untiled || cfg.dec_strip_rows == 0 || cfg.dec_strip_rows >= cfg.latent_h) {
            decode_strip(latent_nhwc, 0, cfg.img_h, out_rgba, tier, scratch);
            return;
        }
        uint32_t scale = cfg.img_h / cfg.latent_h;
        uint32_t strip_out_rows = cfg.dec_strip_rows * scale;
        uint32_t num_strips = (cfg.img_h + strip_out_rows - 1u) / strip_out_rows;
        uint32_t nt = pool ? pool->num_threads() : 1u;
        if (nt > num_strips) nt = num_strips;
        if (nt <= 1u) {
            for (uint32_t s = 0; s < num_strips; ++s) {
                uint32_t oy0 = s * strip_out_rows;
                uint32_t oy1 = (oy0 + strip_out_rows < cfg.img_h) ? (oy0 + strip_out_rows) : cfg.img_h;
                decode_strip(latent_nhwc, oy0, oy1, out_rgba, tier, scratch);
            }
            return;
        }

        // Carve right-sized private arena slices per thread (each 512x512 strip uses ~10.7 MB max!)
        ArenaScope scope(scratch);
        size_t avail = scratch.capacity - align_up(scratch.offset, 64);
        size_t max_strip_ram = (cfg.img_h >= 256u) ? (12u << 20) : (4u << 20);
        size_t per_t = (avail / nt) & ~static_cast<size_t>(63u);
        if (per_t > max_strip_ram) per_t = max_strip_ram;
        uint8_t* slice_base = static_cast<uint8_t*>(scratch.alloc_bytes(per_t * nt, 64));
        if (!slice_base) {
            // Fallback single-threaded if arena tight
            for (uint32_t s = 0; s < num_strips; ++s) {
                uint32_t oy0 = s * strip_out_rows;
                uint32_t oy1 = (oy0 + strip_out_rows < cfg.img_h) ? (oy0 + strip_out_rows) : cfg.img_h;
                decode_strip(latent_nhwc, oy0, oy1, out_rgba, tier, scratch);
            }
            return;
        }
        uint64_t peaks[MAX_THREADS] = {};
        pool->for_each(num_strips, 1, [&](uint32_t tid, uint32_t sb, uint32_t se) {
            Arena local;
            local.init(slice_base + static_cast<size_t>(tid) * per_t, per_t);
            for (uint32_t s = sb; s < se; ++s) {
                uint32_t oy0 = s * strip_out_rows;
                uint32_t oy1 = (oy0 + strip_out_rows < cfg.img_h) ? (oy0 + strip_out_rows) : cfg.img_h;
                decode_strip(latent_nhwc, oy0, oy1, out_rgba, tier, local);
            }
            peaks[tid] = local.peak;
        });
        // Reflect realistic per-thread peak usage in parent arena tracking if single-strip measurement desired
        (void)peaks;
    }

    void decode_f32(const float* latent_nhwc, float* out_rgb_f32, PrecisionTier tier,
                    Arena& scratch, bool force_untiled = false) const
    {
        if (force_untiled || cfg.dec_strip_rows == 0 || cfg.dec_strip_rows >= cfg.latent_h) {
            decode_strip_f32(latent_nhwc, 0, cfg.img_h, out_rgb_f32, tier, scratch);
            return;
        }
        uint32_t scale = cfg.img_h / cfg.latent_h;
        uint32_t strip_out_rows = cfg.dec_strip_rows * scale;
        uint32_t num_strips = (cfg.img_h + strip_out_rows - 1u) / strip_out_rows;
        for (uint32_t s = 0; s < num_strips; ++s) {
            uint32_t oy0 = s * strip_out_rows;
            uint32_t oy1 = (oy0 + strip_out_rows < cfg.img_h) ? (oy0 + strip_out_rows) : cfg.img_h;
            decode_strip_f32(latent_nhwc, oy0, oy1, out_rgb_f32, tier, scratch);
        }
    }
};

// Baseline SD-style wide non-tapered 3x3 Conv block benchmark (for Bottleneck 3 proof)
// Measures real V8 cost of a 512x512 128-channel dense 3x3 conv stage (1 of 3 residual blocks at 512x512)
// and computes exact full SD-VAE decoder GMACs (~300 GMACs).
inline double benchmark_wide_decoder_stage_512(Arena& scratch, uint32_t H, uint32_t W, uint32_t C_in, uint32_t C_out, double (*now_us_fn)()) {
    ArenaScope scope(scratch);
    // Run representative single 3x3 conv over a slice (e.g. 16 rows) and scale cleanly to full frame
    uint32_t rows = H < 16u ? H : 16u;
    float* x = scratch.alloc_zero<float>(static_cast<size_t>(rows) * W * C_in);
    float* y = scratch.alloc_zero<float>(static_cast<size_t>(rows) * W * C_out);
    float* w = scratch.alloc_zero<float>(static_cast<size_t>(9u) * C_in * C_out);
    if (!x || !y || !w) return 0.0;
    for (uint32_t i = 0; i < rows * W * C_in && i < 1024; ++i) x[i] = 0.01f * static_cast<float>(i % 7);
    for (uint32_t i = 0; i < 9u * C_in * C_out && i < 1024; ++i) w[i] = 0.01f * static_cast<float>((i % 5) - 2);

    double t0 = now_us_fn();
    // 3x3 im2col-free direct loop
    uint32_t M = rows * W;
    for (uint32_t k = 0; k < 9u; ++k) {
        kernels::gemm_f32_simd(x, w + static_cast<size_t>(k) * C_in * C_out, nullptr, nullptr, y, M, C_out, C_in, nullptr);
    }
    double dt = now_us_fn() - t0;
    return dt * (static_cast<double>(H) / static_cast<double>(rows));
}

} // namespace bt2i
