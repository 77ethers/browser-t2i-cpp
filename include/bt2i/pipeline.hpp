#pragma once

#include "bt2i/types.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/format.hpp"
#include "bt2i/tokenizer.hpp"
#include "bt2i/text_encoder.hpp"
#include "bt2i/dit.hpp"
#include "bt2i/decoder.hpp"
#include "bt2i/thread_pool.hpp"

namespace bt2i {

struct Pipeline {
    ModelView view;
    MiniTextEncoder text_enc;
    LatentDiT dit;
    TinyDecoder decoder;
    bool loaded = false;

    bool load_from_memory(const uint8_t* ptr, size_t size) {
        loaded = false;
        if (!view.bind(ptr, size)) return false;
        if (!text_enc.bind(view)) return false;
        if (!dit.bind(view)) return false;
        if (!decoder.bind(view)) return false;
        loaded = true;
        return true;
    }

    const ModelConfig& config() const { return *view.cfg; }

    // Runs full prompt -> RGBA8888 pipeline.
    // Returns false on OOM or unloaded model.
    bool generate(
        const char* prompt,
        uint32_t steps,
        uint32_t cfg_passes,
        float guidance_w,
        uint64_t seed,
        uint8_t* out_rgba,
        Arena& scratch,
        ThreadPool* pool,
        StageProfile* prof,
        double (*now_us_fn)() = nullptr,
        bool force_scalar = false,
        bool force_naive_attn = false,
        bool force_untiled_dec = false,
        bool use_scene_vocab = false) const
    {
        if (!loaded || !out_rgba) return false;
        const auto& cfg = *view.cfg;
        if (steps == 0) steps = cfg.default_steps;
        if (cfg_passes == 0) cfg_passes = cfg.default_cfg;
        if (guidance_w <= 0.0f) guidance_w = cfg.default_guidance;

        PrecisionTier tier = force_scalar ? PrecisionTier::FP32_SCALAR
                                          : static_cast<PrecisionTier>(cfg.precision);

        if (prof) {
            mem_zero(prof, sizeof(StageProfile));
            prof->output_w = cfg.img_w;
            prof->output_h = cfg.img_h;
            prof->latent_h = cfg.latent_h;
            prof->latent_w = cfg.latent_w;
            prof->weight_bytes = static_cast<uint32_t>(view.total_bytes);
            prof->precision_tier = static_cast<uint32_t>(tier);
            prof->threads_used = pool ? pool->num_threads() : 1u;
        }

        scratch.reset();
        scratch.reset_peak();
        auto tick = [&]() -> double { return now_us_fn ? now_us_fn() : 0.0; };
        double t_all = tick();

        // 1. Tokenize
        double t0 = tick();
        uint32_t tok_ids[MAX_SEQ_TEXT];
        uint32_t seq_len = 0;
        Tokenizer::encode(prompt, cfg.vocab_size, cfg.text_max_len, tok_ids, &seq_len, use_scene_vocab);
        if (seq_len < 4u) seq_len = 4u;
        if (prof && now_us_fn) prof->time_us[static_cast<size_t>(StageId::Tokenizer)] = static_cast<uint64_t>(now_us_fn() - t0);

        // Always encode fixed length or actual? Padding to min 4/16 helps alignment; DiT supports any text_len!
        // Use cfg.text_max_len for Base-120M worst-case consistency if prompt empty; else seq_len rounded up to 4.
        uint32_t enc_len = use_scene_vocab ? cfg.text_max_len : ((seq_len + 3u) & ~3u);
        if (enc_len > cfg.text_max_len) enc_len = cfg.text_max_len;

        // 2. Text Encoder
        t0 = tick();
        float* text_emb = scratch.alloc<float>(static_cast<size_t>(enc_len) * cfg.text_d_model);
        float* text_pooled = scratch.alloc<float>(cfg.text_d_model);
        if (!text_emb || !text_pooled) return false;
        uint64_t txt_macs = 0;
        text_enc.forward(tok_ids, enc_len, text_emb, text_pooled, tier, scratch, pool, &txt_macs);
        float* null_emb = nullptr;
        float* null_pooled = nullptr;
        if (cfg_passes == 2) {
            uint32_t null_ids[MAX_SEQ_TEXT] = {};
            null_ids[0] = Tokenizer::kBosId;
            null_ids[1] = Tokenizer::kEosId;
            null_emb = scratch.alloc<float>(static_cast<size_t>(enc_len) * cfg.text_d_model);
            null_pooled = scratch.alloc<float>(cfg.text_d_model);
            if (!null_emb || !null_pooled) return false;
            text_enc.forward(null_ids, enc_len, null_emb, null_pooled, tier, scratch, pool, &txt_macs);
        }
        if (prof) {
            if (now_us_fn) prof->time_us[static_cast<size_t>(StageId::TextEncoder)] = static_cast<uint64_t>(now_us_fn() - t0);
            prof->macs[static_cast<size_t>(StageId::TextEncoder)] = txt_macs;
        }

        // 3. Latent DiT Sampling (1-2 steps CFG-folded or multi-step CFG baseline)
        float* z_out = scratch.alloc<float>(static_cast<size_t>(cfg.latent_h) * cfg.latent_w * cfg.latent_c);
        if (!z_out) return false;
        dit.sample_latents(text_emb, text_pooled, enc_len, null_emb, null_pooled,
                           steps, cfg_passes, guidance_w, seed, z_out,
                           tier, scratch, pool, prof, now_us_fn, force_naive_attn);

        // 4. TinyDecoder (Strip-Tiled parallel decode)
        t0 = tick();
        uint64_t dec_macs = 0;
        decoder.decode(z_out, out_rgba, tier, scratch, pool, force_untiled_dec, &dec_macs);
        if (prof) {
            if (now_us_fn) prof->time_us[static_cast<size_t>(StageId::Decoder_Strips)] = static_cast<uint64_t>(now_us_fn() - t0);
            prof->macs[static_cast<size_t>(StageId::Decoder_Strips)] = dec_macs;

            uint64_t total_macs = 0;
            for (size_t i = 0; i < static_cast<size_t>(StageId::Count); ++i) total_macs += prof->macs[i];
            prof->total_macs = total_macs;
            if (now_us_fn) prof->total_us = static_cast<uint64_t>(now_us_fn() - t_all);
            prof->peak_arena_bytes = scratch.peak;
        }
        return true;
    }

    // Float RGB helper for native training/verification parity checks
    bool generate_f32(
        const char* prompt, uint32_t steps, float guidance_w, uint64_t seed,
        float* out_rgb_f32, Arena& scratch, ThreadPool* pool, bool use_scene_vocab = true) const
    {
        if (!loaded || !out_rgb_f32) return false;
        const auto& cfg = *view.cfg;
        PrecisionTier tier = static_cast<PrecisionTier>(cfg.precision);
        scratch.reset();

        uint32_t tok_ids[MAX_SEQ_TEXT];
        uint32_t seq_len = 0;
        Tokenizer::encode(prompt, cfg.vocab_size, cfg.text_max_len, tok_ids, &seq_len, use_scene_vocab);
        uint32_t enc_len = use_scene_vocab ? cfg.text_max_len : ((seq_len + 3u) & ~3u);

        float* text_emb = scratch.alloc<float>(static_cast<size_t>(enc_len) * cfg.text_d_model);
        float* text_pooled = scratch.alloc<float>(cfg.text_d_model);
        text_enc.forward(tok_ids, enc_len, text_emb, text_pooled, tier, scratch, pool, nullptr);

        float* z_out = scratch.alloc<float>(static_cast<size_t>(cfg.latent_h) * cfg.latent_w * cfg.latent_c);
        dit.sample_latents(text_emb, text_pooled, enc_len, nullptr, nullptr,
                           steps, 1, guidance_w, seed, z_out, tier, scratch, pool, nullptr, nullptr, false);

        decoder.decode_f32(z_out, out_rgb_f32, tier, scratch, false);
        return true;
    }
};

} // namespace bt2i
