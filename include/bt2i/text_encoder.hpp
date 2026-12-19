#pragma once

#include "bt2i/types.hpp"
#include "bt2i/format.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/thread_pool.hpp"

namespace bt2i {

// Tiny freestanding integer-to-string helper (no snprintf in freestanding wasm32)
BT2I_INLINE void make_name(char* out, const char* prefix, int idx, const char* suffix) {
    char* p = out;
    while (*prefix) *p++ = *prefix++;
    if (idx >= 0) {
        char digits[12];
        int n = 0;
        int v = idx;
        if (v == 0) digits[n++] = '0';
        else {
            while (v > 0) { digits[n++] = static_cast<char>('0' + (v % 10)); v /= 10; }
        }
        while (n > 0) *p++ = digits[--n];
    }
    while (*suffix) *p++ = *suffix++;
    *p = '\0';
}

struct TextBlockWeights {
    const float* ln1_g = nullptr;
    const float* ln2_g = nullptr;
    PackedLinear q, k, v, o;
    PackedLinear gate, up, down;
};

struct MiniTextEncoder {
    ModelConfig cfg{};
    // Factorized embedding: tok_u [vocab, rank] (FP32 or int8+scale), tok_v [rank, d_text]
    // Dense embedding (if embed_rank == 0): tok_u [vocab, d_text]
    const float*  tok_u_f32 = nullptr;
    const int8_t* tok_u_i8 = nullptr;
    const float*  tok_u_scale = nullptr; // [vocab] if int8
    PackedLinear  tok_v;                 // [embed_rank -> d_text]
    const float*  pos_emb = nullptr;     // [text_max_len, d_text]
    const float*  ln_out_g = nullptr;    // [d_text]
    TextBlockWeights blocks[MAX_TEXT_LAYERS];

    bool bind(const ModelView& mv) {
        if (!mv.cfg) return false;
        cfg = *mv.cfg;
        uint32_t d = cfg.text_d_model;
        uint32_t ff = cfg.text_d_ff;
        uint32_t rank = cfg.embed_rank > 0 ? cfg.embed_rank : d;

        const TensorEntry* e_u = mv.find("txt.tok_u");
        if (!e_u) return false;
        if (static_cast<DType>(e_u->dtype) == DType::FP32) {
            tok_u_f32 = reinterpret_cast<const float*>(mv.data_ptr(e_u));
            tok_u_i8 = nullptr;
            tok_u_scale = nullptr;
        } else {
            // Compact int8 row-quantized vocab embedding (1 byte/param!)
            const uint8_t* p = mv.data_ptr(e_u);
            tok_u_i8 = reinterpret_cast<const int8_t*>(p);
            size_t off = align_up(static_cast<size_t>(cfg.vocab_size) * rank, 64);
            tok_u_scale = reinterpret_cast<const float*>(p + off);
            tok_u_f32 = nullptr;
        }

        if (cfg.embed_rank > 0) {
            if (!tok_v.bind_from_entry(mv, mv.find("txt.tok_v"), d, cfg.embed_rank, 0)) return false;
        }
        pos_emb = mv.f32_ptr("txt.pos_emb");
        ln_out_g = mv.f32_ptr("txt.ln_out");
        if (!pos_emb || !ln_out_g) return false;

        char name[64];
        for (uint32_t l = 0; l < cfg.text_n_layers; ++l) {
            auto& b = blocks[l];
            make_name(name, "txt.l", static_cast<int>(l), ".ln1"); b.ln1_g = mv.f32_ptr(name);
            make_name(name, "txt.l", static_cast<int>(l), ".ln2"); b.ln2_g = mv.f32_ptr(name);
            make_name(name, "txt.l", static_cast<int>(l), ".q");   if (!b.q.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".k");   if (!b.k.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".v");   if (!b.v.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".o");   if (!b.o.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".gate"); if (!b.gate.bind_from_entry(mv, mv.find(name), ff, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".up");   if (!b.up.bind_from_entry(mv, mv.find(name), ff, d, cfg.use_fwht)) return false;
            make_name(name, "txt.l", static_cast<int>(l), ".down"); if (!b.down.bind_from_entry(mv, mv.find(name), d, ff, cfg.use_fwht)) return false;
            if (!b.ln1_g || !b.ln2_g) return false;
        }
        return true;
    }

    // Runs encoding on token_ids[seq_len], writes out_emb[seq_len, d_text] and optional out_pooled[d_text].
    void forward(const uint32_t* token_ids, uint32_t seq_len,
                 float* out_emb, float* out_pooled,
                 PrecisionTier tier, Arena& scratch, ThreadPool* pool, uint64_t* out_macs = nullptr) const
    {
        ArenaScope scope(scratch);
        const uint32_t d = cfg.text_d_model;
        const uint32_t ff = cfg.text_d_ff;
        const uint32_t nh = cfg.text_n_heads;
        const uint32_t hd = d / nh;
        const uint32_t rank = cfg.embed_rank > 0 ? cfg.embed_rank : d;
        uint64_t macs = 0;
        ThreadPool* eff_pool = (seq_len >= 32u) ? pool : nullptr;

        float* h = out_emb;
        if (cfg.embed_rank > 0) {
            float* rbuf = scratch.alloc<float>(static_cast<size_t>(seq_len) * rank);
            for (uint32_t t = 0; t < seq_len; ++t) {
                uint32_t id = token_ids[t] < cfg.vocab_size ? token_ids[t] : 3u;
                float* dst = rbuf + static_cast<size_t>(t) * rank;
                if (tok_u_f32) {
                    mem_copy(dst, tok_u_f32 + static_cast<size_t>(id) * rank, rank * sizeof(float));
                } else {
                    const int8_t* src = tok_u_i8 + static_cast<size_t>(id) * rank;
                    float s = tok_u_scale[id];
                    for (uint32_t i = 0; i < rank; ++i) dst[i] = static_cast<float>(src[i]) * s;
                }
            }
            kernels::linear_forward(tok_v, rbuf, h, seq_len, tier, scratch, eff_pool);
            macs += static_cast<uint64_t>(seq_len) * rank * d;
        } else {
            for (uint32_t t = 0; t < seq_len; ++t) {
                uint32_t id = token_ids[t] < cfg.vocab_size ? token_ids[t] : 3u;
                float* dst = h + static_cast<size_t>(t) * d;
                if (tok_u_f32) {
                    mem_copy(dst, tok_u_f32 + static_cast<size_t>(id) * d, d * sizeof(float));
                } else {
                    const int8_t* src = tok_u_i8 + static_cast<size_t>(id) * d;
                    float s = tok_u_scale[id];
                    for (uint32_t i = 0; i < d; ++i) dst[i] = static_cast<float>(src[i]) * s;
                }
            }
        }
        // Add positional embeddings
        kernels::residual_add(h, pos_emb, seq_len * d);

        float* norm_buf = scratch.alloc<float>(static_cast<size_t>(seq_len) * d);
        float* q_buf    = scratch.alloc<float>(static_cast<size_t>(seq_len) * d);
        float* k_buf    = scratch.alloc<float>(static_cast<size_t>(seq_len) * d);
        float* v_buf    = scratch.alloc<float>(static_cast<size_t>(seq_len) * d);
        float* o_buf    = scratch.alloc<float>(static_cast<size_t>(seq_len) * d);
        float* gate_buf = scratch.alloc<float>(static_cast<size_t>(seq_len) * ff);
        float* up_buf   = scratch.alloc<float>(static_cast<size_t>(seq_len) * ff);

        for (uint32_t l = 0; l < cfg.text_n_layers; ++l) {
            const auto& b = blocks[l];
            kernels::rmsnorm_f32(h, b.ln1_g, norm_buf, seq_len, d);
            kernels::linear_forward(b.q, norm_buf, q_buf, seq_len, tier, scratch, eff_pool);
            kernels::linear_forward(b.k, norm_buf, k_buf, seq_len, tier, scratch, eff_pool);
            kernels::linear_forward(b.v, norm_buf, v_buf, seq_len, tier, scratch, eff_pool);
            kernels::attention_flash_tiled_f32(q_buf, k_buf, v_buf, o_buf, seq_len, seq_len, nh, hd, eff_pool);
            kernels::linear_forward(b.o, o_buf, q_buf, seq_len, tier, scratch, eff_pool);
            kernels::residual_add(h, q_buf, seq_len * d);

            kernels::rmsnorm_f32(h, b.ln2_g, norm_buf, seq_len, d);
            kernels::linear_forward(b.gate, norm_buf, gate_buf, seq_len, tier, scratch, eff_pool);
            kernels::linear_forward(b.up,   norm_buf, up_buf,   seq_len, tier, scratch, eff_pool);
            kernels::swiglu_f32(gate_buf, up_buf, gate_buf, seq_len * ff);
            kernels::linear_forward(b.down, gate_buf, q_buf, seq_len, tier, scratch, eff_pool);
            kernels::residual_add(h, q_buf, seq_len * d);

            macs += static_cast<uint64_t>(seq_len) * (4ull * d * d + 3ull * d * ff)
                 +  2ull * static_cast<uint64_t>(seq_len) * seq_len * d;
        }

        kernels::rmsnorm_f32(h, ln_out_g, norm_buf, seq_len, d);
        mem_copy(h, norm_buf, static_cast<size_t>(seq_len) * d * sizeof(float));

        if (out_pooled) {
            mem_zero(out_pooled, d * sizeof(float));
            float inv = 1.0f / static_cast<float>(seq_len > 0 ? seq_len : 1u);
            for (uint32_t t = 0; t < seq_len; ++t) {
                const float* row = h + static_cast<size_t>(t) * d;
                for (uint32_t i = 0; i < d; ++i) out_pooled[i] += row[i] * inv;
            }
        }
        if (out_macs) *out_macs += macs;
    }
};

} // namespace bt2i
