#pragma once

#if BT2I_NATIVE

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "bt2i/types.hpp"
#include "bt2i/format.hpp"
#include "bt2i/quant.hpp"
#include "bt2i/text_encoder.hpp" // make_name

namespace bt2i {

// Native-only .bt2i binary serializer (produces 64-byte aligned zero-copy SIMD weight panels).
struct ModelWriter {
    ModelConfig cfg{};
    uint64_t total_params = 0;
    std::vector<TensorEntry> entries;
    std::vector<std::vector<uint8_t>> blobs;

    void init(const ModelConfig& c) {
        cfg = c;
        total_params = 0;
        entries.clear();
        blobs.clear();
    }

    static void append_aligned(std::vector<uint8_t>& buf, const void* data, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + nbytes);
        size_t padded = align_up(buf.size(), 64);
        if (padded > buf.size()) buf.resize(padded, 0);
    }

    void add_f32(const char* name, const float* data, uint32_t d0, uint32_t d1 = 1, uint32_t d2 = 1, uint32_t d3 = 1) {
        size_t count = static_cast<size_t>(d0) * d1 * d2 * d3;
        total_params += count;
        std::vector<uint8_t> blob;
        append_aligned(blob, data, count * sizeof(float));
        TensorEntry e{};
        e.name_hash = fnv1a_64(name);
        e.byte_size = blob.size();
        e.dtype = static_cast<uint32_t>(DType::FP32);
        e.ndims = (d3 > 1) ? 4 : (d2 > 1) ? 3 : (d1 > 1) ? 2 : 1;
        e.dims[0] = d0; e.dims[1] = d1; e.dims[2] = d2; e.dims[3] = d3;
        e.flags = 0;
        entries.push_back(e);
        blobs.push_back(std::move(blob));
    }

    // Compact per-row int8 quantized vocab embedding table (1 byte/param!)
    void add_emb_i8(const char* name, const float* data, uint32_t vocab, uint32_t rank) {
        total_params += static_cast<size_t>(vocab) * rank;
        std::vector<int8_t> q(static_cast<size_t>(vocab) * rank);
        std::vector<float> s(vocab);
        for (uint32_t v = 0; v < vocab; ++v) {
            const float* row = data + static_cast<size_t>(v) * rank;
            float mx = 0.0f;
            for (uint32_t i = 0; i < rank; ++i) mx = math::maxf(mx, math::absf(row[i]));
            float sc = mx / 127.0f;
            if (sc < 1e-12f) sc = 1e-12f;
            s[v] = sc;
            float inv = 1.0f / sc;
            for (uint32_t i = 0; i < rank; ++i)
                q[static_cast<size_t>(v) * rank + i] = static_cast<int8_t>(math::clampi(math::round_to_int(row[i] * inv), -127, 127));
        }
        std::vector<uint8_t> blob;
        append_aligned(blob, q.data(), q.size());
        append_aligned(blob, s.data(), s.size() * sizeof(float));
        TensorEntry e{};
        e.name_hash = fnv1a_64(name);
        e.byte_size = blob.size();
        e.dtype = static_cast<uint32_t>(DType::W8A7_PACKED); // row-int8 marker
        e.ndims = 2; e.dims[0] = vocab; e.dims[1] = rank;
        e.flags = 4u;
        entries.push_back(e);
        blobs.push_back(std::move(blob));
    }

    // Adds a Linear layer [N, K] + optional bias[N], packed for `dtype`.
    // When `use_fwht` is true (for W8A7/Ternary), rotates rows of W offline with FWHT!
    // When `lr_rank > 0`, attaches FP32 low-rank SVDQuant residual lr_v[r,K] & lr_u_t[r,N].
    void add_linear(const char* name, const float* w_src, const float* bias,
                    uint32_t N, uint32_t K, DType dtype, bool use_fwht, bool include_f32_panel = true,
                    uint32_t lr_rank = 0, const float* lr_v = nullptr, const float* lr_u_t = nullptr) {
        total_params += static_cast<size_t>(N) * K + (bias ? N : 0);
        std::vector<uint8_t> blob;
        uint32_t flags = bias ? 2u : 0u;

        // Optional offline Hadamard rotation of weights (orthogonal: (X H)(W H)^T = X W^T)
        std::vector<float> w_rot;
        const float* w_use = w_src;
        if (use_fwht && (dtype == DType::W8A7_PACKED || dtype == DType::TERNARY_LUT)) {
            w_rot.assign(w_src, w_src + static_cast<size_t>(N) * K);
            quant::fwht_rows(w_rot.data(), N, K);
            w_use = w_rot.data();
        }

        // Optional SVDQuant low-rank branch (supplied from QAT or auto-decomposed for ternary)
        std::vector<float> auto_v, auto_u_t, w_base, lr_v_rot;
        const float* lr_v_use = lr_v;
        const float* lr_u_use = lr_u_t;
        if (lr_rank > 0u) {
            if (lr_v != nullptr && lr_u_t != nullptr) {
                if (use_fwht && (dtype == DType::W8A7_PACKED || dtype == DType::TERNARY_LUT)) {
                    lr_v_rot.assign(lr_v, lr_v + static_cast<size_t>(lr_rank) * K);
                    quant::fwht_rows(lr_v_rot.data(), lr_rank, K);
                    lr_v_use = lr_v_rot.data();
                }
            } else if (dtype == DType::TERNARY_LUT) {
                auto_v.assign(static_cast<size_t>(lr_rank) * K, 0.0f);
                auto_u_t.assign(static_cast<size_t>(lr_rank) * N, 0.0f);
                w_base.assign(static_cast<size_t>(N) * K, 0.0f);
                quant::svdquant_decompose_ternary(w_use, N, K, lr_rank, w_base.data(), auto_v.data(), auto_u_t.data(), 2u);
                w_use = w_base.data();
                lr_v_use = auto_v.data();
                lr_u_use = auto_u_t.data();
            } else {
                lr_rank = 0u;
            }
        }

        if (dtype == DType::FP32) {
            append_aligned(blob, w_use, static_cast<size_t>(N) * K * sizeof(float));
            if (include_f32_panel && (N % 8u == 0u)) {
                std::vector<float> panel(static_cast<size_t>(N) * K);
                quant::pack_f32_panel8(w_use, N, K, panel.data());
                append_aligned(blob, panel.data(), panel.size() * sizeof(float));
                flags |= 1u;
            }
            if (bias) append_aligned(blob, bias, static_cast<size_t>(N) * sizeof(float));
        } else if (dtype == DType::W8A7_PACKED) {
            std::vector<int8_t> panel(static_cast<size_t>(N) * K);
            std::vector<float> scales(N);
            std::vector<int32_t> wsum(N);
            quant::pack_w8a7(w_use, N, K, panel.data(), scales.data(), wsum.data());
            append_aligned(blob, panel.data(), panel.size());
            append_aligned(blob, scales.data(), scales.size() * sizeof(float));
            append_aligned(blob, wsum.data(), wsum.size() * sizeof(int32_t));
            if (bias) append_aligned(blob, bias, static_cast<size_t>(N) * sizeof(float));
        } else if (dtype == DType::TERNARY_LUT) {
            std::vector<uint8_t> panel((static_cast<size_t>(N) * K) / 4u);
            std::vector<float> scales(N);
            quant::pack_ternary_tmac(w_use, N, K, panel.data(), scales.data());
            append_aligned(blob, panel.data(), panel.size());
            append_aligned(blob, scales.data(), scales.size() * sizeof(float));
            if (bias) append_aligned(blob, bias, static_cast<size_t>(N) * sizeof(float));
        } else if (dtype == DType::W4_PACKED) {
            std::vector<uint8_t> u4((static_cast<size_t>(N) * K) / 2u);
            std::vector<float> scales(N);
            quant::pack_w4_naive(w_use, N, K, u4.data(), scales.data());
            append_aligned(blob, u4.data(), u4.size());
            append_aligned(blob, scales.data(), scales.size() * sizeof(float));
            if (bias) append_aligned(blob, bias, static_cast<size_t>(N) * sizeof(float));
        }

        uint32_t aux_rel = 0u;
        if (lr_rank > 0u && lr_v_use && lr_u_use) {
            append_aligned(blob, lr_v_use, static_cast<size_t>(lr_rank) * K * sizeof(float));
            append_aligned(blob, lr_u_use, static_cast<size_t>(lr_rank) * N * sizeof(float));
            flags |= 8u;
            aux_rel = lr_rank;
            total_params += static_cast<size_t>(lr_rank) * (static_cast<size_t>(K) + static_cast<size_t>(N));
        }

        TensorEntry e{};
        e.name_hash = fnv1a_64(name);
        e.byte_size = blob.size();
        e.dtype = static_cast<uint32_t>(dtype);
        e.ndims = 2; e.dims[0] = N; e.dims[1] = K;
        e.aux_offset_rel = aux_rel;
        e.flags = flags;
        entries.push_back(e);
        blobs.push_back(std::move(blob));
    }

    void add_bytes(const char* name, const uint8_t* data, size_t nbytes) {
        std::vector<uint8_t> blob;
        append_aligned(blob, data, nbytes);
        TensorEntry e{};
        e.name_hash = fnv1a_64(name);
        e.byte_size = blob.size();
        e.dtype = static_cast<uint32_t>(DType::BYTES);
        e.ndims = 1;
        e.dims[0] = static_cast<uint32_t>(nbytes);
        e.dims[1] = 1; e.dims[2] = 1; e.dims[3] = 1;
        e.flags = 0;
        entries.push_back(e);
        blobs.push_back(std::move(blob));
    }

    bool write_to_file(const char* path) {
        size_t hdr_bytes = align_up(sizeof(FileHeader) + sizeof(ModelConfig), 64);
        size_t table_off = hdr_bytes;
        size_t table_bytes = entries.size() * sizeof(TensorEntry);
        size_t data_off = align_up(table_off + table_bytes, 64);

        size_t cur = data_off;
        for (size_t i = 0; i < entries.size(); ++i) {
            entries[i].offset = cur;
            cur += blobs[i].size();
        }

        FileHeader h{};
        h.magic = BT2I_MAGIC;
        h.version = BT2I_VERSION;
        h.header_bytes = static_cast<uint32_t>(hdr_bytes);
        h.num_tensors = static_cast<uint32_t>(entries.size());
        h.table_offset = table_off;
        h.data_offset = data_off;
        h.total_bytes = cur;
        h.total_params = total_params;
        h.payload_hash = fnv1a_64_bytes(entries.data(), table_bytes);

        FILE* f = std::fopen(path, "wb");
        if (!f) return false;
        std::vector<uint8_t> pad(data_off, 0);
        std::memcpy(pad.data(), &h, sizeof(FileHeader));
        std::memcpy(pad.data() + sizeof(FileHeader), &cfg, sizeof(ModelConfig));
        std::memcpy(pad.data() + table_off, entries.data(), table_bytes);
        std::fwrite(pad.data(), 1, pad.size(), f);
        for (const auto& b : blobs) {
            std::fwrite(b.data(), 1, b.size(), f);
        }
        std::fclose(f);
        return true;
    }

    // Build deterministic pseudo-random weights for Base-120M architectural benchmarking
    static bool export_synthetic_model(const char* path, const ModelConfig& cfg, DType main_dtype, bool keep_decoder_fp32 = true, uint64_t seed = 2026) {
        ModelWriter w;
        w.init(cfg);
        math::Rng rng; rng.seed(seed);

        auto gen_lin = [&](const char* name, uint32_t N, uint32_t K, DType dt, bool fwht, bool has_bias = true) {
            std::vector<float> weights(static_cast<size_t>(N) * K);
            float stdv = math::rsqrtf(static_cast<float>(K));
            rng.fill_normal(weights.data(), weights.size(), stdv);
            std::vector<float> bias;
            if (has_bias) {
                bias.assign(N, 0.0f);
                rng.fill_normal(bias.data(), N, 0.01f);
            }
            w.add_linear(name, weights.data(), has_bias ? bias.data() : nullptr, N, K, dt, fwht, /*include_f32_panel=*/(dt == DType::FP32));
        };
        auto gen_vec = [&](const char* name, uint32_t N, float val) {
            std::vector<float> v(N, val);
            w.add_f32(name, v.data(), N);
        };
        auto gen_mat = [&](const char* name, uint32_t R, uint32_t C, float stdv) {
            std::vector<float> v(static_cast<size_t>(R) * C);
            rng.fill_normal(v.data(), v.size(), stdv);
            w.add_f32(name, v.data(), R, C);
        };

        bool fwht = cfg.use_fwht != 0;
        // 1. MiniTextEncoder
        uint32_t rank = cfg.embed_rank > 0 ? cfg.embed_rank : cfg.text_d_model;
        if (main_dtype == DType::FP32) {
            gen_mat("txt.tok_u", cfg.vocab_size, rank, 0.02f);
        } else {
            std::vector<float> emb(static_cast<size_t>(cfg.vocab_size) * rank);
            rng.fill_normal(emb.data(), emb.size(), 0.02f);
            w.add_emb_i8("txt.tok_u", emb.data(), cfg.vocab_size, rank);
        }
        if (cfg.embed_rank > 0) gen_lin("txt.tok_v", cfg.text_d_model, cfg.embed_rank, DType::FP32, false, false);
        gen_mat("txt.pos_emb", cfg.text_max_len, cfg.text_d_model, 0.02f);
        gen_vec("txt.ln_out", cfg.text_d_model, 1.0f);

        char name[64];
        for (uint32_t l = 0; l < cfg.text_n_layers; ++l) {
            int li = static_cast<int>(l);
            make_name(name, "txt.l", li, ".ln1");  gen_vec(name, cfg.text_d_model, 1.0f);
            make_name(name, "txt.l", li, ".ln2");  gen_vec(name, cfg.text_d_model, 1.0f);
            make_name(name, "txt.l", li, ".q");    gen_lin(name, cfg.text_d_model, cfg.text_d_model, main_dtype, fwht);
            make_name(name, "txt.l", li, ".k");    gen_lin(name, cfg.text_d_model, cfg.text_d_model, main_dtype, fwht);
            make_name(name, "txt.l", li, ".v");    gen_lin(name, cfg.text_d_model, cfg.text_d_model, main_dtype, fwht);
            make_name(name, "txt.l", li, ".o");    gen_lin(name, cfg.text_d_model, cfg.text_d_model, main_dtype, fwht);
            make_name(name, "txt.l", li, ".gate"); gen_lin(name, cfg.text_d_ff, cfg.text_d_model, main_dtype, fwht, false);
            make_name(name, "txt.l", li, ".up");   gen_lin(name, cfg.text_d_ff, cfg.text_d_model, main_dtype, fwht, false);
            make_name(name, "txt.l", li, ".down"); gen_lin(name, cfg.text_d_model, cfg.text_d_ff, main_dtype, fwht, false);
        }

        // 2. Latent DiT (keep small sensitive conditioning/in/out layers in FP32)
        uint32_t d = cfg.dit_d_model, dt = cfg.text_d_model, ff = cfg.dit_d_ff, lc = cfg.latent_c;
        uint32_t ar = cfg.dit_adaln_rank > 0 ? cfg.dit_adaln_rank : d;
        gen_lin("dit.in_proj", d, lc, DType::FP32, false, true);
        if (!cfg.dit_use_rope2d) gen_mat("dit.pos_emb", cfg.latent_h * cfg.latent_w, d, 0.02f);
        gen_lin("dit.t_fc1", d, 128, DType::FP32, false, true);
        gen_lin("dit.t_fc2", d, d, DType::FP32, false, true);
        gen_lin("dit.w_fc", d, 64, DType::FP32, false, true);
        gen_lin("dit.c_text_proj", d, dt, DType::FP32, false, true);
        if (cfg.dit_adaln_rank > 0) gen_lin("dit.adaln_global", ar, d, DType::FP32, false, true);
        gen_vec("dit.final_ln", d, 1.0f);
        gen_lin("dit.final_adaln", 2u * d, ar, DType::FP32, false, true);
        gen_lin("dit.out_proj", lc, d, DType::FP32, false, true);

        for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) {
            int li = static_cast<int>(l);
            // Factorized AdaLN bottleneck uses main_dtype for compact footprint (< 50 MB Ternary!)
            DType adt = ((6u * d) % 16u == 0u && ar % 16u == 0u) ? main_dtype : DType::FP32;
            make_name(name, "dit.l", li, ".adaln"); gen_lin(name, 6u * d, ar, adt, false, true);
            make_name(name, "dit.l", li, ".ln_cq"); gen_vec(name, d, 1.0f);
            make_name(name, "dit.l", li, ".ln_ckv"); gen_vec(name, dt, 1.0f);
            make_name(name, "dit.l", li, ".sa_q"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".sa_k"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".sa_v"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".sa_o"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".ca_q"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".ca_k"); gen_lin(name, d, dt, main_dtype, fwht);
            make_name(name, "dit.l", li, ".ca_v"); gen_lin(name, d, dt, main_dtype, fwht);
            make_name(name, "dit.l", li, ".ca_o"); gen_lin(name, d, d, main_dtype, fwht);
            make_name(name, "dit.l", li, ".gate"); gen_lin(name, ff, d, main_dtype, fwht, false);
            make_name(name, "dit.l", li, ".up");   gen_lin(name, ff, d, main_dtype, fwht, false);
            make_name(name, "dit.l", li, ".down"); gen_lin(name, d, ff, main_dtype, fwht, false);
        }

        // 3. TinyDecoder (FP32 for max RGB quality, < 1 MB!)
        DType ddt = keep_decoder_fp32 ? DType::FP32 : main_dtype;
        gen_lin("dec.stem", cfg.dec_stage_ch[0], cfg.dec_in_ch, ddt, false, true);
        for (uint32_t s = 0; s < cfg.dec_num_stages; ++s) {
            int si = static_cast<int>(s);
            uint32_t cin = cfg.dec_stage_ch[s], cout = cfg.dec_stage_ch[s + 1];
            make_name(name, "dec.s", si, ".dw_w"); gen_mat(name, 9, cin, 0.1f);
            make_name(name, "dec.s", si, ".dw_b"); gen_vec(name, cin, 0.0f);
            make_name(name, "dec.s", si, ".pw");   gen_lin(name, 4u * cout, cin, ddt, false, true);
        }
        uint32_t cout_final = cfg.dec_stage_ch[cfg.dec_num_stages];
        std::vector<float> rgbw(3u * 9u * cout_final);
        rng.fill_normal(rgbw.data(), rgbw.size(), 0.05f);
        w.add_f32("dec.rgb_w", rgbw.data(), 3, 9, cout_final);
        gen_vec("dec.rgb_b", 3, 0.0f);

        return w.write_to_file(path);
    }
};

} // namespace bt2i

#endif // BT2I_NATIVE
