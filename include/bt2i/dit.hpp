#pragma once

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/format.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/text_encoder.hpp" // make_name

namespace bt2i {

struct DiTBlockWeights {
    PackedLinear adaln_proj; // [adaln_in -> 6*d_model] (or full [d_model -> 6*d_model])
    const float* ln_cross_q = nullptr;  // [d_model]
    const float* ln_cross_kv = nullptr; // [d_text]
    const float* ln_sa_o = nullptr;     // [d_model] (optional SubLN)
    const float* ln_ca_o = nullptr;     // [d_model] (optional SubLN)
    const float* ln_ff_down = nullptr;  // [d_ff]    (optional SubLN)
    PackedLinear sa_q, sa_k, sa_v, sa_o;
    PackedLinear ca_q, ca_k, ca_v, ca_o;
    PackedLinear gate, up, down;
};

struct LatentDiT {
    ModelConfig cfg{};
    PackedLinear in_proj;        // [latent_c -> d_model]
    const float* pos_emb = nullptr; // [latent_h*latent_w, d_model] (used if !rope2d)
    PackedLinear t_fc1, t_fc2;   // sinusoidal(128) -> d_model -> d_model
    PackedLinear r_fc;           // optional sinusoidal(64) of dt=(t-r) -> d_model (MeanFlow!)
    PackedLinear w_fc;           // guidance scale embedding(64) -> d_model (CFG-folded conditioning!)
    PackedLinear c_text_proj;    // pooled text [d_text -> d_model]
    PackedLinear adaln_global;   // [d_model -> adaln_rank] (if adaln_rank > 0)
    const float* final_ln_g = nullptr;
    const float* act_clips = nullptr; // optional [dit_n_layers, 7, 2] FP32 (bucket 0: t>0.5, 1: t<=0.5)
    PackedLinear final_adaln;    // [adaln_in -> 2*d_model] (shift, scale)
    PackedLinear out_proj;       // [d_model -> latent_c]
    DiTBlockWeights blocks[MAX_DIT_LAYERS];

    bool bind(const ModelView& mv) {
        if (!mv.cfg) return false;
        cfg = *mv.cfg;
        uint32_t d = cfg.dit_d_model;
        uint32_t dt = cfg.text_d_model;
        uint32_t ff = cfg.dit_d_ff;
        uint32_t lc = cfg.latent_c;
        uint32_t ar = cfg.dit_adaln_rank > 0 ? cfg.dit_adaln_rank : d;
        bool has_subln = (cfg.feature_flags & FEAT_SUBLN) != 0u;
        bool has_meanflow = (cfg.feature_flags & FEAT_MEANFLOW) != 0u;
        bool has_tclip = (cfg.feature_flags & FEAT_TIMESTEP_CLIP) != 0u;

        if (!in_proj.bind_from_entry(mv, mv.find("dit.in_proj"), d, lc, 0)) return false;
        pos_emb = mv.f32_ptr("dit.pos_emb");
        if (!t_fc1.bind_from_entry(mv, mv.find("dit.t_fc1"), d, 128, 0)) return false;
        if (!t_fc2.bind_from_entry(mv, mv.find("dit.t_fc2"), d, d, 0)) return false;
        if (has_meanflow) {
            if (!r_fc.bind_from_entry(mv, mv.find("dit.r_fc"), d, 64, 0)) return false;
        }
        if (!w_fc.bind_from_entry(mv, mv.find("dit.w_fc"), d, 64, 0)) return false;
        if (!c_text_proj.bind_from_entry(mv, mv.find("dit.c_text_proj"), d, dt, 0)) return false;
        if (cfg.dit_adaln_rank > 0) {
            if (!adaln_global.bind_from_entry(mv, mv.find("dit.adaln_global"), ar, d, 0)) return false;
        }
        final_ln_g = mv.f32_ptr("dit.final_ln");
        act_clips = has_tclip ? mv.f32_ptr("dit.act_clips") : nullptr;
        if (!final_adaln.bind_from_entry(mv, mv.find("dit.final_adaln"), 2u * d, ar, 0)) return false;
        if (!out_proj.bind_from_entry(mv, mv.find("dit.out_proj"), lc, d, 0)) return false;
        if (!final_ln_g) return false;

        char name[64];
        for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) {
            auto& b = blocks[l];
            make_name(name, "dit.l", static_cast<int>(l), ".adaln");
            if (!b.adaln_proj.bind_from_entry(mv, mv.find(name), 6u * d, ar, 0)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".ln_cq");  b.ln_cross_q = mv.f32_ptr(name);
            make_name(name, "dit.l", static_cast<int>(l), ".ln_ckv"); b.ln_cross_kv = mv.f32_ptr(name);
            b.ln_sa_o = b.ln_ca_o = b.ln_ff_down = nullptr;
            if (has_subln) {
                make_name(name, "dit.l", static_cast<int>(l), ".ln_sao"); b.ln_sa_o = mv.f32_ptr(name);
                make_name(name, "dit.l", static_cast<int>(l), ".ln_cao"); b.ln_ca_o = mv.f32_ptr(name);
                make_name(name, "dit.l", static_cast<int>(l), ".ln_ffd"); b.ln_ff_down = mv.f32_ptr(name);
                if (!b.ln_sa_o || !b.ln_ca_o || !b.ln_ff_down) return false;
            }
            make_name(name, "dit.l", static_cast<int>(l), ".sa_q"); if (!b.sa_q.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".sa_k"); if (!b.sa_k.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".sa_v"); if (!b.sa_v.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".sa_o"); if (!b.sa_o.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".ca_q"); if (!b.ca_q.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".ca_k"); if (!b.ca_k.bind_from_entry(mv, mv.find(name), d, dt, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".ca_v"); if (!b.ca_v.bind_from_entry(mv, mv.find(name), d, dt, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".ca_o"); if (!b.ca_o.bind_from_entry(mv, mv.find(name), d, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".gate"); if (!b.gate.bind_from_entry(mv, mv.find(name), ff, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".up");   if (!b.up.bind_from_entry(mv, mv.find(name), ff, d, cfg.use_fwht)) return false;
            make_name(name, "dit.l", static_cast<int>(l), ".down"); if (!b.down.bind_from_entry(mv, mv.find(name), d, ff, cfg.use_fwht)) return false;
            if (!b.ln_cross_q || !b.ln_cross_kv) return false;
        }
        return true;
    }

    static void sinusoidal_embed(float val, float* out, uint32_t dim) {
        uint32_t half = dim / 2u;
        for (uint32_t i = 0; i < half; ++i) {
            float freq = math::exp2f(-13.287712f * (static_cast<float>(i) / static_cast<float>(half)));
            float s, c;
            math::sincosf(val * freq, &s, &c);
            out[2u * i + 0u] = s;
            out[2u * i + 1u] = c;
        }
    }

    // Helper: run a group of linear projections sharing the SAME input buffer X[M, K]
    // so FWHT + W8A7/Ternary quantization happens ONCE instead of 2x-3x!
    static void shared_linear_2(
        const PackedLinear& l1, const PackedLinear& l2,
        const float* X, float* Y1, float* Y2, uint32_t M,
        PrecisionTier tier, Arena& scratch, ThreadPool* pool, float act_clip = 0.0f)
    {
        if (l1.dtype == DType::W8A7_PACKED && l2.dtype == DType::W8A7_PACKED && l1.K == l2.K && l1.fwht == l2.fwht) {
            ArenaScope scope(scratch);
            uint32_t K = l1.K;
            const float* Xin = X;
            if (l1.fwht) {
                float* Xrot = scratch.alloc<float>(static_cast<size_t>(M) * K);
                mem_copy(Xrot, X, static_cast<size_t>(M) * K * sizeof(float));
                if (pool && pool->num_threads() > 1 && M >= 8u)
                    pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){ quant::fwht_rows(Xrot + static_cast<size_t>(b)*K, e-b, K); });
                else quant::fwht_rows(Xrot, M, K);
                Xin = Xrot;
            }
            int8_t* u = scratch.alloc<int8_t>(static_cast<size_t>(M) * K);
            float* sx = scratch.alloc<float>(M);
            if (pool && pool->num_threads() > 1 && M >= 16u)
                pool->for_each(M, 8, [&](uint32_t, uint32_t b, uint32_t e){
                    for (uint32_t m = b; m < e; ++m) sx[m] = quant::quantize_act_i7_row(Xin + static_cast<size_t>(m)*K, u + static_cast<size_t>(m)*K, K, act_clip);
                });
            else
                for (uint32_t m = 0; m < M; ++m) sx[m] = quant::quantize_act_i7_row(Xin + static_cast<size_t>(m)*K, u + static_cast<size_t>(m)*K, K, act_clip);
            kernels::linear_forward_prequant_w8a7(l1, u, sx, Y1, M, pool);
            kernels::linear_forward_prequant_w8a7(l2, u, sx, Y2, M, pool);
            if (l1.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l1.lr_v, l1.lr_u_t, Y1, M, l1.N, K, l1.lr_rank, scratch, pool);
            if (l2.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l2.lr_v, l2.lr_u_t, Y2, M, l2.N, K, l2.lr_rank, scratch, pool);
            return;
        }
        if (l1.dtype == DType::TERNARY_LUT && l2.dtype == DType::TERNARY_LUT && l1.K == l2.K && l1.fwht == l2.fwht) {
            ArenaScope scope(scratch);
            uint32_t K = l1.K;
            const float* Xin = X;
            if (l1.fwht) {
                float* Xrot = scratch.alloc<float>(static_cast<size_t>(M) * K);
                mem_copy(Xrot, X, static_cast<size_t>(M) * K * sizeof(float));
                if (pool && pool->num_threads() > 1 && M >= 8u)
                    pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){ quant::fwht_rows(Xrot + static_cast<size_t>(b)*K, e-b, K); });
                else quant::fwht_rows(Xrot, M, K);
                Xin = Xrot;
            }
            int8_t* lut = scratch.alloc<int8_t>(static_cast<size_t>(M) * (K / 2u) * 16u);
            float* sx = scratch.alloc<float>(M);
            if (pool && pool->num_threads() > 1 && M >= 8u)
                pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){
                    for (uint32_t m = b; m < e; ++m) sx[m] = quant::build_ternary_lut_row(Xin + static_cast<size_t>(m)*K, lut + static_cast<size_t>(m)*(K/2u)*16u, K, act_clip);
                });
            else
                for (uint32_t m = 0; m < M; ++m) sx[m] = quant::build_ternary_lut_row(Xin + static_cast<size_t>(m)*K, lut + static_cast<size_t>(m)*(K/2u)*16u, K, act_clip);
            kernels::linear_forward_prequant_ternary(l1, lut, sx, Y1, M, pool);
            kernels::linear_forward_prequant_ternary(l2, lut, sx, Y2, M, pool);
            if (l1.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l1.lr_v, l1.lr_u_t, Y1, M, l1.N, K, l1.lr_rank, scratch, pool);
            if (l2.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l2.lr_v, l2.lr_u_t, Y2, M, l2.N, K, l2.lr_rank, scratch, pool);
            return;
        }
        kernels::linear_forward(l1, X, Y1, M, tier, scratch, pool, act_clip);
        kernels::linear_forward(l2, X, Y2, M, tier, scratch, pool, act_clip);
    }

    static void shared_linear_3(
        const PackedLinear& l1, const PackedLinear& l2, const PackedLinear& l3,
        const float* X, float* Y1, float* Y2, float* Y3, uint32_t M,
        PrecisionTier tier, Arena& scratch, ThreadPool* pool, float act_clip = 0.0f)
    {
        if (l1.dtype == DType::W8A7_PACKED && l2.dtype == DType::W8A7_PACKED && l3.dtype == DType::W8A7_PACKED &&
            l1.K == l2.K && l1.K == l3.K && l1.fwht == l2.fwht && l1.fwht == l3.fwht) {
            ArenaScope scope(scratch);
            uint32_t K = l1.K;
            const float* Xin = X;
            if (l1.fwht) {
                float* Xrot = scratch.alloc<float>(static_cast<size_t>(M) * K);
                mem_copy(Xrot, X, static_cast<size_t>(M) * K * sizeof(float));
                if (pool && pool->num_threads() > 1 && M >= 8u)
                    pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){ quant::fwht_rows(Xrot + static_cast<size_t>(b)*K, e-b, K); });
                else quant::fwht_rows(Xrot, M, K);
                Xin = Xrot;
            }
            int8_t* u = scratch.alloc<int8_t>(static_cast<size_t>(M) * K);
            float* sx = scratch.alloc<float>(M);
            if (pool && pool->num_threads() > 1 && M >= 16u)
                pool->for_each(M, 8, [&](uint32_t, uint32_t b, uint32_t e){
                    for (uint32_t m = b; m < e; ++m) sx[m] = quant::quantize_act_i7_row(Xin + static_cast<size_t>(m)*K, u + static_cast<size_t>(m)*K, K, act_clip);
                });
            else
                for (uint32_t m = 0; m < M; ++m) sx[m] = quant::quantize_act_i7_row(Xin + static_cast<size_t>(m)*K, u + static_cast<size_t>(m)*K, K, act_clip);
            kernels::linear_forward_prequant_w8a7(l1, u, sx, Y1, M, pool);
            kernels::linear_forward_prequant_w8a7(l2, u, sx, Y2, M, pool);
            kernels::linear_forward_prequant_w8a7(l3, u, sx, Y3, M, pool);
            if (l1.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l1.lr_v, l1.lr_u_t, Y1, M, l1.N, K, l1.lr_rank, scratch, pool);
            if (l2.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l2.lr_v, l2.lr_u_t, Y2, M, l2.N, K, l2.lr_rank, scratch, pool);
            if (l3.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l3.lr_v, l3.lr_u_t, Y3, M, l3.N, K, l3.lr_rank, scratch, pool);
            return;
        }
        if (l1.dtype == DType::TERNARY_LUT && l2.dtype == DType::TERNARY_LUT && l3.dtype == DType::TERNARY_LUT &&
            l1.K == l2.K && l1.K == l3.K && l1.fwht == l2.fwht && l1.fwht == l3.fwht) {
            ArenaScope scope(scratch);
            uint32_t K = l1.K;
            const float* Xin = X;
            if (l1.fwht) {
                float* Xrot = scratch.alloc<float>(static_cast<size_t>(M) * K);
                mem_copy(Xrot, X, static_cast<size_t>(M) * K * sizeof(float));
                if (pool && pool->num_threads() > 1 && M >= 8u)
                    pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){ quant::fwht_rows(Xrot + static_cast<size_t>(b)*K, e-b, K); });
                else quant::fwht_rows(Xrot, M, K);
                Xin = Xrot;
            }
            int8_t* lut = scratch.alloc<int8_t>(static_cast<size_t>(M) * (K / 2u) * 16u);
            float* sx = scratch.alloc<float>(M);
            if (pool && pool->num_threads() > 1 && M >= 8u)
                pool->for_each(M, 4, [&](uint32_t, uint32_t b, uint32_t e){
                    for (uint32_t m = b; m < e; ++m) sx[m] = quant::build_ternary_lut_row(Xin + static_cast<size_t>(m)*K, lut + static_cast<size_t>(m)*(K/2u)*16u, K, act_clip);
                });
            else
                for (uint32_t m = 0; m < M; ++m) sx[m] = quant::build_ternary_lut_row(Xin + static_cast<size_t>(m)*K, lut + static_cast<size_t>(m)*(K/2u)*16u, K, act_clip);
            kernels::linear_forward_prequant_ternary(l1, lut, sx, Y1, M, pool);
            kernels::linear_forward_prequant_ternary(l2, lut, sx, Y2, M, pool);
            kernels::linear_forward_prequant_ternary(l3, lut, sx, Y3, M, pool);
            if (l1.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l1.lr_v, l1.lr_u_t, Y1, M, l1.N, K, l1.lr_rank, scratch, pool);
            if (l2.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l2.lr_v, l2.lr_u_t, Y2, M, l2.N, K, l2.lr_rank, scratch, pool);
            if (l3.lr_rank > 0u) kernels::add_lowrank_residual_f32(Xin, l3.lr_v, l3.lr_u_t, Y3, M, l3.N, K, l3.lr_rank, scratch, pool);
            return;
        }
        kernels::linear_forward(l1, X, Y1, M, tier, scratch, pool, act_clip);
        kernels::linear_forward(l2, X, Y2, M, tier, scratch, pool, act_clip);
        kernels::linear_forward(l3, X, Y3, M, tier, scratch, pool, act_clip);
    }

    // Single forward pass of velocity predictor u_theta(z_t, t, dt, w, text_emb).
    // Uses `now_us_fn` (optional) for zero-overhead stage profiling.
    void forward_velocity(
        const float* z_t, float t_scalar, float guidance_w,
        const float* text_emb, const float* text_pooled, uint32_t text_len,
        float* v_out, PrecisionTier tier, Arena& scratch, ThreadPool* pool,
        StageProfile* prof = nullptr, double (*now_us_fn)() = nullptr, bool use_naive_attn = false,
        float dt_scalar = 0.0f) const
    {
        ArenaScope scope(scratch);
        const uint32_t H = cfg.latent_h;
        const uint32_t W = cfg.latent_w;
        const uint32_t N = H * W;
        const uint32_t d = cfg.dit_d_model;
        const uint32_t dt = cfg.text_d_model;
        const uint32_t ff = cfg.dit_d_ff;
        const uint32_t nh = cfg.dit_n_heads;
        const uint32_t hd = d / nh;
        const uint32_t ar = cfg.dit_adaln_rank > 0 ? cfg.dit_adaln_rank : d;
        const bool has_meanflow = (cfg.feature_flags & FEAT_MEANFLOW) != 0u;
        const uint32_t tb = (t_scalar > 0.5f) ? 0u : 1u;
        auto clip_for = [&](uint32_t l, uint32_t slot) -> float {
            return act_clips ? act_clips[(l * 7u + slot) * 2u + tb] : 0.0f;
        };

        auto tick = [&]() -> double { return now_us_fn ? now_us_fn() : 0.0; };
        auto add_stage = [&](StageId sid, double t0, uint64_t macs) {
            if (!prof) return;
            size_t idx = static_cast<size_t>(sid);
            if (now_us_fn) prof->time_us[idx] += static_cast<uint64_t>(now_us_fn() - t0);
            prof->macs[idx] += macs;
        };

        float* h = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* h_norm = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* q_buf = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* k_buf = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* v_buf = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* o_buf = scratch.alloc<float>(static_cast<size_t>(N) * d);
        float* ck_buf = scratch.alloc<float>(static_cast<size_t>(text_len) * d);
        float* cv_buf = scratch.alloc<float>(static_cast<size_t>(text_len) * d);
        float* ckv_norm = scratch.alloc<float>(static_cast<size_t>(text_len) * dt);
        float* gate_buf = scratch.alloc<float>(static_cast<size_t>(N) * ff);
        float* up_buf = scratch.alloc<float>(static_cast<size_t>(N) * ff);

        // Input projection
        double ts = tick();
        kernels::linear_forward(in_proj, z_t, h, N, tier, scratch, pool);
        if (!cfg.dit_use_rope2d && pos_emb) kernels::residual_add(h, pos_emb, N * d);
        add_stage(StageId::DiT_AdaLN, ts, static_cast<uint64_t>(N) * cfg.latent_c * d);

        // Conditioning vector c = MLP(t) + W(guidance_w) + Proj(text_pooled) [+ R(dt)]
        ts = tick();
        float t_sin[128], w_sin[64], r_sin[64];
        sinusoidal_embed(t_scalar * 1000.0f, t_sin, 128);
        sinusoidal_embed(guidance_w * 100.0f, w_sin, 64);
        float* c_tmp = scratch.alloc<float>(d);
        float* c_vec = scratch.alloc<float>(d);
        float* w_vec = scratch.alloc<float>(d);
        float* p_vec = scratch.alloc<float>(d);
        float* r_vec = has_meanflow ? scratch.alloc<float>(d) : nullptr;
        kernels::linear_forward(t_fc1, t_sin, c_tmp, 1, tier, scratch, nullptr);
        kernels::silu_inplace(c_tmp, d);
        kernels::linear_forward(t_fc2, c_tmp, c_vec, 1, tier, scratch, nullptr);
        kernels::linear_forward(w_fc, w_sin, w_vec, 1, tier, scratch, nullptr);
        kernels::linear_forward(c_text_proj, text_pooled, p_vec, 1, tier, scratch, nullptr);
        if (has_meanflow) {
            sinusoidal_embed(dt_scalar * 1000.0f, r_sin, 64);
            kernels::linear_forward(r_fc, r_sin, r_vec, 1, tier, scratch, nullptr);
            for (uint32_t i = 0; i < d; ++i) c_vec[i] = math::silu(c_vec[i] + w_vec[i] + p_vec[i] + r_vec[i]);
        } else {
            for (uint32_t i = 0; i < d; ++i) c_vec[i] = math::silu(c_vec[i] + w_vec[i] + p_vec[i]);
        }

        float* c_adaln = c_vec;
        if (cfg.dit_adaln_rank > 0) {
            c_adaln = scratch.alloc<float>(ar);
            kernels::linear_forward(adaln_global, c_vec, c_adaln, 1, tier, scratch, nullptr);
            kernels::silu_inplace(c_adaln, ar);
        }
        float* mods = scratch.alloc<float>(6u * d);
        add_stage(StageId::DiT_AdaLN, ts, static_cast<uint64_t>(128 + d + 64 + dt + (has_meanflow ? 64u : 0u)) * d + static_cast<uint64_t>(d) * ar);

        for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) {
            const auto& b = blocks[l];

            // Factorized AdaLN-Zero params for block l
            ts = tick();
            kernels::linear_forward(b.adaln_proj, c_adaln, mods, 1, tier, scratch, nullptr);
            const float* sh_sa = mods + 0u * d;
            const float* sc_sa = mods + 1u * d;
            const float* gt_sa = mods + 2u * d;
            const float* sh_ff = mods + 3u * d;
            const float* sc_ff = mods + 4u * d;
            const float* gt_ff = mods + 5u * d;
            add_stage(StageId::DiT_AdaLN, ts, static_cast<uint64_t>(ar) * 6u * d);

            // 1. Self-Attention
            ts = tick();
            kernels::adaln_rmsnorm_f32(h, sh_sa, sc_sa, h_norm, N, d);
            add_stage(StageId::DiT_Norm_FWHT, ts, 0);

            ts = tick();
            shared_linear_3(b.sa_q, b.sa_k, b.sa_v, h_norm, q_buf, k_buf, v_buf, N, tier, scratch, pool, clip_for(l, 0u));
            if (cfg.dit_use_rope2d) {
                kernels::rope_2d_inplace(q_buf, H, W, nh, hd);
                kernels::rope_2d_inplace(k_buf, H, W, nh, hd);
            }
            add_stage(StageId::DiT_QKV_Out_Proj, ts, 3ull * N * d * d);

            ts = tick();
            if (use_naive_attn) {
                kernels::attention_naive_f32(q_buf, k_buf, v_buf, o_buf, N, N, nh, hd, scratch);
            } else {
                kernels::attention_flash_tiled_f32(q_buf, k_buf, v_buf, o_buf, N, N, nh, hd, pool);
            }
            add_stage(StageId::DiT_FlashAttn, ts, 2ull * N * N * d);

            ts = tick();
            if (b.ln_sa_o) kernels::rmsnorm_f32(o_buf, b.ln_sa_o, o_buf, N, d);
            kernels::linear_forward(b.sa_o, o_buf, q_buf, N, tier, scratch, pool, clip_for(l, 1u));
            kernels::residual_gate_add(h, q_buf, gt_sa, N, d);
            add_stage(StageId::DiT_QKV_Out_Proj, ts, 1ull * N * d * d);

            // 2. Cross-Attention to text tokens
            ts = tick();
            kernels::rmsnorm_f32(h, b.ln_cross_q, h_norm, N, d);
            kernels::rmsnorm_f32(text_emb, b.ln_cross_kv, ckv_norm, text_len, dt);
            add_stage(StageId::DiT_Norm_FWHT, ts, 0);

            ts = tick();
            kernels::linear_forward(b.ca_q, h_norm, q_buf, N, tier, scratch, pool, clip_for(l, 2u));
            shared_linear_2(b.ca_k, b.ca_v, ckv_norm, ck_buf, cv_buf, text_len, tier, scratch, pool, clip_for(l, 3u));
            if (use_naive_attn) {
                kernels::attention_naive_f32(q_buf, ck_buf, cv_buf, o_buf, N, text_len, nh, hd, scratch);
            } else {
                kernels::attention_flash_tiled_f32(q_buf, ck_buf, cv_buf, o_buf, N, text_len, nh, hd, pool);
            }
            if (b.ln_ca_o) kernels::rmsnorm_f32(o_buf, b.ln_ca_o, o_buf, N, d);
            kernels::linear_forward(b.ca_o, o_buf, q_buf, N, tier, scratch, pool, clip_for(l, 4u));
            kernels::residual_add(h, q_buf, N * d);
            add_stage(StageId::DiT_CrossAttn, ts, 2ull * N * d * d + 2ull * text_len * dt * d + 2ull * N * text_len * d);

            // 3. SwiGLU FFN
            ts = tick();
            kernels::adaln_rmsnorm_f32(h, sh_ff, sc_ff, h_norm, N, d);
            add_stage(StageId::DiT_Norm_FWHT, ts, 0);

            ts = tick();
            shared_linear_2(b.gate, b.up, h_norm, gate_buf, up_buf, N, tier, scratch, pool, clip_for(l, 5u));
            kernels::swiglu_f32(gate_buf, up_buf, gate_buf, N * ff);
            if (b.ln_ff_down) kernels::rmsnorm_f32(gate_buf, b.ln_ff_down, gate_buf, N, ff);
            kernels::linear_forward(b.down, gate_buf, q_buf, N, tier, scratch, pool, clip_for(l, 6u));
            kernels::residual_gate_add(h, q_buf, gt_ff, N, d);
            add_stage(StageId::DiT_FFN, ts, 3ull * N * d * ff);
        }

        ts = tick();
        float* fmod = scratch.alloc<float>(2u * d);
        kernels::linear_forward(final_adaln, c_adaln, fmod, 1, tier, scratch, nullptr);
        kernels::adaln_rmsnorm_f32(h, fmod, fmod + d, h_norm, N, d);
        kernels::linear_forward(out_proj, h_norm, v_out, N, tier, scratch, pool);
        add_stage(StageId::DiT_Output, ts, static_cast<uint64_t>(ar) * 2u * d + static_cast<uint64_t>(N) * d * cfg.latent_c);
    }

    // Runs 1-step or 2-step CFG-folded Flow/MeanFlow sampling (or classic multi-step CFG baseline!).
    // When cfg_passes == 1, guidance_w is folded directly into conditioning vector.
    void sample_latents(
        const float* text_emb, const float* text_pooled, uint32_t text_len,
        const float* null_emb, const float* null_pooled, // used only if cfg_passes == 2
        uint32_t steps, uint32_t cfg_passes, float guidance_w, uint64_t seed,
        float* z_out, PrecisionTier tier, Arena& scratch, ThreadPool* pool,
        StageProfile* prof = nullptr, double (*now_us_fn)() = nullptr, bool use_naive_attn = false) const
    {
        ArenaScope scope(scratch);
        const uint32_t n_elem = cfg.latent_h * cfg.latent_w * cfg.latent_c;
        math::Rng rng;
        rng.seed(seed);
        rng.fill_normal(z_out, n_elem, 1.0f);

        float* v_cond = scratch.alloc<float>(n_elem);
        float* v_uncond = (cfg_passes == 2) ? scratch.alloc<float>(n_elem) : nullptr;
        float dt = 1.0f / static_cast<float>(steps > 0 ? steps : 1u);

        for (uint32_t s = 0; s < steps; ++s) {
            // Rectified flow / MeanFlow convention: t=1 (noise) -> t=0 (data), z_{t-dt} = z_t + dt * u(z_t, t, dt)
            float t = 1.0f - static_cast<float>(s) * dt;
            if (cfg_passes == 1) {
                forward_velocity(z_out, t, guidance_w, text_emb, text_pooled, text_len,
                                 v_cond, tier, scratch, pool, prof, now_us_fn, use_naive_attn, dt);
                for (uint32_t i = 0; i < n_elem; ++i) z_out[i] += dt * v_cond[i];
            } else {
                forward_velocity(z_out, t, 1.0f, text_emb, text_pooled, text_len,
                                 v_cond, tier, scratch, pool, prof, now_us_fn, use_naive_attn, dt);
                forward_velocity(z_out, t, 1.0f, null_emb ? null_emb : text_emb, null_pooled ? null_pooled : text_pooled, text_len,
                                 v_uncond, tier, scratch, pool, prof, now_us_fn, use_naive_attn, dt);
                for (uint32_t i = 0; i < n_elem; ++i) {
                    float vg = v_uncond[i] + guidance_w * (v_cond[i] - v_uncond[i]);
                    z_out[i] += dt * vg;
                }
            }
        }
        if (prof) {
            prof->steps_run = steps;
            prof->cfg_passes = cfg_passes;
        }
    }
};

} // namespace bt2i
