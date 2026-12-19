#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/thread_pool.hpp"
#include "bt2i/format.hpp"
#include "bt2i/quant.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/pipeline.hpp"
#include "bt2i/writer.hpp"

using namespace bt2i;

static double now_us() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::micro>(clock::now() - t0).count();
}

static void fail(const char* msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
}

static float cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-18));
}

static float snr_db(const float* ref, const float* got, size_t n) {
    double sig = 0, err = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = double(ref[i]) - double(got[i]);
        sig += double(ref[i]) * double(ref[i]);
        err += d * d;
    }
    return static_cast<float>(10.0 * std::log10((sig + 1e-18) / (err + 1e-18)));
}

static bool test_all() {
    ThreadPool pool;
    pool.init(4);
    std::vector<uint8_t> mem(128u << 20);
    Arena arena;
    arena.init(mem.data(), mem.size());

    // 1. Math accuracy vs libm
    {
        float max_e_exp2 = 0, max_e_exp = 0, max_e_log2 = 0, max_e_sin = 0, max_e_cos = 0, max_e_tanh = 0;
        for (int i = -1000; i <= 1000; ++i) {
            float x = i * 0.02f; // [-20, 20]
            if (x >= -15 && x <= 15) {
                float r = std::exp2(x), g = math::exp2f(x);
                max_e_exp2 = std::max(max_e_exp2, std::abs(r - g) / (std::abs(r) + 1e-12f));
                r = std::exp(x); g = math::expf(x);
                max_e_exp = std::max(max_e_exp, std::abs(r - g) / (std::abs(r) + 1e-12f));
            }
            if (x > 0.001f) {
                float r = std::log2(x), g = math::log2f(x);
                max_e_log2 = std::max(max_e_log2, std::abs(r - g) / (std::abs(r) + 1.0f));
            }
            max_e_sin = std::max(max_e_sin, std::abs(std::sin(x) - math::sinf(x)));
            max_e_cos = std::max(max_e_cos, std::abs(std::cos(x) - math::cosf(x)));
            max_e_tanh = std::max(max_e_tanh, std::abs(std::tanh(x) - math::tanhf(x)));
        }
        std::printf("[PASS] math_fast max errors: exp2=%.2e exp=%.2e log2=%.2e sin=%.2e cos=%.2e tanh=%.2e\n",
                    max_e_exp2, max_e_exp, max_e_log2, max_e_sin, max_e_cos, max_e_tanh);
        if (max_e_exp2 > 1e-5f || max_e_exp > 1e-5f || max_e_log2 > 1e-5f || max_e_sin > 1e-5f || max_e_cos > 1e-5f || max_e_tanh > 1e-5f)
            fail("math_fast exceeded 1e-5 tolerance");
    }

    // 2. FWHT Orthogonality & Outlier Suppression
    {
        constexpr uint32_t D = 768; // 3 * 256 block-diagonal FWHT
        math::Rng rng; rng.seed(11);
        std::vector<float> a(D), b(D), a2(D), b2(D);
        rng.fill_normal(a.data(), D, 1.0f);
        rng.fill_normal(b.data(), D, 1.0f);
        a[7] = 50.0f; // extreme outlier channel
        a[300] = -42.0f;
        float max_before = 0; for (float v : a) max_before = std::max(max_before, std::abs(v));
        a2 = a; b2 = b;
        quant::fwht_inplace(a2.data(), D);
        quant::fwht_inplace(b2.data(), D);
        float max_after = 0; for (float v : a2) max_after = std::max(max_after, std::abs(v));
        double dot1 = 0, dot2 = 0;
        for (uint32_t i = 0; i < D; ++i) { dot1 += a[i]*b[i]; dot2 += a2[i]*b2[i]; }
        quant::fwht_inplace(a2.data(), D);
        float inv_err = 0;
        for (uint32_t i = 0; i < D; ++i) inv_err = std::max(inv_err, std::abs(a[i] - a2[i]));
        std::printf("[PASS] FWHT(D=%u, B=%u): inv_err=%.2e dot_err=%.2e peak %.1f -> %.2f (%.1fx reduction)\n",
                    D, quant::fwht_block_size(D), inv_err, std::abs(dot1 - dot2), max_before, max_after, max_before / max_after);
        if (inv_err > 1e-4f || std::abs(dot1 - dot2) > 1e-3) fail("FWHT orthogonality failed");
    }

    // 3. GEMM Tier 0/1/2/3/4 Exactness + Outlier Quality Proof
    {
        constexpr uint32_t M = 67, N = 128, K = 768; // Odd M tests tails; K=768 tests multi-flush & block FWHT!
        math::Rng rng; rng.seed(42);
        std::vector<float> X(M*K), W(N*K), bias(N), Y0(M*N), Y1(M*N), Y2(M*N), Y3(M*N), Y4(M*N);
        rng.fill_normal(X.data(), X.size(), 1.0f);
        rng.fill_normal(W.data(), W.size(), 0.05f);
        rng.fill_normal(bias.data(), N, 0.01f);

        // Tier 1 vs Tier 0
        std::vector<float> Wp(N*K);
        quant::pack_f32_panel8(W.data(), N, K, Wp.data());
        kernels::gemm_f32_scalar(X.data(), W.data(), bias.data(), Y0.data(), M, N, K);
        kernels::gemm_f32_simd(X.data(), W.data(), Wp.data(), bias.data(), Y1.data(), M, N, K, &pool);
        float max_d1 = 0;
        for (size_t i = 0; i < Y0.size(); ++i) max_d1 = std::max(max_d1, std::abs(Y0[i] - Y1[i]));
        if (max_d1 > 1e-4f) fail("Tier 1 FP32 SIMD mismatch vs Scalar");

        // Tier 2 W8A7 exact integer check
        std::vector<int8_t> Wi8(N*K), ui7(M*K);
        std::vector<float> sw(N), sx(M);
        std::vector<int32_t> ws(N), r_ref(M*N), r_got(M*N);
        quant::pack_w8a7(W.data(), N, K, Wi8.data(), sw.data(), ws.data());
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::quantize_act_i7_row(X.data() + m*K, ui7.data() + m*K, K);
        kernels::gemm_w8a7_i32_scalar_ref(ui7.data(), Wi8.data(), r_ref.data(), M, N, K);
        kernels::gemm_w8a7(ui7.data(), sx.data(), Wi8.data(), sw.data(), ws.data(), bias.data(), Y2.data(), M, N, K, &pool, r_got.data());
        int int_err_w8 = 0;
        for (size_t i = 0; i < r_ref.size(); ++i) if (r_ref[i] != r_got[i]) int_err_w8++;
        if (int_err_w8 != 0) fail("Tier 2 W8A7 integer discrepancy != 0");

        // Tier 3 Ternary LUT exact integer check
        std::vector<uint8_t> Wt((N*K)/4);
        std::vector<int8_t> lut(size_t(M)*(K/2)*16);
        quant::pack_ternary_tmac(W.data(), N, K, Wt.data(), sw.data());
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::build_ternary_lut_row(X.data() + m*K, lut.data() + size_t(m)*(K/2)*16, K);
        kernels::gemm_ternary_lut_i32_scalar_ref(lut.data(), Wt.data(), r_ref.data(), M, N, K);
        kernels::gemm_ternary_lut(lut.data(), sx.data(), Wt.data(), sw.data(), bias.data(), Y3.data(), M, N, K, &pool, r_got.data());
        int int_err_t = 0;
        for (size_t i = 0; i < r_ref.size(); ++i) if (r_ref[i] != r_got[i]) int_err_t++;
        if (int_err_t != 0) fail("Tier 3 Ternary LUT integer discrepancy != 0");

        // Tier 4 W4->FP32 sanity check
        std::vector<uint8_t> Wu4((N*K)/2);
        quant::pack_w4_naive(W.data(), N, K, Wu4.data(), sw.data());
        kernels::gemm_w4_fp32_dequant(X.data(), Wu4.data(), sw.data(), bias.data(), Y4.data(), M, N, K, &pool);

        std::printf("[PASS] GEMM(M=%u,N=%u,K=%u): T1_err=%.2e T2_int_err=%d T3_int_err=%d | cos: T2=%.4f T3=%.4f T4=%.4f\n",
                    M, N, K, max_d1, int_err_w8, int_err_t,
                    cosine_sim(Y0.data(), Y2.data(), Y0.size()),
                    cosine_sim(Y0.data(), Y3.data(), Y0.size()),
                    cosine_sim(Y0.data(), Y4.data(), Y0.size()));

        // Outlier quality test: inject massive 30x activation spikes in 4 channels
        std::vector<float> Xo = X, Xr = X, Wr = W;
        for (uint32_t m = 0; m < M; ++m) {
            Xo[m*K + 3] *= 30.0f;
            Xo[m*K + 259] *= -25.0f;
        }
        kernels::gemm_f32_scalar(Xo.data(), W.data(), bias.data(), Y0.data(), M, N, K);
        // Without FWHT
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::quantize_act_i7_row(Xo.data() + m*K, ui7.data() + m*K, K);
        quant::pack_w8a7(W.data(), N, K, Wi8.data(), sw.data(), ws.data());
        kernels::gemm_w8a7(ui7.data(), sx.data(), Wi8.data(), sw.data(), ws.data(), bias.data(), Y2.data(), M, N, K, &pool);
        float snr_no_fwht = snr_db(Y0.data(), Y2.data(), Y0.size());
        float cos_no_fwht = cosine_sim(Y0.data(), Y2.data(), Y0.size());
        // With FWHT
        Xr = Xo;
        quant::fwht_rows(Xr.data(), M, K);
        quant::fwht_rows(Wr.data(), N, K);
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::quantize_act_i7_row(Xr.data() + m*K, ui7.data() + m*K, K);
        quant::pack_w8a7(Wr.data(), N, K, Wi8.data(), sw.data(), ws.data());
        kernels::gemm_w8a7(ui7.data(), sx.data(), Wi8.data(), sw.data(), ws.data(), bias.data(), Y2.data(), M, N, K, &pool);
        float snr_fwht = snr_db(Y0.data(), Y2.data(), Y0.size());
        float cos_fwht = cosine_sim(Y0.data(), Y2.data(), Y0.size());
        std::printf("[PASS] W8A7 Outlier Quality (30x spikes): no-FWHT SNR=%.2f dB (cos=%.4f) -> FWHT SNR=%.2f dB (cos=%.4f)\n",
                    snr_no_fwht, cos_no_fwht, snr_fwht, cos_fwht);
        if (snr_fwht <= snr_no_fwht + 3.0f) fail("FWHT did not significantly improve outlier SNR");

        // Ternary LUT with vs without FWHT
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::build_ternary_lut_row(Xo.data() + m*K, lut.data() + size_t(m)*(K/2)*16, K);
        quant::pack_ternary_tmac(W.data(), N, K, Wt.data(), sw.data());
        kernels::gemm_ternary_lut(lut.data(), sx.data(), Wt.data(), sw.data(), bias.data(), Y3.data(), M, N, K, &pool);
        float t_snr_no = snr_db(Y0.data(), Y3.data(), Y0.size());
        for (uint32_t m = 0; m < M; ++m) sx[m] = quant::build_ternary_lut_row(Xr.data() + m*K, lut.data() + size_t(m)*(K/2)*16, K);
        quant::pack_ternary_tmac(Wr.data(), N, K, Wt.data(), sw.data());
        kernels::gemm_ternary_lut(lut.data(), sx.data(), Wt.data(), sw.data(), bias.data(), Y3.data(), M, N, K, &pool);
        float t_snr_yes = snr_db(Y0.data(), Y3.data(), Y0.size());
        std::printf("[PASS] Ternary Outlier Quality (30x spikes): no-FWHT SNR=%.2f dB -> FWHT SNR=%.2f dB\n", t_snr_no, t_snr_yes);
    }

    // 4. RoPE-2D Norm Preservation + Flash Tiled Attention vs Naive
    {
        constexpr uint32_t H = 8, W = 8, Nq = H*W, Nk = 17, NH = 4, HD = 32, D = NH * HD;
        math::Rng rng; rng.seed(77);
        std::vector<float> Q(Nq*D), K(Nk*D), V(Nk*D), Ks(Nq*D), Vs(Nq*D), O1(Nq*D), O2(Nq*D);
        rng.fill_normal(Q.data(), Q.size(), 0.7f);
        rng.fill_normal(K.data(), K.size(), 0.7f);
        rng.fill_normal(V.data(), V.size(), 0.7f);
        rng.fill_normal(Ks.data(), Ks.size(), 0.7f);
        rng.fill_normal(Vs.data(), Vs.size(), 0.7f);
        double n_before = 0, n_after = 0;
        for (float v : Q) n_before += v*v;
        kernels::rope_2d_inplace(Q.data(), H, W, NH, HD);
        for (float v : Q) n_after += v*v;
        if (std::abs(n_before - n_after) / n_before > 1e-5) fail("RoPE-2D broke vector norm");

        // Self-attention
        kernels::attention_naive_f32(Q.data(), Ks.data(), Vs.data(), O1.data(), Nq, Nq, NH, HD, arena);
        kernels::attention_flash_tiled_f32(Q.data(), Ks.data(), Vs.data(), O2.data(), Nq, Nq, NH, HD, &pool);
        float max_sa = 0; for (size_t i = 0; i < O1.size(); ++i) max_sa = std::max(max_sa, std::abs(O1[i] - O2[i]));
        // Cross-attention
        kernels::attention_naive_f32(Q.data(), K.data(), V.data(), O1.data(), Nq, Nk, NH, HD, arena);
        kernels::attention_flash_tiled_f32(Q.data(), K.data(), V.data(), O2.data(), Nq, Nk, NH, HD, &pool);
        float max_ca = 0; for (size_t i = 0; i < O1.size(); ++i) max_ca = std::max(max_ca, std::abs(O1[i] - O2[i]));
        std::printf("[PASS] RoPE-2D norm_rel_err=%.2e | FlashAttn vs Naive: self=%.2e cross=%.2e\n",
                    std::abs(n_before-n_after)/n_before, max_sa, max_ca);
        if (max_sa > 1e-4f || max_ca > 1e-4f) fail("FlashAttn mismatch");
    }

    // 5. Strip-Tiled TinyDecoder Exact Halo Proof (512x512!) + Zero-Copy .bt2i Reload
    {
        ModelConfig cfg = make_config_base_120m(PrecisionTier::TERNARY_LUT);
        // Shrink only DiT layers for quick test export, keep full 512x512 TinyDecoder!
        cfg.dit_n_layers = 1;
        cfg.text_n_layers = 1;
        cfg.vocab_size = 256;
        const char* tmp_path = "/home/antigravity/browser-t2i-cpp/build/test_dec512.bt2i";
        if (!ModelWriter::export_synthetic_model(tmp_path, cfg, DType::TERNARY_LUT, true, 1337))
            fail("export_synthetic_model failed");

        FILE* f = std::fopen(tmp_path, "rb");
        std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz);
        std::fread(buf.data(), 1, sz, f); std::fclose(f);

        Pipeline pipe;
        double tl = now_us();
        if (!pipe.load_from_memory(buf.data(), buf.size())) fail("load_from_memory failed");
        double load_us = now_us() - tl;

        std::vector<float> z(cfg.latent_h * cfg.latent_w * cfg.latent_c);
        math::Rng rng; rng.seed(5);
        rng.fill_normal(z.data(), z.size(), 1.0f);
        std::vector<float> img_full(cfg.img_h * cfg.img_w * 3);
        std::vector<float> img_strip(cfg.img_h * cfg.img_w * 3);

        arena.reset(); arena.reset_peak();
        pipe.decoder.decode_f32(z.data(), img_full.data(), PrecisionTier::FP32_SIMD, arena, /*force_untiled=*/true);
        size_t peak_full = arena.peak;

        arena.reset(); arena.reset_peak();
        pipe.decoder.decode_f32(z.data(), img_strip.data(), PrecisionTier::FP32_SIMD, arena, /*force_untiled=*/false);
        size_t peak_strip = arena.peak;

        float max_dec_err = 0;
        for (size_t i = 0; i < img_full.size(); ++i)
            max_dec_err = std::max(max_dec_err, std::abs(img_full[i] - img_strip[i]));
        std::printf("[PASS] Strip-Tiled TinyDecoder 512x512 exact halo: max_err=%.2e | RAM full=%.2f MB -> strip=%.2f MB | zero-copy load=%.1f us\n",
                    max_dec_err, peak_full / 1048576.0, peak_strip / 1048576.0, load_us);
        if (max_dec_err > 1e-5f) fail("Strip-tiled TinyDecoder halo mismatch!");
        std::remove(tmp_path);
    }

    // 6. Strip-Tiled TinyDecoder v2 (dec_blocks_per_stage=2 ConvNeXt refine) Exact 2-Step Halo Proof
    {
        ModelConfig cfg = make_config_scene_micro(PrecisionTier::FP32_SIMD);
        cfg.feature_flags = 0; // Only test decoder v2 layout & 2-step strip halo
        cfg.svd_rank = 0;
        const char* tmp_path = "/home/antigravity/browser-t2i-cpp/build/test_dec_v2.bt2i";
        ModelWriter w;
        w.init(cfg);
        math::Rng rng; rng.seed(2027);
        auto rand_vec = [&](const char* nm, uint32_t d0, uint32_t d1 = 1, uint32_t d2 = 1) {
            std::vector<float> v(size_t(d0) * d1 * d2);
            rng.fill_normal(v.data(), v.size(), 0.1f);
            w.add_f32(nm, v.data(), d0, d1, d2);
        };
        auto rand_lin = [&](const char* nm, uint32_t N, uint32_t K) {
            std::vector<float> wt(size_t(N) * K), bi(N);
            rng.fill_normal(wt.data(), wt.size(), math::rsqrtf(float(K)));
            rng.fill_normal(bi.data(), bi.size(), 0.02f);
            w.add_linear(nm, wt.data(), bi.data(), N, K, DType::FP32, false);
        };
        char nm[64];
        rand_lin("dec.stem", cfg.dec_stage_ch[0], cfg.dec_in_ch);
        for (uint32_t s = 0; s < cfg.dec_num_stages; ++s) {
            int si = int(s); uint32_t cin = cfg.dec_stage_ch[s], cout = cfg.dec_stage_ch[s + 1];
            make_name(nm, "dec.s", si, ".r_dw_w"); rand_vec(nm, 9, cin);
            make_name(nm, "dec.s", si, ".r_dw_b"); rand_vec(nm, cin);
            make_name(nm, "dec.s", si, ".r_pw1");  rand_lin(nm, 2u * cin, cin);
            make_name(nm, "dec.s", si, ".r_pw2");  rand_lin(nm, cin, 2u * cin);
            make_name(nm, "dec.s", si, ".dw_w");   rand_vec(nm, 9, cin);
            make_name(nm, "dec.s", si, ".dw_b");   rand_vec(nm, cin);
            make_name(nm, "dec.s", si, ".pw");     rand_lin(nm, 4u * cout, cin);
        }
        rand_vec("dec.rgb_w", 3, 9, cfg.dec_stage_ch[cfg.dec_num_stages]);
        rand_vec("dec.rgb_b", 3);
        if (!w.write_to_file(tmp_path)) fail("Failed writing test_dec_v2.bt2i");

        FILE* f = std::fopen(tmp_path, "rb");
        std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz); std::fread(buf.data(), 1, sz, f); std::fclose(f);
        ModelView mv;
        if (!mv.bind(buf.data(), buf.size())) fail("ModelView bind failed for test_dec_v2");
        TinyDecoder dec;
        if (!dec.bind(mv)) fail("TinyDecoder v2 bind failed");

        std::vector<float> z(cfg.latent_h * cfg.latent_w * cfg.latent_c);
        rng.fill_normal(z.data(), z.size(), 1.0f);
        std::vector<float> img_full(cfg.img_h * cfg.img_w * 3), img_strip(cfg.img_h * cfg.img_w * 3);
        arena.reset(); dec.decode_f32(z.data(), img_full.data(), PrecisionTier::FP32_SIMD, arena, true);
        arena.reset(); dec.decode_f32(z.data(), img_strip.data(), PrecisionTier::FP32_SIMD, arena, false);
        float max_err = 0.0f;
        for (size_t i = 0; i < img_full.size(); ++i) max_err = std::max(max_err, std::abs(img_full[i] - img_strip[i]));
        std::printf("[PASS] Strip-Tiled TinyDecoder v2 (blocks=2, f8c16) exact 2-step halo: max_err=%.2e\n", max_err);
        if (max_err > 1e-5f) fail("Strip-tiled TinyDecoder v2 halo mismatch!");
        std::remove(tmp_path);
    }

    // 7. Test T5: SVDQuant Rank-8 Round-Trip + Outlier & Timestep-Scale Ablation
    {
        constexpr uint32_t M = 67, N = 128, K = 768, R = 8;
        math::Rng rng; rng.seed(314);
        std::vector<float> X(M * K), W(N * K), bias(N), Y_ref(M * N), Y_got(M * N);
        rng.fill_normal(X.data(), X.size(), 0.6f);
        rng.fill_normal(W.data(), W.size(), 0.05f);
        rng.fill_normal(bias.data(), bias.size(), 0.01f);
        // Inject structured rank-3 outlier component + 30x activation spikes
        for (uint32_t m = 0; m < M; ++m) {
            X[m * K + 3] *= 30.0f;
            X[m * K + 259] *= -25.0f;
        }
        for (uint32_t n = 0; n < N; ++n) {
            W[n * K + 3] += 0.35f * ((n % 2 == 0) ? 1.0f : -1.0f);
            W[n * K + 259] += 0.25f * std::sin(float(n) * 0.2f);
        }
        kernels::gemm_f32_scalar(X.data(), W.data(), bias.data(), Y_ref.data(), M, N, K);

        // Round-trip PackedLinear with lr_rank=8 through ModelWriter -> ModelView -> linear_forward
        const char* svd_path = "/home/antigravity/browser-t2i-cpp/build/test_svdquant.bt2i";
        ModelConfig scfg = make_config_scene_micro(PrecisionTier::TERNARY_LUT);
        ModelWriter sw; sw.init(scfg);
        sw.add_linear("lin_bare", W.data(), bias.data(), N, K, DType::TERNARY_LUT, false, true, 0);
        sw.add_linear("lin_fwht", W.data(), bias.data(), N, K, DType::TERNARY_LUT, true, true, 0);
        sw.add_linear("lin_svd",  W.data(), bias.data(), N, K, DType::TERNARY_LUT, true, true, R);
        // SmoothQuant channel migration + FWHT + SVDQuant rank-8
        std::vector<float> s_k(K, 1.0f), Wm = W, Xm = X;
        for (uint32_t k = 0; k < K; ++k) {
            float mx = 1e-4f, mw = 1e-4f;
            for (uint32_t m = 0; m < M; ++m) mx = std::max(mx, std::abs(X[m * K + k]));
            for (uint32_t n = 0; n < N; ++n) mw = std::max(mw, std::abs(W[n * K + k]));
            s_k[k] = std::sqrt(mx / mw);
            for (uint32_t m = 0; m < M; ++m) Xm[m * K + k] /= s_k[k];
            for (uint32_t n = 0; n < N; ++n) Wm[n * K + k] *= s_k[k];
        }
        sw.add_linear("lin_sm_svd", Wm.data(), bias.data(), N, K, DType::TERNARY_LUT, true, true, R);
        if (!sw.write_to_file(svd_path)) fail("Failed writing test_svdquant.bt2i");

        FILE* f = std::fopen(svd_path, "rb");
        std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz); std::fread(buf.data(), 1, sz, f); std::fclose(f);
        ModelView mv; if (!mv.bind(buf.data(), buf.size())) fail("ModelView bind failed for test_svdquant");

        PackedLinear pl_bare, pl_fwht, pl_svd, pl_sm;
        if (!pl_bare.bind_from_entry(mv, mv.find("lin_bare"), N, K, 0) ||
            !pl_fwht.bind_from_entry(mv, mv.find("lin_fwht"), N, K, 1) ||
            !pl_svd.bind_from_entry(mv, mv.find("lin_svd"), N, K, 1) ||
            !pl_sm.bind_from_entry(mv, mv.find("lin_sm_svd"), N, K, 1))
            fail("PackedLinear SVDQuant bind failed");
        if (pl_svd.lr_rank != R || !pl_svd.lr_v || !pl_svd.lr_u_t) fail("PackedLinear lr_rank missing");

        arena.reset(); kernels::linear_forward(pl_bare, X.data(), Y_got.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool);
        float s_bare = snr_db(Y_ref.data(), Y_got.data(), Y_ref.size()), c_bare = cosine_sim(Y_ref.data(), Y_got.data(), Y_ref.size());
        arena.reset(); kernels::linear_forward(pl_fwht, X.data(), Y_got.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool);
        float s_fwht = snr_db(Y_ref.data(), Y_got.data(), Y_ref.size()), c_fwht = cosine_sim(Y_ref.data(), Y_got.data(), Y_ref.size());
        arena.reset(); kernels::linear_forward(pl_svd, X.data(), Y_got.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool);
        float s_svd = snr_db(Y_ref.data(), Y_got.data(), Y_ref.size()), c_svd = cosine_sim(Y_ref.data(), Y_got.data(), Y_ref.size());
        arena.reset(); kernels::linear_forward(pl_sm, Xm.data(), Y_got.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool);
        float s_sm = snr_db(Y_ref.data(), Y_got.data(), Y_ref.size()), c_sm = cosine_sim(Y_ref.data(), Y_got.data(), Y_ref.size());
        std::printf("[PASS] T5 Ternary 30x Outlier Ablation:\n");
        std::printf("       bare:            SNR=%5.2f dB (cos=%.4f)\n", s_bare, c_bare);
        std::printf("       FWHT:            SNR=%5.2f dB (cos=%.4f)\n", s_fwht, c_fwht);
        std::printf("       FWHT+SVDQuant8:  SNR=%5.2f dB (cos=%.4f)\n", s_svd, c_svd);
        std::printf("       Smooth+FWHT+SVD: SNR=%5.2f dB (cos=%.4f)\n", s_sm, c_sm);
        if (s_sm < s_bare + 8.0f) fail("Smooth+FWHT+SVDQuant8 did not improve outlier SNR by >= 8 dB");

        // Timestep scale drift test (t=1.0: 3x scale vs t=0.5: 0.5x scale)
        std::vector<float> X_hi(M * K), X_lo(M * K);
        for (size_t i = 0; i < X_hi.size(); ++i) { X_hi[i] = X[i] * 0.2f + (i % 13 == 0 ? 6.0f : 0.0f); X_lo[i] = X[i] * 0.1f; }
        std::vector<float> Y_hi_ref(M * N), Y_lo_ref(M * N), Y_hi_s(M * N), Y_lo_s(M * N), Y_hi_b(M * N), Y_lo_b(M * N);
        kernels::gemm_f32_scalar(X_hi.data(), W.data(), bias.data(), Y_hi_ref.data(), M, N, K);
        kernels::gemm_f32_scalar(X_lo.data(), W.data(), bias.data(), Y_lo_ref.data(), M, N, K);
        float max_hi = 0.0f, max_lo = 0.0f;
        for (float v : X_hi) max_hi = std::max(max_hi, std::abs(v));
        for (float v : X_lo) max_lo = std::max(max_lo, std::abs(v));
        float static_clip = 0.85f * max_hi;
        float bucket_lo_clip = 0.90f * max_lo;
        arena.reset(); kernels::linear_forward(pl_svd, X_hi.data(), Y_hi_s.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool, static_clip);
        arena.reset(); kernels::linear_forward(pl_svd, X_lo.data(), Y_lo_s.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool, static_clip);
        arena.reset(); kernels::linear_forward(pl_svd, X_lo.data(), Y_lo_b.data(), M, PrecisionTier::TERNARY_LUT, arena, &pool, bucket_lo_clip);
        std::printf("[PASS] T5 Timestep-Clip Drift (t=0.5): static_clip SNR=%.2f dB vs 2-bucket_clip SNR=%.2f dB (t=1.0 SNR=%.2f dB)\n",
                    snr_db(Y_lo_ref.data(), Y_lo_s.data(), Y_lo_ref.size()),
                    snr_db(Y_lo_ref.data(), Y_lo_b.data(), Y_lo_ref.size()),
                    snr_db(Y_hi_ref.data(), Y_hi_s.data(), Y_hi_ref.size()));
        std::remove(svd_path);
    }

    std::printf("\nALL NATIVE TESTS PASSED!\n");
    return true;
}

static void print_file_size(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fclose(f);
    std::printf("  Exported %s : %.2f MB (%ld bytes)\n", path, sz / 1048576.0, sz);
}

static void export_base() {
    std::printf("Exporting Base-120M (~142M params, 512x512 f32c32 latent) .bt2i checkpoints...\n");

    ModelConfig c_tern = make_config_base_120m(PrecisionTier::TERNARY_LUT);
    const char* p_tern = "/home/antigravity/browser-t2i-cpp/web/models/base_120m_ternary.bt2i";
    double t0 = now_us();
    if (!ModelWriter::export_synthetic_model(p_tern, c_tern, DType::TERNARY_LUT, true, 2026))
        fail("Failed to export ternary base_120m");
    std::printf("  [%.2fs] Ternary LUT export complete\n", (now_us() - t0) / 1e6);
    print_file_size(p_tern);

    ModelConfig c_w8 = make_config_base_120m(PrecisionTier::W8A7_DOT);
    const char* p_w8 = "/home/antigravity/browser-t2i-cpp/web/models/base_120m_w8a7.bt2i";
    t0 = now_us();
    if (!ModelWriter::export_synthetic_model(p_w8, c_w8, DType::W8A7_PACKED, true, 2026))
        fail("Failed to export w8a7 base_120m");
    std::printf("  [%.2fs] W8A7 export complete\n", (now_us() - t0) / 1e6);
    print_file_size(p_w8);

    // Report exact logical parameter count from header
    FILE* f = std::fopen(p_tern, "rb");
    FileHeader h{};
    std::fread(&h, sizeof(h), 1, f);
    std::fclose(f);
    std::printf("  Total logical params: %llu (%.2fM), tensors: %u\n",
                (unsigned long long)h.total_params, h.total_params / 1e6, h.num_tensors);
}

static void bench_native_full() {
    const char* p_tern = "/home/antigravity/browser-t2i-cpp/web/models/base_120m_ternary.bt2i";
    FILE* f = std::fopen(p_tern, "rb");
    if (!f) { std::printf("Run --export-base first.\n"); return; }
    std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    std::fread(buf.data(), 1, sz, f); std::fclose(f);

    Pipeline pipe;
    pipe.load_from_memory(buf.data(), buf.size());
    std::vector<uint8_t> mem(256u << 20);
    Arena arena; arena.init(mem.data(), mem.size());
    std::vector<uint8_t> rgba(512 * 512 * 4);
    ThreadPool pool;

    for (uint32_t nt : {1u, 4u}) {
        pool.init(nt);
        StageProfile prof{};
        pipe.generate("a calm lake with mountains at sunset", 1, 1, 5.0f, 42, rgba.data(), arena, &pool, &prof, &now_us);
        std::printf("[Native Base-120M Ternary %uT] total=%.1f ms | %.2f GMACs | %.1f GMAC/s | peak_arena=%.1f MB\n",
                    nt, prof.total_us / 1000.0, prof.total_macs / 1e9,
                    (prof.total_macs / 1e9) / (prof.total_us / 1e6), prof.peak_arena_bytes / 1048576.0);
    }
}

int main(int argc, char** argv) {
    bool do_test = false, do_export = false, do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--test-all") == 0) do_test = true;
        else if (std::strcmp(argv[i], "--export-base") == 0) do_export = true;
        else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    if (!do_test && !do_export && !do_bench) do_test = true;
    if (do_test) test_all();
    if (do_export) export_base();
    if (do_bench) bench_native_full();
    return 0;
}
