#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/thread_pool.hpp"
#include "bt2i/tokenizer.hpp"
#include "bt2i/pipeline.hpp"
#include "bt2i/trainer.hpp"

using namespace bt2i;

static double now_us() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::micro>(clock::now() - t0).count();
}

// Compositional 64x64 procedural scene dataset:
// 5 skies x 3 celestials x 3 positions x 4 terrains x 4 foreground objects = 720 scenes!
static const char* kSkies[5]     = { "blue sky", "sunset sky", "night sky", "purple twilight", "golden dawn" };
static const char* kCelest[3]    = { "bright sun", "white moon", "golden star" };
static const char* kPos[3]       = { "left", "center", "right" };
static const char* kTerrains[4]  = { "dark ocean", "green hills", "snowy mountains", "desert dunes" };
static const char* kObjects[4]   = { "pine tree", "red house", "sailboat", "lighthouse" };

struct SceneSpec {
    int sky, cel, pos, ter, obj;
    std::string prompt;
    uint32_t tok_ids[MAX_SEQ_TEXT];
    std::vector<float> rgb; // [64*64*3] in [-1, 1]
};

static inline void blend_px(float* img, int x, int y, float r, float g, float b, float a = 1.0f) {
    if (x < 0 || x >= 64 || y < 0 || y >= 64 || a <= 0.0f) return;
    if (a > 1.0f) a = 1.0f;
    float* p = img + (y * 64 + x) * 3;
    p[0] = p[0] * (1.0f - a) + r * a;
    p[1] = p[1] * (1.0f - a) + g * a;
    p[2] = p[2] * (1.0f - a) + b * a;
}

static inline float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

static void render_scene(SceneSpec& s) {
    s.rgb.assign(64 * 64 * 3, 0.0f);
    std::vector<float> tmp(64 * 64 * 3, 0.0f);

    float st[5][2][3] = {
        { {0.10f, 0.42f, 0.90f}, {0.58f, 0.84f, 0.99f} },
        { {0.28f, 0.14f, 0.45f}, {0.99f, 0.42f, 0.14f} },
        { {0.03f, 0.04f, 0.14f}, {0.09f, 0.14f, 0.30f} },
        { {0.22f, 0.08f, 0.42f}, {0.82f, 0.32f, 0.62f} },
        { {0.42f, 0.28f, 0.56f}, {0.99f, 0.84f, 0.42f} },
    };
    for (int y = 0; y < 64; ++y) {
        float t = clamp01(float(y) / 36.0f);
        float r = st[s.sky][0][0] * (1-t) + st[s.sky][1][0] * t;
        float g = st[s.sky][0][1] * (1-t) + st[s.sky][1][1] * t;
        float b = st[s.sky][0][2] * (1-t) + st[s.sky][1][2] * t;
        for (int x = 0; x < 64; ++x) blend_px(tmp.data(), x, y, r, g, b, 1.0f);
    }
    if (s.sky == 2 || s.sky == 3) {
        math::Rng sr; sr.seed(101 + s.sky * 17);
        for (int i = 0; i < 18; ++i) {
            int sx = int(sr.next_u64() % 62) + 1;
            int sy = int(sr.next_u64() % 28) + 1;
            blend_px(tmp.data(), sx, sy, 0.95f, 0.95f, 1.0f, 0.7f);
        }
    }

    float cx = (s.pos == 0) ? 13.0f : (s.pos == 1 ? 32.0f : 51.0f);
    float cy = 14.0f;
    for (int y = 0; y < 38; ++y) {
        for (int x = 0; x < 64; ++x) {
            float dx = float(x) - cx, dy = float(y) - cy;
            float dist = std::sqrt(dx * dx + dy * dy);
            if (s.cel == 0) {
                float halo = clamp01(1.0f - dist / 16.0f);
                blend_px(tmp.data(), x, y, 1.0f, 0.85f, 0.25f, halo * halo * 0.45f);
                float core = clamp01((7.5f - dist) * 0.9f);
                blend_px(tmp.data(), x, y, 1.0f, 0.96f, 0.28f, core);
            } else if (s.cel == 1) {
                float halo = clamp01(1.0f - dist / 13.0f);
                blend_px(tmp.data(), x, y, 0.85f, 0.92f, 1.0f, halo * halo * 0.35f);
                float core = clamp01((6.5f - dist) * 1.1f);
                blend_px(tmp.data(), x, y, 0.96f, 0.98f, 1.0f, core);
            } else {
                float adx = std::abs(dx), ady = std::abs(dy);
                float star_d = std::min(adx * 0.35f + ady, adx + ady * 0.35f);
                float halo = clamp01(1.0f - dist / 14.0f);
                blend_px(tmp.data(), x, y, 1.0f, 0.92f, 0.35f, halo * halo * 0.35f);
                float core = clamp01((4.2f - star_d) * 0.9f);
                if (dist < 9.5f) blend_px(tmp.data(), x, y, 1.0f, 0.92f, 0.15f, core);
            }
        }
    }

    for (int x = 0; x < 64; ++x) {
        float fx = float(x) / 64.0f;
        int hy = 35;
        if (s.ter == 0) {
            hy = 35;
            for (int y = hy; y < 64; ++y) {
                float t = float(y - hy) / 29.0f;
                float r = 0.04f * (1-t) + 0.02f * t;
                float g = 0.24f * (1-t) + 0.09f * t;
                float b = 0.48f * (1-t) + 0.28f * t;
                float refl = std::exp(-std::abs(float(x) - cx) * 0.18f) * (1.0f - t * 0.5f) * 0.38f;
                if (y % 4 == 0) refl += 0.08f;
                blend_px(tmp.data(), x, y, clamp01(r + refl), clamp01(g + refl * 0.9f), clamp01(b + refl * 0.5f), 1.0f);
            }
        } else if (s.ter == 1) {
            hy = int(34.0f + 4.5f * std::sin(fx * 6.283f + 0.6f));
            for (int y = hy; y < 64; ++y) {
                float t = float(y - hy) / 30.0f;
                blend_px(tmp.data(), x, y, 0.12f * (1-t) + 0.06f, 0.58f * (1-t) + 0.28f * t, 0.18f * (1-t) + 0.09f * t, 1.0f);
            }
        } else if (s.ter == 2) {
            float p1 = 16.0f - std::abs(float(x) - 18.0f) * 0.85f;
            float p2 = 20.0f - std::abs(float(x) - 44.0f) * 0.80f;
            float h_m = std::max(0.0f, std::max(p1, p2));
            hy = int(38.0f - h_m);
            for (int y = hy; y < 64; ++y) {
                bool snow = (y < hy + 6) && (h_m > 6.0f);
                if (snow) blend_px(tmp.data(), x, y, 0.94f, 0.96f, 0.99f, 1.0f);
                else {
                    float t = float(y - hy) / 35.0f;
                    blend_px(tmp.data(), x, y, 0.30f - 0.10f * t, 0.33f - 0.10f * t, 0.42f - 0.08f * t, 1.0f);
                }
            }
        } else {
            hy = int(35.0f + 3.5f * std::sin(fx * 5.0f - 0.4f));
            for (int y = hy; y < 64; ++y) {
                float t = float(y - hy) / 29.0f;
                blend_px(tmp.data(), x, y, 0.92f - 0.18f * t, 0.68f - 0.20f * t, 0.28f - 0.12f * t, 1.0f);
            }
        }
    }

    int ox = (s.pos == 0) ? 46 : (s.pos == 2 ? 18 : 32);
    int base_y = 56;
    if (s.obj == 0) {
        for (int y = base_y - 7; y <= base_y; ++y)
            for (int x = ox - 2; x <= ox + 2; ++x) blend_px(tmp.data(), x, y, 0.36f, 0.20f, 0.09f);
        for (int tier = 0; tier < 3; ++tier) {
            int ty = base_y - 6 - tier * 7;
            int half_w = 10 - tier * 2;
            for (int dy = 0; dy < 10; ++dy) {
                int hw = half_w * (10 - dy) / 10;
                for (int x = ox - hw; x <= ox + hw; ++x)
                    blend_px(tmp.data(), x, ty - dy, 0.06f, 0.36f + tier * 0.06f, 0.10f);
            }
        }
    } else if (s.obj == 1) {
        for (int y = base_y - 13; y <= base_y; ++y)
            for (int x = ox - 9; x <= ox + 9; ++x) blend_px(tmp.data(), x, y, 0.85f, 0.14f, 0.14f);
        for (int dy = 0; dy < 9; ++dy) {
            int hw = 11 - dy;
            for (int x = ox - hw; x <= ox + hw; ++x) blend_px(tmp.data(), x, base_y - 13 - dy, 0.28f, 0.15f, 0.12f);
        }
        for (int y = base_y - 9; y <= base_y - 4; ++y)
            for (int x = ox - 3; x <= ox + 3; ++x) blend_px(tmp.data(), x, y, 1.0f, 0.90f, 0.32f);
    } else if (s.obj == 2) {
        for (int dy = 0; dy < 6; ++dy) {
            int hw = 11 - dy;
            for (int x = ox - hw; x <= ox + hw; ++x) blend_px(tmp.data(), x, base_y - 5 + dy, 0.42f, 0.24f, 0.12f);
        }
        for (int dy = 0; dy < 17; ++dy) {
            int w = (17 - dy) * 10 / 17;
            for (int x = ox; x <= ox + w; ++x) blend_px(tmp.data(), x, base_y - 6 - dy, 0.97f, 0.97f, 0.98f);
        }
        for (int y = base_y - 23; y <= base_y - 5; ++y) blend_px(tmp.data(), ox - 1, y, 0.22f, 0.18f, 0.16f);
    } else {
        for (int y = base_y - 22; y <= base_y; ++y) {
            int hw = 3 + (y - (base_y - 22)) / 7;
            bool stripe = ((y - (base_y - 22)) / 5) % 2 == 0;
            for (int x = ox - hw; x <= ox + hw; ++x)
                blend_px(tmp.data(), x, y, stripe ? 0.92f : 0.96f, stripe ? 0.16f : 0.96f, stripe ? 0.16f : 0.96f);
        }
        for (int y = base_y - 27; y <= base_y - 22; ++y)
            for (int x = ox - 4; x <= ox + 4; ++x) blend_px(tmp.data(), x, y, 1.0f, 0.94f, 0.30f);
        for (int x = ox - 5; x <= ox + 5; ++x) blend_px(tmp.data(), x, base_y - 28, 0.18f, 0.18f, 0.22f);
    }

    for (size_t i = 0; i < s.rgb.size(); ++i) s.rgb[i] = tmp[i] * 2.0f - 1.0f;
}

static float psnr_f32(const float* a, const float* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = double(a[i]) - double(b[i]);
        mse += d * d;
    }
    mse /= double(n);
    return float(10.0 * std::log10(4.0 / (mse + 1e-12)));
}

static float edge_l1_f32(const float* gt, const float* pred, uint32_t W = 64, uint32_t H = 64) {
    double sum = 0.0;
    size_t cnt = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x + 1 < W; ++x) {
            size_t p0 = (size_t(y) * W + x) * 3, p1 = p0 + 3;
            for (int c = 0; c < 3; ++c) {
                sum += std::abs((pred[p1 + c] - pred[p0 + c]) - (gt[p1 + c] - gt[p0 + c]));
                ++cnt;
            }
        }
    }
    for (uint32_t y = 0; y + 1 < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t p0 = (size_t(y) * W + x) * 3, p1 = p0 + size_t(W) * 3;
            for (int c = 0; c < 3; ++c) {
                sum += std::abs((pred[p1 + c] - pred[p0 + c]) - (gt[p1 + c] - gt[p0 + c]));
                ++cnt;
            }
        }
    }
    return float(sum / double(cnt));
}

static bool is_holdout_combo(int sky, int cel, int pos, int ter, int obj) {
    const int test6[6][5] = {
        {1, 0, 0, 0, 2},
        {2, 1, 2, 1, 0},
        {0, 2, 1, 2, 1},
        {3, 0, 1, 3, 3},
        {4, 1, 0, 0, 3},
        {0, 0, 2, 1, 1},
    };
    for (int i = 0; i < 6; ++i) {
        if (sky == test6[i][0] && cel == test6[i][1] && pos == test6[i][2] && ter == test6[i][3] && obj == test6[i][4])
            return true;
    }
    return ((sky * 7 + cel * 11 + pos * 13 + ter * 17 + obj * 19) % 7) == 0;
}

static void save_rgba_file(const char* path, const float* rgb_m1_1, uint32_t W, uint32_t H) {
    std::vector<uint8_t> rgba(size_t(W) * H * 4);
    for (size_t i = 0; i < size_t(W) * H; ++i) {
        rgba[i * 4 + 0] = uint8_t(math::clampi(math::round_to_int(clamp01(rgb_m1_1[i * 3 + 0] * 0.5f + 0.5f) * 255.0f), 0, 255));
        rgba[i * 4 + 1] = uint8_t(math::clampi(math::round_to_int(clamp01(rgb_m1_1[i * 3 + 1] * 0.5f + 0.5f) * 255.0f), 0, 255));
        rgba[i * 4 + 2] = uint8_t(math::clampi(math::round_to_int(clamp01(rgb_m1_1[i * 3 + 2] * 0.5f + 0.5f) * 255.0f), 0, 255));
        rgba[i * 4 + 3] = 255;
    }
    FILE* f = std::fopen(path, "wb");
    if (f) { std::fwrite(rgba.data(), 1, rgba.size(), f); std::fclose(f); }
}

static void check_prompt_fidelity(const char* label, const std::vector<const SceneSpec*>& tests, const std::vector<std::vector<float>>& gens) {
    int sky_ok = 0, ter_ok = 0, cel_ok = 0;
    float avg_psnr = 0.0f, avg_edge = 0.0f;
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto& gt = tests[i]->rgb;
        const auto& ge = gens[i];
        avg_psnr += psnr_f32(gt.data(), ge.data(), gt.size());
        avg_edge += edge_l1_f32(gt.data(), ge.data(), 64, 64);

        auto mean_err = [&](int y0, int y1) {
            double r0=0,g0=0,b0=0,r1=0,g1=0,b1=0; int cnt=0;
            for (int y=y0; y<y1; ++y) for (int x=0; x<64; ++x) {
                int idx=(y*64+x)*3;
                r0+=gt[idx]; g0+=gt[idx+1]; b0+=gt[idx+2];
                r1+=ge[idx]; g1+=ge[idx+1]; b1+=ge[idx+2];
                cnt++;
            }
            double dr=(r0-r1)/cnt, dg=(g0-g1)/cnt, db=(b0-b1)/cnt;
            return std::sqrt(dr*dr+dg*dg+db*db);
        };
        if (mean_err(0, 24) < 0.35) sky_ok++;
        if (mean_err(40, 62) < 0.35) ter_ok++;

        float lum[3] = {0, 0, 0}; int cnt[3] = {0, 0, 0};
        for (int y = 4; y < 25; ++y) {
            for (int x = 0; x < 64; ++x) {
                int q = (x < 22) ? 0 : (x < 42 ? 1 : 2);
                int idx = (y * 64 + x) * 3;
                lum[q] += (ge[idx] + ge[idx+1] + ge[idx+2]) * 0.333f;
                cnt[q]++;
            }
        }
        int best_q = 0;
        for (int q = 1; q < 3; ++q) if (lum[q]/cnt[q] > lum[best_q]/cnt[best_q]) best_q = q;
        if (best_q == tests[i]->pos) cel_ok++;
    }
    avg_psnr /= float(tests.size());
    avg_edge /= float(tests.size());
    std::printf("[%s] avg_PSNR=%.2f dB | edge_L1=%.4f | sky=%d/6 | terrain=%d/6 | cel_pos=%d/6\n",
                label, avg_psnr, avg_edge, sky_ok, ter_ok, cel_ok);
}

static void sync_opt_weights(const train::AdamW& src, train::AdamW& dst) {
    for (size_t i = 0; i < src.params.size(); ++i) {
        dst.params[i]->w = src.params[i]->w;
        dst.params[i]->zero_grad();
    }
}

static void accum_opt_grads(train::AdamW& dst, const train::AdamW& src) {
    for (size_t i = 0; i < dst.params.size(); ++i) {
        auto& dg = dst.params[i]->g;
        const auto& sg = src.params[i]->g;
        for (size_t k = 0; k < dg.size(); ++k) dg[k] += sg[k];
    }
}

static void eval_checkpoint(const char* tag, const char* path, const std::vector<const SceneSpec*>& test6_ptrs,
                            Arena& arena, ThreadPool& pool, uint32_t steps) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "Missing %s\n", path); std::exit(1); }
    std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz); std::fread(buf.data(), 1, sz, f); std::fclose(f);
    Pipeline pipe;
    if (!pipe.load_from_memory(buf.data(), buf.size())) {
        std::fprintf(stderr, "Failed to load %s\n", path); std::exit(1);
    }
    std::vector<std::vector<float>> gens(test6_ptrs.size(), std::vector<float>(64 * 64 * 3));
    for (size_t i = 0; i < test6_ptrs.size(); ++i) {
        pipe.generate_f32(test6_ptrs[i]->prompt.c_str(), steps, 1.0f, 42 + i, gens[i].data(), arena, &pool, true);
    }
    std::printf("  %7.1f KB | ", sz / 1024.0);
    check_prompt_fidelity(tag, test6_ptrs, gens);
}

int main(int argc, char** argv) {
    bool run_nosvd_ablation = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ablate-nosvd") == 0) run_nosvd_ablation = true;
    }

    double t_start = now_us();
    constexpr uint32_t NT = 4;
    ThreadPool pool; pool.init(NT);
    std::vector<uint8_t> arena_buf(32u << 20);
    Arena arena; arena.init(arena_buf.data(), arena_buf.size());

    ModelConfig cfg = make_config_scene_micro(PrecisionTier::FP32_SIMD);

    // Build all 720 compositional scenes
    std::vector<SceneSpec> all_scenes;
    std::vector<const uint32_t*> all_tok_ptrs;
    std::vector<uint32_t> train_idx, val_idx;
    for (int sk = 0; sk < 5; ++sk)
      for (int ce = 0; ce < 3; ++ce)
        for (int po = 0; po < 3; ++po)
          for (int te = 0; te < 4; ++te)
            for (int ob = 0; ob < 4; ++ob) {
                SceneSpec sc;
                sc.sky = sk; sc.cel = ce; sc.pos = po; sc.ter = te; sc.obj = ob;
                sc.prompt = std::string(kSkies[sk]) + " " + kCelest[ce] + " " + kPos[po] + " " + kTerrains[te] + " " + kObjects[ob];
                uint32_t len = 0;
                Tokenizer::encode(sc.prompt.c_str(), cfg.vocab_size, cfg.text_max_len, sc.tok_ids, &len, true);
                render_scene(sc);
                uint32_t idx = uint32_t(all_scenes.size());
                all_scenes.push_back(std::move(sc));
                if (is_holdout_combo(sk, ce, po, te, ob)) val_idx.push_back(idx);
                else train_idx.push_back(idx);
            }
    all_tok_ptrs.reserve(all_scenes.size());
    for (const auto& s : all_scenes) all_tok_ptrs.push_back(s.tok_ids);

    const int test6[6][5] = {
        {1, 0, 0, 0, 2}, {2, 1, 2, 1, 0}, {0, 2, 1, 2, 1},
        {3, 0, 1, 3, 3}, {4, 1, 0, 0, 3}, {0, 0, 2, 1, 1},
    };
    std::vector<const SceneSpec*> test6_ptrs;
    for (int i = 0; i < 6; ++i) {
        for (uint32_t idx : val_idx) {
            const auto& s = all_scenes[idx];
            if (s.sky == test6[i][0] && s.cel == test6[i][1] && s.pos == test6[i][2] && s.ter == test6[i][3] && s.obj == test6[i][4]) {
                test6_ptrs.push_back(&s);
                char path[128]; std::snprintf(path, sizeof(path), "build/gt_scene_%d.rgba", i);
                save_rgba_file(path, s.rgb.data(), 64, 64);
                break;
            }
        }
    }
    std::printf("=== bt2i-scene-micro v2.1 (Wave 2.1) Pure C++20 Training (4T, f8c24, ConvNeXt dec {112,80,56,32}, SubLN, MeanFlow+EMA, SVDQuant r=8) ===\n");
    std::printf("Dataset: train=%zu, val=%zu, explicit_unseen=%zu, ablate_nosvd=%d\n",
                train_idx.size(), val_idx.size(), test6_ptrs.size(), int(run_nosvd_ablation));
    std::fflush(stdout);

    // =========================================================================
    // STAGE A: Autoencoder v2.1 (f8c24 + dec_blocks_per_stage=2 + Charbonnier edge loss)
    // =========================================================================
    math::Rng rng; rng.seed(2026);
    train::TrainableAutoencoder ae; ae.init(cfg, rng);
    train::AdamW opt_ae; ae.reg(opt_ae);
    train::TrainableAutoencoder ae_w[NT];
    train::AdamW opt_ae_w[NT];
    train::TrainableAutoencoder::Cache ae_caches[NT];
    for (uint32_t t = 0; t < NT; ++t) {
        math::Rng wr; wr.seed(100 + t);
        ae_w[t].init(cfg, wr);
        ae_w[t].reg(opt_ae_w[t]);
    }

    std::printf("\n[Stage A] Training Autoencoder v2.1 (8x8x24 <-> 64x64x3, 4 threads, 1400 steps)...\n");
    std::fflush(stdout);
    const uint32_t ae_steps = 1400;
    const uint32_t ae_bs = 12;
    std::vector<uint32_t> batch_idx(16);
    for (uint32_t step = 1; step <= ae_steps; ++step) {
        opt_ae.zero_grad();
        for (uint32_t t = 0; t < NT; ++t) sync_opt_weights(opt_ae, opt_ae_w[t]);
        for (uint32_t b = 0; b < ae_bs; ++b) batch_idx[b] = train_idx[rng.next_u64() % train_idx.size()];
        float t_losses[NT] = {};
        pool.for_each(ae_bs, 1, [&](uint32_t tid, uint32_t bb, uint32_t be) {
            for (uint32_t b = bb; b < be; ++b) {
                t_losses[tid] += ae_w[tid].step_loss_bwd(all_scenes[batch_idx[b]].rgb.data(), 1.0f / float(ae_bs), ae_caches[tid]);
            }
        });
        float loss_sum = 0.0f;
        for (uint32_t t = 0; t < NT; ++t) { accum_opt_grads(opt_ae, opt_ae_w[t]); loss_sum += t_losses[t]; }

        float prog = float(step) / float(ae_steps);
        float lr = 3.5e-3f * (0.043f + 0.957f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        opt_ae.step(lr, 1e-4f, 1.0f);

        if (step % 200 == 0 || step == 1) {
            float vpsnr = 0.0f;
            std::vector<float> ztmp(cfg.latent_h * cfg.latent_w * cfg.latent_c), rtmp(64 * 64 * 3);
            for (int k = 0; k < 20; ++k) {
                uint32_t idx = val_idx[k % val_idx.size()];
                ae.encode(all_scenes[idx].rgb.data(), ztmp.data(), ae_caches[0]);
                ae.decode(ztmp.data(), rtmp.data(), ae_caches[0]);
                vpsnr += psnr_f32(all_scenes[idx].rgb.data(), rtmp.data(), rtmp.size());
            }
            vpsnr /= 20.0f;
            std::printf("  AE step %4u/%u | mse=%.5f | val_PSNR=%.2f dB | %.1fs\n",
                        step, ae_steps, loss_sum / ae_bs, vpsnr, (now_us() - t_start) / 1e6);
            std::fflush(stdout);
        }
    }

    // Evaluate AE Oracle ceiling on the 6 unseen prompts
    {
        std::vector<std::vector<float>> recs(test6_ptrs.size(), std::vector<float>(64 * 64 * 3));
        std::vector<float> ztmp(cfg.latent_h * cfg.latent_w * cfg.latent_c);
        for (size_t i = 0; i < test6_ptrs.size(); ++i) {
            ae.encode(test6_ptrs[i]->rgb.data(), ztmp.data(), ae_caches[0]);
            ae.decode(ztmp.data(), recs[i].data(), ae_caches[0]);
        }
        std::printf("  [AE Oracle Ceiling] ");
        check_prompt_fidelity("AE-v2.1 Oracle", test6_ptrs, recs);
        std::fflush(stdout);
    }

    // Compute latent mean/std & fold into enc_head + dec_stem
    const uint32_t lc = cfg.latent_c, N = cfg.latent_h * cfg.latent_w;
    std::vector<std::vector<float>> all_z(all_scenes.size(), std::vector<float>(N * lc));
    std::vector<double> z_sum(lc, 0.0), z_sq(lc, 0.0);
    for (size_t i = 0; i < all_scenes.size(); ++i) {
        ae.encode(all_scenes[i].rgb.data(), all_z[i].data(), ae_caches[0]);
        if (!is_holdout_combo(all_scenes[i].sky, all_scenes[i].cel, all_scenes[i].pos, all_scenes[i].ter, all_scenes[i].obj)) {
            for (uint32_t m = 0; m < N; ++m)
                for (uint32_t c = 0; c < lc; ++c) {
                    double v = all_z[i][m * lc + c];
                    z_sum[c] += v; z_sq[c] += v * v;
                }
        }
    }
    std::vector<float> z_mean(lc), z_std(lc);
    double cnt = double(train_idx.size()) * double(N);
    for (uint32_t c = 0; c < lc; ++c) {
        double mu = z_sum[c] / cnt;
        double var = std::max(1e-4, z_sq[c] / cnt - mu * mu);
        z_mean[c] = float(mu); z_std[c] = float(std::sqrt(var));
    }
    ae.fold_latent_norm(z_mean, z_std);
    for (auto& z : all_z)
        for (uint32_t m = 0; m < N; ++m)
            for (uint32_t c = 0; c < lc; ++c) z[m * lc + c] = (z[m * lc + c] - z_mean[c]) / z_std[c];

    // =========================================================================
    // STAGE B: SubLN + MeanFlow Clean Distillation + EMA (4 threads)
    // =========================================================================
    std::printf("\n[Stage B] Training MiniTextEncoder + 4-block LatentDiT (SubLN + MeanFlow + EMA 0.992, 4 threads, 1100 steps)...\n");
    std::fflush(stdout);
    train::TrainFlowModel fm; fm.init(cfg, rng);
    train::AdamW opt_fm; fm.reg(opt_fm);
    train::TrainFlowModel fm_w[NT];
    train::AdamW opt_fm_w[NT];
    for (uint32_t t = 0; t < NT; ++t) {
        math::Rng wr; wr.seed(200 + t);
        fm_w[t].init(cfg, wr);
        fm_w[t].reg(opt_fm_w[t]);
    }

    const uint32_t fm_steps = 1100;
    const uint32_t fm_bs = 16;
    struct SampleJob {
        uint32_t idx;
        int kind; // 0: cont(dt=0), 1: t=1 dt=0.5, 2: t=1 dt=1 direct, 3: t=1 dt=1 semigroup, 4: 2-step stage2
        float t_val;
        std::vector<float> eps;
    };
    std::vector<SampleJob> jobs(fm_bs);
    for (auto& j : jobs) j.eps.resize(N * lc);

    std::vector<std::vector<float>> ema_b(opt_fm.params.size());
    bool ema_b_init = false;

    for (uint32_t step = 1; step <= fm_steps; ++step) {
        opt_fm.zero_grad();
        for (uint32_t t = 0; t < NT; ++t) sync_opt_weights(opt_fm, opt_fm_w[t]);
        bool mf_phase = (step > 450);
        for (uint32_t b = 0; b < fm_bs; ++b) {
            jobs[b].idx = train_idx[rng.next_u64() % train_idx.size()];
            rng.fill_normal(jobs[b].eps.data(), N * lc, 1.0f);
            if (!mf_phase) {
                uint32_t r4 = b & 3u;
                if (r4 < 2u) { jobs[b].kind = 0; jobs[b].t_val = rng.next_f32(); }
                else if (r4 == 2u) { jobs[b].kind = 1; jobs[b].t_val = 1.0f; }
                else { jobs[b].kind = 2; jobs[b].t_val = 1.0f; }
            } else {
                // Clean MeanFlow distillation: 37.5% 2-step S1, 37.5% 2-step S2, 25% 1-step semigroup+GT
                uint32_t r8 = b & 7u;
                if (r8 < 3u) jobs[b].kind = 1;
                else if (r8 < 6u) jobs[b].kind = 4;
                else jobs[b].kind = 3;
            }
        }
        float t_losses[NT] = {};
        pool.for_each(fm_bs, 1, [&](uint32_t tid, uint32_t bb, uint32_t be) {
            std::vector<float> zt(N * lc), v_tgt(N * lc), v1, v2;
            auto& wfm = fm_w[tid];
            for (uint32_t b = bb; b < be; ++b) {
                const auto& j = jobs[b];
                const auto& z0 = all_z[j.idx];
                const uint32_t* toks = all_scenes[j.idx].tok_ids;
                if (j.kind == 0) {
                    for (uint32_t i = 0; i < N * lc; ++i) {
                        zt[i] = (1.0f - j.t_val) * z0[i] + j.t_val * j.eps[i];
                        v_tgt[i] = z0[i] - j.eps[i];
                    }
                    t_losses[tid] += wfm.train_step_sample(toks, zt.data(), j.t_val, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 0.0f);
                } else if (j.kind == 1) {
                    for (uint32_t i = 0; i < N * lc; ++i) v_tgt[i] = z0[i] - j.eps[i];
                    t_losses[tid] += wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 0.5f);
                } else if (j.kind == 2) {
                    for (uint32_t i = 0; i < N * lc; ++i) v_tgt[i] = z0[i] - j.eps[i];
                    t_losses[tid] += wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 1.0f);
                } else if (j.kind == 3) {
                    wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, z0.data(), 0.0f, &v1, 0.5f);
                    for (uint32_t i = 0; i < N * lc; ++i) zt[i] = j.eps[i] + 0.5f * v1[i];
                    wfm.train_step_sample(toks, zt.data(), 0.5f, 1.0f, z0.data(), 0.0f, &v2, 0.5f);
                    for (uint32_t i = 0; i < N * lc; ++i) {
                        float u_semi = 0.5f * (v1[i] + v2[i]);
                        v_tgt[i] = 0.5f * u_semi + 0.5f * (z0[i] - j.eps[i]);
                    }
                    t_losses[tid] += wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 1.0f);
                } else {
                    wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, z0.data(), 0.0f, &v1, 0.5f);
                    for (uint32_t i = 0; i < N * lc; ++i) {
                        zt[i] = j.eps[i] + 0.5f * v1[i];
                        v_tgt[i] = (z0[i] - zt[i]) * 2.0f;
                    }
                    t_losses[tid] += wfm.train_step_sample(toks, zt.data(), 0.5f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 0.5f);
                }
            }
        });
        float loss_sum = 0.0f;
        for (uint32_t t = 0; t < NT; ++t) { accum_opt_grads(opt_fm, opt_fm_w[t]); loss_sum += t_losses[t]; }

        float prog = float(step) / float(fm_steps);
        float lr = 2.5e-3f * (0.06f + 0.94f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        opt_fm.step(lr, 1e-3f, 1.0f);

        if (step == 450) {
            for (size_t i = 0; i < opt_fm.params.size(); ++i) ema_b[i] = opt_fm.params[i]->w;
            ema_b_init = true;
        } else if (ema_b_init) {
            for (size_t i = 0; i < opt_fm.params.size(); ++i) {
                auto& ew = ema_b[i];
                const auto& w = opt_fm.params[i]->w;
                for (size_t k = 0; k < ew.size(); ++k) ew[k] = 0.992f * ew[k] + 0.008f * w[k];
            }
        }

        if (step % 220 == 0 || step == 1 || step == fm_steps) {
            std::printf("  Flow step %4u/%u [%s] | loss=%.5f | %.1fs\n",
                        step, fm_steps, mf_phase ? "meanflow-clean" : "flow+init",
                        loss_sum / fm_bs, (now_us() - t_start) / 1e6);
            std::fflush(stdout);
        }
    }

    // Apply Stage-B EMA weights before export & QAT initialization
    if (ema_b_init) {
        for (size_t i = 0; i < opt_fm.params.size(); ++i) opt_fm.params[i]->w = ema_b[i];
        std::printf("  Applied Stage-B EMA weights (decay=0.992).\n");
        std::fflush(stdout);
    }

    const char* p_fp32 = "/home/antigravity/browser-t2i-cpp/web/models/scene_micro_fp32.bt2i";
    const char* p_w8   = "/home/antigravity/browser-t2i-cpp/web/models/scene_micro_w8a7.bt2i";
    const char* p_nosvd = "/home/antigravity/browser-t2i-cpp/build/scene_micro_ternary_nosvd.bt2i";
    const char* p_tern = "/home/antigravity/browser-t2i-cpp/web/models/scene_micro_ternary.bt2i";
    train::export_trained_bt2i(p_fp32, ae, fm, PrecisionTier::FP32_SIMD, false);
    train::export_trained_bt2i(p_w8,   ae, fm, PrecisionTier::W8A7_DOT, true);

    // Verify exact Trainer vs Runtime equivalence on exported FP32 checkpoint!
    {
        FILE* f = std::fopen(p_fp32, "rb");
        std::fseek(f, 0, SEEK_END); size_t sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> buf(sz); std::fread(buf.data(), 1, sz, f); std::fclose(f);
        Pipeline pipe;
        if (!pipe.load_from_memory(buf.data(), buf.size())) {
            std::fprintf(stderr, "Failed to load exported FP32 model for parity check\n"); return 1;
        }
        std::vector<float> tr_rgb(64 * 64 * 3), rt_rgb(64 * 64 * 3);
        ae.decode(all_z[0].data(), tr_rgb.data(), ae_caches[0]);
        pipe.decoder.decode_f32(all_z[0].data(), rt_rgb.data(), PrecisionTier::FP32_SIMD, arena, false);
        float max_dec_diff = 0.0f;
        for (size_t i = 0; i < tr_rgb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::abs(tr_rgb[i] - rt_rgb[i]));

        std::vector<float> eps0(N * lc), v_tr, dummy(N * lc, 0.0f);
        math::Rng er; er.seed(42); er.fill_normal(eps0.data(), N * lc, 1.0f);
        fm.train_step_sample(test6_ptrs[0]->tok_ids, eps0.data(), 1.0f, 1.0f, dummy.data(), 0.0f, &v_tr, 1.0f);
        std::vector<float> txt_emb(cfg.text_max_len * cfg.text_d_model), txt_pool(cfg.text_d_model), v_rt(N * lc);
        pipe.text_enc.forward(test6_ptrs[0]->tok_ids, cfg.text_max_len, txt_emb.data(), txt_pool.data(), PrecisionTier::FP32_SIMD, arena, &pool);
        pipe.dit.forward_velocity(eps0.data(), 1.0f, 1.0f, txt_emb.data(), txt_pool.data(), cfg.text_max_len,
                                  v_rt.data(), PrecisionTier::FP32_SIMD, arena, &pool, nullptr, nullptr, false, 1.0f);
        float max_dit_diff = 0.0f;
        for (size_t i = 0; i < v_tr.size(); ++i) max_dit_diff = std::max(max_dit_diff, std::abs(v_tr[i] - v_rt[i]));
        std::printf("  [Parity Check] Trainer vs Runtime max_err: TinyDecoder=%.2e | DiT_1step=%.2e\n", max_dec_diff, max_dit_diff);
        std::fflush(stdout);
        if (max_dec_diff > 1e-4f || max_dit_diff > 1e-4f) {
            std::fprintf(stderr, "ERROR: Trainer vs Runtime mismatch!\n"); return 1;
        }
    }

    // Snapshot post-Stage-B EMA weights for optional C1 vs C2 A/B ablation
    std::vector<std::vector<float>> post_b_weights(opt_fm.params.size());
    for (size_t i = 0; i < opt_fm.params.size(); ++i) post_b_weights[i] = opt_fm.params[i]->w;

    auto run_qat_loop = [&](train::TrainFlowModel& qfm, train::AdamW& qopt,
                            train::TrainFlowModel qws[NT], train::AdamW qopts[NT],
                            uint32_t qat_steps, const char* label, bool use_ema) {
        std::vector<std::vector<float>> ema_c(qopt.params.size());
        bool ema_c_init = false;
        for (uint32_t step = 1; step <= qat_steps; ++step) {
            qopt.zero_grad();
            for (uint32_t t = 0; t < NT; ++t) sync_opt_weights(qopt, qopts[t]);
            for (uint32_t b = 0; b < fm_bs; ++b) {
                jobs[b].idx = train_idx[rng.next_u64() % train_idx.size()];
                rng.fill_normal(jobs[b].eps.data(), N * lc, 1.0f);
                uint32_t r8 = b & 7u;
                jobs[b].kind = (r8 < 3u) ? 1 : ((r8 < 6u) ? 4 : 3);
            }
            float t_losses[NT] = {};
            pool.for_each(fm_bs, 1, [&](uint32_t tid, uint32_t bb, uint32_t be) {
                std::vector<float> zt(N * lc), v_tgt(N * lc), v1, v2;
                auto& wfm = qws[tid];
                for (uint32_t b = bb; b < be; ++b) {
                    const auto& j = jobs[b];
                    const auto& z0 = all_z[j.idx];
                    const uint32_t* toks = all_scenes[j.idx].tok_ids;
                    if (j.kind == 1) {
                        for (uint32_t i = 0; i < N * lc; ++i) v_tgt[i] = z0[i] - j.eps[i];
                        t_losses[tid] += wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 0.5f);
                    } else if (j.kind == 3) {
                        wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, z0.data(), 0.0f, &v1, 0.5f);
                        for (uint32_t i = 0; i < N * lc; ++i) zt[i] = j.eps[i] + 0.5f * v1[i];
                        wfm.train_step_sample(toks, zt.data(), 0.5f, 1.0f, z0.data(), 0.0f, &v2, 0.5f);
                        for (uint32_t i = 0; i < N * lc; ++i) v_tgt[i] = 0.25f * (v1[i] + v2[i]) + 0.5f * (z0[i] - j.eps[i]);
                        t_losses[tid] += wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 1.0f);
                    } else {
                        wfm.train_step_sample(toks, j.eps.data(), 1.0f, 1.0f, z0.data(), 0.0f, &v1, 0.5f);
                        for (uint32_t i = 0; i < N * lc; ++i) { zt[i] = j.eps[i] + 0.5f * v1[i]; v_tgt[i] = (z0[i] - zt[i]) * 2.0f; }
                        t_losses[tid] += wfm.train_step_sample(toks, zt.data(), 0.5f, 1.0f, v_tgt.data(), 1.0f / float(fm_bs), nullptr, 0.5f);
                    }
                }
            });
            float loss_sum = 0.0f;
            for (uint32_t t = 0; t < NT; ++t) { accum_opt_grads(qopt, qopts[t]); loss_sum += t_losses[t]; }
            float prog = float(step) / float(qat_steps);
            float lr = 1.2e-3f * (0.08f + 0.92f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
            qopt.step(lr, 1e-4f, 1.0f);

            if (use_ema) {
                if (step == 120) {
                    for (size_t i = 0; i < qopt.params.size(); ++i) ema_c[i] = qopt.params[i]->w;
                    ema_c_init = true;
                } else if (ema_c_init) {
                    for (size_t i = 0; i < qopt.params.size(); ++i) {
                        auto& ew = ema_c[i];
                        const auto& w = qopt.params[i]->w;
                        for (size_t k = 0; k < ew.size(); ++k) ew[k] = 0.99f * ew[k] + 0.01f * w[k];
                    }
                }
            }
            if (step % 120 == 0 || step == qat_steps) {
                std::printf("  %s step %3u/%u | loss=%.5f | %.1fs\n", label, step, qat_steps, loss_sum / fm_bs, (now_us() - t_start) / 1e6);
                std::fflush(stdout);
            }
        }
        if (use_ema && ema_c_init) {
            for (size_t i = 0; i < qopt.params.size(); ++i) qopt.params[i]->w = ema_c[i];
            std::printf("  Applied %s EMA weights (decay=0.99).\n", label);
            std::fflush(stdout);
        }
    };

    // ---- STAGE C1 (Optional via --ablate-nosvd): Bare Ternary STE QAT Baseline ----
    if (run_nosvd_ablation) {
        std::printf("\n[Stage C1] Ablation baseline: Bare 1.58-bit Ternary STE QAT (no SVDQuant)...\n");
        std::fflush(stdout);
        train::TrainFlowModel fm_no = fm;
        fm_no.set_ternary_ste(true);
        train::AdamW opt_no; fm_no.reg(opt_no);
        for (size_t i = 0; i < opt_no.params.size(); ++i) opt_no.params[i]->w = post_b_weights[i];
        train::TrainFlowModel no_w[NT];
        train::AdamW opt_no_w[NT];
        for (uint32_t t = 0; t < NT; ++t) { no_w[t] = fm_no; no_w[t].reg(opt_no_w[t]); }
        run_qat_loop(fm_no, opt_no, no_w, opt_no_w, 300, "QAT-NoSVD", false);
        train::export_trained_bt2i(p_nosvd, ae, fm_no, PrecisionTier::TERNARY_LUT, true, nullptr, 0u);
    }

    // ---- STAGE C2: Joint Ternary STE + SVDQuant Rank-8 + EMA + 2-Bucket Timestep Clip ----
    std::printf("\n[Stage C2] Wave 2.1 Full: Joint Ternary STE + SVDQuant Rank-8 + EMA 0.99 + Timestep Clip...\n");
    std::fflush(stdout);
    for (size_t i = 0; i < opt_fm.params.size(); ++i) opt_fm.params[i]->w = post_b_weights[i];
    fm.enable_svdquant(8u);
    train::AdamW opt_qat; fm.reg(opt_qat);
    train::TrainFlowModel qat_w[NT];
    train::AdamW opt_qat_w[NT];
    for (uint32_t t = 0; t < NT; ++t) {
        qat_w[t] = fm;
        qat_w[t].reg(opt_qat_w[t]);
    }
    run_qat_loop(fm, opt_qat, qat_w, opt_qat_w, 360, "QAT-SVD8", true);

    std::printf("  Calibrating 2-bucket timestep activation clips (t>0.5 vs t<=0.5)...\n");
    std::fflush(stdout);
    std::vector<float> act_clips = train::calibrate_act_clips(fm, all_z, train_idx, all_tok_ptrs, 48u);
    uint32_t clipped_slots = 0;
    for (float c : act_clips) if (c > 0.0f) ++clipped_slots;
    std::printf("  Calibrated %u/%zu (layer, op, bucket) clip thresholds.\n", clipped_slots, act_clips.size());
    train::export_trained_bt2i(p_tern, ae, fm, PrecisionTier::TERNARY_LUT, true, &act_clips, 8u);

    // ---- EVAL ALL CHECKPOINTS (1-Step & 2-Step MeanFlow) ----
    std::printf("\n[Eval] Verifying exported Wave-2.1 .bt2i checkpoints through exact bt2i::Pipeline (6 unseen prompts)...\n");
    eval_checkpoint("FP32 2-step",           p_fp32,  test6_ptrs, arena, pool, 2);
    eval_checkpoint("FP32 1-step",           p_fp32,  test6_ptrs, arena, pool, 1);
    eval_checkpoint("W8A7+FWHT 2-step",      p_w8,    test6_ptrs, arena, pool, 2);
    eval_checkpoint("W8A7+FWHT 1-step",      p_w8,    test6_ptrs, arena, pool, 1);
    if (run_nosvd_ablation) {
        eval_checkpoint("Ternary NoSVD 2-step",  p_nosvd, test6_ptrs, arena, pool, 2);
    }
    eval_checkpoint("Ternary+SVD8 2-step",   p_tern,  test6_ptrs, arena, pool, 2);
    eval_checkpoint("Ternary+SVD8 1-step",   p_tern,  test6_ptrs, arena, pool, 1);

    std::printf("\nTotal pure C++20 Wave-2.1 training + eval time: %.1fs\n", (now_us() - t_start) / 1e6);
    std::fflush(stdout);
    return 0;
}
