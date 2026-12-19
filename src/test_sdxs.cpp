#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "bt2i/types.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/thread_pool.hpp"
#include "bt2i/sdxs.hpp"

using namespace bt2i;

static double now_us() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::micro>(clock::now() - t0).count();
}

static std::vector<uint8_t> read_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", path); std::exit(1); }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static void save_rgba(const char* path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return;
    std::fwrite(rgba, 1, static_cast<size_t>(w) * h * 4u, f);
    std::fclose(f);
}

int main(int argc, char** argv) {
    std::string dir = "build";
    std::string suf = "w8a7";
    bool tok_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fp32") == 0) suf = "f32";
        else if (std::strcmp(argv[i], "--tok-only") == 0) tok_only = true;
        else if (std::strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
    }

    std::string clip_p = dir + "/sdxs_clip_" + suf + ".bt2i";
    auto clip_buf = read_file(clip_p.c_str());

    SdxsPipeline pipe;
    if (!pipe.clip.load_from_memory(clip_buf.data(), clip_buf.size())) {
        std::fprintf(stderr, "CLIP load failed\n"); return 1;
    }

    // Test 1: Print CLIP BPE tokens for Python verifier comparison
    const char* prompts[3] = {
        "a close-up picture of an old man standing in the rain",
        "stars in sky bright dark ocean",
        "a red fox sitting in fresh white snow, photorealistic",
    };
    for (int i = 0; i < 3; ++i) {
        uint32_t ids[77];
        uint32_t n = pipe.clip.bpe.encode(prompts[i], ids);
        std::printf("TOK[%d] (%u): ", i, n);
        for (uint32_t j = 0; j < n; ++j) std::printf("%u%s", ids[j], j + 1 < n ? "," : "\n");
    }
    if (tok_only) return 0;

    auto unet_buf = read_file((dir + "/sdxs_unet_" + suf + ".bt2i").c_str());
    auto taesd_buf = read_file((dir + "/sdxs_taesd_f32.bt2i").c_str());
    if (!pipe.unet.load_from_memory(unet_buf.data(), unet_buf.size())) {
        std::fprintf(stderr, "UNet load failed\n"); return 1;
    }
    if (!pipe.taesd.load_from_memory(taesd_buf.data(), taesd_buf.size())) {
        std::fprintf(stderr, "TAESD load failed\n"); return 1;
    }
    std::printf("Loaded SDXS (%s): clip=%.2f MB, unet=%.2f MB, taesd=%.2f MB\n",
                suf.c_str(), clip_buf.size() / 1048576.0, unet_buf.size() / 1048576.0, taesd_buf.size() / 1048576.0);

    ThreadPool pool;
    pool.init(4);
    constexpr size_t kArenaBytes = 320u * 1024u * 1024u;
    std::vector<uint8_t> arena_mem(kArenaBytes + 64u);
    void* ab = reinterpret_cast<void*>(align_up(reinterpret_cast<size_t>(arena_mem.data()), 64));
    Arena arena; arena.init(ab, kArenaBytes);

    // Test 2: Strip-tiled vs full-frame TAESD parity check
    {
        std::vector<float> z_test(64u * 64u * 4u);
        math::Rng rng; rng.seed(12345);
        rng.fill_normal(z_test.data(), z_test.size(), 1.2f);
        std::vector<uint8_t> ref(512u * 512u * 4u), got(512u * 512u * 4u);
        arena.reset(); pipe.taesd.decode(z_test.data(), ref.data(), arena, &pool, false, nullptr);
        arena.reset(); arena.reset_peak(); pipe.taesd.decode(z_test.data(), got.data(), arena, &pool, true, nullptr);
        int max_diff = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            int d = std::abs(int(ref[i]) - int(got[i]));
            if (d > max_diff) max_diff = d;
        }
        std::printf("[TAESD Strip-Tile Parity] max_u8_diff=%d | peak_arena=%.2f MB\n",
                    max_diff, arena.peak / 1048576.0);
        if (max_diff > 1) { std::fprintf(stderr, "TAESD strip mismatch!\n"); return 1; }
    }

    // Test 3: Generate 3 real 512x512 scenes
    const char* outs[3] = {
        "build/sdxs_native_oldman.rgba",
        "build/sdxs_native_stars_ocean.rgba",
        "build/sdxs_native_fox.rgba",
    };
    const uint64_t seeds[3] = { 42, 42, 42 };
    std::vector<uint8_t> rgba(512u * 512u * 4u);
    for (int i = 0; i < 3; ++i) {
        StageProfile prof{};
        if (!pipe.generate(prompts[i], seeds[i], rgba.data(), arena, &pool, &prof, &now_us)) {
            std::fprintf(stderr, "generate failed for prompt %d\n", i); return 1;
        }
        save_rgba(outs[i], rgba.data(), 512u, 512u);
        std::printf("[GEN %d] %s | total=%.1f ms (CLIP=%.1f, UNet=%.1f, TAESD=%.1f) | %.2f GMACs | peak_arena=%.2f MB\n",
                    i, prompts[i],
                    prof.total_us / 1000.0,
                    prof.time_us[static_cast<size_t>(StageId::TextEncoder)] / 1000.0,
                    prof.time_us[static_cast<size_t>(StageId::DiT_FFN)] / 1000.0,
                    prof.time_us[static_cast<size_t>(StageId::Decoder_Strips)] / 1000.0,
                    prof.total_macs / 1e9,
                    prof.peak_arena_bytes / 1048576.0);
        std::fflush(stdout);
    }
    return 0;
}
