#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/arena.hpp"
#include "bt2i/thread_pool.hpp"
#include "bt2i/quant.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/pipeline.hpp"
#include "bt2i/sdxs.hpp"

#define BT2I_EXPORT __attribute__((visibility("default"), used))

extern "C" {
extern uint8_t __heap_base;
// Single tiny host import for microsecond high-resolution timing (performance.now() * 1000.0)
__attribute__((import_module("env"), import_name("bt2i_host_now_us")))
double bt2i_host_now_us();
}

static bt2i::ThreadPool g_pool;
static bt2i::Arena g_arena;
static bt2i::Pipeline g_pipe;
static bt2i::SdxsPipeline g_sdxs;
static bt2i::StageProfile g_last_profile;

// Static memory layout right above __heap_base:
// [heap_base .. +MAX_THREADS*256KB)  : Private worker stacks
// [arena_start .. +arena_cap)        : Zero-malloc static inference arena
// Model buffer & RGBA output live at offsets carved cleanly from JS above arena or inside arena.
static uint32_t g_heap_aligned = 0;
static uint32_t g_arena_base = 0;
static uint32_t g_arena_cap = 0;

static void init_layout_once() {
    if (g_heap_aligned == 0) {
        g_heap_aligned = static_cast<uint32_t>(bt2i::align_up(reinterpret_cast<size_t>(&__heap_base), 64));
        g_arena_base = g_heap_aligned + bt2i::MAX_THREADS * bt2i::WORKER_STACK_BYTES;
    }
}

extern "C" {

BT2I_EXPORT void bt2i_set_stack_pointer(uint32_t sp) {
    __asm__ volatile("local.get %0\nglobal.set __stack_pointer" :: "r"(sp));
}

BT2I_EXPORT uint32_t bt2i_get_worker_sp(uint32_t tid) {
    init_layout_once();
    return (g_heap_aligned + (tid + 1u) * bt2i::WORKER_STACK_BYTES) & ~15u;
}

BT2I_EXPORT uint32_t bt2i_get_arena_base() {
    init_layout_once();
    return g_arena_base;
}

BT2I_EXPORT void bt2i_init(uint32_t num_threads, uint32_t arena_bytes) {
    init_layout_once();
    g_pool.init(num_threads);
    g_arena_cap = arena_bytes;
    g_arena.init(reinterpret_cast<void*>(static_cast<uintptr_t>(g_arena_base)), arena_bytes);
}

BT2I_EXPORT void bt2i_set_threads(uint32_t num_threads) {
    g_pool.set_num_threads(num_threads);
}

BT2I_EXPORT uint32_t bt2i_get_threads() {
    return g_pool.num_threads();
}

BT2I_EXPORT uint32_t bt2i_get_ready_workers() {
    return g_pool.num_ready_workers();
}

BT2I_EXPORT void bt2i_worker_main(uint32_t tid) {
    g_pool.worker_loop(tid);
}

BT2I_EXPORT void bt2i_stop_workers() {
    g_pool.request_stop();
}

// Zero-copy model binding: JS copies .bt2i bytes directly into Wasm linear memory at `ptr`.
BT2I_EXPORT uint32_t bt2i_load_model(uint32_t ptr, uint32_t size) {
    return g_pipe.load_from_memory(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr)), size) ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_get_img_w() { return g_pipe.loaded ? g_pipe.config().img_w : 0u; }
BT2I_EXPORT uint32_t bt2i_get_img_h() { return g_pipe.loaded ? g_pipe.config().img_h : 0u; }
BT2I_EXPORT uint32_t bt2i_get_precision() { return g_pipe.loaded ? g_pipe.config().precision : 0u; }

BT2I_EXPORT uint32_t bt2i_generate(
    uint32_t prompt_ptr,
    uint32_t steps,
    uint32_t cfg_passes,
    float guidance_w,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t out_rgba_ptr,
    uint32_t flags) // bit0: scalar, bit1: naive_attn, bit2: untiled_dec, bit3: scene_vocab
{
    const char* prompt = reinterpret_cast<const char*>(static_cast<uintptr_t>(prompt_ptr));
    uint8_t* out_rgba = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(out_rgba_ptr));
    uint64_t seed = static_cast<uint64_t>(seed_lo) | (static_cast<uint64_t>(seed_hi) << 32);
    bool ok = g_pipe.generate(
        prompt, steps, cfg_passes, guidance_w, seed, out_rgba,
        g_arena, &g_pool, &g_last_profile, &bt2i_host_now_us,
        (flags & 1u) != 0,
        (flags & 2u) != 0,
        (flags & 4u) != 0,
        (flags & 8u) != 0);
    return ok ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_get_profile_ptr() {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&g_last_profile));
}

BT2I_EXPORT uint32_t bt2i_get_profile_size() {
    return static_cast<uint32_t>(sizeof(bt2i::StageProfile));
}

// =============================================================================
// SDXS-512-DreamShaper 1-Step Open-Vocabulary Exports
// =============================================================================
BT2I_EXPORT uint32_t bt2i_sdxs_load_clip(uint32_t ptr, uint32_t size) {
    return g_sdxs.clip.load_from_memory(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr)), size) ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_sdxs_load_unet(uint32_t ptr, uint32_t size) {
    return g_sdxs.unet.load_from_memory(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr)), size) ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_sdxs_load_taesd(uint32_t ptr, uint32_t size) {
    return g_sdxs.taesd.load_from_memory(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr)), size) ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_sdxs_ready() {
    return g_sdxs.all_loaded() ? 1u : 0u;
}

BT2I_EXPORT uint32_t bt2i_sdxs_generate(
    uint32_t prompt_ptr,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t out_rgba_ptr)
{
    const char* prompt = reinterpret_cast<const char*>(static_cast<uintptr_t>(prompt_ptr));
    uint8_t* out_rgba = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(out_rgba_ptr));
    uint64_t seed = static_cast<uint64_t>(seed_lo) | (static_cast<uint64_t>(seed_hi) << 32);
    return g_sdxs.generate(prompt, seed, out_rgba, g_arena, &g_pool, &g_last_profile, &bt2i_host_now_us) ? 1u : 0u;
}

// =============================================================================
// Micro-Benchmark & Correctness Exports (for V8 Wasm Bottleneck Ablations!)
// =============================================================================
// Returns elapsed microseconds; writes optional checksum to checksum_ptr.
BT2I_EXPORT double bt2i_bench_gemm(
    uint32_t tier_id, uint32_t M, uint32_t N, uint32_t K,
    uint32_t iters, uint32_t use_fwht, uint32_t out_stats_ptr)
{
    bt2i::Arena& a = g_arena;
    bt2i::ArenaScope scope(a);
    bt2i::math::Rng rng; rng.seed(42);

    float* X = a.alloc<float>(static_cast<size_t>(M) * K);
    float* W = a.alloc<float>(static_cast<size_t>(N) * K);
    float* bias = a.alloc<float>(N);
    float* Y = a.alloc<float>(static_cast<size_t>(M) * N);
    if (!X || !W || !bias || !Y) return -1.0;
    rng.fill_normal(X, static_cast<size_t>(M) * K, 0.5f);
    rng.fill_normal(W, static_cast<size_t>(N) * K, 0.05f);
    rng.fill_normal(bias, N, 0.01f);

    // Inject realistic activation outlier spikes (for FWHT proof!)
    for (uint32_t m = 0; m < M; ++m) {
        X[static_cast<size_t>(m) * K + (m % K)] *= 10.0f;
    }

    auto tier = static_cast<bt2i::PrecisionTier>(tier_id);
    float* W_panel_f32 = nullptr;
    int8_t* W_i8 = nullptr; float* W_scale = nullptr; int32_t* W_sum = nullptr;
    uint8_t* W_tern = nullptr; uint8_t* W_u4 = nullptr;
    int8_t* u_i7 = nullptr; float* sx = nullptr; int8_t* lut = nullptr;

    if (tier == bt2i::PrecisionTier::FP32_SIMD) {
        W_panel_f32 = a.alloc<float>(static_cast<size_t>(N) * K);
        if (!W_panel_f32) return -1.0;
        bt2i::quant::pack_f32_panel8(W, N, K, W_panel_f32);
    } else if (tier == bt2i::PrecisionTier::W8A7_DOT) {
        if (use_fwht) {
            bt2i::quant::fwht_rows(W, N, K);
            bt2i::quant::fwht_rows(X, M, K);
        }
        W_i8 = a.alloc<int8_t>(static_cast<size_t>(N) * K);
        W_scale = a.alloc<float>(N);
        W_sum = a.alloc<int32_t>(N);
        u_i7 = a.alloc<int8_t>(static_cast<size_t>(M) * K);
        sx = a.alloc<float>(M);
        if (!W_i8 || !W_scale || !W_sum || !u_i7 || !sx) return -1.0;
        bt2i::quant::pack_w8a7(W, N, K, W_i8, W_scale, W_sum);
    } else if (tier == bt2i::PrecisionTier::TERNARY_LUT) {
        if (use_fwht) {
            bt2i::quant::fwht_rows(W, N, K);
            bt2i::quant::fwht_rows(X, M, K);
        }
        W_tern = a.alloc<uint8_t>((static_cast<size_t>(N) * K) / 4u);
        W_scale = a.alloc<float>(N);
        lut = a.alloc<int8_t>(static_cast<size_t>(M) * (K / 2u) * 16u);
        sx = a.alloc<float>(M);
        if (!W_tern || !W_scale || !lut || !sx) return -1.0;
        bt2i::quant::pack_ternary_tmac(W, N, K, W_tern, W_scale);
    } else if (tier == bt2i::PrecisionTier::W4_FP32_NAIVE) {
        W_u4 = a.alloc<uint8_t>((static_cast<size_t>(N) * K) / 2u);
        W_scale = a.alloc<float>(N);
        if (!W_u4 || !W_scale) return -1.0;
        bt2i::quant::pack_w4_naive(W, N, K, W_u4, W_scale);
    }

    auto run_once = [&]() {
        if (tier == bt2i::PrecisionTier::FP32_SCALAR) {
            bt2i::kernels::gemm_f32_scalar(X, W, bias, Y, M, N, K, &g_pool);
        } else if (tier == bt2i::PrecisionTier::FP32_SIMD) {
            bt2i::kernels::gemm_f32_simd(X, W, W_panel_f32, bias, Y, M, N, K, &g_pool);
        } else if (tier == bt2i::PrecisionTier::W8A7_DOT) {
            if (g_pool.num_threads() > 1 && M >= 16u) {
                g_pool.for_each(M, 8, [&](uint32_t, uint32_t mb, uint32_t me) {
                    for (uint32_t m = mb; m < me; ++m)
                        sx[m] = bt2i::quant::quantize_act_i7_row(X + static_cast<size_t>(m) * K, u_i7 + static_cast<size_t>(m) * K, K);
                });
            } else {
                for (uint32_t m = 0; m < M; ++m)
                    sx[m] = bt2i::quant::quantize_act_i7_row(X + static_cast<size_t>(m) * K, u_i7 + static_cast<size_t>(m) * K, K);
            }
            bt2i::kernels::gemm_w8a7(u_i7, sx, W_i8, W_scale, W_sum, bias, Y, M, N, K, &g_pool);
        } else if (tier == bt2i::PrecisionTier::TERNARY_LUT) {
            if (g_pool.num_threads() > 1 && M >= 8u) {
                g_pool.for_each(M, 4, [&](uint32_t, uint32_t mb, uint32_t me) {
                    for (uint32_t m = mb; m < me; ++m)
                        sx[m] = bt2i::quant::build_ternary_lut_row(X + static_cast<size_t>(m) * K, lut + static_cast<size_t>(m) * (K / 2u) * 16u, K);
                });
            } else {
                for (uint32_t m = 0; m < M; ++m)
                    sx[m] = bt2i::quant::build_ternary_lut_row(X + static_cast<size_t>(m) * K, lut + static_cast<size_t>(m) * (K / 2u) * 16u, K);
            }
            bt2i::kernels::gemm_ternary_lut(lut, sx, W_tern, W_scale, bias, Y, M, N, K, &g_pool);
        } else if (tier == bt2i::PrecisionTier::W4_FP32_NAIVE) {
            bt2i::kernels::gemm_w4_fp32_dequant(X, W_u4, W_scale, bias, Y, M, N, K, &g_pool);
        }
    };

    // Warmup
    run_once();
    double t0 = bt2i_host_now_us();
    for (uint32_t it = 0; it < iters; ++it) run_once();
    double dt = (bt2i_host_now_us() - t0) / static_cast<double>(iters);

    if (out_stats_ptr) {
        double sum = 0.0;
        for (uint32_t i = 0; i < M * N; ++i) sum += Y[i];
        double* stats = reinterpret_cast<double*>(static_cast<uintptr_t>(out_stats_ptr));
        stats[0] = sum;
        stats[1] = static_cast<double>(a.peak);
    }
    return dt;
}

// Kernel-only W8A7/Ternary benchmark (excludes activation prep to measure pure inner-loop GOPS, too)
BT2I_EXPORT double bt2i_bench_gemm_kernel_only(uint32_t tier_id, uint32_t M, uint32_t N, uint32_t K, uint32_t iters) {
    bt2i::Arena& a = g_arena;
    bt2i::ArenaScope scope(a);
    bt2i::math::Rng rng; rng.seed(7);
    float* X = a.alloc<float>(static_cast<size_t>(M) * K);
    float* W = a.alloc<float>(static_cast<size_t>(N) * K);
    float* bias = a.alloc_zero<float>(N);
    float* Y = a.alloc<float>(static_cast<size_t>(M) * N);
    if (!X || !W || !bias || !Y) return -1.0;
    rng.fill_normal(X, static_cast<size_t>(M) * K, 0.5f);
    rng.fill_normal(W, static_cast<size_t>(N) * K, 0.05f);

    if (tier_id == 2) {
        int8_t* W_i8 = a.alloc<int8_t>(static_cast<size_t>(N) * K);
        float* W_scale = a.alloc<float>(N);
        int32_t* W_sum = a.alloc<int32_t>(N);
        int8_t* u_i7 = a.alloc<int8_t>(static_cast<size_t>(M) * K);
        float* sx = a.alloc<float>(M);
        bt2i::quant::pack_w8a7(W, N, K, W_i8, W_scale, W_sum);
        for (uint32_t m = 0; m < M; ++m) sx[m] = bt2i::quant::quantize_act_i7_row(X + static_cast<size_t>(m)*K, u_i7 + static_cast<size_t>(m)*K, K);
        bt2i::kernels::gemm_w8a7(u_i7, sx, W_i8, W_scale, W_sum, bias, Y, M, N, K, &g_pool);
        double t0 = bt2i_host_now_us();
        for (uint32_t it = 0; it < iters; ++it)
            bt2i::kernels::gemm_w8a7(u_i7, sx, W_i8, W_scale, W_sum, bias, Y, M, N, K, &g_pool);
        return (bt2i_host_now_us() - t0) / static_cast<double>(iters);
    } else if (tier_id == 3) {
        uint8_t* W_t = a.alloc<uint8_t>((static_cast<size_t>(N) * K) / 4u);
        float* W_scale = a.alloc<float>(N);
        int8_t* lut = a.alloc<int8_t>(static_cast<size_t>(M) * (K / 2u) * 16u);
        float* sx = a.alloc<float>(M);
        bt2i::quant::pack_ternary_tmac(W, N, K, W_t, W_scale);
        for (uint32_t m = 0; m < M; ++m) sx[m] = bt2i::quant::build_ternary_lut_row(X + static_cast<size_t>(m)*K, lut + static_cast<size_t>(m)*(K/2u)*16u, K);
        bt2i::kernels::gemm_ternary_lut(lut, sx, W_t, W_scale, bias, Y, M, N, K, &g_pool);
        double t0 = bt2i_host_now_us();
        for (uint32_t it = 0; it < iters; ++it)
            bt2i::kernels::gemm_ternary_lut(lut, sx, W_t, W_scale, bias, Y, M, N, K, &g_pool);
        return (bt2i_host_now_us() - t0) / static_cast<double>(iters);
    }
    return -1.0;
}

// Attention ablation: naive vs cache-tiled Flash CPU attention at arbitrary N
BT2I_EXPORT double bt2i_bench_attention(uint32_t N, uint32_t D, uint32_t n_heads, uint32_t use_flash, uint32_t out_stats_ptr) {
    bt2i::Arena& a = g_arena;
    a.reset(); a.reset_peak();
    bt2i::ArenaScope scope(a);
    bt2i::math::Rng rng; rng.seed(123);
    float* Q = a.alloc<float>(static_cast<size_t>(N) * D);
    float* K = a.alloc<float>(static_cast<size_t>(N) * D);
    float* V = a.alloc<float>(static_cast<size_t>(N) * D);
    float* O = a.alloc<float>(static_cast<size_t>(N) * D);
    if (!Q || !K || !V || !O) return -1.0;
    rng.fill_normal(Q, static_cast<size_t>(N) * D, 0.25f);
    rng.fill_normal(K, static_cast<size_t>(N) * D, 0.25f);
    rng.fill_normal(V, static_cast<size_t>(N) * D, 0.25f);

    uint32_t hd = D / n_heads;
    double t0 = bt2i_host_now_us();
    if (use_flash) {
        bt2i::kernels::attention_flash_tiled_f32(Q, K, V, O, N, N, n_heads, hd, &g_pool);
    } else {
        bt2i::kernels::attention_naive_f32(Q, K, V, O, N, N, n_heads, hd, a);
    }
    double dt = bt2i_host_now_us() - t0;
    if (out_stats_ptr) {
        double* stats = reinterpret_cast<double*>(static_cast<uintptr_t>(out_stats_ptr));
        double sum = 0.0;
        for (uint32_t i = 0; i < N * D; ++i) sum += O[i];
        stats[0] = sum;
        stats[1] = static_cast<double>(a.peak);
    }
    return dt;
}

// Wide decoder baseline benchmark (512x512 128ch 3x3 conv stage projected to full frame)
BT2I_EXPORT double bt2i_bench_wide_decoder_stage(uint32_t H, uint32_t W, uint32_t C_in, uint32_t C_out) {
    return bt2i::benchmark_wide_decoder_stage_512(g_arena, H, W, C_in, C_out, &bt2i_host_now_us);
}

// Exact V8 Wasm integer-discrepancy verification for Tier 2 (W8A7) & Tier 3 (Ternary LUT)
BT2I_EXPORT uint32_t bt2i_verify_kernels_wasm() {
    bt2i::Arena& a = g_arena;
    bt2i::ArenaScope scope(a);
    constexpr uint32_t M = 35, N = 64, K = 256; // Non-multiple-of-4 M tests tail handling too!
    bt2i::math::Rng rng; rng.seed(999);
    float* X = a.alloc<float>(M * K);
    float* W = a.alloc<float>(N * K);
    float* bias = a.alloc<float>(N);
    float* Y_ref = a.alloc<float>(M * N);
    float* Y_got = a.alloc<float>(M * N);
    if (!X || !W || !bias || !Y_ref || !Y_got) return 100u;
    rng.fill_normal(X, M * K, 1.0f);
    rng.fill_normal(W, N * K, 0.2f);
    rng.fill_normal(bias, N, 0.1f);

    // 1. Tier 1 FP32 SIMD vs Scalar
    float* Wp = a.alloc<float>(N * K);
    bt2i::quant::pack_f32_panel8(W, N, K, Wp);
    bt2i::kernels::gemm_f32_scalar(X, W, bias, Y_ref, M, N, K);
    bt2i::kernels::gemm_f32_simd(X, W, Wp, bias, Y_got, M, N, K, &g_pool);
    for (uint32_t i = 0; i < M * N; ++i) {
        if (bt2i::math::absf(Y_ref[i] - Y_got[i]) > 1e-4f) return 1u;
    }

    // 2. Tier 2 W8A7 exact integer check
    int8_t* W_i8 = a.alloc<int8_t>(N * K);
    float* sw = a.alloc<float>(N);
    int32_t* ws = a.alloc<int32_t>(N);
    int8_t* u = a.alloc<int8_t>(M * K);
    float* sx = a.alloc<float>(M);
    int32_t* r_ref = a.alloc<int32_t>(M * N);
    int32_t* r_got = a.alloc<int32_t>(M * N);
    bt2i::quant::pack_w8a7(W, N, K, W_i8, sw, ws);
    for (uint32_t m = 0; m < M; ++m) sx[m] = bt2i::quant::quantize_act_i7_row(X + m * K, u + m * K, K);
    bt2i::kernels::gemm_w8a7_i32_scalar_ref(u, W_i8, r_ref, M, N, K);
    bt2i::kernels::gemm_w8a7(u, sx, W_i8, sw, ws, bias, Y_got, M, N, K, &g_pool, r_got);
    for (uint32_t i = 0; i < M * N; ++i) {
        if (r_ref[i] != r_got[i]) return 2u;
    }

    // 3. Tier 3 Ternary T-MAC exact integer check (test K=512 to hit multiple i16 flushes!)
    constexpr uint32_t K3 = 512;
    float* X3 = a.alloc<float>(M * K3);
    float* W3 = a.alloc<float>(N * K3);
    rng.fill_normal(X3, M * K3, 1.0f);
    rng.fill_normal(W3, N * K3, 0.2f);
    uint8_t* Wt = a.alloc<uint8_t>((N * K3) / 4u);
    int8_t* lut = a.alloc<int8_t>(M * (K3 / 2u) * 16u);
    bt2i::quant::pack_ternary_tmac(W3, N, K3, Wt, sw);
    for (uint32_t m = 0; m < M; ++m) sx[m] = bt2i::quant::build_ternary_lut_row(X3 + m * K3, lut + m * (K3 / 2u) * 16u, K3);
    bt2i::kernels::gemm_ternary_lut_i32_scalar_ref(lut, Wt, r_ref, M, N, K3);
    bt2i::kernels::gemm_ternary_lut(lut, sx, Wt, sw, bias, Y_got, M, N, K3, &g_pool, r_got);
    for (uint32_t i = 0; i < M * N; ++i) {
        if (r_ref[i] != r_got[i]) return 3u;
    }

    // 4. Flash Tiled Attention vs Naive Attention
    constexpr uint32_t NA = 65, DA = 128, NH = 4;
    float* Q = a.alloc<float>(NA * DA);
    float* K_a = a.alloc<float>(NA * DA);
    float* V_a = a.alloc<float>(NA * DA);
    float* O1 = a.alloc<float>(NA * DA);
    float* O2 = a.alloc<float>(NA * DA);
    rng.fill_normal(Q, NA * DA, 0.5f);
    rng.fill_normal(K_a, NA * DA, 0.5f);
    rng.fill_normal(V_a, NA * DA, 0.5f);
    bt2i::kernels::attention_naive_f32(Q, K_a, V_a, O1, NA, NA, NH, DA / NH, a);
    bt2i::kernels::attention_flash_tiled_f32(Q, K_a, V_a, O2, NA, NA, NH, DA / NH, &g_pool);
    for (uint32_t i = 0; i < NA * DA; ++i) {
        if (bt2i::math::absf(O1[i] - O2[i]) > 1e-4f) return 4u;
    }

    // 5. SVDQuant Low-Rank FP32 Residual Branch (SIMD128 vs scalar ref)
    constexpr uint32_t ML = 17, NL = 64, KL = 128, RL = 8;
    float* XL = a.alloc<float>(ML * KL);
    float* VL = a.alloc<float>(RL * KL);
    float* UL = a.alloc<float>(RL * NL);
    float* YL_ref = a.alloc<float>(ML * NL);
    float* YL_got = a.alloc<float>(ML * NL);
    if (!XL || !VL || !UL || !YL_ref || !YL_got) return 101u;
    rng.fill_normal(XL, ML * KL, 0.5f);
    rng.fill_normal(VL, RL * KL, 0.2f);
    rng.fill_normal(UL, RL * NL, 0.2f);
    for (uint32_t i = 0; i < ML * NL; ++i) { YL_ref[i] = 0.01f * float(i % 13); YL_got[i] = YL_ref[i]; }
    for (uint32_t m = 0; m < ML; ++m) {
        for (uint32_t r = 0; r < RL; ++r) {
            float dot = 0.0f;
            for (uint32_t k = 0; k < KL; ++k) dot += XL[m * KL + k] * VL[r * KL + k];
            for (uint32_t n = 0; n < NL; ++n) YL_ref[m * NL + n] += dot * UL[r * NL + n];
        }
    }
    bt2i::kernels::add_lowrank_residual_f32(XL, VL, UL, YL_got, ML, NL, KL, RL, a, &g_pool);
    for (uint32_t i = 0; i < ML * NL; ++i) {
        if (bt2i::math::absf(YL_ref[i] - YL_got[i]) > 1e-4f) return 5u;
    }

    return 0u; // ALL PASS
}

} // extern "C"
