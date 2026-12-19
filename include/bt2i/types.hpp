#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__wasm32__) || defined(__wasm__)
#define BT2I_WASM 1
#define BT2I_NATIVE 0
#else
#define BT2I_WASM 0
#define BT2I_NATIVE 1
#endif

#if defined(__clang__) || defined(__GNUC__)
#define BT2I_RESTRICT __restrict__
#define BT2I_INLINE __attribute__((always_inline)) inline
#define BT2I_NOINLINE __attribute__((noinline))
#define BT2I_ALIGN64 alignas(64)
#define BT2I_ALIGN16 alignas(16)
#define BT2I_LIKELY(x) __builtin_expect(!!(x), 1)
#define BT2I_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define BT2I_RESTRICT
#define BT2I_INLINE inline
#define BT2I_NOINLINE
#define BT2I_ALIGN64 alignas(64)
#define BT2I_ALIGN16 alignas(16)
#define BT2I_LIKELY(x) (x)
#define BT2I_UNLIKELY(x) (x)
#endif

namespace bt2i {

constexpr uint32_t MAX_THREADS = 8;
constexpr uint32_t WORKER_STACK_BYTES = 256u * 1024u; // 256 KiB per worker stack
constexpr uint32_t MAX_SEQ_TEXT = 64;
constexpr uint32_t MAX_SEQ_IMG = 4096;
constexpr uint32_t MAX_DIT_LAYERS = 24;
constexpr uint32_t MAX_TEXT_LAYERS = 12;
constexpr uint32_t MAX_TENSORS = 1024;
constexpr uint32_t MAX_VOCAB_EMBED_RANK = 256;

BT2I_INLINE constexpr size_t align_up(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

BT2I_INLINE void mem_zero(void* dst, size_t n) {
    __builtin_memset(dst, 0, n);
}

BT2I_INLINE void mem_copy(void* dst, const void* src, size_t n) {
    __builtin_memcpy(dst, src, n);
}

// Compute precision / kernel tier
enum class PrecisionTier : uint32_t {
    FP32_SCALAR   = 0, // Tier 0: naive scalar reference
    FP32_SIMD     = 1, // Tier 1: register-blocked SIMD128/AVX2 FP32 FMA
    W8A7_DOT      = 2, // Tier 2: W8A7 Relaxed SIMD i32x4.relaxed_dot_i8x16_i7x16_add
    TERNARY_LUT   = 3, // Tier 3: 1.58-bit ternary T-MAC i8x16.relaxed_swizzle LUT
    W4_FP32_NAIVE = 4, // Tier 4: Roofline-trap proof (4-bit unpack -> FP32 FMA)
};

// Stored weight dtype inside .bt2i binary
enum class DType : uint32_t {
    FP32        = 0,
    FP16        = 1,
    W8A7_PACKED = 2, // [N/4, K/16, 4, 16] int8 + scales[N] + w_sum[N]
    TERNARY_LUT = 3, // [N/16, K/4, 16] uint8 (2 weights/nibble) + scales[N]
    W4_PACKED   = 4, // [N, K/2] uint8 (2 int4 weights/byte) + scales[N]
    UINT32      = 5,
    INT32       = 6,
    BYTES       = 7,
};

enum class StageId : uint32_t {
    Tokenizer         = 0,
    TextEncoder       = 1,
    DiT_AdaLN         = 2,
    DiT_Norm_FWHT     = 3,
    DiT_QKV_Out_Proj  = 4,
    DiT_FlashAttn     = 5,
    DiT_CrossAttn     = 6,
    DiT_FFN           = 7,
    DiT_Output        = 8,
    Decoder_Strips    = 9,
    Count             = 10,
};

struct StageProfile {
    uint64_t time_us[static_cast<size_t>(StageId::Count)];
    uint64_t macs[static_cast<size_t>(StageId::Count)];
    uint64_t total_us;
    uint64_t total_macs;
    uint64_t peak_arena_bytes;
    uint32_t steps_run;
    uint32_t cfg_passes;
    uint32_t threads_used;
    uint32_t precision_tier;
    uint32_t output_w;
    uint32_t output_h;
    uint32_t latent_h;
    uint32_t latent_w;
    uint32_t weight_bytes;
    uint32_t pad;
};

constexpr uint32_t FEAT_SUBLN         = 1u << 0; // Pre-output RMSNorm (sa_o, ca_o, down)
constexpr uint32_t FEAT_MEANFLOW      = 1u << 1; // Interval dt=(t-r) conditioning (dit.r_fc)
constexpr uint32_t FEAT_TIMESTEP_CLIP = 1u << 2; // 2-bucket timestep activation clip (dit.act_clips)
constexpr uint32_t FEAT_SDXS          = 1u << 3; // SDXS-512-DreamShaper (CLIP-L + pruned UNet + TAESD)

struct ModelConfig {
    uint32_t magic_cfg;       // 0x42324943 "B2IC"
    uint32_t precision;       // PrecisionTier (weight storage tier)
    uint32_t use_fwht;        // 1 if linear inputs/weights are Hadamard-rotated
    uint32_t pad0;

    // Output & Latent space
    uint32_t img_h;
    uint32_t img_w;
    uint32_t latent_h;
    uint32_t latent_w;
    uint32_t latent_c;
    uint32_t default_steps;   // 1 or 2 for distilled Flow/DMD2
    uint32_t default_cfg;     // 1 = CFG-folded, 2 = classic dual-pass CFG
    float    default_guidance;

    // Text Encoder
    uint32_t vocab_size;
    uint32_t embed_rank;      // 0 = dense (vocab x d_text), >0 = factorized
    uint32_t text_max_len;
    uint32_t text_d_model;
    uint32_t text_n_heads;
    uint32_t text_d_ff;
    uint32_t text_n_layers;

    // Latent DiT
    uint32_t dit_d_model;
    uint32_t dit_n_heads;
    uint32_t dit_d_ff;
    uint32_t dit_n_layers;
    uint32_t dit_adaln_rank;  // factorized AdaLN bottleneck rank (0 = full)
    uint32_t dit_use_rope2d;

    // TinyDecoder (channel-tapered DW-Sep + PixelShuffle)
    // Up to 5 upscale stages (2x each): latent -> img
    uint32_t dec_num_stages;
    uint32_t dec_in_ch;
    uint32_t dec_stage_ch[6]; // stage_ch[0] = stem ch, stage_ch[s] after stage s-1
    uint32_t dec_blocks_per_stage;
    uint32_t dec_strip_rows;  // latent rows per horizontal strip (0 = un-tiled)

    uint32_t feature_flags;   // FEAT_* bitmask (0 for legacy checkpoints)
    uint32_t svd_rank;        // Low-rank SVDQuant residual rank (0 = disabled)
    uint32_t reserved[6];
};

// Predefined model geometry builders
inline ModelConfig make_config_base_120m(PrecisionTier tier) {
    ModelConfig c{};
    c.magic_cfg = 0x42324943u;
    c.precision = static_cast<uint32_t>(tier);
    c.use_fwht = (tier == PrecisionTier::W8A7_DOT || tier == PrecisionTier::TERNARY_LUT) ? 1u : 0u;

    c.img_h = 512; c.img_w = 512;
    c.latent_h = 16; c.latent_w = 16; c.latent_c = 32; // f32c32 -> N=256 tokens
    c.default_steps = 1;
    c.default_cfg = 1;
    c.default_guidance = 5.0f;

    // ~16.3M MiniTextEncoder (factorized 16384->128->384 + 6 layers)
    c.vocab_size = 16384;
    c.embed_rank = 128;
    c.text_max_len = 64;
    c.text_d_model = 384;
    c.text_n_heads = 6;
    c.text_d_ff = 1536;
    c.text_n_layers = 6;

    // ~116M f32-Latent DiT (13 blocks, d=768, d_ff=2048 SwiGLU, factorized AdaLN rank=128)
    c.dit_d_model = 768;
    c.dit_n_heads = 12;
    c.dit_d_ff = 2048;
    c.dit_n_layers = 13;
    c.dit_adaln_rank = 128;
    c.dit_use_rope2d = 1;

    // Tapered DW-Sep + PixelShuffle TinyDecoder: 16^2 -> 32^2 -> 64^2 -> 128^2 -> 256^2 -> 512^2
    c.dec_num_stages = 5;
    c.dec_in_ch = 32;
    c.dec_stage_ch[0] = 256;
    c.dec_stage_ch[1] = 128;
    c.dec_stage_ch[2] = 96;
    c.dec_stage_ch[3] = 64;
    c.dec_stage_ch[4] = 32;
    c.dec_stage_ch[5] = 16;
    c.dec_blocks_per_stage = 1;
    c.dec_strip_rows = 2; // 8 horizontal strips of 2 latent rows = 64 output rows each
    return c;
}

inline ModelConfig make_config_scene_micro(PrecisionTier tier) {
    ModelConfig c{};
    c.magic_cfg = 0x42324943u;
    c.precision = static_cast<uint32_t>(tier);
    c.use_fwht = (tier == PrecisionTier::W8A7_DOT) ? 1u : 0u;

    c.img_h = 64; c.img_w = 64;
    c.latent_h = 8; c.latent_w = 8; c.latent_c = 24; // f8c24 -> N=64 tokens
    c.default_steps = 2;
    c.default_cfg = 1;
    c.default_guidance = 1.0f;

    // Compact compositional text encoder
    c.vocab_size = 256;
    c.embed_rank = 0;
    c.text_max_len = 16;
    c.text_d_model = 64;
    c.text_n_heads = 4;
    c.text_d_ff = 128;
    c.text_n_layers = 2;

    // Compact 4-block DiT on 64 latent tokens
    c.dit_d_model = 128;
    c.dit_n_heads = 4;
    c.dit_d_ff = 256;
    c.dit_n_layers = 4;
    c.dit_adaln_rank = 32;
    c.dit_use_rope2d = 1;

    // TinyDecoder v2.1: 8^2 -> 16^2 -> 32^2 -> 64^2 with ConvNeXt refine blocks
    c.dec_num_stages = 3;
    c.dec_in_ch = 24;
    c.dec_stage_ch[0] = 112;
    c.dec_stage_ch[1] = 80;
    c.dec_stage_ch[2] = 56;
    c.dec_stage_ch[3] = 32;
    c.dec_stage_ch[4] = 0;
    c.dec_stage_ch[5] = 0;
    c.dec_blocks_per_stage = 2;
    c.dec_strip_rows = 2; // 4 strips of 16 output rows

    c.feature_flags = FEAT_SUBLN | FEAT_MEANFLOW |
                      ((tier == PrecisionTier::TERNARY_LUT) ? FEAT_TIMESTEP_CLIP : 0u);
    c.svd_rank = (tier == PrecisionTier::TERNARY_LUT) ? 8u : 0u;
    return c;
}

BT2I_INLINE uint64_t fnv1a_64(const char* s) {
    uint64_t h = 14695981039346656037ull;
    while (*s) {
        h ^= static_cast<uint8_t>(*s++);
        h *= 1099511628211ull;
    }
    return h;
}

BT2I_INLINE uint64_t fnv1a_64_bytes(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

} // namespace bt2i
