#pragma once

#include "bt2i/types.hpp"

namespace bt2i {

// Freestanding fixed-hash tokenizer for both scene-micro compositional vocab
// and general FNV-hashed benchmark tokens. Zero heap allocation.
struct Tokenizer {
    static constexpr uint32_t kPadId = 0;
    static constexpr uint32_t kBosId = 1;
    static constexpr uint32_t kEosId = 2;
    static constexpr uint32_t kUnkId = 3;

    // Optional built-in compact scene vocabulary (exact match for scene-micro).
    // Indices 4..N match the words used by train_demo.cpp.
    static constexpr uint32_t kSceneWordCount = 52;

    static BT2I_INLINE bool is_alpha_num(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '-' || c == '\'';
    }

    static BT2I_INLINE char to_lower(char c) {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
    }

    static BT2I_INLINE bool streq_ci(const char* a, uint32_t alen, const char* b) {
        for (uint32_t i = 0; i < alen; ++i) {
            if (b[i] == '\0' || to_lower(a[i]) != b[i]) return false;
        }
        return b[alen] == '\0';
    }

    static const char* scene_word(uint32_t idx) {
        static const char* const kWords[kSceneWordCount] = {
            "blue", "sky", "sunset", "night", "purple", "twilight", "golden", "dawn",
            "bright", "sun", "white", "moon", "star", "left", "center", "right",
            "dark", "ocean", "green", "hills", "snowy", "mountains", "desert", "dunes",
            "pine", "tree", "red", "house", "sailboat", "lighthouse", "at", "on",
            "in", "the", "a", "with", "under", "over", "above", "below",
            "horizon", "water", "orange", "pink", "yellow", "warm", "cool", "calm",
            "tall", "small", "big", "glowing"
        };
        return idx < kSceneWordCount ? kWords[idx] : "";
    }

    static uint32_t lookup_scene_word(const char* s, uint32_t len) {
        for (uint32_t i = 0; i < kSceneWordCount; ++i) {
            if (streq_ci(s, len, scene_word(i))) return 4u + i;
        }
        return 0;
    }

    static uint32_t encode(const char* text, uint32_t vocab_size, uint32_t max_len,
                           uint32_t* out_ids, uint32_t* out_len, bool use_scene_vocab = false) {
        if (max_len < 2 || !out_ids) return 0;
        for (uint32_t i = 0; i < max_len; ++i) out_ids[i] = kPadId;
        uint32_t pos = 0;
        out_ids[pos++] = kBosId;

        if (text) {
            const char* p = text;
            while (*p && pos + 1 < max_len) {
                while (*p && !is_alpha_num(*p)) ++p;
                if (!*p) break;
                const char* start = p;
                while (*p && is_alpha_num(*p)) ++p;
                uint32_t len = static_cast<uint32_t>(p - start);

                uint32_t id = kUnkId;
                if (use_scene_vocab) {
                    uint32_t sid = lookup_scene_word(start, len);
                    if (sid > 0 && sid < vocab_size) {
                        id = sid;
                    } else {
                        // Deterministic hash into unused upper slots so unknown words don't crash
                        uint64_t h = 14695981039346656037ull;
                        for (uint32_t i = 0; i < len; ++i) {
                            h ^= static_cast<uint8_t>(to_lower(start[i]));
                            h *= 1099511628211ull;
                        }
                        uint32_t avail = vocab_size > 64 ? vocab_size - 64 : 1;
                        id = 64u + static_cast<uint32_t>(h % avail);
                    }
                } else {
                    uint64_t h = 14695981039346656037ull;
                    for (uint32_t i = 0; i < len; ++i) {
                        h ^= static_cast<uint8_t>(to_lower(start[i]));
                        h *= 1099511628211ull;
                    }
                    uint32_t avail = vocab_size > 4 ? vocab_size - 4 : 1;
                    id = 4u + static_cast<uint32_t>(h % avail);
                }
                out_ids[pos++] = id;
            }
        }
        out_ids[pos++] = kEosId;
        if (out_len) *out_len = pos;
        return pos;
    }
};

} // namespace bt2i
