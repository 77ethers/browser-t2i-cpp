#pragma once

#include "bt2i/types.hpp"

namespace bt2i {

// Freestanding zero-allocation OpenAI CLIP BPE tokenizer.
// Reads a compact binary `clip.bpe` table built offline from tokenizer/{vocab.json,merges.txt}.
// Binary layout (little-endian):
//   [0..3]   uint32_t magic = 0x42504531u ("BPE1")
//   [4..7]   uint32_t vocab_count (49408)
//   [8..11]  uint32_t merge_count
//   [12..15] uint32_t bos_id (49406)
//   [16..19] uint32_t eos_id (49407)
//   [20..23] uint32_t vocab_ht_mask (131071 = 2^17 - 1)
//   [24..27] uint32_t merge_ht_mask (131071 = 2^17 - 1)
//   [28..31] uint32_t str_pool_bytes
//   Followed sequentially (each 4-byte aligned):
//     uint32_t str_off[vocab_count]
//     uint16_t str_len[vocab_count]
//     uint8_t  str_eow[vocab_count]
//     uint8_t  str_pool[str_pool_bytes]
//     uint32_t vocab_ht[vocab_ht_mask + 1]   (0xFFFFFFFF = empty)
//     MergeSlot merge_ht[merge_ht_mask + 1]  (key==0 = empty)
struct ClipBpeTokenizer {
    static constexpr uint32_t kMagic = 0x42504531u; // "BPE1"
    static constexpr uint32_t kMaxTokens = 77u;

    struct MergeSlot {
        uint64_t key;
        uint32_t rank;
        uint32_t merged_id;
    };

    uint32_t vocab_count = 0;
    uint32_t merge_count = 0;
    uint32_t bos_id = 49406u;
    uint32_t eos_id = 49407u;
    uint32_t vocab_mask = 0;
    uint32_t merge_mask = 0;

    const uint32_t*  str_off = nullptr;
    const uint16_t*  str_len = nullptr;
    const uint8_t*   str_eow = nullptr;
    const uint8_t*   str_pool = nullptr;
    const uint32_t*  vocab_ht = nullptr;
    const MergeSlot* merge_ht = nullptr;

    static BT2I_INLINE uint32_t read_u32(const uint8_t* p) {
        uint32_t v;
        mem_copy(&v, p, 4);
        return v;
    }

    static BT2I_INLINE uint64_t hash_bytes_eow(const uint8_t* s, uint32_t len, uint8_t eow) {
        uint64_t h = 14695981039346656037ull;
        for (uint32_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(s[i]);
            h *= 1099511628211ull;
        }
        h ^= static_cast<uint64_t>(eow);
        h *= 1099511628211ull;
        return h;
    }

    static BT2I_INLINE uint64_t hash_pair_key(uint64_t key) {
        key ^= key >> 33;
        key *= 0xff51afd7ed558ccdull;
        key ^= key >> 33;
        key *= 0xc4ceb9fe1a85ec53ull;
        key ^= key >> 33;
        return key;
    }

    bool bind(const uint8_t* ptr, size_t nbytes) {
        if (!ptr || nbytes < 32u) return false;
        if (read_u32(ptr + 0) != kMagic) return false;
        vocab_count = read_u32(ptr + 4);
        merge_count = read_u32(ptr + 8);
        bos_id      = read_u32(ptr + 12);
        eos_id      = read_u32(ptr + 16);
        vocab_mask  = read_u32(ptr + 20);
        merge_mask  = read_u32(ptr + 24);
        uint32_t pool_bytes = read_u32(ptr + 28);

        if (vocab_count == 0 || ((vocab_mask + 1u) & vocab_mask) != 0 || ((merge_mask + 1u) & merge_mask) != 0) {
            return false;
        }

        size_t off = 32u;
        size_t off_sz = align_up(static_cast<size_t>(vocab_count) * sizeof(uint32_t), 4);
        size_t len_sz = align_up(static_cast<size_t>(vocab_count) * sizeof(uint16_t), 4);
        size_t eow_sz = align_up(static_cast<size_t>(vocab_count) * sizeof(uint8_t), 4);
        size_t pool_sz = align_up(static_cast<size_t>(pool_bytes), 4);
        size_t vht_sz = static_cast<size_t>(vocab_mask + 1u) * sizeof(uint32_t);
        size_t mht_sz = static_cast<size_t>(merge_mask + 1u) * sizeof(MergeSlot);
        if (off + off_sz + len_sz + eow_sz + pool_sz + vht_sz + mht_sz > nbytes) return false;

        str_off = reinterpret_cast<const uint32_t*>(ptr + off); off += off_sz;
        str_len = reinterpret_cast<const uint16_t*>(ptr + off); off += len_sz;
        str_eow = reinterpret_cast<const uint8_t*>(ptr + off);  off += eow_sz;
        str_pool = ptr + off;                                    off += pool_sz;
        vocab_ht = reinterpret_cast<const uint32_t*>(ptr + off); off += vht_sz;
        merge_ht = reinterpret_cast<const MergeSlot*>(ptr + off);
        return true;
    }

    uint32_t lookup_token(const uint8_t* s, uint32_t len, uint8_t eow) const {
        if (!vocab_ht) return eos_id;
        uint32_t slot = static_cast<uint32_t>(hash_bytes_eow(s, len, eow)) & vocab_mask;
        for (uint32_t probe = 0; probe <= vocab_mask; ++probe) {
            uint32_t id = vocab_ht[slot];
            if (id == 0xFFFFFFFFu) return 0xFFFFFFFFu;
            if (id < vocab_count && str_eow[id] == eow && str_len[id] == len) {
                const uint8_t* cand = str_pool + str_off[id];
                bool eq = true;
                for (uint32_t i = 0; i < len; ++i) {
                    if (cand[i] != s[i]) { eq = false; break; }
                }
                if (eq) return id;
            }
            slot = (slot + 1u) & vocab_mask;
        }
        return 0xFFFFFFFFu;
    }

    bool lookup_merge(uint32_t a, uint32_t b, uint32_t* out_rank, uint32_t* out_merged) const {
        if (!merge_ht) return false;
        uint64_t key = (static_cast<uint64_t>(a + 1u) << 32) | static_cast<uint64_t>(b + 1u);
        uint32_t slot = static_cast<uint32_t>(hash_pair_key(key)) & merge_mask;
        for (uint32_t probe = 0; probe <= merge_mask; ++probe) {
            const MergeSlot& m = merge_ht[slot];
            if (m.key == 0ull) return false;
            if (m.key == key) {
                *out_rank = m.rank;
                *out_merged = m.merged_id;
                return true;
            }
            slot = (slot + 1u) & merge_mask;
        }
        return false;
    }

    static BT2I_INLINE bool is_ws(uint8_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    }
    static BT2I_INLINE bool is_ascii_alpha(uint8_t c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }
    static BT2I_INLINE bool is_ascii_digit(uint8_t c) {
        return c >= '0' && c <= '9';
    }
    static BT2I_INLINE uint8_t to_lower_ascii(uint8_t c) {
        return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + 32u) : c;
    }
    static BT2I_INLINE bool is_letter_byte(uint8_t c) {
        return is_ascii_alpha(c) || c >= 0x80u;
    }

    // Matches OpenAI CLIP contractions: 's|'t|'re|'ve|'m|'ll|'d (already lowercased)
    static uint32_t match_contraction(const uint8_t* s, uint32_t len) {
        if (len < 2 || s[0] != '\'') return 0;
        uint8_t c1 = s[1];
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
        if (len >= 3) {
            uint8_t c2 = s[2];
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3u;
        }
        return 0;
    }

    uint32_t bpe_piece(const uint8_t* piece, uint32_t plen, uint32_t* out_ids, uint32_t max_out) const {
        if (plen == 0 || max_out == 0) return 0;
        constexpr uint32_t kMaxPiece = 256u;
        uint32_t work[kMaxPiece];
        uint32_t n = 0;
        if (plen > kMaxPiece) plen = kMaxPiece;

        // First try fast exact lookup for the whole word with eow=1
        uint32_t direct = lookup_token(piece, plen, 1u);
        if (direct != 0xFFFFFFFFu) {
            out_ids[0] = direct;
            return 1u;
        }

        // Split into single-byte tokens (last byte has eow=1)
        for (uint32_t i = 0; i < plen; ++i) {
            uint8_t b = piece[i];
            uint8_t eow = (i + 1u == plen) ? 1u : 0u;
            uint32_t id = lookup_token(&b, 1u, eow);
            if (id == 0xFFFFFFFFu) id = lookup_token(&b, 1u, 0u);
            if (id == 0xFFFFFFFFu) continue;
            work[n++] = id;
        }
        if (n == 0) return 0;

        // Greedy lowest-rank BPE merge loop
        while (n >= 2u) {
            uint32_t best_rank = 0xFFFFFFFFu;
            uint32_t best_idx = 0;
            uint32_t best_merged = 0;
            for (uint32_t i = 0; i + 1u < n; ++i) {
                uint32_t r = 0, m = 0;
                if (lookup_merge(work[i], work[i + 1u], &r, &m) && r < best_rank) {
                    best_rank = r;
                    best_idx = i;
                    best_merged = m;
                }
            }
            if (best_rank == 0xFFFFFFFFu) break;
            // Replace first occurrence (and any non-overlapping identical pair) just like OpenAI BPE
            uint32_t a = work[best_idx];
            uint32_t b = work[best_idx + 1u];
            uint32_t out_n = 0;
            for (uint32_t i = 0; i < n; ) {
                if (i + 1u < n && work[i] == a && work[i + 1u] == b) {
                    work[out_n++] = best_merged;
                    i += 2u;
                } else {
                    work[out_n++] = work[i++];
                }
            }
            n = out_n;
        }

        uint32_t emit = n < max_out ? n : max_out;
        for (uint32_t i = 0; i < emit; ++i) out_ids[i] = work[i];
        return emit;
    }

    // Encodes text into exact 77 CLIP token IDs: [BOS, <=75 ids, EOS, EOS...]
    uint32_t encode(const char* text, uint32_t out_ids[kMaxTokens]) const {
        for (uint32_t i = 0; i < kMaxTokens; ++i) out_ids[i] = eos_id;
        out_ids[0] = bos_id;
        uint32_t pos = 1u;
        if (!text || !vocab_ht) return pos;

        // Lowercase ASCII + collapse whitespace into stack buffer (up to 1024 bytes)
        uint8_t buf[1024];
        uint32_t len = 0;
        bool prev_ws = true;
        for (const char* p = text; *p && len < 1023u; ++p) {
            uint8_t c = static_cast<uint8_t>(*p);
            if (is_ws(c)) {
                if (!prev_ws) { buf[len++] = ' '; prev_ws = true; }
            } else {
                buf[len++] = to_lower_ascii(c);
                prev_ws = false;
            }
        }
        if (len > 0 && buf[len - 1u] == ' ') --len;

        uint32_t i = 0;
        while (i < len && pos + 1u < kMaxTokens) {
            if (buf[i] == ' ') { ++i; continue; }

            uint32_t start = i;
            uint32_t clen = match_contraction(buf + i, len - i);
            if (clen > 0) {
                i += clen;
            } else if (is_letter_byte(buf[i])) {
                while (i < len && is_letter_byte(buf[i])) ++i;
            } else if (is_ascii_digit(buf[i])) {
                ++i; // CLIP regex [\p{N}] matches single digits
            } else {
                while (i < len && buf[i] != ' ' && !is_letter_byte(buf[i]) && !is_ascii_digit(buf[i])) {
                    if (match_contraction(buf + i, len - i) > 0) break;
                    ++i;
                }
            }
            uint32_t max_emit = (kMaxTokens - 1u) - pos;
            pos += bpe_piece(buf + start, i - start, out_ids + pos, max_emit);
        }
        out_ids[pos] = eos_id;
        return pos + 1u;
    }
};

} // namespace bt2i
