#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/clip_bpe.hpp"
#include "bt2i/writer.hpp"

using namespace bt2i;

// =============================================================================
// Minimal JSON Parser (for safetensors headers and CLIP vocab.json)
// =============================================================================
struct JsonVal {
    enum Type { Null, Num, Str, Arr, Obj } type = Null;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4 && p < end; ++i, ++p) {
            char c = *p;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
        }
        return v;
    }

    std::string parse_str() {
        std::string out;
        if (p < end && *p == '"') ++p;
        while (p < end && *p != '"') {
            char c = *p++;
            if (c == '\\' && p < end) {
                char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 2 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (p < end && *p == '"') ++p;
        return out;
    }

    JsonVal parse() {
        skip_ws();
        JsonVal v;
        if (p >= end) return v;
        char c = *p;
        if (c == '"') {
            v.type = JsonVal::Str;
            v.str = parse_str();
        } else if (c == '{') {
            v.type = JsonVal::Obj;
            ++p; skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (p < end) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (p < end && *p == ':') ++p;
                v.obj[std::move(k)] = parse();
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        } else if (c == '[') {
            v.type = JsonVal::Arr;
            ++p; skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (p < end) {
                v.arr.push_back(parse());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v.type = JsonVal::Num;
            char* ep = nullptr;
            v.num = std::strtod(p, &ep);
            p = ep ? ep : p + 1;
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r') ++p;
        }
        return v;
    }
};

// =============================================================================
// Streaming Safetensors Reader (seeks directly — low peak RAM)
// =============================================================================
struct SafeTensorInfo {
    std::string dtype;
    std::vector<uint32_t> shape;
    uint64_t off0 = 0, off1 = 0;
};

struct SafetensorsFile {
    std::ifstream ifs;
    uint64_t data_base = 0;
    std::map<std::string, SafeTensorInfo> tensors;

    bool open(const std::string& path) {
        ifs.open(path, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); return false; }
        uint64_t hlen = 0;
        ifs.read(reinterpret_cast<char*>(&hlen), 8);
        if (!ifs || hlen > 64u * 1024u * 1024u) return false;
        std::string hdr(hlen, '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
        data_base = 8u + hlen;
        JsonParser jp{ hdr.data(), hdr.data() + hdr.size() };
        JsonVal root = jp.parse();
        for (const auto& [k, val] : root.obj) {
            if (k == "__metadata__") continue;
            SafeTensorInfo info;
            info.dtype = val.obj.at("dtype").str;
            for (const auto& s : val.obj.at("shape").arr) info.shape.push_back(static_cast<uint32_t>(s.num));
            info.off0 = static_cast<uint64_t>(val.obj.at("data_offsets").arr[0].num);
            info.off1 = static_cast<uint64_t>(val.obj.at("data_offsets").arr[1].num);
            tensors[k] = std::move(info);
        }
        return true;
    }

    static float fp16_to_f32(uint16_t h) {
        uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t f;
        if (exp == 0) {
            if (mant == 0) f = sign;
            else {
                exp = 1;
                while (!(mant & 0x400u)) { mant <<= 1; --exp; }
                mant &= 0x3FFu;
                f = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out; std::memcpy(&out, &f, 4); return out;
    }

    bool has(const std::string& k) const { return tensors.count(k) > 0; }

    std::vector<float> read_f32(const std::string& name) {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            std::fprintf(stderr, "Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        const auto& info = it->second;
        size_t nbytes = static_cast<size_t>(info.off1 - info.off0);
        ifs.seekg(static_cast<std::streamoff>(data_base + info.off0), std::ios::beg);
        if (info.dtype == "F32") {
            std::vector<float> out(nbytes / 4);
            ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
            return out;
        } else if (info.dtype == "F16") {
            std::vector<uint16_t> raw(nbytes / 2);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
            std::vector<float> out(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) out[i] = fp16_to_f32(raw[i]);
            return out;
        } else if (info.dtype == "BF16") {
            std::vector<uint16_t> raw(nbytes / 2);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
            std::vector<float> out(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                uint32_t u = static_cast<uint32_t>(raw[i]) << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return out;
        }
        std::fprintf(stderr, "Unsupported dtype %s for %s\n", info.dtype.c_str(), name.c_str());
        std::exit(1);
    }
};

// =============================================================================
// CLIP BPE binary table builder
// =============================================================================
static std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> cps;
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80u) { cps.push_back(c); ++i; }
        else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
            cps.push_back(((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i+1]) & 0x3Fu));
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
            cps.push_back(((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i+1]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i+2]) & 0x3Fu));
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
            cps.push_back(((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i+1]) & 0x3Fu) << 12) | ((static_cast<uint8_t>(s[i+2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i+3]) & 0x3Fu));
            i += 4;
        } else { cps.push_back(c); ++i; }
    }
    return cps;
}

static std::vector<uint8_t> build_clip_bpe_blob(const std::string& vocab_path, const std::string& merges_path) {
    // Build OpenAI bytes_to_unicode inverse map
    bool is_keep[256] = {false};
    for (int b = '!'; b <= '~'; ++b) is_keep[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_keep[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_keep[b] = true;
    std::unordered_map<uint32_t, uint8_t> u2b;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (is_keep[b]) u2b[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
        else u2b[static_cast<uint32_t>(256 + extra++)] = static_cast<uint8_t>(b);
    }

    auto decode_tok = [&](const std::string& tok, std::vector<uint8_t>& bytes_out, uint8_t& eow_out) {
        bytes_out.clear();
        if (tok == "<|startoftext|>" || tok == "<|endoftext|>") {
            eow_out = 0;
            for (char c : tok) bytes_out.push_back(static_cast<uint8_t>(c));
            return;
        }
        std::string core = tok;
        eow_out = 0;
        if (core.size() >= 4 && core.compare(core.size() - 4, 4, "</w>") == 0) {
            eow_out = 1;
            core.resize(core.size() - 4);
        }
        auto cps = utf8_to_codepoints(core);
        for (uint32_t cp : cps) {
            auto it = u2b.find(cp);
            if (it != u2b.end()) bytes_out.push_back(it->second);
            else JsonParser::append_utf8(reinterpret_cast<std::string&>(bytes_out), cp); // unreachable for OpenAI CLIP
        }
    };

    // Read vocab.json
    std::ifstream vifs(vocab_path, std::ios::binary);
    std::string vtxt((std::istreambuf_iterator<char>(vifs)), std::istreambuf_iterator<char>());
    JsonParser jp{ vtxt.data(), vtxt.data() + vtxt.size() };
    JsonVal vobj = jp.parse();

    uint32_t vocab_count = 0;
    for (const auto& [k, val] : vobj.obj) {
        uint32_t id = static_cast<uint32_t>(val.num);
        if (id + 1u > vocab_count) vocab_count = id + 1u;
    }

    std::vector<uint32_t> str_off(vocab_count, 0);
    std::vector<uint16_t> str_len(vocab_count, 0);
    std::vector<uint8_t>  str_eow(vocab_count, 0);
    std::vector<uint8_t>  str_pool;
    std::vector<std::vector<uint8_t>> tok_bytes(vocab_count);

    std::vector<std::pair<uint32_t, std::string>> ordered;
    ordered.reserve(vobj.obj.size());
    for (const auto& [k, val] : vobj.obj) ordered.push_back({ static_cast<uint32_t>(val.num), k });
    std::sort(ordered.begin(), ordered.end());

    for (const auto& [id, tok] : ordered) {
        std::vector<uint8_t> b;
        uint8_t eow = 0;
        decode_tok(tok, b, eow);
        str_off[id] = static_cast<uint32_t>(str_pool.size());
        str_len[id] = static_cast<uint16_t>(b.size());
        str_eow[id] = eow;
        str_pool.insert(str_pool.end(), b.begin(), b.end());
        tok_bytes[id] = std::move(b);
    }

    // Build vocab hash table (131072 slots)
    constexpr uint32_t kHtSize = 131072u;
    constexpr uint32_t kHtMask = kHtSize - 1u;
    std::vector<uint32_t> vocab_ht(kHtSize, 0xFFFFFFFFu);

    auto ht_find = [&](const std::vector<uint8_t>& b, uint8_t eow) -> uint32_t {
        uint32_t slot = static_cast<uint32_t>(ClipBpeTokenizer::hash_bytes_eow(b.data(), static_cast<uint32_t>(b.size()), eow)) & kHtMask;
        for (uint32_t p = 0; p < kHtSize; ++p) {
            uint32_t id = vocab_ht[slot];
            if (id == 0xFFFFFFFFu) return 0xFFFFFFFFu;
            if (str_eow[id] == eow && str_len[id] == b.size() &&
                (b.empty() || std::memcmp(str_pool.data() + str_off[id], b.data(), b.size()) == 0)) {
                return id;
            }
            slot = (slot + 1u) & kHtMask;
        }
        return 0xFFFFFFFFu;
    };

    for (uint32_t id = 0; id < vocab_count; ++id) {
        uint32_t slot = static_cast<uint32_t>(ClipBpeTokenizer::hash_bytes_eow(
            tok_bytes[id].data(), static_cast<uint32_t>(tok_bytes[id].size()), str_eow[id])) & kHtMask;
        while (vocab_ht[slot] != 0xFFFFFFFFu) slot = (slot + 1u) & kHtMask;
        vocab_ht[slot] = id;
    }

    // Build merge hash table (131072 slots) from merges.txt
    std::vector<ClipBpeTokenizer::MergeSlot> merge_ht(kHtSize);
    std::memset(merge_ht.data(), 0, merge_ht.size() * sizeof(ClipBpeTokenizer::MergeSlot));
    std::ifstream mifs(merges_path);
    std::string line;
    uint32_t rank = 0;
    uint32_t inserted = 0;
    bool first = true;
    while (std::getline(mifs, line)) {
        if (first) { first = false; if (line.rfind("#version", 0) == 0) continue; }
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string sa = line.substr(0, sp);
        std::string sb = line.substr(sp + 1);
        if (!sb.empty() && sb.back() == '\r') sb.pop_back();
        std::vector<uint8_t> ba, bb, bm;
        uint8_t ea = 0, eb = 0;
        decode_tok(sa, ba, ea);
        decode_tok(sb, bb, eb);
        uint32_t ida = ht_find(ba, ea);
        uint32_t idb = ht_find(bb, eb);
        bm = ba; bm.insert(bm.end(), bb.begin(), bb.end());
        uint32_t idm = ht_find(bm, eb);
        if (ida != 0xFFFFFFFFu && idb != 0xFFFFFFFFu && idm != 0xFFFFFFFFu) {
            uint64_t key = (static_cast<uint64_t>(ida + 1u) << 32) | static_cast<uint64_t>(idb + 1u);
            uint32_t slot = static_cast<uint32_t>(ClipBpeTokenizer::hash_pair_key(key)) & kHtMask;
            while (merge_ht[slot].key != 0ull && merge_ht[slot].key != key) slot = (slot + 1u) & kHtMask;
            if (merge_ht[slot].key == 0ull) {
                merge_ht[slot] = { key, rank, idm };
                ++inserted;
            }
        }
        ++rank;
    }

    std::printf("[CLIP BPE] vocab=%u, merges_inserted=%u (total lines=%u), str_pool=%zu B\n",
                vocab_count, inserted, rank, str_pool.size());

    auto push_aligned = [](std::vector<uint8_t>& out, const void* ptr, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        out.insert(out.end(), p, p + n);
        size_t al = align_up(out.size(), 4);
        if (al > out.size()) out.resize(al, 0);
    };

    std::vector<uint8_t> blob;
    uint32_t hdr[8] = {
        ClipBpeTokenizer::kMagic, vocab_count, inserted, 49406u, 49407u,
        kHtMask, kHtMask, static_cast<uint32_t>(str_pool.size())
    };
    push_aligned(blob, hdr, sizeof(hdr));
    push_aligned(blob, str_off.data(), str_off.size() * sizeof(uint32_t));
    push_aligned(blob, str_len.data(), str_len.size() * sizeof(uint16_t));
    push_aligned(blob, str_eow.data(), str_eow.size() * sizeof(uint8_t));
    push_aligned(blob, str_pool.data(), str_pool.size());
    push_aligned(blob, vocab_ht.data(), vocab_ht.size() * sizeof(uint32_t));
    push_aligned(blob, merge_ht.data(), merge_ht.size() * sizeof(ClipBpeTokenizer::MergeSlot));
    return blob;
}

static std::vector<float> oihw_to_ohwi(const std::vector<float>& src, uint32_t C_out, uint32_t C_in, uint32_t kH, uint32_t kW) {
    uint32_t khw = kH * kW;
    std::vector<float> dst(static_cast<size_t>(C_out) * khw * C_in);
    for (uint32_t o = 0; o < C_out; ++o) {
        for (uint32_t ic = 0; ic < C_in; ++ic) {
            for (uint32_t ky = 0; ky < kH; ++ky) {
                for (uint32_t kx = 0; kx < kW; ++kx) {
                    dst[(static_cast<size_t>(o) * khw + ky * kW + kx) * C_in + ic] =
                        src[((static_cast<size_t>(o) * C_in + ic) * kH + ky) * kW + kx];
                }
            }
        }
    }
    return dst;
}

static std::vector<float> matvec(const std::vector<float>& W, const std::vector<float>& b, const std::vector<float>& x, uint32_t N, uint32_t K) {
    std::vector<float> y(N, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        double acc = b.empty() ? 0.0 : b[n];
        const float* wr = W.data() + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(wr[k]) * x[k];
        y[n] = static_cast<float>(acc);
    }
    return y;
}

static ModelConfig make_sdxs_cfg(DType dt) {
    ModelConfig c{};
    c.magic_cfg = 0x42324943u;
    c.precision = static_cast<uint32_t>(dt == DType::W8A7_PACKED ? PrecisionTier::W8A7_DOT : PrecisionTier::FP32_SIMD);
    c.use_fwht = (dt == DType::W8A7_PACKED) ? 1 : 0;
    c.img_h = 512; c.img_w = 512;
    c.latent_h = 64; c.latent_w = 64; c.latent_c = 4;
    c.default_steps = 1; c.default_cfg = 1; c.default_guidance = 0.0f;
    c.vocab_size = 49408; c.text_max_len = 77; c.text_d_model = 768; c.text_n_heads = 12; c.text_d_ff = 3072; c.text_n_layers = 12;
    c.feature_flags = FEAT_SDXS;
    return c;
}

int main(int argc, char** argv) {
    bool force_fp32 = false;
    std::string raw_dir = "build/sdxs_raw";
    std::string out_dir = "build";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fp32") == 0) force_fp32 = true;
        else if (std::strcmp(argv[i], "--raw") == 0 && i + 1 < argc) raw_dir = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
    }
    const DType main_dt = force_fp32 ? DType::FP32 : DType::W8A7_PACKED;
    const std::string suf = force_fp32 ? "f32" : "w8a7";
    std::printf("=== SDXS-512-DreamShaper Pure C++20 Converter (dtype=%s) ===\n", suf.c_str());

    // 1. Convert CLIP-ViT-L/14 + BPE tokenizer
    {
        auto bpe_blob = build_clip_bpe_blob(raw_dir + "/tokenizer/vocab.json", raw_dir + "/tokenizer/merges.txt");
        SafetensorsFile st;
        if (!st.open(raw_dir + "/text_encoder/model.safetensors")) return 1;
        ModelWriter mw;
        mw.init(make_sdxs_cfg(main_dt));
        mw.add_bytes("clip.bpe", bpe_blob.data(), bpe_blob.size());
        auto tok_emb = st.read_f32("text_model.embeddings.token_embedding.weight");
        if (main_dt == DType::W8A7_PACKED) mw.add_emb_i8("clip.tok_emb", tok_emb.data(), 49408u, 768u);
        else mw.add_f32("clip.tok_emb", tok_emb.data(), 49408u, 768u);
        auto pos_emb = st.read_f32("text_model.embeddings.position_embedding.weight");
        mw.add_f32("clip.pos_emb", pos_emb.data(), 77u, 768u);
        auto lnow = st.read_f32("text_model.final_layer_norm.weight");
        auto lnob = st.read_f32("text_model.final_layer_norm.bias");
        mw.add_f32("clip.ln_out.w", lnow.data(), 768u);
        mw.add_f32("clip.ln_out.b", lnob.data(), 768u);

        for (int l = 0; l < 12; ++l) {
            std::string p = "text_model.encoder.layers." + std::to_string(l) + ".";
            std::string o = "clip.l" + std::to_string(l) + ".";
            auto ln1w = st.read_f32(p + "layer_norm1.weight"), ln1b = st.read_f32(p + "layer_norm1.bias");
            auto ln2w = st.read_f32(p + "layer_norm2.weight"), ln2b = st.read_f32(p + "layer_norm2.bias");
            mw.add_f32((o + "ln1.w").c_str(), ln1w.data(), 768u);
            mw.add_f32((o + "ln1.b").c_str(), ln1b.data(), 768u);
            mw.add_f32((o + "ln2.w").c_str(), ln2w.data(), 768u);
            mw.add_f32((o + "ln2.b").c_str(), ln2b.data(), 768u);

            auto add_lin = [&](const char* sn, const char* dn, uint32_t N, uint32_t K) {
                auto W = st.read_f32(p + sn + ".weight");
                auto B = st.read_f32(p + sn + ".bias");
                mw.add_linear((o + dn).c_str(), W.data(), B.data(), N, K, main_dt, main_dt == DType::W8A7_PACKED, true);
            };
            add_lin("self_attn.q_proj",   "q",   768u, 768u);
            add_lin("self_attn.k_proj",   "k",   768u, 768u);
            add_lin("self_attn.v_proj",   "v",   768u, 768u);
            add_lin("self_attn.out_proj", "o",   768u, 768u);
            add_lin("mlp.fc1",            "fc1", 3072u, 768u);
            add_lin("mlp.fc2",            "fc2", 768u, 3072u);
        }
        std::string outp = out_dir + "/sdxs_clip_" + suf + ".bt2i";
        if (!mw.write_to_file(outp.c_str())) { std::fprintf(stderr, "Write failed: %s\n", outp.c_str()); return 1; }
        std::printf("[OK] %s (params=%.2fM)\n", outp.c_str(), mw.total_params / 1e6);
    }

    // 2. Convert Pruned 3-Stage UNet (pre-folding t=999 into every ResBlock)
    {
        SafetensorsFile st;
        if (!st.open(raw_dir + "/unet/diffusion_pytorch_model.safetensors")) return 1;
        ModelWriter mw;
        mw.init(make_sdxs_cfg(main_dt));

        // Exact diffusers sinusoidal embedding for t=999 (dim=320, flip_sin_to_cos=true, freq_shift=0)
        std::vector<float> t_sin(320, 0.0f);
        for (uint32_t i = 0; i < 160u; ++i) {
            double expv = -std::log(10000.0) * static_cast<double>(i) / 160.0;
            double arg = 999.0 * std::exp(expv);
            t_sin[i] = static_cast<float>(std::cos(arg));
            t_sin[160u + i] = static_cast<float>(std::sin(arg));
        }
        auto te1w = st.read_f32("time_embedding.linear_1.weight");
        auto te1b = st.read_f32("time_embedding.linear_1.bias");
        auto te2w = st.read_f32("time_embedding.linear_2.weight");
        auto te2b = st.read_f32("time_embedding.linear_2.bias");
        auto t1 = matvec(te1w, te1b, t_sin, 1280u, 320u);
        for (float& v : t1) v = math::silu(v);
        auto t_emb = matvec(te2w, te2b, t1, 1280u, 1280u);
        for (float& v : t_emb) v = math::silu(v); // ResnetBlock applies silu(temb) before time_emb_proj

        // conv_in (FP32 since K=36 not % 16), norm_out, conv_out (FP32 since N=4)
        {
            auto w = oihw_to_ohwi(st.read_f32("conv_in.weight"), 320u, 4u, 3u, 3u);
            auto b = st.read_f32("conv_in.bias");
            mw.add_linear("u.conv_in", w.data(), b.data(), 320u, 36u, DType::FP32, false, true);
            auto nw = st.read_f32("conv_norm_out.weight"), nb = st.read_f32("conv_norm_out.bias");
            mw.add_f32("u.norm_out.w", nw.data(), 320u);
            mw.add_f32("u.norm_out.b", nb.data(), 320u);
            auto ow = oihw_to_ohwi(st.read_f32("conv_out.weight"), 4u, 320u, 3u, 3u);
            auto ob = st.read_f32("conv_out.bias");
            mw.add_linear("u.conv_out", ow.data(), ob.data(), 4u, 2880u, DType::FP32, false, false);
        }

        const bool use_fwht = (main_dt == DType::W8A7_PACKED);
        auto add_conv3 = [&](const std::string& src, const std::string& dst, uint32_t Cout, uint32_t Cin) {
            auto w = oihw_to_ohwi(st.read_f32(src + ".weight"), Cout, Cin, 3u, 3u);
            auto b = st.read_f32(src + ".bias");
            mw.add_linear(dst.c_str(), w.data(), b.data(), Cout, 9u * Cin, main_dt, use_fwht, true);
        };
        auto add_lin = [&](const std::string& src, const std::string& dst, uint32_t N, uint32_t K) {
            auto w = st.read_f32(src + ".weight");
            std::vector<float> b;
            const float* bp = nullptr;
            if (st.has(src + ".bias")) { b = st.read_f32(src + ".bias"); bp = b.data(); }
            mw.add_linear(dst.c_str(), w.data(), bp, N, K, main_dt, use_fwht, true);
        };
        auto add_res = [&](const std::string& src, const std::string& dst, uint32_t Cin, uint32_t Cout) {
            auto n1w = st.read_f32(src + ".norm1.weight"), n1b = st.read_f32(src + ".norm1.bias");
            auto n2w = st.read_f32(src + ".norm2.weight"), n2b = st.read_f32(src + ".norm2.bias");
            mw.add_f32((dst + ".n1.w").c_str(), n1w.data(), Cin);
            mw.add_f32((dst + ".n1.b").c_str(), n1b.data(), Cin);
            mw.add_f32((dst + ".n2.w").c_str(), n2w.data(), Cout);
            mw.add_f32((dst + ".n2.b").c_str(), n2b.data(), Cout);
            auto tw = st.read_f32(src + ".time_emb_proj.weight"), tb = st.read_f32(src + ".time_emb_proj.bias");
            auto t_add = matvec(tw, tb, t_emb, Cout, 1280u);
            mw.add_f32((dst + ".t_add").c_str(), t_add.data(), Cout);
            add_conv3(src + ".conv1", dst + ".c1", Cout, Cin);
            add_conv3(src + ".conv2", dst + ".c2", Cout, Cout);
            if (Cin != Cout) add_lin(src + ".conv_shortcut", dst + ".sc", Cout, Cin);
        };
        auto add_attn = [&](const std::string& src, const std::string& dst, uint32_t C) {
            auto gnw = st.read_f32(src + ".norm.weight"), gnb = st.read_f32(src + ".norm.bias");
            mw.add_f32((dst + ".gn.w").c_str(), gnw.data(), C);
            mw.add_f32((dst + ".gn.b").c_str(), gnb.data(), C);
            add_lin(src + ".proj_in",  dst + ".pin",  C, C);
            add_lin(src + ".proj_out", dst + ".pout", C, C);
            std::string tb = src + ".transformer_blocks.0.";
            for (int k = 1; k <= 3; ++k) {
                std::string ns = std::to_string(k);
                auto nw = st.read_f32(tb + "norm" + ns + ".weight"), nb = st.read_f32(tb + "norm" + ns + ".bias");
                mw.add_f32((dst + ".n" + ns + ".w").c_str(), nw.data(), C);
                mw.add_f32((dst + ".n" + ns + ".b").c_str(), nb.data(), C);
            }
            add_lin(tb + "attn1.to_q",     dst + ".a1.q", C, C);
            add_lin(tb + "attn1.to_k",     dst + ".a1.k", C, C);
            add_lin(tb + "attn1.to_v",     dst + ".a1.v", C, C);
            add_lin(tb + "attn1.to_out.0", dst + ".a1.o", C, C);
            add_lin(tb + "attn2.to_q",     dst + ".a2.q", C, C);
            add_lin(tb + "attn2.to_k",     dst + ".a2.k", C, 768u);
            add_lin(tb + "attn2.to_v",     dst + ".a2.v", C, 768u);
            add_lin(tb + "attn2.to_out.0", dst + ".a2.o", C, C);
            add_lin(tb + "ff.net.0.proj",  dst + ".ff0",  8u * C, C);
            add_lin(tb + "ff.net.2",       dst + ".ff2",  C, 4u * C);
        };

        add_res("down_blocks.0.resnets.0", "u.d0.r0", 320u, 320u);
        add_conv3("down_blocks.0.downsamplers.0.conv", "u.d0.ds", 320u, 320u);

        add_res("down_blocks.1.resnets.0", "u.d1.r0", 320u, 640u);
        add_attn("down_blocks.1.attentions.0", "u.d1.a0", 640u);
        add_conv3("down_blocks.1.downsamplers.0.conv", "u.d1.ds", 640u, 640u);

        add_res("down_blocks.2.resnets.0", "u.d2.r0", 640u, 1280u);
        add_attn("down_blocks.2.attentions.0", "u.d2.a0", 1280u);

        add_res("up_blocks.0.resnets.0", "u.u0.r0", 2560u, 1280u);
        add_attn("up_blocks.0.attentions.0", "u.u0.a0", 1280u);
        add_res("up_blocks.0.resnets.1", "u.u0.r1", 1920u, 1280u);
        add_attn("up_blocks.0.attentions.1", "u.u0.a1", 1280u);
        add_conv3("up_blocks.0.upsamplers.0.conv", "u.u0.us", 1280u, 1280u);

        add_res("up_blocks.1.resnets.0", "u.u1.r0", 1920u, 640u);
        add_attn("up_blocks.1.attentions.0", "u.u1.a0", 640u);
        add_res("up_blocks.1.resnets.1", "u.u1.r1", 960u, 640u);
        add_attn("up_blocks.1.attentions.1", "u.u1.a1", 640u);
        add_conv3("up_blocks.1.upsamplers.0.conv", "u.u1.us", 640u, 640u);

        add_res("up_blocks.2.resnets.0", "u.u2.r0", 960u, 320u);
        add_res("up_blocks.2.resnets.1", "u.u2.r1", 640u, 320u);

        std::string outp = out_dir + "/sdxs_unet_" + suf + ".bt2i";
        if (!mw.write_to_file(outp.c_str())) { std::fprintf(stderr, "Write failed: %s\n", outp.c_str()); return 1; }
        std::printf("[OK] %s (params=%.2fM)\n", outp.c_str(), mw.total_params / 1e6);
    }

    // 3. Convert TAESD Decoder (always FP32 — tiny ~4.8 MB!)
    {
        SafetensorsFile st;
        if (!st.open(raw_dir + "/vae/diffusion_pytorch_model.safetensors")) return 1;
        ModelWriter mw;
        mw.init(make_sdxs_cfg(DType::FP32));

        auto add_tc = [&](const std::string& src, const std::string& dst, uint32_t Cout, uint32_t Cin) {
            auto w = oihw_to_ohwi(st.read_f32(src + ".weight"), Cout, Cin, 3u, 3u);
            std::vector<float> b;
            const float* bp = nullptr;
            if (st.has(src + ".bias")) { b = st.read_f32(src + ".bias"); bp = b.data(); }
            mw.add_linear(dst.c_str(), w.data(), bp, Cout, 9u * Cin, DType::FP32, false, (Cout % 8u) == 0u);
        };
        auto add_tb = [&](int idx) {
            std::string s = "decoder.layers." + std::to_string(idx) + ".conv.";
            std::string d = "t.r" + std::to_string(idx) + ".";
            add_tc(s + "0", d + "c0", 64u, 64u);
            add_tc(s + "2", d + "c2", 64u, 64u);
            add_tc(s + "4", d + "c4", 64u, 64u);
        };
        add_tc("decoder.layers.0", "t.l0", 64u, 4u);
        add_tb(2); add_tb(3); add_tb(4);
        add_tc("decoder.layers.6", "t.l6", 64u, 64u);
        add_tb(7); add_tb(8); add_tb(9);
        add_tc("decoder.layers.11", "t.l11", 64u, 64u);
        add_tb(12); add_tb(13); add_tb(14);
        add_tc("decoder.layers.16", "t.l16", 64u, 64u);
        add_tb(17);
        add_tc("decoder.layers.18", "t.l18", 3u, 64u);

        std::string outp = out_dir + "/sdxs_taesd_f32.bt2i";
        if (!mw.write_to_file(outp.c_str())) { std::fprintf(stderr, "Write failed: %s\n", outp.c_str()); return 1; }
        std::printf("[OK] %s (params=%.2fM)\n", outp.c_str(), mw.total_params / 1e6);
    }

    return 0;
}
