#pragma once

#include "bt2i/types.hpp"

namespace bt2i {

constexpr uint32_t BT2I_MAGIC = 0x49325442u; // "BT2I" little-endian
constexpr uint32_t BT2I_VERSION = 1u;

struct alignas(64) FileHeader {
    uint32_t magic;            // BT2I_MAGIC
    uint32_t version;          // BT2I_VERSION
    uint32_t header_bytes;     // 64 + sizeof(ModelConfig) rounded to 64
    uint32_t num_tensors;
    uint64_t table_offset;     // 64B-aligned offset to TensorEntry[num_tensors]
    uint64_t data_offset;      // 64B-aligned offset to raw payload
    uint64_t total_bytes;      // Total file size
    uint64_t total_params;     // Logical parameter count
    uint64_t payload_hash;     // FNV-1a check hash of header+table
    uint32_t flags;            // bit 0: has tokenizer vocab table
    uint32_t reserved;
};

struct TensorEntry {
    uint64_t name_hash;
    uint64_t offset;           // Relative to file start, guaranteed 64B-aligned
    uint64_t byte_size;
    uint32_t dtype;            // DType
    uint32_t ndims;
    uint32_t dims[4];
    uint32_t aux_offset_rel;   // Optional offset inside same tensor blob (e.g. scales / w_sum / bias)
    uint32_t flags;
};

// Zero-copy view into an immutable .bt2i buffer already in Wasm linear memory (or mmap'd).
struct ModelView {
    const uint8_t* base = nullptr;
    size_t total_bytes = 0;
    const FileHeader* header = nullptr;
    const ModelConfig* cfg = nullptr;
    const TensorEntry* entries = nullptr;

    bool bind(const uint8_t* ptr, size_t size) {
        if (!ptr || size < align_up(sizeof(FileHeader) + sizeof(ModelConfig), 64)) {
            return false;
        }
        const auto* h = reinterpret_cast<const FileHeader*>(ptr);
        if (h->magic != BT2I_MAGIC || h->version != BT2I_VERSION) return false;
        if (h->total_bytes > size) return false;
        if (h->num_tensors > MAX_TENSORS) return false;
        size_t table_end = static_cast<size_t>(h->table_offset) +
                           static_cast<size_t>(h->num_tensors) * sizeof(TensorEntry);
        if (table_end > h->total_bytes || h->data_offset > h->total_bytes) return false;

        base = ptr;
        total_bytes = size;
        header = h;
        cfg = reinterpret_cast<const ModelConfig*>(ptr + sizeof(FileHeader));
        entries = reinterpret_cast<const TensorEntry*>(ptr + h->table_offset);
        return true;
    }

    const TensorEntry* find(uint64_t hash) const {
        if (!entries || !header) return nullptr;
        for (uint32_t i = 0; i < header->num_tensors; ++i) {
            if (entries[i].name_hash == hash) return &entries[i];
        }
        return nullptr;
    }

    const TensorEntry* find(const char* name) const {
        return find(fnv1a_64(name));
    }

    const uint8_t* data_ptr(const TensorEntry* e) const {
        return (e && base) ? (base + e->offset) : nullptr;
    }

    const float* f32_ptr(const char* name) const {
        return reinterpret_cast<const float*>(data_ptr(find(name)));
    }
};

// Packed Linear weight descriptor (zero-copy pointers into .bt2i or Arena).
// Computes Y[M, N] = X[M, K] * W^T[N, K] + bias[N]
struct PackedLinear {
    uint32_t N = 0;
    uint32_t K = 0;
    DType dtype = DType::FP32;
    uint32_t fwht = 0;         // 1 if input & weights are Hadamard-rotated
    const float*    w_f32 = nullptr;   // Tier 0/1: [N, K] row-major or [N/8, K, 8] panel
    const float*    w_panel_f32 = nullptr; // Pre-packed panel [N/N_r, K, N_r]
    const int8_t*   w_i8 = nullptr;    // Tier 2: [N/4, K/16, 4, 16]
    const float*    w_scale = nullptr; // Per-output-channel FP32 scale [N]
    const int32_t*  w_sum = nullptr;   // Tier 2: 64 * sum_k w[n,k] [N]
    const uint8_t*  w_tern = nullptr;  // Tier 3: [N/16, K/4, 16] (2 weights/nibble)
    const uint8_t*  w_u4 = nullptr;    // Tier 4: [N, K/2] (2 int4/byte)
    const float*    bias = nullptr;    // Optional [N]
    uint32_t        lr_rank = 0;       // 0 if no SVDQuant residual
    const float*    lr_v = nullptr;    // [lr_rank, K] FP32
    const float*    lr_u_t = nullptr;  // [lr_rank, N] FP32 (transposed for contiguous SIMD FMA)

    // Helper: bind from a serialized tensor blob laid out by pack_linear_blob()
    bool bind_from_entry(const ModelView& mv, const TensorEntry* e, uint32_t expected_N, uint32_t expected_K, uint32_t use_fwht) {
        if (!e) return false;
        N = expected_N;
        K = expected_K;
        fwht = use_fwht;
        dtype = static_cast<DType>(e->dtype);
        w_f32 = nullptr; w_panel_f32 = nullptr; w_i8 = nullptr; w_scale = nullptr;
        w_sum = nullptr; w_tern = nullptr; w_u4 = nullptr; bias = nullptr;
        lr_rank = 0; lr_v = nullptr; lr_u_t = nullptr;
        const uint8_t* p = mv.data_ptr(e);
        if (!p) return false;

        size_t off = 0;
        if (dtype == DType::FP32) {
            w_f32 = reinterpret_cast<const float*>(p);
            off = align_up(static_cast<size_t>(N) * K * sizeof(float), 64);
            // Panel layout immediately follows if flags & 1
            if (e->flags & 1u) {
                w_panel_f32 = reinterpret_cast<const float*>(p + off);
                off += align_up(static_cast<size_t>(N) * K * sizeof(float), 64);
            }
            if (e->flags & 2u) {
                bias = reinterpret_cast<const float*>(p + off);
                off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            }
        } else if (dtype == DType::W8A7_PACKED) {
            w_i8 = reinterpret_cast<const int8_t*>(p);
            off = align_up(static_cast<size_t>(N) * K, 64);
            w_scale = reinterpret_cast<const float*>(p + off);
            off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            w_sum = reinterpret_cast<const int32_t*>(p + off);
            off += align_up(static_cast<size_t>(N) * sizeof(int32_t), 64);
            if (e->flags & 2u) {
                bias = reinterpret_cast<const float*>(p + off);
                off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            }
        } else if (dtype == DType::TERNARY_LUT) {
            w_tern = p;
            off = align_up((static_cast<size_t>(N) * K) / 4u, 64);
            w_scale = reinterpret_cast<const float*>(p + off);
            off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            if (e->flags & 2u) {
                bias = reinterpret_cast<const float*>(p + off);
                off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            }
        } else if (dtype == DType::W4_PACKED) {
            w_u4 = p;
            off = align_up((static_cast<size_t>(N) * K) / 2u, 64);
            w_scale = reinterpret_cast<const float*>(p + off);
            off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            if (e->flags & 2u) {
                bias = reinterpret_cast<const float*>(p + off);
                off += align_up(static_cast<size_t>(N) * sizeof(float), 64);
            }
        } else {
            return false;
        }

        if ((e->flags & 8u) && e->aux_offset_rel > 0u) {
            lr_rank = e->aux_offset_rel;
            lr_v = reinterpret_cast<const float*>(p + off);
            off += align_up(static_cast<size_t>(lr_rank) * K * sizeof(float), 64);
            lr_u_t = reinterpret_cast<const float*>(p + off);
        }
        return true;
    }

    size_t weight_bytes() const {
        size_t base_b = 0;
        if (dtype == DType::FP32) base_b = static_cast<size_t>(N) * K * 4u;
        else if (dtype == DType::W8A7_PACKED) base_b = static_cast<size_t>(N) * K + static_cast<size_t>(N) * 8u;
        else if (dtype == DType::TERNARY_LUT) base_b = (static_cast<size_t>(N) * K) / 4u + static_cast<size_t>(N) * 4u;
        else if (dtype == DType::W4_PACKED) base_b = (static_cast<size_t>(N) * K) / 2u + static_cast<size_t>(N) * 4u;
        if (lr_rank > 0u) base_b += static_cast<size_t>(lr_rank) * (static_cast<size_t>(K) + static_cast<size_t>(N)) * 4u;
        return base_b;
    }
};

} // namespace bt2i
