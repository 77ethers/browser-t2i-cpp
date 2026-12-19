#pragma once

#include "bt2i/types.hpp"

namespace bt2i {

// 64-byte aligned bump arena with high-water mark tracking (zero malloc during inference).
struct Arena {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    size_t peak = 0;

    void init(void* ptr, size_t cap_bytes) {
        uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t aligned = (p + 63u) & ~static_cast<uintptr_t>(63u);
        size_t lost = static_cast<size_t>(aligned - p);
        base = reinterpret_cast<uint8_t*>(aligned);
        capacity = cap_bytes > lost ? cap_bytes - lost : 0;
        offset = 0;
        peak = 0;
    }

    void reset() {
        offset = 0;
    }

    void reset_peak() {
        peak = offset;
    }

    BT2I_INLINE size_t mark() const { return offset; }

    BT2I_INLINE void restore(size_t m) {
        offset = m;
    }

    BT2I_INLINE void* alloc_bytes(size_t bytes, size_t alignment = 64) {
        size_t off = align_up(offset, alignment);
        if (BT2I_UNLIKELY(off + bytes > capacity)) {
            return nullptr; // Caller checks / surfaces OOM cleanly
        }
        void* ptr = base + off;
        offset = off + bytes;
        if (offset > peak) peak = offset;
        return ptr;
    }

    template <typename T>
    BT2I_INLINE T* alloc(size_t count, size_t alignment = 64) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), alignment));
    }

    template <typename T>
    BT2I_INLINE T* alloc_zero(size_t count, size_t alignment = 64) {
        T* ptr = alloc<T>(count, alignment);
        if (ptr) mem_zero(ptr, count * sizeof(T));
        return ptr;
    }
};

struct ArenaScope {
    Arena& arena;
    size_t saved;
    BT2I_INLINE explicit ArenaScope(Arena& a) : arena(a), saved(a.mark()) {}
    BT2I_INLINE ~ArenaScope() { arena.restore(saved); }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
};

} // namespace bt2i
