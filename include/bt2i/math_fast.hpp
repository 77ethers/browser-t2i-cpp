#pragma once

#include "bt2i/types.hpp"

namespace bt2i {
namespace math {

constexpr float kPi      = 3.14159265358979323846f;
constexpr float kHalfPi  = 1.57079632679489661923f;
constexpr float kTwoOverPi = 0.63661977236758134308f;
constexpr float kLn2     = 0.69314718055994530942f;
constexpr float kInvLn2  = 1.44269504088896340736f;
constexpr float kSqrt2   = 1.41421356237309504880f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

BT2I_INLINE float bit_cast_u2f(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

BT2I_INLINE uint32_t bit_cast_f2u(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

BT2I_INLINE float absf(float x) {
    return bit_cast_u2f(bit_cast_f2u(x) & 0x7FFFFFFFu);
}

BT2I_INLINE float minf(float a, float b) { return a < b ? a : b; }
BT2I_INLINE float maxf(float a, float b) { return a > b ? a : b; }
BT2I_INLINE float clampf(float x, float lo, float hi) { return minf(maxf(x, lo), hi); }

BT2I_INLINE int32_t mini(int32_t a, int32_t b) { return a < b ? a : b; }
BT2I_INLINE int32_t maxi(int32_t a, int32_t b) { return a > b ? a : b; }
BT2I_INLINE int32_t clampi(int32_t x, int32_t lo, int32_t hi) { return mini(maxi(x, lo), hi); }

BT2I_INLINE float floorf(float x) {
    int32_t i = static_cast<int32_t>(x);
    return static_cast<float>(i - (x < static_cast<float>(i) ? 1 : 0));
}

BT2I_INLINE float roundf(float x) {
    return floorf(x + (x >= 0.0f ? 0.5f : -0.5f));
}

BT2I_INLINE int32_t round_to_int(float x) {
    return static_cast<int32_t>(x + (x >= 0.0f ? 0.5f : -0.5f));
}

BT2I_INLINE float sqrtf(float x) {
#if BT2I_WASM
    return __builtin_sqrtf(x > 0.0f ? x : 0.0f);
#else
    return __builtin_sqrtf(x > 0.0f ? x : 0.0f);
#endif
}

BT2I_INLINE float rsqrtf(float x) {
    return 1.0f / sqrtf(x);
}

// Fast accurate 2^x (max rel err < 5e-7 across normal float range)
BT2I_INLINE float exp2f(float x) {
    if (x < -126.0f) return 0.0f;
    if (x > 127.0f) return 1.7014118e38f;
    int32_t k = static_cast<int32_t>(floorf(x + 0.5f));
    float f = x - static_cast<float>(k); // in [-0.5, 0.5]
    // 2^f = exp(f * ln(2)) via degree-6 Horner polynomial
    float t = f * kLn2;
    float p = 1.0f + t * (1.0f + t * (0.5f + t * (0.16666667f + t * (0.041666668f +
              t * (0.0083333338f + t * 0.0013888889f)))));
    float pow2k = bit_cast_u2f(static_cast<uint32_t>(k + 127) << 23);
    return p * pow2k;
}

BT2I_INLINE float expf(float x) {
    return exp2f(x * kInvLn2);
}

// Fast accurate log2(x) for x > 0 (max abs/rel err < 1e-6)
BT2I_INLINE float log2f(float x) {
    if (x <= 0.0f) return -126.0f;
    uint32_t ux = bit_cast_f2u(x);
    int32_t e = static_cast<int32_t>((ux >> 23) & 0xFFu) - 127;
    float m = bit_cast_u2f((ux & 0x007FFFFFu) | 0x3F800000u); // [1, 2)
    if (m > kSqrt2) {
        m *= 0.5f;
        e += 1;
    }
    // m in [sqrt(0.5), sqrt(2)], u in [-0.1716, 0.1716]
    float u = (m - 1.0f) / (m + 1.0f);
    float u2 = u * u;
    float ln_m = 2.0f * u * (1.0f + u2 * (0.33333334f + u2 * (0.20000000f +
                 u2 * (0.14285715f + u2 * 0.11111111f))));
    return static_cast<float>(e) + ln_m * kInvLn2;
}

BT2I_INLINE float logf(float x) {
    return log2f(x) * kLn2;
}

// Cody-Waite range-reduced sinf and cosf (max abs err < 5e-7)
BT2I_INLINE void sincosf(float x, float* out_s, float* out_c) {
    // High/low split of pi/2 for accurate reduction
    constexpr float kHalfPiHi = 1.57079625129699707031f;
    constexpr float kHalfPiLo = 7.54978941586159635335e-8f;
    float qf = floorf(x * kTwoOverPi + 0.5f);
    int32_t q = static_cast<int32_t>(qf);
    float r = (x - qf * kHalfPiHi) - qf * kHalfPiLo; // [-pi/4, pi/4]
    float r2 = r * r;
    float s = r * (1.0f + r2 * (-0.1666666716f + r2 * (0.0083333310f +
              r2 * (-0.0001984127f + r2 * 2.7557314e-6f))));
    float c = 1.0f + r2 * (-0.5f + r2 * (0.0416666679f +
              r2 * (-0.0013888889f + r2 * 2.4801587e-5f)));
    switch (q & 3) {
        case 0: *out_s =  s; *out_c =  c; break;
        case 1: *out_s =  c; *out_c = -s; break;
        case 2: *out_s = -s; *out_c = -c; break;
        default:*out_s = -c; *out_c =  s; break;
    }
}

BT2I_INLINE float sinf(float x) { float s, c; sincosf(x, &s, &c); return s; }
BT2I_INLINE float cosf(float x) { float s, c; sincosf(x, &s, &c); return c; }

BT2I_INLINE float tanhf(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    if (x >= 0.0f) {
        float e = expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    } else {
        float e = expf(2.0f * x);
        return (e - 1.0f) / (e + 1.0f);
    }
}

BT2I_INLINE float sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

BT2I_INLINE float silu(float x) {
    return x * sigmoidf(x);
}

BT2I_INLINE float gelu_approx(float x) {
    constexpr float kC = 0.7978845608f; // sqrt(2/pi)
    float u = kC * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

// Deterministic xoshiro256++ PRNG (identical output on native and Wasm32!)
struct Rng {
    uint64_t s[4];

    static BT2I_INLINE uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    static BT2I_INLINE uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    void seed(uint64_t v) {
        s[0] = splitmix64(v);
        s[1] = splitmix64(v);
        s[2] = splitmix64(v);
        s[3] = splitmix64(v);
    }

    uint64_t next_u64() {
        const uint64_t res = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }

    // Uniform float in (0, 1]
    float next_f32() {
        return static_cast<float>((next_u64() >> 40) + 1u) * (1.0f / 16777216.0f);
    }

    // Standard normal N(0, 1) via Box-Muller
    float next_normal() {
        float u1 = next_f32();
        float u2 = next_f32();
        float mag = sqrtf(-2.0f * logf(u1));
        return mag * cosf(2.0f * kPi * u2);
    }

    void fill_normal(float* dst, size_t n, float stddev = 1.0f) {
        size_t i = 0;
        for (; i + 1 < n; i += 2) {
            float u1 = next_f32();
            float u2 = next_f32();
            float mag = sqrtf(-2.0f * logf(u1)) * stddev;
            float s, c;
            sincosf(2.0f * kPi * u2, &s, &c);
            dst[i] = mag * c;
            dst[i + 1] = mag * s;
        }
        if (i < n) {
            dst[i] = next_normal() * stddev;
        }
    }
};

} // namespace math
} // namespace bt2i
