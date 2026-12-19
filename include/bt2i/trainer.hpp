#pragma once

#if BT2I_NATIVE

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "bt2i/types.hpp"
#include "bt2i/math_fast.hpp"
#include "bt2i/kernels.hpp"
#include "bt2i/writer.hpp"

namespace bt2i {
namespace train {

// Lightweight native-only parameter tensor with AdamW state + optional STE quantization
struct Param {
    uint32_t rows = 0, cols = 0; // Linear stored [N=rows, K=cols]
    std::vector<float> w, g, m, v;
    std::vector<float> w_eff; // Forward weight (may be STE-quantized)
    bool use_ternary_ste = false;

    void init(uint32_t r, uint32_t c, float stddev, math::Rng& rng) {
        rows = r; cols = c;
        size_t n = static_cast<size_t>(r) * c;
        w.resize(n); g.assign(n, 0.0f); m.assign(n, 0.0f); v.assign(n, 0.0f);
        w_eff.resize(n);
        if (stddev > 0.0f) rng.fill_normal(w.data(), n, stddev);
        else std::fill(w.begin(), w.end(), 0.0f);
    }

    void init_const(uint32_t r, uint32_t c, float val) {
        rows = r; cols = c;
        size_t n = static_cast<size_t>(r) * c;
        w.assign(n, val); g.assign(n, 0.0f); m.assign(n, 0.0f); v.assign(n, 0.0f);
        w_eff.assign(n, val);
    }

    void zero_grad() { std::fill(g.begin(), g.end(), 0.0f); }

    const float* forward_w() {
        if (!use_ternary_ste) return w.data();
        // BitNet b1.58 per-output-row absmean ternary STE
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wr = w.data() + static_cast<size_t>(r) * cols;
            float* er = w_eff.data() + static_cast<size_t>(r) * cols;
            float sa = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) sa += std::abs(wr[c]);
            float gamma = sa / static_cast<float>(cols);
            if (gamma < 1e-8f) gamma = 1e-8f;
            float inv = 1.0f / gamma;
            for (uint32_t c = 0; c < cols; ++c) {
                float q = std::round(wr[c] * inv);
                if (q > 1.0f) q = 1.0f;
                if (q < -1.0f) q = -1.0f;
                er[c] = q * gamma;
            }
        }
        return w_eff.data();
    }

    void adamw_step(float lr, float wd, float b1, float b2, float eps, uint64_t step, float grad_scale = 1.0f) {
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
        float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
        for (size_t i = 0; i < w.size(); ++i) {
            float gi = g[i] * grad_scale;
            if (!std::isfinite(gi)) gi = 0.0f;
            m[i] = b1 * m[i] + (1.0f - b1) * gi;
            v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
            float mh = m[i] / bc1;
            float vh = v[i] / bc2;
            w[i] *= (1.0f - lr * wd);
            w[i] -= lr * mh / (std::sqrt(vh) + eps);
            g[i] = 0.0f;
        }
    }
};

struct AdamW {
    std::vector<Param*> params;
    uint64_t step_num = 0;
    void add(Param& p) { params.push_back(&p); }
    void zero_grad() { for (auto* p : params) p->zero_grad(); }
    void step(float lr, float wd = 0.01f, float max_norm = 1.0f) {
        ++step_num;
        double sum_sq = 0.0;
        for (auto* p : params)
            for (float gi : p->g) sum_sq += double(gi) * double(gi);
        float norm = static_cast<float>(std::sqrt(sum_sq));
        float gscale = (max_norm > 0.0f && norm > max_norm) ? (max_norm / (norm + 1e-6f)) : 1.0f;
        for (auto* p : params) p->adamw_step(lr, wd, 0.9f, 0.999f, 1e-8f, step_num, gscale);
    }
};

// -----------------------------------------------------------------------------
// Differentiable building blocks (exact match to bt2i inference kernels!)
// -----------------------------------------------------------------------------
struct Linear {
    Param w, b;
    Param lr_v, lr_u_t; // Optional SVDQuant low-rank FP32 residual [r, K] & [r, N]
    uint32_t lr_rank = 0;
    bool has_bias = true;
    uint32_t N = 0, K = 0;

    void init(uint32_t in_k, uint32_t out_n, bool bias, math::Rng& rng, float init_scale = 1.0f) {
        N = out_n; K = in_k; has_bias = bias; lr_rank = 0;
        w.init(N, K, init_scale * math::rsqrtf(static_cast<float>(K)), rng);
        if (has_bias) b.init_const(N, 1, 0.0f);
    }
    void enable_svdquant(uint32_t rank) {
        if (rank == 0u) return;
        std::vector<float> w_base(static_cast<size_t>(N) * K);
        std::vector<float> v_init(static_cast<size_t>(rank) * K);
        std::vector<float> u_init(static_cast<size_t>(rank) * N);
        quant::svdquant_decompose_ternary(w.w.data(), N, K, rank, w_base.data(), v_init.data(), u_init.data(), 2u);
        w.w = std::move(w_base);
        w.use_ternary_ste = true;
        lr_rank = rank;
        lr_v.rows = rank; lr_v.cols = K;
        lr_v.w = std::move(v_init);
        lr_v.g.assign(lr_v.w.size(), 0.0f); lr_v.m.assign(lr_v.w.size(), 0.0f); lr_v.v.assign(lr_v.w.size(), 0.0f);
        lr_v.w_eff.resize(lr_v.w.size());
        lr_u_t.rows = rank; lr_u_t.cols = N;
        lr_u_t.w = std::move(u_init);
        lr_u_t.g.assign(lr_u_t.w.size(), 0.0f); lr_u_t.m.assign(lr_u_t.w.size(), 0.0f); lr_u_t.v.assign(lr_u_t.w.size(), 0.0f);
        lr_u_t.w_eff.resize(lr_u_t.w.size());
    }
    void reg(AdamW& opt) {
        opt.add(w);
        if (has_bias) opt.add(b);
        if (lr_rank > 0u) { opt.add(lr_v); opt.add(lr_u_t); }
    }

    void forward(const float* x, float* y, uint32_t M) {
        const float* wf = w.forward_w();
        const float* bf = has_bias ? b.w.data() : nullptr;
        for (uint32_t m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * K;
            float* yr = y + size_t(m) * N;
            for (uint32_t n = 0; n < N; ++n) {
                const float* wr = wf + size_t(n) * K;
                float s = bf ? bf[n] : 0.0f;
#if defined(__AVX2__)
                __m256 vs = _mm256_setzero_ps();
                uint32_t k = 0;
                for (; k + 8 <= K; k += 8) vs = _mm256_fmadd_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(wr + k), vs);
                s += kernels::hsum_m256(vs);
                for (; k < K; ++k) s += xr[k] * wr[k];
#else
                for (uint32_t k = 0; k < K; ++k) s += xr[k] * wr[k];
#endif
                yr[n] = s;
            }
            if (lr_rank > 0u) {
                for (uint32_t r = 0; r < lr_rank; ++r) {
                    const float* vr = lr_v.w.data() + size_t(r) * K;
                    float tv = 0.0f;
#if defined(__AVX2__)
                    __m256 vs = _mm256_setzero_ps();
                    uint32_t k = 0;
                    for (; k + 8 <= K; k += 8) vs = _mm256_fmadd_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(vr + k), vs);
                    tv = kernels::hsum_m256(vs);
                    for (; k < K; ++k) tv += xr[k] * vr[k];
#else
                    for (uint32_t k = 0; k < K; ++k) tv += xr[k] * vr[k];
#endif
                    const float* ur = lr_u_t.w.data() + size_t(r) * N;
#if defined(__AVX2__)
                    __m256 vt = _mm256_set1_ps(tv);
                    uint32_t n = 0;
                    for (; n + 8 <= N; n += 8) _mm256_storeu_ps(yr + n, _mm256_fmadd_ps(vt, _mm256_loadu_ps(ur + n), _mm256_loadu_ps(yr + n)));
                    for (; n < N; ++n) yr[n] += tv * ur[n];
#else
                    for (uint32_t n = 0; n < N; ++n) yr[n] += tv * ur[n];
#endif
                }
            }
        }
    }

    void backward(const float* x, const float* dy, float* dx, uint32_t M, bool accum_dx = false) {
        if (dx && !accum_dx) std::fill(dx, dx + size_t(M) * K, 0.0f);
        const float* wf = w.use_ternary_ste ? w.w_eff.data() : w.w.data();
        for (uint32_t m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * K;
            const float* dyr = dy + size_t(m) * N;
            float* dxr = dx ? (dx + size_t(m) * K) : nullptr;
            for (uint32_t n = 0; n < N; ++n) {
                float g_val = dyr[n];
                if (has_bias) b.g[n] += g_val;
                float* gw = w.g.data() + size_t(n) * K;
                const float* wr = wf + size_t(n) * K;
#if defined(__AVX2__)
                __m256 vg = _mm256_set1_ps(g_val);
                uint32_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    _mm256_storeu_ps(gw + k, _mm256_fmadd_ps(vg, _mm256_loadu_ps(xr + k), _mm256_loadu_ps(gw + k)));
                    if (dxr) _mm256_storeu_ps(dxr + k, _mm256_fmadd_ps(vg, _mm256_loadu_ps(wr + k), _mm256_loadu_ps(dxr + k)));
                }
                for (; k < K; ++k) {
                    gw[k] += g_val * xr[k];
                    if (dxr) dxr[k] += g_val * wr[k];
                }
#else
                for (uint32_t k = 0; k < K; ++k) {
                    gw[k] += g_val * xr[k];
                    if (dxr) dxr[k] += g_val * wr[k];
                }
#endif
            }
            if (lr_rank > 0u) {
                for (uint32_t r = 0; r < lr_rank; ++r) {
                    const float* vr = lr_v.w.data() + size_t(r) * K;
                    const float* ur = lr_u_t.w.data() + size_t(r) * N;
                    float* gvr = lr_v.g.data() + size_t(r) * K;
                    float* gur = lr_u_t.g.data() + size_t(r) * N;
                    float tv = 0.0f, dt = 0.0f;
#if defined(__AVX2__)
                    __m256 vt_acc = _mm256_setzero_ps();
                    uint32_t k = 0;
                    for (; k + 8 <= K; k += 8) vt_acc = _mm256_fmadd_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(vr + k), vt_acc);
                    tv = kernels::hsum_m256(vt_acc);
                    for (; k < K; ++k) tv += xr[k] * vr[k];
                    __m256 vdt_acc = _mm256_setzero_ps();
                    __m256 vtv = _mm256_set1_ps(tv);
                    uint32_t n = 0;
                    for (; n + 8 <= N; n += 8) {
                        __m256 d = _mm256_loadu_ps(dyr + n);
                        __m256 u = _mm256_loadu_ps(ur + n);
                        vdt_acc = _mm256_fmadd_ps(d, u, vdt_acc);
                        _mm256_storeu_ps(gur + n, _mm256_fmadd_ps(vtv, d, _mm256_loadu_ps(gur + n)));
                    }
                    dt = kernels::hsum_m256(vdt_acc);
                    for (; n < N; ++n) { dt += dyr[n] * ur[n]; gur[n] += tv * dyr[n]; }
                    __m256 vdt = _mm256_set1_ps(dt);
                    k = 0;
                    for (; k + 8 <= K; k += 8) {
                        _mm256_storeu_ps(gvr + k, _mm256_fmadd_ps(vdt, _mm256_loadu_ps(xr + k), _mm256_loadu_ps(gvr + k)));
                        if (dxr) _mm256_storeu_ps(dxr + k, _mm256_fmadd_ps(vdt, _mm256_loadu_ps(vr + k), _mm256_loadu_ps(dxr + k)));
                    }
                    for (; k < K; ++k) {
                        gvr[k] += dt * xr[k];
                        if (dxr) dxr[k] += dt * vr[k];
                    }
#else
                    for (uint32_t k = 0; k < K; ++k) tv += xr[k] * vr[k];
                    for (uint32_t n = 0; n < N; ++n) { dt += dyr[n] * ur[n]; gur[n] += tv * dyr[n]; }
                    for (uint32_t k = 0; k < K; ++k) {
                        gvr[k] += dt * xr[k];
                        if (dxr) dxr[k] += dt * vr[k];
                    }
#endif
                }
            }
        }
    }
};

// SiLU forward & backward
inline void silu_fwd(const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] = math::silu(x[i]);
}
inline void silu_bwd(const float* x, const float* dy, float* dx, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = math::sigmoidf(x[i]);
        dx[i] = dy[i] * (s * (1.0f + x[i] * (1.0f - s)));
    }
}

// SwiGLU: out = silu(g) * u
inline void swiglu_fwd(const float* g, const float* u, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = math::silu(g[i]) * u[i];
}
inline void swiglu_bwd(const float* g, const float* u, const float* dout, float* dg, float* du, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = math::sigmoidf(g[i]);
        float si = g[i] * s;
        float dsi = s * (1.0f + g[i] * (1.0f - s));
        du[i] = dout[i] * si;
        dg[i] = dout[i] * u[i] * dsi;
    }
}

// RMSNorm fwd/bwd
inline void rmsnorm_fwd(const float* x, const float* gamma, float* y, float* inv_rms_out, uint32_t M, uint32_t D, float eps = 1e-6f) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * D;
        float* yr = y + size_t(m) * D;
        float ss = 0.0f;
        for (uint32_t d = 0; d < D; ++d) ss += xr[d] * xr[d];
        float inv = math::rsqrtf(ss / float(D) + eps);
        inv_rms_out[m] = inv;
        for (uint32_t d = 0; d < D; ++d) yr[d] = xr[d] * inv * (gamma ? gamma[d] : 1.0f);
    }
}
inline void rmsnorm_bwd(const float* x, const float* gamma, const float* inv_rms, const float* dy,
                        float* dx, float* dgamma, uint32_t M, uint32_t D, bool accum_dx = false) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * D;
        const float* dyr = dy + size_t(m) * D;
        float* dxr = dx + size_t(m) * D;
        float inv = inv_rms[m];
        float inv3 = inv * inv * inv;
        float dot = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            float g = gamma ? gamma[d] : 1.0f;
            if (dgamma) dgamma[d] += dyr[d] * xr[d] * inv;
            dot += dyr[d] * g * xr[d];
        }
        float coeff = dot * inv3 / float(D);
        for (uint32_t d = 0; d < D; ++d) {
            float g = gamma ? gamma[d] : 1.0f;
            float val = dyr[d] * g * inv - xr[d] * coeff;
            dxr[d] = accum_dx ? (dxr[d] + val) : val;
        }
    }
}

// AdaLN-RMSNorm: y = (x * inv_rms) * (1 + scale) + shift
inline void adaln_norm_fwd(const float* x, const float* shift, const float* scale,
                           float* y, float* inv_rms, uint32_t M, uint32_t D, float eps = 1e-6f) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * D;
        float* yr = y + size_t(m) * D;
        float ss = 0.0f;
        for (uint32_t d = 0; d < D; ++d) ss += xr[d] * xr[d];
        float inv = math::rsqrtf(ss / float(D) + eps);
        inv_rms[m] = inv;
        for (uint32_t d = 0; d < D; ++d) yr[d] = (xr[d] * inv) * (1.0f + scale[d]) + shift[d];
    }
}
inline void adaln_norm_bwd(const float* x, const float* scale, const float* inv_rms, const float* dy,
                           float* dx, float* dshift, float* dscale, uint32_t M, uint32_t D, bool accum_dx = false) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xr = x + size_t(m) * D;
        const float* dyr = dy + size_t(m) * D;
        float* dxr = dx + size_t(m) * D;
        float inv = inv_rms[m];
        float inv3 = inv * inv * inv;
        float dot = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            float xn = xr[d] * inv;
            dshift[d] += dyr[d];
            dscale[d] += dyr[d] * xn;
            dot += dyr[d] * (1.0f + scale[d]) * xr[d];
        }
        float coeff = dot * inv3 / float(D);
        for (uint32_t d = 0; d < D; ++d) {
            float val = dyr[d] * (1.0f + scale[d]) * inv - xr[d] * coeff;
            dxr[d] = accum_dx ? (dxr[d] + val) : val;
        }
    }
}

// RoPE-2D fwd & bwd (exact transpose rotation!)
inline void rope_2d_bwd(float* dT, uint32_t H, uint32_t W, uint32_t n_heads, uint32_t head_dim) {
    uint32_t half = head_dim / 2u, qtr = half / 2u;
    uint32_t D = n_heads * head_dim;
    float freqs[64];
    for (uint32_t i = 0; i < qtr; ++i)
        freqs[i] = math::exp2f(-13.287712f * (float(i) / float(qtr)));
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            float* tp = dT + size_t(y * W + x) * D;
            for (uint32_t h = 0; h < n_heads; ++h) {
                float* v = tp + h * head_dim;
                for (uint32_t i = 0; i < qtr; ++i) {
                    float s, c; math::sincosf(float(y) * freqs[i], &s, &c);
                    float da = v[2*i], db = v[2*i+1];
                    v[2*i] = da * c + db * s;
                    v[2*i+1] = -da * s + db * c;
                }
                for (uint32_t i = 0; i < qtr; ++i) {
                    float s, c; math::sincosf(float(x) * freqs[i], &s, &c);
                    float da = v[half + 2*i], db = v[half + 2*i+1];
                    v[half + 2*i] = da * c + db * s;
                    v[half + 2*i+1] = -da * s + db * c;
                }
            }
        }
    }
}

// Multi-Head Attention fwd & bwd (stores probs [nh, Nq, Nk])
inline void mha_fwd(const float* Q, const float* K, const float* V, float* O, float* probs,
                    uint32_t Nq, uint32_t Nk, uint32_t nh, uint32_t hd) {
    uint32_t D = nh * hd;
    float sc = math::rsqrtf(float(hd));
    for (uint32_t h = 0; h < nh; ++h) {
        uint32_t off = h * hd;
        float* ph = probs + size_t(h) * Nq * Nk;
        for (uint32_t i = 0; i < Nq; ++i) {
            const float* q = Q + size_t(i) * D + off;
            float* pr = ph + size_t(i) * Nk;
            float mx = -1e30f;
            for (uint32_t j = 0; j < Nk; ++j) {
                const float* k = K + size_t(j) * D + off;
                float s = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) s += q[d] * k[d];
                s *= sc; pr[j] = s; if (s > mx) mx = s;
            }
            float l = 0.0f;
            for (uint32_t j = 0; j < Nk; ++j) { pr[j] = math::expf(pr[j] - mx); l += pr[j]; }
            float il = 1.0f / l;
            for (uint32_t j = 0; j < Nk; ++j) pr[j] *= il;
            float* o = O + size_t(i) * D + off;
            for (uint32_t d = 0; d < hd; ++d) o[d] = 0.0f;
            for (uint32_t j = 0; j < Nk; ++j) {
                const float* v = V + size_t(j) * D + off;
                float p = pr[j];
                for (uint32_t d = 0; d < hd; ++d) o[d] += p * v[d];
            }
        }
    }
}

inline void mha_bwd(const float* Q, const float* K, const float* V, const float* probs,
                    const float* dO, float* dQ, float* dK, float* dV,
                    uint32_t Nq, uint32_t Nk, uint32_t nh, uint32_t hd) {
    uint32_t D = nh * hd;
    std::fill(dQ, dQ + size_t(Nq) * D, 0.0f);
    std::fill(dK, dK + size_t(Nk) * D, 0.0f);
    std::fill(dV, dV + size_t(Nk) * D, 0.0f);
    float sc = math::rsqrtf(float(hd));
    std::vector<float> dp(Nk), ds(Nk);

    for (uint32_t h = 0; h < nh; ++h) {
        uint32_t off = h * hd;
        const float* ph = probs + size_t(h) * Nq * Nk;
        for (uint32_t i = 0; i < Nq; ++i) {
            const float* pr = ph + size_t(i) * Nk;
            const float* dor = dO + size_t(i) * D + off;
            float dot_p_dp = 0.0f;
            for (uint32_t j = 0; j < Nk; ++j) {
                const float* v = V + size_t(j) * D + off;
                float* dv = dV + size_t(j) * D + off;
                float d = 0.0f;
                for (uint32_t c = 0; c < hd; ++c) {
                    d += dor[c] * v[c];
                    dv[c] += pr[j] * dor[c];
                }
                dp[j] = d;
                dot_p_dp += pr[j] * d;
            }
            for (uint32_t j = 0; j < Nk; ++j) ds[j] = pr[j] * (dp[j] - dot_p_dp) * sc;
            const float* q = Q + size_t(i) * D + off;
            float* dq = dQ + size_t(i) * D + off;
            for (uint32_t j = 0; j < Nk; ++j) {
                const float* k = K + size_t(j) * D + off;
                float* dk = dK + size_t(j) * D + off;
                float g = ds[j];
                for (uint32_t c = 0; c < hd; ++c) {
                    dq[c] += g * k[c];
                    dk[c] += g * q[c];
                }
            }
        }
    }
}

// DW3x3 pure & residual forward/backward (AVX2-accelerated over channels)
inline void dw3x3_fwd(const float* x, const float* w, const float* b, float* y, uint32_t H, uint32_t W, uint32_t C) {
    kernels::depthwise_conv3x3_nhwc(x, w, b, y, H, W, C, false);
}
inline void dw3x3_bwd(const float* x, const float* w, const float* dy, float* dx, float* dw, float* db, uint32_t H, uint32_t W, uint32_t C, bool accum_dx = false) {
    if (!accum_dx) std::fill(dx, dx + size_t(H) * W * C, 0.0f);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x0 = 0; x0 < W; ++x0) {
            const float* dyr = dy + (size_t(y) * W + x0) * C;
            uint32_t c = 0;
#if defined(__AVX2__)
            for (; c + 8 <= C; c += 8) _mm256_storeu_ps(db + c, _mm256_add_ps(_mm256_loadu_ps(db + c), _mm256_loadu_ps(dyr + c)));
#endif
            for (; c < C; ++c) db[c] += dyr[c];
            for (int32_t ky = -1; ky <= 1; ++ky) {
                int32_t iy = int32_t(y) + ky;
                if (iy < 0 || iy >= int32_t(H)) continue;
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    int32_t ix = int32_t(x0) + kx;
                    if (ix < 0 || ix >= int32_t(W)) continue;
                    uint32_t kidx = uint32_t((ky + 1) * 3 + (kx + 1));
                    const float* xr = x + (size_t(iy) * W + ix) * C;
                    float* dxr = dx + (size_t(iy) * W + ix) * C;
                    const float* wr = w + size_t(kidx) * C;
                    float* dwr = dw + size_t(kidx) * C;
                    c = 0;
#if defined(__AVX2__)
                    for (; c + 8 <= C; c += 8) {
                        __m256 gd = _mm256_loadu_ps(dyr + c);
                        _mm256_storeu_ps(dwr + c, _mm256_fmadd_ps(gd, _mm256_loadu_ps(xr + c), _mm256_loadu_ps(dwr + c)));
                        _mm256_storeu_ps(dxr + c, _mm256_fmadd_ps(gd, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(dxr + c)));
                    }
#endif
                    for (; c < C; ++c) {
                        dwr[c] += dyr[c] * xr[c];
                        dxr[c] += dyr[c] * wr[c];
                    }
                }
            }
        }
    }
}
inline void dw3x3_res_fwd(const float* x, const float* w, const float* b, float* y, uint32_t H, uint32_t W, uint32_t C) {
    kernels::depthwise_conv3x3_nhwc(x, w, b, y, H, W, C, false);
    kernels::residual_add(y, x, H * W * C);
}
inline void dw3x3_res_bwd(const float* x, const float* w, const float* dy, float* dx, float* dw, float* db, uint32_t H, uint32_t W, uint32_t C) {
    std::memcpy(dx, dy, size_t(H) * W * C * sizeof(float)); // identity skip
    dw3x3_bwd(x, w, dy, dx, dw, db, H, W, C, true);
}

// PixelShuffle 2x2 fwd/bwd & Space-to-Depth 2x2 fwd/bwd (exact transposes of each other!)
inline void pixel_shuffle_2x_bwd(const float* dy, float* dx, uint32_t H, uint32_t W, uint32_t C_out) {
    uint32_t C_in = C_out * 4u, W_out = W * 2u;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            float* d = dx + (size_t(y) * W + x) * C_in;
            std::memcpy(d + 0*C_out, dy + (size_t(2*y+0)*W_out + (2*x+0))*C_out, C_out * sizeof(float));
            std::memcpy(d + 1*C_out, dy + (size_t(2*y+0)*W_out + (2*x+1))*C_out, C_out * sizeof(float));
            std::memcpy(d + 2*C_out, dy + (size_t(2*y+1)*W_out + (2*x+0))*C_out, C_out * sizeof(float));
            std::memcpy(d + 3*C_out, dy + (size_t(2*y+1)*W_out + (2*x+1))*C_out, C_out * sizeof(float));
        }
}
inline void space_to_depth_2x_fwd(const float* x, float* y, uint32_t H_out, uint32_t W_out, uint32_t C_in) {
    pixel_shuffle_2x_bwd(x, y, H_out, W_out, C_in);
}
inline void space_to_depth_2x_bwd(const float* dy, float* dx, uint32_t H_out, uint32_t W_out, uint32_t C_in) {
    kernels::pixel_shuffle_2x_nhwc(dy, dx, H_out, W_out, C_in);
}

// RGB 3x3 Conv (W[3, 9, C_in], b[3]) fwd & bwd (AVX2-accelerated)
inline void conv3x3_rgb_fwd(const float* x, const float* w, const float* b, float* y, uint32_t H, uint32_t W, uint32_t Cin) {
    for (uint32_t yy = 0; yy < H; ++yy)
        for (uint32_t xx = 0; xx < W; ++xx) {
            float rgb[3] = { b[0], b[1], b[2] };
            for (int32_t ky = -1; ky <= 1; ++ky) {
                int32_t iy = int32_t(yy) + ky;
                if (iy < 0 || iy >= int32_t(H)) continue;
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    int32_t ix = int32_t(xx) + kx;
                    if (ix < 0 || ix >= int32_t(W)) continue;
                    const float* in = x + (size_t(iy) * W + ix) * Cin;
                    uint32_t kidx = uint32_t((ky + 1) * 3 + (kx + 1));
                    for (uint32_t oc = 0; oc < 3; ++oc) {
                        const float* wr = w + (size_t(oc) * 9 + kidx) * Cin;
                        uint32_t c = 0;
#if defined(__AVX2__)
                        __m256 vs = _mm256_setzero_ps();
                        for (; c + 8 <= Cin; c += 8) vs = _mm256_fmadd_ps(_mm256_loadu_ps(in + c), _mm256_loadu_ps(wr + c), vs);
                        rgb[oc] += kernels::hsum_m256(vs);
#endif
                        for (; c < Cin; ++c) rgb[oc] += in[c] * wr[c];
                    }
                }
            }
            float* o = y + (size_t(yy) * W + xx) * 3;
            o[0] = rgb[0]; o[1] = rgb[1]; o[2] = rgb[2];
        }
}
inline void conv3x3_rgb_bwd(const float* x, const float* w, const float* dy, float* dx, float* dw, float* db, uint32_t H, uint32_t W, uint32_t Cin) {
    std::fill(dx, dx + size_t(H) * W * Cin, 0.0f);
    for (uint32_t yy = 0; yy < H; ++yy)
        for (uint32_t xx = 0; xx < W; ++xx) {
            const float* dyr = dy + (size_t(yy) * W + xx) * 3;
            db[0] += dyr[0]; db[1] += dyr[1]; db[2] += dyr[2];
            for (int32_t ky = -1; ky <= 1; ++ky) {
                int32_t iy = int32_t(yy) + ky;
                if (iy < 0 || iy >= int32_t(H)) continue;
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    int32_t ix = int32_t(xx) + kx;
                    if (ix < 0 || ix >= int32_t(W)) continue;
                    const float* in = x + (size_t(iy) * W + ix) * Cin;
                    float* dxi = dx + (size_t(iy) * W + ix) * Cin;
                    uint32_t kidx = uint32_t((ky + 1) * 3 + (kx + 1));
                    for (uint32_t oc = 0; oc < 3; ++oc) {
                        const float* wr = w + (size_t(oc) * 9 + kidx) * Cin;
                        float* dwr = dw + (size_t(oc) * 9 + kidx) * Cin;
                        float g = dyr[oc];
                        uint32_t c = 0;
#if defined(__AVX2__)
                        __m256 vg = _mm256_set1_ps(g);
                        for (; c + 8 <= Cin; c += 8) {
                            _mm256_storeu_ps(dwr + c, _mm256_fmadd_ps(vg, _mm256_loadu_ps(in + c), _mm256_loadu_ps(dwr + c)));
                            _mm256_storeu_ps(dxi + c, _mm256_fmadd_ps(vg, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(dxi + c)));
                        }
#endif
                        for (; c < Cin; ++c) {
                            dwr[c] += g * in[c];
                            dxi[c] += g * wr[c];
                        }
                    }
                }
            }
        }
}

// -----------------------------------------------------------------------------
// Trainable Autoencoder v2: Dynamic S<=4 stages + optional ConvNeXt refine blocks
// + Charbonnier Edge/Gradient Loss (exact match to bt2i::TinyDecoder v2!)
// -----------------------------------------------------------------------------
struct TrainableAutoencoder {
    ModelConfig cfg;
    uint32_t S = 3;
    bool has_refine = false;

    // Encoder: s2d(2x2) -> PW -> SiLU -> DW3x3_res -> [optional ConvNeXt refine] (S stages) -> head
    Linear enc_pw[4];
    Param  enc_dw_w[4], enc_dw_b[4];
    Param  enc_ref_dw_w[4], enc_ref_dw_b[4];
    Linear enc_ref_pw1[4], enc_ref_pw2[4];
    Linear enc_head;

    // Decoder (exact bt2i TinyDecoder layout!)
    Linear dec_stem;
    Param  dec_ref_dw_w[4], dec_ref_dw_b[4];
    Linear dec_ref_pw1[4], dec_ref_pw2[4];
    Param  dec_dw_w[4], dec_dw_b[4];
    Linear dec_pw[4];
    Param  dec_rgb_w, dec_rgb_b;

    void init(const ModelConfig& c, math::Rng& rng) {
        cfg = c;
        S = c.dec_num_stages;
        has_refine = (c.dec_blocks_per_stage >= 2u);
        uint32_t enc_in_c = 3;
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t cout = cfg.dec_stage_ch[S - 1u - s];
            enc_pw[s].init(enc_in_c * 4u, cout, true, rng);
            enc_dw_w[s].init(9, cout, 0.05f, rng);
            enc_dw_b[s].init_const(cout, 1, 0.0f);
            if (has_refine) {
                enc_ref_dw_w[s].init(9, cout, 0.05f, rng);
                enc_ref_dw_b[s].init_const(cout, 1, 0.0f);
                enc_ref_pw1[s].init(cout, 2u * cout, true, rng);
                enc_ref_pw2[s].init(2u * cout, cout, true, rng, 0.2f);
            }
            enc_in_c = cout;
        }
        enc_head.init(enc_in_c, cfg.latent_c, true, rng);

        dec_stem.init(cfg.dec_in_ch, cfg.dec_stage_ch[0], true, rng);
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t cin = cfg.dec_stage_ch[s], cout = cfg.dec_stage_ch[s + 1];
            if (has_refine) {
                dec_ref_dw_w[s].init(9, cin, 0.05f, rng);
                dec_ref_dw_b[s].init_const(cin, 1, 0.0f);
                dec_ref_pw1[s].init(cin, 2u * cin, true, rng);
                dec_ref_pw2[s].init(2u * cin, cin, true, rng, 0.2f);
            }
            dec_dw_w[s].init(9, cin, 0.05f, rng);
            dec_dw_b[s].init_const(cin, 1, 0.0f);
            dec_pw[s].init(cin, 4u * cout, true, rng);
        }
        uint32_t cf = cfg.dec_stage_ch[S];
        dec_rgb_w.init(3 * 9, cf, 0.05f, rng);
        dec_rgb_b.init_const(3, 1, 0.0f);
    }

    void reg(AdamW& opt) {
        for (uint32_t s = 0; s < S; ++s) {
            enc_pw[s].reg(opt); opt.add(enc_dw_w[s]); opt.add(enc_dw_b[s]);
            if (has_refine) {
                opt.add(enc_ref_dw_w[s]); opt.add(enc_ref_dw_b[s]);
                enc_ref_pw1[s].reg(opt); enc_ref_pw2[s].reg(opt);
            }
        }
        enc_head.reg(opt);
        dec_stem.reg(opt);
        for (uint32_t s = 0; s < S; ++s) {
            if (has_refine) {
                opt.add(dec_ref_dw_w[s]); opt.add(dec_ref_dw_b[s]);
                dec_ref_pw1[s].reg(opt); dec_ref_pw2[s].reg(opt);
            }
            opt.add(dec_dw_w[s]); opt.add(dec_dw_b[s]); dec_pw[s].reg(opt);
        }
        opt.add(dec_rgb_w); opt.add(dec_rgb_b);
    }

    struct Cache {
        std::vector<float> e_s2d[4], e_pw[4], e_act[4], e_dw[4];
        std::vector<float> e_rdw[4], e_rp1[4], e_ra[4], e_rout[4], z;
        std::vector<float> d_stem, d_sact;
        std::vector<float> d_rdw[4], d_rp1[4], d_ra[4], d_rout[4];
        std::vector<float> d_dw[4], d_pw[4], d_pact[4], d_up[4], rgb;
    };

    void encode(const float* img_f32, float* z_out, Cache& c) {
        uint32_t H = cfg.img_h, W = cfg.img_w, C = 3;
        const float* cur = img_f32;
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t Ho = H / 2u, Wo = W / 2u, Co = cfg.dec_stage_ch[S - 1u - s];
            c.e_s2d[s].resize(size_t(Ho) * Wo * C * 4u);
            space_to_depth_2x_fwd(cur, c.e_s2d[s].data(), Ho, Wo, C);
            c.e_pw[s].resize(size_t(Ho) * Wo * Co);
            enc_pw[s].forward(c.e_s2d[s].data(), c.e_pw[s].data(), Ho * Wo);
            c.e_act[s].resize(c.e_pw[s].size());
            silu_fwd(c.e_pw[s].data(), c.e_act[s].data(), c.e_pw[s].size());
            c.e_dw[s].resize(c.e_act[s].size());
            dw3x3_res_fwd(c.e_act[s].data(), enc_dw_w[s].w.data(), enc_dw_b[s].w.data(), c.e_dw[s].data(), Ho, Wo, Co);
            cur = c.e_dw[s].data();
            if (has_refine) {
                c.e_rdw[s].resize(c.e_dw[s].size());
                dw3x3_fwd(cur, enc_ref_dw_w[s].w.data(), enc_ref_dw_b[s].w.data(), c.e_rdw[s].data(), Ho, Wo, Co);
                c.e_rp1[s].resize(size_t(Ho) * Wo * 2u * Co);
                enc_ref_pw1[s].forward(c.e_rdw[s].data(), c.e_rp1[s].data(), Ho * Wo);
                c.e_ra[s].resize(c.e_rp1[s].size());
                silu_fwd(c.e_rp1[s].data(), c.e_ra[s].data(), c.e_rp1[s].size());
                c.e_rout[s].resize(c.e_dw[s].size());
                enc_ref_pw2[s].forward(c.e_ra[s].data(), c.e_rout[s].data(), Ho * Wo);
                kernels::residual_add(c.e_rout[s].data(), cur, Ho * Wo * Co);
                cur = c.e_rout[s].data();
            }
            H = Ho; W = Wo; C = Co;
        }
        c.z.resize(size_t(H) * W * cfg.latent_c);
        enc_head.forward(cur, c.z.data(), H * W);
        std::memcpy(z_out, c.z.data(), c.z.size() * sizeof(float));
    }

    void decode(const float* z, float* rgb_out, Cache& c) {
        uint32_t H = cfg.latent_h, W = cfg.latent_w, C = cfg.dec_stage_ch[0];
        c.d_stem.resize(size_t(H) * W * C);
        dec_stem.forward(z, c.d_stem.data(), H * W);
        c.d_sact.resize(c.d_stem.size());
        silu_fwd(c.d_stem.data(), c.d_sact.data(), c.d_stem.size());
        const float* cur = c.d_sact.data();
        for (uint32_t s = 0; s < S; ++s) {
            if (has_refine) {
                c.d_rdw[s].resize(size_t(H) * W * C);
                dw3x3_fwd(cur, dec_ref_dw_w[s].w.data(), dec_ref_dw_b[s].w.data(), c.d_rdw[s].data(), H, W, C);
                c.d_rp1[s].resize(size_t(H) * W * 2u * C);
                dec_ref_pw1[s].forward(c.d_rdw[s].data(), c.d_rp1[s].data(), H * W);
                c.d_ra[s].resize(c.d_rp1[s].size());
                silu_fwd(c.d_rp1[s].data(), c.d_ra[s].data(), c.d_rp1[s].size());
                c.d_rout[s].resize(size_t(H) * W * C);
                dec_ref_pw2[s].forward(c.d_ra[s].data(), c.d_rout[s].data(), H * W);
                kernels::residual_add(c.d_rout[s].data(), cur, H * W * C);
                cur = c.d_rout[s].data();
            }
            uint32_t Cout = cfg.dec_stage_ch[s + 1];
            c.d_dw[s].resize(size_t(H) * W * C);
            dw3x3_res_fwd(cur, dec_dw_w[s].w.data(), dec_dw_b[s].w.data(), c.d_dw[s].data(), H, W, C);
            c.d_pw[s].resize(size_t(H) * W * 4u * Cout);
            dec_pw[s].forward(c.d_dw[s].data(), c.d_pw[s].data(), H * W);
            c.d_pact[s].resize(c.d_pw[s].size());
            silu_fwd(c.d_pw[s].data(), c.d_pact[s].data(), c.d_pw[s].size());
            c.d_up[s].resize(size_t(H * 2u) * (W * 2u) * Cout);
            kernels::pixel_shuffle_2x_nhwc(c.d_pact[s].data(), c.d_up[s].data(), H, W, Cout);
            cur = c.d_up[s].data();
            H *= 2u; W *= 2u; C = Cout;
        }
        c.rgb.resize(size_t(H) * W * 3u);
        conv3x3_rgb_fwd(cur, dec_rgb_w.w.data(), dec_rgb_b.w.data(), c.rgb.data(), H, W, C);
        std::memcpy(rgb_out, c.rgb.data(), c.rgb.size() * sizeof(float));
    }

    // Returns MSE loss; backprops MSE + 0.15*L1 + 0.35*(gx+gy) Charbonnier edge loss!
    float step_loss_bwd(const float* img_f32, float loss_scale, Cache& c) {
        const uint32_t W_img = cfg.img_w, H_img = cfg.img_h;
        size_t n_pix = size_t(H_img) * W_img * 3u;
        std::vector<float> z(size_t(cfg.latent_h) * cfg.latent_w * cfg.latent_c);
        std::vector<float> rgb(n_pix), drgb(n_pix);
        encode(img_f32, z.data(), c);
        decode(z.data(), rgb.data(), c);

        float mse = 0.0f;
        float inv_np = 1.0f / float(n_pix);
        for (size_t i = 0; i < n_pix; ++i) {
            float diff = rgb[i] - img_f32[i];
            mse += diff * diff;
            float l1g = diff > 0.0f ? 1.0f : (diff < 0.0f ? -1.0f : 0.0f);
            drgb[i] = loss_scale * inv_np * (2.0f * diff + 0.15f * l1g);
        }
        mse *= inv_np;

        // Charbonnier edge/gradient loss (sharpens object edges, rooflines, sailboat mast!)
        const float gw = loss_scale * 0.35f * inv_np;
        for (uint32_t y = 0; y < H_img; ++y) {
            for (uint32_t x = 0; x + 1u < W_img; ++x) {
                size_t p0 = (size_t(y) * W_img + x) * 3u;
                size_t p1 = p0 + 3u;
                for (uint32_t ch = 0; ch < 3u; ++ch) {
                    float dg = (rgb[p1 + ch] - rgb[p0 + ch]) - (img_f32[p1 + ch] - img_f32[p0 + ch]);
                    float g = gw * (dg / std::sqrt(dg * dg + 1e-4f));
                    drgb[p1 + ch] += g; drgb[p0 + ch] -= g;
                }
            }
        }
        for (uint32_t y = 0; y + 1u < H_img; ++y) {
            for (uint32_t x = 0; x < W_img; ++x) {
                size_t p0 = (size_t(y) * W_img + x) * 3u;
                size_t p1 = p0 + size_t(W_img) * 3u;
                for (uint32_t ch = 0; ch < 3u; ++ch) {
                    float dg = (rgb[p1 + ch] - rgb[p0 + ch]) - (img_f32[p1 + ch] - img_f32[p0 + ch]);
                    float g = gw * (dg / std::sqrt(dg * dg + 1e-4f));
                    drgb[p1 + ch] += g; drgb[p0 + ch] -= g;
                }
            }
        }

        // Decoder backward
        std::vector<float> dcur(c.d_up[S - 1u].size());
        conv3x3_rgb_bwd(c.d_up[S - 1u].data(), dec_rgb_w.w.data(), drgb.data(), dcur.data(),
                        dec_rgb_w.g.data(), dec_rgb_b.g.data(), H_img, W_img, cfg.dec_stage_ch[S]);
        for (int s = int(S) - 1; s >= 0; --s) {
            uint32_t H = cfg.latent_h << s, W = cfg.latent_w << s;
            uint32_t Cin = cfg.dec_stage_ch[s], Cout = cfg.dec_stage_ch[s + 1];
            std::vector<float> dpact(c.d_pact[s].size()), dpw(c.d_pw[s].size()), ddw(c.d_dw[s].size());
            pixel_shuffle_2x_bwd(dcur.data(), dpact.data(), H, W, Cout);
            silu_bwd(c.d_pw[s].data(), dpact.data(), dpw.data(), dpw.size());
            dec_pw[s].backward(c.d_dw[s].data(), dpw.data(), ddw.data(), H * W);
            dcur.resize(c.d_dw[s].size());
            const float* up_in = has_refine ? c.d_rout[s].data() : ((s == 0) ? c.d_sact.data() : c.d_up[s - 1].data());
            dw3x3_res_bwd(up_in, dec_dw_w[s].w.data(), ddw.data(), dcur.data(),
                          dec_dw_w[s].g.data(), dec_dw_b[s].g.data(), H, W, Cin);
            if (has_refine) {
                const float* ref_in = (s == 0) ? c.d_sact.data() : c.d_up[s - 1].data();
                std::vector<float> dra(c.d_ra[s].size()), drp1(c.d_rp1[s].size()), drdw(c.d_rdw[s].size());
                dec_ref_pw2[s].backward(c.d_ra[s].data(), dcur.data(), dra.data(), H * W);
                silu_bwd(c.d_rp1[s].data(), dra.data(), drp1.data(), drp1.size());
                dec_ref_pw1[s].backward(c.d_rdw[s].data(), drp1.data(), drdw.data(), H * W);
                // Accumulate skip gradient directly onto dcur
                dw3x3_bwd(ref_in, dec_ref_dw_w[s].w.data(), drdw.data(), dcur.data(),
                          dec_ref_dw_w[s].g.data(), dec_ref_dw_b[s].g.data(), H, W, Cin, /*accum_dx=*/true);
            }
        }
        std::vector<float> dstem(c.d_stem.size()), dz(z.size());
        silu_bwd(c.d_stem.data(), dcur.data(), dstem.data(), dstem.size());
        dec_stem.backward(z.data(), dstem.data(), dz.data(), cfg.latent_h * cfg.latent_w);

        // Encoder backward
        const auto& last_enc = has_refine ? c.e_rout[S - 1u] : c.e_dw[S - 1u];
        std::vector<float> dec_in(last_enc.size());
        enc_head.backward(last_enc.data(), dz.data(), dec_in.data(), cfg.latent_h * cfg.latent_w);
        dcur = std::move(dec_in);
        for (int s = int(S) - 1; s >= 0; --s) {
            uint32_t Ho = cfg.img_h >> (s + 1), Wo = cfg.img_w >> (s + 1);
            uint32_t Co = cfg.dec_stage_ch[int(S) - 1 - s];
            uint32_t Ci = (s == 0) ? 3u : cfg.dec_stage_ch[int(S) - s];
            if (has_refine) {
                std::vector<float> dra(c.e_ra[s].size()), drp1(c.e_rp1[s].size()), drdw(c.e_rdw[s].size());
                enc_ref_pw2[s].backward(c.e_ra[s].data(), dcur.data(), dra.data(), Ho * Wo);
                silu_bwd(c.e_rp1[s].data(), dra.data(), drp1.data(), drp1.size());
                enc_ref_pw1[s].backward(c.e_rdw[s].data(), drp1.data(), drdw.data(), Ho * Wo);
                dw3x3_bwd(c.e_dw[s].data(), enc_ref_dw_w[s].w.data(), drdw.data(), dcur.data(),
                          enc_ref_dw_w[s].g.data(), enc_ref_dw_b[s].g.data(), Ho, Wo, Co, /*accum_dx=*/true);
            }
            std::vector<float> dact(c.e_act[s].size()), dpw(c.e_pw[s].size()), ds2d(c.e_s2d[s].size());
            dw3x3_res_bwd(c.e_act[s].data(), enc_dw_w[s].w.data(), dcur.data(), dact.data(),
                          enc_dw_w[s].g.data(), enc_dw_b[s].g.data(), Ho, Wo, Co);
            silu_bwd(c.e_pw[s].data(), dact.data(), dpw.data(), dpw.size());
            enc_pw[s].backward(c.e_s2d[s].data(), dpw.data(), ds2d.data(), Ho * Wo);
            if (s > 0) {
                dcur.resize(size_t(Ho * 2u) * (Wo * 2u) * Ci);
                space_to_depth_2x_bwd(ds2d.data(), dcur.data(), Ho, Wo, Ci);
            }
        }
        return mse;
    }

    // Folds latent normalization z_norm = (z - mean) / std into enc_head & dec_stem
    // so bt2i.wasm requires zero extra metadata!
    void fold_latent_norm(const std::vector<float>& z_mean, const std::vector<float>& z_std) {
        uint32_t lc = cfg.latent_c;
        for (uint32_t c = 0; c < lc; ++c) {
            float inv = 1.0f / z_std[c];
            for (uint32_t k = 0; k < enc_head.K; ++k) enc_head.w.w[size_t(c) * enc_head.K + k] *= inv;
            enc_head.b.w[c] = (enc_head.b.w[c] - z_mean[c]) * inv;
        }
        for (uint32_t n = 0; n < dec_stem.N; ++n) {
            float b_shift = 0.0f;
            for (uint32_t c = 0; c < lc; ++c) {
                b_shift += dec_stem.w.w[size_t(n) * lc + c] * z_mean[c];
                dec_stem.w.w[size_t(n) * lc + c] *= z_std[c];
            }
            dec_stem.b.w[n] += b_shift;
        }
    }
};

// -----------------------------------------------------------------------------
// Trainable MiniTextEncoder + LatentDiT (exact match to bt2i runtime!)
// -----------------------------------------------------------------------------
struct TrainTextBlock {
    Param ln1, ln2;
    Linear q, k, v, o, gate, up, down;
    void init(uint32_t d, uint32_t ff, math::Rng& rng, float res_sc) {
        ln1.init_const(d, 1, 1.0f); ln2.init_const(d, 1, 1.0f);
        q.init(d, d, true, rng); k.init(d, d, true, rng); v.init(d, d, true, rng);
        o.init(d, d, true, rng, res_sc);
        gate.init(d, ff, false, rng); up.init(d, ff, false, rng);
        down.init(ff, d, false, rng, res_sc);
    }
    void reg(AdamW& opt) {
        opt.add(ln1); opt.add(ln2);
        q.reg(opt); k.reg(opt); v.reg(opt); o.reg(opt);
        gate.reg(opt); up.reg(opt); down.reg(opt);
    }
};

struct TrainDiTBlock {
    Linear adaln_proj;
    Param ln_cq, ln_ckv;
    Param ln_sao, ln_cao, ln_ffd; // SubLN pre-output RMSNorms
    Linear sa_q, sa_k, sa_v, sa_o;
    Linear ca_q, ca_k, ca_v, ca_o;
    Linear gate, up, down;
    void init(uint32_t d, uint32_t dt, uint32_t ff, uint32_t ar, math::Rng& rng, float res_sc) {
        adaln_proj.init(ar, 6 * d, true, rng, 0.2f);
        for (uint32_t i = 0; i < d; ++i) { adaln_proj.b.w[2*d + i] = 0.2f; adaln_proj.b.w[5*d + i] = 0.2f; }
        ln_cq.init_const(d, 1, 1.0f); ln_ckv.init_const(dt, 1, 1.0f);
        ln_sao.init_const(d, 1, 1.0f); ln_cao.init_const(d, 1, 1.0f); ln_ffd.init_const(ff, 1, 1.0f);
        sa_q.init(d, d, true, rng); sa_k.init(d, d, true, rng); sa_v.init(d, d, true, rng); sa_o.init(d, d, true, rng, res_sc);
        ca_q.init(d, d, true, rng); ca_k.init(dt, d, true, rng); ca_v.init(dt, d, true, rng); ca_o.init(d, d, true, rng, res_sc);
        gate.init(d, ff, false, rng); up.init(d, ff, false, rng); down.init(ff, d, false, rng, res_sc);
    }
    void set_ternary_ste(bool on) {
        sa_q.w.use_ternary_ste = sa_k.w.use_ternary_ste = sa_v.w.use_ternary_ste = sa_o.w.use_ternary_ste = on;
        ca_q.w.use_ternary_ste = ca_k.w.use_ternary_ste = ca_v.w.use_ternary_ste = ca_o.w.use_ternary_ste = on;
        gate.w.use_ternary_ste = up.w.use_ternary_ste = down.w.use_ternary_ste = on;
    }
    void enable_svdquant(uint32_t rank) {
        sa_q.enable_svdquant(rank); sa_k.enable_svdquant(rank); sa_v.enable_svdquant(rank); sa_o.enable_svdquant(rank);
        ca_q.enable_svdquant(rank); ca_k.enable_svdquant(rank); ca_v.enable_svdquant(rank); ca_o.enable_svdquant(rank);
        gate.enable_svdquant(rank); up.enable_svdquant(rank); down.enable_svdquant(rank);
    }
    void reg(AdamW& opt) {
        adaln_proj.reg(opt); opt.add(ln_cq); opt.add(ln_ckv);
        opt.add(ln_sao); opt.add(ln_cao); opt.add(ln_ffd);
        sa_q.reg(opt); sa_k.reg(opt); sa_v.reg(opt); sa_o.reg(opt);
        ca_q.reg(opt); ca_k.reg(opt); ca_v.reg(opt); ca_o.reg(opt);
        gate.reg(opt); up.reg(opt); down.reg(opt);
    }
};

struct TrainFlowModel {
    ModelConfig cfg;
    Param tok_u, txt_pos, txt_ln_out;
    std::vector<TrainTextBlock> txt_blocks;

    Linear in_proj, t_fc1, t_fc2, r_fc, w_fc, c_text_proj, adaln_global, final_adaln, out_proj;
    Param final_ln;
    std::vector<TrainDiTBlock> dit_blocks;
    bool has_subln = false;
    bool has_meanflow = false;

    struct ActObs {
        // [layer * 7 + slot] flattened activation vectors
        std::vector<std::vector<float>> slots;
        void init(uint32_t n_layers) { slots.assign(size_t(n_layers) * 7u, {}); }
        void push(uint32_t l, uint32_t slot, const std::vector<float>& v) {
            auto& dst = slots[size_t(l) * 7u + slot];
            dst.insert(dst.end(), v.begin(), v.end());
        }
    };

    void init(const ModelConfig& c, math::Rng& rng) {
        cfg = c;
        has_subln = (cfg.feature_flags & FEAT_SUBLN) != 0u;
        has_meanflow = (cfg.feature_flags & FEAT_MEANFLOW) != 0u;
        uint32_t dt = cfg.text_d_model, tff = cfg.text_d_ff;
        tok_u.init(cfg.vocab_size, dt, 0.2f, rng);
        txt_pos.init(cfg.text_max_len, dt, 0.05f, rng);
        txt_ln_out.init_const(dt, 1, 1.0f);
        txt_blocks.resize(cfg.text_n_layers);
        float tres = 1.0f / std::sqrt(2.0f * cfg.text_n_layers);
        for (uint32_t l = 0; l < cfg.text_n_layers; ++l) txt_blocks[l].init(dt, tff, rng, tres);

        uint32_t d = cfg.dit_d_model, ff = cfg.dit_d_ff, lc = cfg.latent_c, ar = cfg.dit_adaln_rank;
        in_proj.init(lc, d, true, rng);
        t_fc1.init(128, d, true, rng);
        t_fc2.init(d, d, true, rng);
        r_fc.init(64, d, true, rng);
        w_fc.init(64, d, true, rng);
        c_text_proj.init(dt, d, true, rng);
        adaln_global.init(d, ar, true, rng);
        final_ln.init_const(d, 1, 1.0f);
        final_adaln.init(ar, 2 * d, true, rng, 0.2f);
        out_proj.init(d, lc, true, rng, 0.1f);
        dit_blocks.resize(cfg.dit_n_layers);
        float dres = 1.0f / std::sqrt(2.0f * cfg.dit_n_layers);
        for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) dit_blocks[l].init(d, dt, ff, ar, rng, dres);
    }

    void set_ternary_ste(bool on) {
        for (auto& b : dit_blocks) b.set_ternary_ste(on);
    }

    void enable_svdquant(uint32_t rank) {
        for (auto& b : dit_blocks) b.enable_svdquant(rank);
        cfg.svd_rank = rank;
    }

    void reg(AdamW& opt) {
        opt.add(tok_u); opt.add(txt_pos); opt.add(txt_ln_out);
        for (auto& b : txt_blocks) b.reg(opt);
        in_proj.reg(opt); t_fc1.reg(opt); t_fc2.reg(opt);
        if (has_meanflow) r_fc.reg(opt);
        w_fc.reg(opt);
        c_text_proj.reg(opt); adaln_global.reg(opt); opt.add(final_ln);
        final_adaln.reg(opt); out_proj.reg(opt);
        for (auto& b : dit_blocks) b.reg(opt);
    }

    // Forward + backward of 1 sample (z_t, t, dt, w, tok_ids) -> u_pred, MSE against v_target
    float train_step_sample(const uint32_t* tok_ids, const float* z_t, float t_scalar, float guidance_w,
                            const float* v_target, float loss_scale, std::vector<float>* v_out_opt = nullptr,
                            float dt_scalar = 0.0f, ActObs* obs = nullptr) {
        const uint32_t T = cfg.text_max_len, dt = cfg.text_d_model, tff = cfg.text_d_ff, tnh = cfg.text_n_heads, thd = dt / tnh;
        const uint32_t H = cfg.latent_h, W = cfg.latent_w, N = H * W;
        const uint32_t d = cfg.dit_d_model, ff = cfg.dit_d_ff, nh = cfg.dit_n_heads, hd = d / nh, ar = cfg.dit_adaln_rank, lc = cfg.latent_c;

        // ---- TEXT ENCODER FORWARD ----
        std::vector<float> th(size_t(T) * dt);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t id = tok_ids[t] < cfg.vocab_size ? tok_ids[t] : 3u;
            for (uint32_t i = 0; i < dt; ++i) th[t * dt + i] = tok_u.w[id * dt + i] + txt_pos.w[t * dt + i];
        }
        struct TCache {
            std::vector<float> h_in, n1, ir1, q, k, v, p, ao, h_mid, n2, ir2, g, u, sw;
        };
        std::vector<TCache> tc(cfg.text_n_layers);
        for (uint32_t l = 0; l < cfg.text_n_layers; ++l) {
            auto& b = txt_blocks[l]; auto& c = tc[l];
            c.h_in = th;
            c.n1.resize(th.size()); c.ir1.resize(T);
            rmsnorm_fwd(th.data(), b.ln1.w.data(), c.n1.data(), c.ir1.data(), T, dt);
            c.q.resize(th.size()); c.k.resize(th.size()); c.v.resize(th.size());
            b.q.forward(c.n1.data(), c.q.data(), T);
            b.k.forward(c.n1.data(), c.k.data(), T);
            b.v.forward(c.n1.data(), c.v.data(), T);
            c.p.resize(size_t(tnh) * T * T); c.ao.resize(th.size());
            mha_fwd(c.q.data(), c.k.data(), c.v.data(), c.ao.data(), c.p.data(), T, T, tnh, thd);
            std::vector<float> tmp(th.size());
            b.o.forward(c.ao.data(), tmp.data(), T);
            for (size_t i = 0; i < th.size(); ++i) th[i] += tmp[i];
            c.h_mid = th;
            c.n2.resize(th.size()); c.ir2.resize(T);
            rmsnorm_fwd(th.data(), b.ln2.w.data(), c.n2.data(), c.ir2.data(), T, dt);
            c.g.resize(size_t(T) * tff); c.u.resize(c.g.size()); c.sw.resize(c.g.size());
            b.gate.forward(c.n2.data(), c.g.data(), T);
            b.up.forward(c.n2.data(), c.u.data(), T);
            swiglu_fwd(c.g.data(), c.u.data(), c.sw.data(), c.sw.size());
            b.down.forward(c.sw.data(), tmp.data(), T);
            for (size_t i = 0; i < th.size(); ++i) th[i] += tmp[i];
        }
        std::vector<float> th_pre_ln = th, text_emb(th.size()), txt_ir(T), text_pooled(dt, 0.0f);
        rmsnorm_fwd(th_pre_ln.data(), txt_ln_out.w.data(), text_emb.data(), txt_ir.data(), T, dt);
        float inv_T = 1.0f / float(T);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t i = 0; i < dt; ++i) text_pooled[i] += text_emb[t * dt + i] * inv_T;

        // ---- DIT CONDITIONING FORWARD ----
        float t_sin[128], w_sin[64], r_sin[64];
        LatentDiT::sinusoidal_embed(t_scalar * 1000.0f, t_sin, 128);
        LatentDiT::sinusoidal_embed(guidance_w * 100.0f, w_sin, 64);
        std::vector<float> c_t1(d), c_t1a(d), c_t2(d), c_r(d, 0.0f), c_w(d), c_p(d), c_sum(d), c_vec(d), c_a_pre(ar), c_adaln(ar);
        t_fc1.forward(t_sin, c_t1.data(), 1); silu_fwd(c_t1.data(), c_t1a.data(), d); t_fc2.forward(c_t1a.data(), c_t2.data(), 1);
        w_fc.forward(w_sin, c_w.data(), 1); c_text_proj.forward(text_pooled.data(), c_p.data(), 1);
        if (has_meanflow) {
            LatentDiT::sinusoidal_embed(dt_scalar * 1000.0f, r_sin, 64);
            r_fc.forward(r_sin, c_r.data(), 1);
            for (uint32_t i = 0; i < d; ++i) c_sum[i] = c_t2[i] + c_w[i] + c_p[i] + c_r[i];
        } else {
            for (uint32_t i = 0; i < d; ++i) c_sum[i] = c_t2[i] + c_w[i] + c_p[i];
        }
        silu_fwd(c_sum.data(), c_vec.data(), d);
        adaln_global.forward(c_vec.data(), c_a_pre.data(), 1); silu_fwd(c_a_pre.data(), c_adaln.data(), ar);

        // ---- DIT BLOCKS FORWARD ----
        std::vector<float> h(size_t(N) * d);
        in_proj.forward(z_t, h.data(), N);
        struct DCache {
            std::vector<float> mods;
            std::vector<float> h0, n_sa, ir_sa, sa_q, sa_k, sa_v, sa_p, sa_ao, sa_aon, ir_sao, sa_o;
            std::vector<float> h1, n_cq, ir_cq, n_ckv, ir_ckv, ca_q, ca_k, ca_v, ca_p, ca_ao, ca_aon, ir_cao;
            std::vector<float> h2, n_ff, ir_ff, g, u, sw, swn, ir_ffd, ff_o;
        };
        std::vector<DCache> dc(cfg.dit_n_layers);
        for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) {
            auto& b = dit_blocks[l]; auto& c = dc[l];
            c.mods.resize(6 * d);
            b.adaln_proj.forward(c_adaln.data(), c.mods.data(), 1);
            const float *sh_sa = &c.mods[0], *sc_sa = &c.mods[d], *gt_sa = &c.mods[2*d];
            const float *sh_ff = &c.mods[3*d], *sc_ff = &c.mods[4*d], *gt_ff = &c.mods[5*d];

            // Self-Attention
            c.h0 = h; c.n_sa.resize(h.size()); c.ir_sa.resize(N);
            adaln_norm_fwd(h.data(), sh_sa, sc_sa, c.n_sa.data(), c.ir_sa.data(), N, d);
            if (obs) obs->push(l, 0u, c.n_sa);
            c.sa_q.resize(h.size()); c.sa_k.resize(h.size()); c.sa_v.resize(h.size());
            b.sa_q.forward(c.n_sa.data(), c.sa_q.data(), N);
            b.sa_k.forward(c.n_sa.data(), c.sa_k.data(), N);
            b.sa_v.forward(c.n_sa.data(), c.sa_v.data(), N);
            kernels::rope_2d_inplace(c.sa_q.data(), H, W, nh, hd);
            kernels::rope_2d_inplace(c.sa_k.data(), H, W, nh, hd);
            c.sa_p.resize(size_t(nh) * N * N); c.sa_ao.resize(h.size());
            mha_fwd(c.sa_q.data(), c.sa_k.data(), c.sa_v.data(), c.sa_ao.data(), c.sa_p.data(), N, N, nh, hd);
            const float* sao_in = c.sa_ao.data();
            if (has_subln) {
                c.sa_aon.resize(h.size()); c.ir_sao.resize(N);
                rmsnorm_fwd(c.sa_ao.data(), b.ln_sao.w.data(), c.sa_aon.data(), c.ir_sao.data(), N, d);
                sao_in = c.sa_aon.data();
                if (obs) obs->push(l, 1u, c.sa_aon);
            } else if (obs) {
                obs->push(l, 1u, c.sa_ao);
            }
            c.sa_o.resize(h.size());
            b.sa_o.forward(sao_in, c.sa_o.data(), N);
            for (uint32_t m = 0; m < N; ++m)
                for (uint32_t i = 0; i < d; ++i) h[m * d + i] += c.sa_o[m * d + i] * gt_sa[i];

            // Cross-Attention
            c.h1 = h; c.n_cq.resize(h.size()); c.ir_cq.resize(N); c.n_ckv.resize(text_emb.size()); c.ir_ckv.resize(T);
            rmsnorm_fwd(h.data(), b.ln_cq.w.data(), c.n_cq.data(), c.ir_cq.data(), N, d);
            rmsnorm_fwd(text_emb.data(), b.ln_ckv.w.data(), c.n_ckv.data(), c.ir_ckv.data(), T, dt);
            if (obs) { obs->push(l, 2u, c.n_cq); obs->push(l, 3u, c.n_ckv); }
            c.ca_q.resize(h.size()); c.ca_k.resize(size_t(T) * d); c.ca_v.resize(c.ca_k.size());
            b.ca_q.forward(c.n_cq.data(), c.ca_q.data(), N);
            b.ca_k.forward(c.n_ckv.data(), c.ca_k.data(), T);
            b.ca_v.forward(c.n_ckv.data(), c.ca_v.data(), T);
            c.ca_p.resize(size_t(nh) * N * T); c.ca_ao.resize(h.size());
            mha_fwd(c.ca_q.data(), c.ca_k.data(), c.ca_v.data(), c.ca_ao.data(), c.ca_p.data(), N, T, nh, hd);
            const float* cao_in = c.ca_ao.data();
            if (has_subln) {
                c.ca_aon.resize(h.size()); c.ir_cao.resize(N);
                rmsnorm_fwd(c.ca_ao.data(), b.ln_cao.w.data(), c.ca_aon.data(), c.ir_cao.data(), N, d);
                cao_in = c.ca_aon.data();
                if (obs) obs->push(l, 4u, c.ca_aon);
            } else if (obs) {
                obs->push(l, 4u, c.ca_ao);
            }
            std::vector<float> tmp(h.size());
            b.ca_o.forward(cao_in, tmp.data(), N);
            for (size_t i = 0; i < h.size(); ++i) h[i] += tmp[i];

            // SwiGLU FFN
            c.h2 = h; c.n_ff.resize(h.size()); c.ir_ff.resize(N);
            adaln_norm_fwd(h.data(), sh_ff, sc_ff, c.n_ff.data(), c.ir_ff.data(), N, d);
            if (obs) obs->push(l, 5u, c.n_ff);
            c.g.resize(size_t(N) * ff); c.u.resize(c.g.size()); c.sw.resize(c.g.size()); c.ff_o.resize(h.size());
            b.gate.forward(c.n_ff.data(), c.g.data(), N);
            b.up.forward(c.n_ff.data(), c.u.data(), N);
            swiglu_fwd(c.g.data(), c.u.data(), c.sw.data(), c.sw.size());
            const float* ffd_in = c.sw.data();
            if (has_subln) {
                c.swn.resize(c.sw.size()); c.ir_ffd.resize(N);
                rmsnorm_fwd(c.sw.data(), b.ln_ffd.w.data(), c.swn.data(), c.ir_ffd.data(), N, ff);
                ffd_in = c.swn.data();
                if (obs) obs->push(l, 6u, c.swn);
            } else if (obs) {
                obs->push(l, 6u, c.sw);
            }
            b.down.forward(ffd_in, c.ff_o.data(), N);
            for (uint32_t m = 0; m < N; ++m)
                for (uint32_t i = 0; i < d; ++i) h[m * d + i] += c.ff_o[m * d + i] * gt_ff[i];
        }

        // Final head
        std::vector<float> fmod(2 * d), h_fn(h.size()), ir_fn(N), v_pred(size_t(N) * lc);
        final_adaln.forward(c_adaln.data(), fmod.data(), 1);
        adaln_norm_fwd(h.data(), fmod.data(), fmod.data() + d, h_fn.data(), ir_fn.data(), N, d);
        out_proj.forward(h_fn.data(), v_pred.data(), N);
        if (v_out_opt) *v_out_opt = v_pred;

        float mse = 0.0f;
        std::vector<float> dv(v_pred.size());
        for (size_t i = 0; i < v_pred.size(); ++i) {
            float diff = v_pred[i] - v_target[i];
            mse += diff * diff;
            dv[i] = loss_scale * (2.0f * diff / float(v_pred.size()));
        }
        mse /= float(v_pred.size());
        if (loss_scale == 0.0f) return mse; // Eval-only shortcut

        // ---- DIT BACKWARD ----
        std::vector<float> dh_fn(h.size()), dh(h.size()), dfmod(2 * d, 0.0f), dc_adaln(ar, 0.0f);
        out_proj.backward(h_fn.data(), dv.data(), dh_fn.data(), N);
        adaln_norm_bwd(h.data(), fmod.data() + d, ir_fn.data(), dh_fn.data(), dh.data(), dfmod.data(), dfmod.data() + d, N, d, false);
        final_adaln.backward(c_adaln.data(), dfmod.data(), dc_adaln.data(), 1, true);

        std::vector<float> dtext_emb(text_emb.size(), 0.0f);
        for (int l = int(cfg.dit_n_layers) - 1; l >= 0; --l) {
            auto& b = dit_blocks[l]; auto& c = dc[l];
            std::vector<float> dmods(6 * d, 0.0f);
            const float *sc_sa = &c.mods[d], *gt_sa = &c.mods[2*d];
            const float *sc_ff = &c.mods[4*d], *gt_ff = &c.mods[5*d];
            float *dsh_sa = &dmods[0], *dsc_sa = &dmods[d], *dgt_sa = &dmods[2*d];
            float *dsh_ff = &dmods[3*d], *dsc_ff = &dmods[4*d], *dgt_ff = &dmods[5*d];

            // FFN backward
            std::vector<float> dff_o(h.size()), dsw_in(c.sw.size()), dsw(c.sw.size()), dg(c.g.size()), du(c.u.size()), dn_ff(h.size());
            for (uint32_t m = 0; m < N; ++m)
                for (uint32_t i = 0; i < d; ++i) {
                    dgt_ff[i] += dh[m * d + i] * c.ff_o[m * d + i];
                    dff_o[m * d + i] = dh[m * d + i] * gt_ff[i];
                }
            if (has_subln) {
                b.down.backward(c.swn.data(), dff_o.data(), dsw_in.data(), N);
                rmsnorm_bwd(c.sw.data(), b.ln_ffd.w.data(), c.ir_ffd.data(), dsw_in.data(), dsw.data(), b.ln_ffd.g.data(), N, ff, false);
            } else {
                b.down.backward(c.sw.data(), dff_o.data(), dsw.data(), N);
            }
            swiglu_bwd(c.g.data(), c.u.data(), dsw.data(), dg.data(), du.data(), c.sw.size());
            b.gate.backward(c.n_ff.data(), dg.data(), dn_ff.data(), N, false);
            b.up.backward(c.n_ff.data(), du.data(), dn_ff.data(), N, true);
            adaln_norm_bwd(c.h2.data(), sc_ff, c.ir_ff.data(), dn_ff.data(), dh.data(), dsh_ff, dsc_ff, N, d, true);

            // Cross-Attention backward
            std::vector<float> dca_aon(h.size()), dca_ao(h.size()), dca_q(h.size()), dca_k(c.ca_k.size()), dca_v(c.ca_v.size()), dn_cq(h.size()), dn_ckv(text_emb.size(), 0.0f);
            if (has_subln) {
                b.ca_o.backward(c.ca_aon.data(), dh.data(), dca_aon.data(), N);
                rmsnorm_bwd(c.ca_ao.data(), b.ln_cao.w.data(), c.ir_cao.data(), dca_aon.data(), dca_ao.data(), b.ln_cao.g.data(), N, d, false);
            } else {
                b.ca_o.backward(c.ca_ao.data(), dh.data(), dca_ao.data(), N);
            }
            mha_bwd(c.ca_q.data(), c.ca_k.data(), c.ca_v.data(), c.ca_p.data(), dca_ao.data(), dca_q.data(), dca_k.data(), dca_v.data(), N, T, nh, hd);
            b.ca_q.backward(c.n_cq.data(), dca_q.data(), dn_cq.data(), N, false);
            b.ca_k.backward(c.n_ckv.data(), dca_k.data(), dn_ckv.data(), T, false);
            b.ca_v.backward(c.n_ckv.data(), dca_v.data(), dn_ckv.data(), T, true);
            rmsnorm_bwd(c.h1.data(), b.ln_cq.w.data(), c.ir_cq.data(), dn_cq.data(), dh.data(), b.ln_cq.g.data(), N, d, true);
            rmsnorm_bwd(text_emb.data(), b.ln_ckv.w.data(), c.ir_ckv.data(), dn_ckv.data(), dtext_emb.data(), b.ln_ckv.g.data(), T, dt, true);

            // Self-Attention backward
            std::vector<float> dsa_o(h.size()), dsa_aon(h.size()), dsa_ao(h.size()), dsa_q(h.size()), dsa_k(h.size()), dsa_v(h.size()), dn_sa(h.size());
            for (uint32_t m = 0; m < N; ++m)
                for (uint32_t i = 0; i < d; ++i) {
                    dgt_sa[i] += dh[m * d + i] * c.sa_o[m * d + i];
                    dsa_o[m * d + i] = dh[m * d + i] * gt_sa[i];
                }
            if (has_subln) {
                b.sa_o.backward(c.sa_aon.data(), dsa_o.data(), dsa_aon.data(), N);
                rmsnorm_bwd(c.sa_ao.data(), b.ln_sao.w.data(), c.ir_sao.data(), dsa_aon.data(), dsa_ao.data(), b.ln_sao.g.data(), N, d, false);
            } else {
                b.sa_o.backward(c.sa_ao.data(), dsa_o.data(), dsa_ao.data(), N);
            }
            mha_bwd(c.sa_q.data(), c.sa_k.data(), c.sa_v.data(), c.sa_p.data(), dsa_ao.data(), dsa_q.data(), dsa_k.data(), dsa_v.data(), N, N, nh, hd);
            rope_2d_bwd(dsa_q.data(), H, W, nh, hd);
            rope_2d_bwd(dsa_k.data(), H, W, nh, hd);
            b.sa_q.backward(c.n_sa.data(), dsa_q.data(), dn_sa.data(), N, false);
            b.sa_k.backward(c.n_sa.data(), dsa_k.data(), dn_sa.data(), N, true);
            b.sa_v.backward(c.n_sa.data(), dsa_v.data(), dn_sa.data(), N, true);
            adaln_norm_bwd(c.h0.data(), sc_sa, c.ir_sa.data(), dn_sa.data(), dh.data(), dsh_sa, dsc_sa, N, d, true);

            b.adaln_proj.backward(c_adaln.data(), dmods.data(), dc_adaln.data(), 1, true);
        }

        // Input projection backward (don't need dz_t)
        in_proj.backward(z_t, dh.data(), nullptr, N);

        // Conditioning backward
        std::vector<float> dc_a_pre(ar), dc_vec(d), dc_sum(d), dc_t1a(d), dc_t1(d), dtext_pooled(dt);
        silu_bwd(c_a_pre.data(), dc_adaln.data(), dc_a_pre.data(), ar);
        adaln_global.backward(c_vec.data(), dc_a_pre.data(), dc_vec.data(), 1);
        silu_bwd(c_sum.data(), dc_vec.data(), dc_sum.data(), d);
        t_fc2.backward(c_t1a.data(), dc_sum.data(), dc_t1a.data(), 1);
        silu_bwd(c_t1.data(), dc_t1a.data(), dc_t1.data(), d);
        t_fc1.backward(t_sin, dc_t1.data(), nullptr, 1);
        if (has_meanflow) r_fc.backward(r_sin, dc_sum.data(), nullptr, 1);
        w_fc.backward(w_sin, dc_sum.data(), nullptr, 1);
        c_text_proj.backward(text_pooled.data(), dc_sum.data(), dtext_pooled.data(), 1);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t i = 0; i < dt; ++i) dtext_emb[t * dt + i] += dtext_pooled[i] * inv_T;

        // ---- TEXT ENCODER BACKWARD ----
        std::vector<float> dth(th.size());
        rmsnorm_bwd(th_pre_ln.data(), txt_ln_out.w.data(), txt_ir.data(), dtext_emb.data(), dth.data(), txt_ln_out.g.data(), T, dt, false);
        for (int l = int(cfg.text_n_layers) - 1; l >= 0; --l) {
            auto& b = txt_blocks[l]; auto& c = tc[l];
            std::vector<float> dsw(c.sw.size()), dg(c.g.size()), du(c.u.size()), dn2(th.size());
            b.down.backward(c.sw.data(), dth.data(), dsw.data(), T);
            swiglu_bwd(c.g.data(), c.u.data(), dsw.data(), dg.data(), du.data(), c.sw.size());
            b.gate.backward(c.n2.data(), dg.data(), dn2.data(), T, false);
            b.up.backward(c.n2.data(), du.data(), dn2.data(), T, true);
            rmsnorm_bwd(c.h_mid.data(), b.ln2.w.data(), c.ir2.data(), dn2.data(), dth.data(), b.ln2.g.data(), T, dt, true);

            std::vector<float> dao(th.size()), dq(th.size()), dk(th.size()), dv_t(th.size()), dn1(th.size());
            b.o.backward(c.ao.data(), dth.data(), dao.data(), T);
            mha_bwd(c.q.data(), c.k.data(), c.v.data(), c.p.data(), dao.data(), dq.data(), dk.data(), dv_t.data(), T, T, tnh, thd);
            b.q.backward(c.n1.data(), dq.data(), dn1.data(), T, false);
            b.k.backward(c.n1.data(), dk.data(), dn1.data(), T, true);
            b.v.backward(c.n1.data(), dv_t.data(), dn1.data(), T, true);
            rmsnorm_bwd(c.h_in.data(), b.ln1.w.data(), c.ir1.data(), dn1.data(), dth.data(), b.ln1.g.data(), T, dt, true);
        }
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t id = tok_ids[t] < cfg.vocab_size ? tok_ids[t] : 3u;
            for (uint32_t i = 0; i < dt; ++i) {
                tok_u.g[id * dt + i] += dth[t * dt + i];
                txt_pos.g[t * dt + i] += dth[t * dt + i];
            }
        }
        return mse;
    }
};

// Calibrates 2-bucket (t>0.5 vs t<=0.5) activation clip thresholds minimizing 6-bit ternary LUT MSE
inline std::vector<float> calibrate_act_clips(
    TrainFlowModel& fm,
    const std::vector<std::vector<float>>& all_z,
    const std::vector<uint32_t>& sample_indices,
    const std::vector<const uint32_t*>& all_tok_ids,
    uint32_t max_samples = 48u)
{
    const uint32_t L = fm.cfg.dit_n_layers;
    const uint32_t d = fm.cfg.dit_d_model;
    const uint32_t dt = fm.cfg.text_d_model;
    const uint32_t ff = fm.cfg.dit_d_ff;
    const uint32_t K_slot[7] = { d, d, d, dt, d, d, ff };
    std::vector<float> clips(size_t(L) * 7u * 2u, 0.0f);

    uint32_t n_use = static_cast<uint32_t>(std::min<size_t>(sample_indices.size(), max_samples));
    const uint32_t n_elem = fm.cfg.latent_h * fm.cfg.latent_w * fm.cfg.latent_c;
    const float ratios[5] = { 0.75f, 0.85f, 0.92f, 0.97f, 1.0f };
    math::Rng rng; rng.seed(777);
    std::vector<float> eps(n_elem), zt(n_elem), dummy_tgt(n_elem, 0.0f), v1;

    for (uint32_t tb = 0; tb < 2u; ++tb) {
        TrainFlowModel::ActObs obs;
        obs.init(L);
        for (uint32_t i = 0; i < n_use; ++i) {
            uint32_t idx = sample_indices[(i * 7u) % sample_indices.size()];
            rng.fill_normal(eps.data(), n_elem, 1.0f);
            if (tb == 0u) {
                fm.train_step_sample(all_tok_ids[idx], eps.data(), 1.0f, 1.0f, dummy_tgt.data(), 0.0f, nullptr, 0.5f, &obs);
            } else {
                fm.train_step_sample(all_tok_ids[idx], eps.data(), 1.0f, 1.0f, dummy_tgt.data(), 0.0f, &v1, 0.5f, nullptr);
                for (uint32_t j = 0; j < n_elem; ++j) zt[j] = eps[j] + 0.5f * v1[j];
                fm.train_step_sample(all_tok_ids[idx], zt.data(), 0.5f, 1.0f, dummy_tgt.data(), 0.0f, nullptr, 0.5f, &obs);
            }
        }
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t s = 0; s < 7u; ++s) {
                const auto& vec = obs.slots[size_t(l) * 7u + s];
                uint32_t K = K_slot[s];
                uint32_t rows = static_cast<uint32_t>(vec.size() / K);
                if (rows == 0u) continue;
                float gmax = 0.0f;
                for (float v : vec) gmax = math::maxf(gmax, math::absf(v));
                if (gmax < 1e-8f) continue;

                float best_ratio = 1.0f;
                double best_err = 1e30;
                for (float ratio : ratios) {
                    float cmax = ratio * gmax;
                    double err = 0.0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const float* xr = vec.data() + size_t(r) * K;
                        float rmax = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) rmax = math::maxf(rmax, math::absf(xr[k]));
                        if (rmax > cmax) rmax = cmax;
                        float sc = rmax / 31.0f;
                        if (sc < 1e-12f) sc = 1e-12f;
                        float inv = 1.0f / sc;
                        for (uint32_t k = 0; k < K; ++k) {
                            int32_t q = math::clampi(math::round_to_int(xr[k] * inv), -31, 31);
                            double d0 = double(xr[k]) - double(q) * double(sc);
                            err += d0 * d0;
                        }
                    }
                    if (err < best_err) { best_err = err; best_ratio = ratio; }
                }
                clips[(size_t(l) * 7u + s) * 2u + tb] = (best_ratio >= 0.999f) ? 0.0f : (best_ratio * gmax);
            }
        }
    }
    return clips;
}

// Exports trained autoencoder + flow model to exact zero-copy .bt2i format!
inline bool export_trained_bt2i(const char* path, const TrainableAutoencoder& ae, const TrainFlowModel& fm,
                                PrecisionTier tier, bool quantize_dit_blocks,
                                const std::vector<float>* act_clips_opt = nullptr,
                                uint32_t svd_rank_export = 0u) {
    ModelConfig cfg = fm.cfg;
    cfg.precision = static_cast<uint32_t>(tier);
    cfg.use_fwht = (tier == PrecisionTier::W8A7_DOT) ? 1u : 0u;
    bool has_subln = (cfg.feature_flags & FEAT_SUBLN) != 0u;
    bool has_meanflow = (cfg.feature_flags & FEAT_MEANFLOW) != 0u;
    bool has_clips = (act_clips_opt != nullptr && act_clips_opt->size() == size_t(cfg.dit_n_layers) * 7u * 2u);
    if (has_clips) cfg.feature_flags |= FEAT_TIMESTEP_CLIP;
    else cfg.feature_flags &= ~FEAT_TIMESTEP_CLIP;

    uint32_t active_svd = 0u;
    if (quantize_dit_blocks && svd_rank_export > 0u && !fm.dit_blocks.empty() &&
        fm.dit_blocks[0].sa_q.lr_rank == svd_rank_export) {
        active_svd = svd_rank_export;
    }
    cfg.svd_rank = active_svd;

    DType main_dt = DType::FP32;
    bool fw = (cfg.use_fwht != 0u);
    if (quantize_dit_blocks) {
        if (tier == PrecisionTier::W8A7_DOT) main_dt = DType::W8A7_PACKED;
        else if (tier == PrecisionTier::TERNARY_LUT) main_dt = DType::TERNARY_LUT;
    }

    ModelWriter w;
    w.init(cfg);
    // Text encoder (FP32 — tiny, preserves crisp word grounding!)
    w.add_f32("txt.tok_u", fm.tok_u.w.data(), cfg.vocab_size, cfg.text_d_model);
    w.add_f32("txt.pos_emb", fm.txt_pos.w.data(), cfg.text_max_len, cfg.text_d_model);
    w.add_f32("txt.ln_out", fm.txt_ln_out.w.data(), cfg.text_d_model);
    char name[64];
    for (uint32_t l = 0; l < cfg.text_n_layers; ++l) {
        int li = int(l); const auto& b = fm.txt_blocks[l];
        make_name(name, "txt.l", li, ".ln1");  w.add_f32(name, b.ln1.w.data(), cfg.text_d_model);
        make_name(name, "txt.l", li, ".ln2");  w.add_f32(name, b.ln2.w.data(), cfg.text_d_model);
        make_name(name, "txt.l", li, ".q");    w.add_linear(name, b.q.w.w.data(), b.q.b.w.data(), b.q.N, b.q.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".k");    w.add_linear(name, b.k.w.w.data(), b.k.b.w.data(), b.k.N, b.k.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".v");    w.add_linear(name, b.v.w.w.data(), b.v.b.w.data(), b.v.N, b.v.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".o");    w.add_linear(name, b.o.w.w.data(), b.o.b.w.data(), b.o.N, b.o.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".gate"); w.add_linear(name, b.gate.w.w.data(), nullptr, b.gate.N, b.gate.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".up");   w.add_linear(name, b.up.w.w.data(), nullptr, b.up.N, b.up.K, DType::FP32, false);
        make_name(name, "txt.l", li, ".down"); w.add_linear(name, b.down.w.w.data(), nullptr, b.down.N, b.down.K, DType::FP32, false);
    }

    // DiT (sensitive conditioning/in/out FP32; heavy block projections use main_dt!)
    w.add_linear("dit.in_proj", fm.in_proj.w.w.data(), fm.in_proj.b.w.data(), fm.in_proj.N, fm.in_proj.K, DType::FP32, false);
    w.add_linear("dit.t_fc1", fm.t_fc1.w.w.data(), fm.t_fc1.b.w.data(), fm.t_fc1.N, fm.t_fc1.K, DType::FP32, false);
    w.add_linear("dit.t_fc2", fm.t_fc2.w.w.data(), fm.t_fc2.b.w.data(), fm.t_fc2.N, fm.t_fc2.K, DType::FP32, false);
    if (has_meanflow) {
        w.add_linear("dit.r_fc", fm.r_fc.w.w.data(), fm.r_fc.b.w.data(), fm.r_fc.N, fm.r_fc.K, DType::FP32, false);
    }
    w.add_linear("dit.w_fc", fm.w_fc.w.w.data(), fm.w_fc.b.w.data(), fm.w_fc.N, fm.w_fc.K, DType::FP32, false);
    w.add_linear("dit.c_text_proj", fm.c_text_proj.w.w.data(), fm.c_text_proj.b.w.data(), fm.c_text_proj.N, fm.c_text_proj.K, DType::FP32, false);
    w.add_linear("dit.adaln_global", fm.adaln_global.w.w.data(), fm.adaln_global.b.w.data(), fm.adaln_global.N, fm.adaln_global.K, DType::FP32, false);
    w.add_f32("dit.final_ln", fm.final_ln.w.data(), cfg.dit_d_model);
    if (has_clips) {
        w.add_f32("dit.act_clips", act_clips_opt->data(), cfg.dit_n_layers, 7u, 2u);
    }
    w.add_linear("dit.final_adaln", fm.final_adaln.w.w.data(), fm.final_adaln.b.w.data(), fm.final_adaln.N, fm.final_adaln.K, DType::FP32, false);
    w.add_linear("dit.out_proj", fm.out_proj.w.w.data(), fm.out_proj.b.w.data(), fm.out_proj.N, fm.out_proj.K, DType::FP32, false);

    auto add_dit_lin = [&](const char* nm, const Linear& lin) {
        const float* bptr = lin.has_bias ? lin.b.w.data() : nullptr;
        uint32_t r = (active_svd > 0u && lin.lr_rank == active_svd) ? active_svd : 0u;
        w.add_linear(nm, lin.w.w.data(), bptr, lin.N, lin.K, main_dt, fw, true,
                     r, r ? lin.lr_v.w.data() : nullptr, r ? lin.lr_u_t.w.data() : nullptr);
    };

    for (uint32_t l = 0; l < cfg.dit_n_layers; ++l) {
        int li = int(l); const auto& b = fm.dit_blocks[l];
        make_name(name, "dit.l", li, ".adaln"); w.add_linear(name, b.adaln_proj.w.w.data(), b.adaln_proj.b.w.data(), b.adaln_proj.N, b.adaln_proj.K, DType::FP32, false);
        make_name(name, "dit.l", li, ".ln_cq"); w.add_f32(name, b.ln_cq.w.data(), cfg.dit_d_model);
        make_name(name, "dit.l", li, ".ln_ckv"); w.add_f32(name, b.ln_ckv.w.data(), cfg.text_d_model);
        if (has_subln) {
            make_name(name, "dit.l", li, ".ln_sao"); w.add_f32(name, b.ln_sao.w.data(), cfg.dit_d_model);
            make_name(name, "dit.l", li, ".ln_cao"); w.add_f32(name, b.ln_cao.w.data(), cfg.dit_d_model);
            make_name(name, "dit.l", li, ".ln_ffd"); w.add_f32(name, b.ln_ffd.w.data(), cfg.dit_d_ff);
        }
        make_name(name, "dit.l", li, ".sa_q"); add_dit_lin(name, b.sa_q);
        make_name(name, "dit.l", li, ".sa_k"); add_dit_lin(name, b.sa_k);
        make_name(name, "dit.l", li, ".sa_v"); add_dit_lin(name, b.sa_v);
        make_name(name, "dit.l", li, ".sa_o"); add_dit_lin(name, b.sa_o);
        make_name(name, "dit.l", li, ".ca_q"); add_dit_lin(name, b.ca_q);
        make_name(name, "dit.l", li, ".ca_k"); add_dit_lin(name, b.ca_k);
        make_name(name, "dit.l", li, ".ca_v"); add_dit_lin(name, b.ca_v);
        make_name(name, "dit.l", li, ".ca_o"); add_dit_lin(name, b.ca_o);
        make_name(name, "dit.l", li, ".gate"); add_dit_lin(name, b.gate);
        make_name(name, "dit.l", li, ".up");   add_dit_lin(name, b.up);
        make_name(name, "dit.l", li, ".down"); add_dit_lin(name, b.down);
    }

    // TinyDecoder v2 (FP32)
    bool has_refine = (cfg.dec_blocks_per_stage >= 2u);
    w.add_linear("dec.stem", ae.dec_stem.w.w.data(), ae.dec_stem.b.w.data(), ae.dec_stem.N, ae.dec_stem.K, DType::FP32, false);
    for (uint32_t s = 0; s < cfg.dec_num_stages; ++s) {
        int si = int(s);
        if (has_refine) {
            make_name(name, "dec.s", si, ".r_dw_w"); w.add_f32(name, ae.dec_ref_dw_w[s].w.data(), 9, cfg.dec_stage_ch[s]);
            make_name(name, "dec.s", si, ".r_dw_b"); w.add_f32(name, ae.dec_ref_dw_b[s].w.data(), cfg.dec_stage_ch[s]);
            make_name(name, "dec.s", si, ".r_pw1");  w.add_linear(name, ae.dec_ref_pw1[s].w.w.data(), ae.dec_ref_pw1[s].b.w.data(), ae.dec_ref_pw1[s].N, ae.dec_ref_pw1[s].K, DType::FP32, false);
            make_name(name, "dec.s", si, ".r_pw2");  w.add_linear(name, ae.dec_ref_pw2[s].w.w.data(), ae.dec_ref_pw2[s].b.w.data(), ae.dec_ref_pw2[s].N, ae.dec_ref_pw2[s].K, DType::FP32, false);
        }
        make_name(name, "dec.s", si, ".dw_w"); w.add_f32(name, ae.dec_dw_w[s].w.data(), 9, cfg.dec_stage_ch[s]);
        make_name(name, "dec.s", si, ".dw_b"); w.add_f32(name, ae.dec_dw_b[s].w.data(), cfg.dec_stage_ch[s]);
        make_name(name, "dec.s", si, ".pw");   w.add_linear(name, ae.dec_pw[s].w.w.data(), ae.dec_pw[s].b.w.data(), ae.dec_pw[s].N, ae.dec_pw[s].K, DType::FP32, false);
    }
    w.add_f32("dec.rgb_w", ae.dec_rgb_w.w.data(), 3, 9, cfg.dec_stage_ch[cfg.dec_num_stages]);
    w.add_f32("dec.rgb_b", ae.dec_rgb_b.w.data(), 3);
    return w.write_to_file(path);
}

} // namespace train
} // namespace bt2i

#endif // BT2I_NATIVE
