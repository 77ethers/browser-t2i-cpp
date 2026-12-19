# `bt2i` — Browser CPU Text-to-Image Engine (Pure C++20 / WebAssembly)

Zero-dependency freestanding C++20 text-to-image inference engine and pure C++20 trainer running **entirely on CPU inside the browser** via WebAssembly SIMD128, Relaxed SIMD, and `SharedArrayBuffer` Atomics (with an automatic single-thread plain-SIMD128 fallback).

**Live Studio:** [https://77ethers.github.io/browser-t2i-cpp/](https://77ethers.github.io/browser-t2i-cpp/)

## Key Features
- **Zero-dependency freestanding Wasm runtime** — no Emscripten, no ONNX, no PyTorch, no `malloc` (`web/bt2i.wasm`: `190.7 KB` multi-thread Relaxed SIMD + Atomics; `web/bt2i_st.wasm`: universal 1-thread plain-SIMD128 fallback).
- **Dual browser mode** — `web/coi-serviceworker.js` enables Cross-Origin Isolation (`COOP`/`COEP`/`CORP`) on static hosts like GitHub Pages for 4-thread `SharedArrayBuffer`, and gracefully falls back to `bt2i_st.wasm` (1T) if isolation or Relaxed SIMD is unavailable.
- **Wave 2.1 Quality Architecture** — `f8c24` latent space, ConvNeXt-refined `TinyDecoder` (`{112, 80, 56, 32}`) with exact 2-step backward-halo strip tiling (`0.00e+00` error), `SubLN`, `SVDQuant` rank-8 low-rank residual branch, 2-bucket timestep activation clipping, and CFG-folded 1–2 step `MeanFlow` with EMA.
- **Native integer compute kernels** — W8A7 `i32x4.relaxed_dot_i8x16_i7x16_add` + FWHT outlier rotation, and 1.58-bit Ternary T-MAC swizzle LUT with `MC=4` L1-resident outer loop.
- **Zero-copy `.bt2i` format + OPFS caching** — streams straight into Wasm linear memory in `<1.2 ms` with static 64B-aligned Arena RAM (`48.05 MB` peak for 140.79M-param 512×512).

## Hosted Models (GitHub Pages)
| Model | Params / Config | Size | Notes |
|---|---|---:|---|
| `scene_micro_ternary.bt2i` | `f8c24`, Ternary+SVD8+EMA | `3.86 MB` | Trained pure C++20 on 720-scene vocab (`26.24 dB` unseen eval) |
| `scene_micro_w8a7.bt2i` | `f8c24`, W8A7+FWHT | `4.12 MB` | Trained pure C++20 (`26.28 dB` unseen eval) |
| `scene_micro_fp32.bt2i` | `f8c24`, FP32 SIMD128 | `9.76 MB` | Trained pure C++20 (`26.29 dB` unseen eval) |
| `base_120m_ternary.bt2i` | 140.79M, 512×512, Ternary LUT | `48.96 MB` | Synthetic benchmark weights (compute/memory scaling only) |

*(Note: `base_120m_w8a7.bt2i` at `148 MB` is excluded from Git due to GitHub's 100 MB file limit; run `bench_native` locally to generate it.)*

## Trained Prompt Vocabulary (`scene-micro v2.1`)
Combine any of the 720 compositional prompts (111 held-out combinations evaluate cleanly):
- **Skies:** `blue sky`, `sunset sky`, `night sky`, `purple twilight`, `golden dawn`
- **Celestials:** `bright sun`, `white moon`, `golden star`
- **Positions:** `left`, `center`, `right`
- **Terrains:** `dark ocean`, `green hills`, `snowy mountains`, `desert dunes`
- **Objects:** `pine tree`, `red house`, `sailboat`, `lighthouse`

## Benchmarks (Wave 2.1 — 4-core Skylake-SP @ 2.0 GHz)
- **Scene-Micro v2.1 (`train_demo`, 6 unseen prompts, `6/6` sky/terrain/celestial):**
  - Stage-A AE-v2.1: `29.47 dB` val / `30.01 dB` oracle (`edge_L1=0.0263`)
  - FP32 2-step: `26.29 dB` | W8A7+FWHT 2-step: `26.28 dB` | **Ternary+SVD8+EMA 2-step: `26.24 dB`** (`-0.05 dB` vs FP32)
  - Chromium 4T Ternary: `38.9 ms` warm (`47.3 ms` cold, `16.01 MB` Arena)
- **Base-120M Ternary 512×512:**
  - Node V8 Wasm 4T (1-step): `644.4 ms` (`46.15 GMAC/s`, `48.05 MB` Arena)
  - Headless Chromium 4T (verify): `1,196.3 ms` (`48.05 MB` Arena)

See [docs/BOTTLENECK_LEDGER.md](docs/BOTTLENECK_LEDGER.md) for the full empirical breakdown.

## Local Build & Run
Requirements: Clang 18+ with `lld` (`wasm32` target), Node.js 20+.

```bash
bash scripts/build.sh            # Builds web/bt2i.wasm, web/bt2i_st.wasm, build/bench_native, build/train_demo
./build/bench_native --test-all  # Runs native correctness & ablation suite
node web/server.mjs              # Serves http://localhost:8787 with COOP/COEP headers
```
