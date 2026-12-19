# `bt2i` — Browser CPU Text-to-Image Engine (Pure C++20 / WebAssembly)

Zero-dependency freestanding C++20 text-to-image inference engine and pure C++20 trainer running **entirely on CPU inside the browser** via WebAssembly SIMD128, Relaxed SIMD, and `SharedArrayBuffer` Atomics (with an automatic single-thread plain-SIMD128 fallback).

**Live Studio:** [https://77ethers.github.io/browser-t2i-cpp/](https://77ethers.github.io/browser-t2i-cpp/)

## Key Features
- **Zero-dependency freestanding Wasm runtime** — no Emscripten, no ONNX, no PyTorch, no `malloc` (`web/bt2i.wasm`: `275.1 KB` multi-thread Relaxed SIMD + Atomics; `web/bt2i_st.wasm`: `246.5 KB` universal 1-thread plain-SIMD128 fallback).
- **Dual browser mode** — `web/coi-serviceworker.js` enables Cross-Origin Isolation (`COOP`/`COEP`/`CORP`) on static hosts like GitHub Pages for 4-thread `SharedArrayBuffer` (while bypassing cross-origin Hugging Face CDN fetches), and gracefully falls back to `bt2i_st.wasm` (1T) if isolation or Relaxed SIMD is unavailable.
- **Open-vocabulary 1-step 512×512 (`SDXS-512` tab)** — full freestanding C++20 `CLIP-ViT-L/14` + binary BPE tokenizer (`clip.bpe`), pruned 3-stage `SDXS-512-DreamShaper` UNet (`t=999` pre-folded, `W8A7+FWHT`), and strip-tiled `TAESD` decoder (`max_u8_diff=0`).
- **Wave 2.1 Quality Architecture (`Scene-Micro` tab)** — `f8c24` latent space, ConvNeXt-refined `TinyDecoder` (`{112, 80, 56, 32}`) with exact 2-step backward-halo strip tiling (`0.00e+00` error), `SubLN`, `SVDQuant` rank-8 low-rank residual branch, 2-bucket timestep activation clipping, and CFG-folded 1–2 step `MeanFlow` with EMA.
- **Native integer compute kernels** — W8A7 `i32x4.relaxed_dot_i8x16_i7x16_add` + FWHT outlier rotation, and 1.58-bit Ternary T-MAC swizzle LUT with `MC=4` L1-resident outer loop.
- **Zero-copy `.bt2i` format + OPFS streaming cache** — streams straight into Wasm linear memory with static 64B-aligned Arena RAM (`94.80 MB` peak for `SDXS-512`, `48.05 MB` peak for 140.79M-param `Base-120M`).

## Hosted Models
### Hugging Face Hub (Real Open-Vocabulary 512×512)
Hosted at [77ethers/bt2i-sdxs-512-dreamshaper](https://huggingface.co/77ethers/bt2i-sdxs-512-dreamshaper) and streamed directly into browser Wasm + OPFS on clicking the **SDXS-512 (Real)** tab (`423.74 MB` total):

| File | Component | Format | Size |
|---|---|---|---:|
| `sdxs_clip_w8a7.bt2i` | OpenAI CLIP-ViT-L/14 + `clip.bpe` | `W8A7_PACKED` + FWHT (123.06M params) | `121.80 MB` |
| `sdxs_unet_w8a7.bt2i` | Pruned 3-stage SDXS UNet (`t=999` folded) | `W8A7_PACKED` + FWHT (305.09M params) | `292.62 MB` |
| `sdxs_taesd_f32.bt2i` | `TAESD` decoder | `FP32` + packed panel (1.22M params) | `9.32 MB` |

*(Credits: [`IDKiro/sdxs-512-dreamshaper`](https://huggingface.co/IDKiro/sdxs-512-dreamshaper) under CreativeML OpenRAIL++-M and [`madebyollin/taesd`](https://github.com/madebyollin/taesd) under MIT.)*

### GitHub Pages (Instant Load, `< 4 MB` initial)
| Model | Params / Config | Size | Notes |
|---|---|---:|---|
| `scene_micro_ternary.bt2i` | `f8c24`, Ternary+SVD8+EMA | `3.86 MB` | Trained pure C++20 on 720-scene vocab (`26.24 dB` unseen eval) |
| `scene_micro_w8a7.bt2i` | `f8c24`, W8A7+FWHT | `4.12 MB` | Trained pure C++20 (`26.28 dB` unseen eval) |
| `scene_micro_fp32.bt2i` | `f8c24`, FP32 SIMD128 | `9.76 MB` | Trained pure C++20 (`26.29 dB` unseen eval) |
| `base_120m_ternary.bt2i` | 140.79M, 512×512, Ternary LUT | `48.96 MB` | Synthetic benchmark weights (compute/memory scaling only) |

*(Note: `base_120m_w8a7.bt2i` at `148 MB` and the `424 MB` SDXS `.bt2i` files are excluded from Git due to GitHub's 100 MB file limit.)*

## Trained Prompt Vocabulary (`scene-micro v2.1`)
Combine any of the 720 compositional prompts (111 held-out combinations evaluate cleanly):
- **Skies:** `blue sky`, `sunset sky`, `night sky`, `purple twilight`, `golden dawn`
- **Celestials:** `bright sun`, `white moon`, `golden star`
- **Positions:** `left`, `center`, `right`
- **Terrains:** `dark ocean`, `green hills`, `snowy mountains`, `desert dunes`
- **Objects:** `pine tree`, `red house`, `sailboat`, `lighthouse`

## Benchmarks (4-core Skylake-SP @ 2.0 GHz)
- **SDXS-512-DreamShaper (Open-Vocabulary 512×512, 1-step, `283.10 GMACs`):**
  - `W8A7` vs `W8A7+FWHT` (PSNR vs native FP32, 0% size overhead): `oldman` `16.00 -> 22.71 dB` (+6.71 dB), `stars_ocean` `18.39 -> 24.35 dB` (+5.96 dB), `fox` `14.40 -> 21.43 dB` (+7.03 dB)
  - Node V8 Wasm 4T: `7,010.1 ms` (`CLIP 296.8 ms`, `UNet 3,625.5 ms`, `TAESD 3,087.8 ms` | `40.38 GMAC/s`, `94.80 MB` Arena, `24.51 dB` vs native FP32)
  - Headless Chromium 4T (live HF CORS + `coi-serviceworker.js`): `7,704.0 ms` (`94.80 MB` Arena; `423.74 MB` streamed in `27.26 s`, then cached in OPFS)
- **Scene-Micro v2.1 (`train_demo`, 6 unseen prompts, `6/6` sky/terrain/celestial):**
  - Stage-A AE-v2.1: `29.47 dB` val / `30.01 dB` oracle (`edge_L1=0.0263`)
  - FP32 2-step: `26.29 dB` | W8A7+FWHT 2-step: `26.28 dB` | **Ternary+SVD8+EMA 2-step: `26.24 dB`** (`-0.05 dB` vs FP32)
  - Chromium 4T Ternary: `37.99 ms` (`16.01 MB` Arena)
- **Base-120M Ternary 512×512:**
  - Headless Chromium 4T (verify): `1,174.3 ms` (`48.05 MB` Arena)

See [docs/BOTTLENECK_LEDGER.md](docs/BOTTLENECK_LEDGER.md) for the full empirical breakdown.

## Local Build & Run
Requirements: Clang 18+ with `lld` (`wasm32` target), Node.js 20+.

```bash
bash scripts/build.sh            # Builds web/bt2i.wasm, web/bt2i_st.wasm, build/bench_native, build/train_demo
./build/bench_native --test-all  # Runs native correctness & ablation suite
node web/server.mjs              # Serves http://localhost:8787 with COOP/COEP headers
```
