#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build web/models docs

echo "[1/3] Building freestanding web/bt2i.wasm (Clang 18, SIMD128 + Relaxed SIMD + Atomics)..."
clang++ --target=wasm32 -fuse-ld=lld -std=c++20 -O3 -fno-exceptions -fno-rtti \
    -ffunction-sections -fdata-sections \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
    -msimd128 -mrelaxed-simd -matomics -mbulk-memory -mmutable-globals -nostdlib \
    -Iinclude \
    -Wl,--no-entry -Wl,--import-memory -Wl,--shared-memory -Wl,--max-memory=2147483648 \
    -Wl,--gc-sections -Wl,--export=__heap_base -Wl,--export-dynamic -Wl,--strip-debug \
    src/wasm_entry.cpp \
    -o web/bt2i.wasm

ls -lh web/bt2i.wasm

echo "[1b/3] Building single-thread plain-SIMD128 fallback web/bt2i_st.wasm..."
clang++ --target=wasm32 -fuse-ld=lld -std=c++20 -O3 -fno-exceptions -fno-rtti \
    -ffunction-sections -fdata-sections \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
    -msimd128 -mbulk-memory -mmutable-globals -nostdlib \
    -Iinclude \
    -Wl,--no-entry -Wl,--import-memory -Wl,--max-memory=2147483648 \
    -Wl,--gc-sections -Wl,--export=__heap_base -Wl,--export-dynamic -Wl,--strip-debug \
    src/wasm_entry.cpp \
    -o web/bt2i_st.wasm

ls -lh web/bt2i_st.wasm

echo "[2/3] Building native build/bench_native (AVX2/FMA/AVX-512)..."
clang++ -std=c++20 -O3 -march=native -pthread -fno-exceptions -fno-rtti \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
    -Iinclude \
    src/bench_native.cpp \
    -o build/bench_native -lm

if [ -f src/train_demo.cpp ]; then
  echo "[3/3] Building native build/train_demo..."
  clang++ -std=c++20 -O3 -march=native -pthread -fno-exceptions -fno-rtti \
      -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
      -Iinclude \
      src/train_demo.cpp \
      -o build/train_demo -lm
else
  echo "[3/3] Skipping build/train_demo (src/train_demo.cpp not yet created)"
fi

if [ -f src/convert_sdxs.cpp ]; then
  echo "[3b/3] Building native build/convert_sdxs & build/test_sdxs..."
  clang++ -std=c++20 -O3 -march=native -pthread -fno-exceptions -fno-rtti \
      -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
      -Iinclude \
      src/convert_sdxs.cpp \
      -o build/convert_sdxs -lm
  clang++ -std=c++20 -O3 -march=native -pthread -fno-exceptions -fno-rtti \
      -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
      -Iinclude \
      src/test_sdxs.cpp \
      -o build/test_sdxs -lm
fi

echo "Build complete."
