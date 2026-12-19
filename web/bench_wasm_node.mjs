import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';

const ROOT = path.resolve(import.meta.dirname, '..');
const WASM_PATH = path.join(ROOT, 'web', 'bt2i.wasm');

const STAGE_NAMES = [
  'Tokenizer', 'TextEncoder', 'DiT_AdaLN', 'DiT_Norm_FWHT',
  'DiT_QKV_Out_Proj', 'DiT_FlashAttn', 'DiT_CrossAttn', 'DiT_FFN',
  'DiT_Output', 'Decoder_Strips'
];

function readProfile(mem, ptr) {
  const dv = new DataView(mem.buffer, ptr, 256);
  const time_us = [];
  const macs = [];
  let off = 0;
  for (let i = 0; i < 10; i++) { time_us.push(Number(dv.getBigUint64(off, true))); off += 8; }
  for (let i = 0; i < 10; i++) { macs.push(Number(dv.getBigUint64(off, true))); off += 8; }
  const total_us = Number(dv.getBigUint64(off, true)); off += 8;
  const total_macs = Number(dv.getBigUint64(off, true)); off += 8;
  const peak_arena_bytes = Number(dv.getBigUint64(off, true)); off += 8;
  const steps_run = dv.getUint32(off, true); off += 4;
  const cfg_passes = dv.getUint32(off, true); off += 4;
  const threads_used = dv.getUint32(off, true); off += 4;
  const precision_tier = dv.getUint32(off, true); off += 4;
  const output_w = dv.getUint32(off, true); off += 4;
  const output_h = dv.getUint32(off, true); off += 4;
  const latent_h = dv.getUint32(off, true); off += 4;
  const latent_w = dv.getUint32(off, true); off += 4;
  const weight_bytes = dv.getUint32(off, true); off += 4;
  return {
    time_us, macs, total_us, total_macs, peak_arena_bytes,
    steps_run, cfg_passes, threads_used, precision_tier,
    output_w, output_h, latent_h, latent_w, weight_bytes
  };
}

function printProfile(label, prof) {
  const totalMs = prof.total_us / 1000;
  const gmac = prof.total_macs / 1e9;
  const gmacs = totalMs > 0 ? gmac / (totalMs / 1000) : 0;
  console.log(`\n[${label}] total=${totalMs.toFixed(1)} ms | ${gmac.toFixed(2)} GMACs | ${gmacs.toFixed(2)} GMAC/s | peak_arena=${(prof.peak_arena_bytes / 1048576).toFixed(2)} MB | threads=${prof.threads_used}`);
  for (let i = 0; i < STAGE_NAMES.length; i++) {
    const ms = prof.time_us[i] / 1000;
    if (ms < 0.01 && prof.macs[i] === 0) continue;
    const pct = prof.total_us > 0 ? (100 * prof.time_us[i] / prof.total_us) : 0;
    const sg = prof.macs[i] / 1e9;
    console.log(`  ${STAGE_NAMES[i].padEnd(18)} ${ms.toFixed(2).padStart(8)} ms (${pct.toFixed(1).padStart(5)}%) | ${sg.toFixed(3).padStart(7)} GMACs`);
  }
}

function writeCStr(mem, offset, str) {
  const enc = new TextEncoder().encode(str);
  const view = new Uint8Array(mem.buffer, offset, enc.length + 1);
  view.set(enc);
  view[enc.length] = 0;
}

if (!isMainThread) {
  const { mod, mem, tid, sp, mode, args } = workerData;
  const imports = {
    env: {
      memory: mem,
      bt2i_host_now_us: () => performance.now() * 1000.0
    }
  };
  const inst = new WebAssembly.Instance(mod, imports);
  const exp = inst.exports;
  exp.bt2i_set_stack_pointer(sp);

  if (mode === 'helper') {
    exp.bt2i_worker_main(tid);
  } else if (mode === 'coord') {
    const statsPtr = args.statsPtr;
    const statsView = new Float64Array(mem.buffer, statsPtr, 4);
    const out = {};

    if (args.task === 'suite') {
      // 0. Exact kernel verification in V8 Wasm
      exp.bt2i_set_threads(4);
      const vcode = exp.bt2i_verify_kernels_wasm();
      out.verifyCode = vcode;
      if (vcode !== 0) {
        parentPort.postMessage(out);
        process.exit(0);
      }

      // 1. Roofline Proof: M=1 (LLM decode) vs M=256 (Spatial T2I) on [M, 768] x [768, 3072]
      exp.bt2i_set_threads(1);
      out.roofline = {
        m1_fp32:   exp.bt2i_bench_gemm(1, 1,   3072, 768, 20, 0, statsPtr),
        m1_w4:     exp.bt2i_bench_gemm(4, 1,   3072, 768, 20, 0, statsPtr),
        m1_w8a7:   exp.bt2i_bench_gemm(2, 1,   3072, 768, 20, 0, statsPtr),
        m1_tern:   exp.bt2i_bench_gemm(3, 1,   3072, 768, 20, 0, statsPtr),
        m256_fp32: exp.bt2i_bench_gemm(1, 256, 3072, 768, 2,  0, statsPtr),
        m256_w4:   exp.bt2i_bench_gemm(4, 256, 3072, 768, 1,  0, statsPtr),
      };

      // 2. Bottleneck 4 GEMM Tiers on [256, 768] x [768, 3072] (1T & 4T)
      out.gemm_ffn_1t = {
        scalar:    exp.bt2i_bench_gemm(0, 256, 3072, 768, 1, 0, statsPtr),
        fp32_simd: exp.bt2i_bench_gemm(1, 256, 3072, 768, 3, 0, statsPtr),
        w8a7_full: exp.bt2i_bench_gemm(2, 256, 3072, 768, 5, 1, statsPtr),
        w8a7_kern: exp.bt2i_bench_gemm_kernel_only(2, 256, 3072, 768, 5),
        tern_full: exp.bt2i_bench_gemm(3, 256, 3072, 768, 5, 1, statsPtr),
        tern_kern: exp.bt2i_bench_gemm_kernel_only(3, 256, 3072, 768, 5),
        w4_naive:  exp.bt2i_bench_gemm(4, 256, 3072, 768, 1, 0, statsPtr),
      };
      exp.bt2i_set_threads(4);
      out.gemm_ffn_4t = {
        fp32_simd: exp.bt2i_bench_gemm(1, 256, 3072, 768, 3, 0, statsPtr),
        w8a7_full: exp.bt2i_bench_gemm(2, 256, 3072, 768, 5, 1, statsPtr),
        w8a7_kern: exp.bt2i_bench_gemm_kernel_only(2, 256, 3072, 768, 5),
        tern_full: exp.bt2i_bench_gemm(3, 256, 3072, 768, 5, 1, statsPtr),
        tern_kern: exp.bt2i_bench_gemm_kernel_only(3, 256, 3072, 768, 5),
      };

      // 3. Bottleneck 2 Attention Ablation: Naive vs Flash Tiled at N=256, 1024, 4096 (D=768, 12 heads)
      exp.bt2i_set_threads(1);
      const attn_1024_naive = exp.bt2i_bench_attention(1024, 768, 12, 0, statsPtr);
      const attn_1024_naive_ram = statsView[1];
      const attn_1024_flash = exp.bt2i_bench_attention(1024, 768, 12, 1, statsPtr);
      const attn_1024_flash_ram = statsView[1];

      const attn_256_naive = exp.bt2i_bench_attention(256, 768, 12, 0, statsPtr);
      const attn_256_naive_ram = statsView[1];
      const attn_256_flash = exp.bt2i_bench_attention(256, 768, 12, 1, statsPtr);
      const attn_256_flash_ram = statsView[1];

      exp.bt2i_set_threads(4);
      const attn_256_flash_4t = exp.bt2i_bench_attention(256, 768, 12, 1, statsPtr);

      // Measure 4096 naive (or flash) to show f8 explosion
      exp.bt2i_set_threads(1);
      const attn_4096_flash = exp.bt2i_bench_attention(4096, 768, 12, 1, statsPtr);
      const attn_4096_flash_ram = statsView[1];

      out.attention = {
        n256_naive_us: attn_256_naive, n256_naive_mb: attn_256_naive_ram / 1048576,
        n256_flash_us: attn_256_flash, n256_flash_mb: attn_256_flash_ram / 1048576,
        n256_flash_4t_us: attn_256_flash_4t,
        n1024_naive_us: attn_1024_naive, n1024_naive_mb: attn_1024_naive_ram / 1048576,
        n1024_flash_us: attn_1024_flash, n1024_flash_mb: attn_1024_flash_ram / 1048576,
        n4096_flash_us: attn_4096_flash, n4096_flash_mb: attn_4096_flash_ram / 1048576,
      };

      // 4. Bottleneck 3 Wide Decoder Baseline (one 512x512 128ch 3x3 conv stage)
      out.wide_dec_stage_us = exp.bt2i_bench_wide_decoder_stage(512, 512, 128, 128);
    } else if (args.task === 'infer') {
      const tLoad0 = performance.now();
      const okLoad = exp.bt2i_load_model(args.modelPtr, args.modelSize);
      const loadMs = performance.now() - tLoad0;
      if (!okLoad) {
        parentPort.postMessage({ error: 'bt2i_load_model failed' });
        process.exit(1);
      }
      const w = exp.bt2i_get_img_w();
      const h = exp.bt2i_get_img_h();
      writeCStr(mem, args.promptPtr, args.prompt);
      const results = [];
      for (const nt of args.threadList) {
        exp.bt2i_set_threads(nt);
        // Optional warmup run for first thread count if requested
        if (args.warmup) {
          exp.bt2i_generate(args.promptPtr, args.steps, args.cfgPasses, args.guidance, 42, 0, args.rgbaPtr, args.flags);
        }
        const ok = exp.bt2i_generate(args.promptPtr, args.steps, args.cfgPasses, args.guidance, 42, 0, args.rgbaPtr, args.flags);
        const prof = readProfile(mem, exp.bt2i_get_profile_ptr());
        results.push({ ok, nt, loadMs, prof, w, h });
      }
      out.results = results;
    }

    parentPort.postMessage(out);
  }
} else {
  const modeArg = process.argv[2] || 'all';
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const mod = new WebAssembly.Module(wasmBytes);
  // 512 MiB shared memory (8192 pages of 64 KiB) — plenty for 142M W8A7 + Arena + stacks
  const mem = new WebAssembly.Memory({ initial: 8192, maximum: 16384, shared: true });
  const mainInst = new WebAssembly.Instance(mod, {
    env: { memory: mem, bt2i_host_now_us: () => performance.now() * 1000.0 }
  });
  const exp = mainInst.exports;
  const ARENA_BYTES = 180 * 1024 * 1024;
  exp.bt2i_init(4, ARENA_BYTES);
  const arenaBase = exp.bt2i_get_arena_base();
  const dataBase = (arenaBase + ARENA_BYTES + 63) & ~63;
  const statsPtr = dataBase;
  const promptPtr = dataBase + 256;
  const modelPtr = dataBase + 4096;
  const rgbaPtr = modelPtr + 200 * 1024 * 1024;

  // Spawn 3 helper workers
  const helpers = [];
  for (let t = 1; t < 4; t++) {
    helpers.push(new Worker(new URL(import.meta.url), {
      workerData: { mod, mem, tid: t, sp: exp.bt2i_get_worker_sp(t), mode: 'helper' }
    }));
  }
  while (exp.bt2i_get_ready_workers() < 3) {
    Atomics.wait(new Int32Array(mem.buffer), 0, 0, 5);
  }

  const runCoord = (args) => new Promise((resolve, reject) => {
    const coord = new Worker(new URL(import.meta.url), {
      workerData: { mod, mem, tid: 0, sp: exp.bt2i_get_worker_sp(0), mode: 'coord', args }
    });
    coord.once('message', (m) => {
      coord.once('exit', () => resolve(m));
    });
    coord.once('error', reject);
  });

  const shutdown = async () => {
    exp.bt2i_stop_workers();
    await Promise.all(helpers.map(w => new Promise(r => w.once('exit', r))));
  };

  console.log(`=== bt2i V8 WebAssembly Benchmark Suite (Node ${process.version}, bt2i.wasm=${wasmBytes.length} bytes) ===`);

  if (modeArg === 'all' || modeArg === 'suite') {
    const res = await runCoord({ task: 'suite', statsPtr });
    if (res.verifyCode !== 0) {
      console.error(`[FAIL] bt2i_verify_kernels_wasm returned ${res.verifyCode}`);
      await shutdown();
      process.exit(1);
    }
    console.log('[PASS] V8 Wasm exact kernel verification (FP32 SIMD, W8A7 0 int err, Ternary LUT 0 int err, FlashAttn)');

    const macFFN = 256 * 3072 * 768; // 0.604 GMACs
    const gops = (mac, us) => ((2 * mac / 1e9) / (us / 1e6)).toFixed(2);
    console.log('\n--- Roofline Trap Proof: [M, 768] x [768, 3072] (1T V8 Wasm) ---');
    console.log(`  M=1   (LLM Decode) : FP32=${(res.roofline.m1_fp32/1000).toFixed(3)} ms | W4->FP32=${(res.roofline.m1_w4/1000).toFixed(3)} ms | W8A7=${(res.roofline.m1_w8a7/1000).toFixed(3)} ms | Ternary=${(res.roofline.m1_tern/1000).toFixed(3)} ms`);
    console.log(`  M=256 (Spatial T2I): FP32=${(res.roofline.m256_fp32/1000).toFixed(2)} ms | W4->FP32=${(res.roofline.m256_w4/1000).toFixed(2)} ms (${(res.roofline.m256_w4/res.roofline.m256_fp32).toFixed(2)}x slower!)`);

    console.log('\n--- Bottleneck 4: GEMM Tiers [256, 768] x [768, 3072] (0.604 GMAC / 1.208 GOP) ---');
    const printRow = (label, us) => console.log(`  ${label.padEnd(20)} ${(us/1000).toFixed(2).padStart(8)} ms | ${gops(macFFN, us).padStart(6)} GOPS | ${(res.gemm_ffn_1t.scalar/us).toFixed(1).padStart(5)}x vs scalar | ${(res.gemm_ffn_1t.fp32_simd/us).toFixed(2).padStart(5)}x vs FP32-1T`);
    printRow('1T Tier0 Scalar',    res.gemm_ffn_1t.scalar);
    printRow('1T Tier4 W4->FP32',  res.gemm_ffn_1t.w4_naive);
    printRow('1T Tier1 FP32 SIMD', res.gemm_ffn_1t.fp32_simd);
    printRow('1T Tier2 W8A7 full', res.gemm_ffn_1t.w8a7_full);
    printRow('1T Tier2 W8A7 kern', res.gemm_ffn_1t.w8a7_kern);
    printRow('1T Tier3 Tern full', res.gemm_ffn_1t.tern_full);
    printRow('1T Tier3 Tern kern', res.gemm_ffn_1t.tern_kern);
    printRow('4T Tier1 FP32 SIMD', res.gemm_ffn_4t.fp32_simd);
    printRow('4T Tier2 W8A7 full', res.gemm_ffn_4t.w8a7_full);
    printRow('4T Tier2 W8A7 kern', res.gemm_ffn_4t.w8a7_kern);
    printRow('4T Tier3 Tern full', res.gemm_ffn_4t.tern_full);
    printRow('4T Tier3 Tern kern', res.gemm_ffn_4t.tern_kern);

    console.log('\n--- Bottleneck 2: Attention Spatial Scaling & Cache-Tiled Flash CPU (D=768, 12 heads) ---');
    const a = res.attention;
    console.log(`  N=256  (f32): Naive=${(a.n256_naive_us/1000).toFixed(2)} ms (${a.n256_naive_mb.toFixed(2)} MB) | Flash-1T=${(a.n256_flash_us/1000).toFixed(2)} ms (${a.n256_flash_mb.toFixed(2)} MB) | Flash-4T=${(a.n256_flash_4t_us/1000).toFixed(2)} ms`);
    console.log(`  N=1024 (f16): Naive=${(a.n1024_naive_us/1000).toFixed(2)} ms (${a.n1024_naive_mb.toFixed(2)} MB) | Flash-1T=${(a.n1024_flash_us/1000).toFixed(2)} ms (${a.n1024_flash_mb.toFixed(2)} MB)`);
    console.log(`  N=4096 (f8) : Flash-1T=${(a.n4096_flash_us/1000).toFixed(2)} ms (${a.n4096_flash_mb.toFixed(2)} MB)  [${(a.n4096_flash_us/a.n256_flash_us).toFixed(1)}x slower than N=256!]`);

    console.log(`\n--- Bottleneck 3: Single 512x512 128ch 3x3 Wide Conv Stage (1T V8) ---`);
    console.log(`  1 conv stage (128->128 @ 512x512, ~38.7 GMAC): ${(res.wide_dec_stage_us/1000).toFixed(1)} ms (~${(res.wide_dec_stage_us/1000*8).toFixed(1)} ms projected for full ~300 GMAC SD-VAE!)`);
  }

  // Full Base-120M 512x512 end-to-end runs
  if (modeArg === 'all' || modeArg === 'full142m') {
    for (const [label, fname] of [
      ['Base-120M Ternary LUT', 'base_120m_ternary.bt2i'],
      ['Base-120M W8A7 Dot',    'base_120m_w8a7.bt2i'],
    ]) {
      const fpath = path.join(ROOT, 'web', 'models', fname);
      if (!fs.existsSync(fpath)) continue;
      const bytes = fs.readFileSync(fpath);
      new Uint8Array(mem.buffer, modelPtr, bytes.length).set(bytes);
      const r = await runCoord({
        task: 'infer', modelPtr, modelSize: bytes.length,
        promptPtr, rgbaPtr, prompt: 'a serene mountain lake at golden sunset',
        steps: 1, cfgPasses: 1, guidance: 5.0, flags: 0,
        threadList: [1, 2, 4], warmup: true
      });
      console.log(`\n=== ${label} (${(bytes.length / 1048576).toFixed(2)} MB, zero-copy load=${r.results[0].loadMs.toFixed(2)} ms) ===`);
      for (const item of r.results) {
        printProfile(`${label} ${item.nt}T`, item.prof);
      }
    }

    // Bottleneck 1: Compare 30-step x 2 CFG projection vs 2-step vs 1-step using Ternary 4T actual run
    const ternPath = path.join(ROOT, 'web', 'models', 'base_120m_ternary.bt2i');
    if (fs.existsSync(ternPath)) {
      const bytes = fs.readFileSync(ternPath);
      new Uint8Array(mem.buffer, modelPtr, bytes.length).set(bytes);
      const r2 = await runCoord({
        task: 'infer', modelPtr, modelSize: bytes.length,
        promptPtr, rgbaPtr, prompt: 'a serene mountain lake at golden sunset',
        steps: 2, cfgPasses: 1, guidance: 5.0, flags: 0,
        threadList: [4], warmup: false
      });
      printProfile('Base-120M Ternary 4T (2-step CFG-folded)', r2.results[0].prof);
      // Compare against untiled decoder (1T) to show strip-tiling benefit
      const rUntiled = await runCoord({
        task: 'infer', modelPtr, modelSize: bytes.length,
        promptPtr, rgbaPtr, prompt: 'a serene mountain lake at golden sunset',
        steps: 1, cfgPasses: 1, guidance: 5.0, flags: 4, // bit2 = untiled
        threadList: [4], warmup: false
      });
      console.log(`  Decoder compare: Strip-Tiled(4T)=${(r2.results[0].prof.time_us[9]/1000).toFixed(2)} ms (peak=${(r2.results[0].prof.peak_arena_bytes/1048576).toFixed(1)} MB) vs Un-Tiled=${(rUntiled.results[0].prof.time_us[9]/1000).toFixed(2)} ms (peak=${(rUntiled.results[0].prof.peak_arena_bytes/1048576).toFixed(1)} MB)`);
    }
  }

  // Trained scene-micro verification inside V8 Wasm
  if (modeArg === 'scene') {
    const prompts = [
      'sunset sky bright sun left dark ocean sailboat',
      'night sky white moon right green hills pine tree',
      'blue sky golden star center snowy mountains red house',
      'purple twilight bright sun center desert dunes lighthouse',
      'golden dawn white moon left dark ocean lighthouse',
      'blue sky bright sun right green hills red house',
    ];
    for (const [tag, fname] of [
      ['fp32', 'scene_micro_fp32.bt2i'],
      ['w8a7', 'scene_micro_w8a7.bt2i'],
      ['ternary', 'scene_micro_ternary.bt2i'],
    ]) {
      const fpath = path.join(ROOT, 'web', 'models', fname);
      if (!fs.existsSync(fpath)) continue;
      const bytes = fs.readFileSync(fpath);
      new Uint8Array(mem.buffer, modelPtr, bytes.length).set(bytes);
      for (let i = 0; i < prompts.length; i++) {
        const r = await runCoord({
          task: 'infer', modelPtr, modelSize: bytes.length,
          promptPtr, rgbaPtr, prompt: prompts[i],
          steps: 2, cfgPasses: 1, guidance: 1.0, flags: 8, // bit3: scene_vocab
          threadList: [4], warmup: false
        });
        const outPath = path.join(ROOT, 'build', `wasm_${tag}_${i}.rgba`);
        fs.writeFileSync(outPath, new Uint8Array(mem.buffer.slice(rgbaPtr, rgbaPtr + 64 * 64 * 4)));
        if (i === 0) {
          const r1 = await runCoord({
            task: 'infer', modelPtr, modelSize: bytes.length,
            promptPtr, rgbaPtr, prompt: prompts[i],
            steps: 1, cfgPasses: 1, guidance: 1.0, flags: 8,
            threadList: [4], warmup: false
          });
          console.log(`[Wasm scene-micro ${tag}] size=${(bytes.length/1024).toFixed(1)} KB | load=${r.results[0].loadMs.toFixed(2)} ms | 2-step=${(r.results[0].prof.total_us/1000).toFixed(2)} ms | 1-step=${(r1.results[0].prof.total_us/1000).toFixed(2)} ms`);
        }
      }
    }
  }

  await shutdown();
}
