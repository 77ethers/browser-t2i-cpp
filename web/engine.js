// Browser controller for bt2i zero-dependency freestanding C++/Wasm engine.
// Manages Cross-Origin Isolation detection, OPFS caching, zero-copy .bt2i streaming
// straight into shared WebAssembly.Memory, and the Coordinator + Helper worker pool.

export const STAGE_NAMES = [
  'Tokenizer', 'TextEncoder', 'DiT AdaLN', 'RMSNorm / FWHT',
  'QKV + RoPE2D', 'Flash CPU Attn', 'Cross-Attn', 'SwiGLU FFN',
  'Output Proj', 'TinyDecoder Strips'
];

export const STAGE_COLORS = [
  '#94a3b8', '#38bdf8', '#818cf8', '#a78bfa',
  '#f472b6', '#fb7185', '#fb923c', '#facc15',
  '#4ade80', '#2dd4bf'
];

async function readFromOpfs(key) {
  try {
    if (!navigator.storage?.getDirectory) return null;
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle(key, { create: false });
    const file = await fh.getFile();
    return new Uint8Array(await file.arrayBuffer());
  } catch { return null; }
}

async function writeToOpfs(key, bytes) {
  try {
    if (!navigator.storage?.getDirectory) return;
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle(key, { create: true });
    const writable = await fh.createWritable();
    await writable.write(bytes);
    await writable.close();
  } catch { /* Graceful fallback when OPFS unavailable or restricted */ }
}

export const SDXS_FILES = [
  { key: 'clip',  file: 'sdxs_clip_w8a7.bt2i',  cacheKey: 'bt2i_sdxs_fwht_clip_v1',  approxBytes: 127716000 },
  { key: 'unet',  file: 'sdxs_unet_w8a7.bt2i',  cacheKey: 'bt2i_sdxs_fwht_unet_v1',  approxBytes: 306834000 },
  { key: 'taesd', file: 'sdxs_taesd_f32.bt2i',  cacheKey: 'bt2i_sdxs_fwht_taesd_v1', approxBytes: 9772000 },
];

function ensureMemoryBytes(memory, bytesNeeded) {
  const cur = memory.buffer.byteLength;
  if (bytesNeeded <= cur) return;
  const pages = Math.ceil((bytesNeeded - cur) / 65536);
  memory.grow(pages);
}

async function deleteOpfsEntry(key) {
  try {
    if (!navigator.storage?.getDirectory) return;
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(key);
  } catch { /* ignore */ }
}

async function streamFileIntoWasm(memory, startPtr, url, cacheKey, approxBytes, onChunk, skipCache = false) {
  let root = null;
  try {
    if (navigator.storage?.getDirectory) root = await navigator.storage.getDirectory();
  } catch { root = null; }

  if (root && !skipCache) {
    try {
      const fh = await root.getFileHandle(cacheKey, { create: false });
      const file = await fh.getFile();
      if (file.size > 0) {
        const total = file.size;
        const reader = file.stream().getReader();
        let written = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          ensureMemoryBytes(memory, startPtr + written + value.byteLength);
          new Uint8Array(memory.buffer, startPtr + written, value.byteLength).set(value);
          written += value.byteLength;
          onChunk(written, total, true);
        }
        return { bytes: written, cached: true };
      }
    } catch { /* miss or unreadable OPFS entry */ }
  }

  const resp = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  const cl = Number(resp.headers.get('content-length')) || 0;
  const total = cl > 0 ? cl : approxBytes;

  let writable = null;
  let opfsOk = false;
  if (root) {
    try {
      const fh = await root.getFileHandle(cacheKey, { create: true });
      writable = await fh.createWritable();
      opfsOk = true;
    } catch { writable = null; opfsOk = false; }
  }

  const reader = resp.body.getReader();
  let written = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      ensureMemoryBytes(memory, startPtr + written + value.byteLength);
      new Uint8Array(memory.buffer, startPtr + written, value.byteLength).set(value);
      written += value.byteLength;
      if (opfsOk && writable) {
        try {
          await writable.write(value);
        } catch {
          opfsOk = false;
          try { await writable.abort(); } catch {}
          writable = null;
        }
      }
      onChunk(written, total, false);
    }
    if (opfsOk && writable) {
      try { await writable.close(); } catch { await deleteOpfsEntry(cacheKey); }
    }
  } catch (err) {
    if (writable) {
      try { await writable.abort(); } catch {}
    }
    await deleteOpfsEntry(cacheKey);
    throw err;
  }
  return { bytes: written, cached: false };
}

export class BT2IEngine {
  constructor() {
    this.module = null;
    this.memory = null;
    this.coord = null;
    this.helpers = [];
    this.layout = null;
    this.mainExp = null;
    this.maxThreads = 1;
    this.wasmBytes = 0;
    this.wasmFile = 'bt2i.wasm';
    this.isSharedMode = false;
    this.loadedModel = null;
    this.loadedBytes = 0;
    this.sdxsLoaded = false;
    this.sdxsBytes = 0;
    this.sdxsCachedCount = 0;
    this.isIsolated = Boolean(window.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined');
    this.reqId = 0;
  }

  async init(onLog = () => {}) {
    const hw = navigator.hardwareConcurrency || 4;

    if (this.isIsolated) {
      try {
        this.maxThreads = Math.max(1, Math.min(4, hw));
        this.wasmFile = 'bt2i.wasm';
        onLog(`Fetching web/bt2i.wasm...`);
        const resp = await fetch('./bt2i.wasm');
        if (!resp.ok) throw new Error(`Failed to fetch bt2i.wasm: HTTP ${resp.status}`);
        const wasmBuf = await resp.arrayBuffer();
        this.wasmBytes = wasmBuf.byteLength;
        this.module = await WebAssembly.compile(wasmBuf);

        // 384 MiB initial shared memory, grows up to 1 GiB on demand for SDXS-512 (424 MB + 128 MB Arena)
        this.memory = new WebAssembly.Memory({
          initial: 6144,
          maximum: 16384,
          shared: true,
        });

        const mainInst = await WebAssembly.instantiate(this.module, {
          env: {
            memory: this.memory,
            bt2i_host_now_us: () => performance.now() * 1000.0,
          }
        });
        this.mainExp = mainInst.exports;
        const ARENA_BYTES = 128 * 1024 * 1024;
        this.mainExp.bt2i_init(this.maxThreads, ARENA_BYTES);
        const arenaBase = this.mainExp.bt2i_get_arena_base();
        const dataBase = (arenaBase + ARENA_BYTES + 63) & ~63;
        const modelPtr = dataBase + 4096;
        const rgbaPtr = modelPtr + 176 * 1024 * 1024;
        const sdxsBase = (rgbaPtr + 4 * 1024 * 1024 + 63) & ~63;
        this.layout = {
          promptPtr: dataBase + 256,
          modelPtr,
          rgbaPtr,
          sdxsBase,
        };

        // Spawn Coordinator worker (tid=0) + Helper workers (tid=1..maxThreads-1)
        const spawnWorker = (role, tid) => new Promise((resolve, reject) => {
          const w = new Worker('./worker.js', { type: 'module' });
          const onMsg = (ev) => {
            if (ev.data?.type === 'ready') { w.removeEventListener('message', onMsg); resolve(w); }
            else if (ev.data?.type === 'error') { w.removeEventListener('message', onMsg); reject(new Error(ev.data.message)); }
          };
          w.addEventListener('message', onMsg);
          w.addEventListener('error', (e) => reject(new Error(e.message || 'Worker error')));
          w.postMessage({
            type: 'init',
            role, tid,
            module: this.module,
            memory: this.memory,
            sp: this.mainExp.bt2i_get_worker_sp(tid),
            layout: this.layout,
          });
        });

        this.coord = await spawnWorker('coord', 0);
        this.helpers = [];
        for (let t = 1; t < this.maxThreads; t++) {
          this.helpers.push(await spawnWorker('helper', t));
        }
        this.isSharedMode = true;
        onLog(`Engine ready: bt2i.wasm ${(this.wasmBytes / 1024).toFixed(1)} KB, ${this.maxThreads} worker thread(s), isolated=true`);
        return;
      } catch (err) {
        if (this.coord) { this.coord.terminate(); this.coord = null; }
        for (const h of this.helpers) h.terminate();
        this.helpers = [];
        this.memory = null;
        this.mainExp = null;
        this.isSharedMode = false;
        onLog(`MT/Relaxed-SIMD unavailable (${err.message}); falling back to bt2i_st.wasm (1T SIMD128)`);
      }
    }

    // Universal single-thread plain-SIMD128 fallback (works without COOP/COEP or Relaxed SIMD)
    this.maxThreads = 1;
    this.wasmFile = 'bt2i_st.wasm';
    this.isSharedMode = false;
    onLog(`Fetching web/bt2i_st.wasm (1T plain-SIMD128 fallback)...`);
    const resp = await fetch('./bt2i_st.wasm');
    if (!resp.ok) throw new Error(`Failed to fetch bt2i_st.wasm: HTTP ${resp.status}`);
    const wasmBuf = await resp.arrayBuffer();
    this.wasmBytes = wasmBuf.byteLength;
    this.module = await WebAssembly.compile(wasmBuf);

    this.coord = await new Promise((resolve, reject) => {
      const w = new Worker('./worker.js', { type: 'module' });
      const onMsg = (ev) => {
        if (ev.data?.type === 'ready') { w.removeEventListener('message', onMsg); resolve(w); }
        else if (ev.data?.type === 'error') { w.removeEventListener('message', onMsg); reject(new Error(ev.data.message)); }
      };
      w.addEventListener('message', onMsg);
      w.addEventListener('error', (e) => reject(new Error(e.message || 'Worker error')));
      w.postMessage({
        type: 'init_st',
        module: this.module,
        arenaBytes: 128 * 1024 * 1024,
        maxModelBytes: 64 * 1024 * 1024,
      });
    });
    this.helpers = [];
    onLog(`Engine ready: bt2i_st.wasm ${(this.wasmBytes / 1024).toFixed(1)} KB, 1 thread fallback (isolated=${this.isIsolated})`);
  }

  async loadModel(modelName, onLog = () => {}) {
    const url = `./models/${modelName}`;
    const cacheKey = `bt2i_v2_1_${modelName}`;
    let bytes = await readFromOpfs(cacheKey);
    let cached = Boolean(bytes);

    if (!bytes) {
      onLog(`Downloading ${modelName}...`);
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
      bytes = new Uint8Array(await resp.arrayBuffer());
      writeToOpfs(cacheKey, bytes);
    } else {
      onLog(`OPFS cache hit for ${modelName} (${(bytes.byteLength / 1048576).toFixed(2)} MB)`);
    }

    this.loadedBytes = bytes.byteLength;

    if (this.isSharedMode) {
      // Stream straight into shared Wasm linear memory (zero-copy bind — no JSON/ONNX parsing!)
      ensureMemoryBytes(this.memory, this.layout.modelPtr + bytes.byteLength);
      new Uint8Array(this.memory.buffer, this.layout.modelPtr, bytes.byteLength).set(bytes);
    }

    return new Promise((resolve, reject) => {
      const onMsg = (ev) => {
        if (ev.data?.type === 'model_loaded') {
          this.coord.removeEventListener('message', onMsg);
          this.loadedModel = modelName;
          resolve(ev.data);
        } else if (ev.data?.type === 'error') {
          this.coord.removeEventListener('message', onMsg);
          reject(new Error(ev.data.message));
        }
      };
      this.coord.addEventListener('message', onMsg);
      if (this.isSharedMode) {
        this.coord.postMessage({ type: 'load_model', modelName, size: bytes.byteLength, cached });
      } else {
        const copy = new Uint8Array(bytes);
        this.coord.postMessage({ type: 'load_model_st', modelName, bytes: copy, cached }, [copy.buffer]);
      }
    });
  }

  async loadSdxsModels(baseUrl, onProgress = () => {}, onLog = () => {}) {
    if (this.sdxsLoaded) {
      return { totalBytes: this.sdxsBytes, loadMs: 0, cachedCount: this.sdxsCachedCount, reused: true };
    }
    const cleanBase = baseUrl.replace(/\/+$/, '');
    const overallTotal = SDXS_FILES.reduce((s, f) => s + f.approxBytes, 0);

    if (this.isSharedMode) {
      const t0 = performance.now();
      const attemptLoad = async (skipCache) => {
        let ptr = this.layout.sdxsBase;
        let donePrior = 0;
        let cachedCount = 0;
        const locs = {};
        for (const f of SDXS_FILES) {
          const filePtr = ptr;
          let lastEmit = 0;
          onLog(`${skipCache ? 'Re-downloading' : 'Loading'} ${f.file}...`);
          const res = await streamFileIntoWasm(
            this.memory, filePtr, `${cleanBase}/${f.file}`, f.cacheKey, f.approxBytes,
            (loaded, total, cached) => {
              const now = performance.now();
              if (loaded >= total || now - lastEmit > 80) {
                lastEmit = now;
                onProgress({
                  file: f.file,
                  loaded,
                  total,
                  overallLoaded: donePrior + loaded,
                  overallTotal: Math.max(overallTotal, donePrior + total),
                  cached,
                });
              }
            },
            skipCache
          );
          if (res.cached) {
            cachedCount++;
            onLog(`OPFS cache hit for ${f.file} (${(res.bytes / 1048576).toFixed(2)} MB)`);
          } else {
            onLog(`Downloaded ${f.file} (${(res.bytes / 1048576).toFixed(2)} MB)`);
          }
          locs[f.key] = { ptr: filePtr, size: res.bytes, cacheKey: f.cacheKey };
          donePrior += res.bytes;
          ptr = (filePtr + res.bytes + 63) & ~63;
        }

        const bound = await new Promise((resolve, reject) => {
          const onMsg = (ev) => {
            if (ev.data?.type === 'sdxs_bound') {
              this.coord.removeEventListener('message', onMsg);
              resolve(ev.data);
            } else if (ev.data?.type === 'error') {
              this.coord.removeEventListener('message', onMsg);
              reject(new Error(ev.data.message));
            }
          };
          this.coord.addEventListener('message', onMsg);
          this.coord.postMessage({
            type: 'sdxs_bind',
            clipPtr: locs.clip.ptr, clipSize: locs.clip.size,
            unetPtr: locs.unet.ptr, unetSize: locs.unet.size,
            taesdPtr: locs.taesd.ptr, taesdSize: locs.taesd.size,
          });
        });
        return { ...bound, locs, cachedCount };
      };

      let res = await attemptLoad(false);
      if (!res.okClip || !res.okUnet || !res.okTaesd) {
        if (res.cachedCount > 0) {
          onLog('Cached SDXS file invalid; clearing OPFS entry and re-downloading...');
          if (!res.okClip) await deleteOpfsEntry(res.locs.clip.cacheKey);
          if (!res.okUnet) await deleteOpfsEntry(res.locs.unet.cacheKey);
          if (!res.okTaesd) await deleteOpfsEntry(res.locs.taesd.cacheKey);
          res = await attemptLoad(true);
        }
      }
      if (!res.okClip || !res.okUnet || !res.okTaesd) {
        throw new Error(`SDXS bind failed (clip=${res.okClip}, unet=${res.okUnet}, taesd=${res.okTaesd})`);
      }
      this.sdxsLoaded = true;
      this.sdxsBytes = res.totalBytes;
      this.sdxsCachedCount = res.cachedCount;
      return { totalBytes: res.totalBytes, loadMs: performance.now() - t0, cachedCount: res.cachedCount, reused: false };
    }

    // Single-thread fallback: stream inside worker directly into its own linear memory (zero 424MB postMessage copy!)
    onLog(`Streaming SDXS-512 inside 1T worker from ${cleanBase}...`);
    return new Promise((resolve, reject) => {
      const onMsg = (ev) => {
        if (ev.data?.type === 'sdxs_progress') {
          onProgress(ev.data);
        } else if (ev.data?.type === 'sdxs_loaded') {
          this.coord.removeEventListener('message', onMsg);
          this.sdxsLoaded = true;
          this.sdxsBytes = ev.data.totalBytes;
          this.sdxsCachedCount = ev.data.cachedCount;
          resolve({ ...ev.data, reused: false });
        } else if (ev.data?.type === 'error') {
          this.coord.removeEventListener('message', onMsg);
          reject(new Error(ev.data.message));
        }
      };
      this.coord.addEventListener('message', onMsg);
      this.coord.postMessage({ type: 'load_sdxs_st', baseUrl: cleanBase, files: SDXS_FILES });
    });
  }

  async generate({ prompt, steps, cfgPasses = 1, guidance = 1.0, seed = 42, threads = 4, flags = 8 }) {
    const effThreads = Math.min(threads, this.maxThreads);
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      const onMsg = (ev) => {
        if (ev.data?.type === 'generated' && ev.data.reqId === id) {
          this.coord.removeEventListener('message', onMsg);
          resolve(ev.data);
        } else if (ev.data?.type === 'error') {
          this.coord.removeEventListener('message', onMsg);
          reject(new Error(ev.data.message));
        }
      };
      this.coord.addEventListener('message', onMsg);
      this.coord.postMessage({
        type: 'generate', reqId: id, prompt, steps, cfgPasses, guidance, seed, threads: effThreads, flags
      });
    });
  }

  async generateSdxs({ prompt, seed = 42, threads = 4 }) {
    const effThreads = Math.min(threads, this.maxThreads);
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      const onMsg = (ev) => {
        if (ev.data?.type === 'generated' && ev.data.reqId === id) {
          this.coord.removeEventListener('message', onMsg);
          resolve(ev.data);
        } else if (ev.data?.type === 'error') {
          this.coord.removeEventListener('message', onMsg);
          reject(new Error(ev.data.message));
        }
      };
      this.coord.addEventListener('message', onMsg);
      this.coord.postMessage({
        type: 'generate_sdxs', reqId: id, prompt, seed, threads: effThreads
      });
    });
  }
}
