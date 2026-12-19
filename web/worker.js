// Web Worker hosting either Coordinator (tid=0) or Helper compute thread (tid>=1)
// sharing ONE WebAssembly.Memory (zero-copy!).

let exp = null;
let mem = null;
let dataLayout = null;

function readProfile(ptr) {
  const dv = new DataView(mem.buffer, ptr, 256);
  const time_us = [], macs = [];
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

function writeCStr(offset, str) {
  const enc = new TextEncoder().encode(str);
  const view = new Uint8Array(mem.buffer, offset, enc.length + 1);
  view.set(enc);
  view[enc.length] = 0;
}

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

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      mem = msg.memory;
      dataLayout = msg.layout;
      const inst = await WebAssembly.instantiate(msg.module, {
        env: {
          memory: mem,
          bt2i_host_now_us: () => performance.now() * 1000.0
        }
      });
      exp = inst.exports;
      exp.bt2i_set_stack_pointer(msg.sp);
      if (msg.role === 'helper') {
        self.postMessage({ type: 'ready', tid: msg.tid });
        exp.bt2i_worker_main(msg.tid); // Parks on memory.atomic.wait32 until stopped
      } else {
        self.postMessage({ type: 'ready', tid: 0 });
      }
      return;
    }

    if (msg.type === 'init_st') {
      mem = new WebAssembly.Memory({ initial: 3328, maximum: 16384, shared: false });
      const inst = await WebAssembly.instantiate(msg.module, {
        env: {
          memory: mem,
          bt2i_host_now_us: () => performance.now() * 1000.0
        }
      });
      exp = inst.exports;
      exp.bt2i_init(1, msg.arenaBytes);
      const arenaBase = exp.bt2i_get_arena_base();
      const dataBase = (arenaBase + msg.arenaBytes + 63) & ~63;
      const modelPtr = dataBase + 4096;
      const rgbaPtr = modelPtr + msg.maxModelBytes;
      const sdxsBase = (rgbaPtr + 4 * 1024 * 1024 + 63) & ~63;
      dataLayout = {
        promptPtr: dataBase + 256,
        modelPtr,
        rgbaPtr,
        sdxsBase,
      };
      self.postMessage({ type: 'ready', tid: 0 });
      return;
    }

    if (msg.type === 'load_model') {
      const t0 = performance.now();
      const ok = exp.bt2i_load_model(dataLayout.modelPtr, msg.size);
      const loadMs = performance.now() - t0;
      if (!ok) throw new Error('bt2i_load_model failed (invalid .bt2i header or size)');
      self.postMessage({
        type: 'model_loaded',
        modelName: msg.modelName,
        size: msg.size,
        loadMs,
        w: exp.bt2i_get_img_w(),
        h: exp.bt2i_get_img_h(),
        precision: exp.bt2i_get_precision(),
        cached: msg.cached,
      });
      return;
    }

    if (msg.type === 'load_model_st') {
      const bytes = msg.bytes;
      ensureMemoryBytes(mem, dataLayout.modelPtr + bytes.byteLength);
      new Uint8Array(mem.buffer, dataLayout.modelPtr, bytes.byteLength).set(bytes);
      const t0 = performance.now();
      const ok = exp.bt2i_load_model(dataLayout.modelPtr, bytes.byteLength);
      const loadMs = performance.now() - t0;
      if (!ok) throw new Error('bt2i_load_model failed (invalid .bt2i header or size)');
      self.postMessage({
        type: 'model_loaded',
        modelName: msg.modelName,
        size: bytes.byteLength,
        loadMs,
        w: exp.bt2i_get_img_w(),
        h: exp.bt2i_get_img_h(),
        precision: exp.bt2i_get_precision(),
        cached: msg.cached,
      });
      return;
    }

    if (msg.type === 'sdxs_bind') {
      const t0 = performance.now();
      const okClip = exp.bt2i_sdxs_load_clip(msg.clipPtr, msg.clipSize);
      const okUnet = exp.bt2i_sdxs_load_unet(msg.unetPtr, msg.unetSize);
      const okTaesd = exp.bt2i_sdxs_load_taesd(msg.taesdPtr, msg.taesdSize);
      const bindMs = performance.now() - t0;
      self.postMessage({
        type: 'sdxs_bound',
        okClip: Boolean(okClip),
        okUnet: Boolean(okUnet),
        okTaesd: Boolean(okTaesd),
        bindMs,
        totalBytes: msg.clipSize + msg.unetSize + msg.taesdSize,
      });
      return;
    }

    if (msg.type === 'load_sdxs_st') {
      const t0 = performance.now();
      const files = msg.files;
      const overallTotal = files.reduce((s, f) => s + f.approxBytes, 0);
      const attemptLoad = async (skipCache) => {
        let ptr = dataLayout.sdxsBase;
        let donePrior = 0;
        let cachedCount = 0;
        const locs = {};
        for (const f of files) {
          const filePtr = ptr;
          let lastEmit = 0;
          const res = await streamFileIntoWasm(
            mem, filePtr, `${msg.baseUrl}/${f.file}`, f.cacheKey, f.approxBytes,
            (loaded, total, cached) => {
              const now = performance.now();
              if (loaded >= total || now - lastEmit > 80) {
                lastEmit = now;
                self.postMessage({
                  type: 'sdxs_progress',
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
          if (res.cached) cachedCount++;
          locs[f.key] = { ptr: filePtr, size: res.bytes, cacheKey: f.cacheKey };
          donePrior += res.bytes;
          ptr = (filePtr + res.bytes + 63) & ~63;
        }
        const okClip = exp.bt2i_sdxs_load_clip(locs.clip.ptr, locs.clip.size);
        const okUnet = exp.bt2i_sdxs_load_unet(locs.unet.ptr, locs.unet.size);
        const okTaesd = exp.bt2i_sdxs_load_taesd(locs.taesd.ptr, locs.taesd.size);
        return { okClip, okUnet, okTaesd, locs, totalBytes: donePrior, cachedCount };
      };

      let bound = await attemptLoad(false);
      if (!bound.okClip || !bound.okUnet || !bound.okTaesd) {
        if (bound.cachedCount > 0) {
          if (!bound.okClip) await deleteOpfsEntry(bound.locs.clip.cacheKey);
          if (!bound.okUnet) await deleteOpfsEntry(bound.locs.unet.cacheKey);
          if (!bound.okTaesd) await deleteOpfsEntry(bound.locs.taesd.cacheKey);
          bound = await attemptLoad(true);
        }
      }
      if (!bound.okClip || !bound.okUnet || !bound.okTaesd) {
        throw new Error(`SDXS bind failed (clip=${bound.okClip}, unet=${bound.okUnet}, taesd=${bound.okTaesd})`);
      }
      self.postMessage({
        type: 'sdxs_loaded',
        totalBytes: bound.totalBytes,
        loadMs: performance.now() - t0,
        cachedCount: bound.cachedCount,
      });
      return;
    }

    if (msg.type === 'generate') {
      exp.bt2i_set_threads(msg.threads);
      writeCStr(dataLayout.promptPtr, msg.prompt);
      const ok = exp.bt2i_generate(
        dataLayout.promptPtr,
        msg.steps,
        msg.cfgPasses,
        msg.guidance,
        msg.seed >>> 0,
        0,
        dataLayout.rgbaPtr,
        msg.flags
      );
      if (!ok) throw new Error('bt2i_generate returned false (OOM or unloaded)');
      const w = exp.bt2i_get_img_w();
      const h = exp.bt2i_get_img_h();
      const prof = readProfile(exp.bt2i_get_profile_ptr());
      // Copy out of shared Wasm buffer into transferable ImageData backing array
      const rgbaCopy = new Uint8ClampedArray(w * h * 4);
      rgbaCopy.set(new Uint8Array(mem.buffer, dataLayout.rgbaPtr, w * h * 4));
      self.postMessage({ type: 'generated', rgba: rgbaCopy, w, h, prof, reqId: msg.reqId }, [rgbaCopy.buffer]);
      return;
    }

    if (msg.type === 'generate_sdxs') {
      exp.bt2i_set_threads(msg.threads);
      writeCStr(dataLayout.promptPtr, msg.prompt);
      const seedLo = msg.seed >>> 0;
      const seedHi = Math.floor(msg.seed / 4294967296) >>> 0;
      const ok = exp.bt2i_sdxs_generate(dataLayout.promptPtr, seedLo, seedHi, dataLayout.rgbaPtr);
      if (!ok) throw new Error('bt2i_sdxs_generate returned false (OOM or unloaded)');
      const w = 512, h = 512;
      const prof = readProfile(exp.bt2i_get_profile_ptr());
      const rgbaCopy = new Uint8ClampedArray(w * h * 4);
      rgbaCopy.set(new Uint8Array(mem.buffer, dataLayout.rgbaPtr, w * h * 4));
      self.postMessage({ type: 'generated', rgba: rgbaCopy, w, h, prof, reqId: msg.reqId }, [rgbaCopy.buffer]);
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.stack ? err.stack : err) });
  }
};
