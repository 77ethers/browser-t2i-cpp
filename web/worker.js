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
      mem = new WebAssembly.Memory({ initial: 2304, maximum: 8192, shared: false });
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
      dataLayout = {
        promptPtr: dataBase + 256,
        modelPtr: dataBase + 4096,
        rgbaPtr: dataBase + 4096 + msg.maxModelBytes,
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
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.stack ? err.stack : err) });
  }
};
