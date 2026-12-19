import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const WEB_ROOT = import.meta.dirname;
const PORT = Number(process.env.PORT || 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js':   'text/javascript; charset=utf-8',
  '.mjs':  'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bt2i': 'application/octet-stream',
  '.png':  'image/png',
  '.css':  'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  let rel = urlPath === '/' ? '/index.html' : urlPath;
  const full = path.normalize(path.join(WEB_ROOT, rel));
  if (!full.startsWith(WEB_ROOT)) {
    res.writeHead(403); res.end('Forbidden'); return;
  }

  // Mandatory Cross-Origin Isolation headers for SharedArrayBuffer + Wasm Atomics threads
  const headers = {
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
    'Cache-Control': rel.endsWith('.bt2i') ? 'public, max-age=3600' : 'no-cache',
  };

  if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    res.writeHead(404, headers); res.end('Not found'); return;
  }

  const ext = path.extname(full);
  const stat = fs.statSync(full);
  headers['Content-Type'] = MIME[ext] || 'application/octet-stream';
  headers['Content-Length'] = stat.size;
  res.writeHead(200, headers);
  if (req.method === 'HEAD') { res.end(); return; }
  fs.createReadStream(full).pipe(res);
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`bt2i server listening at http://0.0.0.0:${PORT} (COOP/COEP enabled)`);
});
