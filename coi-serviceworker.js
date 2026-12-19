// Minimal Cross-Origin Isolation Service Worker for static hosts (e.g. GitHub Pages).
// Adds COOP/COEP/CORP headers so browsers enable SharedArrayBuffer + 4-thread Wasm Atomics.
self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (new URL(req.url).origin !== self.location.origin) {
    return;
  }
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') {
    return;
  }
  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp.status === 0) {
          return resp;
        }
        const headers = new Headers(resp.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        headers.set('Cross-Origin-Resource-Policy', 'same-origin');
        return new Response(resp.body, {
          status: resp.status,
          statusText: resp.statusText,
          headers,
        });
      })
      .catch((err) => {
        console.error('coi-serviceworker fetch error:', err);
        throw err;
      })
  );
});
