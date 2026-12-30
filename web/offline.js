// Only public application files are eligible. Never cache documents or URL parameters.
const cacheName = "shortlist-static-v2";
const files = [
  "./",
  "./assets/css/desk.css",
  "./assets/css/style.css",
  "./assets/data/category.json",
  "./assets/data/core.json",
  "./assets/data/market.json",
  "./assets/data/report.json",
  "./assets/js/app.js",
  "./assets/js/evidence.js",
  "./assets/js/inference.js",
  "./assets/js/lab.js",
  "./assets/js/market.js",
  "./assets/js/match.js",
  "./assets/js/nlp.js",
  "./assets/js/sample.js",
  "./assets/report.js",
  "./models/Xenova/all-MiniLM-L6-v2/config.json",
  "./models/Xenova/all-MiniLM-L6-v2/onnx/model_quantized.onnx",
  "./models/Xenova/all-MiniLM-L6-v2/tokenizer.json",
  "./models/Xenova/all-MiniLM-L6-v2/tokenizer_config.json",
  "./vendor/chartjs/chart.umd.min.js",
  "./vendor/fonts/fonts.css",
  "./vendor/fonts/gambetta-400-italic.woff2",
  "./vendor/fonts/gambetta-400.woff2",
  "./vendor/fonts/gambetta-500-italic.woff2",
  "./vendor/fonts/gambetta-500.woff2",
  "./vendor/fonts/gambetta-600.woff2",
  "./vendor/fonts/general-sans-400.woff2",
  "./vendor/fonts/general-sans-500.woff2",
  "./vendor/fonts/general-sans-600.woff2",
  "./vendor/mammoth/mammoth.browser.min.js",
  "./vendor/ort/ort-wasm-simd-threaded.jsep.mjs",
  "./vendor/ort/ort-wasm-simd-threaded.jsep.wasm",
  "./vendor/pdfjs/pdf.min.mjs",
  "./vendor/pdfjs/pdf.worker.min.mjs",
  "./vendor/transformers/transformers.min.js",
];
const allowed = new Set(
  files.map((path) => new URL(path, self.registration.scope).href),
);
self.addEventListener("message", (event) => {
  if (event.data !== "save") return;
  event.waitUntil(
    caches
      .open(cacheName)
      .then((cache) => cache.addAll(files))
      .then(
        () => event.ports[0].postMessage(true),
        () => event.ports[0].postMessage(false),
      ),
  );
});
self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET" || !allowed.has(req.url)) return;
  event.respondWith(
    fetch(req).catch(
      async () => (await caches.match(req, { cacheName })) || Response.error(),
    ),
  );
});
