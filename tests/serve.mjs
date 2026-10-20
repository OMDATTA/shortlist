// Minimal static server for web/ (used by the smoke test and for local preview: node tests/serve.mjs 8000)
import http from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../web/", import.meta.url));
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain" };

// sandbox: true mimics hosts that serve pages as sandboxed, opaque-origin documents (no Cache Storage, CORS needed).
export function serve(port = 0, { sandbox = false } = {}) {
  const server = http.createServer(async (req, res) => {
    try {
      let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
      if (p.endsWith("/")) p += "index.html";
      const file = normalize(join(ROOT, p));
      if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
      const s = await stat(file);
      const headers = { "Content-Type": TYPES[extname(file)] || "application/octet-stream", "Content-Length": s.size };
      if (sandbox) Object.assign(headers, { "Access-Control-Allow-Origin": "*", "Content-Security-Policy": "sandbox allow-scripts allow-popups allow-downloads allow-forms" });
      res.writeHead(200, headers);
      res.end(await readFile(file));
    } catch { res.writeHead(404, { "Content-Type": "text/plain" }).end("Not found"); }
  });
  return new Promise(r => server.listen(port, "127.0.0.1", () => r(server)));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const s = await serve(Number(process.argv[2] || 8000));
  console.log(`Serving web/ at http://127.0.0.1:${s.address().port}/`);
}
