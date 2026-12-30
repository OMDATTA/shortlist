import { chunkWords } from "./match.js";
const state = {};
const setEmb = (...progress) => self.postMessage({ progress });
function cacheStorageAvailable() {
  try {
    return typeof self.caches !== "undefined" && !!self.caches;
  } catch {
    return false;
  }
}
async function getExtractor() {
  if (state.extractor) return state.extractor;
  setEmb("loading", "Downloading semantic model…");
  const { pipeline, env } = await import(
    new URL("../../vendor/transformers/transformers.min.js", import.meta.url)
      .href
  );
  // Everything is self-hosted: model weights from /models, ONNX runtime from /vendor/ort.
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = new URL("../../models/", import.meta.url).href;
  env.useBrowserCache = cacheStorageAvailable(); // sandboxed iframes throw on any access to self.caches
  env.useFSCache = false;
  env.backends.onnx.wasm.wasmPaths = new URL(
    "../../vendor/ort/",
    import.meta.url,
  ).href;
  env.backends.onnx.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 1)
    : 1;
  const seen = {};
  state.extractor = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
    {
      dtype: "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.total) {
          seen[p.file] = [p.loaded, p.total];
          const L = Object.values(seen).reduce((a, b) => a + b[0], 0),
            T = Object.values(seen).reduce((a, b) => a + b[1], 0);
          setEmb(
            "loading",
            `Downloading semantic model… ${Math.round((100 * L) / T)}%`,
          );
        }
      },
    },
  );
  setEmb("ready", "Semantic model ready");
  return state.extractor;
}
async function embed(text) {
  const ex = await getExtractor();
  const chunks = chunkWords(text);
  const out = await ex(chunks, { pooling: "mean", normalize: true });
  const dim = out.dims[1],
    data = out.data,
    v = new Float32Array(dim);
  for (let c = 0; c < chunks.length; c++)
    for (let i = 0; i < dim; i++) v[i] += data[c * dim + i];
  const n = Math.hypot(...v) || 1;
  for (let i = 0; i < dim; i++) v[i] /= n;
  return v;
}

self.onmessage = async ({ data }) => {
  try {
    self.postMessage({ vector: await embed(data) });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
