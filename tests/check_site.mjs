// Fails if index.html or the JS modules reference a local file that does not exist in web/.
import { readFile, readdir, access } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join, dirname, normalize } from "node:path";

const WEB = fileURLToPath(new URL("../web/", import.meta.url));
const missing = [];
const check = async (from, ref) => {
  if (/^(https?:|data:|mailto:|#|\$\{)/.test(ref) || ref === "") return;
  const target = normalize(join(dirname(from), ref.split(/[?#]/)[0]));
  try { await access(target); } catch { missing.push(`${from.replace(WEB, "web/")} -> ${ref}`); }
};
const html = join(WEB, "index.html"), src = await readFile(html, "utf8");
for (const m of src.matchAll(/(?:src|href)="([^"]+)"/g)) await check(html, m[1]);
const jsDir = join(WEB, "assets/js");
for (const f of await readdir(jsDir)) {
  const p = join(jsDir, f), s = await readFile(p, "utf8");
  for (const m of s.matchAll(/from\s+"(\.[^"]+)"|import\("(\.[^"]+)"\)|new URL\("(\.[^"]+)", import\.meta\.url\)/g)) await check(p, m[1] || m[2] || m[3]);
}
const css = join(WEB, "vendor/fonts/fonts.css");
for (const m of (await readFile(css, "utf8")).matchAll(/url\('([^']+)'\)/g)) await check(css, m[1]);
for (const f of ["core.json", "category.json", "market.json", "report.json"]) await check(join(WEB, "index.html"), "assets/data/" + f);
for (const f of ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"]) await check(join(WEB, "index.html"), "models/Xenova/all-MiniLM-L6-v2/" + f);
if (missing.length) { console.error("Missing site files:\n  " + missing.join("\n  ")); process.exit(1); }
console.log("All referenced site files exist.");
