// End-to-end smoke test: loads every view, runs the sample analysis (with and without the
// semantic model), fails on any console error or failed request.
// Usage: npm i --no-save playwright && npx playwright install chromium && node tests/smoke.mjs
import { chromium } from "playwright";
import { serve } from "./serve.mjs";

const SANDBOX = process.env.SANDBOX === "1";
const server = await serve(0, { sandbox: SANDBOX });
console.log(SANDBOX ? "Mode: sandboxed document" : "Mode: normal document");
const BASE = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch({executablePath:process.env.CHROMIUM});
const problems = [];
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
let step = "load";
page.on("pageerror", e => problems.push(`[${step}] ${e.message}`));
page.on("console", m => (m.type() === "error" || /SecurityError|unavailable/.test(m.text())) && problems.push(`[${step}] console ${m.type()}: ${m.text().slice(0, 300)}`));
page.on("response", r => r.status() >= 400 && problems.push(`[${step}] HTTP ${r.status()} ${r.url()}`));
page.on("requestfailed", r => problems.push(`[${step}] request failed ${r.url()}`));

const runAnalysis = async () => {
  const before = await page.evaluate(() => Number(document.querySelector("#results").dataset.run || 0));
  await page.click("#go");
  await page.waitForFunction(n => Number(document.querySelector("#results").dataset.run || 0) > n, before, { timeout: 180000 });
  return page.locator("#r-score").innerText();
};

await page.goto(BASE, { waitUntil: "load" });
step = "tfidf"; await page.click("#sample"); await page.uncheck("#use-emb");
console.log("TF-IDF only:", await runAnalysis());
step = "semantic"; await page.check("#use-emb");
console.log("With semantic model:", await runAnalysis(), "|", await page.locator("#emb-status").innerText());
if (!/ready/i.test(await page.locator("#emb-status").innerText())) problems.push("semantic model did not load");
step = "role"; await page.click("#mode-role"); console.log("Role profile:", await runAnalysis());
for (const v of ["market", "lab", "about", "analyze"]) { step = v; await page.goto(BASE + "#" + v); await page.waitForTimeout(1500); }
const charts = await page.evaluate(() => document.querySelectorAll("#view-market canvas").length);
if (charts < 5) problems.push(`market view rendered only ${charts} charts`);
await browser.close(); server.close();
if (problems.length) { console.error("Smoke test failed:\n  " + problems.join("\n  ")); process.exit(1); }
console.log("Smoke test passed.");
