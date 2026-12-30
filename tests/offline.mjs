import { chromium } from "playwright";
import { serve } from "./serve.mjs";
import assert from "node:assert/strict";
const server = await serve(0);
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
try {
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:" + server.address().port + "/");
  await page.click(".offline summary");
  await page.click("#cache");
  await page.waitForFunction(
    () => document.querySelector("#saved").textContent.startsWith("Saved"),
    null,
    { timeout: 90000 },
  );
  await page.context().setOffline(true);
  await page.reload();
  await page.click("#sample");
  await page.uncheck("#use-emb");
  await page.click("#go");
  await page.waitForSelector("#r-score");
  assert.match(await page.innerText("#r-score"), /Evidence index/);
  await page.context().setOffline(false);
  if (!(await page.isVisible("#uncache"))) await page.click(".offline summary");
  await page.click("#uncache");
  await page.waitForFunction(() =>
    document.querySelector("#saved").textContent.includes("removed"),
  );
  console.log("Offline reload passed");
} finally {
  await browser.close();
  server.close();
}
