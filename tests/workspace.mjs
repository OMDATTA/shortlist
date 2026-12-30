import { chromium } from "playwright";
import { serve } from "./serve.mjs";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
const server = await serve(0);
const url = "http://127.0.0.1:" + server.address().port + "/";
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 930 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (
      r.url().startsWith("http") &&
      (!r.url().startsWith(url) || r.method() !== "GET")
    )
      errors.push("Unexpected request");
  });
  await page.goto(url);
  await page.waitForSelector(".workbench");
  for (const width of [360, 390, 768, 851, 1024, 1440, 1920, 2560]) {
    await page.setViewportSize({ width, height: 930 });
    const rect = await page.locator(".workbench").boundingBox();
    assert.ok(
      rect.x <= 24 && width - rect.x - rect.width <= 24,
      "Unexpected margins at " + width,
    );
    assert.ok(
      await page.evaluate(
        () =>
          document.documentElement.scrollWidth <=
          document.documentElement.clientWidth,
      ),
      "Workspace overflow at " + width,
    );
    console.log(width, rect.x, width - rect.x - rect.width);
  }
  await page.setViewportSize({ width: 1440, height: 930 });
  const divider = page.getByRole("separator", {
    name: "Resize document panels",
  });
  await divider.press("ArrowRight");
  assert.equal(await divider.getAttribute("aria-valuenow"), "55");
  await divider.press("Enter");
  assert.equal(await divider.getAttribute("aria-valuenow"), "50");
  await page.click("#sample");
  await page.waitForFunction(
    () => document.querySelector(".wordcount").dataset.ready === "true",
  );
  await page.uncheck("#use-emb");
  await page.locator("#resume").press("Control+Enter");
  await page.waitForSelector("#r-score");
  const button = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  await button("Compare");
  await page.fill('[aria-label="Second draft"]', "Built SQL pipelines.");
  await page.fill(
    '[aria-label="Additional jobs"]',
    "Analyst\nSQL and Python\n---\nEngineer\nJava and Git",
  );
  await button("Compare jobs");
  await page.waitForSelector('[aria-label="Filter jobs"]');
  await button("Roadmap");
  await page.selectOption('[aria-label="Plan length"]', "90");
  await page.locator("#report label input").first().check();
  await button("Interview");
  await button("Résumé review");
  await button("Export");
  const pending = page.waitForEvent("download");
  await button("JSON");
  const report = JSON.parse(
    await readFile(await (await pending).path(), "utf8"),
  );
  assert.ok(
    report.requirements.length &&
      !report.requirements.some((r) => r.line || r.quote),
  );
  await page.emulateMedia({ media: "print" });
  assert.equal(await page.locator("#resume").isVisible(), false);
  assert.ok(await page.locator(".printable").isVisible());
  await page.emulateMedia({ media: "screen" });
  await page.fill(
    "#jd",
    "Data Analyst\nWe need a person with Python SQL Tableau and Excel for the analytics and reporting team.",
  );
  assert.equal(await page.locator("#r-score").count(), 0);
  for (const ext of ["pdf", "docx", "txt", "md"]) {
    await page.setInputFiles("#file", "tests/generated/demo." + ext);
    await page.waitForFunction(
      (ext) =>
        document
          .querySelector("#resume-hint")
          .textContent.includes("Loaded demo." + ext),
      ext,
    );
    assert.ok((await page.inputValue("#resume")).includes("Recent graduate"));
  }
  await page.click("#go");
  await page.waitForSelector("#r-score");
  assert.match(await page.innerText("#report"), /Model score withheld/);
  assert.equal(await page.locator("[data-label=Negated]").count(), 4);
  await page.setInputFiles("#file", "tests/generated/broken.pdf");
  await page.waitForSelector("#resume-hint.bad");
  assert.equal(await page.inputValue("#resume"), "");
  await page.click("#theme");
  await page.setViewportSize({ width: 390, height: 830 });
  await page.click("#sample");
  await page.click("#go");
  await page.waitForSelector("#r-score");
  for (const id of ["analyze", "market", "about", "lab"]) {
    await page.goto(url + "#" + id);
    await page.waitForSelector("#view-" + id);
    await page.waitForTimeout(500);
    assert.ok(
      await page.evaluate(
        () =>
          document.documentElement.scrollWidth <=
          document.documentElement.clientWidth,
      ),
      id + " overflows",
    );
  }
  await page.goto(url + "#analyze");
  await page.click("#clear");
  assert.equal(await page.inputValue("#resume"), "");
  assert.equal(await page.locator("#r-score").count(), 0);
  assert.deepEqual(errors, []);
  console.log("Workspace checks passed");
} finally {
  await browser.close();
  server.close();
}
