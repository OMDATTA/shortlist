// Checks that the browser JavaScript reproduces the Python pipeline on exported fixtures.
// Usage: python3 scripts/10_export_fixtures.py && node tests/parity.mjs
import { readFileSync } from "node:fs";
import { SkillMatcher, extractEntities, yearsExperience, requiredYears, degreeLevel, qualitySignals } from "../web/assets/js/nlp.js";
import { Tfidf, prepare, pairFeatures, hgbPredict } from "../web/assets/js/match.js";

const root = new URL("..", import.meta.url);
const core = JSON.parse(readFileSync(new URL("web/assets/data/core.json", root)));
const fx = JSON.parse(readFileSync(new URL("tests/fixtures.json", root)));
const matcher = new SkillMatcher(core.skills);
const tfidf = new Tfidf(core.tfidf.vocab, core.tfidf.idf);
let fails = 0, checks = 0;
const ok = (cond, msg) => { checks++; if (!cond) { fails++; if (fails <= 25) console.log("FAIL", msg); } };
const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const sortObj = o => Object.fromEntries(Object.entries(o).sort());

for (const d of fx.docs) {
  ok(eq(sortObj(matcher.skillCounts(d.text)), sortObj(d.skills)), `${d.name} skills ${JSON.stringify(Object.keys(matcher.skillCounts(d.text)).filter(s => !(s in d.skills)))} vs ${JSON.stringify(Object.keys(d.skills).filter(s => !(s in matcher.skillCounts(d.text))))}`);
  const ents = extractEntities(d.text, matcher, core.titles).entities.map(e => [e.label, e.start, e.end]);
  ok(eq(ents, d.entities), `${d.name} entities (${ents.length} vs ${d.entities.length})`);
  ok(Math.abs(yearsExperience(d.text, fx.now_year) - d.years) < 1e-6, `${d.name} years ${yearsExperience(d.text, fx.now_year)} vs ${d.years}`);
  ok(requiredYears(d.text) === d.req_years, `${d.name} required years`);
  ok(degreeLevel(d.text) === d.degree, `${d.name} degree`);
  ok(eq(qualitySignals(d.text), d.quality), `${d.name} quality ${JSON.stringify(qualitySignals(d.text))} vs ${JSON.stringify(d.quality)}`);
}
for (const [i, p] of fx.pairs.entries()) {
  const rc = prepare(p.resume, matcher, tfidf, "resume", fx.now_year), jc = prepare(p.jd, matcher, tfidf, "jd");
  const { f } = pairFeatures(rc, jc, core.skills, 0.5);
  for (const [k, v] of Object.entries(p.f)) ok(Math.abs(f[k] - v) < 1e-6, `pair ${i} ${k}: ${f[k]} vs ${v}`);
}
// leaf values are exported with 6 decimals, so 300 trees can drift by ~1e-5
for (const [k, { X, y }] of Object.entries(fx.hgb)) {
  const model = core.match[k === "hgb_with_emb" ? "hgb" : "hgb_no_emb"];
  X.forEach((row, i) => { const f = Object.fromEntries(model.features.map((n, j) => [n, row[j]])); ok(Math.abs(hgbPredict(model, f) - y[i]) < 1e-4, `${k} row ${i}`); });
}
console.log(`${checks - fails}/${checks} parity checks passed`);
process.exit(fails ? 1 : 0);
