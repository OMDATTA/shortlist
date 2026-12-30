// Match features + exported models. Mirrors src/rm/match.py and scripts/04_match_model.py.
import { fold, tfidfTokens, skillTokens, degreeLevel, yearsExperience, requiredYears } from "./nlp.js";

const SOFT = new Set(["soft", "language"]);
export const FEATURES = ["skill_cov", "hard_cov", "jaccard", "tfidf_cos", "emb_cos", "title_overlap", "exp_gap", "exp_short", "edu_gap", "n_jd_skills", "log_res_words"];
export const FEATURES_NO_EMB = FEATURES.filter(f => f !== "emb_cos");

export class Tfidf {
  constructor(vocabList, idf) {
    this.vocab = new Map(vocabList.map((w, i) => [w, i]));
    this.idf = idf;
  }
  vec(text) {
    const c = new Map();
    for (const w of tfidfTokens(text)) if (this.vocab.has(w)) c.set(w, (c.get(w) || 0) + 1);
    const v = new Map();
    let norm = 0;
    for (const [w, n] of c) {
      const i = this.vocab.get(w), x = (1 + Math.log(n)) * this.idf[i];
      v.set(i, x); norm += x * x;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [k, x] of v) v.set(k, x / norm);
    return v;
  }
  static cos(a, b) {
    if (a.size > b.size) [a, b] = [b, a];
    let s = 0;
    for (const [k, x] of a) s += x * (b.get(k) || 0);
    return s;
  }
}

export function jdTitle(jd) {
  for (const line of fold(jd).split("\n")) { const l = line.trim(); if (l) return l.slice(0, 120); }
  return "";
}

export function skillWeights(counts, skills) {
  const w = {};
  for (const [s, n] of Object.entries(counts)) w[s] = (SOFT.has(skills[s].cat) ? 0.5 : 1.0) * (1 + Math.log(n));
  return w;
}

export function prepare(text, matcher, tfidf, kind, nowYear) {
  text = fold(text || "");
  const counts = matcher.skillCounts(text);
  const d = {
    skills: counts, weights: skillWeights(counts, matcher.skills), vec: tfidf.vec(text),
    tokenSet: new Set(skillTokens(text).map(t => t[0])), words: (text.match(/[A-Za-z]+/g) || []).length, degree: degreeLevel(text),
  };
  if (kind === "resume") d.years = yearsExperience(text, nowYear);
  else { d.reqYears = requiredYears(text); d.titleTokens = skillTokens(jdTitle(text)).map(t => t[0]); }
  return d;
}

const TITLE_STOP = new Set(["senior", "junior", "sr", "jr", "lead", "i", "ii", "iii", "of", "and", "the", "for"]);
const clip = (x, a, b) => Math.max(a, Math.min(b, x));

export function pairFeatures(rc, jc, skills, embCos) {
  const jw = jc.weights, rs = new Set(Object.keys(rc.skills));
  const ent = Object.entries(jw);
  const tot = ent.reduce((s, [, w]) => s + w, 0);
  const cov = tot ? ent.filter(([s]) => rs.has(s)).reduce((a, [, w]) => a + w, 0) / tot : 0;
  const hard = ent.filter(([s]) => !SOFT.has(skills[s].cat));
  const htot = hard.reduce((s, [, w]) => s + w, 0);
  const hcov = htot ? hard.filter(([s]) => rs.has(s)).reduce((a, [, w]) => a + w, 0) / htot : cov;
  const js = new Set(Object.keys(jw));
  const uni = new Set([...js, ...rs]);
  let inter = 0; for (const s of js) if (rs.has(s)) inter++;
  const jac = uni.size ? inter / uni.size : 0;
  const tt = jc.titleTokens.filter(t => !TITLE_STOP.has(t));
  const tover = tt.length ? tt.filter(t => rc.tokenSet.has(t)).length / tt.length : 0;
  const req = jc.reqYears, gap = req > 0 ? rc.years - req : 0;
  const eduGap = jc.degree > 0 ? rc.degree - jc.degree : 0;
  const f = {
    skill_cov: cov, hard_cov: hcov, jaccard: jac, tfidf_cos: Tfidf.cos(rc.vec, jc.vec), emb_cos: embCos ?? 0,
    title_overlap: tover, exp_gap: clip(gap, -10, 10), exp_short: req > 0 ? Math.min(gap, 0) : 0, edu_gap: clip(eduGap, -3, 3),
    n_jd_skills: Math.log1p(js.size), log_res_words: Math.log1p(rc.words),
  };
  const byW = (a, b) => jw[b] - jw[a];
  return {
    f,
    matched: Object.keys(jw).filter(s => rs.has(s)).sort(byW),
    missing: Object.keys(jw).filter(s => !rs.has(s)).sort(byW),
  };
}

export function chunkWords(text, size = 128, maxChunks = 8) {
  const w = fold(text || "").split(/\s+/).filter(Boolean);
  if (!w.length) return [""];
  const out = [];
  const count=Math.min(maxChunks,Math.ceil(w.length/size));
  for(let i=0;i<count;i++){
    const start=w.length>size*maxChunks?Math.round(i*(w.length-size)/Math.max(1,count-1)):i*size;
    out.push(w.slice(start,start+size).join(" "));
  }
  return out;
}

// ---------------- models
export function hgbPredict(model, f) {
  const x = model.features.map(k => f[k]);
  let s = model.baseline;
  for (const nodes of model.trees) {
    let i = 0;
    for (;;) {
      const [fi, thr, left, right, leaf, value, missLeft] = nodes[i];
      if (leaf) { s += value; break; }
      const v = x[fi];
      i = Number.isNaN(v) ? (missLeft ? left : right) : (v <= thr ? left : right);
    }
  }
  return s;
}

export function ridgePredict(m, f) {
  let s = m.intercept;
  m.features.forEach((k, i) => { s += ((f[k] - m.mean[i]) / m.scale[i]) * m.coef[i]; });
  return s;
}

// contribution of each feature to the ridge score (relative to an average pair)
export function ridgeContrib(m, f) {
  const o = {};
  m.features.forEach((k, i) => { o[k] = ((f[k] - m.mean[i]) / m.scale[i]) * m.coef[i]; });
  return o;
}

function softmax(z) { const mx = Math.max(...z); const e = z.map(v => Math.exp(v - mx)); const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }

export function lrProba(m, f, embR = null, embJ = null) {
  const xs = m.features.map((k, i) => (f[k] - m.mean[i]) / m.scale[i]);
  if (m.emb_dim) {
    if (!embR || !embJ) return null;
    for (let i = 0; i < m.emb_dim; i++) xs.push(embR[i] * embJ[i]);
    for (let i = 0; i < m.emb_dim; i++) xs.push(Math.abs(embR[i] - embJ[i]));
  }
  const z = m.coef.map((row, c) => row.reduce((s, w, i) => s + w * xs[i], m.intercept[c]));
  return softmax(z);
}

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
