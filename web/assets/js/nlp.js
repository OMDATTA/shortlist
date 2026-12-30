// Text normalisation, skill gazetteer matching, rule-based NER and resume signals.
// Mirrors src/rm/text.py and src/rm/match.py. tests/parity.mjs checks both agree.

export const STOPWORDS = new Set(`a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves also etc via per within without across among upon
using use used may must shall might us one two three new well able including include includes`.split(/\s+/));

export function fold(text) {
  let t = (text || "").normalize("NFKD").replace(/[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]/g, "");
  t = t.replace(/\u2019/g, "'").replace(/\u2018/g, "'").replace(/\u201c/g, '"').replace(/\u201d/g, '"');
  t = t.replace(/\u2013/g, "-").replace(/\u2014/g, "-").replace(/\u2022/g, "\n").replace(/\u00a0/g, " ");
  return t.replace(/[^\x00-\x7f]/g, "");
}

export function tfidfTokens(text) {
  let t = fold(text).toLowerCase();
  t = t.replace(/c\+\+/g, " cplusplus ").replace(/c#/g, " csharp ").replace(/\.net\b/g, " dotnet ");
  const out = [];
  for (const m of t.matchAll(/[a-z][a-z0-9]+/g)) {
    const w = m[0];
    if (!STOPWORDS.has(w) && w.length <= 30) out.push(w);
  }
  return out;
}

const SKILL_TOKEN_RE = /\.net(?![A-Za-z0-9])|[A-Za-z0-9]+(?:\+\+|#)?/gi;
export function skillTokens(text) {
  const out = [];
  for (const m of text.matchAll(SKILL_TOKEN_RE)) {
    let orig = m[0], low = orig.toLowerCase();
    if (low === ".net") { low = "dotnet"; orig = "dotnet"; }
    out.push([low, orig, m.index, m.index + m[0].length]);
  }
  return out;
}

function aliasKey(alias) {
  const cs = alias.startsWith("=");
  const a = cs ? alias.slice(1) : alias;
  const toks = skillTokens(fold(a));
  return [toks.map(t => t[0]), cs ? toks.map(t => t[1]).join("\u0001") : null];
}

const CONTEXT_REQUIRED = new Set(["go", "rust", "swift", "ruby", "dart", "julia", "express", "spring", "apex", "spark", "oracle", "r", "c", "english", "sap"]);
const TECH_CATS = new Set(["programming", "web", "mobile", "data", "ml_ai", "cloud", "devops", "databases", "security", "testing", "software", "language"]);

// Python sorted() order for strings = code-point order
const pySort = arr => arr.slice().sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

export class SkillMatcher {
  constructor(skills) {
    this.skills = skills;
    this.table = new Map();
    this.maxlen = 1;
    for (const [canon, info] of Object.entries(skills)) {
      for (const al of pySort([...new Set([canon, ...info.aliases])])) {
        const [key, cs] = aliasKey(al);
        if (!key.length) continue;
        const k = key.join(" ");
        if (!this.table.has(k)) this.table.set(k, []);
        const lst = this.table.get(k);
        if (!lst.some(([c, s]) => c === canon && s === cs)) lst.push([canon, cs]);
        this.maxlen = Math.max(this.maxlen, key.length);
      }
    }
  }
  find(text) {
    text = fold(text);
    const toks = skillTokens(text), n = toks.length, raw = [];
    let i = 0;
    while (i < n) {
      let hit = null;
      for (let L = Math.min(this.maxlen, n - i); L > 0; L--) {
        const key = toks.slice(i, i + L).map(t => t[0]).join(" ");
        const cands = this.table.get(key);
        if (!cands) continue;
        const orig = toks.slice(i, i + L).map(t => t[1]).join("\u0001");
        for (const [canon, cs] of cands) {
          if (cs === null || cs === orig) { hit = [canon, L, cs !== null]; break; }
        }
        if (hit) break;
      }
      if (hit) {
        const [canon, L, cs] = hit;
        raw.push({ skill: canon, i, j: i + L, cs, start: toks[i][2], end: toks[i + L - 1][3] });
        i += L;
      } else i += 1;
    }
    const out = [];
    for (const m of raw) {
      if (m.cs && m.j - m.i === 1 && CONTEXT_REQUIRED.has(toks[m.i][0])) {
        let ok = false;
        for (const o of raw) {
          if (o === m) continue;
          if (Math.abs(o.i - m.i) <= 6 && TECH_CATS.has(this.skills[o.skill].cat) &&
              !(o.cs && o.j - o.i === 1 && CONTEXT_REQUIRED.has(toks[o.i][0]))) { ok = true; break; }
        }
        if (!ok) continue;
      }
      out.push({ skill: m.skill, start: m.start, end: m.end, text: text.slice(m.start, m.end) });
    }
    return out;
  }
  skillCounts(text) {
    const c = {};
    for (const m of this.find(text)) c[m.skill] = (c[m.skill] || 0) + 1;
    return c;
  }
}

// ----------------------------------------------------------------- entities
const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
const PHONE_RE = /(?<![A-Za-z0-9_])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?![A-Za-z0-9_])/g;
const URL_RE = /(?:https?:\/\/|www\.)[^\s,;]+|(?:linkedin\.com|github\.com)\/[^\s,;]+/gi;
const DEGREE_RE = new RegExp(
  String.raw`\b(?:ph\.?\s?d|doctorate|m\.?\s?b\.?\s?a|master(?:'s|s)?(?: of| in)? [a-z]+(?: [a-z]+)?|bachelor(?:'s|s)?(?: of| in)? [a-z]+(?: [a-z]+)?` +
  String.raw`|b\.?\s?tech|m\.?\s?tech|b\.?\s?e\b|m\.?\s?e\b|b\.?\s?sc|m\.?\s?sc|b\.?\s?com|m\.?\s?com|b\.?\s?b\.?\s?a|b\.?\s?c\.?\s?a|m\.?\s?c\.?\s?a` +
  String.raw`|b\.?\s?a\b|m\.?\s?a\b|b\.?\s?s\b|m\.?\s?s\b|associate(?:'s)? degree|high school diploma|ged|diploma)\b`, "gi");
const INSTITUTION_RE = new RegExp(
  String.raw`(?:[A-Z][A-Za-z.&'-]+\s){0,5}(?:University|College|Institute|Polytechnic|Academy|School)(?:\s(?:of|for|and|&)\s(?:[A-Z][A-Za-z.&'-]+\s?){1,5}|(?:,?\s[A-Z][A-Za-z.&'-]+){0,3})`, "g");
const DATE_RANGE_SRC = String.raw`\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4})\s*(?:-|to|until)\s*` +
  String.raw`((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4}|present|current|now|till date|today|date)\b`;
const YEARS_EXP_SRC = String.raw`\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?)(?:\s+of)?(?:\s+\w+){0,3}?\s+(?:experience|exp)\b`;
const ORG_SUFFIX_RE = new RegExp(
  String.raw`\b(?:[A-Z][A-Za-z0-9&.'-]*\s){0,4}[A-Z][A-Za-z0-9&.'-]*\s(?:Inc|LLC|Ltd|Limited|Corp|Corporation|Company|Co|Group|Technologies|Technology|Solutions|Systems|Services|Bank|Consulting|Labs|Pvt|Private Limited|GmbH|PLC|LLP|Partners)\b\.?`, "g");

const DEGREE_LEVEL = [
  [/ph\.?\s?d|doctorate|doctoral/, 4],
  [/master|m\.?\s?b\.?\s?a\b|mba|m\.?\s?tech|m\.?\s?sc|\bm\.?\s?s\b|\bm\.?\s?e\b|m\.?\s?com|m\.?\s?c\.?\s?a\b|\bm\.?\s?a\b|postgraduate|post graduate/, 3],
  [/bachelor|b\.?\s?tech|b\.?\s?sc|\bb\.?\s?s\b|\bb\.?\s?e\b|b\.?\s?com|b\.?\s?b\.?\s?a\b|b\.?\s?c\.?\s?a\b|\bb\.?\s?a\b|undergraduate|graduate degree|honou?rs|\bbs\b|\bba\b/, 2],
  [/associate degree|associate's|diploma|ged|high school|hsc|ssc|secondary/, 1],
];
export const DEGREE_NAMES = ["Not stated", "Diploma / associate", "Bachelor's", "Master's", "Doctorate"];

export function degreeLevel(text) {
  const t = fold(text).toLowerCase();
  for (const [rx, lvl] of DEGREE_LEVEL) if (rx.test(t)) return lvl;
  return 0;
}

const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };
function parseDate(s, nowYear) {
  s = s.toLowerCase().trim().replace(/\.+$/, "");
  if (["present", "current", "now", "till date", "today", "date"].includes(s)) return nowYear;
  let m = s.match(/^([a-z]+)\.?\s+(\d{4})/);
  if (m) return +m[2] + ((MONTHS[m[1].slice(0, 3)] || 1) - 1) / 12;
  m = s.match(/^(\d{1,2})\/(\d{4})/);
  if (m) return +m[2] + (+m[1] - 1) / 12;
  m = s.match(/^(\d{4})/);
  if (m) return +m[1];
  return null;
}
export const nowYearDefault = () => { const d = new Date(); return Math.round((d.getFullYear() + d.getMonth() / 12) * 10) / 10; };
const round1 = x => Number(x.toFixed(1)); // matches Python round() on the exact binary value (ties aside)

function employment(text) {
  let skip = false;
  return fold(text).split("\n").filter(line => {
    if (/^\s*(?:education|academic|degrees?|coursework|certifications?|projects?|publications?|internships?)\b/i.test(line)) skip = true;
    if (/^\s*(?:(?:professional|relevant|work|industry|employment|freelance|research)\s+)?(?:experience|employment|work history|work experience|career history|summary|employment history)\b/i.test(line)) skip = false;
    return !skip && !/\b(?:intern(?:ship)?|university|b\.?\s?tech|m\.?\s?tech|bachelor|master'?s|college)\b/i.test(line);
  }).join("\n");
}

export function yearsExperience(text, nowYear = nowYearDefault()) {
  const t = employment(text);
  const explicit = [];
  for (const m of t.matchAll(new RegExp(YEARS_EXP_SRC, "gi"))) { const v = parseFloat(m[1]); if (v < 50) explicit.push(v); }
  const spans = [];
  for (const m of t.matchAll(new RegExp(DATE_RANGE_SRC, "gi"))) {
    const a = parseDate(m[1], nowYear), b = parseDate(m[2], nowYear);
    if (a && b && 1960 < a && a <= b && b <= nowYear + 0.1 && b - a < 45) spans.push([a, b]);
  }
  spans.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  let total = 0, cur = null;
  for (const [a, b] of spans) {
    if (cur === null || a > cur[1]) { if (cur) total += cur[1] - cur[0]; cur = [a, b]; }
    else cur[1] = Math.max(cur[1], b);
  }
  if (cur) total += cur[1] - cur[0];
  return round1(Math.max(total, ...explicit));
}

export function requiredYears(text) {
  const t = fold(text).toLowerCase();
  const vals = [];
  const rx = /(?:at least|minimum(?: of)?|min\.?|over|more than)?\s*(\d{1,2})\s*(?:\+|plus)?\s*(?:-|to)?\s*(?:\d{1,2})?\s*(?:years?|yrs?|year\(s\))/g;
  for (const part of t.split(/[,;\n]|(?<=[.!?])\s+/)) {
    if (/\b(?:founded|established|ago|preferred|optional|nice.to.have|years? old|in business|bonus)\b/.test(part)) continue;
    for (const m of part.matchAll(rx)) { const v = parseInt(m[1], 10); if (v > 0 && v < 50) vals.push(v); }
  }
  return vals.length ? Math.max(...vals) : 0;
}

export function extractEntities(text, matcher, titles) {
  text = fold(text);
  const ents = [];
  const add = (label, s, e) => { if (e > s) ents.push({ label, start: s, end: e, text: text.slice(s, e) }); };
  for (const m of text.matchAll(EMAIL_RE)) add("EMAIL", m.index, m.index + m[0].length);
  for (const m of text.matchAll(URL_RE)) add("URL", m.index, m.index + m[0].length);
  for (const m of text.matchAll(PHONE_RE)) { const d = m[0].replace(/\D/g, ""); if (d.length >= 9 && d.length <= 15) add("PHONE", m.index, m.index + m[0].length); }
  for (const m of text.matchAll(DEGREE_RE)) add("DEGREE", m.index, m.index + m[0].length);
  for (const m of text.matchAll(INSTITUTION_RE)) add("INSTITUTION", m.index, m.index + m[0].length);
  for (const m of text.matchAll(ORG_SUFFIX_RE)) add("ORG", m.index, m.index + m[0].length);
  for (const m of text.matchAll(new RegExp(DATE_RANGE_SRC, "gi"))) add("DATE", m.index, m.index + m[0].length);
  for (const m of text.matchAll(new RegExp(YEARS_EXP_SRC, "gi"))) add("EXPERIENCE", m.index, m.index + m[0].length);
  if (titles) {
    const toks = skillTokens(text), n = toks.length, maxlen = titles.__maxlen__ || 5;
    let i = 0;
    while (i < n) {
      let hit = 0;
      for (let L = Math.min(maxlen, n - i); L > 0; L--) {
        const key = toks.slice(i, i + L).map(t => t[0]).join(" ");
        if (Object.prototype.hasOwnProperty.call(titles, key)) { hit = L; break; }
      }
      if (hit) { add("TITLE", toks[i][2], toks[i + hit - 1][3]); i += hit; } else i += 1;
    }
  }
  for (const m of matcher.find(text)) add("SKILL", m.start, m.end);
  const prio = { EMAIL: 0, URL: 1, PHONE: 2, DEGREE: 3, INSTITUTION: 4, ORG: 5, DATE: 6, EXPERIENCE: 7, TITLE: 8, SKILL: 9 };
  ents.sort((a, b) => prio[a.label] - prio[b.label] || a.start - b.start);
  const taken = [], out = [];
  for (const e of ents) {
    if (taken.some(([a, b]) => !(e.end <= a || e.start >= b))) continue;
    taken.push([e.start, e.end]); out.push(e);
  }
  out.sort((a, b) => a.start - b.start);
  return { text, entities: out };
}

// ----------------------------------------------------------------- quality signals
const SECTION_RE = {
  summary: /^\s*(?:professional\s+)?(?:summary|profile|objective|career objective|about me|professional profile)\b/im,
  experience: /^\s*(?:work\s+|professional\s+)?(?:experience|employment history|work history|career history)\b/im,
  education: /^\s*(?:education|academic|qualifications|academic background)\b/im,
  skills: /^\s*(?:technical\s+|core\s+|key\s+)?(?:skills|competencies|expertise|skill set|skills summary|highlights)\b/im,
  projects: /^\s*(?:academic\s+|personal\s+|key\s+)?projects?\b/im,
  certifications: /^\s*(?:certifications?|licenses?|certificates?|courses)\b/im,
};
const ACTION_VERBS = new Set(`achieved administered analyzed architected automated built collaborated configured coordinated created
decreased delivered deployed designed developed directed drove established executed expanded generated grew implemented
improved increased launched led maintained managed mentored migrated negotiated optimized organized oversaw partnered
planned produced reduced redesigned resolved scaled spearheaded streamlined supervised trained transformed won wrote`.split(/\s+/));
const QUANT_RE = /\b\d+(?:\.\d+)?\s?(?:%|percent|x\b|k\b|m\b|million|billion|users|customers|clients|hours|days|people|members|projects)|\$\s?\d/gi;

export function qualitySignals(text) {
  // Python's \s inside [ \t\u00a0] is literal; fold() already maps nbsp to space
  const t = fold(text).replace(/[ \t\u00a0]{3,}/g, "\n");
  const words = t.match(/[A-Za-z][A-Za-z'-]*/g) || [];
  const lines = t.split("\n").map(s => s.trim()).filter(Boolean);
  const low = words.map(w => w.toLowerCase());
  const sections = {};
  for (const [k, rx] of Object.entries(SECTION_RE)) sections[k] = rx.test(t);
  return {
    words: words.length,
    sections,
    n_sections: Object.values(sections).filter(Boolean).length,
    quantified: (t.match(QUANT_RE) || []).length,
    action_verbs: low.filter(w => ACTION_VERBS.has(w)).length,
    has_email: new RegExp(EMAIL_RE.source).test(t),
    has_phone: new RegExp(PHONE_RE.source).test(t),
    has_link: new RegExp(URL_RE.source, "i").test(t),
    first_person: low.filter(w => w === "i" || w === "me" || w === "my").length,
    lines: lines.length,
  };
}

// ----------------------------------------------------------------- roles
export function seniority(title) {
  const t = String(title || "");
  if (/\bintern(?:ship)?s?\b|trainee|apprentice/i.test(t)) return "Intern";
  if (/\blead\b|principal|staff|head of|director|vp\b|vice president|chief|architect/i.test(t)) return "Lead / Principal";
  if (/\bsenior\b|\bsr\.?\b|\biii\b|\biv\b/i.test(t)) return "Senior";
  if (/\bjunior\b|\bjr\.?\b|entry|associate|graduate|\bi\b/i.test(t)) return "Junior";
  return "Mid";
}
