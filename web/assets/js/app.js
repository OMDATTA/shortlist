import { mount, reset, mountWorkspace } from "../report.js";
import { profile, requirements, compare } from "./evidence.js";
import {
  SkillMatcher,
  extractEntities,
  qualitySignals,
  tfidfTokens,
  DEGREE_NAMES,
} from "./nlp.js";
import {
  Tfidf,
  prepare,
  pairFeatures,
  hgbPredict,
  chunkWords,
  dot,
} from "./match.js";
import { SAMPLE_RESUME, SAMPLE_JD } from "./sample.js";

const $ = (s) => document.querySelector(s);
const esc = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const pct = (x, d = 0) =>
  x == null || Number.isNaN(x) ? "–" : (100 * x).toFixed(d) + "%";
const money = (x) => (x == null ? "–" : "$" + Math.round(x / 1000) + "k");
const clip01 = (x) => Math.max(0, Math.min(1, x));
const DATA = new URL("../data/", import.meta.url).href;
const MAX_FILE_MB = 10;

// ---------------------------------------------------------------- friendly error surface
function notify(msg, kind = "error") {
  let el = document.getElementById("toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "toast";
    el.setAttribute("role", "status");
    el.setAttribute("aria-live", "polite");
    document.body.appendChild(el);
  }
  el.className = "toast " + kind;
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(notify.t);
  notify.t = setTimeout(() => {
    el.hidden = true;
  }, 7000);
}
window.addEventListener("error", (e) => {
  if (e.message)
    notify(
      "Something went wrong: " +
        e.message.replace(/^Uncaught (\w*Error: )?/, ""),
    );
});
window.addEventListener("unhandledrejection", (e) => {
  notify(
    "Something went wrong: " +
      (e.reason?.message || e.reason || "unknown error"),
  );
});

const state = {
  core: null,
  matcher: null,
  tfidf: null,
  category: null,
  market: null,
  report: null,
  mode: "jd",
  extractor: null,
  embState: "idle",
  catIdf: null,
};

async function getJSON(name) {
  const r = await fetch(DATA + name);
  if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`);
  return r.json();
}
async function loadCore() {
  if (state.core) return state.core;
  state.core = await getJSON("core.json");
  state.matcher = new SkillMatcher(state.core.skills);
  state.tfidf = new Tfidf(state.core.tfidf.vocab, state.core.tfidf.idf);
  return state.core;
}

// ---------------------------------------------------------------- routing
const VIEWS = ["analyze", "market", "lab", "about"];
async function route() {
  const h = location.hash.slice(1);
  if (h && !VIEWS.includes(h)) return; // in-page anchors such as the skip link keep the current view
  const v = h || "analyze";
  for (const id of VIEWS) $("#view-" + id).hidden = id !== v;
  document.querySelectorAll(".nav a").forEach((a) => {
    if (a.dataset.view !== v) a.removeAttribute("aria-current");
    else a.setAttribute("aria-current", "page");
  });
  try {
    if (v === "market")
      (await import("./market.js")).renderMarket(state, getJSON);
    if (v === "lab" || v === "about")
      (await import("./lab.js")).renderLab(state, getJSON, v);
  } catch (e) {
    console.error(e);
    const box = $("#view-" + v + " .page-head") || $("#view-" + v);
    box.insertAdjacentHTML(
      "beforeend",
      `<p class="err">This page could not load its data (${esc(e.message)}). Refresh to try again.</p>`,
    );
  }
  if (state.view !== v) window.scrollTo({ top: 0 });
  state.view = v;
}
window.addEventListener("hashchange", route);

// ---------------------------------------------------------------- embeddings (Transformers.js, lazy)
function setEmb(stateName, text) {
  state.embState = stateName;
  const el = $("#emb-status");
  el.dataset.state = stateName;
  el.querySelector(".txt").textContent = text;
}
function cacheStorageAvailable() {
  try {
    return typeof window.caches !== "undefined" && !!window.caches;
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
  env.useBrowserCache = cacheStorageAvailable(); // sandboxed iframes throw on any access to window.caches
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

// ---------------------------------------------------------------- file input
async function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = res;
    s.onerror = () => rej(new Error("Failed to load " + src));
    document.head.appendChild(s);
  });
}
async function readFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".pdf")) {
    const pdfjs = await import(
      new URL("../../vendor/pdfjs/pdf.min.mjs", import.meta.url).href
    );
    pdfjs.GlobalWorkerOptions.workerSrc = new URL(
      "../../vendor/pdfjs/pdf.worker.min.mjs",
      import.meta.url,
    ).href;
    const doc = await pdfjs.getDocument({ data: await file.arrayBuffer() })
      .promise;
    let text = "";
    for (let p = 1; p <= doc.numPages; p++) {
      const page = await doc.getPage(p);
      const tc = await page.getTextContent();
      let lastY = null;
      for (const it of tc.items) {
        const y = it.transform ? Math.round(it.transform[5]) : null;
        if (
          lastY !== null &&
          y !== null &&
          Math.abs(y - lastY) > 2 &&
          !text.endsWith("\n")
        )
          text += "\n";
        text += it.str + (it.hasEOL ? "\n" : "");
        lastY = y;
      }
      text += "\n\n";
    }
    return text
      .replace(/[ \t]+\n/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }
  if (name.endsWith(".docx")) {
    if (!window.mammoth)
      await loadScript(
        new URL("../../vendor/mammoth/mammoth.browser.min.js", import.meta.url)
          .href,
      );
    const r = await window.mammoth.extractRawText({
      arrayBuffer: await file.arrayBuffer(),
    });
    return r.value.trim();
  }
  return (await file.text()).trim();
}

// ---------------------------------------------------------------- role picker
function rolePreview(role) {
  const sk = role.skills
    .slice(0, 12)
    .map(
      ([s, sh]) =>
        `<span class="chip purple">${esc(s)} <b>${pct(sh)}</b></span>`,
    )
    .join("");
  const sal = role.salary_2026?.median
    ? `Median salary ${money(role.salary_2026.median)} (2026 snapshot, n=${role.salary_2026.n.toLocaleString()})`
    : "";
  $("#role-preview").innerHTML =
    `<p class="label">${esc(role.name)}</p><p class="hint mt-2">${sal}</p><div class="chips mt-4">${sk}</div><p class="hint mt-4">Share of postings mentioning each skill, blended across ${Object.values(
      role.n,
    )
      .reduce((a, b) => a + b, 0)
      .toLocaleString()} postings.</p>`;
}

// ---------------------------------------------------------------- analysis
function categoryProbs(text) {
  const m = state.category;
  if (!state.catIdf) state.catIdf = m.idf;
  const counts = new Map();
  for (const w of tfidfTokens(text))
    if (state.catIdf[w] !== undefined) counts.set(w, (counts.get(w) || 0) + 1);
  let norm = 0;
  const vec = [];
  for (const [w, n] of counts) {
    const x = (1 + Math.log(n)) * state.catIdf[w];
    vec.push([w, x]);
    norm += x * x;
  }
  norm = Math.sqrt(norm) || 1;
  const z = m.intercept.slice();
  for (const [w, x] of vec) {
    const ws = m.weights[w];
    if (ws) for (const [c, v] of ws) z[c] += (v * x) / norm;
  }
  const sm = (a) => {
    const mx = Math.max(...a);
    const e = a.map((v) => Math.exp(v - mx));
    const s = e.reduce((p, q) => p + q, 0);
    return e.map((v) => v / s);
  };
  const p = sm(z); // the TF-IDF model alone beat the TF-IDF + embedding ensemble on held-out resumes
  return m.labels.map((l, i) => [l, p[i]]).sort((a, b) => b[1] - a[1]);
}

function rankMissing(det, rc, role, core) {
  const userSkills = Object.keys(rc.skills);
  const jw = det.jdWeights,
    maxW = Math.max(1e-6, ...Object.values(jw));
  const roleShare = Object.fromEntries(
    (role?.skills || []).map(([s, sh]) => [s, sh]),
  );
  const cand = new Map();
  for (const s of det.missing) cand.set(s, { s, inJD: true });
  for (const [s] of role?.skills || [])
    if (!rc.skills[s] && !cand.has(s) && core.skills[s]?.cat !== "soft")
      cand.set(s, { s, inJD: false });
  const out = [];
  for (const c of cand.values()) {
    const s = c.s;
    const jdPart = c.inJD ? jw[s] / maxW : 0;
    const demand = roleShare[s] ?? 0;
    const prem = clip01((core.premium[s] ?? 0) / 0.12);
    let adj = 0,
      adjWith = null;
    for (const u of userSkills) {
      const nb = core.cooc[u];
      if (!nb) continue;
      const hit = nb.find(([n]) => n === s);
      if (hit && hit[1] > adj) {
        adj = hit[1];
        adjWith = u;
      }
    }
    const adjN = clip01((adj - 1) / 3);
    const soft = core.skills[s]?.cat === "soft" ? 0.5 : 1;
    const priority =
      soft *
        (0.45 * jdPart +
          0.25 * clip01(demand / 0.5) +
          0.15 * prem +
          0.15 * adjN) +
      (c.inJD ? 0.05 : 0);
    const why = [];
    if (c.inJD)
      why.push(
        jw[s] > 1.2
          ? "Mentioned repeatedly in the posting"
          : "Asked for in the posting",
      );
    if (demand) why.push(`in ${pct(demand)} of ${role.name} postings`);
    if ((core.premium[s] ?? 0) > 0.02)
      why.push(`about +${pct(core.premium[s])} median salary in data roles`);
    if (adjWith) why.push(`often paired with ${adjWith}, which you have`);
    out.push({ ...c, priority, why });
  }
  return out.sort((a, b) => b.priority - a.priority);
}

function learningPath(recs, rc, core, maxSkills = 6) {
  const have = new Set(Object.keys(rc.skills));
  const L = core.learning,
    picked = [],
    seen = new Set();
  const visit = (s, isPre, depth) => {
    if (seen.has(s) || have.has(s) || depth > 4) return;
    seen.add(s);
    for (const p of L[s]?.pre || []) visit(p, true, depth + 1);
    picked.push({
      s,
      pre: isPre,
      h: L[s]?.h ?? 20,
      res: L[s]?.res || [
        [
          `Search free courses for ${s}`,
          `https://www.google.com/search?q=${encodeURIComponent("learn " + s + " free course official documentation")}`,
        ],
      ],
    });
  };
  for (const r of recs.slice(0, maxSkills)) visit(r.s, false, 0);
  return picked;
}

function roleMatches(rc, embR, core) {
  return core.roles
    .map((r) => {
      const sh = r.skills.filter(([s]) => core.skills[s].cat !== "soft");
      const tot = sh.reduce((a, [, v]) => a + v, 0) || 1;
      const cov =
        sh.filter(([s]) => rc.skills[s]).reduce((a, [, v]) => a + v, 0) / tot;
      const sem = embR ? dot(embR, r.centroid) : null;
      const fit = embR ? 0.6 * cov + 0.4 * clip01((sem - 0.15) / 0.5) : cov;
      return { r, cov, sem, fit };
    })
    .sort((a, b) => b.fit - a.fit);
}

const FEATURE_LABEL = {
  skill_cov: "Skill coverage",
  hard_cov: "Core skill coverage",
  jaccard: "Skill-set overlap",
  tfidf_cos: "Keyword similarity",
  emb_cos: "Semantic similarity",
  title_overlap: "Title match",
  exp_gap: "Experience vs requirement",
  exp_short: "Experience shortfall",
  edu_gap: "Education vs requirement",
  n_jd_skills: "Posting skill count",
  log_res_words: "Resume length",
};

let revision = 0,
  fileVersion = 0,
  worker = null,
  rejectWorker = null;
function invalidate() {
  revision++;
  if ($("#go").disabled) {
    worker?.terminate();
    worker = null;
    rejectWorker?.(new Error("Cancelled"));
    rejectWorker = null;
    setEmb("idle", "Cancelled");
  }
  $("#cancel").hidden = true;
  $("#go").disabled = false;
  $("#go").textContent = "Analyze match";
  reset();
  const box = $("#results");
  box.removeAttribute("aria-busy");
  box.replaceChildren();
}
async function vector(text) {
  if (!window.Worker || window.origin === "null") return embed(text);
  try {
    worker ??= new window.Worker(new URL("./inference.js", import.meta.url), {
      type: "module",
    });
    return await new Promise((resolve, reject) => {
      rejectWorker = reject;
      worker.onerror = () => reject(new Error("Worker failed"));
      worker.onmessage = ({ data }) => {
        if (data.progress) {
          setEmb(...data.progress);
          return;
        }
        rejectWorker = null;
        if (data.error) reject(new Error(data.error));
        else {
          setEmb("ready", "Semantic model ready");
          resolve(data.vector);
        }
      };
      worker.postMessage(text);
    });
  } catch (e) {
    if (e.message === "Cancelled") throw e;
    worker?.terminate();
    worker = null;
    return embed(text);
  }
}
async function analyze() {
  const btn = $("#go");
  const res = $("#results");
  if (btn.disabled) return;
  invalidate();
  const token = revision;

  const MAX_CHARS = 60000;
  let resume = $("#resume").value.trim();
  const jdRaw = $("#jd").value.trim();
  const words = (t) => t.split(/\s+/).filter(Boolean).length;
  if (words(resume) < 30) {
    res.innerHTML = `<p class="err">Paste a resume of at least 30 words, or load the sample.</p>`;
    return;
  }
  if (state.mode === "jd" && words(jdRaw) < 15) {
    res.innerHTML = `<p class="err">Paste a job description (at least 15 words), or switch to a role profile.</p>`;
    return;
  }
  if (!$("#years").checkValidity()) {
    $("#years").reportValidity();
    return;
  }
  if (state.mode === "jd" && jdRaw.length > MAX_CHARS)
    notify(
      "Only the first 60,000 characters of the job description are analysed.",
      "info",
    );
  if (resume.length > MAX_CHARS) {
    resume = resume.slice(0, MAX_CHARS);
    notify(
      `Only the first ${MAX_CHARS.toLocaleString()} characters of the resume were analysed.`,
      "info",
    );
  }
  $("#cancel").hidden = false;
  btn.disabled = true;
  btn.textContent = "Analyzing…";
  res.setAttribute("aria-busy", "true");
  let core, role, jdText;
  try {
    core = await loadCore();
    role =
      state.mode === "role"
        ? core.roles.find((r) => r.name === $("#role").value) || core.roles[0]
        : null;
    jdText = state.mode === "role" ? role.jd : jdRaw.slice(0, MAX_CHARS);
  } catch (e) {
    if (token !== revision) return;
    $("#cancel").hidden = true;
    res.innerHTML = `<p class="err">The model files could not load (${esc(e.message)}). Check your connection and refresh.</p>`;
    btn.disabled = false;
    btn.textContent = "Analyze match";
    res.removeAttribute("aria-busy");
    return;
  }
  try {
    if (!state.category) state.category = await getJSON("category.json");
    if (token !== revision) return;
    const person = profile(resume, state.matcher);
    const needs = requirements(jdText, state.matcher);
    const analysis = compare(person, needs);
    let embR = null,
      embJ = null;
    if ($("#use-emb").checked) {
      try {
        embR = await vector(person.text);
        if (token !== revision) return;
        embJ =
          state.mode === "role"
            ? Float32Array.from(role.centroid)
            : await vector(jdText);
      } catch (e) {
        if (token !== revision) return;
        console.warn(e);
        setEmb("off", "Semantic model unavailable, using TF-IDF only");
        embR = embJ = null;
      }
    } else setEmb("off", "Semantic model off, using TF-IDF only");
    const useEmb = !!embR;
    if (token !== revision) return;
    const rc = prepare(person.text, state.matcher, state.tfidf, "resume");
    rc.years = person.years;
    const jc = prepare(jdText, state.matcher, state.tfidf, "jd");
    if (!Object.keys(jc.skills).length) {
      res.innerHTML = `<p class="err">No recognisable skills were found in the job description, so a match score would not be meaningful. Paste the full posting, including its requirements, or pick a role profile.</p>`;
      return;
    }
    jc.reqYears = Math.max(
      0,
      ...needs.filter((n) => n.priority !== "Preferred").map((n) => n.years),
      jc.reqYears,
    );
    if ($("#years").value !== "" && $("#years").checkValidity())
      rc.years = Number($("#years").value);
    const embCos = useEmb ? dot(embR, embJ) : null;
    const { f, matched, missing } = pairFeatures(rc, jc, core.skills, embCos);
    const raw = hgbPredict(useEmb ? core.match.hgb : core.match.hgb_no_emb, f);
    const score = clip01(raw);
    const model = useEmb ? core.match.hgb : core.match.hgb_no_emb;
    const contrib = Object.fromEntries(
      model.features.map((key) => [
        key,
        score - clip01(hgbPredict(model, { ...f, [key]: 0 })),
      ]),
    );
    const roles = roleMatches(rc, embR, core);
    const refRole =
      role ||
      core.roles.find(
        (r) =>
          jdText.split("\n")[0].trim().toLowerCase() === r.name.toLowerCase(),
      ) ||
      roles[0].r;
    const recs = rankMissing(
      { jdWeights: jc.weights, missing },
      rc,
      refRole,
      core,
    );
    const mandatory = new Set(
      needs.filter((r) => r.priority === "Required").map((r) => r.skill),
    );
    recs.sort(
      (a, b) => Number(mandatory.has(b.s)) - Number(mandatory.has(a.s)),
    );
    const path = learningPath(recs, rc, core);
    const cats = categoryProbs(person.text);
    const ents = extractEntities(resume, state.matcher, core.titles);
    const q = qualitySignals(resume);
    if (token !== revision) return;
    render({
      f,
      contrib,
      matched,
      missing,
      recs,
      path,
      roles,
      cats,
      ents,
      q,
      rc,
      jc,
      useEmb,
      role,
      refRole,
      core,
    });
    const modelName = useEmb ? "MiniLM + TF-IDF" : "TF-IDF";
    mount($("#report"), {
      ...analysis,
      person: resume,
      job: jdText,
      at: new Date().toLocaleString(),
      model: modelName,
      track: $("#track").value,
      years: rc.years,
      score: analysis.sufficient ? Math.round(100 * score) : null,
      path,
      upload: readFile,
      compare: (a, b) =>
        compare(profile(a, state.matcher), requirements(b, state.matcher)),
    });
    if (!analysis.sufficient) $("#r-why").closest("section").hidden = true;
    if (useEmb && [resume, jdText].some((t) => words(t) > 1024))
      notify(
        "MiniLM samples eight passages across long documents. Keyword analysis covers the full input.",
        "info",
      );
  } catch (e) {
    if (token !== revision) return;
    console.error(e);
    res.innerHTML = `<p class="err">Something went wrong: ${esc(e.message)}</p>`;
  } finally {
    if (token === revision) {
      $("#cancel").hidden = true;
      btn.disabled = false;
      btn.textContent = "Analyze match";
      res.removeAttribute("aria-busy");
      res.dataset.run = String(Number(res.dataset.run || 0) + 1);
    }
  }
}

// ---------------------------------------------------------------- rendering
function meter(label, sub, v, txt) {
  return `<div class="meter"><span class="k">${esc(label)}${sub ? `<small>${esc(sub)}</small>` : ""}</span><span class="bar"><span style="width:${Math.round(clip01(v) * 100)}%"></span></span><span class="v">${txt}</span></div>`;
}

function render(o) {
  const {
    f,
    contrib,
    matched,
    missing,
    recs,
    path,
    roles,
    cats,
    ents,
    q,
    rc,
    jc,
    useEmb,
    refRole,
    core,
  } = o;
  const yrs = rc.years,
    req = jc.reqYears;
  const expV = req > 0 ? clip01(yrs / req) : 1,
    expTxt = req > 0 ? `${yrs} / ${req} yrs` : `${yrs} yrs`;
  const eduV = jc.degree > 0 ? clip01((rc.degree + 0.0001) / jc.degree) : 1;
  const meters = [
    meter(
      "Skill coverage",
      `${matched.length} of ${matched.length + missing.length} posting skills`,
      f.skill_cov,
      pct(f.skill_cov),
    ),
    meter(
      "Core skill coverage",
      "technical and domain skills only",
      f.hard_cov,
      pct(f.hard_cov),
    ),
    useEmb
      ? meter(
          "Semantic similarity",
          "MiniLM embeddings, cosine",
          clip01(f.emb_cos),
          f.emb_cos.toFixed(2),
        )
      : "",
    meter(
      "Keyword similarity",
      "TF-IDF cosine",
      clip01(f.tfidf_cos),
      f.tfidf_cos.toFixed(2),
    ),
    state.mode === "jd"
      ? meter(
          "Title match",
          "posting title words found in resume",
          f.title_overlap,
          pct(f.title_overlap),
        )
      : "",
    meter(
      "Experience",
      req > 0 ? "estimated vs required" : "no requirement found",
      expV,
      expTxt,
    ),
    meter(
      "Education",
      `${DEGREE_NAMES[rc.degree]} vs ${jc.degree ? DEGREE_NAMES[jc.degree] : "none stated"}`,
      eduV,
      jc.degree ? (rc.degree >= jc.degree ? "meets" : "below") : "–",
    ),
  ].join("");

  const cEntries = Object.entries(contrib)
    .filter(([k]) => FEATURE_LABEL[k])
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 5);
  const maxC = Math.max(...cEntries.map(([, v]) => Math.abs(v)), 1e-6);
  const contribHTML = cEntries
    .map(
      ([k, v]) =>
        `<div class="meter"><span class="k">${FEATURE_LABEL[k]}</span><span class="bar"><span style="width:${Math.round((Math.abs(v) / maxC) * 100)}%;background:${v >= 0 ? "var(--color-primary)" : "var(--chart-5)"}"></span></span><span class="v">${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)}</span></div>`,
    )
    .join("");

  const recHTML =
    recs
      .slice(0, 8)
      .map(
        (r, i) =>
          `<div class="rec-item"><span class="rank">${i + 1}</span><div><div class="t">${esc(r.s)} ${r.inJD ? `<span class="chip purple">in posting</span>` : `<span class="chip">common for ${esc(refRole.name)}</span>`}</div><div class="why">${esc(r.why.join(" · "))}</div></div><span class="pri">${Math.round(r.priority * 100)}</span></div>`,
      )
      .join("") ||
    `<p class="hint">No gaps to recommend. Try a more senior posting or another role profile.</p>`;
  const hours = path.reduce((a, p) => a + p.h, 0);
  const pathHTML = path.length
    ? `<div class="plan-sum"><span><b>${path.length}</b> steps</span><span><b>${hours}</b> hours total</span><span>about <b>${Math.ceil(hours / 8)}</b> weeks at 8 h/week</span></div>
    <ol class="timeline">${path
      .map(
        (
          p,
        ) => `<li class="${p.pre ? "pre" : ""}"><div class="row"><span class="t">${esc(p.s)}</span><span class="meta">${p.h} h${p.pre ? " · prerequisite" : ""}</span></div>
      <div class="res">${p.res.map(([t, u]) => `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t)}</a>`).join("")}</div></li>`,
      )
      .join("")}</ol>`
    : `<p class="hint">No learning steps needed for this target.</p>`;

  const rolesHTML = `<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Role</th><th class="num">Skill coverage</th>${useEmb ? `<th class="num">Semantic</th>` : ""}<th class="num">Median salary</th></tr></thead><tbody>
    ${roles
      .slice(0, 6)
      .map(
        (x, i) =>
          `<tr class="${i === 0 ? "best" : ""}"><td>${esc(x.r.name)}</td><td class="num"><span class="minibar" style="width:${Math.round(x.cov * 60)}px"></span>${pct(x.cov)}</td>${useEmb ? `<td class="num">${x.sem.toFixed(2)}</td>` : ""}<td class="num">${money(x.r.salary_2026?.median)}</td></tr>`,
      )
      .join("")}
    </tbody></table></div><p class="note">Coverage of each role's core skills, weighted by how often postings ask for them. Salaries are 2026 ATS medians (USD).</p>`;

  const catHTML = cats
    .slice(0, 3)
    .map(([l, p]) => meter(l, "", p, pct(p)))
    .join("");

  // NER
  let html = "",
    last = 0;
  const t = ents.text;
  for (const e of ents.entities) {
    html +=
      esc(t.slice(last, e.start)) +
      `<mark data-l="${e.label}" title="${e.label}">${esc(t.slice(e.start, e.end))}</mark>`;
    last = e.end;
  }
  html += esc(t.slice(last));
  const cnt = (l) => ents.entities.filter((e) => l.includes(e.label)).length;
  const groups = [
    ["SKILL", "Skills", ["SKILL"], "#e7defb"],
    ["TITLE", "Job titles", ["TITLE"], "#f3e2c4"],
    ["ORG", "Organisations", ["ORG"], "#dbe8d6"],
    ["EDU", "Education", ["DEGREE", "INSTITUTION"], "#f6dbe2"],
    ["DATE", "Dates & experience", ["DATE", "EXPERIENCE"], "#dde3ee"],
    ["CONTACT", "Contact", ["EMAIL", "PHONE", "URL"], "#ece7dc"],
  ];
  const legend = groups
    .map(
      ([k, l, labs, c]) =>
        `<button aria-pressed="true" data-g="${k}"><i style="background:${c}"></i>${l} ${cnt(labs)}</button>`,
    )
    .join("");

  // checklist
  const B = core.benchmarks.resume_parser;
  const checks = [];
  const add = (ok, title, detail) =>
    checks.push(
      `<li class="${ok ? "pass" : "warn"}"><span class="ic" aria-hidden="true">${ok ? "✓" : "!"}</span><div><div class="t">${title}</div><div class="d">${detail}</div></div></li>`,
    );
  add(
    q.words >= B.words.p25 && q.words <= Math.max(B.words.p75, 900),
    `Length: ${q.words} words`,
    `Typical resumes run ${Math.round(B.words.p25)}–${Math.round(B.words.p75)} words (middle half of ${core.benchmarks.n.resume_parser.toLocaleString()} parsed resumes).`,
  );
  add(
    q.quantified >= Math.max(3, B.quantified.p50),
    `Quantified results: ${q.quantified}`,
    `Numbers, percentages and amounts make impact concrete. The median resume has ${B.quantified.p50}; aim for 3 or more.`,
  );
  add(
    q.action_verbs >= Math.max(5, B.action_verbs.p50),
    `Action verbs: ${q.action_verbs}`,
    `Start bullets with verbs such as built, led or reduced. The median resume uses ${B.action_verbs.p50}.`,
  );
  const missSec = (
    $("#track").value === "Graduate"
      ? ["education", "skills"]
      : ["experience", "education", "skills"]
  ).filter((k) => !q.sections[k]);
  add(
    !missSec.length,
    missSec.length
      ? `Missing section headings: ${missSec.join(", ")}`
      : "Core sections present",
    "Clear Experience, Education and Skills headings help both people and applicant tracking systems parse the resume.",
  );
  add(
    q.has_email && q.has_phone,
    "Contact details",
    q.has_email && q.has_phone
      ? "Email and phone found."
      : `Add ${[!q.has_email && "an email address", !q.has_phone && "a phone number"].filter(Boolean).join(" and ")}.`,
  );
  add(
    q.has_link,
    "Profile link",
    q.has_link
      ? "LinkedIn, GitHub or portfolio link found."
      : "Add a LinkedIn, GitHub or portfolio link if you have one.",
  );
  add(
    q.first_person <= 2,
    `First-person pronouns: ${q.first_person}`,
    "Resumes conventionally drop “I”, “me” and “my”.",
  );
  add(
    Object.keys(rc.skills).length >= B.n_skills.p50,
    `Recognised skills: ${Object.keys(rc.skills).length}`,
    `The median resume lists ${B.n_skills.p50} skills from our 1,300-skill taxonomy.`,
  );
  add(
    f.hard_cov >= 0.6,
    `Posting keyword coverage: ${pct(f.hard_cov)}`,
    "Covering at least 60% of a posting's core skills is a common screening heuristic. Add the ones you really have.",
  );
  const passed = checks.filter((c) => c.startsWith('<li class="pass"')).length;

  $("#results").innerHTML = `
  <section id="report" class="card"></section><div class="grid-results">
    <div class="stack">
      <section class="card" aria-labelledby="r-break"><div class="card-head"><h2 id="r-break">Breakdown</h2></div><div class="meter-list">${meters}</div></section>
      <section class="card" aria-labelledby="r-why"><div class="card-head"><div><h2 id="r-why">Model sensitivity</h2><p class="sub">Similarity minus the prediction with one input set to zero, in points. These effects do not add up.</p></div></div><div class="meter-list">${contribHTML}</div></section>
      <section class="card" aria-labelledby="r-roles"><div class="card-head"><h2 id="r-roles">Best-fitting roles</h2></div>${rolesHTML}</section>
      <section class="card" aria-labelledby="r-cat"><div class="card-head"><div><h2 id="r-cat">Resume category</h2><p class="sub">Classifier trained on 12,000 deduplicated resumes in 43 categories.</p></div></div><div class="meter-list">${catHTML}</div></section>
    </div>
    <div class="stack">
      <section class="card" aria-labelledby="r-rec"><div class="card-head"><div><h2 id="r-rec">Recommended skills</h2><p class="sub">Ranked by posting emphasis, demand in ${esc(refRole.name)} postings, salary premium and closeness to skills you already have.</p></div></div><div class="rec">${recHTML}</div></section>
      <section class="card" aria-labelledby="r-path"><div class="card-head"><div><h2 id="r-path">Learning path</h2><p class="sub">Prerequisites come first. Hours are planning estimates to working proficiency.</p></div></div>${pathHTML}</section>
      <section class="card" aria-labelledby="r-check"><div class="card-head"><div><h2 id="r-check">Resume checklist</h2><p class="sub">${passed} of ${checks.length} checks passed, benchmarked on real resumes.</p></div></div><ul class="checks">${checks.join("")}</ul></section>
      <section class="card" aria-labelledby="r-ner"><div class="card-head"><div><h2 id="r-ner">Extracted entities</h2><p class="sub">Rule- and gazetteer-based named entity recognition. Estimated experience ${rc.years} years; highest degree ${DEGREE_NAMES[rc.degree].toLowerCase()}.</p></div></div>
        <div class="legend" role="group" aria-label="Toggle entity types">${legend}</div><div class="ner" id="ner" tabindex="0">${html}</div></section>
    </div>
  </div>`;
  document.querySelectorAll(".legend button").forEach((b) =>
    b.addEventListener("click", () => {
      const on = b.getAttribute("aria-pressed") === "true";
      b.setAttribute("aria-pressed", String(!on));
      $("#ner").classList.toggle("hide-" + b.dataset.g, on);
    }),
  );
  $("#results").scrollIntoView({
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "instant"
      : "smooth",
    block: "start",
  });
}

// ---------------------------------------------------------------- wiring
function setMode(m) {
  state.mode = m;
  $("#mode-jd").setAttribute("aria-pressed", String(m === "jd"));
  $("#mode-role").setAttribute("aria-pressed", String(m === "role"));
  $("#jd-pane").hidden = m !== "jd";
  $("#role-pane").hidden = m !== "role";
}
async function upload(file) {
  const version = ++fileVersion;
  invalidate();
  updateDocument("#resume", "");
  $("#years").value = "";
  const hint = $("#resume-hint");
  hint.classList.remove("bad");
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (!["pdf", "docx", "txt", "md"].includes(ext)) {
    hint.classList.add("bad");
    hint.textContent = `${file.name} is not supported. Use PDF, DOCX or TXT (older .doc files: save as DOCX first).`;
    return;
  }
  if (file.size > MAX_FILE_MB * 1024 * 1024) {
    hint.classList.add("bad");
    hint.textContent = `${file.name} is larger than ${MAX_FILE_MB} MB. Use a smaller file or paste the text.`;
    return;
  }
  hint.textContent = `Reading ${file.name}…`;
  try {
    const text = await readFile(file);
    if (version !== fileVersion) return;
    invalidate();
    if (text.split(/\s+/).filter(Boolean).length < 30)
      throw new Error(
        "almost no text was found (scanned PDFs are images and cannot be read)",
      );
    updateDocument("#resume", text);
    hint.textContent = `Loaded ${file.name} locally. Check the text and fix any garbled lines.`;
  } catch (err) {
    if (version !== fileVersion) return;
    hint.classList.add("bad");
    hint.textContent = `Could not read ${file.name}: ${String(err.message || err).replace(/\.+$/, "")}. Paste the text instead.`;
  }
}

function updateDocument(id, text) {
  const el = $(id);
  el.value = text;
  el.dispatchEvent(new Event("documentchange"));
}
async function init() {
  mountWorkspace($("#editors"), { onUpload: upload, onAnalyze: analyze });
  route();
  for (const id of ["cache", "uncache"])
    $("#" + id).onclick = async () => {
      const msg = $("#saved");
      $("#cache").disabled = $("#uncache").disabled = true;
      try {
        if (!navigator.serviceWorker || !window.caches)
          throw Error("Storage unavailable");
        if (id === "cache") {
          msg.textContent = "Saving application files…";
          await navigator.serviceWorker.register("./offline.js");
          const registration = await navigator.serviceWorker.ready;
          const channel = new window.MessageChannel();
          await new Promise((ok, fail) => {
            const timer = setTimeout(fail, 180000);
            channel.port1.onmessage = (e) => {
              clearTimeout(timer);
              if (e.data) ok();
              else fail();
            };
            registration.active.postMessage("save", [channel.port2]);
          });
          msg.textContent = "Saved for offline use.";
        } else {
          const reg = await navigator.serviceWorker.getRegistration("./");
          if (reg?.active?.scriptURL.endsWith("/offline.js"))
            await reg.unregister();
          for (const k of await window.caches.keys())
            if (k.startsWith("shortlist-static-"))
              await window.caches.delete(k);
          msg.textContent =
            "Offline copy removed. Browser model caches may remain.";
        }
      } catch {
        msg.textContent =
          "Offline storage unavailable. Check browser permissions, available space and connection.";
      } finally {
        $("#cache").disabled = $("#uncache").disabled = false;
      }
    };
  $("#theme").onclick = () => {
    const dark = document.documentElement.classList.toggle("dark");
    $("#theme").textContent = dark ? "Light mode" : "Dark mode";
    $("#theme").setAttribute("aria-pressed", String(dark));
    window.dispatchEvent(new Event("themechange"));
  };
  $("#clear").onclick = () => {
    fileVersion++;
    invalidate();
    worker?.terminate();
    worker = null;
    updateDocument("#jd", "");
    updateDocument("#resume", "");
    $("#years").value = "";
    $("#resume-hint").textContent = "Workspace cleared.";
    $("#resume-hint").classList.remove("bad");
    setMode("jd");
    $("#resume").focus();
  };
  $("#cancel").onclick = invalidate;
  for (const el of document.querySelectorAll(
    "#resume,#jd,#role,#years,#track,#use-emb",
  ))
    el.addEventListener("input", () => {
      if (el.id === "resume") {
        fileVersion++;
        $("#resume-hint").textContent = "Edited locally.";
        $("#resume-hint").classList.remove("bad");
      }
      invalidate();
    });
  for (const el of document.querySelectorAll("#sample,#mode-jd,#mode-role"))
    el.addEventListener("click", invalidate);

  $("#mode-jd").addEventListener("click", () => setMode("jd"));
  $("#mode-role").addEventListener("click", () => setMode("role"));
  $("#sample").addEventListener("click", () => {
    fileVersion++;
    $("#resume-hint").textContent = "Fictional sample · Priya Raman";
    $("#resume-hint").classList.remove("bad");
    $("#years").value = "";
    updateDocument("#resume", SAMPLE_RESUME);
    if (state.mode === "jd") updateDocument("#jd", SAMPLE_JD);
  });
  $("#go").addEventListener("click", analyze);
  $("#use-emb").addEventListener("change", (e) =>
    setEmb(
      e.target.checked ? (state.extractor ? "ready" : "idle") : "off",
      e.target.checked
        ? state.extractor
          ? "Semantic model ready"
          : "MiniLM · 45 MB on first use"
        : "Off, using TF-IDF only",
    ),
  );
  const core = await loadCore();
  const sel = $("#role");
  sel.innerHTML = core.roles
    .map((r) => `<option>${esc(r.name)}</option>`)
    .join("");
  sel.value = "Data Scientist";
  rolePreview(core.roles.find((r) => r.name === sel.value));
  sel.addEventListener("change", () =>
    rolePreview(core.roles.find((r) => r.name === sel.value)),
  );
  $("#facts").innerHTML =
    `<span><b>${Object.keys(core.skills).length.toLocaleString()}</b> skills</span><span><b>${core.roles.length}</b> role profiles</span><span><b>${Object.keys(core.learning).length}</b> curated learning paths</span><span><b>0</b> bytes uploaded</span>`;
}
init();
