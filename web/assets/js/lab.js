// Model lab + Data & ethics views, rendered from report.json.
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f3 = v => (v == null ? "–" : Number(v).toFixed(3));
const pc = v => (v == null ? "–" : Math.round(v * 1000) / 10 + "%");
let done = { lab: false, about: false };

function table(cols, rows, bestCol, higher = true) {
  let best = null;
  if (bestCol != null) { const vals = rows.map(r => r[bestCol]).filter(v => typeof v === "number"); best = higher ? Math.max(...vals) : Math.min(...vals); }
  return `<div class="tbl-wrap"><table class="tbl"><thead><tr>${cols.map((c, i) => `<th class="${i ? "num" : ""}">${esc(c)}</th>`).join("")}</tr></thead><tbody>
  ${rows.map(r => `<tr class="${bestCol != null && r[bestCol] === best ? "best" : ""}">${r.map((v, i) => `<td class="${i ? "num" : ""}">${typeof v === "number" ? f3(v) : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const card = (title, sub, body) => `<section class="card mt-6"><div class="card-head"><div><h2>${title}</h2>${sub ? `<p class="sub">${sub}</p>` : ""}</div></div>${body}</section>`;

export const SOURCES = [
  ["Resume–job match scores (resume_data.csv)", "Kaggle upload: 9,544 resume–job pairs with matched_score", "https://www.kaggle.com/datasets/saugataroyarghya/resume-dataset", "See Kaggle page"],
  ["AI resume screening (30k, synthetic)", "Kaggle upload: 30,000 synthetic candidates with a shortlisted label", "https://www.kaggle.com/datasets/sonalshinde123/ai-driven-resume-screening-dataset", "See Kaggle page"],
  ["Resume dataset 200k (enhanced)", "Kaggle upload: 200,000 synthetic candidates with a hired label", "https://www.kaggle.com/datasets/rhythmghai/resume-screening-dataset-200k-candidates", "See Kaggle page"],
  ["Resume–job description fit", "8,000 resume–JD pairs labelled No / Potential / Good fit", "https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit", "Not stated on card"],
  ["Resume Atlas", "13,389 resumes in 43 categories", "https://huggingface.co/datasets/ahmedheakl/resume-atlas", "MIT"],
  ["LiveCareer resumes", "2,484 resumes in 24 categories", "https://huggingface.co/datasets/opensporks/resumes", "CC0-1.0"],
  ["Resume parser dataset", "Resumes with gold skill lists", "https://huggingface.co/datasets/md-zain/resume-parser-dataset", "Not stated on card"],
  ["Data jobs 2023", "785,741 data-job postings with skills and salaries", "https://huggingface.co/datasets/lukebarousse/data_jobs", "Apache-2.0"],
  ["Tech job postings & salaries 2026", "394,300 ATS postings from tech companies", "https://huggingface.co/datasets/zalizedata/tech-job-postings-salary-dataset", "CC BY-NC 4.0"],
  ["LinkedIn job postings 2023", "33,246 postings with salaries", "https://huggingface.co/datasets/xanderios/linkedin-job-postings", "MIT"],
  ["O*NET 30.0 database", "Technology skills, alternate titles and occupations", "https://www.onetcenter.org/dl_files/database/db_30_0_text/", "CC BY 4.0"],
  ["Dataturks resume NER", "220 annotated resumes (skills, degrees, companies…)", "https://github.com/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy", "See repository"],
  ["all-MiniLM-L6-v2", "Sentence embedding model (run in the browser as Xenova/all-MiniLM-L6-v2)", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2", "Apache-2.0"],
];

export async function renderLab(state, getJSON, view) {
  if (done[view]) return;
  done[view] = true;
  if (!state.report) {
    try { state.report = await getJSON("report.json"); } catch (e) { done[view] = false; $(view === "lab" ? "#lab" : "#ethics").innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  }
  const R = state.report;
  if (view === "about") return renderAbout(R);
  const M = R.match, Cat = R.category, N = R.ner, S = R.screening;
  let h = "";

  h += `<div class="kpis">${[
    [f3(M.regression["HistGradientBoosting (all features)"].spearman), "Spearman, match score", `vs ${f3(M.regression["baseline: emb_cos"].spearman)} for embeddings alone`],
    [f3(M.regression_unseen_jobs["HistGradientBoosting (all features)"].ndcg10_per_job), "NDCG@10 on unseen jobs", "ranking resumes for a new posting"],
    [pc(Cat.in_domain["TF-IDF + LogisticRegression (pruned to top 20% weights)"]?.accuracy), "category accuracy", `${Cat.n_classes} classes, ${Cat.n_atlas_dedup.toLocaleString()} deduplicated resumes`],
    [f3(N.rule_gazetteer?.macro_f1), "NER macro-F1 (in-browser rules)", `${f3(N.hybrid_rules_plus_spacy?.macro_f1)} with a trained spaCy model added`],
  ].map(([v, l, d]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${d}</div></div>`).join("")}</div>`;

  const regRows = o => Object.entries(o).map(([k, v]) => [k, v.spearman, v.mae, v.ndcg10_per_job, v.auc_top_quartile]);
  h += card("Compatibility score (regression)", `${M.n_pairs.toLocaleString()} resume–job pairs (${M.n_resumes} resumes × ${M.n_jobs} jobs) with a 0–1 match score. 5-fold cross-validation grouped by resume, so no resume is seen in training and test.`,
    table(["Model", "Spearman", "MAE", "NDCG@10 per job", "AUC top quartile"], regRows(M.regression), 1)
    + `<h3 class="mt-6">Generalising to unseen jobs</h3><p class="note">Folds grouped by job instead: the model scores resumes for postings it has never seen.</p>`
    + table(["Model", "Spearman", "MAE", "NDCG@10 per job", "AUC top quartile"], regRows(M.regression_unseen_jobs), 3)
    + `<p class="note">The site uses the gradient-boosted model: its trees are exported to JSON and evaluated in the browser. MAE for the raw similarity baselines is not meaningful because they are on a different scale.</p>`);

  const clsRows = Object.entries(M.classification).filter(([k]) => !k.startsWith("transfer")).map(([k, v]) => [k, v.test_macro_f1, v.test_accuracy, v.test_auc_goodfit_vs_rest ?? "–", v.cv_macro_f1_jd_grouped ?? "–"]);
  const tr = M.classification["transfer: resume_data Ridge score -> fit labels"];
  h += card("Fit class (No / Potential / Good fit)", `${M.fit_train.toLocaleString()} training and ${M.fit_test.toLocaleString()} test pairs; test job descriptions never appear in training.`,
    table(["Model", "Test macro-F1", "Test accuracy", "AUC good fit", "CV macro-F1"], clsRows, 1)
    + `<p class="note">This dataset is hard: labels are noisy and many resumes are near-duplicates with different labels. The best model is clearly above the majority baseline but far from perfect. Applying the regression score to these labels without retraining gives Spearman ${f3(tr?.test_spearman)}, which is why the site reports both signals separately.</p>`);

  const catRows = Object.entries(Cat.in_domain).map(([k, v]) => [k, v.accuracy, v.macro_f1]);
  const cx = Cat.cross_dataset_livecareer;
  const pcls = Object.entries(Cat.per_class_tfidf_lr).sort((a, b) => a[1].f1 - b[1].f1);
  h += card("Resume category classifier", `Resume Atlas: ${Cat.n_atlas_raw.toLocaleString()} resumes, ${Cat.n_atlas_dedup.toLocaleString()} after removing exact and near duplicates (duplicates otherwise leak across splits and inflate accuracy).`,
    table(["Model", "Accuracy", "Macro-F1"], catRows, 1)
    + `<h3 class="mt-6">Cross-dataset check</h3><p class="note">Trained on Resume Atlas and tested on ${cx.n_test.toLocaleString()} LiveCareer resumes over ${cx.n_labels} shared categories (${cx.removed_livecareer_near_duplicates} near-duplicates removed). Accuracy drops, which is the honest estimate for resumes from a different source.</p>`
    + table(["Model", "Accuracy", "Macro-F1"], [["TF-IDF LR", cx.tfidf_lr.accuracy, cx.tfidf_lr.macro_f1], ["Embedding LR", cx.embedding_lr.accuracy, cx.embedding_lr.macro_f1], ["Ensemble", cx.ensemble.accuracy, cx.ensemble.macro_f1]], 1)
    + `<p class="note">Hardest categories: ${pcls.slice(0, 4).map(([k, v]) => `${esc(k)} (F1 ${v.f1})`).join(", ")}. Easiest: ${pcls.slice(-3).reverse().map(([k, v]) => `${esc(k)} (F1 ${v.f1})`).join(", ")}.</p>`);

  const labs = [...new Set(Object.values(N).flatMap(v => (v && typeof v === "object" ? Object.keys(v) : [])).filter(k => /^[A-Z_]+$/.test(k)))];
  const models = [["Rules + gazetteer", N.rule_gazetteer], ["spaCy trained on 160 resumes", N.spacy_trained_160_docs], ["Hybrid (rules for skills, spaCy for the rest)", N.hybrid_rules_plus_spacy]].filter(([, v]) => v);
  const sk = N.skill_extraction_resume_parser_test;
  h += card("Named entity recognition", `Dataturks resume annotations, ${N.dataturks_split.train} training and ${N.dataturks_split.test} held-out resumes. Scores are entity-level F1 on the held-out set (token-overlap match).`,
    table(["Entity", ...models.map(m => m[0])], [...labs.map(l => [l, ...models.map(([, v]) => v[l]?.f1 ?? "–")]), ["Macro-F1", ...models.map(([, v]) => v.macro_f1)]])
    + (sk ? `<p class="note">Skill extraction on ${sk.docs} test resumes: recall ${pc(sk.recall_of_mappable_gold)} of gold skills that exist in the taxonomy, precision ${pc(sk.precision_vs_gold_tech_tools)} (${esc(sk.note)}).</p>` : "")
    + `<p class="note">The browser runs the rules-and-gazetteer system, so it needs no model download. A spaCy model trained on just 160 resumes is better at organisations and titles but much worse at skills, which is why the hybrid keeps the taxonomy for skills. Dataturks labels Indeed profile links as “Email Address”, so contact links are scored under EMAIL.</p>`);

  const imp = (o, name) => o ? `<h3 class="mt-6">${name}</h3><p class="note">${o.n.toLocaleString()} rows, positive rate ${pc(o.positive_rate)}. Cross-validated AUC: gradient boosting ${f3(o.auc_hgb)}, logistic regression ${f3(o.auc_logreg)}.${o.excluded?.length ? ` Excluded as protected attributes: ${o.excluded.join(", ")}.` : ""}</p>`
    + table(["Feature", "AUC drop when shuffled"], o.importance.slice(0, 6).map(r => [r.feature, r.auc_drop])) : "";
  const corr = Object.entries(S.fit_signal_corr || {}).map(([k, v]) => [k.replace(/_/g, " "), v]);
  h += card("What screening data says", "Tabular screening datasets from the Kaggle uploads, plus resume-quality signals vs fit labels.",
    imp(S.ai_resume_screening, "AI resume screening (30k)") + `<p class="note">This dataset is synthetic: the near-perfect AUC reflects the rule it was generated with, not real recruiter behaviour.</p>`
    + imp(S.resume_200k, "Resume dataset 200k") + `<p class="note">An AUC near 0.5 means the hired label carries almost no learnable signal from these columns, so the site does not use it.</p>`
    + `<h3 class="mt-6">Resume signals vs fit labels</h3><p class="note">Spearman correlation between resume-level signals and the average fit label over ${S.fit_signal_corr_n?.toLocaleString()} resumes with several labelled pairs.</p>`
    + table(["Signal", "Spearman"], corr));

  h += card("Taxonomy", "", `<p>${R.taxonomy.n_skills.toLocaleString()} canonical skills with aliases and ${R.taxonomy.n_titles.toLocaleString()} job-title phrases, merged from a hand-curated seed, O*NET technology skills and the most frequent skills in the posting datasets.${R.links_checked ? ` ${R.links_checked} learning-resource links were checked automatically.` : ""}</p>`);
  $("#lab").innerHTML = h;
}

function renderAbout(R) {
  $("#ethics").innerHTML = `
  <h2>How it works</h2>
  <p>Everything runs in your browser. The resume and job description are parsed with a 1,300-skill taxonomy and rule-based entity recognition, compared with TF-IDF and, if enabled, MiniLM sentence embeddings, and scored by a gradient-boosted model trained on ${R.match.n_pairs.toLocaleString()} labelled resume–job pairs. Files are processed locally. Clear workspace discards the report. Saved exports remain on your device. The evidence index uses English language rules that can misread context or copied requirements.</p>
  <h2>Limits</h2>
  <ul>
    <li>The compatibility score imitates the labels it was trained on. Those labels come from public datasets, not from your target employer.</li>
    <li>Fit-class probabilities are only modestly better than chance on held-out jobs (macro-F1 about 0.45 vs 0.22 for a majority guess). The workspace omits these classifications.</li>
    <li>Salary and demand figures describe the postings in each dataset. The 2026 ATS snapshot is skewed towards tech companies and the US; the posting dates reflect when it was collected, not a trend.</li>
    <li>Skill extraction misses skills phrased unusually and can over-match short acronyms. Always read the highlighted text.</li>
  </ul>
  <h2>Responsible use</h2>
  <ul>
    <li>Use this to improve your own resume or to understand a posting, not to rank or reject other people. Automated screening tools can encode bias.</li>
    <li>There are no dedicated age or gender inputs. Free text and embeddings can still carry identity signals. Remove personal details before pasting if you prefer.</li>
    <li>Only add skills you genuinely have. Keyword stuffing tends to backfire in interviews.</li>
  </ul>`;
  $("#sources").innerHTML = `<h2>Data sources</h2>` + SOURCES.map(([t, d, u, l]) => `<a class="src" href="${u}" target="_blank" rel="noopener"><span class="t">${esc(t)}</span><span class="d">${esc(d)}</span><span class="l">${esc(l)}</span></a>`).join("");
}
