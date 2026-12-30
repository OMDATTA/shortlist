# Shortlist

A browser-based résumé and job description reviewer. Select a requirement to see which sentence supports it, compare two drafts against the same posting, or check which of several jobs your résumé covers best.

![Shortlist workspace with a fictional analyst résumé and a data scientist posting](docs/workspace.jpg)

## Try it locally

```bash
node tests/serve.mjs 8000
```

Open [localhost:8000](http://localhost:8000), choose **Try a sample**, then **Analyze match**. The fictional applicant built SQL pipelines and Tableau dashboards. Look at the Python and machine learning rows to see the difference between demonstrated work and a gap. Turn off semantic matching to skip the initial model download.

Drag a résumé into the left editor or choose **Upload file**. Drag the divider to change the split, or focus it and use the arrow keys. Double-click the divider or press Enter to restore equal widths. Press Ctrl+Enter or ⌘+Enter in either editor to run the analysis.

## Reading the report

The headline **evidence index** comes from visible English-language rules. Required, listed and preferred skills receive weights of 2, 1 and 0.5. Demonstrated, mentioned and beginner evidence earns full, half and quarter credit respectively. Negated, planned, learning and missing skills earn zero. The index is the percentage of available weighted credit. It measures writing, not ability. A skills list alone cannot earn full credit.

The secondary **model similarity** estimates a historical label. It appears only after three positive matches including a demonstrated skill. This display threshold is a heuristic. The sensitivity panel sets one feature to zero at a time and reruns the actual trees. Effects interact, so adding them together will not recover the score.

![Evidence review showing the underlying résumé lines](docs/evidence.jpg)

- **Compare** checks a second draft or ranks up to ten postings by evidence index. Separate pasted jobs with a line containing `---`.
- **Résumé review** distinguishes graduate and professional checklists. Correct the years estimate before analysis. Education and internships are excluded where the parser identifies them.
- **Roadmap and interview** turn gaps into exercises, 30/60/90-day milestones and practice questions. Progress belongs to the current report.
- **Export** provides JSON, CSV and a printable summary. Source excerpts are omitted by default. Inspect exports before sharing.
- **Privacy** keeps the documents in the tab. Clear workspace removes the active analysis. Optional offline storage caches public application assets only. Downloads, browser caches and previously saved files are separate. Follow external learning links only if you want to visit those providers.

A regression case drove this design. Adding “I have never used Python, SQL, Tableau or Excel” previously counted as four positive matches. The test now requires four negated mentions and zero matches. Mixed clauses, copied text, unusual layouts, scanned PDFs and unfamiliar acronyms can still confuse the parser. Inspect the evidence before acting on it.

## Features

| Area | What it does |
|---|---|
| **Match scoring (ML)** | A gradient-boosted regressor scores each resume–job pair from 0 to 100, using 11 interpretable features. It was trained on 9,544 labelled pairs and is exported to JSON so the browser can run the trees directly. |
| **Research only · fit classification** | A 3-class model (No fit / Potential fit / Good fit) trained on 6,241 labelled resume–JD pairs. |
| **Category classification (NLP)** | TF-IDF plus logistic regression across 43 resume categories. |
| **Semantic similarity (NLP)** | all-MiniLM-L6-v2 sentence embeddings, run in the browser with Transformers.js and quantised to 8-bit. This step is optional; without it the app falls back to TF-IDF only. |
| **TF-IDF similarity (NLP)** | Cosine similarity between the resume and the JD, computed with a vocabulary and IDF learned from the training corpus. |
| **Named entity recognition (NLP)** | A rule and gazetteer tagger for skills, degrees, institutions, job titles, dates, years of experience, emails and phone numbers, shown as inline highlights you can toggle. |
| **Skill gap and learning paths** | Missing skills are ranked by JD emphasis, market demand and salary premium. Each comes with an ordered learning path that respects prerequisites, gives hour estimates and links to free official resources (165 links, all checked). |
| **Role matching** | Ranks your resume against 30 role profiles built from market data, using 60% skill coverage and 40% semantic similarity. |
| **Market insights (Data science)** | Top skills by role, salary bands by role and seniority, 2023 monthly skill trends, salary premiums for each skill, and 2023 vs 2026 changes in skill share. |
| **Model lab** | Historical performance, baselines and dataset limitations. |
| **Uploads** | Reads PDF (pdf.js), DOCX (mammoth), Markdown and TXT files locally in the browser. |

---

## Historical results

These are the original experiments in `reports/*.json`. Their TF-IDF vocabulary included held-out text. Treat the figures as historical baselines. They do not validate the current extraction rules or evidence index.

The revised pipeline fits TF-IDF within each fold, including the classifier split, and uses fold-local standardisation. It evaluates unseen résumés, unseen postings and both unseen. Candidate-side metrics include NDCG@5 with a résumé bootstrap interval, Recall@5 and MRR using the top quartile within a résumé as relevant. NDCG@10 below ranks applicants within a posting. The classification experiment also reports multiclass Brier score and calibration error. New real-data results are pending a rebuild.

### Resume–job match score (regression)

The model was trained on 9,544 pairs (344 resumes × 28 jobs) from the Kaggle resume dataset. Cross-validation uses GroupKFold grouped by resume.

| Model | Spearman | NDCG@10 |
|---|---|---|
| **HGB, all features (shipped)** | **0.607** | 0.868 |
| HGB, no embeddings (offline fallback) | 0.570 | 0.844 |
| Ridge, all features | 0.411 | 0.893 |
| Embedding cosine only | 0.341 | 0.862 |
| TF-IDF cosine only | 0.254 | 0.743 |

The original job-grouped evaluation reported NDCG@10 0.919 and Spearman 0.418.

![Match regression](reports/figures/match_regression.png)

### Fit classification (3-class)

The split is 6,241 train and 1,759 test pairs. No test JD appears in training.

| Model | Macro-F1 |
|---|---|
| Majority class | 0.218 |
| Logistic regression | 0.415 |
| HGB | 0.426 |
| **LogReg + embedding interactions (shipped)** | **0.452** (one-vs-rest AUC 0.632) |

![Fit classification](reports/figures/fit_classification.png)

### Resume category (43 classes)

The model was trained on [Resume Atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas), after removing duplicates.

| Model | Accuracy | Macro-F1 | Top-3 |
|---|---|---|---|
| **TF-IDF + LogReg (shipped)** | 0.801 | 0.801 | 0.928 |
| TF-IDF + LinearSVC | 0.810 | 0.803 | — |
| MiniLM + LogReg | 0.731 | 0.726 | 0.878 |
| TF-IDF + ComplementNB | 0.683 | 0.665 | 0.853 |

As a cross-dataset check, the model was also tested on LiveCareer resumes (20 overlapping labels, 1,642 test resumes). It scores 0.673 accuracy there.

![Category](reports/figures/category.png)

### Named entity recognition

Tested on the Dataturks annotated resumes (160 train, 60 test).

| Model | Macro-F1 |
|---|---|
| **Rules + gazetteer (shipped, runs in browser)** | 0.466 |
| spaCy NER trained on 160 resumes | 0.510 |
| Hybrid | 0.521 |

Skill extraction was also tested on 1,342 resume-parser documents. It found 96.9% of the gold skills that exist in the taxonomy (recall). Precision was 0.344, but this is a lower bound because the gold labels are incomplete.

![NER](reports/figures/ner.png)

### Market findings

- **Data Analyst postings** now mention SQL, Python and Snowflake more often, comparing 2023 with 2026:

  | Skill | 2023 | 2026 |
  |---|---|---|
  | SQL | 47% | 66% |
  | Python | 29% | 46% |
  | Snowflake | 3% | 11% |

- **Screening datasets:** in the synthetic 30k set, years of experience drives the outcome (AUC 0.968). The 200k set has almost no learnable signal (AUC 0.559), so it is reported but not used for scoring. Age is excluded from every model.

![Salary by role](reports/figures/salary_by_role.png)
![Skill trend](reports/figures/skill_trend_2023.png)
![LLM share](reports/figures/llm_share.png)

---

## Architecture

```
data/raw ──► scripts/00–08 (Python: pandas, scikit-learn, sentence-transformers, spaCy)
              │  taxonomy (O*NET + curated seed, 1,301 skills)
              │  market analysis, embeddings, models, NER evaluation
              ▼
        web/assets/data/*.json  (trees, coefficients, vocab, role profiles, market stats)
              ▼
        web/  (HTML, CSS, JS and a compiled React report) ──► browser: nlp.js · match.js · app.js · market.js · lab.js
```

- **Parity:** `src/rm/*.py` and `web/assets/js/{nlp,match}.js` implement the same feature logic. `tests/parity.mjs` checks the JS output against Python fixtures (758/758 checks pass).
- **Browser models:**
  - HGB trees run as JSON in plain JavaScript.
  - MiniLM runs through [Transformers.js](https://huggingface.co/docs/transformers.js). The model weights (`web/models/`, 23 MB) and the ONNX runtime (`web/vendor/ort/`) are served from the same site, and they are fetched only when you turn on semantic mode.
  - **No third-party requests:** Chart.js, pdf.js, mammoth, Transformers.js and the fonts are all self-hosted in `web/vendor/`. The site works on any static host, with optional offline caching on localhost or HTTPS.

### Repository layout

```
ui/             React and TypeScript report source, built with esbuild
web/            static site (Vercel output directory)
  assets/       app code, styles, exported models and market data (JSON)
  vendor/       self-hosted libraries and fonts
  models/       MiniLM ONNX weights for in-browser embeddings
scripts/        00_download … 11_figures — the full pipeline
src/rm/         shared Python: text normalisation, taxonomy seed, match features, roles, learning paths
tests/          parity test, site-file check, browser smoke test, tiny static server
.github/        CI: ruff, ESLint, parity, file check, Playwright smoke test
reports/        metrics JSON + figures
vercel.json     static config, cache + security headers
```

---

## Quick start

### Deploy to Vercel

**Option 1: Vercel website**

1. Push this repo to GitHub.
2. On [vercel.com/new](https://vercel.com/new), import the repo.
3. Set **Framework Preset** to `Other`. Leave the build command empty.
4. Set **Output Directory** to `web`. `vercel.json` already sets this.
5. Click Deploy.

**Option 2: command line**

```bash
npm i -g vercel
vercel --prod
```

### Run locally

```bash
node tests/serve.mjs 8000        # or: cd web && python3 -m http.server 8000
# open http://localhost:8000
```

### Develop the report

The compiled report is committed so deployment stays static. After editing `ui/report.tsx` or `ui/Workspace.tsx`, rebuild it and commit the generated bundle with the source. CI verifies the two agree.

```bash
npm --prefix ui ci
npm --prefix ui run build
```

### Run the checks

```bash
node tests/check_site.mjs        # every file the site references exists
node tests/parity.mjs            # JavaScript features match Python (758 checks)
node tests/evidence.mjs
pip install pandas scikit-learn python-docx reportlab
PYTHONPATH=src python tests/evaluation.py
python tests/documents.py
npm i --no-save playwright && npx playwright install chromium
node tests/smoke.mjs             # loads every view, runs the analysis, fails on any console error
pip install ruff && ruff check scripts src
npx eslint@9 .
```

The same checks run on GitHub Actions for every push.

### Rebuild data and models

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# Place the three Kaggle CSVs in data/raw/ (see Data sources), then:
bash run_pipeline.sh   # 00_download → 11_figures, then the Node parity test
```

---

## Optional retrieval experiments

Run after preparing the research data. These commands write `reports/retrieval.json` separately and do not change the deployed models. BM25 uses the job catalogue, LambdaRank uses résumé-disjoint folds, and the optional pretrained encoders use their default truncation limits. The last command downloads model checkpoints and can be slow on CPU.

```bash
pip install rank-bm25 lightgbm
python scripts/12_retrieval.py --ranker
python scripts/12_retrieval.py --ranker --dense BAAI/bge-small-en-v1.5 --cross cross-encoder/ms-marco-MiniLM-L-6-v2
```

## Data sources

| Dataset | Used for | Licence |
|---|---|---|
| [Kaggle — Resume dataset (resume_data.csv)](https://www.kaggle.com/datasets/saugataroyarghya/resume-dataset) | Match-score regression (resume × job pairs with scores) | See Kaggle page |
| [Kaggle — AI-driven resume screening](https://www.kaggle.com/datasets/sonalshinde123/ai-driven-resume-screening-dataset) | Screening insights (synthetic) | See Kaggle page |
| [Kaggle — Resume screening 200k candidates](https://www.kaggle.com/datasets/rhythmghai/resume-screening-dataset-200k-candidates) | Screening insights (synthetic) | See Kaggle page |
| [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | 3-class fit model | Not stated |
| [Resume Atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas) | 43-class category classifier | MIT |
| [opensporks/resumes (LiveCareer)](https://huggingface.co/datasets/opensporks/resumes) | Cross-dataset category test | CC0 |
| [resume-parser-dataset](https://huggingface.co/datasets/md-zain/resume-parser-dataset) | Skill-extraction evaluation | Not stated |
| [Dataturks resume NER](https://github.com/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy) | NER evaluation | See repo |
| [data_jobs (Luke Barousse)](https://huggingface.co/datasets/lukebarousse/data_jobs) | 785,741 data jobs from 2023: skills, salaries, trends | Apache-2.0 |
| [Tech job postings + salary](https://huggingface.co/datasets/zalizedata/tech-job-postings-salary-dataset) | 394,300 postings from 2026 | CC BY-NC 4.0 |
| [LinkedIn job postings](https://huggingface.co/datasets/xanderios/linkedin-job-postings) | 33,246 postings from 2023 | MIT |
| [O*NET 30.0](https://www.onetcenter.org/dl_files/database/db_30_0_text/) | Skill and technology taxonomy | CC BY 4.0 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Sentence embeddings | Apache-2.0 |

**Bundled libraries** (in `web/vendor/`, each with its licence file): [Chart.js 4.4.4](https://www.chartjs.org/) (MIT), [pdf.js 4.10.38](https://mozilla.github.io/pdf.js/) (Apache-2.0), [mammoth 1.13.0](https://github.com/mwilliamson/mammoth.js) (BSD-2), [Transformers.js 3.8.1](https://huggingface.co/docs/transformers.js) and ONNX Runtime Web (Apache-2.0 / MIT), and the Gambetta and General Sans fonts from [Fontshare](https://www.fontshare.com/) (ITF Free Font License).

Raw data is not committed to the repo. Run `scripts/00_download.py` to fetch the public sources; the Kaggle files must be added by hand. Because the 2026 tech postings dataset is CC BY-NC, this project is non-commercial.

---

## Limits and honest notes

- **What the score means:** it predicts how a labelled scoring process would rate a pair. It is not a hiring decision. Use it to find gaps, not to rank people.
- **Fit classification:** macro-F1 is 0.45. This beats the baselines but is modest, because the labels are noisy and unseen JDs are hard.
- **Taxonomy coverage:** skill extraction depends on the taxonomy. Niche or brand-new tools may be missed, and broad words can occasionally be over-matched.
- **Market data:** it is skewed toward US tech and data roles. Salaries are in USD and the figures are descriptive. Premiums show correlation, not causation.
- **Synthetic data:** the screening datasets are synthetic. Their findings are shown for exploration only.
- **Bias:** there are no dedicated demographic fields. Free text can contain identifying signals. A name substitution regression test does not establish fairness.

See [MODEL_CARD.md](MODEL_CARD.md) for details.

## License

Copyright 2026 Kunal Datta. The project code is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Third-party libraries, fonts, models and datasets retain their own terms, including the non-commercial restriction on the 2026 ATS data.
