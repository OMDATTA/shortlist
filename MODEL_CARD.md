# Model Card — Shortlist Resume Analyzer & Job Matcher

## Intended use
Shortlist is a self-help tool for job seekers and students. It compares a resume with a job description, shows the skill gaps, and suggests what to learn next.

It is **not intended for automated screening, ranking or rejection of candidates.** Do not use the outputs as the sole basis for any employment decision.

## What the candidate sees

The evidence index is a deterministic writing aid. Each required, listed or preferred requirement receives a weight of 2, 1 or 0.5. Action language scores 1, a bare mention 0.5 and beginner language 0.25. Missing, negated, planned and learning mentions earn zero. The index is 100 times earned credit divided by available credit. The table retains the source clause so the author can check it.

The separate similarity estimate appears when at least three skills match positively and at least one has action evidence. This display rule has no empirical calibration. Both results depend on the extracted text, including any errors. The sensitivity panel recomputes the trees with one feature at zero. The effects can interact and do not represent causal contributions.

## Models

| Component | Type | Inputs | Training data | Runs in |
|---|---|---|---|---|
| Match score | HistGradientBoostingRegressor (exported trees). There is also a variant without embeddings for offline mode. | Skill coverage, hard-skill coverage, Jaccard, TF-IDF cosine, MiniLM cosine, title overlap, experience gap/shortfall, education gap, JD skill count, resume length | 9,544 resume×job pairs, from the [Kaggle resume dataset](https://www.kaggle.com/datasets/saugataroyarghya/resume-dataset) | Browser |
| Fit class (historical experiment) | Logistic regression with embedding interaction features | Same features + element-wise embedding interactions | 6,241 pairs, from [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | Research only |
| Category | TF-IDF + logistic regression | Resume text | [Resume Atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas), deduplicated, 43 classes | Browser |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), q8 | Up to eight 128-word passages distributed across the input, subject to tokenizer limits | Pretrained | Browser (optional) |
| NER | Rules + 1,301-skill gazetteer | Resume text | Taxonomy built from [O*NET 30.0](https://www.onetcenter.org/dl_files/database/db_30_0_text/) plus a curated seed | Browser |

## Historical evaluation

The tables record the original model runs. The match vocabulary included evaluation text, which can influence held-out estimates. These figures do not establish accuracy for the current parser, evidence index or job comparison. NDCG@10 below measures candidate ranking within each posting.

The revised pipeline fits vocabulary and scaling separately within each fold. It adds a split that withholds both documents, job ranking per résumé, bootstrap intervals and classification calibration metrics. Fresh real-data measurements are pending. The optional retrieval experiments do not modify the site.

**Match score.** Evaluated with GroupKFold grouped by resume.

| Model | Spearman | NDCG@10 |
|---|---|---|
| HGB | 0.607 | 0.868 |
| Embedding cosine (baseline) | 0.341 | — |
| TF-IDF cosine (baseline) | 0.254 | — |

On unseen jobs, the HGB model scores NDCG@10 0.919.

**Fit class.** Evaluated on held-out JDs.

| Model | Macro-F1 | One-vs-rest AUC |
|---|---|---|
| Interaction model | 0.452 | 0.632 |
| Majority-class baseline | 0.218 | — |

**Category.**

| Test set | Accuracy | Macro-F1 | Top-3 accuracy |
|---|---|---|---|
| In-domain | 0.801 | 0.801 | 0.928 |
| LiveCareer (cross-dataset) | 0.673 | — | — |

The weakest classes are Management (F1 0.35), Designing (0.63) and BPO (0.64). These overlap heavily with neighbouring categories.

**NER.** Tested on the Dataturks set (60 test resumes).

| Model | Macro-F1 |
|---|---|
| Rules (shipped) | 0.466 |
| Trained spaCy | 0.510 |

Skill recall on mappable gold skills is 0.969 (1,342 documents).

## Fairness and privacy
- The model has no dedicated demographic fields. Names, education and other free-text details can carry identity signals into features and embeddings. A single name substitution test cannot establish fairness.
- **No data leaves the browser:** resume text stays on the device. No analytics or tracking scripts are included. All libraries, fonts and model weights are served from the site itself, so no third-party requests are made.
- **Biased labels:** labels in the training sets come from human or synthetic scoring and may encode historical bias. The score reflects those labels, not ground-truth suitability.

## Known limitations
- Clause rules can conflate separate statements. Action verbs cannot prove proficiency. Copied text can inflate evidence.
- Dates may be estimated incorrectly when sections run together. The years field overrides the estimate. Graduate mode changes advice and checklist criteria only.
- Scanned images need text extraction before upload. Long inputs are limited to 60,000 characters for analysis.
- Offline storage caches application assets. Downloaded reports and browser caches survive clearing the active workspace.
- **Language and region:** works with English resumes only. Market data is mostly US and in USD. The 2026 postings are an ATS snapshot of tech companies and are not representative of all employers.
- **Skill taxonomy:** skills missing from the taxonomy are not detected. Short generic aliases are restricted to reduce false positives, but some remain.
- **Synthetic screening data:** the screening datasets are synthetic, and the 200k set carries almost no signal (AUC 0.559).
- **Learning-path hours:** these are rough planning estimates, not guarantees.

## Maintenance
Rebuild the research artifacts with `bash run_pipeline.sh`. Rebuild the React report with `npm --prefix ui ci && npm --prefix ui run build`. The JS↔Python parity test (`tests/parity.mjs`) must pass before deploying.
