# Model Card — Shortlist Resume Analyzer & Job Matcher

## Intended use
Shortlist is a self-help tool for job seekers and students. It compares a resume with a job description, shows the skill gaps, and suggests what to learn next.

It is **not intended for automated screening, ranking or rejection of candidates.** Do not use the outputs as the sole basis for any employment decision.

## Models

| Component | Type | Inputs | Training data | Runs in |
|---|---|---|---|---|
| Match score | HistGradientBoostingRegressor (exported trees). There is also a variant without embeddings for offline mode. | Skill coverage, hard-skill coverage, Jaccard, TF-IDF cosine, MiniLM cosine, title overlap, experience gap/shortfall, education gap, JD skill count, resume length | 9,544 resume×job pairs, from the [Kaggle resume dataset](https://www.kaggle.com/datasets/saugataroyarghya/resume-dataset) | Browser |
| Fit class | Logistic regression with embedding interaction features | Same features + element-wise embedding interactions | 6,241 pairs, from [resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | Browser |
| Category | TF-IDF + logistic regression | Resume text | [Resume Atlas](https://huggingface.co/datasets/ahmedheakl/resume-atlas), deduplicated, 43 classes | Browser |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), q8 | Text (truncated) | Pretrained | Browser (optional) |
| NER | Rules + 1,301-skill gazetteer | Resume text | Taxonomy built from [O*NET 30.0](https://www.onetcenter.org/dl_files/database/db_30_0_text/) plus a curated seed | Browser |

## Evaluation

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
| Shipped model | 0.452 | 0.632 |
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
- **No demographic inputs:** age, gender, names and photos are never model inputs. Age was explicitly dropped from the screening analysis.
- **No data leaves the browser:** resume text stays on the device. No analytics or tracking scripts are included. Network requests are made only for static assets: fonts, Chart.js, PDF/DOCX parsers when you upload a file, and model weights from a CDN if you turn on semantic mode. None of these requests include your resume text.
- **Biased labels:** labels in the training sets come from human or synthetic scoring and may encode historical bias. The score reflects those labels, not ground-truth suitability.

## Known limitations
- **Language and region:** works with English resumes only. Market data is mostly US and in USD. The 2026 postings are an ATS snapshot of tech companies and are not representative of all employers.
- **Skill taxonomy:** skills missing from the taxonomy are not detected. Short generic aliases are restricted to reduce false positives, but some remain.
- **Synthetic screening data:** the screening datasets are synthetic, and the 200k set carries almost no signal (AUC 0.559).
- **Learning-path hours:** these are rough planning estimates, not guarantees.

## Maintenance
Rebuild everything with `bash run_pipeline.sh`. The JS↔Python parity test (`tests/parity.mjs`) must pass before deploying.
