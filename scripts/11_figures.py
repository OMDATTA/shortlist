"""Static figures for the README (reports/figures/*.png)."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from _common import REPORTS, WEB_DATA, load_json

FIG = REPORTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
P, L, G, S, R, B = "#6a46d4", "#b7a4ee", "#c8963a", "#7d9a73", "#c27a8c", "#6b7891"
plt.rcParams.update({"figure.facecolor": "#fffdf9", "axes.facecolor": "#fffdf9", "axes.edgecolor": "#d9d1c4", "axes.labelcolor": "#2a2433",
                     "xtick.color": "#675f70", "ytick.color": "#675f70", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left"})
rep = load_json(WEB_DATA / "report.json"); mk = load_json(WEB_DATA / "market.json")

def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=150); plt.close(fig); print("saved", name)

# 1 regression
reg = rep["match"]["regression"]; names = list(reg)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, key, title in ((ax[0], "spearman", "Spearman correlation"), (ax[1], "ndcg10_per_job", "NDCG@10 per job")):
    v = [reg[n][key] for n in names]; c = [P if "HistGradient" in n else (L if "Ridge" in n else "#d9d1c4") for n in names]
    a.barh(names, v, color=c); a.invert_yaxis(); a.set_title(title)
    for i, x in enumerate(v): a.text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=8)
ax[1].set_yticks([]); save(fig, "match_regression.png")

# 2 fit classification
cl = {k: v for k, v in rep["match"]["classification"].items() if not k.startswith("transfer")}
fig, ax = plt.subplots(figsize=(8, 3.6)); n = list(cl); v = [cl[k]["test_macro_f1"] for k in n]
ax.barh(n, v, color=[P if x == max(v) else L for x in v]); ax.invert_yaxis(); ax.set_title("Fit class (3-way), test macro-F1")
for i, x in enumerate(v): ax.text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=8)
save(fig, "fit_classification.png")

# 3 category
cat = rep["category"]; ind = cat["in_domain"]; cx = cat["cross_dataset_livecareer"]
fig, ax = plt.subplots(figsize=(10, 4)); n = list(ind); v = [ind[k]["accuracy"] for k in n]
ax.barh(n, v, color=L); ax.invert_yaxis()
xc = cx["tfidf_lr"]["accuracy"]; ax.axvline(xc, color=R, ls="--", label=f"TF-IDF LR tested on LiveCareer resumes (different source): {xc:.2f}")
ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.12), frameon=False, fontsize=8)
for i, x in enumerate(v): ax.text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=8)
ax.set_title(f"Category accuracy, {cat['n_classes']} classes"); ax.set_xlim(0, 1); save(fig, "category.png")

# 4 NER
ner = rep["ner"]; models = [("Rules + gazetteer", "rule_gazetteer", L), ("spaCy (160 docs)", "spacy_trained_160_docs", G), ("Hybrid", "hybrid_rules_plus_spacy", P)]
labs = [k for k in ner["rule_gazetteer"] if k != "macro_f1"]
fig, ax = plt.subplots(figsize=(10, 3.8)); w = 0.27
for j, (lab, key, c) in enumerate(models):
    ax.bar([i + (j - 1) * w for i in range(len(labs))], [ner[key][l]["f1"] for l in labs], w, label=lab, color=c)
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_ylim(0, 1); ax.legend(frameon=False); ax.set_title("NER F1 on held-out Dataturks resumes")
save(fig, "ner.png")

# 5 salary by role
roles = sorted([r for r in mk["roles"] if r["salary_2026"] and r["salary_2026"]["n"] >= 30], key=lambda r: r["salary_2026"]["median"])
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh([r["name"] for r in roles], [r["salary_2026"]["median"] / 1000 for r in roles], color=P)
ax.set_xlabel("Median salary, $k (2026 ATS snapshot)"); ax.set_title("Median salary by role"); save(fig, "salary_by_role.png")

# 6 trend
t = mk["trend"]; fig, ax = plt.subplots(figsize=(9, 4))
for k, c in zip(["Python", "SQL", "AWS", "Azure", "Tableau", "Power BI", "Spark", "Snowflake"], [P, L, G, S, R, B, "#a0607a", "#4f7a8a"], strict=False):
    if k in t["series"]: ax.plot(t["months"], [x * 100 for x in t["series"][k]], label=k, color=c, lw=2)
ax.set_ylabel("% of data-job postings"); ax.legend(ncol=4, frameon=False, fontsize=8); ax.set_title("Skill demand in data jobs, 2023")
ax.set_xticks(range(0, len(t["months"]), 2)); save(fig, "skill_trend_2023.png")

# 7 LLM share
llm = sorted([r for r in mk["roles"] if r.get("llm_share") is not None and r["n"]["tech_2026"] >= 100], key=lambda r: r["llm_share"])
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh([r["name"] for r in llm], [r["llm_share"] * 100 for r in llm], color=L)
ax.set_xlabel("% of 2026 postings mentioning LLMs / generative AI"); ax.set_title("Where LLM skills show up"); save(fig, "llm_share.png")
