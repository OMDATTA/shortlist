"""What makes a strong resume? Tabular screening datasets + text benchmarks from real resumes."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import RAW, REPORTS, load_fit, load_livecareer, load_parsed, load_resume_job_pairs, matcher, save_json
from rm.text import quality_signals, years_experience
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

t0 = time.time(); out = {}
EDU = {"High School": 0, "Diploma": 1, "Bachelors": 2, "Bachelor": 2, "Masters": 3, "Master": 3, "PhD": 4}

def tabular(d, target, name, drop=()):
    X = d.drop(columns=[target, *drop]).copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].map(EDU).fillna(-1) if X[c].isin(list(EDU)).mean() > 0.5 else X[c].astype("category").cat.codes
        X[c] = X[c].astype(float)
    y = d[target].values
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    p_h = cross_val_predict(hgb, X, y, cv=cv, method="predict_proba")[:, 1]
    p_l = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, y, cv=cv, method="predict_proba")[:, 1]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    pi = permutation_importance(hgb.fit(Xa, ya), Xb, yb, scoring="roc_auc", n_repeats=5, random_state=0)
    imp = sorted(({"feature": c, "auc_drop": round(float(m), 4)} for c, m in zip(X.columns, pi.importances_mean, strict=False)), key=lambda r: -r["auc_drop"])
    eff = {}
    for c in X.columns:
        q = pd.qcut(X[c].rank(method="first"), 5, labels=False) if X[c].nunique() > 6 else X[c]
        g = pd.DataFrame({"b": q, "x": X[c], "y": y}).groupby("b").agg(x_min=("x", "min"), x_max=("x", "max"), rate=("y", "mean"), n=("y", "size"))
        eff[c] = [{"lo": round(float(r.x_min), 2), "hi": round(float(r.x_max), 2), "rate": round(float(r.rate), 4), "n": int(r.n)} for r in g.itertuples()]
    r = {"n": len(d), "positive_rate": round(float(y.mean()), 4), "auc_hgb": round(roc_auc_score(y, p_h), 4), "auc_logreg": round(roc_auc_score(y, p_l), 4),
         "importance": imp, "effects": eff, "excluded": list(drop),
         "corr_with_target": {c: round(float(np.corrcoef(X[c], y)[0, 1]), 4) for c in X.columns}}
    print(name, r["n"], "AUC", r["auc_hgb"], r["auc_logreg"], imp[:4], f"{time.time()-t0:.0f}s", flush=True)
    return r

a = pd.read_csv(RAW / "ai_resume_screening.csv"); a["shortlisted"] = (a.shortlisted == "Yes").astype(int)
out["ai_resume_screening"] = tabular(a, "shortlisted", "screening30k")
b = pd.read_csv(RAW / "resume_dataset_200k_enhanced.csv")
out["resume_200k"] = tabular(b.drop(columns=["candidate_id"]), "hired", "200k", drop=("age",))

# ---- text benchmarks from real resumes
M, _ = matcher()
def sig_frame(texts):
    rows = []
    for t in texts:
        q = quality_signals(t); s = q.pop("sections")
        q.update({f"sec_{k}": v for k, v in s.items()}); q["n_skills"] = len(M.skill_counts(t)); rows.append(q)
    return pd.DataFrame(rows)
lc = load_livecareer(); S_lc = sig_frame(lc.Text)
parsed = load_parsed("train"); S_pa = sig_frame([r["resume_text"] for r in parsed[:4000]])
tr, te = load_fit(); fr = pd.concat([tr, te])
ures = fr.groupby("resume_text").y.agg(["mean", "size"]).reset_index()
S_fit = sig_frame(ures.resume_text)
print("signals", len(S_lc), len(S_pa), len(S_fit), f"{time.time()-t0:.0f}s", flush=True)

def bench(S):
    cols = ["words", "n_sections", "quantified", "action_verbs", "first_person", "n_skills"]
    r = {c: {"p25": float(S[c].quantile(.25)), "p50": float(S[c].median()), "p75": float(S[c].quantile(.75))} for c in cols}
    r["share"] = {c: round(float(S[c].mean()), 4) for c in S.columns if c.startswith("sec_") or c.startswith("has_")}
    return r
out["benchmarks"] = {"livecareer": bench(S_lc), "resume_parser": bench(S_pa), "fit_resumes": bench(S_fit), "n": {"livecareer": len(S_lc), "resume_parser": len(S_pa), "fit_resumes": len(S_fit)}}

# signals vs average fit label of a resume (resumes paired with several JDs)
mult = ures["size"] >= 2
out["fit_signal_corr"] = {c: round(float(spearmanr(S_fit.loc[mult, c].astype(float), ures.loc[mult, "mean"]).correlation), 4) for c in ["words", "n_sections", "quantified", "action_verbs", "n_skills", "first_person"]}
out["fit_signal_corr_n"] = int(mult.sum())
# fit outcome by word-count band
S_fit["avg_fit"] = ures["mean"].values
band = pd.cut(S_fit.words, [0, 300, 450, 600, 800, 1100, 10000])
out["fit_by_length"] = [{"band": str(k), "avg_fit": round(float(g.avg_fit.mean()), 4), "n": int(len(g))} for k, g in S_fit.groupby(band, observed=True)]

# resume_data: structured attributes vs matched_score (averaged per resume)
p = load_resume_job_pairs()
pr = p.groupby("rid").agg(score=("score", "mean"), n_skills=("n_skills", "first"), n_positions=("n_positions", "first"), certs=("n_certs", "first"),
                          objective=("has_objective", "first"), extra=("has_extracurricular", "first"), langs=("has_languages", "first"), text=("resume_text", "first"))
pr["years"] = pr.text.map(years_experience)
out["resume_data_corr"] = {c: round(float(spearmanr(pr[c].astype(float), pr.score).correlation), 4) for c in ["n_skills", "n_positions", "certs", "objective", "extra", "langs", "years"]}
out["resume_data_n"] = len(pr)
# category-level length benchmarks (LiveCareer)
lc["words"] = S_lc.words.values; lc["quant"] = S_lc.quantified.values
out["livecareer_by_category"] = lc.groupby("Category").agg(words=("words", "median"), quantified=("quant", "median"), n=("words", "size")).reset_index().to_dict("records")
save_json(out, REPORTS / "screening_insights.json")
print("done", f"{time.time()-t0:.0f}s")
