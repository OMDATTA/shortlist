"""Resume-job match scoring (regression) + fit classification. Exports linear models for the browser."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, REPORTS, LABELS, load_fit, load_json, load_resume_job_pairs, matcher, save_json
from rm.match import FEATURES, FEATURES_NO_EMB, Tfidf, pair_features, prepare
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, ndcg_score, roc_auc_score
from rm.evaluation import folds, ranking, calibration, vocabulary
from sklearn.preprocessing import StandardScaler

t0 = time.time()
M, tax = matcher()
EMB = PROC / "emb"
pairs = load_resume_job_pairs()
tr, te = load_fit()

# Browser export only. Fold matrices replace the sole corpus-dependent column.
corpus = list(pairs.drop_duplicates("rid").resume_text) + list(pairs.drop_duplicates("jid").jd_text) + sorted(set(tr.resume_text)) + sorted(set(tr.job_description_text))
tfidf = Tfidf().fit(corpus, min_df=3, max_df=0.5, max_features=12000)
print("tfidf vocab", len(tfidf.vocab), f"{time.time()-t0:.0f}s", flush=True)


def build(res_texts, jd_texts, res_keys, jd_keys, res_emb=None, jd_emb=None):
    rc, jc, rows, details = {}, {}, [], []
    for rt, jt, rk, jk in zip(res_texts, jd_texts, res_keys, jd_keys, strict=False):
        if rk not in rc: rc[rk] = prepare(rt, M, tfidf, "resume")
        if jk not in jc: jc[jk] = prepare(jt, M, tfidf, "jd")
        ec = float(res_emb[rk] @ jd_emb[jk]) if res_emb is not None else None
        f, d = pair_features(rt, jt, M, tfidf, ec, rc[rk], jc[jk])
        rows.append(f); details.append(d)
    return pd.DataFrame(rows)[FEATURES], details


# ================= A) regression on resume_data (344 resumes x 28 jobs)
re_ = np.load(EMB / "pairs_resumes.npy"); je = np.load(EMB / "pairs_jds.npy")
X, det = build(pairs.resume_text, pairs.jd_text, pairs.rid, pairs.jid, re_, je)
y = pairs.score.values; g = pairs.rid.values
print("features A", X.shape, f"{time.time()-t0:.0f}s", flush=True)
print(X.describe().T[["mean", "std", "min", "max"]].round(3))

res = {}
resume_folds = list(folds(pairs,X,"jd_text","resume_text"))
def cv_reg(name, make, cols, splits=resume_folds):
    pred = np.zeros(len(y))
    for a, b, mat in splits:
        m = make(); m.fit(mat.iloc[a][cols], y[a]); pred[b] = m.predict(mat.iloc[b][cols])
    return pred
def metrics(pred):
    nd = []
    for _jid, grp in pairs.groupby("jid"):
        idx = grp.index.values
        nd.append(ndcg_score([y[idx]], [pred[idx]], k=10))
    hi = y >= np.quantile(y, 0.75)
    return {**ranking(pairs,y,pred), "spearman": round(float(spearmanr(pred, y).correlation), 4), "mae": round(float(mean_absolute_error(y, np.clip(pred, 0, 1))), 4) if pred.max() <= 1.5 else None,
            "ndcg10_per_job": round(float(np.mean(nd)), 4), "auc_top_quartile": round(float(roc_auc_score(hi, pred)), 4)}
for f in ["tfidf_cos", "emb_cos", "skill_cov", "hard_cov", "jaccard"]:
    res[f"baseline: {f}"] = metrics(np.array([next(mat.iloc[i][f] for _, b, mat in resume_folds if i in b) for i in range(len(y))]) if f=="tfidf_cos" else X[f].values)
from sklearn.pipeline import make_pipeline
res["Ridge (no embeddings)"] = metrics(cv_reg("r", lambda: make_pipeline(StandardScaler(), Ridge(1.0)), FEATURES_NO_EMB))
res["Ridge (all features)"] = metrics(cv_reg("r", lambda: make_pipeline(StandardScaler(), Ridge(1.0)), FEATURES))
res["HistGradientBoosting (all features)"] = metrics(cv_reg("h", lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0), FEATURES))
# unseen-job evaluation (GroupKFold by job)
job_folds = list(folds(pairs,X,"jd_text","jd_text"))
def cv_reg_job(make, cols):
    return cv_reg("job", make, cols, job_folds)
mk_h = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
res_job = {"baseline: emb_cos": metrics(X["emb_cos"].values), "Ridge (all features)": metrics(cv_reg_job(lambda: make_pipeline(StandardScaler(), Ridge(1.0)), FEATURES)),
           "HistGradientBoosting (all features)": metrics(cv_reg_job(mk_h, FEATURES)), "HistGradientBoosting (no embeddings)": metrics(cv_reg_job(mk_h, FEATURES_NO_EMB))}
res["HistGradientBoosting (no embeddings)"] = metrics(cv_reg("h", mk_h, FEATURES_NO_EMB))
print(json.dumps(res, indent=1), json.dumps(res_job, indent=1), flush=True)

both = metrics(cv_reg("both", mk_h, FEATURES, folds(pairs,X,"jd_text","resume_text",both=True)))

def export_hgb(cols):
    m = mk_h().fit(X[cols], y)
    trees = []
    for pr in m._predictors:
        nd = pr[0].nodes
        trees.append([[int(n["feature_idx"]), round(float(n["num_threshold"]), 6), int(n["left"]), int(n["right"]), int(n["is_leaf"]), round(float(n["value"]), 6), int(n["missing_go_to_left"])] for n in nd])
    chk = m.predict(X[cols].iloc[:50]).round(6).tolist()
    return {"features": cols, "baseline": float(np.ravel(m._baseline_prediction)[0]), "trees": trees, "check_X": X[cols].iloc[:50].round(6).values.tolist(), "check_y": chk}

def export_ridge(cols):
    sc = StandardScaler().fit(X[cols]); m = Ridge(1.0).fit(sc.transform(X[cols]), y)
    return {"features": cols, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(), "coef": m.coef_.round(6).tolist(), "intercept": round(float(m.intercept_), 6),
            "y_min": float(y.min()), "y_max": float(y.max()), "y_q": np.quantile(y, [0.1, 0.25, 0.5, 0.75, 0.9]).round(4).tolist()}
reg_export = {"with_emb": export_ridge(FEATURES), "no_emb": export_ridge(FEATURES_NO_EMB), "hgb_with_emb": export_hgb(FEATURES), "hgb_no_emb": export_hgb(FEATURES_NO_EMB)}
fi = dict(zip(FEATURES, reg_export["with_emb"]["coef"], strict=False))
print("ridge std coefs", {k: round(v, 4) for k, v in sorted(fi.items(), key=lambda x: -abs(x[1]))})

# ================= B) 3-class fit classification (cnamuangtoun)
idx = load_json(EMB / "fit_index.json")
fre, fje = np.load(EMB / "fit_resumes.npy"), np.load(EMB / "fit_jds.npy")
rmap = {h: i for i, h in enumerate(idx["resumes"])}; jmap = {h: i for i, h in enumerate(idx["jds"])}
md5 = lambda t: hashlib.md5(t.encode()).hexdigest()
def fit_feats(d):
    rk = [rmap[md5(t)] for t in d.resume_text]; jk = [jmap[md5(t)] for t in d.job_description_text]
    return build(d.resume_text, d.job_description_text, rk, jk, fre, fje)[0], np.array(jk)
browser_tfidf = tfidf
tfidf = vocabulary(tr, "job_description_text")
Xtr, gtr = fit_feats(tr); Xte, _ = fit_feats(te)
cls_folds = list(folds(tr, Xtr, "job_description_text", "job_description_text"))
print("features B", Xtr.shape, Xte.shape, f"{time.time()-t0:.0f}s", flush=True)
ytr, yte = tr.y.values, te.y.values
cls = {}
def eval_cls(name, make, cols):
    m = make().fit(Xtr[cols], ytr); p = m.predict_proba(Xte[cols]); pr = p.argmax(1)
    # grouped CV within train (JD-disjoint folds)
    oof = np.zeros((len(ytr), 3))
    for a, b, mat in cls_folds:
        oof[b] = make().fit(mat.iloc[a][cols], ytr[a]).predict_proba(mat.iloc[b][cols])
    cls[name] = {**calibration(yte,p), "test_macro_f1": round(f1_score(yte, pr, average="macro"), 4), "test_accuracy": round(accuracy_score(yte, pr), 4),
                 "test_auc_goodfit_vs_rest": round(roc_auc_score(yte == 2, p[:, 2]), 4), "test_spearman_expected": round(float(spearmanr(p @ [0, 0.5, 1], yte).correlation), 4),
                 "cv_macro_f1_jd_grouped": round(f1_score(ytr, oof.argmax(1), average="macro"), 4)}
    return m
cls["majority class"] = {"test_macro_f1": round(f1_score(yte, np.zeros_like(yte), average="macro"), 4), "test_accuracy": round(accuracy_score(yte, np.zeros_like(yte)), 4)}
mk_lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
eval_cls("LogReg (no embeddings)", mk_lr, FEATURES_NO_EMB)
lr = eval_cls("LogReg (all features)", mk_lr, FEATURES)
eval_cls("HistGradientBoosting (all features)", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=0), FEATURES)
# features + embedding interaction terms (r*j, |r-j|)
def inter(d):
    r = fre[[rmap[md5(t)] for t in d.resume_text]]; j = fje[[jmap[md5(t)] for t in d.job_description_text]]
    return np.hstack([r * j, np.abs(r - j)])
sc_f = StandardScaler().fit(Xtr[FEATURES])
Ztr = np.hstack([sc_f.transform(Xtr[FEATURES]), inter(tr)]); Zte = np.hstack([sc_f.transform(Xte[FEATURES]), inter(te)])
lri = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(Ztr, ytr); p = lri.predict_proba(Zte)
oof = np.zeros((len(ytr), 3))
interactions = inter(tr)
for a, b, mat in cls_folds:
    scaler = StandardScaler().fit(mat.iloc[a][FEATURES])
    z = np.hstack([scaler.transform(mat[FEATURES]), interactions])
    oof[b] = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(z[a], ytr[a]).predict_proba(z[b])
cls["LogReg (features + embedding interactions)"] = {**calibration(yte,p), "test_macro_f1": round(f1_score(yte, p.argmax(1), average="macro"), 4), "test_accuracy": round(accuracy_score(yte, p.argmax(1)), 4),
    "test_auc_goodfit_vs_rest": round(roc_auc_score(yte == 2, p[:, 2]), 4), "test_spearman_expected": round(float(spearmanr(p @ [0, 0.5, 1], yte).correlation), 4),
    "cv_macro_f1_jd_grouped": round(f1_score(ytr, oof.argmax(1), average="macro"), 4)}
# transfer: resume_data ridge applied to the fit test set
tfidf = browser_tfidf
Xte, _ = fit_feats(te)
rx = reg_export["with_emb"]; s = ((Xte[FEATURES].values - rx["mean"]) / rx["scale"]) @ rx["coef"] + rx["intercept"]
cls["transfer: resume_data Ridge score -> fit labels"] = {"test_spearman": round(float(spearmanr(s, yte).correlation), 4), "test_auc_goodfit_vs_rest": round(roc_auc_score(yte == 2, s), 4)}
print(json.dumps(cls, indent=1), flush=True)

# Refit browser classifier on the shared production feature representation.
Xtr, _ = fit_feats(tr)
sc_f = StandardScaler().fit(Xtr[FEATURES])
Ztr = np.hstack([sc_f.transform(Xtr[FEATURES]), interactions])
lri = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(Ztr,ytr)

def export_lr(cols):
    m = mk_lr().fit(Xtr[cols], ytr); sc, l = m[0], m[1]
    return {"features": cols, "labels": LABELS, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(), "coef": l.coef_.round(6).tolist(), "intercept": l.intercept_.round(6).tolist()}
cls_export = {"with_emb": export_lr(FEATURES), "no_emb": export_lr(FEATURES_NO_EMB),
              "interaction": {"features": FEATURES, "labels": LABELS, "mean": sc_f.mean_.round(6).tolist(), "scale": sc_f.scale_.round(6).tolist(), "coef": lri.coef_.round(5).tolist(), "intercept": lri.intercept_.round(6).tolist(), "emb_dim": int(fre.shape[1])}}

save_json({"regression": reg_export, "fit_classifier": cls_export}, PROC / "match_model.json")
save_json({"tfidf_vocab": sorted(tfidf.vocab, key=tfidf.vocab.get), "tfidf_idf": tfidf.idf.round(4).tolist()}, PROC / "tfidf.json", indent=None)
save_json({"regression_unseen_both": both, "regression": res, "regression_unseen_jobs": res_job, "classification": cls, "n_pairs": len(pairs), "n_resumes": int(pairs.rid.nunique()), "n_jobs": int(pairs.jid.nunique()),
           "fit_train": len(tr), "fit_test": len(te), "ridge_coefs": fi, "feature_means_A": X.mean().round(4).to_dict()}, REPORTS / "match_results.json")
X.assign(score=y, rid=g, jid=pairs.jid.values).to_parquet(PROC / "pair_features.parquet")
print("done", f"{time.time()-t0:.0f}s")
