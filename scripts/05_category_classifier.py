"""Resume category classification: Resume Atlas (43 classes), cross-dataset test on LiveCareer."""
import json, sys, time, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, REPORTS, load_atlas, load_livecareer, save_json
from rm.text import STOPWORDS, tfidf_tokens
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

t0 = time.time()
a = load_atlas(); lc = load_livecareer()
EMB = PROC / "emb"
ea, el = np.load(EMB / "atlas.npy"), np.load(EMB / "livecareer.npy")

# ---- near-duplicate check: LiveCareer resumes that also appear (preprocessed) inside Resume Atlas
def shingles(text, k=6):
    t = [w for w in tfidf_tokens(text) if w not in STOPWORDS]
    return {zlib.crc32(" ".join(t[i:i + k]).encode()) for i in range(0, max(1, len(t) - k + 1))}
inv = defaultdict(list)
ash = [shingles(t) for t in a.Text]
for i, s in enumerate(ash):
    for h in s: inv[h].append(i)
dup_lc, dup_atlas = set(), set()
for j, t in enumerate(lc.Text):
    s = shingles(t); cnt = defaultdict(int)
    for h in s:
        lst = inv.get(h)
        if lst and len(lst) < 50:
            for i in lst: cnt[i] += 1
    for i, c in cnt.items():
        if c / max(1, min(len(s), len(ash[i]))) > 0.3:
            dup_lc.add(j); dup_atlas.add(i)
print(f"near-duplicates: {len(dup_lc)} LiveCareer resumes match {len(dup_atlas)} Atlas resumes", f"{time.time()-t0:.0f}s", flush=True)

y = a.Category.values; labels = sorted(set(y))
idx = np.arange(len(a))
itr, ite = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
vec = TfidfVectorizer(analyzer=tfidf_tokens, sublinear_tf=True, min_df=3, max_df=0.5, max_features=30000)
Xtr = vec.fit_transform(a.Text.values[itr]); Xte = vec.transform(a.Text.values[ite])
res = {}
def ev(name, m, Xa, Xb, proba=True):
    m.fit(Xa, y[itr]); p = m.predict(Xb)
    r = {"accuracy": round(accuracy_score(y[ite], p), 4), "macro_f1": round(f1_score(y[ite], p, average="macro"), 4)}
    if proba and hasattr(m, "predict_proba"):
        r["top3_accuracy"] = round(top_k_accuracy_score(y[ite], m.predict_proba(Xb), k=3, labels=m.classes_), 4)
    res[name] = r; print(name, r, f"{time.time()-t0:.0f}s", flush=True); return m
ev("TF-IDF + ComplementNB", ComplementNB(alpha=0.3), Xtr, Xte)
ev("TF-IDF + LinearSVC", LinearSVC(C=0.5), Xtr, Xte, proba=False)
lr = ev("TF-IDF + LogisticRegression", LogisticRegression(C=10, max_iter=3000), Xtr, Xte)
lre = ev("MiniLM embeddings + LogisticRegression", LogisticRegression(C=10, max_iter=3000), ea[itr], ea[ite])
pt = 0.5 * lr.predict_proba(Xte) + 0.5 * lre.predict_proba(ea[ite]); pe = lr.classes_[pt.argmax(1)]
res["Ensemble (TF-IDF LR + embedding LR)"] = {"accuracy": round(accuracy_score(y[ite], pe), 4), "macro_f1": round(f1_score(y[ite], pe, average="macro"), 4),
                                               "top3_accuracy": round(top_k_accuracy_score(y[ite], pt, k=3, labels=lr.classes_), 4)}
print(res["Ensemble (TF-IDF LR + embedding LR)"])

# effect of pruning the TF-IDF LR to its 20% largest weights (what the browser ships)
Wp = lr.coef_.copy(); Wp[np.abs(Wp) < np.quantile(np.abs(Wp), 0.80)] = 0
pp_ = lr.classes_[(Xte @ Wp.T + lr.intercept_).argmax(1)]
res["TF-IDF + LogisticRegression (pruned to top 20% weights)"] = {"accuracy": round(accuracy_score(y[ite], pp_), 4), "macro_f1": round(f1_score(y[ite], pp_, average="macro"), 4)}
print(res["TF-IDF + LogisticRegression (pruned to top 20% weights)"])
# per-class report for the TF-IDF LR
from sklearn.metrics import classification_report
rep = classification_report(y[ite], lr.predict(Xte), output_dict=True, zero_division=0)
per_class = {k: {"f1": round(v["f1-score"], 3), "n": int(v["support"])} for k, v in rep.items() if k in labels}

# ---- cross-dataset: train on Atlas minus near-duplicates, test on LiveCareer (shared labels)
MAP = {"Accountant": "ACCOUNTANT", "Advocate": "ADVOCATE", "Agriculture": "AGRICULTURE", "Apparel": "APPAREL", "Arts": "ARTS", "Automobile": "AUTOMOBILE",
       "Aviation": "AVIATION", "Banking": "BANKING", "BPO": "BPO", "Building and Construction": "CONSTRUCTION", "Consultant": "CONSULTANT", "Designing": "DESIGNER",
       "Digital Media": "DIGITAL-MEDIA", "Finance": "FINANCE", "Health and Fitness": "FITNESS", "Human Resources": "HR", "Information Technology": "INFORMATION-TECHNOLOGY",
       "Public Relations": "PUBLIC-RELATIONS", "Sales": "SALES", "Education": "TEACHER"}
inv_map = {v: k for k, v in MAP.items()}
keep_a = np.array([i not in dup_atlas and y[i] in MAP for i in range(len(a))])
keep_l = np.array([j not in dup_lc and c in inv_map for j, c in enumerate(lc.Category)])
yl = lc.Category.map(inv_map).values
v2 = TfidfVectorizer(analyzer=tfidf_tokens, sublinear_tf=True, min_df=3, max_df=0.5, max_features=30000)
Xa2 = v2.fit_transform(a.Text.values[keep_a]); Xl2 = v2.transform(lc.Text.values[keep_l])
m2 = LogisticRegression(C=10, max_iter=3000).fit(Xa2, y[keep_a]); p2 = m2.predict(Xl2)
m3 = LogisticRegression(C=10, max_iter=3000).fit(ea[keep_a], y[keep_a]); p3 = m3.predict(el[keep_l])
pp = 0.5 * m2.predict_proba(Xl2) + 0.5 * m3.predict_proba(el[keep_l]); p4 = m2.classes_[pp.argmax(1)]
cross = {"n_train": int(keep_a.sum()), "n_test": int(keep_l.sum()), "n_labels": len(MAP), "removed_livecareer_near_duplicates": len(dup_lc),
         "tfidf_lr": {"accuracy": round(accuracy_score(yl[keep_l], p2), 4), "macro_f1": round(f1_score(yl[keep_l], p2, average="macro"), 4)},
         "embedding_lr": {"accuracy": round(accuracy_score(yl[keep_l], p3), 4), "macro_f1": round(f1_score(yl[keep_l], p3, average="macro"), 4)},
         "ensemble": {"accuracy": round(accuracy_score(yl[keep_l], p4), 4), "macro_f1": round(f1_score(yl[keep_l], p4, average="macro"), 4)}}
print("cross", cross, flush=True)

# ---- export: refit on all Atlas data with a compact vocabulary
v3 = TfidfVectorizer(analyzer=tfidf_tokens, sublinear_tf=True, min_df=5, max_df=0.5, max_features=8000)
X3 = v3.fit_transform(a.Text.values)
m = LogisticRegression(C=10, max_iter=3000).fit(X3, y)
me = LogisticRegression(C=10, max_iter=3000).fit(ea, y)
vocab = v3.get_feature_names_out().tolist()
W = m.coef_; thr = np.quantile(np.abs(W), 0.80)
sparse = {}
for j in range(W.shape[1]):
    nz = [[int(c), round(float(W[c, j]), 3)] for c in np.where(np.abs(W[:, j]) >= thr)[0]]
    if nz: sparse[vocab[j]] = nz
top_terms = {cl: [vocab[j] for j in np.argsort(-W[ci])[:12]] for ci, cl in enumerate(m.classes_)}
export = {"labels": m.classes_.tolist(), "idf": {w: round(float(v3.idf_[i]), 4) for i, w in enumerate(vocab)}, "weights": sparse,
          "intercept": m.intercept_.round(4).tolist(), "emb_coef": me.coef_.round(4).tolist(), "emb_intercept": me.intercept_.round(4).tolist(), "top_terms": top_terms}
# sanity: pruned model accuracy on held-out split (approximate, model saw it in refit)
save_json(export, PROC / "category_model.json", indent=None)
save_json({"in_domain": res, "per_class_tfidf_lr": per_class, "cross_dataset_livecareer": cross, "n_atlas_raw": int(a.attrs.get("n_raw", 0)), "n_atlas_dedup": len(a),
           "n_classes": len(labels), "class_counts": a.Category.value_counts().to_dict()}, REPORTS / "category_results.json")
print("done", len(sparse), "terms", f"{time.time()-t0:.0f}s")
