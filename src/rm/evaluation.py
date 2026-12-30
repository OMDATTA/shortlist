"""Document-disjoint evaluation. Only cosine depends on the text corpus."""
from functools import lru_cache
import numpy as np
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupKFold
from .match import Tfidf


def vocabulary(frame, col):
    docs = sorted(set(frame.resume_text) | set(frame[col]))
    return Tfidf().fit(docs, min_df=3, max_df=0.5, max_features=12000)


def local_features(frame, features, col, train):
    model = vocabulary(frame.iloc[train], col)
    vec = lru_cache(maxsize=None)(model.vec)
    result = features.copy()
    result["tfidf_cos"] = [model.cos(vec(r), vec(j)) for r, j in zip(frame.resume_text, frame[col], strict=True)]
    return result


def folds(frame, features, col, key, both=False):
    for a, b in GroupKFold(5).split(frame, groups=frame[key]):
        if both:
            # Each pair is predicted once. Every test row has two unseen documents.
            for c, d in GroupKFold(5).split(frame, groups=frame[col]):
                train, test = np.intersect1d(a, c), np.intersect1d(b, d)
                if len(test):
                    yield train, test, local_features(frame, features, col, train)
        else:
            yield a, b, local_features(frame, features, col, a)


def ranking(frame, target, pred):
    # Relative relevance = top quartile within this person's candidate jobs.
    results = []
    for idx in frame.groupby("rid").indices.values():
        if len(idx) < 2 or np.ptp(target[idx]) == 0:
            continue
        truth, scores = target[idx], pred[idx]
        rel = truth >= np.quantile(truth, .75)
        order = np.argsort(-scores, kind="stable")
        results.append([ndcg_score([truth], [scores], k=5), rel[order[:5]].sum()/rel.sum(), 1/(1+np.flatnonzero(rel[order])[0])])
    if not results:
        return {}
    arr = np.asarray(results)
    boot = np.random.default_rng(42).choice(arr[:, 0], size=(1000,len(arr))).mean(axis=1)
    return dict(zip(["ndcg5_per_resume","recall5","mrr"],arr.mean(axis=0).round(4).tolist(), strict=True),
                ndcg5_ci95=np.quantile(boot,[.025,.975]).round(4).tolist(), ranking_groups=len(results))


def calibration(y, prob):
    confidence, hit = prob.max(axis=1), prob.argmax(axis=1)==y
    bins = np.minimum((confidence*10).astype(int),9)
    ece = sum(abs((confidence[bins==i]-hit[bins==i]).sum()) for i in range(10))/len(y)
    return {"test_brier":round(float(np.square(prob-np.eye(3)[y]).sum(axis=1).mean()),5),
            "test_ece":round(float(ece),5)}
