"""Optional experiments on the labelled research corpus. Never reads app users' data."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rm.evaluation import ranking
from rm.text import tfidf_tokens


def bm25(frame):
    from rank_bm25 import BM25Okapi

    docs = list(dict.fromkeys(frame.jd_text))
    engine = BM25Okapi([tfidf_tokens(doc) for doc in docs])
    indices = {doc:i for i,doc in enumerate(docs)}
    pred = np.zeros(len(frame))
    for idx in frame.groupby("rid").indices.values():
        scores = engine.get_scores(tfidf_tokens(frame.iloc[idx[0]].resume_text))
        pred[idx] = [scores[indices[j]] for j in frame.iloc[idx].jd_text]
    return pred


def dense(frame, model):
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model)
    docs = sorted(set(frame.resume_text) | set(frame.jd_text))
    matrix = encoder.encode(docs, normalize_embeddings=True, show_progress_bar=True)
    vectors = dict(zip(docs, matrix, strict=True))
    return np.array([vectors[r] @ vectors[j] for r,j in zip(frame.resume_text,frame.jd_text, strict=True)])


def rerank(frame, model):
    from sentence_transformers import CrossEncoder

    encoder = CrossEncoder(model)
    pairs = list(zip(frame.resume_text, frame.jd_text, strict=True))
    return np.asarray(encoder.predict(pairs, show_progress_bar=True)).reshape(len(frame))


def lambdarank(frame, features):
    from lightgbm import LGBMRanker
    from rm.evaluation import folds

    pred = np.zeros(len(frame))
    for train,test,x in folds(frame,features,"jd_text","resume_text"):
        idx = train[np.argsort(frame.iloc[train].rid.values,kind="stable")]
        groups = frame.iloc[idx].groupby("rid",sort=False).size().values
        labels = np.rint(frame.iloc[idx].score.values.clip(0,1)*10).astype(int)
        model = LGBMRanker(objective="lambdarank",n_estimators=100,n_jobs=1,random_state=42,verbosity=-1)
        model.fit(x.iloc[idx],labels,group=groups)
        pred[test]=model.predict(x.iloc[test])
    return pred


if __name__=="__main__":
    from _common import PROC, REPORTS, load_resume_job_pairs, save_json
    from rm.match import FEATURES
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", help="SentenceTransformer checkpoint, e.g. BAAI/bge-small-en-v1.5")
    parser.add_argument("--cross", help="CrossEncoder checkpoint, e.g. cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--ranker", action="store_true")
    args = parser.parse_args()
    data = load_resume_job_pairs().reset_index(drop=True)
    y = data.score.values
    results={"BM25":ranking(data,y,bm25(data))}
    if args.dense:
        results[args.dense]=ranking(data,y,dense(data,args.dense))
    if args.cross:
        results[args.cross]=ranking(data,y,rerank(data,args.cross))
    if args.ranker:
        saved=pd.read_parquet(PROC / "pair_features.parquet")
        if not np.array_equal(saved[["rid","jid"]].values,data[["rid","jid"]].values):
            raise ValueError("Pair order differs. Rebuild features with 04_match_model.py.")
        results["LambdaRank"]=ranking(data,y,lambdarank(data,saved[FEATURES]))
    save_json(results,REPORTS / "retrieval.json")
    print(results)
