"""Run with PYTHONPATH=src python tests/evaluation.py."""
import pandas as pd
import numpy as np
from rm.evaluation import folds, ranking, calibration
from rm.text import years_experience, required_years

assert years_experience("Education\nB.Tech 2020 - 2024\nM.Tech 2024 - 2026") == 0
assert required_years("We require 5 years in Python, 2 years of SQL preferred.") == 5
frame = pd.DataFrame([(i, f"person {i}", f"posting {j}") for i in range(10) for j in range(10)], columns=["rid","resume_text","jd_text"])
x = pd.DataFrame({"tfidf_cos":np.full(len(frame),99.)})
seen = np.zeros(len(x))
for train,test,matrix in folds(frame,x,"jd_text","resume_text",both=True):
    for field in ("resume_text","jd_text"):
        assert set(frame.iloc[train][field]).isdisjoint(frame.iloc[test][field])
    seen[test]+=1
    assert matrix.tfidf_cos.max() <= 1
assert np.all(seen==1)
y = np.tile(np.arange(10),10)
assert ranking(frame,y,y)["ndcg5_per_resume"]==1
assert calibration(np.arange(3),np.eye(3))=={"test_brier":0,"test_ece":0}
print("Disjoint folds and metrics passed")
