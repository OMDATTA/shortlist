"""Resume <-> job description match features (mirrored in web/assets/js/match.js)."""
from __future__ import annotations

import math
import re

import numpy as np

from .text import SkillMatcher, degree_level, fold, required_years, skill_tokens, tfidf_tokens, years_experience

SOFT_CATS = {"soft", "language"}
FEATURES = ["skill_cov", "hard_cov", "jaccard", "tfidf_cos", "emb_cos", "title_overlap", "exp_gap", "exp_short", "edu_gap", "n_jd_skills", "log_res_words"]
FEATURES_NO_EMB = [f for f in FEATURES if f != "emb_cos"]


class Tfidf:
    """Minimal TF-IDF (sublinear tf, smooth idf, l2) that is trivial to port to JS."""

    def __init__(self, vocab: dict | None = None, idf: np.ndarray | None = None):
        self.vocab, self.idf = vocab, idf

    def fit(self, docs, min_df=3, max_df=0.6, max_features=20000):
        from collections import Counter
        df = Counter()
        toks = [set(tfidf_tokens(d)) for d in docs]
        for t in toks:
            df.update(t)
        n = len(docs)
        items = [(w, c) for w, c in df.items() if c >= min_df and c / n <= max_df]
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[:max_features]
        self.vocab = {w: i for i, (w, _) in enumerate(sorted(items))}
        self.idf = np.zeros(len(self.vocab))
        for w, c in items:
            self.idf[self.vocab[w]] = math.log((1 + n) / (1 + c)) + 1
        return self

    def vec(self, text: str) -> dict:
        from collections import Counter
        c = Counter(w for w in tfidf_tokens(text) if w in self.vocab)
        v = {self.vocab[w]: (1 + math.log(n)) * self.idf[self.vocab[w]] for w, n in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    @staticmethod
    def cos(a: dict, b: dict) -> float:
        if len(a) > len(b):
            a, b = b, a
        return float(sum(x * b.get(k, 0.0) for k, x in a.items()))


def jd_title(jd: str) -> str:
    for line in fold(jd).split("\n"):
        line = line.strip()
        if line:
            return line[:120]
    return ""


def skill_weights(counts: dict, skills: dict) -> dict:
    w = {}
    for s, n in counts.items():
        base = 0.5 if skills[s]["cat"] in SOFT_CATS else 1.0
        w[s] = base * (1 + math.log(n))
    return w


def pair_features(res_text, jd_text, matcher: SkillMatcher, tfidf: Tfidf, emb_cos=None, res_cache=None, jd_cache=None):
    """Return (features dict, detail dict)."""
    rc = res_cache or prepare(res_text, matcher, tfidf, kind="resume")
    jc = jd_cache or prepare(jd_text, matcher, tfidf, kind="jd")
    skills = matcher.skills
    jw = jc["weights"]
    rs = set(rc["skills"])
    tot = sum(jw.values())
    cov = sum(w for s, w in jw.items() if s in rs) / tot if tot else 0.0
    hard = {s: w for s, w in jw.items() if skills[s]["cat"] not in SOFT_CATS}
    htot = sum(hard.values())
    hcov = sum(w for s, w in hard.items() if s in rs) / htot if htot else cov
    js = set(jw)
    jac = len(js & rs) / len(js | rs) if (js | rs) else 0.0
    ttoks = [t for t in jc["title_tokens"] if t not in ("senior", "junior", "sr", "jr", "lead", "i", "ii", "iii", "of", "and", "the", "for")]
    tover = sum(1 for t in ttoks if t in rc["token_set"]) / len(ttoks) if ttoks else 0.0
    req = jc["req_years"]
    gap = rc["years"] - req if req > 0 else 0.0
    edu_gap = (rc["degree"] - jc["degree"]) if jc["degree"] > 0 else 0
    f = {
        "skill_cov": cov,
        "hard_cov": hcov,
        "jaccard": jac,
        "tfidf_cos": Tfidf.cos(rc["vec"], jc["vec"]),
        "emb_cos": float(emb_cos) if emb_cos is not None else 0.0,
        "title_overlap": tover,
        "exp_gap": float(np.clip(gap, -10, 10)),
        "exp_short": float(min(gap, 0) if req > 0 else 0.0),
        "edu_gap": float(np.clip(edu_gap, -3, 3)),
        "n_jd_skills": math.log1p(len(jw)),
        "log_res_words": math.log1p(rc["words"]),
    }
    detail = {
        "matched": sorted([s for s in jw if s in rs], key=lambda s: -jw[s]),
        "missing": sorted([s for s in jw if s not in rs], key=lambda s: -jw[s]),
        "jd_weights": jw, "res_years": rc["years"], "req_years": req, "res_degree": rc["degree"], "jd_degree": jc["degree"],
    }
    return f, detail


def prepare(text, matcher, tfidf, kind="resume"):
    text = fold(text or "")
    counts = matcher.skill_counts(text)
    toks = [t[0] for t in skill_tokens(text)]
    d = {"skills": counts, "weights": skill_weights(counts, matcher.skills), "vec": tfidf.vec(text), "token_set": set(toks),
         "words": len(re.findall(r"[A-Za-z]+", text)), "degree": degree_level(text)}
    if kind == "resume":
        d["years"] = years_experience(text)
    else:
        d["req_years"] = required_years(text)
        d["title_tokens"] = [t[0] for t in skill_tokens(jd_title(text))]
    return d


def chunk_words(text: str, size=128, max_chunks=8):
    w = fold(text or "").split()
    if not w:
        return [""]
    chunks = [" ".join(w[i:i + size]) for i in range(0, len(w), size)]
    return chunks[:max_chunks]
