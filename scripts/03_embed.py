"""Semantic embeddings (all-MiniLM-L6-v2, chunk-mean pooled) cached to data/processed/emb/*.npy."""
import hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, load_atlas, load_fit, load_linkedin, load_livecareer, load_resume_job_pairs, save_json
from rm.match import chunk_words
from rm.roles import role_family
import torch
torch.set_num_threads(2)
from sentence_transformers import SentenceTransformer

OUT = PROC / "emb"; OUT.mkdir(parents=True, exist_ok=True)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
model.max_seq_length = 256


def embed(texts, name, max_chunks=8):
    path = OUT / f"{name}.npy"
    if path.exists():
        e = np.load(path)
        if len(e) == len(texts):
            print(name, "cached", e.shape, flush=True); return e
    t0 = time.time()
    chunks, owner = [], []
    for i, t in enumerate(texts):
        for c in chunk_words(t, max_chunks=max_chunks):
            chunks.append(c); owner.append(i)
    ce = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    owner = np.array(owner)
    e = np.zeros((len(texts), ce.shape[1]), dtype=np.float32)
    np.add.at(e, owner, ce)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
    np.save(path, e)
    print(name, e.shape, f"{len(chunks)} chunks", f"{time.time()-t0:.0f}s", flush=True)
    return e


# 1) resume_data pairs
p = load_resume_job_pairs()
r = p.drop_duplicates("rid").sort_values("rid"); j = p.drop_duplicates("jid").sort_values("jid")
embed(r.resume_text.tolist(), "pairs_resumes"); embed(j.jd_text.tolist(), "pairs_jds")

# 2) fit dataset (unique texts)
tr, te = load_fit()
allf = pd.concat([tr, te])
ures = sorted(set(allf.resume_text)); ujd = sorted(set(allf.job_description_text))
save_json({"resumes": [hashlib.md5(t.encode()).hexdigest() for t in ures], "jds": [hashlib.md5(t.encode()).hexdigest() for t in ujd]}, OUT / "fit_index.json", indent=None)
embed(ures, "fit_resumes"); embed(ujd, "fit_jds")

# 3) role centroids from LinkedIn postings (60 per role)
li = load_linkedin(["title", "description"]).dropna()
li["role"] = li.title.map(role_family)
li = li[li.role.notna()]
rows, roles = [], []
for role, g in li.groupby("role"):
    g = g.sample(min(60, len(g)), random_state=0)
    for _, x in g.iterrows():
        rows.append(x.title + "\n" + x.description); roles.append(role)
e = embed(rows, "role_postings", max_chunks=2)
roles = np.array(roles)
names = sorted(set(roles))
cent = np.stack([e[roles == n].mean(0) for n in names]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
np.save(OUT / "role_centroids.npy", cent); save_json(names, OUT / "role_centroids.json")

# 4) resume corpora for category classification (first 3 chunks)
a = load_atlas(); embed(a.Text.tolist(), "atlas", max_chunks=3)
lc = load_livecareer(); embed(lc.Text.tolist(), "livecareer", max_chunks=3)
print("done", flush=True)
