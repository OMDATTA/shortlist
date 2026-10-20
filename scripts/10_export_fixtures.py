"""Export Python reference outputs so tests/parity.mjs can check the browser JS reproduces them."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, ROOT, load_json, load_resume_job_pairs, load_livecareer, matcher, save_json
from rm.text import extract_entities, years_experience, required_years, degree_level, quality_signals
from rm.match import Tfidf, pair_features, prepare

m, tax = matcher()
tf = load_json(PROC / "tfidf.json"); tfidf = Tfidf({w: i for i, w in enumerate(tf["tfidf_vocab"])}, __import__("numpy").array(tf["tfidf_idf"]))
js = (ROOT / "web/assets/js/sample.js").read_text()
grab = lambda name: re.search(name + r" = `(.*?)`;", js, re.S).group(1)
pairs = load_resume_job_pairs().sample(25, random_state=1)
lc = load_livecareer().sample(10, random_state=1)
docs = [("sample_resume", grab("SAMPLE_RESUME")), ("sample_jd", grab("SAMPLE_JD"))]
docs += [(f"pair_res_{i}", r) for i, r in enumerate(pairs.resume_text)] + [(f"pair_jd_{i}", r) for i, r in enumerate(pairs.jd_text)]
docs += [(f"livecareer_{i}", r) for i, r in enumerate(lc.Text)]
NOW = 2026.8
out = {"now_year": NOW, "docs": []}
for name, t in docs:
    t = str(t)[:20000]
    out["docs"].append({"name": name, "text": t, "skills": m.skill_counts(t), "entities": [[e["label"], e["start"], e["end"]] for e in extract_entities(t, m, tax["titles"])],
                        "years": years_experience(t, NOW), "req_years": required_years(t), "degree": degree_level(t), "quality": quality_signals(t)})
out["pairs"] = []
pl = [(grab("SAMPLE_RESUME"), grab("SAMPLE_JD"))] + list(zip(pairs.resume_text, pairs.jd_text, strict=False))
for r, j in pl:
    rc = prepare(r, m, tfidf, "resume"); rc["years"] = years_experience(r, NOW)
    f, _ = pair_features(r, j, m, tfidf, emb_cos=0.5, res_cache=rc)
    out["pairs"].append({"resume": str(r)[:20000], "jd": str(j)[:20000], "f": f})
mm = load_json(PROC / "match_model.json")["regression"]
out["hgb"] = {k: {"X": mm[k]["check_X"], "y": mm[k]["check_y"]} for k in ("hgb_with_emb", "hgb_no_emb")}
save_json(out, ROOT / "tests" / "fixtures.json", indent=None)
print("docs", len(out["docs"]), "pairs", len(out["pairs"]))
