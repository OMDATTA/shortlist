"""Package models + data for the static site: web/assets/data/{core,category,market,report}.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, REPORTS, WEB_DATA, load_json, save_json
from rm.learning_paths import PATHS

WEB_DATA.mkdir(parents=True, exist_ok=True)
tax = load_json(PROC / "taxonomy.json")
mk = load_json(PROC / "market.json")
mm = load_json(PROC / "match_model.json")
tf = load_json(PROC / "tfidf.json")
cat = load_json(PROC / "category_model.json")
mres = load_json(REPORTS / "match_results.json")
cres = load_json(REPORTS / "category_results.json")
nres = load_json(REPORTS / "ner_results.json")
scr = load_json(REPORTS / "screening_insights.json")
EMB = PROC / "emb"
cent = np.load(EMB / "role_centroids.npy"); cent_names = load_json(EMB / "role_centroids.json")
skills = tax["skills"]

# ---------------------------------------------------------------- role profiles
NOISE = {"Employee Benefits", "Youtube", "Legal", "Retail", "Hospitality", "Health Care", "Insurance Claims", "Research", "Maintenance", "Monitoring", "Security", "Hardware", "Websites", "Printers"}
DJ_MAP = {"Data Analyst": "Data Analyst", "Data Engineer": "Data Engineer", "Data Scientist": "Data Scientist", "Business Analyst": "Business Analyst",
          "Software Engineer": "Software Engineer", "Machine Learning Engineer": "Machine Learning Engineer", "Cloud Engineer": "DevOps / Cloud Engineer"}
n_docs = mk["sources"]["cooccurrence_docs"]
HR_ROLES = {"HR / Recruiter", "Administrative Assistant", "Operations Manager"}
FIN_ROLES = {"Accountant", "Financial Analyst", "Business Analyst", "Data Analyst", "Sales Representative", "Customer Service Representative", "Operations Manager"}
TECH_ROLES = {"Machine Learning Engineer", "Data Scientist", "Data Engineer", "Security Engineer", "DevOps / Cloud Engineer", "Database Administrator", "QA / Test Engineer",
              "Mobile Developer", "Frontend Developer", "Full Stack Developer", "Software Engineer", "IT Support / SysAdmin", "Mechanical Engineer", "Civil Engineer", "Electrical Engineer"}
def excluded(role, s, sh):
    """Postings mention employer perks, hiring and collaborators ("work with product managers"); drop those off-role signals."""
    cat = skills[s]["cat"]
    if cat == "hr" and role not in HR_ROLES: return True
    if s == "Banking" and role not in FIN_ROLES: return True
    if cat == "management" and role in TECH_ROLES and sh < 0.15: return True
    if role in NON_TECH and cat in SW_CATS and sh < 0.2: return True  # e.g. "materials testing" -> Software Testing
    if role in ("Mechanical Engineer", "Civil Engineer") and cat in SW_CATS | {"programming"}: return True
    if role == "Electrical Engineer" and cat in {"testing", "web"}: return True
    if role in ("Teacher", "Registered Nurse", "Civil Engineer", "Mechanical Engineer", "Electrical Engineer") and cat == "sales_marketing" and sh < 0.25: return True
    return False
NON_TECH = {"Accountant", "Administrative Assistant", "Civil Engineer", "Customer Service Representative", "Financial Analyst", "HR / Recruiter", "Marketing Specialist",
            "Registered Nurse", "Teacher", "Sales Representative", "Operations Manager", "Project Manager"}
SW_CATS = {"programming", "testing", "web", "mobile", "devops", "cloud", "software", "databases"}
base = {s: c / n_docs for s, c in mk["skill_doc_freq"].items()}
roles = []
for i, name in enumerate(cent_names):
    li = mk["role_profiles"].get(name, {}); te = mk["tech_2026_roles"].get(name, {})
    dj_key = next((k for k, v in DJ_MAP.items() if v == name), None); dj = mk["data_jobs_roles"].get(dj_key, {}) if dj_key else {}
    acc, wsum = {}, 0
    n_li, n_te = li.get("n", 0), te.get("n_tagged", te.get("n", 0))
    # data_jobs only tags a fixed list of tools, so cap its weight to keep soft/domain skills from the other sources
    for prof, n in ((li, n_li), (te, n_te), (dj, min(dj.get("n", 0), max(1500, n_li + n_te)))):
        if not n: continue
        wsum += n
        for s, sh in prof.get("skills", []):
            acc[s] = acc.get(s, 0) + n * sh
    share = {s: v / wsum for s, v in acc.items() if s in skills}
    rows = []
    for s, sh in sorted(share.items(), key=lambda x: -x[1]):
        lift = sh / max(base.get(s, 0.002), 0.002)
        if s in NOISE or sh < 0.015 or excluded(name, s, sh): continue
        rows.append([s, round(sh, 4), round(lift, 2)])
    core = [r for r in rows if (r[2] >= 1.2 or r[1] >= 0.2 or skills[r[0]]["cat"] in ("soft",)) and r[1] >= 0.04][:24]
    if len(core) < 12:  # thin profiles (engineering, teaching): admit rarer but strongly role-specific skills
        core += [r for r in rows if r not in core and r[1] >= 0.015 and r[2] >= 3][:12 - len(core)]
    req = [r[0] for r in core if skills[r[0]]["cat"] != "soft"][:16] + [r[0] for r in core if skills[r[0]]["cat"] == "soft"][:3]
    jd = f"{name}\nRequired skills: " + ", ".join(req)
    roles.append({
        "name": name, "n": {"linkedin_2023": li.get("n", 0), "tech_2026": te.get("n", 0), "data_jobs_2023": dj.get("n", 0)},
        "skills": core, "jd": jd,
        "salary_2026": te.get("salary"), "salary_2023": li.get("salary"), "salary_by_level": te.get("salary_by_level") or {},
        "remote_2026": te.get("remote_share"), "llm_share": te.get("llm_share"), "no_degree_share": dj.get("no_degree_share"),
        "centroid": [round(float(x), 4) for x in cent[i]],
    })
print("roles", len(roles), [(r["name"], len(r["skills"])) for r in roles][:6])

# ---------------------------------------------------------------- skill-level signals
premium = {}
for role, p in mk["salary_premium"].items():
    for r in p["skills"]:
        premium.setdefault(r["skill"], []).append(r["premium"] / max(p["base_median"], 1))
premium = {s: round(float(np.median(v)), 4) for s, v in premium.items()}
cooc = {s: [[n, l] for n, l, _ in v[:12] if n in skills] for s, v in mk["cooccurrence"].items() if s in skills}
demand = {s: round(c / n_docs, 5) for s, c in mk["skill_doc_freq"].items() if s in skills}

learning = {s: {"h": h, "pre": pre, "res": res} for s, (h, pre, res) in PATHS.items()}

# score distribution of the regression target (for percentiles)
match = {
    "hgb": mm["regression"]["hgb_with_emb"], "hgb_no_emb": mm["regression"]["hgb_no_emb"],
    "ridge": mm["regression"]["with_emb"], "ridge_no_emb": mm["regression"]["no_emb"],
    "fit": mm["fit_classifier"]["with_emb"], "fit_no_emb": mm["fit_classifier"]["no_emb"], "fit_inter": mm["fit_classifier"]["interaction"],
}
for k in ("hgb", "hgb_no_emb"):
    match[k] = {kk: vv for kk, vv in match[k].items() if kk not in ("check_X", "check_y")}
y_q = mm["regression"]["with_emb"]["y_q"]
fm = mres["feature_means_A"]

core = {
    "version": 1, "skills": {s: {"cat": v["cat"], "aliases": v["aliases"]} for s, v in skills.items()}, "titles": tax["titles"],
    "tfidf": {"vocab": tf["tfidf_vocab"], "idf": tf["tfidf_idf"]}, "match": match, "y_quantiles": y_q, "feature_means": fm,
    "roles": roles, "learning": learning, "premium": premium, "cooc": cooc, "demand": demand,
    "benchmarks": scr["benchmarks"], "screening": {"fit_by_length": scr["fit_by_length"], "fit_signal_corr": scr["fit_signal_corr"]},
}
save_json(core, WEB_DATA / "core.json", indent=None)
save_json(cat, WEB_DATA / "category.json", indent=None)

# ---------------------------------------------------------------- market (charts)
market = {
    "sources": mk["sources"],
    "roles": [{"name": r["name"], "n": r["n"], "salary_2026": r["salary_2026"], "salary_2023": r["salary_2023"], "salary_by_level": r["salary_by_level"],
               "llm_share": r["llm_share"], "remote_2026": r["remote_2026"]} for r in roles],
    "skills_tech": {k: [[s, sh] for s, sh in (v.get("skills") or [])[:20] if s not in NOISE][:15] for k, v in mk["tech_2026_roles"].items()},
    "skills_li": {k: [[s, sh] for s, sh in (v.get("skills") or [])[:20] if s not in NOISE][:15] for k, v in mk["role_profiles"].items()},
    "trend": mk["data_jobs_trend"], "premium": mk["salary_premium"], "compare": mk["compare_2023_2026"],
    "tech_top": mk["tech_2026_top_skills"], "role_counts": mk["tech_2026_role_counts"],
}
save_json(market, WEB_DATA / "market.json", indent=None)

# ---------------------------------------------------------------- report (model lab)
lc = scr["livecareer_by_category"]
report = {
    "match": mres, "category": cres, "ner": nres,
    "screening": {k: scr[k] for k in ("ai_resume_screening", "resume_200k", "fit_signal_corr", "fit_signal_corr_n", "fit_by_length", "resume_data_corr", "resume_data_n", "benchmarks")},
    "taxonomy": {"n_skills": len(skills), "n_titles": len(tax["titles"]) - 1, "stats": tax.get("stats")},
    "links_checked": load_json(PROC / "link_check.json")["checked"] if (PROC / "link_check.json").exists() else None,
}
save_json(report, WEB_DATA / "report.json", indent=None)
for f in WEB_DATA.glob("*.json"):
    print(f.name, round(f.stat().st_size / 1e6, 2), "MB")
