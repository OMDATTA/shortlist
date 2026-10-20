"""Skill-demand, salary and job-trend analysis across three posting sources.

  * LinkedIn postings 2023 (33k, all industries, full descriptions)  -> role skill profiles (our extractor), salaries
  * data_jobs 2023 (785k data/analytics postings, parsed skill lists) -> monthly skill trends, salary premium by skill
  * Tech postings 2026 snapshot (394k ATS postings, skill tags)        -> current demand, salaries, AI/LLM share
Also computes skill co-occurrence (lift) from postings + resumes for "adjacent skill" recommendations.
"""
import ast
import collections
import math

import numpy as np
import pandas as pd

from _common import PROC, load_data_jobs, load_linkedin, load_parsed, load_tech_2026, matcher, save_json
from rm.roles import ROLE_NAMES, role_family, seniority

M, TAX = matcher()
SK = TAX["skills"]
C = collections.Counter
out = {"sources": {}}


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else None


def salary_summary(vals):
    v = np.asarray([x for x in vals if x and 15000 <= x <= 600000])
    if len(v) < 20:
        return None
    return {"n": int(len(v)), "p25": round(q(v, 25), -2), "median": round(q(v, 50), -2), "p75": round(q(v, 75), -2)}


# ------------------------------------------------------------------ LinkedIn 2023
li = load_linkedin(["title", "description", "skills_desc", "formatted_experience_level", "pay_period", "med_salary", "min_salary", "max_salary", "original_listed_time", "remote_allowed"])
li["role"] = li.title.map(role_family)
mult = {"YEARLY": 1, "HOURLY": 2080, "MONTHLY": 12, "WEEKLY": 52}
mid = li.med_salary.fillna((li.min_salary + li.max_salary) / 2)
li["salary"] = mid * li.pay_period.map(mult)
docs_skills = []
for d, s in zip(li.description.fillna(""), li.skills_desc.fillna(""), strict=False):
    docs_skills.append(set(M.skill_counts((d + "\n" + s)[:12000])))
li["skills"] = docs_skills
out["sources"]["linkedin_2023"] = {"n": int(len(li)), "n_role_mapped": int(li.role.notna().sum()), "with_salary": int(li.salary.between(15000, 600000).sum()),
                                   "months": sorted(pd.to_datetime(li.original_listed_time, unit="ms").dt.strftime("%Y-%m").unique().tolist())}

profiles = {}
for role in ROLE_NAMES:
    sub = li[li.role == role]
    if len(sub) < 40:
        continue
    cnt = C(s for ss in sub.skills for s in ss)
    sk = [(s, round(n / len(sub), 4)) for s, n in cnt.most_common(60) if SK[s]["cat"] != "language"]
    exp = {}
    for lvl, g in sub.groupby("formatted_experience_level"):
        ss = salary_summary(g.salary)
        if ss:
            exp[lvl] = ss
    profiles[role] = {"n": int(len(sub)), "skills": sk, "salary": salary_summary(sub.salary), "salary_by_level": exp,
                      "remote_share": round(float(sub.remote_allowed.fillna(0).astype(float).mean()), 3)}
out["role_profiles"] = profiles
print("LinkedIn roles:", {r: p["n"] for r, p in profiles.items()})

# overall LinkedIn skill demand (all postings)
allc = C(s for ss in li.skills for s in ss)
out["linkedin_top_skills"] = [(s, round(n / len(li), 4), SK[s]["cat"]) for s, n in allc.most_common(80)]

# ------------------------------------------------------------------ data_jobs 2023
dj = load_data_jobs(["job_title_short", "job_posted_date", "job_country", "salary_year_avg", "job_skills", "job_work_from_home", "job_no_degree_mention"])
cache = {}


def canon(tok):
    if tok not in cache:
        ms = M.find(tok)
        cache[tok] = ms[0]["skill"] if ms else None
    return cache[tok]


def parse_sk(s):
    if not isinstance(s, str):
        return set()
    try:
        l = ast.literal_eval(s)
    except Exception:
        return set()
    return {c for c in (canon(x) for x in l) if c}


dj["sk"] = dj.job_skills.map(parse_sk)
dj["month"] = dj.job_posted_date.str[:7]
out["sources"]["data_jobs_2023"] = {"n": int(len(dj)), "with_salary": int(dj.salary_year_avg.notna().sum()), "roles": dj.job_title_short.value_counts().to_dict()}
djr = {}
for role, g in dj.groupby("job_title_short"):
    cnt = C(s for ss in g.sk for s in ss)
    sal = salary_summary(g.salary_year_avg.dropna())
    djr[role] = {"n": int(len(g)), "skills": [(s, round(n / len(g), 4)) for s, n in cnt.most_common(25)], "salary": sal,
                 "remote_share": round(float(g.job_work_from_home.mean()), 3), "no_degree_share": round(float(g.job_no_degree_mention.mean()), 3)}
out["data_jobs_roles"] = djr

# monthly trend of skill share (all data postings)
TREND = ["Python", "SQL", "AWS", "Azure", "Snowflake", "Spark", "Tableau", "Power BI", "Excel", "Databricks", "GCP", "Airflow", "dbt", "Kubernetes", "PyTorch", "TensorFlow"]
months = sorted(dj.month.dropna().unique())
trend = {"months": months, "series": {}, "postings": [int((dj.month == m).sum()) for m in months]}
for s in TREND:
    trend["series"][s] = [round(float(dj.loc[dj.month == m, "sk"].map(lambda x, s=s: s in x).mean()), 4) for m in months]
role_month = {}
for role in ["Data Analyst", "Data Engineer", "Data Scientist", "Machine Learning Engineer", "Business Analyst", "Software Engineer"]:
    g = dj[dj.job_title_short == role]
    role_month[role] = [int((g.month == m).sum()) for m in months]
trend["role_postings"] = role_month
out["data_jobs_trend"] = trend

# salary premium by skill, within role (US yearly salaries)
us = dj[(dj.salary_year_avg.notna())]
prem = {}
for role, g in us.groupby("job_title_short"):
    if len(g) < 300:
        continue
    base = g.salary_year_avg.median()
    cnt = C(s for ss in g.sk for s in ss)
    rows = []
    for s, n in cnt.items():
        if n < 60:
            continue
        has = g.sk.map(lambda x, s=s: s in x)
        rows.append({"skill": s, "n": int(n), "median_with": round(float(g.salary_year_avg[has].median()), -2),
                     "median_without": round(float(g.salary_year_avg[~has].median()), -2), "premium": round(float(g.salary_year_avg[has].median() - base), -2)})
    rows.sort(key=lambda r: -r["premium"])
    prem[role] = {"base_median": round(float(base), -2), "n": int(len(g)), "skills": rows}
out["salary_premium"] = prem

# ------------------------------------------------------------------ 2026 tech snapshot
z = load_tech_2026(["title", "skills", "salary_min", "salary_max", "salary_currency", "salary_period", "is_remote", "posted_at", "country"])
z["role"] = z.title.map(role_family)
z["level"] = z.title.map(seniority)
per = {"year": 1, "hour": 2080, "month": 12, "week": 52, "day": 260}
mid = z[["salary_min", "salary_max"]].mean(axis=1)
z["salary"] = np.where(z.salary_currency == "USD", mid * z.salary_period.map(per), np.nan)
TAGMAP = {}
for l in z.skills:
    for t in l:
        if t not in TAGMAP:
            ms = M.find(t.replace("-", " "))
            TAGMAP[t] = ms[0]["skill"] if ms else t.replace("-", " ").title()
z["sk"] = z.skills.map(lambda l: {TAGMAP[t] for t in l})
out["sources"]["tech_2026"] = {"n": int(len(z)), "with_usd_salary": int(pd.Series(z.salary).between(15000, 600000).sum()), "n_role_mapped": int(z.role.notna().sum()),
                               "posted_range": [str(z.posted_at.min())[:10], str(z.posted_at.max())[:10]]}
t26 = {}
for role, g in z.groupby("role"):
    if len(g) < 200:
        continue
    tagged = g[g.sk.map(len) > 0]
    cnt = C(s for ss in tagged.sk for s in ss)
    lv = {}
    for lvl, gg in g.groupby("level"):
        ss = salary_summary(gg.salary)
        if ss:
            lv[lvl] = ss
    t26[role] = {"n": int(len(g)), "n_tagged": int(len(tagged)), "skills": [(s, round(n / max(1, len(tagged)), 4)) for s, n in cnt.most_common(15)],
                 "salary": salary_summary(g.salary), "salary_by_level": lv, "remote_share": round(float(g.is_remote.fillna(False).mean()), 3),
                 "llm_share": round(float(tagged.sk.map(lambda x: "LLMs" in x).mean()), 4) if len(tagged) else 0}
out["tech_2026_roles"] = t26
tagged = z[z.sk.map(len) > 0]
out["tech_2026_top_skills"] = [(s, round(n / len(tagged), 4)) for s, n in C(s for ss in tagged.sk for s in ss).most_common(40)]
out["tech_2026_role_counts"] = z.role.value_counts().to_dict()

# 2023 vs 2026 for data roles (directional only - different sources and extraction methods)
cmp_roles = {"Data Analyst": "Data Analyst", "Data Engineer": "Data Engineer", "Data Scientist": "Data Scientist", "Machine Learning Engineer": "Machine Learning Engineer", "Software Engineer": "Software Engineer"}
cmp = {}
for r23, r26 in cmp_roles.items():
    if r26 not in t26:
        continue
    a = dict(djr[r23]["skills"])
    g = z[(z.role == r26) & (z.sk.map(len) > 0)]
    rows = []
    for s in ["Python", "SQL", "AWS", "Azure", "GCP", "Spark", "Snowflake", "Databricks", "Tableau", "Power BI", "Excel", "Kubernetes", "Docker", "LLMs", "Machine Learning", "Java", "TypeScript", "React"]:
        b = float(g.sk.map(lambda x, s=s: s in x).mean()) if len(g) else 0
        rows.append({"skill": s, "share_2023": a.get(s, 0.0), "share_2026": round(b, 4)})
    cmp[r23] = rows
out["compare_2023_2026"] = cmp

# ------------------------------------------------------------------ co-occurrence (postings + resumes)
docs = list(li.skills)
for r in load_parsed("train"):
    docs.append(set(M.skill_counts(r.get("resume_text") or "")))
docs += list(dj.sk.sample(150000, random_state=0))
N = len(docs)
single = C(s for d in docs for s in d)
pair = C()
for d in docs:
    l = sorted(s for s in d if single[s] >= 30)
    if len(l) > 40:
        l = l[:40]
    for i in range(len(l)):
        for j in range(i + 1, len(l)):
            pair[(l[i], l[j])] += 1
nbrs = collections.defaultdict(list)
for (a, b), n in pair.items():
    if n < 15:
        continue
    lift = n * N / (single[a] * single[b])
    if lift < 1.5:
        continue
    score = math.log(lift) * math.sqrt(n)
    nbrs[a].append((b, round(lift, 2), n, score))
    nbrs[b].append((a, round(lift, 2), n, score))
cooc = {s: [(b, l, n) for b, l, n, _ in sorted(v, key=lambda x: -x[3])[:12]] for s, v in nbrs.items()}
out["cooccurrence"] = cooc
out["skill_doc_freq"] = {s: n for s, n in single.items() if n >= 30}
out["sources"]["cooccurrence_docs"] = N
save_json(out, PROC / "market.json")
print("saved; profiles", len(profiles), "cooc skills", len(cooc))
