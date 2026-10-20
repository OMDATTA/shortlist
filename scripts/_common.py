"""Shared paths and dataset loaders."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw"
HF = RAW / "hf"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
WEB_DATA = ROOT / "web" / "assets" / "data"
for p in (PROC, REPORTS, FIG, WEB_DATA):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42


def save_json(obj, path, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=conv)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _lst(s):
    if not isinstance(s, str) or not s.strip():
        return []
    try:
        v = ast.literal_eval(s)
    except Exception:
        return [s]
    out = []
    for x in v if isinstance(v, (list, tuple)) else [v]:
        if isinstance(x, (list, tuple)):
            out.extend(str(y) for y in x if y)
        elif x and str(x) not in ("None", "N/A"):
            out.append(str(x))
    return out


# ------------------------------------------------------------ resume_data.csv (user supplied)
def load_resume_job_pairs() -> pd.DataFrame:
    """344 structured resumes x 28 job posts with a 0-1 matched_score. Returns resume_text, jd_text, score, rid, jid."""
    d = pd.read_csv(RAW / "resume_data.csv")
    d.columns = [c.strip("\ufeff") for c in d.columns]
    key = d[["skills", "positions", "professional_company_names", "degree_names"]].fillna("").astype(str).agg("|".join, axis=1)
    d["rid"] = pd.factorize(key)[0]
    d["jid"] = pd.factorize(d["job_position_name"].str.strip())[0]

    def resume_text(r):
        parts = []
        if isinstance(r.career_objective, str):
            parts.append("Summary\n" + r.career_objective)
        sk = _lst(r.skills)
        if sk:
            parts.append("Skills\n" + ", ".join(sk))
        pos, comp, sd, ed = _lst(r.positions), _lst(r.professional_company_names), _lst(r.start_dates), _lst(r.end_dates)
        rel = _lst(r.related_skils_in_job)
        exp = []
        for i, p in enumerate(pos):
            line = p
            if i < len(comp):
                line += " at " + comp[i]
            if i < len(sd):
                line += f" ({sd[i]} - {ed[i] if i < len(ed) else 'Present'})"
            exp.append(line)
        if exp:
            parts.append("Experience\n" + "\n".join(exp))
        if rel:
            parts.append("Skills used: " + ", ".join(rel))
        if isinstance(r.responsibilities, str):
            parts.append("Responsibilities\n" + r.responsibilities.strip())
        deg, maj, inst, yrs = _lst(r.degree_names), _lst(r.major_field_of_studies), _lst(r.educational_institution_name), _lst(r.passing_years)
        ed_lines = []
        for i, dg in enumerate(deg):
            line = dg
            if i < len(maj):
                line += " in " + maj[i]
            if i < len(inst):
                line += ", " + inst[i]
            if i < len(yrs):
                line += f" ({yrs[i]})"
            ed_lines.append(line)
        if ed_lines:
            parts.append("Education\n" + "\n".join(ed_lines))
        certs = _lst(r.certification_skills) + _lst(r.certification_providers)
        if certs:
            parts.append("Certifications\n" + ", ".join(certs))
        langs = _lst(r.languages)
        if langs:
            parts.append("Languages: " + ", ".join(langs))
        return "\n\n".join(parts)

    def jd_text(r):
        parts = [str(r.job_position_name).strip()]
        if isinstance(r.educationaL_requirements, str):
            parts.append("Education: " + r.educationaL_requirements)
        if isinstance(r.experiencere_requirement, str):
            parts.append("Experience: " + r.experiencere_requirement)
        if isinstance(r["responsibilities.1"], str):
            parts.append("Responsibilities\n" + r["responsibilities.1"].strip())
        if isinstance(r.skills_required, str):
            parts.append("Skills\n" + r.skills_required.strip())
        return "\n".join(parts)

    out = pd.DataFrame({
        "rid": d.rid, "jid": d.jid, "job_title": d.job_position_name.str.strip(),
        "resume_text": d.apply(resume_text, axis=1), "jd_text": d.apply(jd_text, axis=1), "score": d.matched_score,
        "n_certs": d.certification_skills.notna() | d.certification_providers.notna(),
        "has_objective": d.career_objective.notna(), "has_extracurricular": d.extra_curricular_activity_types.notna(),
        "n_skills": d.skills.apply(lambda s: len(_lst(s))), "n_positions": d.positions.apply(lambda s: len(_lst(s))),
        "has_languages": d.languages.notna(),
    })
    return out


# ------------------------------------------------------------ resume-job fit (cnamuangtoun)
LABELS = ["No Fit", "Potential Fit", "Good Fit"]


def load_fit():
    base = HF / "cnamuangtoun__resume-job-description-fit"
    tr, te = pd.read_csv(base / "train.csv"), pd.read_csv(base / "test.csv")
    for d in (tr, te):
        d["y"] = d.label.map({k: i for i, k in enumerate(LABELS)})
    return tr, te


# ------------------------------------------------------------ resume corpora
def norm_for_dedupe(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


def load_atlas() -> pd.DataFrame:
    a = pd.read_csv(HF / "ahmedheakl__resume-atlas" / "train.csv")
    a["key"] = a.Text.map(norm_for_dedupe)
    n0 = len(a)
    a = a.drop_duplicates("key").reset_index(drop=True)
    a.attrs["n_raw"] = n0
    return a


def load_livecareer() -> pd.DataFrame:
    o = pd.read_csv(HF / "opensporks__resumes" / "Resume" / "Resume.csv")
    return o[["ID", "Resume_str", "Category"]].rename(columns={"Resume_str": "Text"})


def load_parsed(split="train"):
    """md-zain resume parser dataset: list of dicts with resume_text and target_json."""
    path = HF / "md-zain__resume-parser-dataset" / "curated" / f"{split}.jsonl"
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if isinstance(r.get("target_json"), str):
                try:
                    r["target_json"] = json.loads(r["target_json"])
                except Exception:
                    r["target_json"] = {}
            out.append(r)
    return out


def load_dataturks():
    return [json.loads(l) for l in open(RAW / "ner" / "dataturks.json")]


# ------------------------------------------------------------ job postings
def load_data_jobs(cols=None) -> pd.DataFrame:
    return pd.read_csv(HF / "lukebarousse__data_jobs" / "data_jobs.csv", usecols=cols)


def load_tech_2026(cols=None) -> pd.DataFrame:
    return pd.read_parquet(HF / "zalizedata__tech-job-postings-salary-dataset" / "data" / "L" / "jobs-00000-of-00001.parquet", columns=cols)


def load_linkedin(cols=None) -> pd.DataFrame:
    return pd.read_csv(HF / "xanderios__linkedin-job-postings" / "job_postings.csv", usecols=cols)


def matcher():
    from rm.text import SkillMatcher
    tax = load_json(PROC / "taxonomy.json")
    return SkillMatcher(tax["skills"]), tax
