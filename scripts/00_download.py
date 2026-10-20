"""Download the public datasets into data/raw/. The three Kaggle CSVs must be placed in data/raw/ by hand
(see README for links): resume_data.csv, ai_resume_screening.csv, resume_dataset_200k_enhanced.csv."""
from pathlib import Path
import requests
from huggingface_hub import snapshot_download

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HF = {
    "cnamuangtoun/resume-job-description-fit": ["*.csv"],
    "ahmedheakl/resume-atlas": ["*.csv", "README.md"],
    "opensporks/resumes": ["Resume/Resume.csv", "README.md"],
    "md-zain/resume-parser-dataset": ["curated/*", "README.md"],
    "lukebarousse/data_jobs": ["*.csv", "README.md"],
    "zalizedata/tech-job-postings-salary-dataset": ["data/*/*.parquet", "README.md"],
    "xanderios/linkedin-job-postings": ["job_postings.csv", "README.md"],
}
for repo, pats in HF.items():
    print("hf", repo)
    snapshot_download(repo, repo_type="dataset", allow_patterns=pats, local_dir=RAW / "hf" / repo.replace("/", "__"))

FILES = {
    "onet/tech.txt": "https://www.onetcenter.org/dl_files/database/db_30_0_text/Technology%20Skills.txt",
    "onet/occ.txt": "https://www.onetcenter.org/dl_files/database/db_30_0_text/Occupation%20Data.txt",
    "ner/dataturks.json": "https://raw.githubusercontent.com/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy/master/traindata.json",
}
for rel, url in FILES.items():
    p = RAW / rel; p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists(): continue
    print("get", url); r = requests.get(url, timeout=120); r.raise_for_status(); p.write_bytes(r.content)
for f in ("resume_data.csv", "ai_resume_screening.csv", "resume_dataset_200k_enhanced.csv"):
    if not (RAW / f).exists(): print("MISSING Kaggle file:", RAW / f)
