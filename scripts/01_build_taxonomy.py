"""Build the skill taxonomy and job-title gazetteer.

Seed: hand-curated src/rm/taxonomy_seed.py.
Extensions (data-driven):
  * data_jobs (785k postings) typed skill lists
  * 2026 tech postings (394k) skill tags
  * resume parser dataset, TRAIN split only (12.4k resumes) - tools / technical / domain skill lists
  * O*NET 30.0 "Hot Technology" examples that appear in >= 30 LinkedIn job descriptions
The resume parser TEST split is never used here; it is reserved for NER evaluation.
"""
import ast
import collections
import re

import pandas as pd

from _common import PROC, RAW, load_data_jobs, load_linkedin, load_parsed, load_tech_2026, save_json
from rm.taxonomy_seed import AMBIGUOUS_DROP, SEED
from rm.text import SkillMatcher, alias_key, fold, skill_tokens

C = collections.Counter

skills = {}
for canon, (cat, aliases) in SEED.items():
    al = [a for a in [canon] + aliases if (a.lstrip("=").lower() not in AMBIGUOUS_DROP) or a.startswith("=")]
    skills[canon] = {"cat": cat, "aliases": sorted(set(al), key=str.lower), "src": "seed"}

seed_matcher = SkillMatcher(skills)
known_keys = set(seed_matcher.table)
drop_keys = {alias_key(a)[0] for a in AMBIGUOUS_DROP}


def covered(phrase):
    k, _ = alias_key(phrase)
    return (not k) or (k in known_keys) or (k in drop_keys)


GENERIC = set("""skills skill management experience services service processes process systems system operations financial clients
client customer customers business office computer computers software tools tool general strong excellent knowledge ability
proficient various team work data reports reporting planning documentation policies procedures support administration
analysis development design training communication sales marketing quality safety basic advanced good great working
effective efficient professional technical industry equipment products product program programs project projects
research coordination organization organizational management leadership staff personnel people employee employees
internet email phone fax mac windows microsoft office excel word problem solving detail oriented time attention""".split())

added = {}


def add(name, cat, src, n):
    name = re.sub(r"\s+", " ", fold(name)).strip(" -.,;:")
    if len(name) < 2 or len(name) > 40 or covered(name):
        return False
    toks = [t[0] for t in skill_tokens(name)]
    if not toks or len(toks) > 4 or all(t in GENERIC for t in toks) or any(t in ("skills", "knowledge", "ability", "excellent", "strong", "proficient", "proficiency") for t in toks):
        return False
    if len(toks) == 1 and len(toks[0]) <= 2:
        return False
    k, _ = alias_key(name)
    if k in added:
        added[k]["n"] += n
        return False
    pretty = name if any(ch.isupper() for ch in name) else name.title() if len(toks) > 1 or len(name) > 4 else name.upper()
    added[k] = {"name": pretty, "cat": cat, "src": src, "n": n}
    known_keys.add(k)
    return True


# --- data_jobs typed skills
TYPE_CAT = {"programming": "programming", "cloud": "cloud", "libraries": "data", "databases": "databases", "webframeworks": "web",
            "os": "devops", "other": "devops", "analyst_tools": "data", "async": "management", "sync": "operations"}
dj = load_data_jobs(["job_type_skills"])
tc = collections.defaultdict(C)
for s in dj.job_type_skills.dropna():
    try:
        d = ast.literal_eval(s)
    except Exception:
        continue
    for t, l in d.items():
        for k in l:
            tc[t][k] += 1
n_dj = 0
for t, cnt in tc.items():
    for k, n in cnt.items():
        if n >= 100 and add(k, TYPE_CAT.get(t, "data"), "data_jobs", n):
            n_dj += 1

# --- 2026 tech tags
z = load_tech_2026(["skills"])
zc = C(k for l in z.skills for k in l)
n_z = 0
for k, n in zc.items():
    if add(k.replace("-", " "), "software", "tech_2026", n):
        n_z += 1

# --- resume parser train split
mz = collections.defaultdict(C)
parsed_train = load_parsed("train")
for r in parsed_train:
    s = (r.get("target_json") or {}).get("skills") or {}
    for kind in ("technical", "tools_and_software", "domain"):
        for x in s.get(kind) or []:
            if isinstance(x, str):
                mz[kind][x.strip().lower()] += 1
n_m = 0
for kind, cnt in mz.items():
    for k, n in cnt.items():
        ntok = len(skill_tokens(k))
        if (kind == "tools_and_software" and n >= 8) or (ntok >= 2 and n >= 10) or (ntok == 1 and n >= 25):
            if add(k, "tools" if kind == "tools_and_software" else "domain", "resume_parser_train", n):
                n_m += 1

# --- O*NET hot technologies, filtered by LinkedIn usage
onet = pd.read_csv(RAW / "onet" / "tech.txt", sep="\t")
hot = onet[onet["Hot Technology"] == "Y"].groupby("Example")["Commodity Title"].first()
cand = {}
for name, comm in hot.items():
    nm = re.sub(r"\s*\(.*?\)", "", name).strip()
    for pre in ("Microsoft ", "Oracle ", "IBM ", "Google ", "Amazon ", "Adobe ", "Apache ", "SAP "):
        pass
    if not covered(nm) and 2 < len(nm) <= 40:
        cand[nm] = comm
cand_matcher = SkillMatcher({k: {"cat": "x", "aliases": []} for k in cand})
li = load_linkedin(["description"]).description.dropna().sample(20000, random_state=0)
oc = C()
for d in li:
    for s in set(m["skill"] for m in cand_matcher.find(d[:6000])):
        oc[s] += 1
n_o = 0
for k, n in oc.items():
    if n >= 30 and add(k, "tools", "onet_hot", n):
        n_o += 1

# --- generic-word filter: drop extensions that appear in too many job descriptions (they are ordinary words)
BLOCK = {"flow", "chef", "terminal", "arch", "wire", "unify", "symphony", "planner", "sheets", "crystal", "phoenix", "watson",
         "aurora", "zoom", "notion", "yarn", "electron", "ionic", "mlr", "apl", "colocation", "access", "forms", "materials",
         "receiving", "workflow", "inspection", "proposals", "costing", "taxes", "coding", "automation", "finance", "hardware",
         "mathematics", "database", "databases", "information technology", "pricing", "welding", "telecommunications"}
ext_matcher = SkillMatcher({v["name"]: {"cat": "x", "aliases": []} for v in added.values()})
df = C()
for d in li:
    for s_ in set(m["skill"] for m in ext_matcher.find(d[:6000])):
        df[s_] += 1
n_drop = 0
for k in list(added):
    v = added[k]
    toks = [t[0] for t in skill_tokens(v["name"])]
    share = df[v["name"]] / len(li)
    if v["name"].lower() in BLOCK or share > (0.02 if len(toks) == 1 else 0.05) or (len(toks) == 1 and v["src"] == "resume_parser_train" and v["cat"] != "tools"):
        del added[k]
        n_drop += 1
print("dropped as generic", n_drop)
RENAME = {"Macos": "macOS", "Neo4J": "Neo4j", "Mariadb": "MariaDB", "Couchbase": "Couchbase", "Couchdb": "CouchDB", "Firestore": "Firestore",
          "Digitalocean": "DigitalOcean", "Ibm Cloud": "IBM Cloud", "Openstack": "OpenStack", "Rshiny": "R Shiny", "Mxnet": "MXNet",
          "Clickup": "ClickUp", "Ringcentral": "RingCentral", "Datarobot": "DataRobot", "Microstrategy": "MicroStrategy", "Rabbitmq": "RabbitMQ",
          "Codecommit": "CodeCommit", "Gaap Accounting": "GAAP Accounting", "Ppe Use": "PPE Use"}
# merge near-duplicates of seed skills into the seed alias lists (e.g. "Quick Books", "Java Script", "MS Office 2007")
FILLER = {"ms", "microsoft", "software", "tools", "tool", "programming", "development", "applications", "application", "suite",
          "language", "framework", "services", "service", "web", "systems", "system", "platform", "expert", "expertise", "proficiency",
          "and", "advanced", "basic", "intermediate", "skills", "office", "management"}
seed_join = {}
seed_tokalias = collections.defaultdict(set)
for canon, info in skills.items():
    for al in info["aliases"]:
        if al.startswith("="):
            continue
        toks = tuple(t[0] for t in skill_tokens(fold(al)))
        if toks:
            seed_join.setdefault("".join(toks), canon)
            seed_tokalias[canon].add(toks)
n_merge = 0
for k in list(added):
    v = added[k]
    nm = re.sub(r"\(.*?\)", " ", v["name"])
    toks = [t[0] for t in skill_tokens(nm)]
    while toks and re.fullmatch(r"\d+|x{1,2}p|v\d+", toks[-1]):
        toks = toks[:-1]
    target = seed_join.get("".join(toks)) if toks else None
    if not target and toks:
        for canon, als in seed_tokalias.items():
            for a in als:
                L = len(a)
                for i in range(len(toks) - L + 1):
                    if tuple(toks[i:i + L]) == a and all(t in FILLER for t in toks[:i] + toks[i + L:]):
                        target = canon
                        break
                if target:
                    break
            if target:
                break
    if target:
        skills[target]["aliases"].append(v["name"])
        del added[k]
        n_merge += 1
print("merged into seed aliases", n_merge)
for k, v in added.items():
    v["name"] = RENAME.get(v["name"], v["name"])
    if v["name"] in skills:
        continue
    skills[v["name"]] = {"cat": v["cat"], "aliases": [v["name"]], "src": v["src"], "n": v["n"]}
n_dj = sum(1 for v in added.values() if v["src"] == "data_jobs"); n_z = sum(1 for v in added.values() if v["src"] == "tech_2026")
n_m = sum(1 for v in added.values() if v["src"] == "resume_parser_train"); n_o = sum(1 for v in added.values() if v["src"] == "onet_hot")

print(f"seed {len(SEED)} | +data_jobs {n_dj} | +tech_2026 {n_z} | +resume_parser {n_m} | +onet {n_o} | total {len(skills)}")

# --- job titles gazetteer
TITLE_HEADS = set("""accountant engineer developer analyst manager teacher nurse consultant designer architect advocate attorney lawyer
chef cook cashier recruiter administrator director supervisor assistant coordinator specialist officer technician scientist
intern associate representative executive clerk lead programmer tester trainer instructor auditor controller bookkeeper
writer editor planner advisor strategist owner president vp head therapist pharmacist physician agent operator mechanic
electrician driver receptionist secretary banker teller underwriter buyer merchandiser stylist photographer artist
counselor paralegal pilot dispatcher inspector estimator surveyor draftsman foreman superintendent""".split())
tc = C()


def add_title(t, n=1):
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", fold(str(t)))
    key = " ".join(x[0] for x in skill_tokens(t))
    if not key or len(key) > 60:
        return
    toks = key.split()
    if len(toks) > 5 or toks[-1] not in TITLE_HEADS:
        return
    tc[key] += n


for r in parsed_train:
    tj = r.get("target_json") or {}
    for w in tj.get("work_experience") or []:
        if isinstance(w, dict) and w.get("job_title"):
            add_title(w["job_title"])
    pi = tj.get("personal_information") or {}
    if pi.get("professional_title"):
        add_title(pi["professional_title"])
for t, n in load_data_jobs(["job_title_short"]).job_title_short.value_counts().items():
    add_title(t, 50)
for t, n in load_linkedin(["title"]).title.value_counts().items():
    add_title(t, n)
for t, n in load_tech_2026(["title"]).title.value_counts().head(20000).items():
    add_title(t, n)
titles = {k: n for k, n in tc.items() if (len(k.split()) >= 2 and n >= 15) or (len(k.split()) == 1 and n >= 40)}
titles["__maxlen__"] = max(len(k.split()) for k in titles if not k.startswith("__"))
print("titles", len(titles) - 1)

cats = C(v["cat"] for v in skills.values())
print(cats)
save_json({"skills": skills, "titles": titles, "stats": {"seed": len(SEED), "data_jobs": n_dj, "tech_2026": n_z, "resume_parser_train": n_m, "onet_hot": n_o, "total": len(skills), "titles": len(titles) - 1, "categories": dict(cats)}}, PROC / "taxonomy.json")
