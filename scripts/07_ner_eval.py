"""NER evaluation: rule + gazetteer extractor vs a spaCy NER trained on Dataturks; skill extraction on resume-parser TEST."""
import json, random, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, REPORTS, load_dataturks, load_parsed, matcher, save_json
from rm.text import extract_entities, fold

t0 = time.time()
M, tax = matcher()
titles = tax.get("titles")
MAP = {"Email Address": "EMAIL", "Degree": "DEGREE", "College Name": "INSTITUTION", "Companies worked at": "ORG", "Designation": "TITLE", "Skills": "SKILL", "Years of Experience": "EXPERIENCE"}
norm = lambda s: re.sub(r"[^a-z0-9+#]+", " ", fold(s).lower()).strip()

docs = []
for d in load_dataturks():
    text = d["content"]; ents = []
    for a in d.get("annotation") or []:
        lab = MAP.get(a["label"][0] if a["label"] else "")
        if not lab: continue
        for p in a["points"]:
            s, e = p["start"], p["end"] + 1
            seg = text[s:e]; s += len(seg) - len(seg.lstrip()); e -= len(seg) - len(seg.rstrip())
            if e > s: ents.append((s, e, lab))
    ents.sort(); clean, last = [], -1
    for s, e, l in ents:
        if s >= last: clean.append((s, e, l)); last = e
    docs.append((text, clean))
random.Random(0).shuffle(docs)
train, test = docs[:160], docs[160:]

def gold_sets(text, ents):
    g = {}
    for s, e, l in ents:
        if l == "SKILL":  # skill annotations are often whole blocks -> split into items
            for part in re.split(r"[,\n;|•]+|\s{2,}", text[s:e]):
                if 1 < len(norm(part)) < 40: g.setdefault(l, set()).add(norm(part))
        else:
            g.setdefault(l, set()).add(norm(text[s:e]))
    return g

def score(pred_fn):
    tp, fp, fn = {}, {}, {}
    for text, ents in test:
        g = gold_sets(text, ents); p = pred_fn(text)
        for lab in MAP.values():
            G, P = g.get(lab, set()), p.get(lab, set())
            hit = lambda x, S: any(x and y and (x in y or y in x) for y in S)
            tp[lab] = tp.get(lab, 0) + sum(1 for x in P if hit(x, G))
            fp[lab] = fp.get(lab, 0) + sum(1 for x in P if not hit(x, G))
            fn[lab] = fn.get(lab, 0) + sum(1 for x in G if not hit(x, P))
    out = {}
    for lab in MAP.values():
        P = tp[lab] / (tp[lab] + fp[lab]) if tp[lab] + fp[lab] else 0.0; R = (tp[lab]) / (tp[lab] + fn[lab]) if tp[lab] + fn[lab] else 0.0
        out[lab] = {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / (P + R), 3) if P + R else 0.0}
    out["macro_f1"] = round(float(np.mean([v["f1"] for v in out.values()])), 3)
    return out

def rule_pred(text):
    p = {}
    for e in extract_entities(text, M, titles):
        if e["label"] in ("URL", "EMAIL"):  # Dataturks "Email Address" spans are Indeed profile links
            e = {**e, "label": "EMAIL"}
        if e["label"] in MAP.values():
            p.setdefault(e["label"], set()).add(norm(e["text"] if e["label"] != "SKILL" else e["text"]))
    return p
res = {"rule_gazetteer": score(rule_pred)}
print("rule", res["rule_gazetteer"], f"{time.time()-t0:.0f}s", flush=True)

import spacy
from spacy.training import Example
nlp = spacy.blank("en"); ner = nlp.add_pipe("ner")
for l in MAP.values(): ner.add_label(l)
exs = []
for text, ents in train:
    doc = nlp.make_doc(text); spans = []
    for s, e, l in ents:
        sp = doc.char_span(s, e, label=l, alignment_mode="contract")
        if sp is None: continue
        a, b = sp.start, sp.end
        while a < b and (doc[a].is_space or doc[a].is_punct): a += 1
        while b > a and (doc[b - 1].is_space or doc[b - 1].is_punct): b -= 1
        if b > a: spans.append(spacy.tokens.Span(doc, a, b, label=l))
    spans = spacy.util.filter_spans(spans)
    doc.ents = spans
    exs.append(Example(nlp.make_doc(text), doc))
opt = nlp.initialize(lambda: exs)
for ep in range(25):
    random.Random(ep).shuffle(exs); losses = {}
    for b in spacy.util.minibatch(exs, size=8):
        nlp.update(b, sgd=opt, drop=0.3, losses=losses)
    if ep % 5 == 4: print("epoch", ep + 1, round(losses["ner"], 1), f"{time.time()-t0:.0f}s", flush=True)
def spacy_pred(text):
    p = {}
    for e in nlp(text).ents:
        p.setdefault(e.label_, set()).add(norm(e.text))
    return p
res["spacy_trained_160_docs"] = score(spacy_pred)
def hybrid(text):
    a, b = rule_pred(text), spacy_pred(text)
    out = dict(b)
    for lab in ("EMAIL", "SKILL", "DEGREE"): out[lab] = a.get(lab, set())
    return out
res["hybrid_rules_plus_spacy"] = score(hybrid)
print(json.dumps(res, indent=1), flush=True)

# ---- skill extraction vs resume-parser TEST labels (taxonomy was mined from TRAIN only)
test_p = load_parsed("test")
P = R = Rall = 0; n_pred = n_gold = n_map = n_all = 0; per = []
for r in test_p:
    sk = (r.get("target_json") or {}).get("skills") or {}
    gold_raw = [g for k in ("technical", "tools_and_software") for g in (sk.get(k) or []) if isinstance(g, str)]
    if not gold_raw: continue
    gold = set()
    for g in gold_raw:
        c = M.skill_counts(g)
        if c: gold |= set(c)
    pred = set(M.skill_counts(r["resume_text"]))
    tp = len(pred & gold)
    n_pred += len(pred); n_gold += len(gold); P += tp
    n_all += len(gold_raw); n_map += sum(1 for g in gold_raw if M.skill_counts(g))
    per.append(tp / len(gold) if gold else np.nan)
skill = {"docs": len(per), "precision_vs_gold_tech_tools": round(P / n_pred, 3), "recall_of_mappable_gold": round(P / n_gold, 3),
         "gold_strings_mappable_to_taxonomy": round(n_map / n_all, 3), "note": "precision is a lower bound: gold lists only technical/tool skills, the extractor also finds domain and soft skills"}
# precision restricted to technical-type categories
TECH = {c for c in set(v["cat"] for v in M.skills.values()) if c not in ("soft", "language", "domain", "business")}
P2 = n2 = 0
for r in test_p:
    sk = (r.get("target_json") or {}).get("skills") or {}
    allg = [g for k in sk for g in (sk.get(k) or []) if isinstance(g, str)]
    gold = set().union(*[set(M.skill_counts(g)) for g in allg]) if allg else set()
    if not gold: continue
    pred = {s for s in M.skill_counts(r["resume_text"]) if M.skills[s]["cat"] in TECH}
    P2 += len(pred & gold); n2 += len(pred)
skill["precision_tech_vs_all_gold_skill_types"] = round(P2 / n2, 3) if n2 else None
res["skill_extraction_resume_parser_test"] = skill
res["dataturks_split"] = {"train": len(train), "test": len(test), "note": "EMAIL gold spans in Dataturks are mostly Indeed profile URLs, so the rule system counts emails and URLs as contact links"}
print(skill)
save_json(res, REPORTS / "ner_results.json")
nlp.to_disk(PROC / "spacy_ner_dataturks")
print("done", f"{time.time()-t0:.0f}s")
