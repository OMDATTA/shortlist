"""Text normalisation, skill gazetteer matching and rule-based entity extraction.

Everything here is mirrored in web/assets/js/nlp.js. Keep both in sync; the
parity test (tests/parity.mjs) checks they agree on fixtures.
"""
from __future__ import annotations

import re
import unicodedata

# ----------------------------------------------------------------- basics
STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves also etc via per within without across among upon
using use used may must shall might us one two three new well able including include includes""".split())


def fold(text: str) -> str:
    """ASCII-fold and normalise whitespace/quotes so Python and JS see the same string."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2022", "\n").replace("\u00a0", " ")
    text = text.encode("ascii", "ignore").decode("ascii")
    return text


WORD_RE = re.compile(r"[a-z][a-z0-9]+")


def tfidf_tokens(text: str) -> list[str]:
    """Tokens for TF-IDF / classification: lowercase words (2+ chars), digits dropped, stopwords removed."""
    t = fold(text).lower()
    t = re.sub(r"c\+\+", " cplusplus ", t)
    t = re.sub(r"c#", " csharp ", t)
    t = re.sub(r"\.net\b", " dotnet ", t)
    return [w for w in WORD_RE.findall(t) if w not in STOPWORDS and len(w) <= 30]


# ----------------------------------------------------------------- skill tokens
# Each match is (lower_token, original_token, start, end). ".net" becomes "dotnet",
# "c++" and "c#" stay whole, everything else splits on non-alphanumerics.
SKILL_TOKEN_RE = re.compile(r"\.net(?![A-Za-z0-9])|[A-Za-z0-9]+(?:\+\+|#)?", re.IGNORECASE)


def skill_tokens(text: str):
    out = []
    for m in SKILL_TOKEN_RE.finditer(text):
        orig = m.group(0)
        low = orig.lower()
        if low == ".net":
            low = "dotnet"
            orig = "dotnet"
        out.append((low, orig, m.start(), m.end()))
    return out


def alias_key(alias: str):
    """Token tuple for an alias, plus the original-case tokens for case-sensitive aliases."""
    cs = alias.startswith("=")
    a = alias[1:] if cs else alias
    toks = skill_tokens(fold(a))
    return tuple(t[0] for t in toks), (tuple(t[1] for t in toks) if cs else None)


# Case-sensitive single-word aliases that are also ordinary English words need a
# nearby technical skill to count (e.g. "Go" or "Swift" in a list of languages).
CONTEXT_REQUIRED = {"go", "rust", "swift", "ruby", "dart", "julia", "express", "spring", "apex", "spark", "oracle", "r", "c", "english", "sap"}
TECH_CATS = {"programming", "web", "mobile", "data", "ml_ai", "cloud", "devops", "databases", "security", "testing", "software"}


class SkillMatcher:
    def __init__(self, skills: dict):
        """skills: canonical -> {"cat": str, "aliases": [str]}"""
        self.skills = skills
        self.table = {}  # key tuple -> list of (canonical, cs_orig or None)
        self.maxlen = 1
        for canon, info in skills.items():
            for al in sorted(set([canon] + list(info["aliases"]))):
                key, cs = alias_key(al)
                if not key:
                    continue
                self.table.setdefault(key, [])
                if (canon, cs) not in self.table[key]:
                    self.table[key].append((canon, cs))
                self.maxlen = max(self.maxlen, len(key))

    def find(self, text: str):
        """Return list of matches: dict(skill, start, end, text). Longest match wins, left to right."""
        text = fold(text)
        toks = skill_tokens(text)
        n = len(toks)
        raw = []
        i = 0
        while i < n:
            hit = None
            for L in range(min(self.maxlen, n - i), 0, -1):
                key = tuple(t[0] for t in toks[i:i + L])
                cands = self.table.get(key)
                if not cands:
                    continue
                orig = tuple(t[1] for t in toks[i:i + L])
                for canon, cs in cands:
                    if cs is None or cs == orig:
                        hit = (canon, L, cs is not None)
                        break
                if hit:
                    break
            if hit:
                canon, L, cs = hit
                raw.append({"skill": canon, "i": i, "j": i + L, "cs": cs,
                            "start": toks[i][2], "end": toks[i + L - 1][3]})
                i += L
            else:
                i += 1
        # context rule for ambiguous case-sensitive single words
        out = []
        for _k, m in enumerate(raw):
            if m["cs"] and m["j"] - m["i"] == 1 and toks[m["i"]][0] in CONTEXT_REQUIRED:
                ok = False
                for o in raw:
                    if o is m:
                        continue
                    if abs(o["i"] - m["i"]) <= 6 and self.skills[o["skill"]]["cat"] in TECH_CATS | {"language"} and not (o["cs"] and o["j"] - o["i"] == 1 and toks[o["i"]][0] in CONTEXT_REQUIRED):
                        ok = True
                        break
                if not ok:
                    continue
            out.append({"skill": m["skill"], "start": m["start"], "end": m["end"], "text": text[m["start"]:m["end"]]})
        return out

    def skill_counts(self, text: str) -> dict:
        c = {}
        for m in self.find(text):
            c[m["skill"]] = c.get(m["skill"], 0) + 1
        return c


# ----------------------------------------------------------------- entities
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<![\w])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?![\w])")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s,;]+|(?:linkedin\.com|github\.com)/[^\s,;]+", re.IGNORECASE)
DEGREE_RE = re.compile(
    r"\b(?:ph\.?\s?d|doctorate|m\.?\s?b\.?\s?a|master(?:'s|s)?(?: of| in)? [a-z]+(?: [a-z]+)?|bachelor(?:'s|s)?(?: of| in)? [a-z]+(?: [a-z]+)?"
    r"|b\.?\s?tech|m\.?\s?tech|b\.?\s?e\b|m\.?\s?e\b|b\.?\s?sc|m\.?\s?sc|b\.?\s?com|m\.?\s?com|b\.?\s?b\.?\s?a|b\.?\s?c\.?\s?a|m\.?\s?c\.?\s?a"
    r"|b\.?\s?a\b|m\.?\s?a\b|b\.?\s?s\b|m\.?\s?s\b|associate(?:'s)? degree|high school diploma|ged|diploma)\b",
    re.IGNORECASE)
INSTITUTION_RE = re.compile(
    r"(?:[A-Z][A-Za-z.&'-]+\s){0,5}(?:University|College|Institute|Polytechnic|Academy|School)(?:\s(?:of|for|and|&)\s(?:[A-Z][A-Za-z.&'-]+\s?){1,5}|(?:,?\s[A-Z][A-Za-z.&'-]+){0,3})")
YEAR_RE = re.compile(r"\b(?:19[6-9]\d|20[0-3]\d)\b")
DATE_RANGE_RE = re.compile(
    r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4})\s*(?:-|to|until)\s*"
    r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{1,2}/\d{4}|\d{4}|present|current|now|till date|today|date)\b",
    re.IGNORECASE)
YEARS_EXP_RE = re.compile(r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?)(?:\s+of)?(?:\s+\w+){0,3}?\s+(?:experience|exp)\b", re.IGNORECASE)
ORG_SUFFIX_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&.'-]*\s){0,4}[A-Z][A-Za-z0-9&.'-]*\s(?:Inc|LLC|Ltd|Limited|Corp|Corporation|Company|Co|Group|Technologies|Technology|Solutions|Systems|Services|Bank|Consulting|Labs|Pvt|Private Limited|GmbH|PLC|LLP|Partners)\b\.?")

DEGREE_LEVEL = [  # (regex on lowercase text, level)
    (re.compile(r"ph\.?\s?d|doctorate|doctoral"), 4),
    (re.compile(r"master|m\.?\s?b\.?\s?a\b|mba|m\.?\s?tech|m\.?\s?sc|\bm\.?\s?s\b|\bm\.?\s?e\b|m\.?\s?com|m\.?\s?c\.?\s?a\b|\bm\.?\s?a\b|postgraduate|post graduate"), 3),
    (re.compile(r"bachelor|b\.?\s?tech|b\.?\s?sc|\bb\.?\s?s\b|\bb\.?\s?e\b|b\.?\s?com|b\.?\s?b\.?\s?a\b|b\.?\s?c\.?\s?a\b|\bb\.?\s?a\b|undergraduate|graduate degree|honou?rs|\bbs\b|\bba\b"), 2),
    (re.compile(r"associate degree|associate's|diploma|ged|high school|hsc|ssc|secondary"), 1),
]


def degree_level(text: str) -> int:
    t = fold(text).lower()
    for rx, lvl in DEGREE_LEVEL:
        if rx.search(t):
            return lvl
    return 0


MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _parse_date(s: str, now_year: float):
    s = s.lower().strip().rstrip(".")
    if s in ("present", "current", "now", "till date", "today", "date"):
        return now_year
    m = re.match(r"([a-z]+)\.?\s+(\d{4})", s)
    if m:
        return int(m.group(2)) + (MONTHS.get(m.group(1)[:3], 1) - 1) / 12
    m = re.match(r"(\d{1,2})/(\d{4})", s)
    if m:
        return int(m.group(2)) + (int(m.group(1)) - 1) / 12
    m = re.match(r"(\d{4})", s)
    if m:
        return float(m.group(1))
    return None


def years_experience(text: str, now_year: float = 2026.8) -> float:
    """Estimate total years of experience: max of explicit 'N years experience' and merged date ranges."""
    keep, skip = [], False
    for line in fold(text).split("\n"):
        if re.match(r"^\s*(?:education|academic|degrees?|coursework|certifications?|projects?|publications?|internships?)\b", line, re.I):
            skip = True
        if re.match(r"^\s*(?:(?:professional|relevant|work|industry|employment|freelance|research)\s+)?(?:experience|employment|work history|work experience|career history|summary|employment history)\b", line, re.I):
            skip = False
        if not skip and not re.search(r"\b(?:intern(?:ship)?|university|b\.?\s?tech|m\.?\s?tech|bachelor|master'?s|college)\b", line, re.I):
            keep.append(line)
    t = "\n".join(keep)
    explicit = [float(m.group(1)) for m in YEARS_EXP_RE.finditer(t) if float(m.group(1)) < 50]
    spans = []
    for m in DATE_RANGE_RE.finditer(t):
        a, b = _parse_date(m.group(1), now_year), _parse_date(m.group(2), now_year)
        if a and b and 1960 < a <= b <= now_year + 0.1 and b - a < 45:
            spans.append((a, b))
    spans.sort()
    total, cur = 0.0, None
    for a, b in spans:
        if cur is None or a > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        total += cur[1] - cur[0]
    return round(max([total] + explicit), 1)


def required_years(text: str) -> float:
    """Highest non-preferred years of experience a job description asks for (0 if not stated)."""
    parts = re.split(r"[,;\n]|(?<=[.!?])\s+", fold(text).lower())
    t = "\n".join(x for x in parts if not re.search(r"\b(?:founded|established|ago|preferred|optional|nice.to.have|years? old|in business|bonus)\b", x))
    vals = []
    for m in re.finditer(r"(?:at least|minimum(?: of)?|min\.?|over|more than)?\s*(\d{1,2})\s*(?:\+|plus)?\s*(?:-|to)?\s*(?:\d{1,2})?\s*(?:years?|yrs?|year\(s\))", t):
        v = int(m.group(1))
        if 0 < v < 50:
            vals.append(v)
    return float(max(vals)) if vals else 0.0


def extract_entities(text: str, matcher: SkillMatcher, titles: dict | None = None):
    """Rule + gazetteer NER. Returns list of dict(label, start, end, text)."""
    text = fold(text)
    ents = []

    def add(label, s, e):
        if e > s:
            ents.append({"label": label, "start": s, "end": e, "text": text[s:e]})

    for m in EMAIL_RE.finditer(text):
        add("EMAIL", m.start(), m.end())
    for m in URL_RE.finditer(text):
        add("URL", m.start(), m.end())
    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 9 <= len(digits) <= 15:
            add("PHONE", m.start(), m.end())
    for m in DEGREE_RE.finditer(text):
        add("DEGREE", m.start(), m.end())
    for m in INSTITUTION_RE.finditer(text):
        add("INSTITUTION", m.start(), m.end())
    for m in ORG_SUFFIX_RE.finditer(text):
        add("ORG", m.start(), m.end())
    for m in DATE_RANGE_RE.finditer(text):
        add("DATE", m.start(), m.end())
    for m in YEARS_EXP_RE.finditer(text):
        add("EXPERIENCE", m.start(), m.end())
    if titles:
        toks = skill_tokens(text)
        n = len(toks)
        i = 0
        maxlen = titles.get("__maxlen__", 5)
        while i < n:
            hit = 0
            for L in range(min(maxlen, n - i), 0, -1):
                key = " ".join(t[0] for t in toks[i:i + L])
                if key in titles:
                    hit = L
                    break
            if hit:
                add("TITLE", toks[i][2], toks[i + hit - 1][3])
                i += hit
            else:
                i += 1
    for m in matcher.find(text):
        add("SKILL", m["start"], m["end"])
    # resolve overlaps: earlier priority wins (contact > degree > institution > org > date > title > skill)
    prio = {"EMAIL": 0, "URL": 1, "PHONE": 2, "DEGREE": 3, "INSTITUTION": 4, "ORG": 5, "DATE": 6, "EXPERIENCE": 7, "TITLE": 8, "SKILL": 9}
    ents.sort(key=lambda e: (prio[e["label"]], e["start"]))
    taken, out = [], []
    for e in ents:
        if any(not (e["end"] <= a or e["start"] >= b) for a, b in taken):
            continue
        taken.append((e["start"], e["end"]))
        out.append(e)
    out.sort(key=lambda e: e["start"])
    return out


# ----------------------------------------------------------------- resume structure / quality signals
SECTION_RE = {
    "summary": re.compile(r"^\s*(?:professional\s+)?(?:summary|profile|objective|career objective|about me|professional profile)\b", re.I | re.M),
    "experience": re.compile(r"^\s*(?:work\s+|professional\s+)?(?:experience|employment history|work history|career history)\b", re.I | re.M),
    "education": re.compile(r"^\s*(?:education|academic|qualifications|academic background)\b", re.I | re.M),
    "skills": re.compile(r"^\s*(?:technical\s+|core\s+|key\s+)?(?:skills|competencies|expertise|skill set|skills summary|highlights)\b", re.I | re.M),
    "projects": re.compile(r"^\s*(?:academic\s+|personal\s+|key\s+)?projects?\b", re.I | re.M),
    "certifications": re.compile(r"^\s*(?:certifications?|licenses?|certificates?|courses)\b", re.I | re.M),
}
ACTION_VERBS = set("""achieved administered analyzed architected automated built collaborated configured coordinated created
decreased delivered deployed designed developed directed drove established executed expanded generated grew implemented
improved increased launched led maintained managed mentored migrated negotiated optimized organized oversaw partnered
planned produced reduced redesigned resolved scaled spearheaded streamlined supervised trained transformed won wrote""".split())
QUANT_RE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent|x\b|k\b|m\b|million|billion|users|customers|clients|hours|days|people|members|projects)|\$\s?\d", re.I)


def quality_signals(text: str) -> dict:
    t = re.sub(r"[ \t\u00a0]{3,}", "\n", fold(text))  # wide gaps act as line breaks (PDF / flattened text)
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", t)
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    low_words = [w.lower() for w in words]
    sections = {k: bool(rx.search(t)) for k, rx in SECTION_RE.items()}
    return {
        "words": len(words),
        "sections": sections,
        "n_sections": sum(sections.values()),
        "quantified": len(QUANT_RE.findall(t)),
        "action_verbs": sum(1 for w in low_words if w in ACTION_VERBS),
        "has_email": bool(EMAIL_RE.search(t)),
        "has_phone": bool(PHONE_RE.search(t)),
        "has_link": bool(URL_RE.search(t)),
        "first_person": sum(1 for w in low_words if w in ("i", "me", "my")),
        "lines": len(lines),
    }
