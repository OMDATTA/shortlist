"""Role families used across job-posting sources. First matching pattern wins."""
import re

ROLE_FAMILIES = [
    ("Machine Learning Engineer", r"machine learning|\bml\b|\bai\b|artificial intelligence|deep learning|\bnlp\b|computer vision|\bllm|generative|mlops|applied scientist|research scientist"),
    ("Data Scientist", r"data scien|decision scien|quantitative analyst|\bstatistician"),
    ("Data Engineer", r"data engineer|etl|big data|data platform|analytics engineer|data architect|data warehouse|bi developer|database developer"),
    ("Data Analyst", r"data analyst|analytics analyst|business intelligence|\bbi analyst|reporting analyst|insights analyst|data analytics|marketing analyst|research analyst|operations analyst"),
    ("Business Analyst", r"business analyst|business systems analyst|systems analyst|functional analyst|process analyst"),
    ("Security Engineer", r"security|cyber|penetration|\bsoc\b|infosec|threat"),
    ("DevOps / Cloud Engineer", r"devops|dev ops|site reliability|\bsre\b|cloud|platform engineer|infrastructure engineer|kubernetes|release engineer|build engineer"),
    ("Database Administrator", r"database admin|\bdba\b|database engineer"),
    ("QA / Test Engineer", r"\bqa\b|quality assurance engineer|test engineer|tester|\bsdet\b|automation engineer|quality engineer|test analyst"),
    ("Mobile Developer", r"\bios\b|android|mobile (?:developer|engineer)|flutter|react native"),
    ("Frontend Developer", r"front ?end|frontend|ui developer|ui engineer|web developer|react developer|angular developer|javascript developer|web designer"),
    ("Full Stack Developer", r"full ?stack"),
    ("Software Engineer", r"software|developer|programmer|backend|back end|java\b|python developer|\.net|golang|engineer,? (?:i|ii|iii)\b|swe\b|sap developer|salesforce developer"),
    ("IT Support / SysAdmin", r"system administrator|systems administrator|sysadmin|it support|help ?desk|desktop support|service desk|network (?:engineer|administrator|technician)|it technician|it specialist|technical support|network support"),
    ("Product Manager", r"product manager|product owner|product lead|head of product|product management|vp,? product"),
    ("Project Manager", r"project manager|program manager|project coordinator|scrum master|\bpmo\b|delivery manager|project lead"),
    ("UX / UI Designer", r"ux|ui designer|product designer|user experience|interaction designer|graphic designer|visual designer|designer"),
    ("Accountant", r"accountant|accounting|bookkeep|accounts payable|accounts receivable|controller|auditor|audit|tax |payroll|billing specialist|cpa"),
    ("Financial Analyst", r"financial analyst|finance analyst|fp&a|investment|credit analyst|finance manager|financial advisor|banker|underwriter|treasury|finance"),
    ("HR / Recruiter", r"recruit|talent acquisition|human resources|\bhr\b|people operations|people partner|benefits|compensation"),
    ("Marketing Specialist", r"marketing|seo|content|social media|brand|communications|public relations|copywriter|growth"),
    ("Sales Representative", r"sales|account executive|business development|account manager|\bsdr\b|\bbdr\b|territory|customer success"),
    ("Customer Service Representative", r"customer service|call center|customer support|client service|guest service|receptionist|front desk"),
    ("Mechanical Engineer", r"mechanical|manufacturing engineer|hvac|maintenance engineer"),
    ("Civil Engineer", r"civil|structural|site engineer|construction|estimator|surveyor"),
    ("Electrical Engineer", r"electrical|electronics|hardware engineer|embedded|firmware|power engineer"),
    ("Registered Nurse", r"\brn\b|registered nurse|nurse|nursing|lpn"),
    ("Teacher", r"teacher|tutor|instructor|lecturer|professor|educator"),
    ("Administrative Assistant", r"administrative|admin assistant|executive assistant|office manager|office assistant|secretary|clerk"),
    ("Operations Manager", r"operations manager|operations|supply chain|logistics|warehouse|procurement|buyer|purchasing"),
]
_COMPILED = [(name, re.compile(rx, re.I)) for name, rx in ROLE_FAMILIES]
ROLE_NAMES = [n for n, _ in ROLE_FAMILIES]


def role_family(title: str):
    t = str(title or "")
    for name, rx in _COMPILED:
        if rx.search(t):
            return name
    return None


SENIORITY = [
    ("Intern", re.compile(r"\bintern(?:ship)?s?\b|trainee|apprentice", re.I)),
    ("Lead / Principal", re.compile(r"\blead\b|principal|staff|head of|director|vp\b|vice president|chief|architect", re.I)),
    ("Senior", re.compile(r"\bsenior\b|\bsr\.?\b|\biii\b|\biv\b", re.I)),
    ("Junior", re.compile(r"\bjunior\b|\bjr\.?\b|entry|associate|graduate|\bi\b", re.I)),
]


def seniority(title: str) -> str:
    t = str(title or "")
    for name, rx in SENIORITY:
        if rx.search(t):
            return name
    return "Mid"
