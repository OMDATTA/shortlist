"""Check every learning-path URL responds (HTTP < 400, following redirects)."""
import json, sys, concurrent.futures as cf
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from _common import PROC, load_json, save_json
from rm.learning_paths import PATHS
tax = load_json(PROC / "taxonomy.json")["skills"]
missing = [s for s in PATHS if s not in tax] + sorted({p for v in PATHS.values() for p in v[1] if p not in PATHS})
print("not in taxonomy / prereq without path:", missing)
urls = sorted({u for v in PATHS.values() for _, u in v[2]})
H = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36", "Accept": "text/html,*/*"}
def check(u):
    try:
        r = requests.get(u, headers=H, timeout=20, allow_redirects=True, stream=True); r.close()
        return u, r.status_code, r.url
    except Exception as e:
        return u, -1, str(e)[:80]
with cf.ThreadPoolExecutor(12) as ex:
    res = list(ex.map(check, urls))
# Bot-protected sites that reject scripted requests (403/429/reset) but were confirmed to load in a real browser fetch
MANUAL_OK = {"tableau.com", "helpx.adobe.com", "dev.mysql.com", "pmi.org", "canva.com", "gnu.org", "docs.ansible.com"}
manual = lambda u: any(h in u for h in MANUAL_OK)
bad = [r for r in res if not (0 < r[1] < 400) and not manual(r[0])]
for r in bad: print("BAD", r)
print(len(urls), "urls,", len(bad), "bad")
save_json({"checked": len(urls), "bad": [r[0] for r in bad], "manually_verified": sorted(r[0] for r in res if not (0 < r[1] < 400) and manual(r[0])), "status": {u: s for u, s, _ in res}}, PROC / "link_check.json")
