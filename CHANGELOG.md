# Changelog

## 1.1.0 — 2026-10-20

### Fixed
- **Missing site files:** the site's data files (`web/assets/data/*.json`) were not in the repository. The `.gitignore` rule `data/` also matched `web/assets/data/`, so a deploy from GitHub returned 404 for `core.json` and every view failed. The rule is now root-anchored (`/data/`).
- **Semantic model in sandboxed previews:** the model failed to load when the page was served as a sandboxed document. Browsers block Cache Storage there, and reading `window.caches` threw a `SecurityError`. Cache use is now feature-detected safely.
- **Body font:** General Sans now actually loads.
- **Percentile text:** now uses correct ordinals ("83rd", "91st") instead of "83th" and "91th".
- **Fit-class label:** shows the true training-set size of 6,241 pairs.
- **Upload errors:** the message no longer ends with a doubled full stop.
- **Analyze button:** it is disabled immediately on click, so double clicks can no longer start overlapping runs.
- **Market view:** event handlers are attached only after the charts they refer to exist.

### Changed
- **Self-hosted dependencies:** Chart.js, pdf.js (and its worker), mammoth, Transformers.js, ONNX Runtime Web, the MiniLM weights and the fonts are now served from `web/vendor` and `web/models`. The site makes no third-party requests and works behind strict networks.
- **Input checks:**
  - Job descriptions with no recognisable skills now get a clear message instead of a meaningless score.
  - Resumes with very few skills show a caution note.
  - Very long inputs are truncated with a notice.
- **Upload checks:** unsupported, oversized or scanned (image-only) files are explained in plain language.
- **Error messages:** errors now appear on screen as a short message instead of only in the console.
- **Vercel caching:** long-term cache headers are set for `/vendor` and `/models`.

### Added
- **Automated checks:**
  - `tests/check_site.mjs` verifies that every referenced site file exists.
  - `tests/smoke.mjs` is a Playwright end-to-end test that fails on any console error or 404. `SANDBOX=1` runs it as a sandboxed document.
  - `tests/serve.mjs` is a tiny static server.
- **CI:** a GitHub Actions workflow runs ruff, ESLint, the parity test, the file check and the smoke test.
- **Editor setup:** `pyproject.toml`, `jsconfig.json`, `.vscode/settings.json` and `eslint.config.mjs`, so editors resolve the `src/` and `scripts/` imports without false errors.
- **Python cleanup:** fixed all ruff findings (unused imports, unbound loop variables in lambdas, duplicate set items).
