#!/usr/bin/env bash
# Rebuild every model, report and site data file from raw data.
set -euo pipefail
cd "$(dirname "$0")/scripts"
python3 00_download.py
for s in 01_build_taxonomy 02_market_analysis 03_embed 04_match_model 05_category_classifier \
         06_screening_insights 07_ner_eval 09_verify_links 08_build_site_data 10_export_fixtures 11_figures; do
  echo "== $s"; python3 -u "$s.py"
done
cd .. && node tests/parity.mjs
