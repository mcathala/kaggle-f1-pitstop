#!/usr/bin/env bash
# Assemble the minimal static site deployed to Vercel (the case-study page
# plus the two local assets it links). The full data/ dir (~1GB) stays out.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p site/data
cp case-study.html site/index.html
cp case-study.html site/case-study.html
cp case-study.md site/case-study.md
cp data/leaderboard.html site/data/leaderboard.html

echo "site/ ready ($(du -sh site | cut -f1)) — deploy with: vercel deploy --prod site"
