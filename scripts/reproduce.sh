#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mode="${1:-verify}"
case "$mode" in
  verify)
    python3 -m unittest discover -s tests -v
    ;;
  headline)
    python3 scripts/analyze_mining_precision.py
    python3 scripts/build_mechanism_decomposition.py
    ;;
  paper)
    cd paper
    latexmk -pdf -interaction=nonstopmode -halt-on-error mining-continuity-manuscript.tex
    latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
    ;;
  *)
    printf '%s\n' 'Usage: bash scripts/reproduce.sh {verify|headline|paper}' >&2
    exit 2
    ;;
esac
