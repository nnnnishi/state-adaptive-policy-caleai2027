#!/bin/sh
# Rebuild every figure of the paper from results/ and figures/src/.
#   sh scripts/build_figures.sh
set -eu
cd "$(git rev-parse --show-toplevel)"

uv run scripts/make_figures.py

mkdir -p build/figures
for name in fig_stages fig_mdp; do
  (cd figures/src && pdflatex -interaction=nonstopmode -halt-on-error \
      -output-directory ../../build/figures "$name.tex" >/dev/null)
  cp "build/figures/$name.pdf" "figures/$name.pdf"
  echo "saved figures/$name.pdf"
done
