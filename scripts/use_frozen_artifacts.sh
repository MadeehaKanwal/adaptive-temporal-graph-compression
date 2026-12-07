#!/usr/bin/env bash
# Install the frozen upstream artifacts of the reported experiments into the output root, so that
# EvolveGCN training/evaluation uses exactly the same similarity scores, Q75 thresholds and groups.
#
#   bash scripts/use_frozen_artifacts.sh                  # into outputs/ (or $EGCN_OUT)
#
# Copies reference/<stage>/ -> $OUT/<stage>/ for every stage below and
# reference/feature_widths.json -> $OUT/q75_runs/feature_widths.json. Existing files are never overwritten.
# No trained model is needed or installed: EvolveGCN trains from these inputs, and BGRL is only needed to
# recompute them from scratch (scripts/reproduce.sh bgrl similarity q75).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${EGCN_OUT:-outputs}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
for stage in q75_compression similarity_fusion pooling_comparison node_overlap bgrl_diagnostics \
             reconstruction_methods edge_overlap_diagnostic; do
  mkdir -p "$OUT/$stage"
  cp -n reference/$stage/* "$OUT/$stage/"
  echo "installed $OUT/$stage"
done
mkdir -p "$OUT/q75_runs"
cp -n reference/feature_widths.json "$OUT/q75_runs/feature_widths.json"
echo "installed $OUT/q75_runs/feature_widths.json"
