#!/usr/bin/env bash
# Install the frozen upstream artifacts of the reported experiments into the output root, so that
# EvolveGCN training/evaluation uses exactly the same similarity scores, Q75 thresholds and groups.
#
#   bash scripts/use_frozen_artifacts.sh                  # into outputs/ (or $EGCN_OUT)
#   BGRL_TARBALL=bgrl_checkpoints.tar.gz bash scripts/use_frozen_artifacts.sh   # also install BGRL encoders
#
# Copies reference/<stage>/ -> $OUT/<stage>/ for every stage below and
# reference/feature_widths.json -> $OUT/q75_runs/feature_widths.json. Existing files are never overwritten.
# The optional BGRL tarball (GitHub release asset) unpacks to checkpoints/<dataset>/bgrl.pt and is
# checked against reference/bgrl_checkpoints/SHA256SUMS.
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
if [[ -n "${BGRL_TARBALL:-}" ]]; then
  mkdir -p "$OUT"
  tar -xzf "$BGRL_TARBALL" -C "$OUT" --skip-old-files
  (cd "$OUT" && sha256sum -c "$OLDPWD/reference/bgrl_checkpoints/SHA256SUMS")
fi
