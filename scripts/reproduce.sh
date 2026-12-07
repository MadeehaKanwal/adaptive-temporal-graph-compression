#!/usr/bin/env bash
# Stage-by-stage reproduction of the reported experiments. Every stage is resumable (finished jobs are skipped).
#
#   bash scripts/reproduce.sh <stage> [<stage> ...]
#
# Stages, in pipeline order:
#   data        download and verify the raw datasets                        (CPU, minutes)
#   bgrl        full-sequence BGRL encoder per dataset                       (GPU)
#   similarity  persistent-node cosine, pooling, node churn, fusion scores  (CPU)
#   q75         Q75 thresholds, global groups, reconstruction diagnostics    (CPU)
#   frozen      ALTERNATIVE to bgrl+similarity+q75: install the frozen artifacts from reference/
#   widths      compressed input widths and parameter counts                 (CPU)
#   baseline    uncompressed EvolveGCN-O/H, 5 datasets x 3 seeds             (GPU)
#   validation  B/C/D x six configurations (seed 1234) + 3-seed shortlist     (GPU, the expensive stage)
#   test        test-split evaluation of the saved checkpoints, AS-733 and SBM50 (GPU)
#   tables      result tables and figures from the produced JSONs            (CPU; edge agreement needs data/)
#   all         data bgrl similarity q75 widths baseline validation test tables
#
# Environment: EGCN_OUT (output root, default outputs), GPUS (scheduler GPUs, default "0"), GPU (single-job GPU, default 0),
#              PYTHON (default python).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
GPUS="${GPUS:-0}"
GPU="${GPU:-0}"
OUT="${EGCN_OUT:-outputs}"
DATASETS="bitcoinotc bitcoinalpha uc_irv_mess autonomous_syst sbm50"
TEST_DATASETS="autonomous_syst sbm50"
SEEDS="1234 1235 1236"

stage() {
  echo "==== $1 ($(date))"
  case "$1" in
    data) bash scripts/download_data.sh ;;
    bgrl) for d in $DATASETS; do $PY scripts/train_bgrl_fullseq.py --dataset "$d" --gpu "$GPU"; done ;;
    similarity)
      $PY scripts/bgrl_diagnostics.py
      $PY scripts/pooling_comparison.py
      $PY scripts/node_churn.py
      $PY scripts/similarity_fusion.py ;;
    q75)
      $PY scripts/q75_compression.py
      $PY scripts/reconstruction_methods.py
      $PY scripts/edge_overlap_diagnostic.py ;;
    frozen) bash scripts/use_frozen_artifacts.sh ;;
    widths) $PY run_experiments.py widths ;;
    baseline) $PY run_experiments.py baseline --seeds $SEEDS --gpus "$GPUS" ;;
    validation)
      # full grid, seed 1234 (C and D: 5 datasets; B: sbm50 and autonomous_syst)
      for r in C D B; do $PY run_experiments.py compressed --recon "$r" --seeds 1234 --gpus "$GPUS"; done
      # 3-seed shortlist
      $PY run_experiments.py compressed --recon C --sims mult_b32 --seeds 1235 1236 --gpus "$GPUS"
      $PY run_experiments.py compressed --recon D --sims soft_mean mult_b32 --seeds 1235 1236 --gpus "$GPUS"
      $PY run_experiments.py compressed --recon B --sims mult_b32 --seeds 1235 1236 --gpus "$GPUS" ;;
    test)
      for d in $TEST_DATASETS; do for v in egcn_o egcn_h; do for s in $SEEDS; do
        $PY run_experiments.py test --gpu "$GPU" --dataset "$d" --variant "$v" --recon none --seed "$s"
        for arm in B:mult_b32 C:mult_b32 D:mult_b32 D:soft_mean; do
          $PY run_experiments.py test --gpu "$GPU" --dataset "$d" --variant "$v" --recon "${arm%%:*}" --sim "${arm##*:}" --seed "$s"
        done
      done; done; done ;;
    tables)
      R="$OUT/q75_runs/results"
      $PY scripts/aggregate_results.py --runs "$R" --q75 "$OUT/q75_compression"
      $PY scripts/make_poster_figures.py --runs "$R" --pairs "$OUT/q75_compression/pairs_six_methods.csv"
      $PY scripts/similarity_over_time.py
      $PY scripts/edge_agreement.py --q75 "$OUT/q75_compression"
      $PY scripts/dataset_stats.py ;;
    all) for s in data bgrl similarity q75 widths baseline validation test tables; do stage "$s"; done ;;
    *) echo "unknown stage: $1"; exit 2 ;;
  esac
}

[[ $# -ge 1 ]] || { sed -n '2,22p' "$0"; exit 2; }
for s in "$@"; do stage "$s"; done
