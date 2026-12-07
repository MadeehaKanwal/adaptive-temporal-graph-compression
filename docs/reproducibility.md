# Reproducibility guide

## Two ways to reproduce

**A. From frozen upstream artifacts** (recommended). This path uses exactly the same similarity scores, Q75 thresholds, groups and input widths as the reported runs. Only EvolveGCN training is redone.

```bash
bash scripts/download_data.sh            # raw data, SHA-256 verified (SBM50: see data/README.md)
bash scripts/reproduce.sh frozen         # reference/ -> outputs/ (scores, thresholds, groups, widths)
bash scripts/reproduce.sh baseline validation test tables
```

**B. From scratch.** BGRL is retrained, and every intermediate stage is recomputed.

```bash
bash scripts/reproduce.sh all            # data bgrl similarity q75 widths baseline validation test tables
```

**No pretrained model is required by either route.** Route B trains BGRL itself. Route A needs no BGRL at all,
because the similarity scores derived from the reported encoders are shipped in `reference/`. The BGRL encoders of the
reported runs are not distributed; their provenance and SHA-256 checksums are recorded in `reference/bgrl_checkpoints/`.

**Rebuilding the reported tables and figures** needs no GPU and no training:
```bash
python scripts/aggregate_results.py      # -> outputs/tables/ from results/q75_runs (the shipped JSONs)
python scripts/make_poster_figures.py    # -> outputs/figures/poster/
EGCN_OUT=outputs bash scripts/use_frozen_artifacts.sh && python scripts/similarity_over_time.py
python scripts/edge_agreement.py         # needs data/raw
```
To compare your own reproduction, pass `--runs outputs/q75_runs/results` to the first two scripts.

## What reproduces exactly and what does not

| Stage | Expected agreement | Evidence |
|---|---|---|
| Data files | identical (SHA-256) | `scripts/download_data.sh` |
| Similarity, Q75 θ, groups, widths **from the reported BGRL encoders** (author's copies, not distributed) | byte-identical (computed on CPU) | validation report below |
| BGRL retrained from scratch (`reproduce.sh bgrl similarity q75 widths`, all five datasets) | **not** bit-identical (GPU nondeterminism). Input widths identical. θ differs by at most 1e-6 (SBM50), 7e-5 (AS-733), 1e-3 to 2e-3 (UCI, Bitcoin). Grouping identical in **18 of 30** configurations: SBM50 6/6, UCI 5/6, AS-733 4/6 (**mult_b32** and soft_b32 differ by one group), Bitcoin-OTC 3/6, Bitcoin-Alpha 0/6 (101–112 of 110–114 groups shared). **Use route A to train on exactly the reported inputs** | validation report |
| EvolveGCN training and evaluation | **statistical only.** An identical rerun diverges from epoch 0 because GPU sparse operations are nondeterministic and no deterministic flags are set. Compare means and standard deviations over seeds 1234–1236 | validation report |
| Tables and figures from result JSONs | identical | validation report |

## Result map

Every reported number comes from a result JSON or a frozen artifact. The table below shows how each one is produced.

| Report item | Configuration | Command that produced the source | Source output | Aggregation / figure command | Generated file |
|---|---|---|---|---|---|
| Fig. 2 similarity over time | AS-733, Bitcoin-OTC; mult_b32; θ = Q75 | `reproduce.sh similarity q75` | `outputs/q75_compression/{pairs_six_methods,thresholds_q75,global_groups,merge_log}.csv` | `python scripts/similarity_over_time.py` | `results/figures/similarity_over_time.{png,pdf}`, `results/similarity_scores/*.csv` |
| Fig. 3 node overlap / persistence | all datasets, region-wise | `python scripts/node_churn.py` | `outputs/node_overlap/{summary,all_pairs}.csv` | — | `reference/node_overlap/` |
| Table 1 AS-733 test | `configs/datasets/autonomous_syst.yaml`; arms uncompressed, B/C/D mult_b32, D soft_mean; seeds 1234–1236 | `run_experiments.py one …` (via `baseline` / `compressed`), then `run_experiments.py test …` (`reproduce.sh test`) | `results/q75_runs/{val,test}/autonomous_syst/*.json` | `python scripts/aggregate_results.py` | `results/tables/test_summary.csv`, `tables.md` |
| Table S5 SBM50 test | `configs/datasets/sbm50.yaml`; same arms | same | `results/q75_runs/{val,test}/sbm50/*.json` | same | same |
| Table S1 dataset statistics | 5 datasets | — | raw data | `python scripts/dataset_stats.py` | `results/tables/dataset_stats.csv` |
| Table S2 hyperparameters | `configs/datasets/*.yaml` + `configs/original_yaml/*.yaml` | — | configs | `aggregate_results.py` | `results/tables/hyperparameters.csv` |
| Table S3 baseline vs published | uncompressed, 3 seeds; `configs/published_baselines.yaml` | `run_experiments.py baseline --seeds 1234 1235 1236` | `results/q75_runs/*/*/*__uncompressed__*.json` | `aggregate_results.py` | `results/tables/baseline_vs_published.csv` |
| Table S4 validation changes | (a) C+mult_b32, D+soft_mean, D+mult_b32 × 3 seeds; (b) B/C/D × 6 configs, seed 1234 | `reproduce.sh validation` | `results/q75_runs/val/*/*.json` | `aggregate_results.py` | `results/tables/{multiseed_shortlist_summary,validation_grid_seed1234,validation_runs_master}.csv` |
| Table S6 edge agreement | AS-733, Bitcoin-OTC; mult_b32 groups | `reproduce.sh q75` | `outputs/q75_compression/{merge_log,global_groups}.csv` + raw data | `python scripts/edge_agreement.py` | `results/tables/edge_agreement_*.csv` |
| Table S7 thresholds and reduction | 5 datasets × 6 configs | `python scripts/q75_compression.py` | `outputs/q75_compression/{thresholds_q75,compression_stats}.csv` + val JSONs | `aggregate_results.py` | `results/tables/thresholds_and_reduction.csv` |
| Poster figures | arms uncompressed, C+mult_b32, D+soft_mean, D+mult_b32 | as Tables 1, S4, S5 | `results/q75_runs/` | `python scripts/make_poster_figures.py` | `results/figures/poster/` |

**Result JSON naming.** Files follow `results/q75_runs/<stage>/<dataset>/<variant>__<arm>__s<seed>.json`. `<arm>` is `uncompressed` or `<B|C|D>_<formula>_<pooling>`. Validation JSONs hold `val_map`, `val_mrr`, `best_epoch`, `curve`, `feats_per_node`, `num_parameters`, `theta`, `global_compression_pct` and `effective_{train,val,test}`. Test JSONs hold `test_map` and `test_mrr` for the saved best-validation checkpoint.

## Compute requirements (measured on the reported runs)

- **Hardware and software.** 2× NVIDIA L40S (46 GB), driver 550.144, CUDA 12.4 wheels, Ubuntu 22.04.5, Python 3.10.12. The GPUs were shared with other users.
- **Per-job GPU memory.** Peak `peak_gpu_mb` is at most 8.4 GB. The scheduler reserves 2–12 GB per job (`NEED_GB` in `run_experiments.py`) and leaves 3 GB headroom.
- **Run times.**
  - The sum of `train_seconds` over the 242 validation runs is 115.7 GPU-hours, run concurrently with up to 8 jobs per GPU.
  - The longest single job took 111 min (AS-733).
  - For reference, the 92-job overnight queue (B, extra seeds) took 9 h wall-clock on two GPUs.
  - Expect several days of wall-clock time on one GPU for `reproduce.sh validation`.
- **Fast stages.**
  - BGRL: all five datasets in 9 min 22 s on one L40S (SBM50 alone: 71 s).
  - Similarity + Q75: about 4 min on CPU.
  - Tables and figures: seconds.
- **CPU-only.** All non-training stages and all tests run on CPU. EvolveGCN training was only run on GPU: `run_experiments.py` uses `cuda:<gpu>`, and the scheduler calls `nvidia-smi`.

## Validation report (2026-12-07)

Every check was run on the prepared repository, not on the research workspace.

| Check | Environment | Outcome |
|---|---|---|
| `py_compile` / imports of all modules and scripts | research env | pass |
| `pytest` (107 tests) | research env, frozen artifacts installed | **107 passed**, 0 failed, 0 skipped |
| Fresh `git clone` + clean venv from `requirements.txt` (torch 2.6.0+cu124, PyYAML 6.0.2), then `pytest` | clean | **107 passed** |
| `download_data.sh` (fresh downloads from SNAP / KONECT; SBM50 from a local archive) | clean clone | all SHA-256 match the research files |
| `q75_compression.py` from frozen similarity inputs | research env | 9/9 outputs byte-identical; built-in assertions "ALL CHECKS PASSED" |
| Full chain from the reported BGRL encoders, author's private copies (diagnostics → pooling → churn → fusion → Q75 → reconstruction diagnostics → edge-overlap diagnostic), CPU | research env | every CSV byte-identical; `.csv.gz` identical after decompression |
| `run_experiments.py widths` | research env | `feature_widths.json` identical |
| GPU smoke: 8-epoch `one` + `test` for C (SBM50-O), D (UCI-H), B (AS-733-O), baseline (SBM50-H); D (SBM50-H) in the clean clone | both | all ran; width, parameters, θ, groups and effective compression identical to the full runs |
| Scheduler path `baseline --gpus 0,1` (2 jobs) | research env | 2/2 finished |
| Identical rerun of one smoke job | research env | **not identical**: loss differs at epoch 0 (≈2e-7); val MAP 0.1994 vs 0.1983 |
| SBM50 BGRL retrained from scratch → similarity → Q75 | clean clone | new checkpoint hash; θ differ ≤ 1e-6; SBM50 groups identical (6/6 configurations) |
| Full from-scratch upstream run on a fresh clone of the published repository: BGRL for all five datasets → similarity → Q75 → widths (13 min 49 s on one L40S + CPU) | research env | completed; built-in checks passed; widths identical; groups identical in 18/30 configurations (see the table above) |
| `aggregate_results.py` vs the workspace's `all_experiments_master.csv` / `multiseed_shortlist_summary.csv` | both | 234/234 rows identical on all numeric fields (8 later runs added); shortlist identical |
| Poster figures (6) and similarity-over-time figure | both | pixel-identical |
| `edge_agreement.py` vs the 2026-12-02 terminal output | research env | identical |
| `dataset_stats.py` vs the workspace CSV | research env | identical values (Reddit row dropped) |

**Not rerun.** No full-length EvolveGCN experiment (100–1000 epochs). Every reported metric therefore comes from the existing experiment records, aggregated by the scripts above. **The numbers have not been independently reproduced by retraining.**
