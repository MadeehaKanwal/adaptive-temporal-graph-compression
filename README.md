# Temporal Graph Learning via Adaptive Snapshot Compression

Code, configurations, frozen intermediate artifacts and verified results for an individual research project
in **CSC 8851 – Deep Learning, Fall 2026**, by **Madeeha Kanwal**. This is a course project, not a peer-reviewed
publication. Tag **v1.0.0** marks the code submitted with the final project report; `main` adds documentation
corrections only (no code or result changes).

## Overview

**Problem.** Discrete-time dynamic GNNs such as EvolveGCN process every snapshot of a temporal graph in order. Consecutive snapshots are often nearly identical, so some of that sequential computation is redundant.

**Approach.**
- Merge runs of consecutive, structurally similar snapshots into *supersnapshots* before training.
- Decide what is similar with self-supervised node embeddings (BGRL) combined with node churn:
  - cosine similarity of the persistent nodes' embeddings, pooled by the mean or by the lowest 32%;
  - fused with node-set Jaccard overlap using one of three formulas.
- Merge greedily under a threshold equal to the 75th percentile of training-period scores, with at most 3 snapshots per group.
- Rebuild each supersnapshot with one of three edge-reconstruction rules (B, C, D).

**Downstream task.** Temporal link prediction with EvolveGCN-O and EvolveGCN-H, evaluated with MAP and MRR, on Bitcoin-OTC, Bitcoin-Alpha, UCI-Message, AS-733 and SBM50.

**Contribution.**
- A churn-aware, embedding-based similarity for adaptive snapshot grouping.
- A comparison of three supersnapshot reconstruction rules.
- An evaluation that compresses training, validation and test windows while never compressing the prediction target.
- An honest account of where compression helps:
  - AS-733: higher test MAP for most arms, with large variance.
  - SBM50: neutral.
  - UCI-Message: lower validation MAP.

## Methodology

```mermaid
flowchart LR
  A[Snapshots G_0..G_T-1<br/>EvolveGCN loaders] --> B[Full-sequence BGRL<br/>one-hot node identity]
  B --> C[Persistent-node cosine<br/>mean / bottom-32% pooling]
  A --> D[Node-set Jaccard J_V]
  C --> E[Fusion: mult / add / soft]
  D --> E
  E --> F[θ = Q75 of training pairs<br/>applied to all pairs]
  F --> G[Global greedy grouping<br/>descending score, ≤3, split-bounded]
  G --> H[Reconstruction<br/>B majority / C union-mean / D union-sum÷|g|]
  H --> I[Rolling windows clipped from groups<br/>target idx+1 never compressed]
  I --> J[EvolveGCN-O / -H<br/>MAP, MRR over all N² pairs]
```

The exact equations, the algorithm and evidence for every implementation detail are in [`docs/methodology.md`](docs/methodology.md) and [`FINAL_REPORT_VERIFIED_FACTS.md`](FINAL_REPORT_VERIFIED_FACTS.md). The fusion formulas are:

$$\text{mult}=S_P\sqrt{J_V},\qquad \text{add}=0.8\,S_P+0.2\,J_V,\qquad \text{soft}=S_P\,\bigl(1-0.5\,(1-J_V)\bigr),\qquad c_v=\tfrac{1+\cos(z_t(v),z_{t+1}(v))}{2}$$

## Repository structure

| Path | Contents |
|---|---|
| `run_experiments.py` | Training driver: `widths`, `baseline`, `compressed --recon B\|C\|D`, `test`, `one` (resumable, GPU-memory-aware scheduler) |
| `bgrl/` | BGRL encoder (one-hot identity GCN, predictor, EMA target) and training loop |
| `compression/` | Global greedy grouping, reconstruction B/C/D, Q75 inputs and input widths |
| `windowing/` | Rolling-window histories clipped from global groups |
| `data/` | Dataset registry (configs, loaders, EvolveGCN splits) and snapshot store; `data/README.md` covers the datasets |
| `models/` | EvolveGCN-O/H (from EvolveGCN), classifier, training loop |
| `evaluation/` | MAP, MRR, negative sampling, all-pairs scoring |
| `original/` | EvolveGCN loaders and utilities (Apache-2.0, see `NOTICE`) |
| `configs/` | `datasets/*.yaml` (overrides) + `original_yaml/` (unchanged EvolveGCN configs) + published reference values |
| `scripts/` | Pipeline stages, data download, frozen-artifact install, `reproduce.sh`, aggregation and figures |
| `reference/` | Frozen intermediate artifacts of the reported runs: similarity scores, Q75 thresholds, groups, widths, BGRL provenance and checksums |
| `results/` | `q75_runs/` (all 302 result JSONs), `tables/` (generated), `figures/`, `similarity_scores/` |
| `tests/` | 107 pytest tests (all passing) |
| `docs/` | Methodology, reproducibility guide and result map, acknowledgments, changes from the research workspace, EvolveGCN config audit |
| `FINAL_REPORT_VERIFIED_FACTS.md` | Verified facts, numbers and evidence behind the report |

All generated files go to `outputs/`, or to `$EGCN_OUT` if set. That folder is git-ignored.

## Installation

Tested on Ubuntu 22.04.5 with Python 3.10.12, PyTorch 2.6.0 + CUDA 12.4, and NVIDIA L40S GPUs (driver 550).

```bash
git clone https://github.com/MadeehaKanwal/adaptive-temporal-graph-compression.git
cd adaptive-temporal-graph-compression
python3.10 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # pulls the CUDA 12.4 PyTorch wheels
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- **Other CUDA versions.** Install the matching PyTorch 2.6.0 wheel first (see pytorch.org), then run `pip install -r requirements.txt`.
- **Conda.** `conda env create -f environment.yml`.
- **What needs a GPU.** EvolveGCN training (`run_experiments.py`) needs an NVIDIA GPU and `nvidia-smi`. Everything else runs on CPU: BGRL embedding, similarity, Q75, tables, figures and tests.
- **PyYAML.** The research environment used the Ubuntu system PyYAML 5.4.1, which pip can no longer build. `requirements.txt` pins 6.0.2, and the configs load identically under it (verified).

## Dataset preparation

```bash
bash scripts/download_data.sh    # all five datasets into data/raw/, each verified by SHA-256
```
- **Sources.** Bitcoin-OTC, Bitcoin-Alpha and AS-733 come from SNAP; UCI-Message from KONECT.
- **SBM50.** It was only ever distributed inside the IBM/EvolveGCN repository (Apache-2.0), which is no longer reachable on GitHub. The script fetches the unmodified archive from the [Software Heritage](https://www.softwareheritage.org/) archive of that repository, or from a local copy (`SBM_ARCHIVE=...`). This repository does not redistribute it.
- **Details.** Sources, licences, provenance, snapshotting and splits are in [`data/README.md`](data/README.md).

## Quick start

These steps reuse the frozen similarity scores and groups, then run the tests and a short training job on SBM50.

```bash
bash scripts/use_frozen_artifacts.sh             # reference/ -> outputs/
python -m pytest -q                              # 107 tests
python run_experiments.py one --gpu 0 --epochs 8 --dataset sbm50 --recon C --sim mult_b32 --variant egcn_o --seed 1234
python run_experiments.py test --gpu 0 --dataset sbm50 --recon C --sim mult_b32 --variant egcn_o --seed 1234
python scripts/aggregate_results.py              # rebuild every reported table from results/q75_runs -> outputs/tables/
```

## Reproducing the experiments

Each stage can be run on its own, and finished jobs are skipped. `scripts/reproduce.sh` wraps the stages below. Use `GPUS=0,1` to schedule jobs on two GPUs.

| Stage | Command |
|---|---|
| Data | `bash scripts/reproduce.sh data` |
| BGRL encoders (full sequence) | `bash scripts/reproduce.sh bgrl` → `python scripts/train_bgrl_fullseq.py --dataset <d> --gpu 0` |
| Similarity (embeddings, pooling, churn, fusion) | `bash scripts/reproduce.sh similarity` |
| Q75 thresholds, groups, reconstruction diagnostics | `bash scripts/reproduce.sh q75` → `python scripts/q75_compression.py`, … |
| *or* frozen upstream artifacts instead of the three rows above | `bash scripts/reproduce.sh frozen` |
| Input widths / parameter counts | `python run_experiments.py widths` |
| Uncompressed baselines (5 datasets × O/H × 3 seeds) | `python run_experiments.py baseline --seeds 1234 1235 1236 --gpus 0` |
| Compression, validation grid (seed 1234) | `python run_experiments.py compressed --recon C` (and `D`, and `B`, which runs on SBM50 and AS-733 only) |
| Compression, 3-seed shortlist | `python run_experiments.py compressed --recon C --sims mult_b32 --seeds 1235 1236` (D: `--sims soft_mean mult_b32`; B: `--sims mult_b32`) |
| Test split (AS-733, SBM50) | `bash scripts/reproduce.sh test` → `python run_experiments.py test --dataset <d> --variant <v> --recon <none\|B\|C\|D> --sim <cfg> --seed <s>` |
| Tables and figures | `bash scripts/reproduce.sh tables` (add `--runs outputs/q75_runs/results` to compare your own runs) |
| Everything | `bash scripts/reproduce.sh all` |

- **Two reproduction routes.** You can start entirely from scratch (`reproduce.sh all`: no pretrained model is needed; BGRL is retrained), or reuse the frozen similarity scores, thresholds and groups shipped in `reference/` (`reproduce.sh frozen`).
- **Result map.** Every report table and figure is mapped to its configuration, command, source file and script in [`docs/reproducibility.md`](docs/reproducibility.md).

## Experimental results

All numbers are from the saved experiment records (`results/q75_runs/`), aggregated by `scripts/aggregate_results.py`. Values are mean ± sample standard deviation over seeds 1234–1236. "Test-window reduction" is the share of history snapshots removed inside the test windows the model sees.

**AS-733, test split.** Whole-sequence reduction is 24.0%. Test-window reduction is 20.8% for EvolveGCN-O (h = 5) and 23.2% for EvolveGCN-H (h = 10).

| Arm | EvolveGCN-O MAP | EvolveGCN-O MRR | EvolveGCN-H MAP | EvolveGCN-H MRR |
|---|---|---|---|---|
| Uncompressed | 0.1770 ± 0.0347 | 0.3536 ± 0.0628 | 0.1594 ± 0.0457 | 0.3384 ± 0.0290 |
| B + mult_b32 | 0.2074 ± 0.0200 | 0.4187 ± 0.0293 | 0.2079 ± 0.1024 | 0.3960 ± 0.0528 |
| C + mult_b32 | 0.1950 ± 0.0192 | 0.3827 ± 0.0280 | 0.1929 ± 0.0368 | 0.4210 ± 0.0465 |
| D + mult_b32 | 0.1822 ± 0.0321 | 0.4326 ± 0.0293 | 0.2199 ± 0.0535 | 0.3800 ± 0.0972 |
| D + soft_mean | 0.2192 ± 0.0035 | 0.4262 ± 0.0149 | 0.1645 ± 0.0737 | 0.3149 ± 0.0665 |

**SBM50, test split.** Every arm is within about one standard deviation of the uncompressed baseline: MAP 0.1924 ± 0.0096 for O and 0.1886 ± 0.0037 for H. With mult_b32, no test window contains a merged group, so SBM50 test differences come from compressed training only.

**Validation, all five datasets (3-seed shortlist vs baseline).**
- AS-733 improves for most arms.
- Bitcoin-OTC and Bitcoin-Alpha are mixed. Their MAP values are very small (about 0.001–0.003), so relative changes are large and noisy.
- SBM50 is neutral, within ±1%.
- UCI-Message is lower on every arm, by −2.9% to −12.4% in MAP.

**Metrics and measures.**
- MAP is the average precision per target snapshot over all N² node pairs, averaged over targets.
- MRR is the mean reciprocal rank of true edges per source node, averaged over targets.
- Whole-sequence reduction = 1 − groups/T. Window reduction = 1 − history items/(h+1).

Full tables: [`results/tables/tables.md`](results/tables/tables.md) and [`FINAL_REPORT_VERIFIED_FACTS.md`](FINAL_REPORT_VERIFIED_FACTS.md) §E.

**Scope of the results.** `results/q75_runs/` holds 242 validation runs and 60 test evaluations, all part of the final reported experiments.
- An earlier internal summary listed 234 validation runs.
- The 8 later runs are Method B (mult_b32, seeds 1235 and 1236, AS-733 and SBM50, EvolveGCN-O/H). They complete the 3-seed Method B arm of the test tables.

## Verification status

What was checked on 2026-12-07, using this repository rather than the original workspace:

- **Tests.** All **107** tests pass, in the research environment and in a fresh clone with a clean environment built from `requirements.txt`.
- **Frozen artifacts.** The frozen similarity scores, thresholds, groups and widths in `reference/` install and drive training directly.
  - Starting from the BGRL encoders of the reported runs (kept by the author, not distributed), every intermediate output regenerated byte-identically: embedding diagnostics, similarity scores, Q75 thresholds, groups, reconstruction diagnostics and input widths.
- **From scratch.** The from-scratch upstream path ran to completion on a fresh clone of the published repository, with no pretrained model: BGRL retrained for all five datasets, then the similarity, Q75 and width stages.
  - Input widths were identical.
  - Because BGRL training is nondeterministic on GPU, thresholds shifted slightly (by at most 2.2e-3).
  - Snapshot grouping matched the reported one in 18 of 30 configurations.
  - AS-733 `mult_b32`, the main test configuration, differs by one group.
  - To train on exactly the reported inputs, use `reproduce.sh frozen`.
- **Tables and figures.** All tables and figures were regenerated from the saved result files.
  - Tables are identical to the earlier summaries.
  - Figures are pixel-identical.
- **Short GPU runs.** Short (8-epoch) GPU training and test-split evaluation succeeded for Methods B, C, D and the uncompressed baseline. Their widths, parameter counts, thresholds, groups and compression match the full runs.
- **Not rerun.** Full-length experiments were **not** independently rerun. The reported metrics come from the saved experiment records.
- **Exact numbers are not guaranteed.** GPU nondeterminism prevents bit-for-bit reproduction: an identical rerun differs from the first epoch. Expect agreement in distribution over seeds 1234–1236, not identical values.

Details: [`docs/reproducibility.md`](docs/reproducibility.md).

## Computational requirements

- **Hardware used.** 2× NVIDIA L40S (46 GB), shared with other users; 96 CPU cores; 503 GB RAM.
- **Memory and time.** Peak GPU memory per job is at most 8.4 GB. The 242 validation runs sum to 115.7 GPU-hours, run concurrently. The longest single run took 111 min.
- **Efficiency.** Compression did **not** measurably reduce peak GPU memory or time per epoch in these shared-GPU recordings.

Details: [`docs/reproducibility.md`](docs/reproducibility.md).

## Known limitations

1. **BGRL saw every snapshot.** It is trained on all snapshots, including validation and test (unsupervised), so similarity scores, thresholds and groups use future graph structure. Target edges never enter model inputs.
2. **Grouping is global.** θ (from training pairs) is applied to every region. A window's last group may extend into the target snapshot; its edges are excluded by clipping, but the grouping can depend on the target's similarity score.
3. **Test coverage is limited.** Test results exist only for AS-733 and SBM50, and Method B ran only on those two datasets. The full configuration grid is single-seed, and the shortlist and test arms were chosen on validation results.
4. **Evidence is weak.** Three seeds with high variance; many differences lie within one standard deviation.
5. **Training is nondeterministic on GPU.** EvolveGCN reruns are not bit-identical. Retraining BGRL changes θ slightly and the grouping in 12 of 30 configurations, so the shipped frozen artifacts are what pin the reported compression inputs.
6. **Model capacity differs on two datasets.** On Bitcoin-Alpha and UCI-Message, the C/D models have wider inputs and 10.7–28.1% more parameters than the baseline.
7. **No comparison baselines.** There is no matched-rate random or fixed-interval compression baseline and no efficiency measurement under controlled conditions.
8. **Method B's filter never fired.** It never rejected a merge, so B shares its groups with C/D.

The full list with evidence is in [`FINAL_REPORT_VERIFIED_FACTS.md`](FINAL_REPORT_VERIFIED_FACTS.md) §G.

## References and acknowledgments

- **EvolveGCN.** A. Pareja et al., "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs," AAAI 2020. Code: github.com/IBM/EvolveGCN, Apache-2.0. The copied and adapted files are listed in [`NOTICE`](NOTICE).
- **BGRL.** S. Thakoor et al., "Large-Scale Representation Learning on Graphs via Bootstrapping," ICLR 2022. Implemented here from the paper.
- **Datasets.** SNAP (Bitcoin-OTC, Bitcoin-Alpha, AS-733) and KONECT (UCI-Message); full citations are in [`docs/acknowledgments.md`](docs/acknowledgments.md).

## License

This repository has **two license statuses** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)):

- **Original work by Madeeha Kanwal: all rights reserved.** This covers all code, documentation and results except the items below. No open-source license is granted. The repository is public so the results can be inspected and verified.
- **EvolveGCN material: Apache License 2.0.** This covers `original/`, `models/egcn_o.py`, `models/egcn_h.py`, `models/classifier.py`, `configs/original_yaml/`. These stay under Apache-2.0 (`original/LICENSE`), and each modification is marked in the file.

## Author

Madeeha Kanwal. GitHub: https://github.com/MadeehaKanwal

## Citation

```bibtex
@software{kanwal2026adaptive,
  author = {Kanwal, Madeeha},
  title  = {Temporal Graph Learning via Adaptive Snapshot Compression},
  year   = {2026},
  note   = {Graduate course project (CSC 8851), code repository},
  url    = {https://github.com/MadeehaKanwal/adaptive-temporal-graph-compression}
}
```
