# Changes from the research workspace

The repository was built by **copying** the final-pipeline files from the research workspace
(`EvolveGCN_BGRL_Similarity_Comparison`, branch `rerun-onehot-trainonly`, working tree of 2026-12-07). The
workspace itself was not modified. Every difference between a copied file and its original is listed here. None changes
an algorithm, a hyperparameter, a threshold, a split or a metric.

| Change | Files | Why |
|---|---|---|
| Output root `ROOT/"outputs_v2"` → `paths.OUT` = `ROOT/$EGCN_OUT` (default `outputs`); new file `paths.py` | `compression/q75_inputs.py`; `scripts/{train_bgrl_fullseq,bgrl_diagnostics,pooling_comparison,node_churn,similarity_fusion,q75_compression,reconstruction_methods,edge_overlap_diagnostic,similarity_over_time,dataset_stats}.py`; `tests/test_protocol.py`, `tests/test_reconstruction_methods.py` | one configurable output location; `outputs_v2` was a workspace-specific name |
| `similarity_over_time.py` writes its CSVs and figure under the output root instead of `results/` and `figures/` | `scripts/similarity_over_time.py` | regenerating never overwrites the shipped results |
| `dataset_stats.py` defaults to the five final datasets (Reddit excluded) and writes under the output root | `scripts/dataset_stats.py` | Reddit is not part of the study and its data are not provided |
| Output-root guard: the workspace refused any root not named `outputs_*` (it protected frozen v1 results); now it only requires a subdirectory of the repository | `run_experiments.py` (`main`) | there are no v1 results in this repository |
| Default `--gpu 1` → `0` (`one`, `test`); default `--gpus "0,1"` → `"0"` (`baseline`, `compressed`) | `run_experiments.py` | runs on single-GPU machines; pass `--gpus 0,1` for two GPUs |
| Docstring run commands `EGCN_OUT=outputs_v2 .venv/bin/python …` → `python …`; paths `outputs_v2/` → `outputs/` | docstrings of the scripts above and `scripts/check_datasets.py`, `run_experiments.py`, `compression/q75_inputs.py` | documentation only |
| Apache-2.0 modification headers (3 comment lines) | `original/*.py`, `models/egcn_o.py`, `models/egcn_h.py`, `models/classifier.py` | licence compliance (Apache-2.0 §4(b)); line numbers in these files are +3 vs the workspace |
| Docstring and one comment corrected: BGRL is called with `train_end = T` (all snapshots) | `bgrl/train.py` | the old text said "training snapshots only", which did not describe the final call |
| `ORIGINAL_CONFIG_AUDIT.md` moved to `docs/original_config_audit.md` with a scope note | — | documentation |
| Result JSONs: field `checkpoint` rewritten from an absolute workspace path to `outputs/q75_runs/checkpoints/…`; every other field byte-for-byte equal (verified programmatically) | `results/q75_runs/**/*.json` (242 files) | no machine-specific paths |

New files written for the repository: `paths.py`, `scripts/{aggregate_results,make_poster_figures,edge_agreement}.py`,
`scripts/{download_data,use_frozen_artifacts,reproduce}.sh`, documentation, `requirements.txt`, `environment.yml`,
`.gitignore`, `NOTICE`, `CITATION.cff`.

- `make_poster_figures.py` is the exact code that produced the poster figures on 2026-12-02 (it was run inline
  at the time), with input and output paths turned into arguments.
- `aggregate_results.py` reproduces the workspace summaries `all_experiments_master.csv` and
  `multiseed_shortlist_summary.csv` with the same rules, and adds the report tables.
- `edge_agreement.py` is the 2026-12-02 inline edge-agreement computation, saved as a script.

## Not included

- Superseded implementations and their outputs:
  - v1 (`outputs/`) and v2 (`outputs_v2/results`, the cosine / squared Euclidean / CKA comparison, `similarity/`, `evaluation/report.py`, `evaluation/figures.py`).
  - The γ-sweep churn-aware experiment (`experiments/churn_aware/`, `results/churn_aware/`).
  - `scripts/node_overlap.py`, which was superseded by `node_churn.py`.
  - Earlier diagnostics not used for reported results (`cd_audit`, `degree_capacity`, `edge_weight_audit`, `pretraining_smoke`, `paired`, `probe_datasets`, `final_checks`, `run_all.sh`).
- Raw data, model checkpoints (2.2 GB), embeddings caches, training logs and the overnight queue script.
- `tests/test_churn_aware.py` and `tests/test_similarity.py`, which test excluded code.
