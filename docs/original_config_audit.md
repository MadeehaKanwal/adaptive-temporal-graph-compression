# Original EvolveGCN configuration audit

> **Scope note (public repository).** This audit was written in the research workspace before the final
> Q75 pipeline and is kept because sections 1, 2, 4 and 6 still describe the EvolveGCN configuration used by
> every final run. Section 5 (Reddit) and the Reddit rows concern a dataset that is **not** part of the final
> study. Section 3 records where the research copies of the data came from; to obtain the data, use
> `scripts/download_data.sh` and `data/README.md`.

Source audited: `~/work/EvolveGCN` (HEAD `9086906`), read-only. Each dataset's values are read from the
YAML by `data/dataset_registry.load_config`, which `configs/datasets/*.yaml` overrides only where listed here.

## 1. Historical window per dataset

`W = num_hist_steps + 1`, because `link_pred_tasker.get_sample` iterates
`range(idx - num_hist_steps, idx + 1)` inclusively and predicts `idx + 1`.

| Dataset | Variant | num_hist_steps | Actual W | adj_mat_time_window | Configuration source |
|---|---|---|---|---|---|
| Bitcoin OTC | O | 10 | 11 | 1 | `parameters_bitcoin_otc_linkpred_egcn_o.yaml` |
| Bitcoin OTC | H | 10 | 11 | 1 | `parameters_bitcoin_otc_linkpred_egcn_h.yaml` |
| Bitcoin Alpha | O | 10 | 11 | 1 | `parameters_bitcoin_alpha_linkpred_egcn_o.yaml` |
| Bitcoin Alpha | H | 10 | 11 | 1 | `parameters_bitcoin_alpha_linkpred_egcn_h.yaml` |
| UCI | O | 10 | 11 | 1 | `parameters_uc_irv_mess_egcn_o.yaml` |
| UCI | H | 10 | 11 | 1 | `parameters_uc_irv_mess_egcn_h.yaml` |
| AS-733 | **O** | **5** | **6** | 1 | `parameters_auto_syst_egcn_o.yaml` |
| AS-733 | **H** | **10** | **11** | 1 | `parameters_auto_syst_egcn_h.yaml` |
| SBM (sbm50) | O | 5 | 6 | 1 | `parameters_sbm_egcn_o.yaml` |
| SBM (sbm50) | H | 5 | 6 | 1 | `parameters_sbm_egcn_h.yaml` |
| Reddit | O | 10 | 11 | 1 (edge_cls YAML: 10) | `parameters_reddit_egcn_o.yaml`, adapted |
| Reddit | H | 10 | 11 | 1 (edge_cls YAML: 10) | `parameters_reddit_egcn_h.yaml`, adapted |

**How the values were selected.** Every YAML sets an explicit `num_hist_steps`, so the
`_min`/`_max` random-search path in `random_param_value` is not active. The README says the
`experiments` folder holds "one file for each result reported" in the paper. The repository contains no
run logs (`log/` is absent), so the search that produced these values cannot be inspected. They are
treated as the final selected values. Nothing was invented.

**AS-733 is window-specific per variant, not per dataset.** The brief assumes one `W_d`. The verified
original differs for O and H, and the primary experiments follow the verified values (brief 1.2).
Consequences: within a variant, all three methods are strictly comparable. Across variants on AS-733,
validation and test targets are identical (`idx` 69 to 98), but training starts at `idx` 5 for O and 10
for H, and effective compression differs. All other datasets share one W.

## 2. Task and split settings

| Dataset | N | T | Time unit | train idx | val idx | test idx | train/dev prop |
|---|---|---|---|---|---|---|---|
| Bitcoin OTC | 5881 | 138 | 1,200,000 s | 10 to 94 | 95 to 108 | 109 to 136 | 0.70 / 0.10 |
| Bitcoin Alpha | 3783 | 137 | 1,200,000 s | 10 to 94 | 95 to 107 | 108 to 135 | 0.70 / 0.10 |
| UCI | 1899 | 89 | 190,080 s | 10 to 61 | 62 to 70 | 71 to 87 | 0.71 / 0.10 |
| AS-733 | 7716 | 100 | 1 day, first 100 | 5 or 10 to 68 | 69 to 78 | 79 to 98 | 0.70 / 0.10 |
| SBM | 1000 | 50 | 1 | 5 to 33 | 34 to 38 | 39 to 48 | 0.70 / 0.10 |
| Reddit | 51278 | 174 | 7 days | 10 to 121 | 122 to 139 | 140 to 172 | 0.71 / 0.10 |

`idx` is the last history step, so the target is `idx + 1`. Split arithmetic is reproduced exactly,
including float32, and is tested against the values above for OTC.

## 3. Dataset availability

| Dataset | Status | Source |
|---|---|---|
| Bitcoin OTC | Available | SNAP; MD5 equal to the copy already on this server |
| Bitcoin Alpha | Available | SNAP |
| UCI | Available | Copied from `evolvegcn_bgrl_v4/data/raw` (read-only copy); KONECT URL in the README is not used |
| AS-733 | Available | Copied from `evolvegcn_bgrl_v4/data/raw` (read-only copy) |
| Reddit | Available | SNAP (title, body, embeddings files) |
| SBM | sbm50 available | `data/sbm_50t_1000n_adj.csv.tar.gz` from the repository |
| SBM | **sbm20 unavailable** | No file and no YAML in the repository; not substituted |

## 4. Upstream defects found

| Defect | Where | Effect | Handling |
|---|---|---|---|
| `data: bitcoinalpha` in OTC YAMLs that only define `bitcoinotc_args` | both OTC linkpred YAMLs | Crashes as shipped; never ran as written | Override `data: bitcoinotc`. Intent is clear from the file name and args |
| Literal tab before `learning_rate` value | `parameters_bitcoin_otc_linkpred_egcn_h.yaml` | Not parseable by YAML | Tabs replaced on load; value 0.005 kept |
| `eval_measure` overwritten with class-1 F1 | `logger.log_epoch_done` | With `target_class: 1`, the "MAP" early stopping actually tracks F1 | Selection here uses validation MAP, the declared `target_measure` |
| `pad_with_last_val` hardcodes `'cuda'` | `utils.py` | EGCN-H fails on any GPU but `cuda:0` | Uses `vect.device` |
| `layer_2_feats` value is inert | all YAMLs | `layer_2_feats_same_as_l1: True` overrides it | Original rule applied |
| `np.float`, `yaml.load` without Loader | `logger.py`, `utils.py` | Fail on current libraries | MRR reimplemented and tested against the original definition; `safe_load` used |
| Hard-coded MPI backend attempt, `num_workers` | `run_exp.py`, YAML | Not behavioural | Single-process runner with graphs cached on the GPU |

The experiment's own bookkeeping differs from the original in one more way: original evaluation runs
with modules in train mode, so `RReLU` is stochastic at evaluation. That is preserved, with a fixed
evaluation RNG so runs stay reproducible.

## 5. Reddit link-prediction adaptation

The repository ships Reddit only as `task: edge_cls`, so **there is no original link-prediction
configuration and no published link-prediction value**. All adaptations live in `configs/datasets/reddit.yaml`.

| Setting | edge_cls YAML | Used here | Why |
|---|---|---|---|
| task | edge_cls | link_pred | Requirement of this study |
| class_weights | [0.9, 0.1] | [0.1, 0.9] | Original weights target the negative-sentiment class; all link_pred YAMLs weight class 1 |
| target_measure / class | F1 / 0 | MAP / 1 | As in all link_pred YAMLs |
| adj_mat_time_window | 10 | 1 | As in all link_pred YAMLs. With 10, the label window would overlap the history |
| smart_neg_sampling | False | True | As in all link_pred YAMLs |
| eval_after_epochs | 1 | 5 | As in all link_pred YAMLs |
| Evaluation candidates | n/a | Fixed sampled, `negative_mult_test` = 100 | All-pairs needs 2.6e9 scores per target. Reddit values are therefore **not comparable in scale to all-pairs datasets** |
| learning_rate (O only) | 0.085167 | 0.001 | The YAML value diverges on link prediction (epoch 0 loss 51, chance-level MAP). Selected from the YAML's allowed range [0.0005, 0.1] on validation MAP, uncompressed, 30 epochs: 0.01 gave 0.157, 0.001 gave 0.308, 0.0005 gave 0.282 |
| Other hyperparameters | tuned for edge_cls | Unchanged | No link_pred tuning exists; do not read these as tuned |

Node features are the original 300-dimensional embeddings, not 1-hot degree.

## 6. Differences from the published protocol

The published Table 2 is an external reference only. This project's runs differ in compression
itself, in validation MAP selection (the original selected on F1, section 4), in library versions,
and in seeds. Published values are never presented as a controlled comparison.
