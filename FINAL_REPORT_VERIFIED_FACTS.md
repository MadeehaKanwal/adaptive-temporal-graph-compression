# Final report: verified facts

**Project:** Temporal Graph Learning via Adaptive Snapshot Compression. Madeeha Kanwal, graduate Deep Learning course project (CSC 8851, Fall 2026).

**Purpose.** This file gives the facts needed to bring the LaTeX report in line with what was actually implemented and run. **The implementation and the saved outputs are the source of truth.** Where the report disagrees with this file, correct the report.

**Prepared:** 2026-12-07. Source code and outputs were read, nothing was assumed, and the implementation was not changed.

## How to read the evidence

- **Citations.** `path:line` refers to the **research workspace** (`~/work/EvolveGCN_BGRL_Similarity_Comparison`, branch `rerun-onehot-trainonly`, working tree). Output files live under its `outputs_v2/`.
- **The public repository** (`adaptive-temporal-graph-compression`) contains the same files.
  - The only differences are listed in `docs/changes_from_research_workspace.md`.
  - Those edits are an output-root rename, attribution headers, one docstring and CLI defaults. Because of the headers, line numbers in the copied EvolveGCN files are 3 higher in the repository.
- **Repository paths.**
  - `results/q75_runs/` holds the 302 result JSONs.
  - `results/tables/` holds the generated tables.
  - `reference/` holds the frozen intermediate artifacts.
- **Status labels used below:**
  - **[record]** Read from saved experiment outputs.
  - **[regenerated]** Recomputed during repository validation and identical to the record.
  - **[code]** Read from source code.
  - **[not run]** No such experiment exists.

---

## A. BGRL training

### A.1 Snapshot coverage: all T snapshots
- `scripts/train_bgrl_fullseq.py:143` calls `train_bgrl(store, T, device, ck_dir, epochs=EPOCHS)` with `train_end = T`, where `T = len(d["snapshots"])` and the snapshots cover `range(max_time + 1)` (`data/dataset_registry.py:169-170`).
- `bgrl/train.py:40` builds views for `range(train_end)`, so it trains on snapshots `0..T-1`. The only filter is `ids.numel() > 1` (`bgrl/train.py:41`).
- Stale docstrings: `bgrl/train.py:1` ("Train BGRL on training snapshots only") and the comment at `bgrl/train.py:40` ("# training snapshots only") no longer describe how the code is called. The calling script says this itself (`scripts/train_bgrl_fullseq.py:1-7`).
- Every `bgrl_meta.json` has `protocol` = "offline full-sequence: all original snapshots 0..T-1, incl. val/test and final target-only snapshot", `snapshots_skipped_le1_node = []`, and `last_snapshot_included = true`.

| dataset | `num_snapshots_T` | `num_snapshots_used` | `train_snapshots` | `steps` | `num_nodes` (= one-hot dim) | loss first → last epoch | SHA256 of `bgrl.pt` |
|---|---|---|---|---|---|---|---|
| bitcoinotc | 138 | 138 | t < 138 | 13800 | 5881 | 1.6229 → 0.1723 | c0427ecb48f92e1ada1ddafbc6252ca82f9e4e5436dda581cea4dfd9f6fc7108 |
| bitcoinalpha | 137 | 137 | t < 137 | 13700 | 3783 | 1.6212 → 0.2103 | fa24090eee9b3816e6a23240c0ffec6ae240f7988aa47a3c620bc9d28ebea30f |
| uc_irv_mess | 89 | 89 | t < 89 | 8900 | 1899 | 1.6772 → 0.1606 | 198feb8a759898f278cff4f402dda5c08542d59935a547f2208c595b65e91c18 |
| autonomous_syst | 100 | 100 | t < 100 | 10000 | 7716 | 1.5513 → 0.0167 | d8583970edd047a01e596ae501c73d9416cddb76e06fc2c6c4e0f59fe4fc4de5 |
| sbm50 | 50 | 50 | t < 50 | 5000 | 1000 | 1.6143 → 0.0200 | d7e730bdd29246917e760b4f5b9728781c55399f72f638902c7678608dac6db3 |

- Source: `outputs_v2/checkpoints/<d>/bgrl_meta.json`, fields `num_snapshots_T`, `num_snapshots_used`, `train_snapshots`, `steps`, `num_nodes`, `loss_first_epoch`, `loss_last_epoch`. Hashes come from `sha256sum outputs_v2/checkpoints/*/bgrl.pt`.
- `outputs_v2/checkpoints/reddit/bgrl.pt` also exists, hash `8760f8e6…`. Reddit is not part of the study.
- `verification.json` has `all_ok = true` for all five datasets, with GPU-vs-CPU max abs difference ≤ 1.1e-7.

### A.2 Snapshot graphs fed to BGRL
- Each graph is `tu.get_sp_adj(edges, time=t, weighted=True, time_window=adj_mat_time_window)` with window = 1 (`data/dataset_registry.py:169`, `original/taskers_utils.py:94-98`). It contains the edges with timestamp exactly t, coalesced.
- Node set: `snapshot_view` uses `edge_idx.unique()`, i.e. the endpoints of the snapshot's edges, as sorted global ids. Edges are re-indexed locally (`bgrl/train.py:19-24`).
- The encoder adjacency is **binary**, not weighted: Â = D^{-1/2}(A+I)D^{-1/2}, duplicates count once, and D is the row sum (`bgrl/encoder.py:17-27`). Edge weights are ignored by BGRL.

### A.3 Architecture and hyperparameters
All values below are in `bgrl/train.py:15-16` (`DEFAULTS`), and every `bgrl_meta.json` `hyperparameters` field has the same values. The training script overrides only `epochs = 100`, which equals the default (`scripts/train_bgrl_fullseq.py:34,143`).

| item | value | source |
|---|---|---|
| input | pure one-hot node identity: W1 ∈ R^{N×256}, row lookup `W1[node_ids]`. No degree columns. | `bgrl/encoder.py:31-42`; `bgrl/train.py:14` (`FEATURES="onehot_node_identity"`) |
| encoder | 2 layers: H1 = ReLU(Â W1[ids]); Z = Â (H1 W2). Linear output, no bias, no batch norm. | `bgrl/encoder.py:39-42` |
| dims | hidden 256, embedding 128 | `bgrl/train.py:15`; `verification.json` `single_embedding_dim.dims = [128]`, `W1_shape = [N, 256]` |
| predictor | Linear(128,512) → BatchNorm1d(512) → PReLU → Linear(512,128) | `bgrl/encoder.py:62-63` |
| target network | deep copy of the online encoder, no gradient; EMA θ_t ← τ θ_t + (1−τ) θ_o | `bgrl/encoder.py:64-76` |
| τ schedule | τ_k = 1 − (1−0.99)·½(1+cos(πk/K)), rising from 0.99 to 1.0 over K total steps | `bgrl/train.py:31` |
| loss | 2 − [mean cos(p1,t2) + mean cos(p2,t1)] (symmetrised) | `bgrl/encoder.py:78-85` |
| augmentation | edge dropping only: view 1 p = 0.2, view 2 p = 0.3, each directed edge independently. **No feature masking.** | `bgrl/encoder.py:88-91`; `bgrl/train.py:53` |
| epochs | 100. One step = one snapshot; snapshots are shuffled each epoch (`randperm`). | `bgrl/train.py:47-48` |
| optimizer | AdamW, lr 5e-4, weight decay 1e-5 | `bgrl/train.py:43` |
| lr schedule | linear warm-up over the first 10% of steps, then cosine decay to 0 | `bgrl/train.py:27-30` |
| seed | 1234 (`random`, `numpy`, `torch.manual_seed`) | `bgrl/train.py:13,39`; meta `seed = 1234` |
| determinism | No cuDNN or deterministic-algorithm flags anywhere in the project. GPU `torch.sparse.mm` uses atomic adds, so GPU passes are not bit-identical. Verification embeddings are computed on CPU. | `grep -rn "cudnn\|use_deterministic"` finds nothing; `scripts/train_bgrl_fullseq.py:50-52` |
| embeddings used downstream | frozen **online** encoder, CPU | `scripts/bgrl_diagnostics.py:56-64`; `scripts/pooling_comparison.py:55-67` |
| real node features | none. sbm50's `nodes_feats` is `torch.rand` noise and is rejected. | `scripts/train_bgrl_fullseq.py:37-45`; meta `real_node_features=false` |

### A.4 What this means for evaluation (verified behaviour)
1. **The encoder saw the validation and test graphs.** BGRL is unsupervised, but it is trained on every snapshot, including val/test snapshots and the final target-only snapshot (A.1). The scores of every pair come from this encoder, train pairs included. So do the Q75 thresholds, because those are computed from train-pair scores (`scripts/q75_compression.py:82-86`). The thresholds use only train-region pairs, but the encoder producing those scores was shaped by val/test structure.
2. **Thresholds are training-only, but they are applied to every split.** `global_groups(sc[m], sc.merge_eligible, theta, reg)` is called on the full pair table (`scripts/q75_compression.py:159`; `compression/q75_inputs.py:85-86`). `merge_eligible` is true for within-region pairs in train, val **and** test (`scripts/similarity_fusion.py:56`). So val/test pairs are merged by comparing their encoder scores with the training Q75.
3. **Groups are global.** They are computed once over the whole timeline, before any window is built (`windowing/reconstruction_windows.py:3-4`; `run_experiments.py:110-112`). Each window `[idx−h, idx]` is then cut out of those groups (`windowing/reconstruction_windows.py:70-89`).
4. **Can a group containing idx also contain the target idx+1? Yes.** Groups only have to stay inside one split region (`compression/global_grouping.py:60-61,89-90`). For every val/test sample except the last one of each split, idx and idx+1 are in the same region. The final pipeline uses `method_history` (`windowing/reconstruction_windows.py:70-89`), which simply clips such a group to its in-window members:
   - 1 member left → original snapshot `idx` (`clipped_to_1`).
   - 2 members left → rebuilt from the originals `idx−1, idx` (`clipped_to_2`). For B, if their strict majority is empty, the two originals are used instead (`B_fallback_empty`).
   - The target's **edges** never enter an input. Every item satisfies `end ≤ idx`, and q75_compression asserts it (`scripts/q75_compression.py:221`). Labels are the original snapshot idx+1, also asserted (`scripts/q75_compression.py:251-253`; `models/trainer.py:86-89`).
5. **The partition of the in-window snapshots can still depend on the target.**
   - A group reaches past idx only if pair (idx, idx+1) passed the threshold and won the greedy merge. That pair's score uses the target's embeddings and J_V.
   - The greedy order and the size-3 cap also let later pairs change how earlier snapshots are grouped. Example: if (idx, idx+1) is merged first, the group {idx−1, idx, idx+1} can block the merge (idx−2, idx−1) with `cap_exceeded`. Without the target pair, {idx−2, idx−1, idx} could have formed instead.
   - So whether the last items are originals, a clipped 2-member supersnapshot, or a complete 3-member supersnapshot can depend on snapshot idx+1, and through cap interactions on later pairs too.
   - This is indirect structural information about the future, not label leakage. Unlike the clipping above, the older safeguard is not used: the "causal closure rule" in `windowing/boundary_handler.py:1-10,236-260` (`unresolved_closure`) is not called anywhere in the final path. `Experiment` takes the `histories` passed in (`models/trainer.py:73-79`); the closure rule is only used for the all-singleton baseline (`windowing/rolling_windows.py:167-176`).
6. **How often a window's last group extends to idx+1.** Counted from `outputs_v2/q75_compression/global_groups.csv` (C/D groups) with the splits from `compute_splits`. I also rebuilt the B groups for sbm50 and AS-733: they are **identical** to the C/D groups for all six configurations, so B's empty-majority filter never rejected a merge.

| dataset | val samples | val windows clipped by target (mult_mean / add_mean / soft_mean / mult_b32 / add_b32 / soft_b32) | test samples | test windows clipped (same order) |
|---|---|---|---|---|
| bitcoinotc | 14 | 1/1/1/1/1/1 | 28 | 2/6/3/4/10/7 |
| bitcoinalpha | 13 | 3/2/3/3/3/3 | 28 | 0/2/0/1/4/1 |
| uc_irv_mess | 9 | 1/2/1/1/2/1 | 17 | 0/4/0/0/6/0 |
| autonomous_syst | 10 | 3/3/3/3/3/3 | 20 | 5/5/5/5/3/5 |
| sbm50 | 5 | 3/3/3/0/0/0 | 10 | 2/2/2/0/0/0 |

   The counts are the same for EGCN-O and EGCN-H, because the condition depends only on idx and the groups. Training windows are affected as well: 7–22 windows per dataset/configuration.

7. **Two kinds of future information.**
   - (i) Target-edge exclusion holds. Labels and target edges are never compressed or put into inputs.
   - (ii) Indirect future structural information enters in two ways: the encoder was trained on all snapshots including targets, and the global groups are computed over the full sequence, including pairs that involve each window's target and later snapshots.
   - Separately, the baseline one-hot degree width (`max_deg`) is computed over all T snapshots (`data/snapshots.py:55-57`). For AS-733 the maximum is reached at t = 96 and for sbm50 at t = 47, both in the test region. The other datasets peak in the train region. This matches the upstream `get_max_degs` range `min_time..max_time-1` (`original/taskers_utils.py:51-76`), and the numbers are identical whether or not the last snapshot is included.

---

## B. Implemented equations

**Snapshots and weights.**
- $G_t$ = `get_sp_adj(..., time=t, weighted=True, window=1)`: directed edges $(u,v)$ with timestamp $t$, coalesced, so the weight is the sum of the raw values (`original/taskers_utils.py:92-107`).
- What the weight means in each dataset:
  - Bitcoin: number of ratings for $(u,v,t)$ (`original/bitcoin_dl.py:82-83`). Observed range 1–2 (`dataset_checks.json` `orig_weight_min/max`).
  - UCI: number of messages, since `vals = 1` before coalescing (`original/uc_irv_mess_dl.py:57`). Range 1–95.
  - AS-733: `vals = 1` before coalescing (`original/auto_syst_dl.py:70`). Every coalesced weight is 2.0.
  - sbm50: weight → 1 when ≥ 0 (`original/sbm_dl.py:36-39`). All weights are 1.0.
- All loaders except sbm add reversed edges.

**Node sets.** $V_t$ = endpoints of the edges of $G_t$ (`data/dataset_registry.py:171`; `bgrl/train.py:22`). The persistent set is $P_t = V_t \cap V_{t+1}$, matched by global id (`scripts/bgrl_diagnostics.py:130`; `scripts/pooling_comparison.py:72`).

**Cosine and normalisation.**
$$\cos_v = \frac{z_t[v]^\top z_{t+1}[v]}{\lVert z_t[v]\rVert\,\lVert z_{t+1}[v]\rVert},\qquad c_v = \frac{1+\cos_v}{2}\in[0,1]$$
- Sources: `scripts/bgrl_diagnostics.py:137-140`; `scripts/similarity_fusion.py:59`; `scripts/q75_compression.py:58`.

**Mean pooling.**
$$S_P^{\text{mean}} = \frac{1}{|P_t|}\sum_{v\in P_t} c_v = \frac{1+\overline{\cos}}{2}$$
- Sources: `scripts/pooling_comparison.py:82-85`; `scripts/similarity_fusion.py:59`.
- `scripts/q75_compression.py:62,69` checks it against the per-node cosines to within 1e-12.

**Bottom-32% pooling.**
$$k_t=\max\!\left(1,\left\lceil 0.32\,|P_t|\right\rceil\right),\qquad S_P^{\text{b32}}=\frac{1}{k_t}\sum_{i=1}^{k_t} c_{(i)}$$
- $c_{(1)}\le c_{(2)}\le\dots$ are the sorted values.
- The ceiling is computed as an **exact integer**: `k = max(1, (32*len(c) + 99) // 100)` (`scripts/q75_compression.py:35,58-61`), on cosines read from `outputs_v2/bgrl_diagnostics/<d>_per_node_matched.csv.gz` (`scripts/q75_compression.py:52-53`).
- The bottom-20% variant uses `math.ceil(0.20*n)` (`scripts/pooling_comparison.py:83`). It is not used in the final six configurations.

**Node-set Jaccard.**
$$J_V=\frac{|P_t|}{|V_t|+|V_{t+1}|-|P_t|}$$
- Source: `scripts/similarity_fusion.py:47-49`. It is cross-checked against `node_overlap/all_pairs.csv` (`:52-55`).

**Fusion.** The constants are as expected.
$$\text{mult}=S_P\sqrt{J_V},\qquad \text{add}=0.8\,S_P+0.2\,J_V,\qquad \text{soft}=S_P\,(1-0.5(1-J_V))$$
- Sources: `scripts/similarity_fusion.py:61-63`; `scripts/q75_compression.py:43-44` (the same `fuse`).
- The six configurations are {mult, add, soft} × {mean, b32} (`scripts/q75_compression.py:36-38`).

**When |P_t| = 0.**
- `status = no_persistent_nodes`; the cosines and pooled values are NaN (`scripts/pooling_comparison.py:76-79`), `J_V = 0`, and the fused b32 scores are set to NaN (`scripts/q75_compression.py:68`).
- `merge_eligible = (status=="ok") & ~boundary_crossing` (`scripts/similarity_fusion.py:56`).
- `global_groups` additionally requires `np.isfinite(score)` (`compression/global_grouping.py:56`).
- Only one such pair exists in all five datasets: uc_irv_mess (1,2), in the train region (`pairs_six_methods.csv`).

**Q75 threshold.**
- θ = `np.percentile(v, 75)`, numpy's default linear interpolation, over `split == "train" & merge_eligible` (`scripts/q75_compression.py:82-86`).
- Pairs that cross a region boundary are labelled e.g. `"train->val"` (`scripts/pooling_comparison.py:74-75`), so they fail both the `split == "train"` test and the eligibility test.
- The train region is snapshots `0..dev.start−1`, so train pairs never involve the target of the last train sample.
- The mean-pooling θ values are asserted to equal the earlier `similarity_fusion/train_percentiles.csv` (`:88-90`).
- Number of valid train pairs (`thresholds_q75.csv` `valid_train_pairs`): sbm50 33, bitcoinotc 94, bitcoinalpha 94, uc_irv_mess 60, AS-733 68.

**Comparison.** A pair is a candidate if `scores[t] >= theta`, at full float64 precision (`compression/global_grouping.py:56`).

**Reconstruction from the original coalesced, unnormalised weighted graphs** (`compression/global_grouping.py:97-168`). Let $B$ be the set of member snapshots and $n_e$ the number of members containing edge $e$.
- **B (strict majority):** keep $e$ if $2n_e>|B|$ (`:114`). Weight = mean over present: $w_e=\frac{1}{n_e}\sum_{t\in B: e\in G_t} w_{e,t}$ (`:117`).
  - The filter has two parts:
    - During greedy merging, a join that has passed every other check is **rejected (`accept_rejected`) if the joined group's strict-majority edge set would be empty** (`compression/global_grouping.py:69-70`; `compression/q75_inputs.py:83-84`; `majority_nonempty`, `compression/global_grouping.py:171-174`). Rejection leaves the groups unchanged, and processing continues down the same ranking.
    - In windows, a clipped 2-member part with an empty majority becomes its two originals (`B_fallback_empty`, `windowing/reconstruction_windows.py:84-85`).
  - B runs only on sbm50 and AS-733 (`compression/q75_inputs.py:36`).
  - With 2 members B keeps the intersection; with 3 members it keeps edges present in at least 2.
- **C (union, mean over present):** keep every edge in $\bigcup_{t\in B}G_t$, with $w_e=\frac{1}{n_e}\sum w_{e,t}$ (`compression/global_grouping.py:145-149`).
- **D (union, time average):** the same edges as C, with $w_e=\frac{1}{|B|}\sum_{t\in B} w_{e,t}$, absent counted as 0 (`compression/global_grouping.py:152-156`).
- A size-1 group returns the original graph unchanged in every method (`:101-102,146-147,153-154`).

**Normalisation before EvolveGCN.**
- `tu.normalize_adj` is applied to the **weighted** adjacency:
$$\hat A=D^{-1/2}(I+W)D^{-1/2},\qquad D_{ii}=\sum_j (I+W)_{ij}$$
  This is the row sum, and it uses $d_i$ and $d_j$ from the same row-sum vector (`original/taskers_utils.py:142-167`). Called from `windowing/reconstruction_windows.py:117` (compressed runs) and `data/snapshots.py:76` (baseline).
- Features are a one-hot of **binary** out-degree (`bincount` of the source column, weights ignored, self-loops counted) at the width chosen for the run. In compressed runs larger degrees raise an error instead of being clamped (`windowing/reconstruction_windows.py:100-106,109-119`).
- In compressed runs every item, originals included, is encoded at the same width W (`windowing/reconstruction_windows.py:122-127,130-142`).

### B.0 The γ parameter

**There is no tunable γ in the final pipeline.**
- The final fusion formulas have fixed constants:
  - mult = S_P · J_V^0.5, an exponent of exactly 0.5;
  - add uses weights 0.8 and 0.2;
  - soft uses 0.5.

  Source: `scripts/similarity_fusion.py:61-63`, `scripts/q75_compression.py:43-44`.
- A parameter named γ existed only in the **superseded** churn-aware experiment of 2026-11-16 (`experiments/churn_aware/scores.py:9,25,88-91`, not in the repository). There, fused = S_P · J_V^γ with γ ∈ {0.5, 1, 2}, default γ = 1.0.
- **If the report mentions γ for the final method:**
  - the multiplicative fusion corresponds to γ = 0.5, fixed and not tuned;
  - the additive and soft fusions have no γ.
- The γ sweep and its results (`results/churn_aware/`) are superseded and must not be reported as final.

### B.1 LaTeX-ready block

```latex
\begin{align}
P_t &= V_t \cap V_{t+1}, \qquad
c_v = \tfrac{1}{2}\Bigl(1+\frac{z_t(v)^\top z_{t+1}(v)}{\lVert z_t(v)\rVert\,\lVert z_{t+1}(v)\rVert}\Bigr), \quad v\in P_t\\
S_P^{\mathrm{mean}} &= \frac{1}{|P_t|}\sum_{v\in P_t} c_v, \qquad
S_P^{\mathrm{b32}} = \frac{1}{k_t}\sum_{i=1}^{k_t} c_{(i)}, \quad k_t=\max\bigl(1,\lceil 0.32\,|P_t|\rceil\bigr)\\
J_V &= \frac{|V_t\cap V_{t+1}|}{|V_t\cup V_{t+1}|}\\
s^{\mathrm{mult}} &= S_P\sqrt{J_V}, \qquad
s^{\mathrm{add}} = 0.8\,S_P + 0.2\,J_V, \qquad
s^{\mathrm{soft}} = S_P\bigl(1-0.5\,(1-J_V)\bigr)\\
\theta &= Q_{0.75}\bigl(\{s_t : (t,t+1)\ \text{both in the training region},\ |P_t|>0\}\bigr)\quad\text{(linear interpolation)}\\
w^{B}_e &= \frac{1}{n_e}\sum_{t\in\mathcal B:\,e\in E_t} w_{e,t}\ \text{ if } 2n_e>|\mathcal B|,\qquad
w^{C}_e = \frac{1}{n_e}\sum_{t\in\mathcal B:\,e\in E_t} w_{e,t},\qquad
w^{D}_e = \frac{1}{|\mathcal B|}\sum_{t\in\mathcal B} w_{e,t}
\end{align}
```
Here $\mathcal B$ is the set of member snapshots of a group, $n_e$ the number of members containing edge $e$, and C and D keep every edge of $\bigcup_{t\in\mathcal B} E_t$. The rounding of $k_t$ is an exact integer ceiling.

---

## C. Grouping and windowing

**Split regions** (`outputs_v2/q75_compression/dataset_checks.json` `regions`; rule in `compression/q75_inputs.py:50-53`):

| dataset | T | train region | val region | test region | train idx | val idx | test idx (targets idx+1) |
|---|---|---|---|---|---|---|---|
| bitcoinotc | 138 | 0–94 | 95–108 | 109–137 | 10–94 | 95–108 | 109–136 |
| bitcoinalpha | 137 | 0–94 | 95–107 | 108–136 | 10–94 | 95–107 | 108–135 |
| uc_irv_mess | 89 | 0–61 | 62–70 | 71–88 | 10–61 | 62–70 | 71–87 |
| autonomous_syst | 100 | 0–68 | 69–78 | 79–99 | O: 5–68, H: 10–68 | 69–78 | 79–98 |
| sbm50 | 50 | 0–33 | 34–38 | 39–49 | 5–33 | 34–38 | 39–48 |

- Sample index ranges come from `compute_splits` (`data/dataset_registry.py:106-114`), which I ran read-only.
- The regions are the same for O and H: `scripts/q75_compression.py:137` asserts it.

**Algorithm.** Code: `compression/global_grouping.py:39-79`; windows: `windowing/reconstruction_windows.py:70-97`; `windowing/rolling_windows.py:14-15`.
```
Input: pair scores s_t for t=0..T-2, eligibility e_t (same region, |P_t|>0), training-Q75 θ, region label r(t), K_MAX=3
groups ← {{t} : t=0..T-1}
C ← [t : e_t ∧ isfinite(s_t) ∧ s_t ≥ θ]            # θ from training pairs, applied to train, val and test pairs
sort C by (−s_t, t)                                  # descending score; ties → smaller t first
for t in C:
    A ← group(t); B ← group(t+1)                     # always adjacent, distinct, same region (asserted)
    if |A|+|B| > K_MAX: log cap_exceeded; continue
    if method == B and StrictMajority(A∪B) == ∅: log accept_rejected; continue
    merge A and B                                    # scores never recomputed
return groups (chronological partition, sizes 1..3, never crossing a region)

For each sample idx in train ∪ val ∪ test (window [idx−h, idx], target idx+1, h = num_hist_steps):
  for each group g that intersects the window, in time order:
      [s,e] ← g ∩ [idx−h, idx]
      if s == e:            ORIGINAL G_s           (singleton | clipped_to_1)
      elif [s,e] == g:      precomputed complete supersnapshot R(g)
      elif method == B and StrictMajority(G_s..G_e) == ∅: ORIGINAL G_s, …, G_e   (B_fallback_empty)
      else:                 R(G_s..G_e) rebuilt from the in-window originals only    (clipped_to_2)
  label ← original edges of G_{idx+1} (never compressed)
```
- Pair t is eligible only if `merge_eligible` holds, the score is finite, and score ≥ θ (`compression/global_grouping.py:56`). A pair whose snapshots are in different regions raises an error (`:60-61`). `validate_groups` checks that the groups partition the timeline, sizes are 1–3, and no group spans two regions (`:82-90`).
- K_MAX = 3 (`compression/global_grouping.py:26`; also `compression/merging.py`).
- The same rule applies to train, validation **and** test windows (`run_experiments.py:5-6,112`). The old train-only path (compressed training, original validation/test) is removed (`models/trainer.py:64-77`).
- No window ever contains an empty item:
  - B: complete groups cannot be empty, because of `accept`; clipped 2-member parts with an empty majority fall back to originals.
  - C/D: a union is never empty unless all of its members are empty.
  - `weight_checks.csv` `empty` counts empty B-type majority votes built inside `q75_compression.py`, which uses majority vote for everything: bitcoinotc 8, bitcoinalpha 4, others 0. Those diagnostic majority votes are not the C/D inputs used in training.
- **Compression definitions:**
  - `global_compression_pct = 100·(1 − |groups| / T)` over the whole timeline (`run_experiments.py:162`).
  - `compression_stats.csv` `compression_pct` is computed **per region**: 100·(1 − groups in region / snapshots in region) (`scripts/q75_compression.py:190-199`).
  - `effective_{train,val,test}.effective_compression_pct = 100·(1 − Σ_windows items / (n_windows·(h+1)))` (`run_experiments.py:94-98,163-166`). W is constant, so this equals the mean over windows of 1 − items/(h+1).
  - `window_stats.csv` uses the same formula (`scripts/q75_compression.py:240-243`).

---

## D. Downstream model comparison: input widths and parameter counts

**Width rules.**
- Baseline width = `store.max_deg` = 1 + the largest binary out-degree in any original snapshot, over all T (`data/snapshots.py:53-57`).
- C/D width = max(original, 1 + largest out-degree of any C/D item that starts in the **train region**), taken over all six configurations and both variants. It is one width per dataset, shared by C and D (`compression/q75_inputs.py:109-132`). Validation and test degrees are only checked against this width (`CD_heldout_fits`, `:132,147-149`).
- B width = the original width (`:133-140`).

`outputs_v2/q75_runs/feature_widths.json`. I checked these against every validation result JSON (`feats_per_node`, `num_parameters`). All 242 runs match.

| dataset | variant | baseline width | C/D width | B width | params baseline (= B) | params C/D | `B_fits` | `CD_heldout_fits` |
|---|---|---|---|---|---|---|---|---|
| bitcoinotc | O | 145 | 145 | – | 365,597 | 365,597 | – | true |
| bitcoinotc | H | 145 | 145 | – | 183,960 | 183,960 | – | true |
| bitcoinalpha | O | 67 | **86** | – | 235,103 | **260,164** | – | true |
| bitcoinalpha | H | 67 | **86** | – | 75,753 | **97,014** | – | true |
| uc_irv_mess | O | 167 | **192** | – | 354,703 | **418,578** | – | true |
| uc_irv_mess | H | 167 | **192** | – | 354,703 | **418,578** | – | true |
| autonomous_syst | O | 691 | 691 | 691 | 2,963,829 | 2,963,829 | true | true |
| autonomous_syst | H | 691 | 691 | 691 | 3,669,789 | 3,669,789 | true | true |
| sbm50 | O | 162 | 162 | 162 | 276,062 | 276,062 | true | true |
| sbm50 | H | 162 | 162 | 162 | 225,378 | 225,378 | true | true |

- `CD_widened` is true only for bitcoinalpha (+19 columns, max train-region C/D out-degree 85) and uc_irv_mess (+25, max 191).
- **Consequence:** on these two datasets the C/D models have more parameters than the baselines: O +10.7% and H +28.1% on bitcoinalpha, and +18.0% on uc_irv_mess for both variants. The first EGCN layer's weight matrix and its evolving-weight cell grow with the input width (`models/trainer.py:34-40`; `models/egcn_o.py`/`egcn_h.py` GRCU `in_feats`).
- The original snapshots inside compressed histories are encoded at the wider width too, with unused high-degree columns. C/D versus baseline is therefore not parameter-matched on these two datasets. B is parameter-matched.
- Per-configuration maximum degrees are in `CD_max_out_degree_per_sim`.
- All parameter counts are taken from the run JSONs or `feature_widths.json` `parameters` (`run_experiments.py:124-129` uses `torch.manual_seed(0)` and `build_model`).

**Merged configs** from `data.dataset_registry.load_config` (run read-only). Common to all runs:
- `eval_after_epochs = 5`
- `early_stop_patience = 50`
- `negative_mult_test = 100`, unused because `eval_all_edges = True` everywhere
- `smart_neg_sampling = True`
- `adj_mat_time_window = 1`
- `use_1_hot_node_feats = True`
- `target_measure = MAP`
- `steps_accum_gradients = 1`
- dev_prop 0.10

| dataset | var | h (num_hist_steps) | lr | num_epochs (cap) | neg_mult_train | class_weights | layer_1 = layer_2 feats | lstm_l1 feats | cls_feats | train_prop |
|---|---|---|---|---|---|---|---|---|---|---|
| bitcoinotc | O | 10 | 0.01 | 500 | 100 | [0.05, 0.95] | 100 | 100 | 400 | 0.70 |
| bitcoinotc | H | 10 | 0.005 | 500 | 100 | [0.05, 0.95] | 33 | 107 | 400 | 0.70 |
| bitcoinalpha | O | 10 | 0.005 | 500 | 100 | [0.05, 0.95] | 100 | 100 | 400 | 0.70 |
| bitcoinalpha | H | 10 | 0.005 | 500 | 100 | [0.1, 0.9] | 50 | 50 | 100 | 0.70 |
| uc_irv_mess | O | 10 | 0.001 | 1000 | 50 | [0.1, 0.9] | 100 | 100 | 100 | 0.71 |
| uc_irv_mess | H | 10 | 0.001 | 1000 | 50 | [0.1, 0.9] | 100 | 50 | 100 | 0.71 |
| autonomous_syst | O | **5** | 0.011 | 1000 | 100 | [0.1, 0.9] | 30 | 30 | 100 | 0.70 |
| autonomous_syst | H | **10** | 0.005 | 1000 | 100 | [0.1, 0.9] | 171 | 37 | 113 | 0.70 |
| sbm50 | O | 5 | 0.005 | 100 | 50 | [0.15, 0.85] | 51 | 157 | 565 | 0.70 |
| sbm50 | H | 5 | 0.01 | 100 | 50 | [0.1, 0.9] | 50 | 50 | 100 | 0.70 |

- `layer_2_feats` is forced equal to layer_1 (`data/dataset_registry.py:34-37`). The GCN activation is RReLU (`models/trainer.py:38`). Adam is used separately for the GCN and the classifier at the config lr (`models/trainer.py:170-171`).
- **Evaluation cadence, from all 242 validation JSON curves:**
  - Validation evaluation runs every epoch from epoch index 6 on: `e > eval_after_epochs` and `(e+1) % eval_every == 0` with `eval_every = 1` (`models/trainer.py:184`; `run_experiments.py:285,330`).
  - Training stops once `stale > patience` (`models/trainer.py:195`), i.e. `epochs_run = best_epoch + 52`.
  - The only exceptions are 27 sbm50 runs that hit the 100-epoch cap.
  - No runs overrode `--epochs` or `--patience`; nothing differs in the result JSONs.

**Upstream defects and patches** (`ORIGINAL_CONFIG_AUDIT.md:64-78`) that matter for the final pipeline:
- The OTC YAMLs say `data: bitcoinalpha`. This is overridden to `bitcoinotc` (`configs/datasets/bitcoinotc.yaml`).
- A literal tab in the OTC-H YAML breaks parsing; tabs are stripped on load (`data/dataset_registry.py:30-31`).
- Upstream early stopping actually tracked class-1 F1. Here selection uses validation MAP.
- `pad_with_last_val` hardcoded `'cuda'`; it now uses the tensor's device (EGCN-H).
- `layer_2_feats` in the YAML has no effect.
- MRR was reimplemented, and `yaml.safe_load` is used.
- Upstream evaluation runs in train mode, so RReLU is stochastic at evaluation. This is kept, with a fixed RNG.
- AS-733 has different h for O (5) and H (10) (`ORIGINAL_CONFIG_AUDIT.md:32-36`).

### D.2 Evaluation protocol

- **Checkpoint selection:**
  - The best **validation MAP** is selected with a strict `val_map > best_map` (`models/trainer.py:189`). Ties keep the **earliest** epoch.
  - The best state is copied and saved with `best_epoch` (`:191-206`).
  - The reported `val_map`/`val_mrr` are recomputed from the restored best state (`:207`).
  - The validation stage runs with `evaluate_test=False`, and the test fields are removed (`run_experiments.py:152-154`).
- **Test stage:**
  - `cmd_test` (`run_experiments.py:175-194`) rebuilds the same groups, histories and width, then calls `evaluate_checkpoint`. That function restores the saved parameters and scores the test split once (`models/trainer.py:226-238`).
  - Test windows are compressed in the same way as training windows.
  - Test JSONs exist only for sbm50 and autonomous_syst: uncompressed, B_mult_b32, C_mult_b32, D_mult_b32 and D_soft_mean × O/H × seeds 1234/1235/1236 (`outputs_v2/q75_runs/results/test/`).
- **Candidates:**
  - All five datasets use `eval_all_edges = True`, so every target is scored over **all N² ordered pairs, self-pairs included** (`models/trainer.py:135-139`; `evaluation/link_prediction.py:42-53`).
  - The positives are the edges of the original $G_{idx+1}$. Pairs already present in the history are not excluded.
  - Scores are logit margins `logit1 − logit0` (`evaluation/link_prediction.py:52`).
- **MAP:**
  - Average precision per target snapshot (`evaluation/metrics.py:10-22`), equivalent to sklearn `average_precision_score`. Tied scores are grouped into one threshold step (`:17-18`).
  - NaN if a target has no positives.
  - The reported MAP is the `nanmean` over target snapshots (`models/trainer.py:150,153`).
- **MRR:**
  - Computed for each source row that has at least one true edge (`evaluation/metrics.py:25-49`). Candidates are first shuffled with a fixed `manual_seed(0)` permutation and then stably sorted by score, so ties get arbitrary but fixed ranks, not averaged ranks (`:34-36`).
  - Per row: mean of 1/rank over its true edges. Then the mean over rows, then the mean over target snapshots.
- **Negatives in training:**
  - "Smart" sampling: sources come from the true-edge sources; targets come from the nodes active anywhere in the **original** window (`data/snapshots.py:94-97`; `evaluation/link_prediction.py:8-31`).
  - The number of negatives is `true × negative_mult_training`, using a generator seeded from `hash((seed, epoch, idx))` (`models/trainer.py:97-101,112`). These are tuples of integers, so the hash does not depend on PYTHONHASHSEED.
  - Loss: upstream weighted cross-entropy with `class_weights` (`original/Cross_Entropy.py:4-49`).
- **Determinism:**
  - Model seed: `torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)` (`models/trainer.py:163`).
  - Evaluation forks the RNG and seeds it with `EVAL_NEG_SEED = 20240101`, so RReLU noise is identical at every evaluation (`:31,130-131`).
  - No cuDNN or deterministic-algorithm flags are set, and GPU sparse matmuls are non-deterministic. Reruns can therefore differ at the float-rounding level. **I did not test bit-reproducibility.**
- **Seeds:**
  - Default `SEEDS = [1234]` (`run_experiments.py:58`). All six configurations × all methods were run with 1234.
  - Seeds 1235 and 1236 were added by `outputs_v2/q75_runs/overnight/run_queue.sh:8-11` for these:
    - baselines, all five datasets
    - C `mult_b32`, all five datasets
    - D `soft_mean` and `mult_b32`, all five datasets
    - B `mult_b32`, sbm50; AS-733 B `mult_b32` also has 1235 and 1236
  - The 242 validation JSONs confirm this.

---

## E. Verified experimental results

Every number below was generated by `scripts/aggregate_results.py`, `scripts/edge_agreement.py`, `scripts/similarity_over_time.py` or `scripts/dataset_stats.py` from the saved outputs. The generated tables are byte-identical to those built in a fresh clone with a clean environment. Mean ± sample standard deviation (ddof = 1) over seeds 1234, 1235 and 1236 unless stated. Percent changes are computed on seed means.

**Compression measures used in the tables:**
- *Whole-sequence reduction* = 1 − (number of global groups)/T.
- *Region reduction* is the same quantity inside the train, validation or test snapshot region.
- *Window reduction* (test-window / effective compression) = 1 − (history items)/(h+1), averaged over that split's samples. It is the reduction the model actually sees.

**Scope of the result files: 242 validation runs and 60 test evaluations, all in the final scope.**
- The workspace's earlier summary `all_experiments_master.csv` (2026-11-26) lists 234 validation runs.
- The 8 additional runs are Method B, mult_b32, seeds 1235 and 1236, on AS-733 and SBM50 × EvolveGCN-O/H. They were trained on 2026-12-02 for the test tables.
- They supply the 3-seed B arm of Table 1 and Table S5 and of Table S4(c), so they **belong to the final reported experiments**.
- They use the identical pipeline, groups and settings.

### Figure 1: methodology framework (no numbers; verified stage order)
1. Snapshots, with the original EvolveGCN loaders and splits.
2. Full-sequence BGRL per dataset: all T snapshots, one-hot node identity input (§A).
3. Frozen online-encoder embeddings.
4. Persistent-node cosine with mean or bottom-32% pooling, and node-set Jaccard.
5. mult, add and soft fusion.
6. θ = Q75 of the training-region pair scores, applied to **all** regions.
7. Global greedy grouping (descending score, |group| ≤ 3, split-bounded).
8. Supersnapshot reconstruction B, C or D.
9. Rolling windows clipped from the global groups. The target is never compressed.
10. EvolveGCN-O/H. The checkpoint is chosen on validation MAP; MAP and MRR are computed over all N² candidate pairs.

**Coverage:**
- Validation: all five datasets. Test: AS-733 and SBM50 only.
- Method B: AS-733 and SBM50 only.

### Figure 2: similarity over time (`results/figures/similarity_over_time.*`, configuration mult_b32) [regenerated]
| Dataset | Pairs | θ mult_b32 | S_P (b32) mean ± sd | J_V mean ± sd | mult_b32 score mean ± sd | Pairs merged | Groups / T | Sequence reduction |
|---|---|---|---|---|---|---|---|---|
| AS-733 | 99 | 0.995908 | 0.9984 ± 0.0006 | 0.9919 ± 0.0047 | 0.9944 ± 0.0026 | 24 | 76 / 100 | 24.00% |
| Bitcoin-OTC | 137 | 0.331471 | 0.6375 ± 0.0482 | 0.2270 ± 0.0520 | 0.3014 ± 0.0411 | 26 | 112 / 138 | 18.84% |

### Figure 3: node overlap and persistent-node statistics (`reference/node_overlap/summary.csv`) [record]
Pairs that cross a region boundary are excluded. Over all pairs, mean J_V is 0.3183 for UCI-Message and 0.9919 for AS-733 (`pairs_six_methods.csv`).

| Dataset | Region | Pairs | Persistent |P_t| mean (min–max) | Arriving mean | Departing mean | J_V mean (min–max) |
|---|---|---|---|---|---|---|
| SBM50 | train | 33 | 1000.0 (1000–1000) | 0.0 | 0.0 | 1.000 (1.000–1.000) |
| SBM50 | val | 4 | 1000.0 (1000–1000) | 0.0 | 0.0 | 1.000 (1.000–1.000) |
| SBM50 | test | 10 | 1000.0 (1000–1000) | 0.0 | 0.0 | 1.000 (1.000–1.000) |
| Bitcoin-OTC | train | 94 | 73.0 (8–219) | 116.6 | 115.7 | 0.243 (0.158–0.367) |
| Bitcoin-OTC | val | 13 | 37.2 (21–61) | 58.5 | 64.2 | 0.232 (0.172–0.277) |
| Bitcoin-OTC | test | 28 | 10.2 (2–22) | 23.1 | 25.3 | 0.171 (0.080–0.296) |
| Bitcoin-Alpha | train | 94 | 56.1 (7–221) | 83.4 | 82.6 | 0.252 (0.151–0.338) |
| Bitcoin-Alpha | val | 12 | 31.4 (19–48) | 42.7 | 47.2 | 0.260 (0.197–0.330) |
| Bitcoin-Alpha | test | 28 | 5.0 (1–12) | 10.8 | 12.3 | 0.177 (0.059–0.348) |
| UCI-Message | train | 61 | 134.7 (0–423) | 96.6 | 94.6 | 0.343 (0.000–0.546) |
| UCI-Message | val | 8 | 41.1 (28–62) | 41.5 | 42.5 | 0.324 (0.258–0.422) |
| UCI-Message | test | 17 | 21.1 (4–34) | 33.6 | 35.2 | 0.233 (0.057–0.354) |
| AS-733 | train | 68 | 3132.0 (2932–3247) | 15.0 | 11.4 | 0.992 (0.963–0.997) |
| AS-733 | val | 9 | 3261.9 (3247–3281) | 11.4 | 8.4 | 0.994 (0.991–0.996) |
| AS-733 | test | 20 | 3315.9 (3288–3349) | 14.7 | 10.8 | 0.992 (0.989–0.996) |

### Table 1: AS-733 test results (`results/tables/test_summary.csv`) [record; aggregation regenerated]
| Model | Arm | Seeds | Test MAP | Test MRR | ΔMAP vs base | ΔMRR vs base | Seeds MAP > base | Test-window reduction | Whole-sequence reduction | Per-seed MAP (1234/1235/1236) | Per-seed MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EvolveGCN-O | Uncompressed | 3 | 0.1770 ± 0.0347 | 0.3536 ± 0.0628 | — | — | — | 0.0% | 0.0% | 0.1642 / 0.1506 / 0.2164 | 0.3663 / 0.2853 / 0.4090 |
| EvolveGCN-O | B + mult_b32 | 3 | 0.2074 ± 0.0200 | 0.4187 ± 0.0293 | +17.1% | +18.4% | 2/3 | 20.8% | 24.0% | 0.2267 / 0.1867 / 0.2087 | 0.4452 / 0.4238 / 0.3873 |
| EvolveGCN-O | C + mult_b32 | 3 | 0.1950 ± 0.0192 | 0.3827 ± 0.0280 | +10.1% | +8.2% | 2/3 | 20.8% | 24.0% | 0.2092 / 0.2027 / 0.1731 | 0.3950 / 0.3506 / 0.4024 |
| EvolveGCN-O | D + mult_b32 | 3 | 0.1822 ± 0.0321 | 0.4326 ± 0.0293 | +2.9% | +22.4% | 1/3 | 20.8% | 24.0% | 0.1451 / 0.2002 / 0.2012 | 0.4080 / 0.4248 / 0.4651 |
| EvolveGCN-O | D + soft_mean | 3 | 0.2192 ± 0.0035 | 0.4262 ± 0.0149 | +23.8% | +20.5% | 3/3 | 20.8% | 24.0% | 0.2188 / 0.2160 / 0.2229 | 0.4204 / 0.4151 / 0.4431 |
| EvolveGCN-H | Uncompressed | 3 | 0.1594 ± 0.0457 | 0.3384 ± 0.0290 | — | — | — | 0.0% | 0.0% | 0.1196 / 0.2092 / 0.1492 | 0.3087 / 0.3398 / 0.3666 |
| EvolveGCN-H | B + mult_b32 | 3 | 0.2079 ± 0.1024 | 0.3960 ± 0.0528 | +30.5% | +17.1% | 2/3 | 23.2% | 24.0% | 0.3009 / 0.2245 / 0.0982 | 0.4570 / 0.3652 / 0.3660 |
| EvolveGCN-H | C + mult_b32 | 3 | 0.1929 ± 0.0368 | 0.4210 ± 0.0465 | +21.1% | +24.4% | 2/3 | 23.2% | 24.0% | 0.1952 / 0.1550 / 0.2286 | 0.4166 / 0.3769 / 0.4696 |
| EvolveGCN-H | D + mult_b32 | 3 | 0.2199 ± 0.0535 | 0.3800 ± 0.0972 | +38.0% | +12.3% | 2/3 | 23.2% | 24.0% | 0.2793 / 0.1756 / 0.2048 | 0.4390 / 0.2679 / 0.4332 |
| EvolveGCN-H | D + soft_mean | 3 | 0.1645 ± 0.0737 | 0.3149 ± 0.0665 | +3.2% | -6.9% | 1/3 | 23.2% | 24.0% | 0.2137 / 0.2000 / 0.0797 | 0.3352 / 0.3689 / 0.2407 |

- All arms use the same global groups (mult_b32 or soft_mean), which give a whole-sequence reduction of 24.0%.
- The test-window reduction differs by model because the history length differs: EvolveGCN-O uses h = 5 and EvolveGCN-H uses h = 10.
- The B groups are identical to the C/D groups (§A.4).
- Single seeds vary widely. EvolveGCN-H B seed 1236 scores test MAP 0.0982, and EvolveGCN-H D + soft_mean seed 1236 scores 0.0797.

### Table S1: dataset statistics (`results/tables/dataset_stats.csv`) [regenerated]
| Dataset | #Snapshots | #Nodes (total) | #Nodes ever active | #Edges (total, temporal) | #Unique edges (u,v) | Avg nodes / snapshot | Avg edges / snapshot | Node features | Persistent nodes / pair (mean ± std) | % of V_t persisting | Node Jaccard (mean ± std) | Node Jaccard (min / max) | #Empty snapshots |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SBM50 | 50 | 1000 | 1000 | 4870863 | 130415 | 1000.0 | 97417.3 | 1-hot out-degree (dim 162) | 1000.0 ± 0.0 | 100.0% | 1.000 ± 0.000 | 1.000 / 1.000 | 0 |
| Bitcoin-OTC | 138 | 5881 | 5881 | 47424 | 42984 | 146.8 | 343.7 | 1-hot out-degree (dim 145) | 56.3 ± 41.6 | 37.4% | 0.227 ± 0.052 | 0.080 / 0.367 | 0 |
| Bitcoin-Alpha | 137 | 3783 | 3783 | 31792 | 28248 | 106.7 | 232.1 | 1-hot out-degree (dim 67) | 43.1 ± 34.6 | 39.5% | 0.238 ± 0.057 | 0.059 / 0.348 | 0 |
| UCI-Message | 89 | 1899 | 1899 | 119670 | 27676 | 178.2 | 505.6 | 1-hot out-degree (dim 167) | 102.1 ± 115.2 | 47.4% | 0.318 ± 0.129 | 0.000 / 0.546 | 0 |
| AS-733 | 100 | 7716 | 3569 | 2335784 | 15592 | 3196.3 | 11678.9 | 1-hot out-degree (dim 691) | 3183.5 ± 102.2 | 99.7% | 0.992 ± 0.005 | 0.963 / 0.997 | 0 |

**Correction for the S1 "Edge features" column.** That column is a hand-written label in `scripts/dataset_stats.py`, not a computed value. It says UCI-Message, AS-733 and SBM50 are "unweighted, all 1". The verified coalesced weights fed to EvolveGCN (§B) are different:
- UCI-Message: message counts, 1–95.
- AS-733: constant 2.0, because each edge is stored in both directions and coalesced.
- SBM50: 1.0.

**No dataset has real node features.** EvolveGCN uses a one-hot of binary out-degree; BGRL uses a one-hot node identity.

### Table S2: hyperparameters (`results/tables/hyperparameters.csv`, loaded by `load_config`) [regenerated]
| dataset | variant | num_hist_steps | window_W | learning_rate | num_epochs | early_stop_patience | layer_1_feats | lstm_l1_feats | cls_feats | k_top_grcu | class_weights | negative_mult_training | train_proportion | dev_proportion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bitcoin-OTC | EvolveGCN-O | 10 | 11 | 0.01 | 500 | 50 | 100 | 100 | 400 | 200 | [0.05, 0.95] | 100 | 0.7 | 0.1 |
| Bitcoin-OTC | EvolveGCN-H | 10 | 11 | 0.005 | 500 | 50 | 33 | 107 | 400 | 200 | [0.05, 0.95] | 100 | 0.7 | 0.1 |
| Bitcoin-Alpha | EvolveGCN-O | 10 | 11 | 0.005 | 500 | 50 | 100 | 100 | 400 | 200 | [0.05, 0.95] | 100 | 0.7 | 0.1 |
| Bitcoin-Alpha | EvolveGCN-H | 10 | 11 | 0.005 | 500 | 50 | 50 | 50 | 100 | 200 | [0.1, 0.9] | 100 | 0.7 | 0.1 |
| UCI-Message | EvolveGCN-O | 10 | 11 | 0.001 | 1000 | 50 | 100 | 100 | 100 | 200 | [0.1, 0.9] | 50 | 0.71 | 0.1 |
| UCI-Message | EvolveGCN-H | 10 | 11 | 0.001 | 1000 | 50 | 100 | 50 | 100 | 200 | [0.1, 0.9] | 50 | 0.71 | 0.1 |
| SBM50 | EvolveGCN-O | 5 | 6 | 0.005 | 100 | 50 | 51 | 157 | 565 | 200 | [0.15, 0.85] | 50 | 0.7 | 0.1 |
| SBM50 | EvolveGCN-H | 5 | 6 | 0.01 | 100 | 50 | 50 | 50 | 100 | 200 | [0.1, 0.9] | 50 | 0.7 | 0.1 |
| AS-733 | EvolveGCN-O | 5 | 6 | 0.011 | 1000 | 50 | 30 | 30 | 100 | 200 | [0.1, 0.9] | 100 | 0.7 | 0.1 |
| AS-733 | EvolveGCN-H | 10 | 11 | 0.005 | 1000 | 50 | 171 | 37 | 113 | 200 | [0.1, 0.9] | 100 | 0.7 | 0.1 |

**Common to every run:**
- Adam optimizer, separate for the GCN and the classifier.
- `adj_mat_time_window` = 1, smart negative sampling, `eval_all_edges` = True (scoring over all N² pairs).
- Validation every epoch after epoch index 5, with patience 50 measured in epochs.
- One-hot out-degree features.

The BGRL hyperparameters are in §A.3.

### Table S3: uncompressed baseline vs published EvolveGCN (`results/tables/baseline_vs_published.csv`) [record]
| Dataset | Model | Val MAP (3 seeds) | Val MRR | Test MAP (3 seeds) | Test MRR | Published test MAP | Published test MRR |
|---|---|---|---|---|---|---|---|
| Bitcoin-OTC | EvolveGCN-O | 0.0010 ± 0.0005 | 0.0716 ± 0.0061 | [not run] | [not run] | 0.0028 | 0.0968 |
| Bitcoin-OTC | EvolveGCN-H | 0.0020 ± 0.0006 | 0.0841 ± 0.0040 | [not run] | [not run] | 0.0026 | 0.0690 |
| Bitcoin-Alpha | EvolveGCN-O | 0.0027 ± 0.0011 | 0.0721 ± 0.0090 | [not run] | [not run] | 0.0036 | 0.1185 |
| Bitcoin-Alpha | EvolveGCN-H | 0.0029 ± 0.0005 | 0.0793 ± 0.0123 | [not run] | [not run] | 0.0049 | 0.1104 |
| UCI-Message | EvolveGCN-O | 0.0184 ± 0.0020 | 0.1005 ± 0.0171 | [not run] | [not run] | 0.0270 | 0.1379 |
| UCI-Message | EvolveGCN-H | 0.0164 ± 0.0033 | 0.1030 ± 0.0026 | [not run] | [not run] | 0.0126 | 0.0899 |
| SBM50 | EvolveGCN-O | 0.2032 ± 0.0028 | 0.0142 ± 0.0004 | 0.1924 ± 0.0096 | 0.0133 ± 0.0014 | 0.1989 | 0.0138 |
| SBM50 | EvolveGCN-H | 0.2022 ± 0.0007 | 0.0142 ± 0.0001 | 0.1886 ± 0.0037 | 0.0130 ± 0.0010 | 0.1947 | 0.0141 |
| AS-733 | EvolveGCN-O | 0.1989 ± 0.0316 | 0.3810 ± 0.0727 | 0.1770 ± 0.0347 | 0.3536 ± 0.0628 | 0.1139 | 0.2746 |
| AS-733 | EvolveGCN-H | 0.1889 ± 0.0512 | 0.3801 ± 0.0306 | 0.1594 ± 0.0457 | 0.3384 ± 0.0290 | 0.1534 | 0.3632 |

**The published values are not a controlled comparison.** They come from Pareja et al. (2020), Table 2, which reports test values under a different protocol: the original model selection used class-1 F1, and library versions and seeds differ (`docs/original_config_audit.md` §6). The baseline was **not** tested on Bitcoin-OTC, Bitcoin-Alpha or UCI-Message.

### Table S4: validation performance changes
**(a) Three-seed shortlist vs the uncompressed baseline** (`results/tables/multiseed_shortlist_summary.csv`) [record]. Δ is paired by seed. "Seeds > base" counts the seeds whose run beat the same-seed baseline.

| Dataset | Model | Config | Val MAP | Baseline val MAP | ΔMAP % | Seeds MAP>base | Val MRR | Baseline val MRR | ΔMRR % | Seeds MRR>base | Whole-seq. reduction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bitcoin-OTC | EvolveGCN-O | C+mult_b32 | 0.0023 ± 0.0010 | 0.0010 ± 0.0005 | +135.5% | 2/3 | 0.0765 ± 0.0104 | 0.0716 ± 0.0061 | +6.9% | 2/3 | 18.8% |
| Bitcoin-OTC | EvolveGCN-O | D+soft_mean | 0.0016 ± 0.0005 | 0.0010 ± 0.0005 | +61.6% | 2/3 | 0.0843 ± 0.0017 | 0.0716 ± 0.0061 | +17.9% | 3/3 | 18.8% |
| Bitcoin-OTC | EvolveGCN-O | D+mult_b32 | 0.0015 ± 0.0008 | 0.0010 ± 0.0005 | +54.9% | 2/3 | 0.0586 ± 0.0250 | 0.0716 ± 0.0061 | -18.1% | 1/3 | 18.8% |
| Bitcoin-OTC | EvolveGCN-H | C+mult_b32 | 0.0020 ± 0.0003 | 0.0020 ± 0.0006 | +0.4% | 1/3 | 0.0857 ± 0.0118 | 0.0841 ± 0.0040 | +1.9% | 2/3 | 18.8% |
| Bitcoin-OTC | EvolveGCN-H | D+soft_mean | 0.0022 ± 0.0008 | 0.0020 ± 0.0006 | +11.2% | 2/3 | 0.0794 ± 0.0041 | 0.0841 ± 0.0040 | -5.7% | 1/3 | 18.8% |
| Bitcoin-OTC | EvolveGCN-H | D+mult_b32 | 0.0016 ± 0.0002 | 0.0020 ± 0.0006 | -20.5% | 1/3 | 0.0838 ± 0.0063 | 0.0841 ± 0.0040 | -0.4% | 2/3 | 18.8% |
| Bitcoin-Alpha | EvolveGCN-O | C+mult_b32 | 0.0027 ± 0.0010 | 0.0027 ± 0.0011 | -1.4% | 2/3 | 0.0848 ± 0.0128 | 0.0721 ± 0.0090 | +17.5% | 2/3 | 17.5% |
| Bitcoin-Alpha | EvolveGCN-O | D+soft_mean | 0.0034 ± 0.0009 | 0.0027 ± 0.0011 | +24.6% | 2/3 | 0.0794 ± 0.0267 | 0.0721 ± 0.0090 | +10.1% | 2/3 | 16.8% |
| Bitcoin-Alpha | EvolveGCN-O | D+mult_b32 | 0.0026 ± 0.0000 | 0.0027 ± 0.0011 | -3.5% | 2/3 | 0.0816 ± 0.0185 | 0.0721 ± 0.0090 | +13.2% | 1/3 | 17.5% |
| Bitcoin-Alpha | EvolveGCN-H | C+mult_b32 | 0.0031 ± 0.0013 | 0.0029 ± 0.0005 | +7.2% | 2/3 | 0.0927 ± 0.0035 | 0.0793 ± 0.0123 | +16.9% | 2/3 | 17.5% |
| Bitcoin-Alpha | EvolveGCN-H | D+soft_mean | 0.0029 ± 0.0005 | 0.0029 ± 0.0005 | +1.3% | 1/3 | 0.0911 ± 0.0056 | 0.0793 ± 0.0123 | +14.9% | 3/3 | 16.8% |
| Bitcoin-Alpha | EvolveGCN-H | D+mult_b32 | 0.0030 ± 0.0007 | 0.0029 ± 0.0005 | +4.3% | 2/3 | 0.0902 ± 0.0086 | 0.0793 ± 0.0123 | +13.7% | 2/3 | 17.5% |
| UCI-Message | EvolveGCN-O | C+mult_b32 | 0.0161 ± 0.0013 | 0.0184 ± 0.0020 | -12.4% | 0/3 | 0.0900 ± 0.0121 | 0.1005 ± 0.0171 | -10.5% | 1/3 | 13.5% |
| UCI-Message | EvolveGCN-O | D+soft_mean | 0.0171 ± 0.0007 | 0.0184 ± 0.0020 | -7.0% | 1/3 | 0.0911 ± 0.0062 | 0.1005 ± 0.0171 | -9.4% | 1/3 | 13.5% |
| UCI-Message | EvolveGCN-O | D+mult_b32 | 0.0163 ± 0.0007 | 0.0184 ± 0.0020 | -11.6% | 1/3 | 0.0968 ± 0.0035 | 0.1005 ± 0.0171 | -3.7% | 2/3 | 13.5% |
| UCI-Message | EvolveGCN-H | C+mult_b32 | 0.0148 ± 0.0024 | 0.0164 ± 0.0033 | -9.6% | 1/3 | 0.0889 ± 0.0062 | 0.1030 ± 0.0026 | -13.6% | 0/3 | 13.5% |
| UCI-Message | EvolveGCN-H | D+soft_mean | 0.0154 ± 0.0029 | 0.0164 ± 0.0033 | -6.0% | 1/3 | 0.0888 ± 0.0064 | 0.1030 ± 0.0026 | -13.8% | 0/3 | 13.5% |
| UCI-Message | EvolveGCN-H | D+mult_b32 | 0.0159 ± 0.0017 | 0.0164 ± 0.0033 | -2.9% | 1/3 | 0.0902 ± 0.0142 | 0.1030 ± 0.0026 | -12.4% | 1/3 | 13.5% |
| SBM50 | EvolveGCN-O | C+mult_b32 | 0.2045 ± 0.0032 | 0.2032 ± 0.0028 | +0.6% | 3/3 | 0.0144 ± 0.0005 | 0.0142 ± 0.0004 | +1.4% | 2/3 | 18.0% |
| SBM50 | EvolveGCN-O | D+soft_mean | 0.2012 ± 0.0037 | 0.2032 ± 0.0028 | -1.0% | 1/3 | 0.0140 ± 0.0003 | 0.0142 ± 0.0004 | -1.0% | 1/3 | 26.0% |
| SBM50 | EvolveGCN-O | D+mult_b32 | 0.2028 ± 0.0029 | 0.2032 ± 0.0028 | -0.2% | 0/3 | 0.0143 ± 0.0003 | 0.0142 ± 0.0004 | +0.7% | 1/3 | 18.0% |
| SBM50 | EvolveGCN-H | C+mult_b32 | 0.2008 ± 0.0006 | 0.2022 ± 0.0007 | -0.7% | 0/3 | 0.0143 ± 0.0005 | 0.0142 ± 0.0001 | +0.9% | 1/3 | 18.0% |
| SBM50 | EvolveGCN-H | D+soft_mean | 0.2027 ± 0.0007 | 0.2022 ± 0.0007 | +0.2% | 2/3 | 0.0145 ± 0.0006 | 0.0142 ± 0.0001 | +1.8% | 2/3 | 26.0% |
| SBM50 | EvolveGCN-H | D+mult_b32 | 0.2002 ± 0.0020 | 0.2022 ± 0.0007 | -1.0% | 0/3 | 0.0146 ± 0.0003 | 0.0142 ± 0.0001 | +2.8% | 2/3 | 18.0% |
| AS-733 | EvolveGCN-O | C+mult_b32 | 0.2231 ± 0.0020 | 0.1989 ± 0.0316 | +12.2% | 2/3 | 0.4166 ± 0.0258 | 0.3810 ± 0.0727 | +9.3% | 2/3 | 24.0% |
| AS-733 | EvolveGCN-O | D+soft_mean | 0.2770 ± 0.0119 | 0.1989 ± 0.0316 | +39.3% | 3/3 | 0.4581 ± 0.0095 | 0.3810 ± 0.0727 | +20.2% | 3/3 | 24.0% |
| AS-733 | EvolveGCN-O | D+mult_b32 | 0.2404 ± 0.0217 | 0.1989 ± 0.0316 | +20.9% | 3/3 | 0.4585 ± 0.0347 | 0.3810 ± 0.0727 | +20.3% | 3/3 | 24.0% |
| AS-733 | EvolveGCN-H | C+mult_b32 | 0.2880 ± 0.0727 | 0.1889 ± 0.0512 | +52.4% | 2/3 | 0.4879 ± 0.0565 | 0.3801 ± 0.0306 | +28.4% | 3/3 | 24.0% |
| AS-733 | EvolveGCN-H | D+soft_mean | 0.1780 ± 0.0784 | 0.1889 ± 0.0512 | -5.8% | 1/3 | 0.3462 ± 0.0648 | 0.3801 ± 0.0306 | -8.9% | 2/3 | 24.0% |
| AS-733 | EvolveGCN-H | D+mult_b32 | 0.2887 ± 0.0847 | 0.1889 ± 0.0512 | +52.9% | 2/3 | 0.4498 ± 0.1242 | 0.3801 ± 0.0306 | +18.4% | 2/3 | 24.0% |

**(b) Full seed-1234 grid: six configurations × EvolveGCN-O/H per method** (`results/tables/validation_grid_seed1234.csv`) [record]. This is single-seed, so it is exploratory only.

| Dataset | Method | Runs (6 configs × O/H) | Runs with val MAP > baseline | Runs with val MRR > baseline | Median ΔMAP % |
|---|---|---|---|---|---|
| AS-733 | B | 12 | 9 | 9 | +32.8% |
| AS-733 | C | 12 | 11 | 11 | +63.1% |
| AS-733 | D | 12 | 12 | 10 | +33.9% |
| Bitcoin-Alpha | C | 12 | 7 | 9 | +9.7% |
| Bitcoin-Alpha | D | 12 | 9 | 8 | +6.8% |
| Bitcoin-OTC | C | 12 | 6 | 6 | +9.2% |
| Bitcoin-OTC | D | 12 | 8 | 8 | +63.9% |
| SBM50 | B | 12 | 5 | 6 | -1.1% |
| SBM50 | C | 12 | 2 | 3 | -0.5% |
| SBM50 | D | 12 | 2 | 4 | -0.6% |
| UCI-Message | C | 12 | 0 | 0 | -15.2% |
| UCI-Message | D | 12 | 0 | 0 | -8.6% |

**(c) Method B validation results, AS-733 and SBM50 only** (`results/tables/validation_runs_master.csv`) [record].
- mult_b32 has 3 seeds. The other configurations have seed 1234 only.
- Δ is the paired difference to the same-seed baseline.
- The B groups equal the C/D groups (§A.4).

| Dataset | Model | Config | Seeds | B val MAP | Same-seed baseline MAP | ΔMAP (paired mean) | B val MRR | Same-seed baseline MRR | ΔMRR (paired mean) |
|---|---|---|---|---|---|---|---|---|---|
| AS-733 | EvolveGCN-H | add_b32 | 1234 | 0.1341 | 0.1302 | +0.0038 | 0.2794 | 0.3525 | -0.0731 |
| AS-733 | EvolveGCN-H | add_mean | 1234 | 0.3398 | 0.1302 | +0.2096 | 0.5653 | 0.3525 | +0.2128 |
| AS-733 | EvolveGCN-H | mult_b32 | 1234 1235 1236 | 0.3081 ± 0.1001 | 0.1889 | +0.1192 | 0.4825 ± 0.0688 | 0.3801 | +0.1024 |
| AS-733 | EvolveGCN-H | mult_mean | 1234 | 0.3158 | 0.1302 | +0.1856 | 0.5699 | 0.3525 | +0.2173 |
| AS-733 | EvolveGCN-H | soft_b32 | 1234 | 0.4384 | 0.1302 | +0.3082 | 0.5625 | 0.3525 | +0.2099 |
| AS-733 | EvolveGCN-H | soft_mean | 1234 | 0.2042 | 0.1302 | +0.0739 | 0.4348 | 0.3525 | +0.0822 |
| AS-733 | EvolveGCN-O | add_b32 | 1234 | 0.1871 | 0.1934 | -0.0062 | 0.4366 | 0.4043 | +0.0324 |
| AS-733 | EvolveGCN-O | add_mean | 1234 | 0.2335 | 0.1934 | +0.0402 | 0.4569 | 0.4043 | +0.0526 |
| AS-733 | EvolveGCN-O | mult_b32 | 1234 1235 1236 | 0.2429 ± 0.0353 | 0.1989 | +0.0441 | 0.4564 ± 0.0377 | 0.3810 | +0.0754 |
| AS-733 | EvolveGCN-O | mult_mean | 1234 | 0.2363 | 0.1934 | +0.0430 | 0.4481 | 0.4043 | +0.0438 |
| AS-733 | EvolveGCN-O | soft_b32 | 1234 | 0.1491 | 0.1934 | -0.0443 | 0.3114 | 0.4043 | -0.0929 |
| AS-733 | EvolveGCN-O | soft_mean | 1234 | 0.0538 | 0.1934 | -0.1396 | 0.2459 | 0.4043 | -0.1584 |
| SBM50 | EvolveGCN-H | add_b32 | 1234 | 0.2031 | 0.2029 | +0.0002 | 0.0142 | 0.0144 | -0.0001 |
| SBM50 | EvolveGCN-H | add_mean | 1234 | 0.2005 | 0.2029 | -0.0023 | 0.0147 | 0.0144 | +0.0003 |
| SBM50 | EvolveGCN-H | mult_b32 | 1234 1235 1236 | 0.2026 ± 0.0021 | 0.2022 | +0.0004 | 0.0146 ± 0.0002 | 0.0142 | +0.0004 |
| SBM50 | EvolveGCN-H | mult_mean | 1234 | 0.2033 | 0.2029 | +0.0004 | 0.0152 | 0.0144 | +0.0008 |
| SBM50 | EvolveGCN-H | soft_b32 | 1234 | 0.2029 | 0.2029 | +0.0001 | 0.0146 | 0.0144 | +0.0002 |
| SBM50 | EvolveGCN-H | soft_mean | 1234 | 0.2030 | 0.2029 | +0.0002 | 0.0150 | 0.0144 | +0.0006 |
| SBM50 | EvolveGCN-O | add_b32 | 1234 | 0.2040 | 0.2062 | -0.0022 | 0.0143 | 0.0146 | -0.0003 |
| SBM50 | EvolveGCN-O | add_mean | 1234 | 0.2006 | 0.2062 | -0.0056 | 0.0137 | 0.0146 | -0.0009 |
| SBM50 | EvolveGCN-O | mult_b32 | 1234 1235 1236 | 0.2036 ± 0.0011 | 0.2032 | +0.0004 | 0.0145 ± 0.0003 | 0.0142 | +0.0003 |
| SBM50 | EvolveGCN-O | mult_mean | 1234 | 0.2023 | 0.2062 | -0.0039 | 0.0142 | 0.0146 | -0.0004 |
| SBM50 | EvolveGCN-O | soft_b32 | 1234 | 0.2037 | 0.2062 | -0.0025 | 0.0142 | 0.0146 | -0.0004 |
| SBM50 | EvolveGCN-O | soft_mean | 1234 | 0.2026 | 0.2062 | -0.0036 | 0.0140 | 0.0146 | -0.0007 |

**Configuration selection was done on these validation results.** The shortlist (C + mult_b32, D + soft_mean, D + mult_b32) and the arms evaluated on test were chosen after inspecting the seed-1234 validation grid. No θ was tuned; θ is always the training Q75.

### Table S5: SBM50 test results (`results/tables/test_summary.csv`) [record; aggregation regenerated]
| Model | Arm | Seeds | Test MAP | Test MRR | ΔMAP vs base | ΔMRR vs base | Seeds MAP > base | Test-window reduction | Whole-sequence reduction | Per-seed MAP (1234/1235/1236) | Per-seed MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EvolveGCN-O | Uncompressed | 3 | 0.1924 ± 0.0096 | 0.0133 ± 0.0014 | — | — | — | 0.0% | 0.0% | 0.1975 / 0.1982 / 0.1813 | 0.0143 / 0.0138 / 0.0117 |
| EvolveGCN-O | B + mult_b32 | 3 | 0.1929 ± 0.0038 | 0.0141 ± 0.0002 | +0.3% | +6.0% | 1/3 | 0.0% | 18.0% | 0.1921 / 0.1971 / 0.1895 | 0.0143 / 0.0139 / 0.0140 |
| EvolveGCN-O | C + mult_b32 | 3 | 0.1943 ± 0.0024 | 0.0140 ± 0.0007 | +1.0% | +5.4% | 1/3 | 0.0% | 18.0% | 0.1947 / 0.1964 / 0.1917 | 0.0147 / 0.0139 / 0.0133 |
| EvolveGCN-O | D + mult_b32 | 3 | 0.1931 ± 0.0024 | 0.0138 ± 0.0001 | +0.4% | +4.1% | 1/3 | 0.0% | 18.0% | 0.1959 / 0.1921 / 0.1914 | 0.0137 / 0.0137 / 0.0139 |
| EvolveGCN-O | D + soft_mean | 3 | 0.1912 ± 0.0055 | 0.0129 ± 0.0017 | -0.6% | -2.5% | 1/3 | 15.0% | 26.0% | 0.1955 / 0.1850 / 0.1930 | 0.0138 / 0.0110 / 0.0140 |
| EvolveGCN-H | Uncompressed | 3 | 0.1886 ± 0.0037 | 0.0130 ± 0.0010 | — | — | — | 0.0% | 0.0% | 0.1867 / 0.1863 / 0.1928 | 0.0127 / 0.0121 / 0.0141 |
| EvolveGCN-H | B + mult_b32 | 3 | 0.1885 ± 0.0048 | 0.0135 ± 0.0006 | -0.0% | +4.1% | 1/3 | 0.0% | 18.0% | 0.1916 / 0.1829 / 0.1909 | 0.0139 / 0.0128 / 0.0138 |
| EvolveGCN-H | C + mult_b32 | 3 | 0.1856 ± 0.0048 | 0.0126 ± 0.0016 | -1.6% | -2.9% | 1/3 | 0.0% | 18.0% | 0.1910 / 0.1817 / 0.1841 | 0.0141 / 0.0109 / 0.0127 |
| EvolveGCN-H | D + mult_b32 | 3 | 0.1883 ± 0.0035 | 0.0134 ± 0.0007 | -0.2% | +3.8% | 2/3 | 0.0% | 18.0% | 0.1924 / 0.1864 / 0.1861 | 0.0140 / 0.0137 / 0.0126 |
| EvolveGCN-H | D + soft_mean | 3 | 0.1851 ± 0.0073 | 0.0130 ± 0.0025 | -1.8% | +0.5% | 2/3 | 15.0% | 26.0% | 0.1877 / 0.1908 / 0.1769 | 0.0140 / 0.0149 / 0.0102 |

**For mult_b32, no SBM50 test window contains a merged group** (test-window reduction 0.0%). Any differences on the test split therefore come from the compressed *training* and validation histories only. For soft_mean, the test-window reduction is 15.0%.

### Table S6: edge agreement inside merged groups and reconstruction statistics (`results/tables/edge_agreement_*.csv`, configuration mult_b32) [regenerated from raw data]
These statistics apply strict-majority voting (B), union with mean-where-present weights (C) and union with sum/|group| weights (D) to the plain Q75 groups. For AS-733 these are also the Method B training groups (§A.4).

Edge agreement:

| dataset | group_size | present_in | edges | share |
|---|---|---|---|---|
| AS-733 | 3 | 3 | 57272 | 97.3% |
| AS-733 | 3 | 2 | 850 | 1.4% |
| AS-733 | 3 | 1 | 733 | 1.2% |
| AS-733 | 2 | 2 | 165655 | 98.2% |
| AS-733 | 2 | 1 | 3122 | 1.8% |
| Bitcoin-OTC | 3 | 3 | 0 | 0.0% |
| Bitcoin-OTC | 3 | 2 | 142 | 2.7% |
| Bitcoin-OTC | 3 | 1 | 5180 | 97.3% |
| Bitcoin-OTC | 2 | 2 | 234 | 2.0% |
| Bitcoin-OTC | 2 | 1 | 11716 | 98.0% |

Operators:

| dataset | operator | union_edges | edges_kept | pct_dropped | mean_abs_weight_kept | rare_edges | mean_abs_weight_rare |
|---|---|---|---|---|---|---|---|
| AS-733 | B | 227632 | 223777 | 1.7% | 2.0000 | 3855 | — |
| AS-733 | C | 227632 | 227632 | 0.0% | 2.0000 | 3855 | 2.0000 |
| AS-733 | D | 227632 | 227632 | 0.0% | 1.9795 | 3855 | 0.9366 |
| Bitcoin-OTC | B | 17272 | 376 | 97.8% | 1.0000 | 16896 | — |
| Bitcoin-OTC | C | 17272 | 17272 | 0.0% | 1.5664 | 16896 | 1.5790 |
| Bitcoin-OTC | D | 17272 | 17272 | 0.0% | 0.7099 | 16896 | 0.7062 |

Example: AS-733, group 21–23. Node ids are pipeline indices.

| dataset | group | edge | present | S1 | S2 | S3 | B | C | D |
|---|---|---|---|---|---|---|---|---|---|
| autonomous_syst | 21-23 | 0->2 | 3 of 3 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 |
| autonomous_syst | 21-23 | 0->1544 | 2 of 3 | — | 2.0 | 2.0 | 2.0 | 2.0 | 1.3333333730697632 |
| autonomous_syst | 21-23 | 0->591 | 1 of 3 | 2.0 | — | — | — | 2.0 | 0.6666666865348816 |

### Table S7: similarity thresholds and sequence reduction (`results/tables/thresholds_and_reduction.csv`) [regenerated]
| Dataset | Config | θ (Q75) | Valid train pairs | Groups / T | Whole-seq. reduction | Train / val / test region reduction | O windows train/val/test | H windows train/val/test |
|---|---|---|---|---|---|---|---|---|
| Bitcoin-OTC | mult_mean | 0.407939 | 94 | 113 / 138 | 18.1% | 23.2 / 7.1 / 6.9% | 20.0 / 16.2 / 8.1% | 20.0 / 16.2 / 8.1% |
| Bitcoin-OTC | add_mean | 0.685300 | 94 | 108 / 138 | 21.7% | 24.2 / 7.1 / 20.7% | 23.2 / 4.5 / 13.3% | 23.2 / 4.5 / 13.3% |
| Bitcoin-OTC | soft_mean | 0.500238 | 94 | 112 / 138 | 18.8% | 23.2 / 7.1 / 10.3% | 20.6 / 13.6 / 7.1% | 20.6 / 13.6 / 7.1% |
| Bitcoin-OTC | mult_b32 | 0.331471 | 94 | 112 / 138 | 18.8% | 22.1 / 7.1 / 13.8% | 19.5 / 14.3 / 11.0% | 19.5 / 14.3 / 11.0% |
| Bitcoin-OTC | add_b32 | 0.569179 | 94 | 103 / 138 | 25.4% | 25.3 / 7.1 / 34.5% | 23.1 / 9.1 / 24.4% | 23.1 / 9.1 / 24.4% |
| Bitcoin-OTC | soft_b32 | 0.406743 | 94 | 109 / 138 | 21.0% | 22.1 / 7.1 / 24.1% | 20.1 / 13.0 / 14.9% | 20.1 / 13.0 / 14.9% |
| Bitcoin-Alpha | mult_mean | 0.409123 | 94 | 112 / 137 | 18.2% | 23.2 / 23.1 / 0.0% | 21.1 / 9.1 / 5.5% | 21.1 / 9.1 / 5.5% |
| Bitcoin-Alpha | add_mean | 0.683639 | 94 | 112 / 137 | 18.2% | 22.1 / 15.4 / 6.9% | 20.1 / 7.0 / 4.5% | 20.1 / 7.0 / 4.5% |
| Bitcoin-Alpha | soft_mean | 0.500446 | 94 | 114 / 137 | 16.8% | 21.1 / 23.1 / 0.0% | 18.9 / 9.1 / 5.5% | 18.9 / 9.1 / 5.5% |
| Bitcoin-Alpha | mult_b32 | 0.336705 | 94 | 113 / 137 | 17.5% | 21.1 / 23.1 / 3.4% | 18.8 / 9.8 / 8.4% | 18.8 / 9.8 / 8.4% |
| Bitcoin-Alpha | add_b32 | 0.571949 | 94 | 110 / 137 | 19.7% | 21.1 / 23.1 / 13.8% | 19.3 / 9.8 / 11.7% | 19.3 / 9.8 / 11.7% |
| Bitcoin-Alpha | soft_b32 | 0.409117 | 94 | 113 / 137 | 17.5% | 21.1 / 23.1 / 3.4% | 18.8 / 9.8 / 5.8% | 18.8 / 9.8 / 5.8% |
| UCI-Message | mult_mean | 0.585137 | 60 | 77 / 89 | 13.5% | 17.7 / 11.1 / 0.0% | 18.5 / 2.0 / 4.3% | 18.5 / 2.0 / 4.3% |
| UCI-Message | add_mean | 0.813148 | 60 | 71 / 89 | 20.2% | 19.4 / 22.2 / 22.2% | 18.9 / 21.2 / 20.9% | 18.9 / 21.2 / 20.9% |
| UCI-Message | soft_mean | 0.644696 | 60 | 77 / 89 | 13.5% | 17.7 / 11.1 / 0.0% | 17.7 / 7.1 / 4.3% | 17.7 / 7.1 / 4.3% |
| UCI-Message | mult_b32 | 0.531932 | 60 | 77 / 89 | 13.5% | 17.7 / 11.1 / 0.0% | 17.8 / 6.1 / 4.3% | 17.8 / 6.1 / 4.3% |
| UCI-Message | add_b32 | 0.750586 | 60 | 69 / 89 | 22.5% | 19.4 / 22.2 / 33.3% | 18.9 / 21.2 / 24.6% | 18.9 / 21.2 / 24.6% |
| UCI-Message | soft_b32 | 0.594291 | 60 | 77 / 89 | 13.5% | 17.7 / 11.1 / 0.0% | 18.4 / 3.0 / 4.3% | 18.4 / 3.0 / 4.3% |
| SBM50 | mult_mean | 0.997359 | 33 | 37 / 50 | 26.0% | 23.5 / 60.0 / 18.2% | 19.0 / 50.0 / 15.0% | 19.0 / 50.0 / 15.0% |
| SBM50 | add_mean | 0.997887 | 33 | 37 / 50 | 26.0% | 23.5 / 60.0 / 18.2% | 19.0 / 50.0 / 15.0% | 19.0 / 50.0 / 15.0% |
| SBM50 | soft_mean | 0.997359 | 33 | 37 / 50 | 26.0% | 23.5 / 60.0 / 18.2% | 19.0 / 50.0 / 15.0% | 19.0 / 50.0 / 15.0% |
| SBM50 | mult_b32 | 0.992818 | 33 | 41 / 50 | 18.0% | 26.5 / 0.0 / 0.0% | 20.7 / 10.0 / 0.0% | 20.7 / 10.0 / 0.0% |
| SBM50 | add_b32 | 0.994255 | 33 | 41 / 50 | 18.0% | 26.5 / 0.0 / 0.0% | 20.7 / 10.0 / 0.0% | 20.7 / 10.0 / 0.0% |
| SBM50 | soft_b32 | 0.992818 | 33 | 41 / 50 | 18.0% | 26.5 / 0.0 / 0.0% | 20.7 / 10.0 / 0.0% | 20.7 / 10.0 / 0.0% |
| AS-733 | mult_mean | 0.996818 | 68 | 76 / 100 | 24.0% | 23.2 / 30.0 / 23.8% | 19.8 / 18.3 / 20.8% | 23.1 / 16.4 / 23.2% |
| AS-733 | add_mean | 0.998557 | 68 | 76 / 100 | 24.0% | 23.2 / 30.0 / 23.8% | 19.8 / 18.3 / 20.8% | 23.1 / 16.4 / 23.2% |
| AS-733 | soft_mean | 0.996822 | 68 | 76 / 100 | 24.0% | 23.2 / 30.0 / 23.8% | 19.8 / 18.3 / 20.8% | 23.1 / 16.4 / 23.2% |
| AS-733 | mult_b32 | 0.995908 | 68 | 76 / 100 | 24.0% | 23.2 / 30.0 / 23.8% | 19.8 / 18.3 / 20.8% | 23.1 / 16.4 / 23.2% |
| AS-733 | add_b32 | 0.997930 | 68 | 78 / 100 | 22.0% | 23.2 / 30.0 / 14.3% | 19.8 / 18.3 / 15.8% | 23.1 / 16.4 / 18.2% |
| AS-733 | soft_b32 | 0.995912 | 68 | 76 / 100 | 24.0% | 23.2 / 30.0 / 23.8% | 19.8 / 18.3 / 20.8% | 23.1 / 16.4 / 23.2% |

- The θ values and groups regenerate byte-identically from the frozen BGRL encoders (§F).
- B uses the same groups as C/D on AS-733 and SBM50.
- The SBM50 test region has no merges for the b32 configurations.
- A Q75 threshold flags about 25% of *training* pairs. The greedy cap of 3 and the split boundaries reduce how many of those are actually merged, while validation and test pairs can be merged at different rates because θ is applied to them unchanged.

### Recorded runtime and memory [record; indicative only]
Each validation JSON records `train_seconds` and `peak_gpu_mb`. These runs shared two GPUs with other jobs and other users, so the timings are **not** controlled measurements. Even so, they show **no efficiency gain**:
- **Peak GPU memory:** compressed and uncompressed runs differ by less than 1% on every dataset and model. Memory is dominated by scoring all N² pairs.
- **Training time per epoch:** not lower with compression. For example, AS-733 EvolveGCN-H takes about 20.7 s/epoch for the baseline and about 21.5 s/epoch compressed.
- **Report wording:** do not claim measured speed or memory improvements.

---

## F. Automated tests

| Item | Count | Evidence |
|---|---|---|
| Tests collected in the research workspace (all test files) | **142** | `pytest --collect-only` on 2026-12-07 |
| of which belong to superseded pipelines (`tests/test_churn_aware.py` 28, `tests/test_similarity.py` 7) | 35 | excluded from the repository |
| Tests in the final repository (8 files) | **107** | `tests/` |
| Executed / passed / failed / skipped in the repository (research environment) | 107 / **107** / 0 / 0 | run 2026-12-07 with frozen artifacts installed |
| Executed / passed / failed / skipped in a fresh clone with a clean venv from `requirements.txt` | 107 / **107** / 0 / 0 | run 2026-12-07 |
| Pass counts in earlier session logs | 81, 109, 126, 136, 140, 142 (various dates) | session logs; the count grew as tests were added |

**"96 automated checks":** no file, log, test count or output in the workspace contains or produces 96. The report should say **107 automated tests (all passing)**. If it means the whole test count at some earlier date, 142 tests (including superseded ones) were collected in the workspace.

**Other checks run during validation (2026-12-07).** These are not part of the pytest count:
- **Q75 stage:** `q75_compression.py` regenerates its 9 outputs byte-identically from the frozen similarity inputs. Its built-in assertions report "ALL CHECKS PASSED".
- **Similarity chain:** the full chain from the frozen BGRL checkpoints (diagnostics → pooling → node churn → fusion → Q75 → reconstruction diagnostics → edge-overlap diagnostic) regenerates every CSV byte-identically. The `.csv.gz` files match after decompression.
- **Widths:** `run_experiments.py widths` regenerates `feature_widths.json` identically.
- **Summaries:** the aggregation reproduces the earlier `all_experiments_master.csv` (234/234 rows identical on every numeric field) and `multiseed_shortlist_summary.csv` (identical).
- **Figures and tables:** all 6 poster figures and the similarity-over-time figure regenerate pixel-identically, in both the research environment and the clean clone. Table S6 regenerates identically to the 2026-12-02 terminal output. Dataset statistics regenerate identically.
- **GPU smoke tests:**
  - 8-epoch training followed by the test stage for C (SBM50, EvolveGCN-O), D (UCI-Message, EvolveGCN-H), B (AS-733, EvolveGCN-O) and the baseline (SBM50, EvolveGCN-H), plus the two-GPU scheduler path.
  - Width, parameter count, θ, group count and effective compression all match the full runs.
- **Determinism:**
  - An identical 8-epoch rerun differs from epoch 0 (loss Δ ≈ 2e-7) and ends at a different validation MAP (0.1994 vs 0.1983).
  - Retraining the SBM50 BGRL encoder from scratch gives a different checkpoint and θ values that differ in the 6th decimal, but **identical SBM50 groups for all six configurations**.
  - **Full from-scratch upstream run** on a fresh clone of the published repository: BGRL retrained for all five datasets → similarity → Q75 → widths. It took 13 min 49 s and its built-in checks passed. Results:
    - Input widths identical.
    - θ differs from the reported values by at most 1e-6 (SBM50), 7e-5 (AS-733) and 1e-3 to 2e-3 (UCI, Bitcoin-OTC, Bitcoin-Alpha).
    - Grouping identical in **18 of 30** configurations: SBM50 6/6, UCI-Message 5/6, AS-733 4/6, Bitcoin-OTC 3/6, Bitcoin-Alpha 0/6.
    - AS-733 **mult_b32**, used in Table 1, differs by one group (75 of 76 shared). AS-733 soft_mean is identical.
  - Exact reproduction of the reported compression inputs therefore requires the shipped frozen artifacts (`reference/`).
- **Not rerun:** none of the full 100–1000-epoch experiments was rerun.

---

## G. Scientific limitations (verified)

1. **The BGRL encoder saw future graph structure.** The encoder is trained on every snapshot, including validation, test and final target snapshots (§A.1). Every similarity score, the training Q75 thresholds and therefore every group depend on that encoder. This is unsupervised: no labels are used and target edges never enter an input. It is still not a strictly causal protocol.
2. **Groups are computed over the whole timeline, and θ is applied to validation and test pairs.**
   - A window's last group can extend to the target snapshot idx+1. The input is then clipped to the in-window members, so the target's edges are excluded.
   - Whether pair (idx, idx+1) merges depends on the target's embeddings and J_V. Through the greedy order and the size-3 cap, it can change how the in-window snapshots are grouped.
   - Affected windows: up to 3 per configuration in validation and up to 10 in test, depending on dataset and configuration (§A.4 table).
   - The older causal-closure safeguard is not used in the final pipeline.
3. **Validation and test coverage differ.**
   - Test results exist only for AS-733 and SBM50 (5 arms × 2 models × 3 seeds).
   - Bitcoin-OTC, Bitcoin-Alpha and UCI-Message are validation-only.
   - Method B ran only on AS-733 and SBM50.
4. **Selection is validation-based.** Configurations and the test arms were chosen after inspecting validation results. The full grid is single-seed (1234); only the shortlist has 3 seeds.
5. **Three seeds and high variance.** Many differences lie within one standard deviation, especially on AS-733; Table 1 shows standard deviations up to 0.10 in MAP. With three seeds, a paired "3/3 seeds" outcome is weak evidence.
6. **GPU nondeterminism.** No deterministic flags are set. An identical rerun diverges from epoch 0 (§F), so results reproduce statistically, not bit-for-bit.
   - The nondeterminism extends to BGRL: retraining from scratch changes θ slightly and the grouping in 12 of 30 configurations (§F).
   - The reported groups are therefore one realisation of a stochastic encoder. Exact reproduction of the reported inputs needs the frozen artifacts.
7. **Model capacity is not matched on two datasets.**
   - The compressed C/D input width is larger than the baseline width on Bitcoin-Alpha (67 → 86) and UCI-Message (167 → 192).
   - That gives the compressed models 10.7–28.1% more trainable parameters than the baseline (§D).
   - B is matched, and the other datasets are matched.
8. **The baseline feature width uses test-period degrees.** On AS-733 and SBM50, the one-hot degree width is the maximum over all snapshots, reached in the test region. This is the upstream EvolveGCN rule and applies to every arm.
9. **Comparison baselines are missing.** There is no matched-rate random merging, no fixed-interval merging and no comparison to other compression methods, so the benefit of *similarity-guided* grouping over any compression at the same rate is untested.
10. **No efficiency evidence.** Runtime and memory were recorded only under shared, concurrent GPU use and show no reduction (§E).
11. **Method B's filter never fired.** The empty-majority filter never rejected a merge on AS-733 or SBM50. B therefore differs from C/D only in how edges are reconstructed, not in grouping.
12. **Compression is modest and uneven.** Whole-sequence reduction is 13–26%. Test-window reduction is 0% for SBM50 mult_b32, so SBM50 test differences reflect training-time compression only.
13. **The published baselines are not comparable** (Table S3 note).
14. **The upstream EvolveGCN repository is no longer reachable.** `github.com/IBM/EvolveGCN` returned 404 on 2026-12-07.
    - SBM50 is not redistributed by this repository. Software Heritage holds the byte-identical file (SHA-256 `19953ff7…a91403`) and IBM/EvolveGCN commit 9086906, and `scripts/download_data.sh` fetches it from there.
    - No generator script for SBM50 exists, so its generation parameters cannot be documented beyond "50 snapshots, 1000 nodes" (file name and `sbm_dl.py`).

---

## H. Report corrections

The LaTeX source was not available to me. The first rows below are claims you quoted to me. The other rows are statements the verified facts contradict or qualify; search the report for each and apply the correction where the claim appears.

| Existing report claim (to locate) | Verified implementation or result | Supporting evidence | Required LaTeX correction |
|---|---|---|---|
| "96 automated checks" | 107 pytest tests in the final pipeline, all passing; 142 collected in the workspace including 35 superseded | §F; `tests/` | "107 automated tests (all passing)". |
| Fusion: mult = S_P√J_V, add = 0.8S_P + 0.2J_V, soft = S_P(1 − 0.5(1 − J_V)) | **Confirmed** exactly | `scripts/similarity_fusion.py:61-63`, `scripts/q75_compression.py:43-44` | None. Use §B.1. |
| BGRL trained on training snapshots / causal / no future information | Trained on **all** T snapshots, including validation, test and the final target | `scripts/train_bgrl_fullseq.py:143`; every `bgrl_meta.json` `last_snapshot_included = true` | State full-sequence (transductive, unsupervised) BGRL training; add limitation G1. |
| "Q75 on training pairs, so the method does not use validation/test data" (or similar) | θ comes from training pairs, but the scores come from an encoder trained on all snapshots, and θ is applied to validation and test pairs; groups are global | §A.4, §C | Say "θ is the Q75 of training-region pair scores and is applied unchanged to all regions; the encoder that produces the scores saw all snapshots". |
| Target snapshot never influences inputs | Target edges never enter inputs (asserted), but grouping of the in-window snapshots can depend on the target's similarity score | §A.4 items 4–6 | Distinguish label/edge exclusion from indirect structural dependence; add limitation G2. |
| Bottom-32% pooling definition | k_t = max(1, ⌈0.32·\|P_t\|⌉), exact integer ceiling; mean of the k_t smallest c_v, with c_v = (1 + cos)/2 | `scripts/q75_compression.py:58-61` | Use §B.1. |
| Pairs processed chronologically / sliding-window merging | Eligible pairs sorted by **descending score** (ties → smaller t); global groups first, then windows clipped | `compression/global_grouping.py:39-79` | Use the §C pseudocode. |
| Compressed and uncompressed models have identical architecture / input size | Identical on AS-733, SBM50 and Bitcoin-OTC, and for Method B. **Wider inputs and +10.7–28.1% parameters for C/D on Bitcoin-Alpha and UCI-Message** | `outputs_v2/q75_runs/feature_widths.json`; §D | Add the §D width table and limitation G7. |
| Method B as "majority voting" that changes grouping | B = strict majority + rejection of empty-majority joins; the filter never fired; B groups = C/D groups | §A.4 item 6 | State that B and C/D share groups on both datasets where B ran. |
| B, C, D weight definitions | B: keep if present in > half of members, mean weight where present; C: union, mean where present; D: union, sum/\|group\| | `compression/global_grouping.py:97-168` | Use §B.1. |
| Test results on all five datasets | Test only on AS-733 and SBM50; the other three are validation-only | `results/q75_runs/test/` | Label Table S4 as validation; Table 1 and S5 are the only test tables. |
| SBM50 MRR / Method B test values (if missing or approximate in the report) | Exact values in Table S5 and Table 1 | `results/tables/test_summary.csv` | Copy from §E. |
| Compression percentages quoted as one number | Three measures: whole-sequence (AS-733: 24.0%), region, and window. AS-733 test windows: 20.8% (O) and 23.2% (H). SBM50 mult_b32 test windows: 0% | §E, Table S7 | Name the measure each time. |
| Edge weights: UCI and AS-733 unweighted | UCI: message counts 1–95; AS-733: constant 2.0; Bitcoin: number of ratings 1–2; SBM50: 1.0 | §B "Snapshots and weights"; `dataset_checks.json` | Fix Table S1 "Edge features". |
| Faster training or lower memory | No measured reduction; shared-GPU timings are indicative only | §E runtime paragraph | Remove efficiency claims, or present them as motivation only. |
| Results reproducible bit-for-bit / "fully reproducible" | Statistical reproducibility. Upstream artifacts (θ, groups, tables, figures) regenerate exactly; training reruns differ | §F | "Code, configurations and frozen intermediate artifacts are released; training is subject to GPU nondeterminism." |
| Validation / selection protocol | Checkpoint = best validation MAP (strict >, earliest epoch on ties); shortlist chosen from the seed-1234 validation grid; θ never tuned | §D.2; §E Table S4 note | State explicitly. |
| Number of seeds | Full grid: seed 1234 only. Shortlist, baselines and test: 1234, 1235, 1236 | §D.2 Seeds | State per table. |
| EvolveGCN baseline numbers vs the paper | Not a controlled comparison (different selection metric, versions, seeds) | Table S3 note | Present as external reference only. |
| Encoder details (dims, epochs, augmentation) | Input one-hot node identity; GCN 2 layers, hidden 256 → embedding 128; edge-drop 0.2 / 0.3; no feature masking; 100 epochs; AdamW 5e-4; τ 0.99 → 1; seed 1234 | §A.3 | Use §A.3. |
| γ (gamma) as a tuned or reported hyperparameter of the final method | No γ in the final pipeline. mult = S_P·J_V^0.5 (fixed). γ ∈ {0.5, 1, 2} belonged only to the superseded churn-aware sweep | §B.0 | Remove γ, or state "exponent 0.5 (fixed)" for mult. Do not report γ-sweep results. |
| SBM50 "available from the EvolveGCN repository" | Upstream repository unreachable; Software Heritage provides the byte-identical archive (fetched by `scripts/download_data.sh`) | §G14; `data/README.md` | Cite the EvolveGCN paper as the source; state that the data are obtained from the Software Heritage archive of the EvolveGCN repository. |
| Method B results (if missing or approximate) | Validation: Table S4(c). Test: B rows of Table 1 and S5 | §E | Copy from §E. |
| Code availability statement | Repository: https://github.com/MadeehaKanwal/adaptive-temporal-graph-compression (public; tag v1.0.0 = code at submission). Trained BGRL encoders and EvolveGCN checkpoints are not distributed | this repository | Insert the URL. Do not claim that trained models or datasets are distributed. |
