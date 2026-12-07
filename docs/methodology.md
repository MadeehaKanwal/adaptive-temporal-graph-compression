# Methodology (as implemented)

This page is a short description. Exact equations, algorithm pseudocode and `file:line` evidence are in
[`FINAL_REPORT_VERIFIED_FACTS.md`](../FINAL_REPORT_VERIFIED_FACTS.md), sections A to D.

## 1. Snapshots and splits

- **Loaders.** The original EvolveGCN loaders build T snapshots per dataset. Each snapshot is directed, coalesced and weighted by interaction count.
- **Splits.** EvolveGCN's train, validation and test splits are used. Sample `idx` uses the history window `[idx-h, idx]` and predicts the edges of snapshot `idx+1`.

## 2. Representation learning: full-sequence BGRL (`bgrl/`, `scripts/train_bgrl_fullseq.py`)

- **Model.** One BGRL model per dataset, trained on **all T snapshots**, including the validation and test periods; the training is unsupervised.
- **Input.** A one-hot node identity, so the first layer is a learned embedding table.
- **Encoder.** A two-layer GCN on the binary normalised adjacency, 256 → 128.
- **Augmentation.** Edge dropping with p = 0.2 and 0.3, and no feature masking. Training uses an EMA target with τ going from 0.99 to 1.
- **Training settings.** 100 epochs, AdamW at 5e-4, seed 1234.
- **Use downstream.** The frozen online encoder embeds every snapshot.

## 3. Pairwise snapshot similarity (`scripts/bgrl_diagnostics.py`, `pooling_comparison.py`, `node_churn.py`, `similarity_fusion.py`, `q75_compression.py`)

For each consecutive pair (t, t+1):
- **Persistent nodes.** P_t = V_t ∩ V_{t+1}, where V_t is the set of edge endpoints in snapshot t.
- **Node similarity.** c_v = (1 + cos(z_t(v), z_{t+1}(v))) / 2 for each persistent node v.
- **Pooling.** S_P is either the mean of c_v, or the mean of the k_t = max(1, ⌈0.32·|P_t|⌉) smallest c_v ("b32").
- **Node-set Jaccard.** J_V = |V_t ∩ V_{t+1}| / |V_t ∪ V_{t+1}|.
- **Fusion.** Three formulas, each combined with both poolings, give six configurations:
  - mult = S_P·√J_V
  - add = 0.8·S_P + 0.2·J_V
  - soft = S_P·(1 − 0.5·(1 − J_V))

## 4. Threshold and global grouping (`compression/global_grouping.py`, `compression/q75_inputs.py`)

- **Threshold.** θ is the 75th percentile (linear interpolation) of the scores of valid pairs inside the training region. The same θ is then applied to pairs in every region.
- **Candidates.** Pairs with score ≥ θ, visited in order of descending score.
- **Merging rule.** A pair joins the two groups containing t and t+1 only if the merged group stays inside one split region and contains at most 3 snapshots.
- **Method B only.** A join is also rejected if its strict-majority edge set would be empty. This rejection never occurred on the datasets where B ran.

## 5. Supersnapshot reconstruction (`compression/global_grouping.py: reconstruct`)

- **B:** keep edges present in more than half of the members, with the mean weight over the members where the edge is present.
- **C:** keep the union of edges, with the mean weight over the members where the edge is present.
- **D:** keep the union of edges, with weight = sum of weights / group size.

## 6. Windows (`windowing/reconstruction_windows.py`)

- **How a window is built.** Each history window is cut from the global groups:
  - A complete group uses its precomputed supersnapshot.
  - A group clipped by the window edge is rebuilt from its in-window originals.
  - A single remaining snapshot is used unchanged.
- **The target.** The target snapshot is never compressed, and its edges never enter an input.
- **Indirect dependence.** Grouping decisions can still depend on the target's similarity score (facts §A.4).
- **Which windows.** The same rule applies to training, validation and test windows.

## 7. Downstream model and evaluation (`run_experiments.py`, `models/`, `evaluation/`)

- **Models.** EvolveGCN-O and EvolveGCN-H with the original per-dataset hyperparameters.
- **Features.** A one-hot out-degree.
- **Input width.** The compressed input width is widened where training supersnapshots have larger degrees; this happens on Bitcoin-Alpha and UCI-Message.
- **Checkpoint selection.** The best validation MAP.
- **Metrics.** MAP and MRR over all N² candidate pairs of each target snapshot.
- **Test runs.** The test split is scored once from the saved checkpoint.
