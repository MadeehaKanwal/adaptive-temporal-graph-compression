# BGRL encoder provenance (checkpoints not distributed)

These files document the five full-sequence BGRL encoders used for every reported result:
`<dataset>/bgrl_meta.json` (settings, seed, snapshot coverage, losses), `<dataset>/verification.json`,
`<dataset>/loss_curve.png`, and `SHA256SUMS` (hashes of the author's `bgrl.pt` files).

The checkpoints themselves are **not** part of this repository and are not needed:
- `bash scripts/reproduce.sh frozen` installs the similarity scores, thresholds and groups that were computed
  from these encoders (`reference/`), so EvolveGCN can be trained on exactly the reported inputs;
- `bash scripts/reproduce.sh bgrl` retrains the encoders from scratch (`scripts/train_bgrl_fullseq.py`). Because of
  GPU nondeterminism a retrained encoder is not bit-identical; see `docs/reproducibility.md`.
