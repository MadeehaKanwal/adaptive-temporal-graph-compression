# Datasets

Raw data are **not** redistributed here. `scripts/download_data.sh` downloads them into `data/raw/` and checks
each file against the SHA-256 of the exact copy used for the reported experiments.

| Dataset (key) | Source | File(s) the loader reads in `data/raw/` | SHA-256 verified file |
|---|---|---|---|
| Bitcoin-OTC (`bitcoinotc`) | SNAP, https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html | `soc-sign-bitcoinotc.csv` (gunzipped) | `76bd9d8f…` |
| Bitcoin-Alpha (`bitcoinalpha`) | SNAP, https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html | `soc-sign-bitcoinalpha.csv` (gunzipped) | `1b2a970f…` |
| UCI-Message (`uc_irv_mess`) | KONECT `opsahl-ucsocial`, http://konect.cc/networks/opsahl-ucsocial/ | `opsahl-ucsocial.tar.bz2` (read as an archive) | `799d490b…` |
| AS-733 (`autonomous_syst`) | SNAP, https://snap.stanford.edu/data/as-733.html | `as-733.tar.gz` (read as an archive) | `2afc026f…` |
| SBM50 (`sbm50`) | Synthetic; distributed inside IBM/EvolveGCN `data/` (Apache-2.0) | `sbm_50t_1000n_adj.csv` (from `sbm_50t_1000n_adj.csv.tar.gz`) | `bfae7d9d…` |

The full hashes are in `scripts/download_data.sh`. All URLs answered on 2026-12-07.

**SBM50.** The only official source, the IBM/EvolveGCN GitHub repository, was unreachable (HTTP 404) on 2026-12-07.
`download_data.sh` therefore fetches the **unmodified** archive `sbm_50t_1000n_adj.csv.tar.gz`
(SHA-256 `19953ff707b36dbfae1290baf63f071748363373816cad89294af04fe8a91403`) from two places:
1. this repository's v1.0.0 release:
   https://github.com/MadeehaKanwal/adaptive-temporal-graph-compression/releases/download/v1.0.0/sbm_50t_1000n_adj.csv.tar.gz
2. as a fallback, Software Heritage, which archived IBM/EvolveGCN (revision 90869062bbc98d56935e3d92e1d9b1b4c25be593):
   https://archive.softwareheritage.org/api/1/content/sha256:19953ff707b36dbfae1290baf63f071748363373816cad89294af04fe8a91403/raw/

The archive was added to EvolveGCN in commit 8ab8469 ("EvolveGCN code release", 2019-11-18), and the upstream README
directs users to it ("stochastic block model: See the 'data' folder"). It is distributed under the Apache License 2.0 that covers
that repository; the release ships it with that licence and the NOTICE. No generator script or generation parameters
were published upstream beyond what the file name and `original/sbm_dl.py` show (50 snapshots, 1000 nodes).
A local copy can be used with `SBM_ARCHIVE=/path/to/archive bash scripts/download_data.sh sbm50`.

**Licences.** SNAP and KONECT publish these networks for research use but state no explicit redistribution
licence; follow their citation requests (Kumar et al. 2016/2018 for the Bitcoin networks; Leskovec et al. 2005
for AS-733; Opsahl & Panzarasa 2009 for UCI). The SBM50 file is part of the Apache-2.0 EvolveGCN repository and is redistributed under that licence.

## Preparation (done by the loaders, nothing to run)

- Snapshots: the original EvolveGCN loaders (`original/*_dl.py`) aggregate timestamps into snapshots
  (Bitcoin 1,200,000 s; UCI 190,080 s; AS-733 1 day, first 100; SBM50 given). Each snapshot holds the edges with
  exactly that timestamp (`adj_mat_time_window = 1`), coalesced; edge weight = number of interactions.
- Splits: EvolveGCN's split arithmetic (`data/dataset_registry.compute_splits`), train/val proportions
  0.70/0.10 (UCI 0.71/0.10); the remainder is test. Sample `idx` uses history `[idx-h, idx]` and predicts snapshot `idx+1`.
  Exact index ranges per dataset are in `FINAL_REPORT_VERIFIED_FACTS.md` §C.
- Parsed raw data are cached under `outputs/embeddings/raw_cache/` on first use.
