"""Embedding-quality diagnostics for the frozen full-sequence BGRL encoders. Diagnostics only:
no retraining, no pooling to snapshot-level scores, no compression, nothing existing is modified.

Embeddings: the frozen ONLINE encoder of outputs/checkpoints/<dataset>/bgrl.pt (as in
bgrl/extract_embeddings.py), on CPU, one snapshot at a time, original uncompressed snapshots from
data.dataset_registry.load_dataset. Row i of Z_t belongs to global node id ids_t[i] (sorted).

Per consecutive pair (t, t+1):
  P = V_t ∩ V_t+1 by original node id.
  |P| = 0 -> status no_persistent_nodes, matched cosine NaN, excluded from all distributions.
  matched cosine   cos(z_t[v], z_t+1[v]) for v in P
  mismatched cos   cos(z_t[v], z_t+1[pi(v)]), pi a random derangement of P (seed 0); needs |P| >= 2
  neighbourhood    N_t(v) = in- and out-neighbours of v in G_t (self loops ignored);
                   nbr_jaccard = |N_t ∩ N_t+1| / |N_t ∪ N_t+1|, degree change = |N_t+1| - |N_t|

Split labels use the agreed snapshot regions (train incl. initial history, val, test incl. final
snapshot). Pairs crossing a region boundary are labelled e.g. "train->val" and reported separately.

Run: python scripts/bgrl_diagnostics.py   -> outputs/bgrl_diagnostics/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from paths import OUT as OUT_ROOT  # noqa: E402
from bgrl.encoder import BGRL  # noqa: E402
from bgrl.train import snapshot_view  # noqa: E402
from data.dataset_registry import LINKPRED_DATASETS, load_dataset  # noqa: E402

CK = OUT_ROOT / "checkpoints"
OUT = OUT_ROOT / "bgrl_diagnostics"
SEED = 0
Q = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def regions(d):
    sp = d["splits"]
    return {"train": range(0, sp["dev"].start), "val": range(sp["dev"].start, sp["dev"].stop),
            "test": range(sp["test"].start, d["max_time"] + 1)}


def region_of(t, reg):
    return next(k for k, r in reg.items() if t in r)


def load_encoder(name):
    ck = torch.load(CK / name / "bgrl.pt", weights_only=False, map_location="cpu")
    hp = ck["hp"]
    m = BGRL(ck["num_nodes"], hp["hidden_dim"], hp["out_dim"], hp["predictor_dim"])
    m.load_state_dict(ck["state"], strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.online, ck


def neighbours(edge_idx, ids):
    """Sorted neighbour-id sets (global ids, in- and out-neighbours, no self loops) for each id."""
    e = edge_idx[edge_idx[:, 0] != edge_idx[:, 1]]
    both = torch.cat([e, e[:, [1, 0]]]).unique(dim=0).numpy()
    out = {int(v): set() for v in ids.tolist()}
    for a, b in both:
        out[int(a)].add(int(b))
    return out


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


@torch.no_grad()
def run(name):
    d = load_dataset(name, "egcn_o", with_identity=False)
    enc, ck = load_encoder(name)
    enc_id = id(enc)
    T, N = len(d["snapshots"]), d["num_nodes"]
    reg = regions(d)
    rng = np.random.default_rng(SEED)

    # ---------- 1 + 2: per-snapshot validity and diversity ----------
    Z, IDS, NB, snap_rows, offdiag_sample = [], [], [], [], []
    for t in range(T):
        assert id(enc) == enc_id
        ids, e = snapshot_view(d["snapshots"][t]["idx"])
        z = enc(ids, e)
        Z.append(z); IDS.append(ids)
        NB.append(neighbours(d["snapshots"][t]["idx"], ids))
        norms = z.norm(dim=1)
        u = F.normalize(z, dim=1)
        n = z.size(0)
        s = u @ u.t()
        off = s[~torch.eye(n, dtype=torch.bool)].numpy() if n > 1 else np.array([np.nan])
        k = min(5000, off.size)
        offdiag_sample.append(rng.choice(off, k, replace=False))
        sv = torch.linalg.svdvals(z - z.mean(0)) if n > 1 else torch.zeros(1)
        pr = float(sv.pow(2).sum() ** 2 / sv.pow(4).sum()) if sv.pow(2).sum() > 0 else 0.0
        p = sv / sv.sum() if sv.sum() > 0 else sv
        erank = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())) if sv.sum() > 0 else 0.0
        snap_rows.append({
            "t": t, "split": region_of(t, reg), "nodes": n, "edges": e.size(1), "dim": z.size(1),
            "finite": bool(torch.isfinite(z).all()), "zero_norm_rows": int((norms == 0).sum()),
            "norm_min": float(norms.min()), "norm_median": float(norms.median()), "norm_max": float(norms.max()),
            "ids_match_active": bool(torch.equal(ids, d["active_nodes"][t])),
            "dim_std_mean_unit": float(u.std(0).mean()) if n > 1 else np.nan,
            "offdiag_cos_mean": float(np.nanmean(off)), "offdiag_cos_median": float(np.nanmedian(off)),
            "offdiag_cos_p95": float(np.nanpercentile(off, 95)), "offdiag_cos_p99": float(np.nanpercentile(off, 99)),
            "frac_offdiag_cos_gt_0.9": float(np.nanmean(off > 0.9)),
            "effective_rank": erank, "participation_ratio": pr,
        })

    # ---------- 3: consecutive pairs ----------
    pair_rows, node_rows = [], []
    for t in range(T - 1):
        sa, sb = region_of(t, reg), region_of(t + 1, reg)
        split = sa if sa == sb else f"{sa}->{sb}"
        a, b = IDS[t], IDS[t + 1]
        P = a[torch.isin(a, b)]
        base = {"t": t, "t1": t + 1, "split": split, "nodes_t": a.numel(), "nodes_t1": b.numel(), "persistent": P.numel()}
        if P.numel() == 0:
            pair_rows.append({**base, "status": "no_persistent_nodes", "matched_cos_median": np.nan,
                              "matched_cos_mean": np.nan, "mismatched_cos_median": np.nan,
                              "spearman_cos_vs_nbr_jaccard": np.nan})
            continue
        za = F.normalize(Z[t][torch.searchsorted(a, P)], dim=1)
        zb = F.normalize(Z[t + 1][torch.searchsorted(b, P)], dim=1)
        assert torch.equal(a[torch.searchsorted(a, P)], b[torch.searchsorted(b, P)])
        cos = (za * zb).sum(1).numpy()
        if P.numel() >= 2:
            perm = derangement(P.numel(), rng)
            mis = (za * zb[perm]).sum(1).numpy()
        else:
            mis = np.full(P.numel(), np.nan)
        nj, dd, deg_t = [], [], []
        for v in P.tolist():
            n1, n2 = NB[t][v], NB[t + 1][v]
            un = n1 | n2
            nj.append(len(n1 & n2) / len(un) if un else 1.0)
            dd.append(len(n2) - len(n1)); deg_t.append(len(n1))
        nj = np.array(nj)
        rho = spearmanr(cos, nj).correlation if P.numel() >= 3 and np.ptp(nj) > 0 and np.ptp(cos) > 0 else np.nan
        pair_rows.append({**base, "status": "ok", "matched_cos_median": float(np.median(cos)),
                          "matched_cos_mean": float(cos.mean()), "matched_cos_p5": float(np.percentile(cos, 5)),
                          "mismatched_cos_median": float(np.nanmedian(mis)) if P.numel() >= 2 else np.nan,
                          "nbr_jaccard_median": float(np.median(nj)),
                          "spearman_cos_vs_nbr_jaccard": rho})
        for i, v in enumerate(P.tolist()):
            node_rows.append({"t": t, "split": split, "node": v, "cos": float(cos[i]),
                              "mismatched_cos": float(mis[i]), "nbr_jaccard": float(nj[i]),
                              "deg_t": deg_t[i], "deg_change": dd[i]})
    snaps, pairs, nodes = pd.DataFrame(snap_rows), pd.DataFrame(pair_rows), pd.DataFrame(node_rows)
    return d, ck, snaps, pairs, nodes, np.concatenate(offdiag_sample)


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {str(p): round(float(np.percentile(x, p)), 4) for p in Q} if x.size else {}


def summarize(name, ck, snaps, pairs, nodes, offd):
    ok = pairs[pairs.status == "ok"]
    s = {"dataset": name}
    s["validity"] = {
        "snapshots": len(snaps), "dims": sorted(snaps.dim.unique().tolist()),
        "all_finite": bool(snaps.finite.all()), "zero_norm_rows_total": int(snaps.zero_norm_rows.sum()),
        "norm_min_over_snapshots": float(snaps.norm_min.min()), "norm_median_of_medians": float(snaps.norm_median.median()),
        "ids_aligned_all_snapshots": bool(snaps.ids_match_active.all()),
        "single_frozen_encoder": True, "W1_rows": int(ck["state"]["online.W1"].shape[0]),
    }
    s["diversity"] = {
        "offdiag_cos_quantiles_pooled_sample": q(offd),
        "per_snapshot_offdiag_cos_mean_quantiles": q(snaps.offdiag_cos_mean),
        "per_snapshot_frac_offdiag_cos_gt_0.9_quantiles": q(snaps["frac_offdiag_cos_gt_0.9"]),
        "per_snapshot_dim_std_unit_quantiles": q(snaps.dim_std_mean_unit),
        "collapse_reference_dim_std_unit_1_over_sqrt_d": round(1 / np.sqrt(128), 4),
        "per_snapshot_effective_rank_quantiles": q(snaps.effective_rank),
        "per_snapshot_participation_ratio_quantiles": q(snaps.participation_ratio),
    }
    by = {}
    for sp in ["train", "val", "test"] + sorted(x for x in pairs.split.unique() if "->" in x):
        pp, nn = pairs[pairs.split == sp], nodes[nodes.split == sp]
        by[sp] = {"pairs": int(len(pp)), "no_persistent_nodes": int((pp.status == "no_persistent_nodes").sum()),
                  "no_persistent_pairs": pp[pp.status == "no_persistent_nodes"][["t", "t1"]].values.tolist(),
                  "matched_nodes": int(len(nn)), "matched_cos": q(nn.cos), "mismatched_cos": q(nn.mismatched_cos)}
    s["pairs_by_split"] = by
    s["temporal"] = {
        "pairs_total": int(len(pairs)), "pairs_no_persistent_nodes": int((pairs.status != "ok").sum()),
        "matched_cos_all_nodes": q(nodes.cos), "mismatched_cos_all_nodes": q(nodes.mismatched_cos),
        "frac_matched_gt_mismatched_per_node": float(np.nanmean(nodes.cos > nodes.mismatched_cos)),
        "per_pair_matched_median_quantiles": q(ok.matched_cos_median),
    }
    bins = [(-0.001, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.999999), (0.999999, 1.0)]
    labels = ["0 (no shared nbr)", "(0,0.25]", "(0.25,0.5]", "(0.5,0.75]", "(0.75,1)", "1 (same nbrs)"]
    sens = {}
    for (lo, hi), lab in zip(bins, labels):
        g = nodes[(nodes.nbr_jaccard > lo) & (nodes.nbr_jaccard <= hi)]
        sens[lab] = {"nodes": int(len(g)), "median_cos": round(float(g.cos.median()), 4) if len(g) else None,
                     "p5_cos": round(float(g.cos.quantile(0.05)), 4) if len(g) else None}
    rho_all = spearmanr(nodes.cos, nodes.nbr_jaccard).correlation if nodes.nbr_jaccard.nunique() > 1 else np.nan
    rho_deg = spearmanr(nodes.cos, nodes.deg_change.abs()).correlation if nodes.deg_change.nunique() > 1 else np.nan
    s["sensitivity"] = {
        "cos_by_nbr_jaccard_bin": sens,
        "spearman_cos_vs_nbr_jaccard_pooled": None if np.isnan(rho_all) else round(float(rho_all), 4),
        "spearman_cos_vs_abs_deg_change_pooled": None if np.isnan(rho_deg) else round(float(rho_deg), 4),
        "per_pair_spearman_quantiles": q(ok.spearman_cos_vs_nbr_jaccard),
        "nbr_jaccard_quantiles": q(nodes.nbr_jaccard),
    }
    return s


def plots(results):
    names = list(results)
    fig, ax = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4))
    for a, n in zip(ax, names):
        a.hist(results[n]["offd"], bins=80, range=(-1, 1), color="#4C72B0")
        a.set_title(n, fontsize=10); a.set_xlabel("cosine, different nodes, same snapshot")
    ax[0].set_ylabel("count (sampled pairs)")
    fig.suptitle("Fig A. Within-snapshot cosine between DIFFERENT nodes (collapse check)")
    fig.tight_layout(); fig.savefig(OUT / "figA_within_snapshot_offdiag_cos.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4))
    for a, n in zip(ax, names):
        nd = results[n]["nodes"]
        a.hist(nd.cos, bins=80, range=(-1, 1), alpha=0.6, density=True, label="matched (same node)", color="#1f1f1f")
        a.hist(nd.mismatched_cos.dropna(), bins=80, range=(-1, 1), alpha=0.6, density=True, label="random mismatch", color="#DD8452")
        a.set_title(n, fontsize=10); a.set_xlabel("cosine z_t vs z_t+1")
    ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
    fig.suptitle("Fig B. Persistent nodes: matched vs randomly mismatched cosine (all consecutive pairs)")
    fig.tight_layout(); fig.savefig(OUT / "figB_matched_vs_mismatched.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, len(names), figsize=(4 * len(names), 3.4))
    edges = np.linspace(0, 1, 11)
    for a, n in zip(ax, names):
        nd = results[n]["nodes"]
        groups = [nd.cos[(nd.nbr_jaccard >= lo) & ((nd.nbr_jaccard < hi) if hi < 1 else (nd.nbr_jaccard <= hi))].values
                  for lo, hi in zip(edges[:-1], edges[1:])]
        keep = [i for i, g in enumerate(groups) if len(g)]
        a.boxplot([groups[i] for i in keep], positions=[(edges[i] + edges[i + 1]) / 2 for i in keep], widths=0.07,
                  showfliers=False, manage_ticks=False)
        a.set_xlim(0, 1); a.set_title(n, fontsize=10); a.set_xlabel("neighbour-set Jaccard of node (t vs t+1)")
    ax[0].set_ylabel("matched cosine")
    fig.suptitle("Fig C. Matched-node cosine vs change in the node's own neighbourhood (boxes: 5-95% hidden outliers)")
    fig.tight_layout(); fig.savefig(OUT / "figC_cos_vs_neighbourhood_change.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(len(names), 1, figsize=(11, 2.6 * len(names)))
    for a, n in zip(ax, names):
        nd, pr = results[n]["nodes"], results[n]["pairs"]
        g = nd.groupby("t")
        t = np.array(sorted(nd.t.unique()))
        a.fill_between(t, g.cos.quantile(0.05).reindex(t), g.cos.quantile(0.95).reindex(t), color="#1f1f1f", alpha=0.15, lw=0)
        a.plot(t, g.cos.median().reindex(t), color="#1f1f1f", lw=1.2, label="matched median (band 5-95%)")
        a.plot(t, g.mismatched_cos.median().reindex(t), color="#DD8452", lw=1.2, label="random-mismatch median")
        for x in pr[pr.status != "ok"].t:
            a.axvline(x, color="red", ls=":", lw=1)
        for x in pr[pr.split.str.contains("->")].t:
            a.axvline(x, color="gray", ls="--", lw=0.8)
        a.set_ylim(-1, 1.02); a.set_ylabel("cosine"); a.set_title(n, fontsize=10, loc="left")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[-1].set_xlabel("pair index t (G_t, G_t+1); red dotted = no persistent nodes, grey dashed = split boundary pair")
    fig.suptitle("Fig D. Per-pair distribution of matched-node cosine over time")
    fig.tight_layout(); fig.savefig(OUT / "figD_matched_cos_over_time.png", dpi=140); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results, summary = {}, {}
    for name in LINKPRED_DATASETS:
        d, ck, snaps, pairs, nodes, offd = run(name)
        snaps.to_csv(OUT / f"{name}_per_snapshot.csv", index=False)
        pairs.to_csv(OUT / f"{name}_per_pair.csv", index=False)
        nodes.to_csv(OUT / f"{name}_per_node_matched.csv.gz", index=False)
        summary[name] = summarize(name, ck, snaps, pairs, nodes, offd)
        results[name] = {"nodes": nodes, "pairs": pairs, "offd": offd}
        print(f"[{name}] done: {len(snaps)} snapshots, {len(pairs)} pairs, {len(nodes)} matched node rows", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    plots(results)


if __name__ == "__main__":
    main()
