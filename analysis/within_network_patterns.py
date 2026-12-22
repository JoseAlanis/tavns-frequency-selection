"""Within-network FC-pattern distances for the networks the montage covers besides the DMN.

Does the baseline severity association also appear for the within-network pattern of other networks? Same recipe as the
primary four-node analysis, at the same granularity:
nodes = Schaefer network x region (A/B/C sub-networks and hemispheres pooled; the visual network, one region, is split by
hemisphere); channel weight = forward-model weight summed over the region's parcels; every long channel is assigned
exclusively to its best region and dropped below 1 %; a node needs >= 2 structural channels and >= 2 retained channels in a
block; node time courses are weighted averages of the residualised channels (channel export XC_post), robust correlation
on the retained samples; HC baseline template; correlation distance; Spearman with HAMD-17 (permutation p, fixed-template
and template-rebuilding bootstrap CIs); max-statistic correction over the within-network family. Regions are kept when
available (>= 2 retained channels in all seven blocks) in at least --min-share of the primary participants, so that the
other networks use as many edges as the montage supports without losing most of the sample.

    uv run python analysis/within_network_patterns.py [--min-share 0.8]   -> results/within_network/
"""
import argparse, json, pathlib, re, sys
import numpy as np, pandas as pd, scipy.io as sio
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
from fc_core import edges, cdist, spearman_perm
from robust_fc import robust_corrcoef
from pattern_statistics import rank_correlation, bootstrap_template, clinical_family

CONFIG = "primary"; CONDS = ["RS0", "Sham", "2 Hz", "10 Hz", "25 Hz", "40 Hz", "RS1"]
NETWORKS = ["Default", "Cont", "DorsAttn", "SomMot", "Vis", "SalVentAttn"]; SPLIT_HEMI = {"Vis"}
LABEL = {"Default": "Default (regions)", "Cont": "Control", "DorsAttn": "Dorsal attention", "SomMot": "Somatomotor", "Vis": "Visual", "SalVentAttn": "Salience/ventral attention"}


def family(net):
    return "Vis" if net.startswith("Vis") else re.sub(r"[ABC]$", "", net)


def region_weights(weights, channels, long):
    """97 x R matrix of summed parcel weights per network_region (hemisphere-split for SPLIT_HEMI networks); exclusive, 1 % floor."""
    w = weights.assign(net=weights.network.map(family))
    w["node"] = np.where(w.net.isin(SPLIT_HEMI), w.net + "_" + w.region + "_" + w.hemi, w.net + "_" + w.region)
    table = w.pivot_table(index="channel", columns="node", values="weight", aggfunc="sum", fill_value=0).reindex(channels, fill_value=0)
    W = table.to_numpy(float); winner = W.argmax(1)
    W = W * (np.arange(W.shape[1])[None, :] == winner[:, None]); W[(W < .01) | ~long[:, None]] = 0
    return pd.DataFrame(W, index=channels, columns=table.columns)


def node_series(X, good, W):
    """Weighted node averages of the retained channels (renormalised weights); nodes with < 2 retained channels are NaN."""
    w = W * good[:, None]; counts = (w > 0).sum(0); den = w.sum(0)
    ts = np.nan_to_num(X).T @ np.divide(w, den, out=np.zeros_like(w), where=den > 0); ts[:, counts < 2] = np.nan   # bad channels are NaN in the export and carry zero weight
    return ts, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--min-share", type=float, default=0.8)
    ap.add_argument("--nperm", type=int, default=10000); ap.add_argument("--nboot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results/within_network")
    A = ap.parse_args(argv); OUT = A.out; OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(ROOT / "inputs/cohort.csv"); cohort = cohort[cohort.primary == 1].reset_index(drop=True)
    clin = pd.read_csv(ROOT / "results/tables/participants_clinical_scores.csv").set_index("ID")
    weights = pd.read_csv(ROOT / "inputs/channel_parcel_weights.csv")
    first = sio.loadmat(ROOT / f"results/pipeline/{CONFIG}/participants/{cohort.ID[0]}.mat", simplify_cells=True)
    pairs = np.asarray(first["pairs97"], int); channels = [f"S{s}D{d}" for s, d in pairs]; long = pairs[:, 1] <= 30
    Wreg = region_weights(weights, channels, long)
    prim = pd.read_csv(ROOT / "inputs/node_assignment.csv")
    Wprim = prim.pivot_table(index="channel", columns="node", values="weight", fill_value=0).reindex(channels, fill_value=0)[["mPFC", "IPL", "dPPC", "LTC"]].to_numpy(float)

    # ---- pass 1: per participant and block, retained channels -> node availability; verify the primary FC is reproduced
    avail = np.zeros((len(cohort), 7, Wreg.shape[1]), bool); data = {}
    for s, row in cohort.iterrows():
        m = sio.loadmat(ROOT / f"results/pipeline/{CONFIG}/participants/{row.ID}.mat", simplify_cells=True)
        assert np.array_equal(np.asarray(m["pairs97"], int), pairs) and [c.replace(" ", "") for c in CONDS] == list(m["info"]["conditions"])
        blocks = []
        for c, b in enumerate(m["channels"]):
            X = np.asarray(b["XC_post"], float); good = np.asarray(b["chgood"], bool); mask = np.asarray(b["smask"], bool)
            ts, _ = node_series(X, good, Wprim); fc = robust_corrcoef(ts[mask])
            diff = np.nanmax(np.abs(fc - np.asarray(m["FC"][c], float)))
            if not diff < 1e-5:
                raise AssertionError(f"primary FC not reproduced for {row.ID} block {c}: {diff:.2g}")
            _, counts = node_series(X, good, Wreg.to_numpy()); avail[s, c] = counts >= 2; blocks.append((X, good, mask))
        data[row.ID] = blocks
        print(f"{row.ID}: primary FC reproduced", flush=True)
    share = avail.all(1).mean(0)                                   # share of participants with the node in all seven blocks
    structural = (Wreg.to_numpy() > 0).sum(0)
    nodes = pd.DataFrame(dict(node=Wreg.columns, network=[n.split("_")[0] for n in Wreg.columns], structural_channels=structural, share_available=share))
    nodes["kept"] = (nodes.structural_channels >= 2) & (nodes.share_available >= A.min_share)
    nodes.to_csv(OUT / "node_definitions.csv", index=False)
    Wreg.index.name = "channel"
    Wreg.loc[:, nodes.kept.to_numpy()].reset_index().melt(id_vars="channel", var_name="node", value_name="weight").query("weight > 0").to_csv(OUT / "node_weights.csv", index=False)

    # ---- pass 2: within-network edges per network, participant and block
    sets = {}
    for net in NETWORKS:
        labels = nodes[(nodes.network == net) & nodes.kept].node.tolist()
        if len(labels) < 2:
            print(f"{net}: {len(labels)} usable region(s) -> no within-network edge"); continue
        sets[net] = labels
    hamd = clin.loc[cohort.ID, ["HAMD24", "HAMD17"]].to_numpy(float); is_hc = (cohort.group == "HC").to_numpy(); is_mdd = ~is_hc
    rng = np.random.default_rng(A.seed); rows, dist_rows, features = [], [], {}
    for net, labels in sets.items():
        W = Wreg[labels].to_numpy(); K = len(labels); E = K * (K - 1) // 2
        edge = np.full((len(cohort), 7, E), np.nan)
        for s, row in cohort.iterrows():
            for c, (X, good, mask) in enumerate(data[row.ID]):
                ts, counts = node_series(X, good, W)
                if (counts >= 2).all():
                    edge[s, c] = edges(robust_corrcoef(ts[mask]))
        ok0 = np.isfinite(edge[:, 0]).all(1); hc_ok = is_hc & ok0; mdd_ok = is_mdd & ok0
        template = edge[hc_ok, 0].mean(0)
        if E == 1:                                                   # single edge: absolute deviation from the template value
            d = np.abs(edge[:, :, 0] - template[0]); kind = "single edge, absolute deviation"
        else:
            d = np.array([[cdist(edge[s, c], template) for c in range(7)] for s in range(len(cohort))]); kind = f"{K} nodes, {E} edges"
        for s, row in cohort.iterrows():
            for c in range(7):
                dist_rows.append(dict(network=net, ID=row.ID, group=row.group, condition=CONDS[c], distance=d[s, c]))
        x = d[mdd_ok, 0]; y17 = hamd[mdd_ok, 1]; y24 = hamd[mdd_ok, 0]
        feat = np.full(is_mdd.sum(), np.nan); feat[ok0[is_mdd]] = x; features[net] = feat
        rho, p, ci_fixed = spearman_perm(x, y17, rng, nperm=A.nperm, nboot=A.nboot)
        rho24, p24, ci24 = spearman_perm(x, y24, rng, nperm=A.nperm, nboot=A.nboot)
        if E == 1:
            ci_rebuild = [np.nan, np.nan]
        else:
            boot = []
            hc_e, mdd_e = edge[hc_ok, 0], edge[mdd_ok, 0]
            ci_rb, _ = bootstrap_template(hc_e, mdd_e, np.column_stack([y24, y17]), "correlation", rng, A.nboot); ci_rebuild = ci_rb[:, 1]
        loo = [stats.spearmanr(np.delete(x, k), np.delete(y17, k)).statistic for k in range(len(x))]
        rows.append(dict(network=net, label=LABEL[net], definition=kind, nodes="; ".join(f"{l.split('_', 1)[1]} ({int((W[:, k] > 0).sum())})" for k, l in enumerate(labels)),
                         n_hc=int(hc_ok.sum()), n_mdd=int(mdd_ok.sum()), rho_hamd17=rho, p_hamd17=p, ci_fixed_lo=ci_fixed[0], ci_fixed_hi=ci_fixed[1],
                         ci_rebuild_lo=ci_rebuild[0], ci_rebuild_hi=ci_rebuild[1], loo_min=min(loo), loo_max=max(loo), rho_hamd24=rho24, p_hamd24=p24,
                         median_d_mdd=float(np.median(x)), median_d_hc=float(np.median(d[hc_ok, 0])) if E > 1 else np.nan))
        print(f"{net}: {kind}; n HC {hc_ok.sum()}, MDD {mdd_ok.sum()}; rho17 {rho:+.2f} p {p:.3f} fixed [{ci_fixed[0]:+.2f}, {ci_fixed[1]:+.2f}] rebuild [{ci_rebuild[0]:+.2f}, {ci_rebuild[1]:+.2f}]", flush=True)
    # ---- primary four-node analysis through the same code path, as the reference row
    FC = np.array([sio.loadmat(ROOT / f"results/pipeline/{CONFIG}/participants/{pid}.mat", simplify_cells=True)["FC"] for pid in cohort.ID])
    e4 = edges(FC[:, 0]); t4 = e4[is_hc].mean(0); d4 = np.array([cdist(v, t4) for v in e4[is_mdd]])
    rho4, p4, ci4 = spearman_perm(d4, hamd[is_mdd, 1], rng, nperm=A.nperm, nboot=A.nboot)
    ci4r, _ = bootstrap_template(e4[is_hc], e4[is_mdd], hamd[is_mdd], "correlation", rng, A.nboot)
    rows.insert(0, dict(network="DMN_primary", label="DMN, four nodes (primary)", definition="4 nodes, 6 edges", nodes="mPFC (8); IPL (7); dPPC (8); LTC (11)", n_hc=int(is_hc.sum()), n_mdd=int(is_mdd.sum()),
                        rho_hamd17=rho4, p_hamd17=p4, ci_fixed_lo=ci4[0], ci_fixed_hi=ci4[1], ci_rebuild_lo=ci4r[0, 1], ci_rebuild_hi=ci4r[1, 1], loo_min=np.nan, loo_max=np.nan,
                        rho_hamd24=np.nan, p_hamd24=np.nan, median_d_mdd=float(np.median(d4)), median_d_hc=np.nan))
    # ---- exploratory family: one common permutation across the within-network features (both scales)
    fam, skipped = clinical_family(features, hamd[is_mdd], np.random.default_rng(A.seed + 1), nperm=A.nperm)
    S = pd.DataFrame(rows)
    f17 = fam[fam.scale == "HAMD17"].set_index("feature"); S["p_maxstat_hamd17"] = S.network.map(f17.p_maxstat)
    S.to_csv(OUT / "within_network_summary.csv", index=False); fam.to_csv(OUT / "family_maxstat.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(OUT / "within_network_distances.csv", index=False)
    (OUT / "provenance.json").write_text(json.dumps(dict(config=CONFIG, min_share=A.min_share, nperm=A.nperm, nboot=A.nboot, seed=A.seed, networks=sets), indent=1))
    L = ["# Within-network FC-pattern distances of the montage-covered networks", "",
         f"Rule: region kept with >= 2 structural channels and available in >= {A.min_share:.0%} of the primary participants; template = HC baseline mean; distance = 1 - r (single edge: |e - template|).", "",
         "| network | definition | nodes (channels) | n HC/MDD | HAMD-17 rho | p | fixed-template CI | template-rebuilding CI | LOO range | max-stat p | HAMD-24 rho (p) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        L.append(f"| {r.label} | {r.definition} | {r.nodes} | {r.n_hc}/{r.n_mdd} | {r.rho_hamd17:+.2f} | {r.p_hamd17:.3f} | [{r.ci_fixed_lo:+.2f}, {r.ci_fixed_hi:+.2f}] | [{r.ci_rebuild_lo:+.2f}, {r.ci_rebuild_hi:+.2f}] | {r.loo_min:+.2f} to {r.loo_max:+.2f} | {r.p_maxstat_hamd17 if pd.notna(r.p_maxstat_hamd17) else float('nan'):.3f} | {r.rho_hamd24:+.2f} ({r.p_hamd24:.3f}) |")
    L += ["", "## Regions", "", nodes.to_string(index=False)]
    (OUT / "summary.md").write_text("\n".join(L)); print("\n".join(L[:4 + len(S) + 2]))


if __name__ == "__main__":
    main()
