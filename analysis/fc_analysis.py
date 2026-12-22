"""Template, FC-pattern distances, severity association and candidate frequencies from the four-node DMN FC matrices
of one configuration.

Inputs : results/pipeline/<config>/FC.mat                   (FC_HC_all / FC_MDD_all: subject x condition x 4 x 4,
                                                             node order mPFC, IPL, dPPC, LTC; conditions RS0 ... RS1)
         results/tables/participants_clinical_scores.csv    (HAMD-24, HAMD-17 per participant; from tables/make_table1.py)
Outputs: results/analysis/fc_analysis_<config>.md, fc_distances_<config>.csv, fc_fig3_<config>.csv (leave-one-out, per-edge
         and leave-one-edge-out estimates with bootstrap intervals for both scales; the leave_one_edge_out rows carry
         ci_lo/ci_hi for the change in rho and rho_ci_lo/rho_ci_hi for the recomputed rho, same draws),
         fc_candidates_<config>.csv, fc_selection_null_<config>.npz

Draw order: the HAMD-24 permutation and bootstrap draws come first from the seeded generator and the HAMD-17 draws second,
whatever --scale says; --scale only sets the reporting order and the scale used for the summary lines. The edge-level
bootstraps use a separately seeded stream.

Run:  uv run python analysis/fc_analysis.py [--fc results/pipeline/primary/FC.mat] [--config primary] [--scale HAMD17|HAMD24] [--exclude ID,...]
"""
import argparse, pathlib, numpy as np, pandas as pd, scipy.io as sio
from scipy import stats

from fc_core import (load_fc, edges, edge_indices, hc_template, cdist, candidate_frequency,
                     selection_adjusted_test, spearman_perm as _spearman_perm)
from pattern_statistics import rank_correlation
SCALES = ("HAMD24", "HAMD17")


def bootstrap_rho(x_columns, y, rng, nboot):
    """Paired participant bootstrap of Spearman rho for each column of x (fixed template); 95% percentile interval."""
    x_columns = np.asarray(x_columns, float); y = np.asarray(y, float); n = len(y)
    ci = np.full((x_columns.shape[1], 2), np.nan)
    idx = rng.integers(0, n, size=(nboot, n))
    for k in range(x_columns.shape[1]):
        boot = rank_correlation(x_columns[idx, k], y[idx])
        ci[k] = np.nanpercentile(boot, [2.5, 97.5])
    return ci


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fc", default="results/pipeline/primary/FC.mat"); ap.add_argument("--config", default="primary")
    ap.add_argument("--nperm", type=int, default=10000); ap.add_argument("--nboot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20260819)
    ap.add_argument("--out", type=pathlib.Path, help="Output directory; default results/analysis")
    ap.add_argument("--scale", choices=SCALES, default="HAMD17", help="Scale reported first and used for the summary lines")
    ap.add_argument("--exclude", default="", help="Comma-separated participant IDs to drop before every computation (sensitivity runs)")
    A = ap.parse_args(argv)
    ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/analysis"
    if A.out is not None:
        OUT = A.out
    rng = np.random.default_rng(A.seed)                                 # HAMD-24 first, HAMD-17 second, selection test third
    rng_edges = np.random.default_rng([A.seed, 3])                      # separate stream for the edge-level bootstraps
    excluded = [x.strip() for x in A.exclude.split(",") if x.strip()]

    OUT.mkdir(parents=True, exist_ok=True)
    def spearman_perm(x, y):
        return _spearman_perm(x, y, rng, A.nperm, A.nboot)

    FC_hc, FC_mdd, ids_hc, ids_mdd, conds, nodes, CREATED = load_fc(ROOT / A.fc)
    ALL_NODES = list(nodes); nodes = ALL_NODES[:4]                     # the files carry 4 DMN nodes (+ control channels in FC_ctrl)
    FC_hc_all, FC_mdd_all = FC_hc, FC_mdd; FC_hc, FC_mdd = FC_hc[..., :4, :4], FC_mdd[..., :4, :4]
    try:
        extra = sio.loadmat(ROOT / A.fc, squeeze_me=True)
        if "FC_ctrl_HC_all" in extra:
            ALL_NODES = [str(x) for x in np.atleast_1d(extra["all_node_labels"])]
            n = len(ALL_NODES)
            FC_hc_all = np.asarray(extra["FC_ctrl_HC_all"]).reshape(len(ids_hc), len(conds), n, n)
            FC_mdd_all = np.asarray(extra["FC_ctrl_MDD_all"]).reshape(len(ids_mdd), len(conds), n, n)
    except NotImplementedError:
        pass
    if excluded:
        missing = [x for x in excluded if x not in ids_hc + ids_mdd]
        if missing:
            raise ValueError(f"--exclude IDs not in the file: {missing}")
        kh = [i for i, x in enumerate(ids_hc) if x not in excluded]; km = [i for i, x in enumerate(ids_mdd) if x not in excluded]
        FC_hc, FC_hc_all, ids_hc = FC_hc[kh], FC_hc_all[kh], [ids_hc[i] for i in kh]
        FC_mdd, FC_mdd_all, ids_mdd = FC_mdd[km], FC_mdd_all[km], [ids_mdd[i] for i in km]
    assert FC_hc.shape[1:] == (7, 4, 4) and FC_mdd.shape[1:] == (7, 4, 4)
    iu = np.triu_indices(4, 1)                                   # upper triangle in column-major order: (1,2),(1,3),(2,3),(1,4),(2,4),(3,4)
    order = np.lexsort((iu[0], iu[1]))
    iu = (iu[0][order], iu[1][order])
    edge_names = [f"{nodes[i]}-{nodes[j]}" for i, j in zip(*iu)]
    E_hc, E_mdd = edges(FC_hc), edges(FC_mdd)
    sym_err = max(np.nanmax(np.abs(FC_hc - FC_hc.swapaxes(-1, -2))), np.nanmax(np.abs(FC_mdd - FC_mdd.swapaxes(-1, -2))))

    clin = pd.read_csv(ROOT / "results/tables/participants_clinical_scores.csv").set_index("ID")
    hamd = {s: clin.loc[ids_mdd, s].to_numpy(float) for s in SCALES}
    hamd24, hamd17 = hamd["HAMD24"], hamd["HAMD17"]
    first, second = A.scale, [s for s in SCALES if s != A.scale][0]

    # ------------------------------------------------------------------ template and distances
    i_rs0 = conds.index("RS0"); template = hc_template(E_hc, i_rs0)   # arithmetic mean of the six edges over the controls
    D_mdd = np.array([[cdist(E_mdd[s, c], template) for c in range(7)] for s in range(len(ids_mdd))])
    D_hc = np.array([[cdist(E_hc[s, c], template) for c in range(7)] for s in range(len(ids_hc))])
    dist = pd.DataFrame(D_mdd, index=ids_mdd, columns=conds); dist.index.name = "ID"
    dist["HAMD24"], dist["HAMD17"] = hamd24, hamd17
    dist.to_csv(OUT / f"fc_distances_{A.config}.csv")

    # ------------------------------------------------------------------ severity association (Spearman, permutation p, bootstrap interval)
    rs0 = D_mdd[:, i_rs0]
    res = {}
    res["HAMD24"] = spearman_perm(rs0, hamd24); res["HAMD17"] = spearman_perm(rs0, hamd17)   # fixed draw order (see module docstring)
    fig3 = []
    for scale in SCALES:
        y = hamd[scale]
        loo = [stats.spearmanr(np.delete(rs0, k), np.delete(y, k)).statistic for k in range(len(rs0))]
        fig3 += [dict(kind="loo_mdd", scale=scale, label=ids_mdd[k], rho=loo[k]) for k in range(len(rs0))]
        for k in range(len(ids_hc)):                                   # leave-one-HC-out template
            t = np.delete(E_hc[:, i_rs0, :], k, axis=0).mean(axis=0); d = np.array([cdist(E_mdd[s, i_rs0], t) for s in range(len(ids_mdd))])
            fig3.append(dict(kind="loo_hc_template", scale=scale, label=ids_hc[k], rho=stats.spearmanr(d, y).statistic,
                             rank_stability=stats.spearmanr(rs0, d).statistic))
        dev = np.abs(E_mdd[:, i_rs0, :] - template)                    # single-edge |deviation| from the template
        edge_rho = [stats.spearmanr(dev[:, e], y).statistic for e in range(6)]
        loe = np.column_stack([[cdist(np.delete(E_mdd[s, i_rs0], e), np.delete(template, e)) for s in range(len(ids_mdd))] for e in range(6)])
        loe_rho = [stats.spearmanr(loe[:, e], y).statistic for e in range(6)]
        rho_all = stats.spearmanr(rs0, y).statistic
        ci_dev = bootstrap_rho(dev, y, rng_edges, A.nboot)
        idx = rng_edges.integers(0, len(y), size=(A.nboot, len(y)))     # paired draws for delta rho = rho(edge removed) - rho(all edges)
        boot_all = rank_correlation(rs0[idx], y[idx])
        for e in range(6):
            boot_e = rank_correlation(loe[idx, e], y[idx]); ci_delta = np.nanpercentile(boot_e - boot_all, [2.5, 97.5])
            fig3.append(dict(kind="edge_deviation", scale=scale, label=edge_names[e], rho=edge_rho[e], ci_lo=ci_dev[e, 0], ci_hi=ci_dev[e, 1]))
            rho_ci = np.nanpercentile(boot_e, [2.5, 97.5])               # interval of the recomputed rho itself (same draws)
            fig3.append(dict(kind="leave_one_edge_out", scale=scale, label=edge_names[e], rho=loe_rho[e],
                             delta_rho=loe_rho[e] - rho_all, ci_lo=ci_delta[0], ci_hi=ci_delta[1], rho_ci_lo=rho_ci[0], rho_ci_hi=rho_ci[1]))
        fig3.append(dict(kind="whole_network", scale=scale, label="all six edges", rho=res[scale][0], p=res[scale][1],
                         ci_lo=res[scale][2][0], ci_hi=res[scale][2][1]))
    fig3 = pd.DataFrame(fig3); fig3.insert(0, "config", A.config); fig3.to_csv(OUT / f"fc_fig3_{A.config}.csv", index=False)
    loo = fig3.query("kind == 'loo_mdd' and scale == @first").rho.to_numpy()
    ranks = fig3.query("kind == 'loo_hc_template' and scale == @first").rank_stability.to_numpy()
    edge_rhos = fig3.query("kind == 'edge_deviation' and scale == @first").rho.to_numpy()

    # ------------------------------------------------------------------ candidate frequency
    act = [conds.index(c) for c in ("2 Hz", "10 Hz", "25 Hz", "40 Hz")]; i_sham = conds.index("Sham")
    best = D_mdd[:, act].argmin(axis=1); cand = [conds[act[b]] for b in best]
    d_sel = D_mdd[np.arange(len(ids_mdd)), [act[b] for b in best]]; adv = D_mdd[:, i_sham] - d_sel
    margin = np.sort(D_mdd[:, act], axis=1)[:, 1] - np.sort(D_mdd[:, act], axis=1)[:, 0]
    # selection-adjusted permutation: permute the five values (sham + 4 active) within participant, 100000 iterations
    five = D_mdd[:, [i_sham] + act]; nsim = 100000
    p_sel, observed_adv, null_adv = selection_adjusted_test(five, rng, nsim, return_null=True)
    np.savez_compressed(OUT / f"fc_selection_null_{A.config}.npz", null=null_adv, observed=observed_adv, p=p_sel, nsim=nsim)
    candidates = pd.DataFrame(dict(ID=ids_mdd, candidate=cand, d_baseline=rs0, d_sham=D_mdd[:, i_sham], d_selected=d_sel,
                                   advantage=adv, margin=margin, HAMD24=hamd24, HAMD17=hamd17))
    for c in act:
        candidates[f"d_{conds[c].replace(' ', '')}"] = D_mdd[:, c]
    candidates.insert(0, "config", A.config); candidates.to_csv(OUT / f"fc_candidates_{A.config}.csv", index=False)

    # ------------------------------------------------------------------ report
    def line(scale):
        r, p, ci = res[scale]; return f"- {scale[:4]}-{scale[4:]}: rho = {r:.3f}, p = {p:.4f}, CI [{ci[0]:.3f}, {ci[1]:.3f}]"
    L = [f"# FC-pattern analysis ({A.config}; file {A.fc}, created {CREATED})", "",
         f"HC n = {len(ids_hc)}, MDD n = {len(ids_mdd)}; node order {nodes}; edge order {edge_names}; max |FC - FC^T| = {sym_err:.2e}"
         + (f"; excluded by request: {excluded}" if excluded else ""), "",
         "## HC baseline template (mean of the six edges)", "", " | ".join(f"{n}: {v:+.3f}" for n, v in zip(edge_names, template)), "",
         "## Baseline distance vs depression severity (Spearman; two-sided permutation p; participant bootstrap 95% CI, fixed template)", "",
         line(first), line(second),
         f"- leave-one-MDD-out rho ({first}): {min(loo):.3f}–{max(loo):.3f}; leave-one-HC-out template: rank correlation of distances {min(ranks):.3f}–{max(ranks):.3f}",
         f"- single-edge |deviation| vs {first}: " + ", ".join(f"{n} {r:+.2f}" for n, r in zip(edge_names, edge_rhos)), "",
         "## Baseline distances", "", f"- MDD: median {np.median(rs0):.3f}, range {rs0.min():.3f}–{rs0.max():.3f}; HC (own template): median {np.median(D_hc[:, i_rs0]):.3f}, range {D_hc[:, i_rs0].min():.3f}–{D_hc[:, i_rs0].max():.3f}", "",
         "## Candidate connectivity-defined frequency", "",
         "- counts: " + ", ".join(f"{c}: {cand.count(c)}" for c in ("2 Hz", "10 Hz", "25 Hz", "40 Hz")),
         f"- selected active closer than sham: {int((adv > 0).sum())} of {len(adv)}; median sham - selected = {np.median(adv):.3f}; selection-adjusted p = {p_sel:.4f} ({nsim} permutations)",
         f"- selection margin (second best - best): median {np.median(margin):.3f}, range {margin.min():.3f}–{margin.max():.3f}", "",
         "## Per participant (baseline distance, HAMD-24, HAMD-17, candidate, sham - selected)", ""]
    for s, pid in enumerate(ids_mdd):
        L.append(f"- {pid}: d_baseline {rs0[s]:.3f}, HAMD-24 {hamd24[s]:.0f}, HAMD-17 {hamd17[s]:.0f}, candidate {cand[s]}, advantage {adv[s]:+.3f}")
    if len(ALL_NODES) > 4:
        L += ["", f"## Extracerebral control channels ({', '.join(ALL_NODES[4:])}): negative controls", ""]
        ctrl = list(range(4, len(ALL_NODES)))
        # (a) control-to-DMN edges: magnitude and severity association of the mean |r| at baseline
        L.append(f"- DMN-internal edges at baseline, median |r|: MDD {np.nanmedian(np.abs(E_mdd[:, i_rs0])):.2f}, HC {np.nanmedian(np.abs(E_hc[:, i_rs0])):.2f}")
        for c in ctrl:                                                     # each control channel separately (regressor controls vs held-out controls)
            cm_c = np.nanmean(np.abs(FC_mdd_all[:, i_rs0, c, :4]), axis=1); ch_c = np.nanmean(np.abs(FC_hc_all[:, i_rs0, c, :4]), axis=1); okc = np.isfinite(cm_c)
            line_c = f"- {ALL_NODES[c]}: mean |r| to the DMN nodes at baseline MDD {np.nanmedian(cm_c):.2f}, HC {np.nanmedian(ch_c):.2f}"
            if okc.sum() >= 6:
                r24c, p24c, ci24c = spearman_perm(cm_c[okc], hamd24[okc]); line_c += f"; vs HAMD-24 rho = {r24c:.2f}, p = {p24c:.3f}"
            L.append(line_c)
        cm = np.nanmean(np.abs(FC_mdd_all[:, i_rs0][:, ctrl, :][:, :, :4]), axis=(1, 2))
        # (b) frequency effect on control-to-DMN coupling: change from baseline per active condition (median over participants)
        L.append("- control-to-DMN coupling, median change from baseline: " + ", ".join(f"{conds[c]} {np.nanmedian(np.nanmean(np.abs(FC_mdd_all[:, c][:, ctrl, :][:, :, :4]), axis=(1, 2)) - cm):+.3f}" for c in act + [i_sham]))
        # (c) control-control correlations at baseline
        for a in range(len(ctrl)):
            for b in range(a + 1, len(ctrl)):
                lr_m = FC_mdd_all[:, i_rs0, ctrl[a], ctrl[b]]; lr_h = FC_hc_all[:, i_rs0, ctrl[a], ctrl[b]]
                L.append(f"- control-control correlation {ALL_NODES[ctrl[a]]} vs {ALL_NODES[ctrl[b]]} at baseline: MDD median {np.nanmedian(lr_m):.2f}, HC {np.nanmedian(lr_h):.2f}")
        L.append("- control channels missing (NaN) in MDD blocks: " + ", ".join(f"{ALL_NODES[c]} {int(np.isnan(FC_mdd_all[:, :, c, 0]).sum())}" for c in ctrl) + f" of {FC_mdd_all.shape[0]*7}")
    try:
        mm = sio.loadmat(ROOT / A.fc, squeeze_me=True)
        if "FC_pre_MDD_all" in mm:
            pre = np.asarray(mm["FC_pre_MDD_all"], float)[..., :4, :4]
            if excluded:
                pre = pre[[i for i, x in enumerate([str(v) for v in np.atleast_1d(mm["Desired_subjects_MDD"])]) if x not in excluded]]
            post = FC_mdd
            d = edges(post) - edges(pre); L += ["", "## Effect of the channel-level nuisance regression on the DMN edges (MDD, all blocks)", "", f"- median edge change (after - before): {np.nanmedian(d):+.3f}; median |change| {np.nanmedian(np.abs(d)):.3f}; median |r| before {np.nanmedian(np.abs(edges(pre))):.2f}, after {np.nanmedian(np.abs(edges(post))):.2f}"]
    except Exception as e: L.append(f"(before-regression comparison skipped: {e})")
    (OUT / f"fc_analysis_{A.config}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
