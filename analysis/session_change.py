"""End-of-session change after mixed-frequency stimulation: RS0 -> RS1 change in FC-pattern distance, MDD versus HC.

Fixed reference per participant: controls are evaluated against the mean baseline pattern of the other controls (own ID
excluded, every copy in a resample); patients against the full HC pool template ("full" rule) or, as the matched-size
sensitivity, their distances are averaged over the leave-one-HC-out references ("matched" rule). The reference is fixed
across all conditions within a participant and draw.

Primary contrast: difference in mean paired changes (d[RS1] - d[RS0]), MDD minus HC, with a 95 % percentile bootstrap
interval from participant-level resamples drawn independently within each group; each draw rebuilds the references from
the same resampled HC pool for both groups. No permutation of the derived change scores is used and no p value is reported.

    uv run python analysis/session_change.py [--fc results/pipeline/primary/FC.mat --config primary]
Outputs: results/session_change/{estimates,session_change,condition_distances,covariates}_<config>.csv, provenance_<config>.json, summary_<config>.md
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

from pattern_statistics import distances
from fc_core import edges, load_fc

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ["2Hz", "10Hz", "25Hz", "40Hz"]


def loo_references(pool_ids, pool_edges):
    """Mean baseline pattern of the pool excluding every copy of each ID. Returns (unique ids, templates, valid mask)."""
    pool_ids = np.asarray(pool_ids); pool_edges = np.asarray(pool_edges, float)
    uniq = np.unique(pool_ids); total = pool_edges.sum(axis=0); n = len(pool_ids)
    templates = np.full((len(uniq), pool_edges.shape[1]), np.nan); valid = np.zeros(len(uniq), bool)
    for k, u in enumerate(uniq):
        m = pool_ids == u; rest = n - m.sum()
        if rest > 0:
            templates[k] = (total - pool_edges[m].sum(axis=0)) / rest; valid[k] = True
    return uniq, templates, valid


def evaluate(pool_ids, pool_E0, hc_ids, E_hc, E_mdd, rule="full", metric="correlation"):
    """Distances of every HC (own-ID-excluded reference) and MDD (full or matched rule) participant for all conditions.

    pool_ids / pool_E0: the (possibly resampled) HC pool and its baseline edges. hc_ids / E_hc: the HC participants to
    evaluate (subject x condition x edge); E_mdd: MDD participants. Returns (d_hc, d_mdd, ok)."""
    uniq, loo, valid = loo_references(pool_ids, pool_E0)
    idx = {u: k for k, u in enumerate(uniq)}
    ref_hc = np.array([loo[idx[u]] for u in hc_ids])
    ok = all(u in idx and valid[idx[u]] for u in hc_ids)
    d_hc = distances(np.asarray(E_hc, float), ref_hc[:, None, :], metric)
    if rule == "full":
        full = np.asarray(pool_E0, float).mean(axis=0)
        d_mdd = distances(np.asarray(E_mdd, float), full, metric)
    elif rule == "matched":
        ok &= valid.all()
        d_mdd = distances(np.asarray(E_mdd, float)[None], loo[valid][:, None, None, :], metric).mean(axis=0)
    else:
        raise ValueError(rule)
    ok &= bool(np.isfinite(d_hc).all() and np.isfinite(d_mdd).all())
    return d_hc, d_mdd, ok


def paired_change(d, i_rs0, i_rs1):
    return d[:, i_rs1] - d[:, i_rs0]


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a[:, None] - b[None, :]
    return float((diff > 0).mean() - (diff < 0).mean())


def bootstrap_contrast(hc_ids, E_hc, E_mdd, i_rs0, i_rs1, rule, metric, rng, nboot, return_draws=False):
    """Group-stratified participant bootstrap with the HC pool shared by both groups and references rebuilt per draw."""
    hc_ids = np.asarray(hc_ids); n_hc, n_mdd = len(hc_ids), len(E_mdd)
    draws = np.full((nboot, 3), np.nan); invalid = 0; index_log = []
    for b in range(nboot):
        ih = rng.integers(0, n_hc, n_hc); im = rng.integers(0, n_mdd, n_mdd)
        if return_draws:
            index_log.append((ih, im))
        d_hc, d_mdd, ok = evaluate(hc_ids[ih], E_hc[ih, i_rs0], hc_ids[ih], E_hc[ih], E_mdd[im], rule, metric)
        if not ok:
            invalid += 1; continue
        ch, cm = paired_change(d_hc, i_rs0, i_rs1).mean(), paired_change(d_mdd, i_rs0, i_rs1).mean()
        draws[b] = (ch, cm, cm - ch)
    out = dict(draws=draws, n_invalid=invalid, n_valid=int(np.isfinite(draws[:, 2]).sum()))
    if return_draws:
        out["indices"] = index_log
    return out


def covariates(timing, ids):
    rows = []
    for pid in ids:
        g = timing[timing.ID == pid].dropna(subset=["onset_s"]).sort_values("onset_s")
        act = g[g.condition.isin(ACTIVE)]; rs1 = g[g.condition == "RS1"]
        if len(act) == 0 or len(rs1) == 0:
            rows.append(dict(ID=pid, last_frequency=None, trimmed_gap_s=np.nan, order=None)); continue
        last = act.iloc[-1]
        rows.append(dict(ID=pid, last_frequency=last.condition.replace("Hz", " Hz"), trimmed_gap_s=float(rs1.onset_s.iloc[0] - last.end_s),
                         order="-".join(act.condition.str.replace("Hz", ""))))
    return pd.DataFrame(rows)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fc", default="results/pipeline/primary/FC.mat"); ap.add_argument("--config", default="primary")
    ap.add_argument("--nboot", type=int, default=10000); ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--timing", default="inputs/condition_timing.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/session_change")
    A = ap.parse_args(argv); A.out.mkdir(parents=True, exist_ok=True)
    fc_path = ROOT / A.fc
    hc, mdd, ids_hc, ids_mdd, conds, nodes, created = load_fc(fc_path)
    E_hc, E_mdd = edges(hc[..., :4, :4]), edges(mdd[..., :4, :4])
    labels = [c.replace(" ", "") for c in conds]; i_rs0, i_rs1 = labels.index("RS0"), labels.index("RS1")
    if not (np.isfinite(E_hc).all() and np.isfinite(E_mdd).all()):
        raise ValueError("nonfinite edges in the FC input; inspect before running")
    timing = pd.read_csv(ROOT / A.timing); cov = covariates(timing, ids_hc + ids_mdd)
    cov["group"] = ["HC"] * len(ids_hc) + ["MDD"] * len(ids_mdd); cov.to_csv(A.out / f"covariates_{A.config}.csv", index=False)

    analyses = [("primary", "full", "correlation"), ("sensitivity_a_matched_reference", "matched", "correlation"), ("sensitivity_b_cosine", "full", "cosine")]
    est_rows, per_participant, cond_rows = [], None, []
    for name, rule, metric in analyses:
        d_hc, d_mdd, ok = evaluate(ids_hc, E_hc[:, i_rs0], ids_hc, E_hc, E_mdd, rule, metric)
        if not ok:
            raise ValueError(f"{name}: undefined distance in the point estimate")
        ch, cm = paired_change(d_hc, i_rs0, i_rs1), paired_change(d_mdd, i_rs0, i_rs1)
        rng = np.random.default_rng([A.seed, analyses.index((name, rule, metric))])
        boot = bootstrap_contrast(ids_hc, E_hc, E_mdd, i_rs0, i_rs1, rule, metric, rng, A.nboot)
        ci = np.nanpercentile(boot["draws"], [2.5, 97.5], axis=0)
        for k, (q, val) in enumerate((("mean_change_HC", ch.mean()), ("mean_change_MDD", cm.mean()), ("contrast_MDD_minus_HC", cm.mean() - ch.mean()))):
            est_rows.append(dict(config=A.config, analysis=name, reference_rule=rule, metric=metric, quantity=q, estimate=val, ci_lo=ci[0, k], ci_hi=ci[1, k],
                                 n_hc=len(ids_hc), n_mdd=len(ids_mdd), nboot=A.nboot, n_valid_draws=boot["n_valid"], n_invalid_draws=boot["n_invalid"],
                                 ci_method="95 % percentile, group-stratified participant bootstrap, shared resampled HC pool, references rebuilt per draw; approximate, marginal"))
        est_rows += [dict(config=A.config, analysis=name, reference_rule=rule, metric=metric, quantity="median_change_HC", estimate=np.median(ch)),
                     dict(config=A.config, analysis=name, reference_rule=rule, metric=metric, quantity="median_change_MDD", estimate=np.median(cm)),
                     dict(config=A.config, analysis=name, reference_rule=rule, metric=metric, quantity="cliffs_delta_MDD_vs_HC", estimate=cliffs_delta(cm, ch))]
        for g, ids, d in (("HC", ids_hc, d_hc), ("MDD", ids_mdd, d_mdd)):
            cond_rows += [dict(config=A.config, analysis=name, ID=pid, group=g, condition=conds[c], distance=d[s, c]) for s, pid in enumerate(ids) for c in range(len(conds))]
        if name == "primary":
            per_participant = pd.DataFrame(dict(ID=ids_hc + ids_mdd, group=["HC"] * len(ids_hc) + ["MDD"] * len(ids_mdd),
                                                d_RS0=np.r_[d_hc[:, i_rs0], d_mdd[:, i_rs0]], d_RS1=np.r_[d_hc[:, i_rs1], d_mdd[:, i_rs1]], delta=np.r_[ch, cm]))
        print(f"{name}: HC mean change {ch.mean():+.3f}, MDD {cm.mean():+.3f}, contrast {cm.mean() - ch.mean():+.3f} CI [{ci[0, 2]:+.3f}, {ci[1, 2]:+.3f}], invalid draws {boot['n_invalid']}", flush=True)
    est = pd.DataFrame(est_rows); est.to_csv(A.out / f"estimates_{A.config}.csv", index=False)
    per_participant = per_participant.merge(cov.drop(columns="group"), on="ID", how="left"); per_participant.to_csv(A.out / f"session_change_{A.config}.csv", index=False)
    pd.DataFrame(cond_rows).to_csv(A.out / f"condition_distances_{A.config}.csv", index=False)
    prov = dict(source=str(fc_path.relative_to(ROOT)), source_sha256=sha(fc_path), created=created, ids_hc=ids_hc, ids_mdd=ids_mdd, conditions=conds,
                reference_rules={"primary": "HC: own-ID-excluded HC mean; MDD: full HC pool mean", "sensitivity_a": "MDD distances averaged over leave-one-HC-out references"},
                metrics=["correlation", "cosine (sensitivity b)"], bootstrap="group-stratified participant resampling, shared HC pool, references rebuilt per draw, percentile 95 %",
                nboot=A.nboot, seed=A.seed, inference="estimate and approximate marginal CI only; no permutation of derived change scores; no p value",
                timing=A.timing, gap_definition="trimmed analysis-window gap: RS1 onset (trigger + 10 s) minus last active block end (trigger + 350 s)")
    (A.out / f"provenance_{A.config}.json").write_text(json.dumps(prov, indent=2))

    # ---- summary
    P = est[est.analysis == "primary"].set_index("quantity"); Sa = est[est.analysis == "sensitivity_a_matched_reference"].set_index("quantity"); Sb = est[est.analysis == "sensitivity_b_cosine"].set_index("quantity")
    def line(S, q): r = S.loc[q]; return f"{r.estimate:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
    tab = pd.crosstab(cov.group, cov.last_frequency)
    tab_md = "| group | " + " | ".join(str(c) for c in tab.columns) + " |\n|---|" + "---|" * len(tab.columns) + "\n" + "\n".join(
        f"| {g} | " + " | ".join(str(int(v)) for v in tab.loc[g]) + " |" for g in tab.index)
    L = [f"# End-of-session change after mixed-frequency stimulation ({A.config}; {fc_path.name}; HC n = {len(ids_hc)}, MDD n = {len(ids_mdd)})", "",
         "Question fixed before running: does the mean within-participant RS0 -> RS1 change in distance to a fixed HC baseline reference differ",
         "between MDD and HC? HC are a stimulated comparison group, not an unstimulated control. Cumulative exposure, the last block, carryover,",
         "vigilance and drift could contribute and are not separable in this design. A negative change is movement towards the HC reference pattern only.", "",
         "## Primary (correlation distance; HC vs own-ID-excluded reference, MDD vs full HC template)", "",
         f"- mean change HC: {line(P, 'mean_change_HC')}; MDD: {line(P, 'mean_change_MDD')}",
         f"- **contrast MDD - HC: {line(P, 'contrast_MDD_minus_HC')}** (95 % percentile bootstrap CI, {A.nboot} group-stratified participant draws, shared HC pool, references rebuilt; approximate, marginal; invalid draws {int(P.loc['contrast_MDD_minus_HC'].n_invalid_draws)})",
         f"- medians: HC {P.loc['median_change_HC'].estimate:+.3f}, MDD {P.loc['median_change_MDD'].estimate:+.3f}; Cliff's delta (MDD vs HC changes) {P.loc['cliffs_delta_MDD_vs_HC'].estimate:+.2f}",
         f"- baseline distances (primary references): HC median {np.median(per_participant.query('group == \"HC\"').d_RS0):.3f}, MDD median {np.median(per_participant.query('group == \"MDD\"').d_RS0):.3f}; final rest: HC {np.median(per_participant.query('group == \"HC\"').d_RS1):.3f}, MDD {np.median(per_participant.query('group == \"MDD\"').d_RS1):.3f}", "",
         "## Sensitivities (descriptive)", "",
         f"- (a) matched-size references (MDD distances averaged over the 19 leave-one-HC-out references): contrast {line(Sa, 'contrast_MDD_minus_HC')}; "
         f"difference to the primary estimate {Sa.loc['contrast_MDD_minus_HC'].estimate - P.loc['contrast_MDD_minus_HC'].estimate:+.2e} (second-order effect of the 1/18 template perturbations; the LOO templates average to the full template); sign {'unchanged' if np.sign(Sa.loc['contrast_MDD_minus_HC'].estimate) == np.sign(P.loc['contrast_MDD_minus_HC'].estimate) else 'changed'}",
         f"- (b) cosine distance: contrast {line(Sb, 'contrast_MDD_minus_HC')}; HC {line(Sb, 'mean_change_HC')}, MDD {line(Sb, 'mean_change_MDD')}", "",
         "## Covariates (recorded, not tested)", "", "Last active frequency by group:", "", tab_md, "",
         f"Trimmed analysis-window gap to RS1 (s): HC median {cov.query('group == \"HC\"').trimmed_gap_s.median():.1f} ({cov.query('group == \"HC\"').trimmed_gap_s.min():.0f}-{cov.query('group == \"HC\"').trimmed_gap_s.max():.0f}), "
         f"MDD median {cov.query('group == \"MDD\"').trimmed_gap_s.median():.1f} ({cov.query('group == \"MDD\"').trimmed_gap_s.min():.0f}-{cov.query('group == \"MDD\"').trimmed_gap_s.max():.0f}); "
         f"{cov.order.nunique()} distinct active orders. The gap includes the 10-s trims at both ends and is not a physiological washout interval.", "",
         "## Per participant (primary)", ""]
    for r in per_participant.itertuples():
        L.append(f"- {r.ID} ({r.group}): d_RS0 {r.d_RS0:.3f}, d_RS1 {r.d_RS1:.3f}, change {r.delta:+.3f}; last {r.last_frequency}, gap {r.trimmed_gap_s:.0f} s, order {r.order}")
    (A.out / f"summary_{A.config}.md").write_text("\n".join(L) + "\n"); print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
