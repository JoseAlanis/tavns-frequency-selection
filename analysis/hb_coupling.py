"""Cross-chromophore coupling diagnostic on the channel exports (HbO, HbR and HbT configurations).

Reports the sign and magnitude of the HbO-HbR (and HbO-HbT) correlation on the retained samples, before and after the
nuisance regression, for the four nodes, the regressor channels (short channels, FT9-F9, FT10-F10) and the held-out
extracerebral controls (P9, P10); the variances; per-step spectra per chromophore; and, when the assembled FC files
exist, the agreement of the baseline template distances and candidate frequencies across chromophores. These are
descriptive consistency checks across chromophores derived from the same optical measurements; they do not classify
signals as neural or systemic.

    uv run python analysis/hb_coupling.py [--smoke]
Outputs: results/hb_coupling/{hb_coupling.csv, hb_coupling_summary.csv, hb_spectra.csv, hb_distance_agreement.csv, hb_coupling_summary.md}
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io, stats

from node_aggregation import CONDITIONS, aggregate
from fc_core import candidate_frequency, cdist, edges, hc_template, load_fc

ROOT = Path(__file__).resolve().parents[1]
CTRL = {"FT9F9": ((11, 11), "control_regressor"), "FT10F10": ((19, 19), "control_regressor"),
        "P9": ((15, 15), "control_heldout"), "P10": ((23, 23), "control_heldout")}
NODES = ["mPFC", "IPL", "dPPC", "LTC"]


def load(config, pid):
    path = ROOT / "results/pipeline" / config / "participants" / f"{pid}.mat"
    if not path.exists():
        raise FileNotFoundError(f"Missing export {path}")
    return io.loadmat(path, simplify_cells=True)


def assert_aligned(a, b, pid, what):
    ok = np.array_equal(a["pairs97"], b["pairs97"]) and list(a["info"]["conditions"]) == list(b["info"]["conditions"])
    for x, y in zip(a["channels"], b["channels"]):
        ok &= (x["condition"] == y["condition"] and float(x["Fs"]) == float(y["Fs"]) and float(x["onset"]) == float(y["onset"])
               and np.asarray(x["XC_pre"]).shape == np.asarray(y["XC_pre"]).shape and np.array_equal(x["chgood"], y["chgood"])
               and np.array_equal(x["smask"], y["smask"])
               and (np.array_equal(x["regressors"], y["regressors"]) if "regressors" in x and "regressors" in y else True))
    if not ok:
        raise AssertionError(f"{pid}: {what} exports are not aligned (IDs, conditions, probe order, Fs, onset, samples, masks)")


def corr(x, y, mask):
    x, y = np.asarray(x, float)[mask], np.asarray(y, float)[mask]
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 10 or np.ptp(x[good]) == 0 or np.ptp(y[good]) == 0:
        return np.nan, int(good.sum())
    return float(np.corrcoef(x[good], y[good])[0, 1]), int(good.sum())


def boot_median(values, rng, nboot=2000):
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(v) < 3:                                   # median without an interval for tiny samples (smoke runs)
        return float(np.median(v)), np.nan, np.nan, len(v)
    idx = rng.integers(0, len(v), size=(nboot, len(v)))
    b = np.median(v[idx], axis=1)
    return float(np.median(v)), *np.percentile(b, [2.5, 97.5]), len(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="use the smoke_* exports of the first HC and first MDD participant")
    ap.add_argument("--hbo-config", default="primary"); ap.add_argument("--hbr-config", default="hbr"); ap.add_argument("--hbt-config", default="hbt")
    ap.add_argument("--cohort", type=Path, default=ROOT / "inputs/cohort.csv")
    ap.add_argument("--out", type=Path, default=None); ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--include-non-primary", action="store_true", help="also include the non-primary participants of the cohort file")
    A = ap.parse_args(argv)
    configs = {"hbo": A.hbo_config, "hbr": A.hbr_config, "hbt": A.hbt_config}
    cohort = pd.read_csv(A.cohort)
    if not A.include_non_primary:
        cohort = cohort[cohort.primary == 1]
    if A.smoke:
        configs = {k: "smoke_" + v for k, v in configs.items()}
        cohort = pd.concat([cohort[cohort.group == "HC"].head(1), cohort[cohort.group == "MDD"].head(1)])
    out = A.out or (ROOT / "results/hb_coupling" / ("smoke" if A.smoke else "full"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(A.seed)
    rows, spectra, first = [], [], {}
    for row in cohort.itertuples(index=False):
        m = {k: load(t, row.ID) for k, t in configs.items()}
        for k in ("hbr", "hbt"):
            assert_aligned(m["hbo"], m[k], row.ID, f"hbo/{k}")
            if m[k]["info"]["rules"]["chromophore"] != k or m["hbo"]["info"]["rules"].get("chromophore", "hbo") != "hbo":
                raise AssertionError(f"{row.ID}: chromophore metadata does not match the configurations")
        pairs = np.asarray(m["hbo"]["pairs97"]); short = pairs[:, 1] > 30
        w = np.asarray(m["hbo"]["nodeW"], float).copy(); w[w < .01] = 0; w[short] = 0
        definition = dict(weights=w, minimum=2)
        ctrl_idx = {k: int(np.flatnonzero((pairs == v[0]).all(axis=1))[0]) for k, v in CTRL.items()}
        ref_channel = int(w[:, 0].argmax())
        for c, cond in enumerate(CONDITIONS):
            blocks = {k: m[k]["channels"][c] for k in configs}
            mask = np.asarray(blocks["hbo"]["smask"], bool); good = np.asarray(blocks["hbo"]["chgood"], bool)
            reg = np.asarray(blocks["hbo"].get("regressors", blocks["hbr"]["regressors"]), bool)   # identical across chromophores by construction
            for stage in ("pre", "post"):
                X = {k: np.asarray(blocks[k][f"XC_{stage}"], np.float64).T for k in configs}   # T x 97
                ts = {k: aggregate(X[k], definition)[0] for k in configs}
                for j, node in enumerate(NODES):
                    r1, n = corr(ts["hbo"][:, j], ts["hbr"][:, j], mask); r2, _ = corr(ts["hbo"][:, j], ts["hbt"][:, j], mask)
                    rows.append(dict(ID=row.ID, group=row.group, condition=cond, signal_class="node", signal=node, stage=stage,
                                     r_hbo_hbr=r1, r_hbo_hbt=r2, var_hbo=np.nanvar(ts["hbo"][mask, j]), var_hbr=np.nanvar(ts["hbr"][mask, j]),
                                     var_hbt=np.nanvar(ts["hbt"][mask, j]), n_samples=n, regressor=False))
                for name, (pair, cls) in CTRL.items():
                    i = ctrl_idx[name]
                    if good[i]:
                        r1, n = corr(X["hbo"][:, i], X["hbr"][:, i], mask); r2, _ = corr(X["hbo"][:, i], X["hbt"][:, i], mask)
                        rows.append(dict(ID=row.ID, group=row.group, condition=cond, signal_class=cls, signal=name, stage=stage,
                                         r_hbo_hbr=r1, r_hbo_hbt=r2, var_hbo=np.nanvar(X["hbo"][mask, i]), var_hbr=np.nanvar(X["hbr"][mask, i]),
                                         var_hbt=np.nanvar(X["hbt"][mask, i]), n_samples=n, regressor=bool(reg[i])))
                for i in np.flatnonzero(short & good):
                    r1, n = corr(X["hbo"][:, i], X["hbr"][:, i], mask); r2, _ = corr(X["hbo"][:, i], X["hbt"][:, i], mask)
                    rows.append(dict(ID=row.ID, group=row.group, condition=cond, signal_class="short", signal=f"S{pairs[i,0]}D{pairs[i,1]}", stage=stage,
                                     r_hbo_hbr=r1, r_hbo_hbt=r2, var_hbo=np.nanvar(X["hbo"][mask, i]), var_hbr=np.nanvar(X["hbr"][mask, i]),
                                     var_hbt=np.nanvar(X["hbt"][mask, i]), n_samples=n, regressor=bool(reg[i])))
            if c == 0 and row.group not in first:
                first[row.group] = row.ID
                for k in configs:
                    for step, sp in blocks[k]["spectra"].items():
                        f = np.asarray(sp["frequency"], float).ravel(); p = np.asarray(sp["power"], float)[:, ref_channel]
                        spectra.extend(dict(chromophore=k, config=configs[k], ID=row.ID, step=step, channel=f"S{pairs[ref_channel,0]}D{pairs[ref_channel,1]}",
                                            frequency=fi, power=pi) for fi, pi in zip(f, p))
        print(f"{row.ID}: coupling computed", flush=True)
    table = pd.DataFrame(rows); table.to_csv(out / "hb_coupling.csv", index=False)
    pd.DataFrame(spectra).to_csv(out / "hb_spectra.csv", index=False)

    # ---- summary: participant means over blocks (all blocks; baseline only), then medians with bootstrap intervals over participants
    summary = []
    for scope, sub in (("all_blocks", table), ("baseline", table[table.condition == "RS0"])):
        per = sub.groupby(["ID", "group", "signal_class", "signal", "stage"], as_index=False)[["r_hbo_hbr", "r_hbo_hbt", "var_hbo", "var_hbr"]].mean()
        for (cls, sig, stage), g in per.groupby(["signal_class", "signal", "stage"]):
            for grp, gg in [("all", g)] + list(g.groupby("group")):
                med, lo, hi, n = boot_median(gg.r_hbo_hbr, rng)
                med2, lo2, hi2, _ = boot_median(gg.r_hbo_hbt, rng)
                summary.append(dict(scope=scope, signal_class=cls, signal=sig, stage=stage, group=grp, n_participants=n,
                                    median_r_hbo_hbr=med, ci_lo=lo, ci_hi=hi, median_r_hbo_hbt=med2, ci_lo_hbt=lo2, ci_hi_hbt=hi2,
                                    median_var_ratio_hbr_hbo=float(np.nanmedian(gg.var_hbr / gg.var_hbo))))
    summary = pd.DataFrame(summary); summary.to_csv(out / "hb_coupling_summary.csv", index=False)

    # ---- distance and candidate agreement across chromophores (assembled files only)
    agree = []
    fc_paths = {k: ROOT / "results/pipeline" / t / "FC.mat" for k, t in configs.items()}
    if all(p.exists() for p in fc_paths.values()):
        dist, cand = {}, {}
        for k, p in fc_paths.items():
            hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(p)
            E_hc, E_mdd = edges(hc[..., :4, :4]), edges(mdd[..., :4, :4]); i0 = conds.index("RS0")
            template = hc_template(E_hc, i0)
            D = np.array([[cdist(E_mdd[s, c], template) for c in range(7)] for s in range(len(ids_mdd))])
            dist[k] = pd.Series(D[:, i0], index=ids_mdd); cand[k] = pd.Series(candidate_frequency(D, conds)["candidate"], index=ids_mdd)
        for a, b in (("hbo", "hbr"), ("hbo", "hbt"), ("hbr", "hbt")):
            shared = dist[a].index.intersection(dist[b].index)
            rho = stats.spearmanr(dist[a][shared], dist[b][shared]).statistic
            same = int((cand[a][shared] == cand[b][shared]).sum())
            agree.append(dict(pair=f"{a}-{b}", n_shared=len(shared), spearman_baseline_distance=rho, candidate_agreement=same,
                              candidate_agreement_text=f"{same}/{len(shared)}"))
        pd.DataFrame(agree).to_csv(out / "hb_distance_agreement.csv", index=False)

    # ---- report
    L = [f"# Cross-chromophore coupling ({', '.join(f'{k}: {t}' for k, t in configs.items())})", "",
         f"Participants: {len(cohort)} ({dict(cohort.group.value_counts())}); Pearson r on the retained samples; participant means over blocks,",
         "median and 95% bootstrap interval over participants. Regressor channels (short, FT9-F9, FT10-F10 when good) are unchanged by the",
         "regression by construction, so their pre and post values coincide. P9/P10 are held out and residualised.", "",
         "Descriptive consistency across chromophores from the same optical measurements: negative node-level HbO-HbR coupling is",
         "consistent with, but does not establish, a cerebral haemodynamic origin; a weak HbR result may reflect lower signal-to-noise.", "",
         "## Median HbO-HbR correlation (all blocks, all participants)", "", "| class | signal | stage | n | median r [95% CI] | median r(HbO,HbT) | var HbR / var HbO |", "|---|---|---|---:|---|---:|---:|"]
    view = summary.query("scope == 'all_blocks' and group == 'all'")
    for r in view.itertuples():
        L.append(f"| {r.signal_class} | {r.signal} | {r.stage} | {r.n_participants} | {r.median_r_hbo_hbr:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {r.median_r_hbo_hbt:+.2f} | {r.median_var_ratio_hbr_hbo:.2f} |")
    L += ["", "## By group (post-regression nodes, all blocks)", ""]
    for r in summary.query("scope == 'all_blocks' and group != 'all' and stage == 'post' and signal_class == 'node'").itertuples():
        L.append(f"- {r.group} {r.signal}: median r {r.median_r_hbo_hbr:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], n = {r.n_participants}")
    if agree:
        L += ["", "## Baseline distance and candidate agreement across chromophores (own HC template per chromophore)", ""]
        L += [f"- {a['pair']}: Spearman of baseline distances {a['spearman_baseline_distance']:.2f} over {a['n_shared']} MDD; candidate agreement {a['candidate_agreement_text']}" for a in agree]
    else:
        L += ["", "(assembled FC files not present for all three chromophores; distance agreement skipped)"]
    L += ["", f"Files: hb_coupling.csv (block level), hb_coupling_summary.csv, hb_spectra.csv (reference channel S{pairs[ref_channel,0]}D{pairs[ref_channel,1]}, first HC/MDD, baseline)"]
    (out / "hb_coupling_summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
