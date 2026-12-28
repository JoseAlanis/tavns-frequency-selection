"""Stimulation intensity as a covariate.

Current was calibrated per participant and frequency to the same percept, so current and frequency are confounded across a
participant's active blocks by design. Only within-participant and within-frequency questions are asked:
  1. repeated-measures correlation (within-participant centring) between the change from baseline in FC-pattern distance and
     (a) current, (b) charge per second (current x 300 us x frequency), per group, bootstrap interval over participants;
  2. whether the candidate frequency coincides with the participant's highest / lowest current more often than chance;
  3. MDD vs HC calibrated current per frequency (median difference with bootstrap interval; nominal Mann-Whitney p).
Distances: primary configuration, fixed references (MDD: full HC template; HC: own-ID-excluded template), from session_change.py.

    uv run python analysis/intensity_covariate.py
Outputs: results/intensity/{intensity_long.csv, intensity_covariate.csv, summary.md}
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/intensity"
FREQS = [2, 10, 25, 40]
ACT = [f"{f} Hz" for f in FREQS]
PW = 300e-6  # s


def rmcorr(df, x, y):
    """Within-participant correlation: Pearson r of participant-centred x and y (Bakdash & Marusich 2017)."""
    g = df.groupby("ID")
    xc = df[x] - g[x].transform("mean"); yc = df[y] - g[y].transform("mean")
    if np.ptp(xc) == 0:
        return np.nan
    return float(np.corrcoef(xc, yc)[0, 1])


def boot_rmcorr(df, x, y, rng, nboot=10000):
    ids = df.ID.unique(); parts = {i: df[df.ID == i] for i in ids}; out = np.empty(nboot)
    for b in range(nboot):
        draw = rng.choice(ids, len(ids))
        d = pd.concat([parts[i].assign(ID=f"{i}_{k}") for k, i in enumerate(draw)])
        out[b] = rmcorr(d, x, y)
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(20260924)
    clin = pd.read_csv(ROOT / "results/tables/participants_clinical_scores.csv").set_index("ID")
    dist = pd.read_csv(ROOT / "results/session_change/condition_distances_primary.csv")
    dist = dist[dist.analysis == "primary"].pivot_table(index=["ID", "group"], columns="condition", values="distance").reset_index()
    rows = []
    for r in dist.itertuples(index=False):
        rec = r._asdict(); ID, grp = rec["ID"], rec["group"]
        for f, a in zip(FREQS, ACT):
            cur = clin.loc[ID, f"intensity_{f}Hz_uA"] / 1000.0
            rows.append(dict(ID=ID, group=grp, frequency=a, current_mA=cur, charge_uC_per_s=cur * 1e3 * PW * f,
                             d_active=dist.set_index("ID").loc[ID, a], d_baseline=dist.set_index("ID").loc[ID, "RS0"]))
    long = pd.DataFrame(rows); long["delta"] = long.d_active - long.d_baseline
    long.to_csv(OUT / "intensity_long.csv", index=False)

    L = ["# Stimulation intensity as a covariate (primary configuration)", "",
         "Current was calibrated per frequency to the same percept, so across a participant's blocks current and frequency are",
         "confounded by design. Within-participant correlations below describe whether, beyond this shared pattern, the block with",
         "more current (or charge per second) shows a larger change from baseline; they cannot separate intensity from frequency.", ""]
    # 1. rmcorr
    res = []
    L += ["## 1. Within-participant (repeated-measures) correlation of the change from baseline with intensity", ""]
    for g in ("MDD", "HC"):
        sub = long[long.group == g]
        for cov in ("current_mA", "charge_uC_per_s"):
            r = rmcorr(sub, cov, "delta"); ci = boot_rmcorr(sub, cov, "delta", rng)
            res.append(dict(analysis="rmcorr", group=g, covariate=cov, estimate=r, ci_lo=ci[0], ci_hi=ci[1], n=sub.ID.nunique()))
            L.append(f"- {g}, {cov}: r_rm = {r:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] (n = {sub.ID.nunique()} participants x 4 blocks; bootstrap over participants, conditional on the fixed HC references)")
    fr = long.groupby(["ID"]).apply(lambda d: stats.spearmanr(d.current_mA, [2, 10, 25, 40]).statistic if d.current_mA.nunique() > 1 else np.nan)
    L += ["", f"- confound check: within-participant Spearman of current with frequency, median {np.nanmedian(fr):+.2f} "
          f"({(fr < 0).sum()} of {fr.notna().sum()} participants negative); charge per second rises with frequency in every participant: "
          f"{bool((long.groupby('ID').apply(lambda d: stats.spearmanr(d.charge_uC_per_s, [2,10,25,40]).statistic) > 0).all())}", ""]
    # 2. candidate coincidence (MDD)
    L += ["## 2. Candidate frequency versus the participant's current ranking (MDD)", ""]
    m = long[long.group == "MDD"]; hi = lo = 0; exp_hi = exp_lo = 0.0; n = 0
    for ID, d in m.groupby("ID"):
        cand = d.loc[d.d_active.idxmin(), "frequency"]; cur = d.set_index("frequency").current_mA
        top = cur[cur == cur.max()].index; bot = cur[cur == cur.min()].index
        hi += cand in top; lo += cand in bot; exp_hi += len(top) / 4; exp_lo += len(bot) / 4; n += 1
    # null: the candidate is one of the four blocks chosen at random
    null_hi, null_lo = [], []
    groups = list(m.groupby("ID"))
    for _ in range(10000):
        h = l = 0
        for ID, d in groups:
            k = rng.integers(0, 4); cur = d.current_mA.to_numpy()
            h += cur[k] == cur.max(); l += cur[k] == cur.min()
        null_hi.append(h); null_lo.append(l)
    p_hi = (np.sum(np.array(null_hi) >= hi) + 1) / 10001; p_lo = (np.sum(np.array(null_lo) >= lo) + 1) / 10001
    res += [dict(analysis="candidate_is_highest_current", group="MDD", estimate=hi, expected=exp_hi, p_nominal=p_hi, n=n),
            dict(analysis="candidate_is_lowest_current", group="MDD", estimate=lo, expected=exp_lo, p_nominal=p_lo, n=n)]
    L += [f"- candidate = block with the highest current: {hi} of {n} (expected by chance {exp_hi:.1f}; one-sided nominal p = {p_hi:.2f})",
          f"- candidate = block with the lowest current: {lo} of {n} (expected {exp_lo:.1f}; p = {p_lo:.2f}); ties counted for every tied block", ""]
    # 3. group difference in current per frequency
    L += ["## 3. Calibrated current, MDD versus HC, per frequency", "", "| frequency | HC median (mA) | MDD median (mA) | difference MDD - HC [95 % CI] | Mann-Whitney p (nominal) |", "|---|---:|---:|---|---:|"]
    for a in ACT:
        h = long[(long.group == "HC") & (long.frequency == a)].current_mA.to_numpy(); d = long[(long.group == "MDD") & (long.frequency == a)].current_mA.to_numpy()
        bd = [np.median(rng.choice(d, len(d))) - np.median(rng.choice(h, len(h))) for _ in range(10000)]; ci = np.percentile(bd, [2.5, 97.5])
        p = stats.mannwhitneyu(d, h).pvalue
        res.append(dict(analysis="current_group_difference", group="MDD-HC", covariate=a, estimate=np.median(d) - np.median(h), ci_lo=ci[0], ci_hi=ci[1], p_nominal=p, n=len(d) + len(h)))
        L.append(f"| {a} | {np.median(h):.2f} | {np.median(d):.2f} | {np.median(d) - np.median(h):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {p:.3f} |")
    pd.DataFrame(res).to_csv(OUT / "intensity_covariate.csv", index=False)
    (OUT / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
