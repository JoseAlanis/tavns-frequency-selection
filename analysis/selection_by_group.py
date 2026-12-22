"""Selection-adjusted best-of-four test (fc_core.selection_adjusted_test) for both groups on the fixed references of the
end-of-session analysis (MDD: full HC template; HC: mean pattern of the other controls), plus per-condition medians and a
Friedman test over the four active frequencies per group.
    uv run python analysis/selection_by_group.py   -> results/selection/{selection_adjusted_by_group.csv, frequency_medians_by_group.csv}"""
import pathlib, sys, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
from fc_core import selection_adjusted_test
c = pd.read_csv(ROOT / "results/session_change/condition_distances_primary.csv"); c = c[c.analysis == "primary"]
w = c.pivot_table(index=["group", "ID"], columns="condition", values="distance"); cols = ["Sham", "2 Hz", "10 Hz", "25 Hz", "40 Hz"]
rows = []
for g in ("MDD", "HC"):
    x = w.loc[g][cols]; five = x.to_numpy(); act = five[:, 1:]; best = act.min(1)
    p, obs, null = selection_adjusted_test(five, np.random.default_rng(20261015), nsim=100000, return_null=True)
    rows.append(dict(group=g, n=len(x), closer_than_baseline=int((w.loc[g]["RS0"].to_numpy() - best > 0).sum()), median_reduction_from_baseline=float(np.median(w.loc[g]["RS0"].to_numpy() - best)),
                     closer_than_sham=int((five[:, 0] - best > 0).sum()), median_advantage_over_sham=float(obs), null_median=float(np.median(null)), p_selection_adjusted=float(p)))
S = pd.DataFrame(rows); out = ROOT / "results/selection"; out.mkdir(parents=True, exist_ok=True); S.to_csv(out / "selection_adjusted_by_group.csv", index=False)
print(S.round(3).to_string(index=False))
# Group-level frequency effect: per-condition median distance and a Friedman test over the four active frequencies per group.
from scipy import stats
F = []
for g in ("MDD", "HC"):
    x = w.loc[g]; chi2, pf = stats.friedmanchisquare(*[x[a] for a in cols[1:]])
    F.append(dict(group=g, n=len(x), **{f"median_{k}": float(x[k].median()) for k in ["RS0"] + cols + ["RS1"]}, friedman_chi2_active=float(chi2), friedman_p_active=float(pf)))
F = pd.DataFrame(F); F.to_csv(out / "frequency_medians_by_group.csv", index=False); print(F.round(3).to_string(index=False))
