"""Within-session reproducibility of the candidate frequency and of the distance (split halves of every block).

Each 340-s block's four residualised node time courses (primary configuration) are split into their first and second half
(by time, scrubbed samples removed). Robust correlations give one six-edge pattern per half; distances use the primary HC
template (full baseline blocks; leave-one-out for controls). Reported per group: how often the two halves select the same
candidate frequency (chance 1/4), the within-participant rank agreement of the four active distances between halves, the
split-half reliability of the baseline distance across participants, and the cross-validated comparison of the candidate
chosen on the first half with the sham and baseline blocks of the second half (null: a randomly chosen active frequency).

Gap sensitivity: the same statistics with 20, 40 and 60 s of the retained samples left out around the midpoint of every block
(half of the gap on each side), and the autocorrelation of the node time courses at these lags.
    uv run python analysis/split_half_reliability.py   -> results/split_half/{split_half_edges.csv, split_half_summary.csv,
                                                          split_half_gap_sensitivity.csv, node_autocorrelation.csv}
"""
import pathlib, sys, numpy as np, pandas as pd, scipy.io as sio
from scipy import stats
ROOT = pathlib.Path(__file__).resolve().parents[1]
from robust_fc import robust_corrcoef
from fc_core import edges, load_fc
OUT = ROOT / "results/split_half"; OUT.mkdir(parents=True, exist_ok=True)
CONFIG = "primary"; CONDS = ["RS0", "Sham", "2Hz", "10Hz", "25Hz", "40Hz", "RS1"]; ACT = ["2Hz", "10Hz", "25Hz", "40Hz"]
GAPS = [20, 40, 60]; ecols = [f"e{k}" for k in range(6)]
cohort = pd.read_csv(ROOT / "inputs/cohort.csv"); cohort = cohort[cohort.primary == 1]

def half_edges(ts, k=0):
    """Six-edge pattern of the first and of the second half of the retained samples; k samples are left out on each side of the midpoint."""
    good = np.isfinite(ts).all(1); x = ts[good]; n = len(x); h = n // 2
    return [edges(robust_corrcoef(x[:h - k])), edges(robust_corrcoef(x[h + k:]))], n

data = {}
for _, r in cohort.iterrows():
    m = sio.loadmat(ROOT / f"results/pipeline/{CONFIG}/participants/{r.ID}.mat", squeeze_me=True)
    data[r.ID] = (r.group, m["TS"][:, :, :4], float(np.atleast_1d(m["Q"]["Fs"])[0]))
# full-block HC baseline template from the primary FC file (the paper's template), LOO for controls
hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(ROOT / f"results/pipeline/{CONFIG}/FC.mat")
E_hc = edges(hc[..., :4, :4])[:, conds.index("RS0")]; template_full = E_hc.mean(0)
def template_for(pid): return template_full if pid not in ids_hc else np.delete(E_hc, ids_hc.index(pid), 0).mean(0)

def edge_table(gap_s=0):
    """Edges and distance to the HC template for both halves of every block, with gap_s seconds left out between the halves."""
    rows = []
    for pid, (group, TS, fs) in data.items():
        k = int(round(gap_s * fs / 2))
        for ci, cond in enumerate(CONDS):
            (e1, e2), n = half_edges(TS[ci], k); rows.append(dict(ID=pid, group=group, condition=cond, half=1, n=n, **{f"e{k}": v for k, v in enumerate(e1)}))
            rows.append(dict(ID=pid, group=group, condition=cond, half=2, n=n, **{f"e{k}": v for k, v in enumerate(e2)}))
    E = pd.DataFrame(rows); E["d"] = [1 - np.corrcoef(template_for(pid), v)[0, 1] for pid, v in zip(E.ID, E[ecols].to_numpy())]
    return E

def summarise(E):
    W = E.pivot_table(index=["group", "ID", "half"], columns="condition", values="d")
    summary = []
    for g in ("MDD", "HC"):
        h1 = W.xs((g, 1), level=("group", "half")); h2 = W.xs((g, 2), level=("group", "half"))
        c1, c2 = h1[ACT].idxmin(1), h2[ACT].idxmin(1); agree = (c1 == c2); n = len(agree)
        p_binom = stats.binomtest(int(agree.sum()), n, 0.25, alternative="greater").pvalue
        rank = [stats.spearmanr(h1.loc[i, ACT], h2.loc[i, ACT])[0] for i in h1.index]
        rel_base = stats.spearmanr(h1["RS0"], h2["RS0"])[0]; rel_all = np.median([stats.spearmanr(h1[c], h2[c])[0] for c in CONDS])
        best_vs_other = np.median(h2.loc[h1.index, ACT].to_numpy()[np.arange(n), [ACT.index(c) for c in c1]] - h2[ACT].median(1).to_numpy())
        # Cross-validated comparison with sham and baseline: the candidate chosen on half 1 is evaluated on half 2 against the
        # half-2 sham / baseline distance; null = one of the four active frequencies chosen at random per participant
        # (20,000 draws), so the best-of-four selection plays no role.
        rng = np.random.default_rng(20261103); h2a = h2.loc[h1.index]; A2 = h2a[ACT].to_numpy(); d_sel2 = A2[np.arange(n), [ACT.index(c) for c in c1]]; cv = {}
        for lab, ref in (("sham", h2a["Sham"].to_numpy()), ("baseline", h2a["RS0"].to_numpy())):
            obs = float(np.median(ref - d_sel2)); null = np.array([np.median(ref - A2[np.arange(n), rng.integers(0, 4, n)]) for _ in range(20000)])
            cv.update({f"cv_closer_than_{lab}": int((ref - d_sel2 > 0).sum()), f"cv_median_advantage_over_{lab}": obs, f"cv_null_median_{lab}": float(np.median(null)),
                       f"cv_p_{lab}": float((np.sum(null >= obs) + 1) / (len(null) + 1)), f"cv_wilcoxon_p_{lab}": float(stats.wilcoxon(ref, d_sel2).pvalue)})
        summary.append(dict(group=g, n=n, same_candidate=int(agree.sum()), chance=n / 4, p_binomial=p_binom, median_rank_rho=float(np.median(rank)),
                            rank_rho_positive=int(np.sum(np.array(rank) > 0)), split_half_rho_baseline=rel_base, median_split_half_rho_all_conditions=rel_all,
                            half2_distance_of_half1_candidate_minus_median=best_vs_other, **cv))
    return pd.DataFrame(summary)

E = edge_table(); S = summarise(E); E.to_csv(OUT / "split_half_edges.csv", index=False); S.to_csv(OUT / "split_half_summary.csv", index=False)
print(S.round(3).to_string(index=False)); print("samples per half (median):", int(E.n.median() // 2))

# Gap sensitivity: the summary statistics with a gap between the halves (gap 0 = the analysis above). The gap is counted in
# retained samples, so with scrubbed samples near the midpoint the halves are at least this far apart in time.
fs = float(np.median([v[2] for v in data.values()])); half = int(E.n.median() // 2); G = []
for gap in [0] + GAPS:
    Sg = S.copy() if gap == 0 else summarise(edge_table(gap)); Sg.insert(1, "gap_s", gap)
    Sg.insert(2, "half_s", round((half - int(round(gap * fs / 2))) / fs, 1)); G.append(Sg)
G = pd.concat(G, ignore_index=True); G.to_csv(OUT / "split_half_gap_sensitivity.csv", index=False)
print("\ngap sensitivity"); print(G[["group", "gap_s", "half_s", "same_candidate", "p_binomial", "median_rank_rho", "split_half_rho_baseline",
                                    "cv_closer_than_sham", "cv_median_advantage_over_sham", "cv_null_median_sham", "cv_p_sham"]].round(4).to_string(index=False))

# Autocorrelation of the node time courses (all participants, blocks and nodes) at the lags of the gaps
def acf(x, k): x = x - x.mean(); return float((x[:-k] * x[k:]).sum() / (x * x).sum())
A = []
for pid, (group, TS, f) in data.items():
    for ci in range(len(CONDS)):
        x = TS[ci]; x = x[np.isfinite(x).all(1)]; A += [[acf(x[:, node], int(round(lag * f))) for lag in GAPS] for node in range(4)]
A = np.array(A); AC = pd.DataFrame(dict(lag_s=GAPS, n_series=len(A), median=np.median(A, 0), p05=np.percentile(A, 5, 0), p95=np.percentile(A, 95, 0)))
AC.to_csv(OUT / "node_autocorrelation.csv", index=False); print("\nautocorrelation of the node time courses"); print(AC.round(3).to_string(index=False))
