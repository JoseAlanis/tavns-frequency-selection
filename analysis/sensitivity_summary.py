"""Sensitivity of the baseline association to the sample, the processing configuration and the chromophore (Table S3).

Every cell: six upper-triangle edges of the four nodes -> HC baseline template (arithmetic mean) -> correlation distance
-> Spearman rho vs HAMD-17 and HAMD-24 with a nominal two-sided permutation p and a bootstrap interval that resamples
both groups and rebuilds the HC template in every draw (pattern_statistics.bootstrap_template). Cells that share the
primary cohort use the same participant draws, so paired bootstrap differences against the primary configuration are
also reported, together with the agreement of the candidate frequencies with the primary configuration.

Cells: the primary configuration; the primary configuration without the MDD participant with the fewest retained dPPC
channels at baseline (sparsest posterior coverage); the primary configuration with the participants who pass quality
control only when the short-channel requirement is waived (FC_all_passing.mat); the relaxed block rule; the
configuration without the extracerebral regressors (four-node correlations recomputed from the exported node time
courses); the alternative pipeline (its own cohort); the explicit high-pass filters; the scaling-kept configuration;
HbR and HbT. These are descriptive sensitivity analyses of one pre-specified test; p values are nominal.

    uv run python analysis/sensitivity_summary.py [--allow-missing] [--nboot 10000] [--nperm 10000]
Outputs: results/sensitivity/{sensitivity_table.csv, candidates_long.csv, recomputed_<cell>.npz, provenance.json}
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import io, stats

from pattern_statistics import distances, rank_correlation
from fc_core import candidate_frequency, edges, load_fc, spearman_perm
from robust_fc import robust_corrcoef

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sensitivity"
COHORT = ROOT / "inputs/cohort.csv"
CLINICAL = ROOT / "results/tables/participants_clinical_scores.csv"
SCALES = ("HAMD17", "HAMD24")
REFERENCE = "primary"
WREM, WKEEP = "wavelet sym8 six-level, scaling removed", "wavelet sym8 six-level, scaling kept"
NONE_FILT = "none (broadband)"
PIPE = "results/pipeline"
FOUR = "robust corrcoef, four nodes only"
# label, path, chromophore, drift, filter, filter order, estimator, nodes, cohort note
CELLS = [
    dict(cell="primary", label="Primary configuration", path=f"{PIPE}/primary/FC.mat",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="primary_excluding_sparsest", label="Participant with the sparsest posterior coverage excluded", path=f"{PIPE}/primary/FC.mat", exclude="sparsest_dppc",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary minus one MDD participant"),
    dict(cell="primary_including_no_short_channel", label="Participant without a usable short channel included (extracerebral regressors only)", path=f"{PIPE}/primary/FC_all_passing.mat",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary plus the non-primary participants"),
    dict(cell="block_rule_45", label="Block rule relaxed to 45 good long channels", path=f"{PIPE}/block_rule_45/FC.mat",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="relaxed block rule"),
    dict(cell="no_extracerebral", label="Without the extracerebral regressors (short-channel regression only)", path=f"{PIPE}/no_extracerebral", fc_from="node_time_series",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR + " (recomputed from the node time courses)", nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="alternative_pipeline", label="Alternative pipeline: atlas-based channel weights, SCI $\\geq$ 0.8, regression on region time series", path="results/alternative_pipeline/FC.mat",
         chromophore="HbO", drift=WREM, filter=NONE_FILT, filter_order="-", estimator="robust corrcoef, region-level short-channel regression, atlas weights", nodes="mPFC, IPL, precuneus, LTC", cohort="own cohort"),
    dict(cell="highpass_0.04", label="Scaling kept, explicit high-pass 0.04 Hz before the regression", path=f"{PIPE}/highpass_0.04/FC.mat",
         chromophore="HbO", drift=WKEEP + " + Butterworth(3) high-pass 0.04 Hz, filtfilt", filter="high-pass 0.04 Hz", filter_order="before regression", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="highpass_0.01", label="Scaling kept, explicit high-pass 0.01 Hz before the regression", path=f"{PIPE}/highpass_0.01/FC.mat",
         chromophore="HbO", drift=WKEEP + " + Butterworth(3) high-pass 0.01 Hz, filtfilt", filter="high-pass 0.01 Hz", filter_order="before regression", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="scaling_kept", label="Wavelet scaling coefficients kept (slow fluctuations not removed)", path=f"{PIPE}/scaling_kept/FC.mat",
         chromophore="HbO", drift=WKEEP, filter=NONE_FILT, filter_order="-", estimator=FOUR, nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="hbr", label="HbR in place of HbO", path=f"{PIPE}/hbr/FC.mat",
         chromophore="HbR", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR + " (own nuisance fit)", nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
    dict(cell="hbt", label="HbT (HbO + HbR before the regression) in place of HbO", path=f"{PIPE}/hbt/FC.mat",
         chromophore="HbT", drift=WREM, filter=NONE_FILT, filter_order="-", estimator=FOUR + " (own nuisance fit)", nodes="mPFC, IPL, dPPC, LTC", cohort="primary"),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sparsest_dppc_participant(cohort):
    """MDD participant of the primary cohort with the fewest retained dPPC channels in the baseline block."""
    q = pd.read_csv(ROOT / f"{PIPE}/primary/blocks_qc.csv")
    mdd = set(cohort.ID[(cohort.primary == 1) & (cohort.group == "MDD")])
    q = q[(q.condition == "RS0") & q.ID.isin(mdd)].sort_values(["n_dPPC", "ID"])
    if len(q) > 1 and q.n_dPPC.iloc[0] == q.n_dPPC.iloc[1]:
        raise ValueError("The sparsest posterior coverage is not unique; name the participant explicitly")
    return q.ID.iloc[0]


def recomputation_fingerprint(fc_file, participant_files):
    """Identify the data and estimator used to recompute edges from node time courses."""
    here = Path(__file__).resolve().parent
    sources = dict(schema=1, fc=sha(fc_file),
                   participants=[(p.name, sha(p)) for p in participant_files],
                   code={name: sha(here / name) for name in ("sensitivity_summary.py", "robust_fc.py", "fc_core.py")},
                   numpy=np.__version__, scipy=scipy.__version__)
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def load_cell(cell, cohort, cache_dir):
    """Return ids_hc, ids_mdd, E_hc, E_mdd (subject x 7 x 6), conditions, source path."""
    path = ROOT / cell["path"]
    recompute = cell.get("fc_from") == "node_time_series"
    fc_file = path / "FC.mat" if recompute else path
    if not fc_file.exists():
        raise FileNotFoundError(f"{cell['cell']}: missing {fc_file.relative_to(ROOT)}")
    hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(fc_file)
    if recompute:
        cache = cache_dir / f"recomputed_{cell['cell']}.npz"
        fingerprint = recomputation_fingerprint(fc_file, [path / "participants" / f"{pid}.mat" for pid in ids_hc + ids_mdd])
        cache_ok = False
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                cache_ok = ("fingerprint" in z and str(z["fingerprint"].item()) == fingerprint
                            and list(z["ids_hc"]) == ids_hc and list(z["ids_mdd"]) == ids_mdd)
                if cache_ok:
                    E_hc, E_mdd = z["E_hc"], z["E_mdd"]
        if not cache_ok:
            def from_time_series(ids):
                E = np.full((len(ids), 7, 6), np.nan)
                for s, pid in enumerate(ids):
                    m = io.loadmat(path / "participants" / f"{pid}.mat", simplify_cells=True)
                    if list(m["info"]["node_labels"])[:4] != ["mPFC", "IPL", "dPPC", "LTC"]:
                        raise ValueError(f"Unexpected node order in {pid}")
                    for c in range(7):
                        E[s, c] = edges(robust_corrcoef(np.asarray(m["TS"][c], float)[:, :4]))
                return E
            E_hc, E_mdd = from_time_series(ids_hc), from_time_series(ids_mdd)
            np.savez_compressed(cache, E_hc=E_hc, E_mdd=E_mdd, ids_hc=np.array(ids_hc), ids_mdd=np.array(ids_mdd), fingerprint=fingerprint)
    else:
        E_hc, E_mdd = edges(hc[..., :4, :4]), edges(mdd[..., :4, :4])
    excluded = []
    if cell.get("exclude") == "sparsest_dppc":
        excluded = [sparsest_dppc_participant(cohort)]
    for x in excluded:
        for ids, E in ((ids_hc, "hc"), (ids_mdd, "mdd")):
            if x in ids:
                k = ids.index(x); ids.pop(k)
                if E == "hc": E_hc = np.delete(E_hc, k, axis=0)
                else: E_mdd = np.delete(E_mdd, k, axis=0)
    # canonical ordering so that matched cohorts share bootstrap draws
    oh, om = np.argsort(ids_hc), np.argsort(ids_mdd)
    return [ids_hc[i] for i in oh], [ids_mdd[i] for i in om], E_hc[oh], E_mdd[om], [c.replace("Hz", " Hz").replace("  ", " ") for c in conds], fc_file, excluded


def draws(n_hc, n_mdd, nboot, seed):
    """Index draws with bootstrap_template's chunked scheme, so identical seeds reproduce its intervals."""
    rng = np.random.default_rng(seed); H, S = [], []
    for start in range(0, nboot, 500):
        count = min(500, nboot - start)
        H.append(rng.integers(n_hc, size=(count, n_hc))); S.append(rng.integers(n_mdd, size=(count, n_mdd)))
    return np.concatenate(H), np.concatenate(S)


def boot_rho(E_hc0, E_mdd0, clinical, H, S):
    template = E_hc0[H].mean(axis=1)
    d = distances(E_mdd0[S], template[:, None, :], "correlation")
    return np.column_stack([rank_correlation(d, clinical[S, k]) for k in range(clinical.shape[1])])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nboot", type=int, default=10000); ap.add_argument("--nperm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260924); ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    A = ap.parse_args(argv); out = A.out; out.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(COHORT); clin = pd.read_csv(CLINICAL).set_index("ID")
    loaded, skipped = {}, []
    for cell in CELLS:
        try:
            loaded[cell["cell"]] = load_cell(cell, cohort, out)
        except FileNotFoundError as e:
            if not A.allow_missing:
                raise
            skipped.append(dict(cell=cell["cell"], reason=str(e)))
    rows, cand_rows, boot_store = [], [], {}
    for cell in CELLS:
        if cell["cell"] not in loaded:
            continue
        ids_hc, ids_mdd, E_hc, E_mdd, conds, src, excluded = loaded[cell["cell"]]
        i0 = conds.index("RS0"); E_hc0, E_mdd0 = E_hc[:, i0], E_mdd[:, i0]
        if not (np.isfinite(E_hc0).all() and np.isfinite(E_mdd0).all()):
            raise ValueError(f"{cell['cell']}: nonfinite baseline edges; inspect before comparison")
        template = E_hc0.mean(axis=0)
        D = distances(E_mdd, template, "correlation")                       # subject x 7
        clinical = clin.loc[ids_mdd, list(SCALES)].to_numpy(float)
        cohort_key = (tuple(ids_hc), tuple(ids_mdd))
        H, S = draws(len(ids_hc), len(ids_mdd), A.nboot, [A.seed, len(ids_hc), len(ids_mdd)])
        boot = boot_rho(E_hc0, E_mdd0, clinical, H, S); boot_store[cell["cell"]] = (cohort_key, boot)
        cand = candidate_frequency(D, conds)
        for k, scale in enumerate(SCALES):
            rho = stats.spearmanr(D[:, i0], clinical[:, k]).statistic
            # one common permutation stream per MDD cohort and scale: identical cohorts share the label permutations
            cohort_hash = int(hashlib.sha256(','.join(ids_mdd).encode()).hexdigest()[:8], 16)
            rng_p = np.random.default_rng([A.seed, 7, k, cohort_hash])
            null = np.array([stats.spearmanr(D[:, i0], rng_p.permutation(clinical[:, k])).statistic for _ in range(A.nperm)])
            p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (A.nperm + 1)
            ci = np.nanpercentile(boot[:, k], [2.5, 97.5])
            rows.append(dict(cell=cell["cell"], label=cell["label"], scale=scale, n_hc=len(ids_hc), n_mdd=len(ids_mdd), rho=rho, p_nominal=p,
                             ci_lo=ci[0], ci_hi=ci[1], ci_method=f"HC+MDD template-rebuilding percentile bootstrap, {A.nboot} draws, marginal",
                             n_boot_finite=int(np.isfinite(boot[:, k]).sum()), nperm=A.nperm, chromophore=cell["chromophore"], drift_method=cell["drift"],
                             filter=cell["filter"], filter_order=cell["filter_order"], estimator=cell["estimator"], nodes=cell["nodes"],
                             cohort=cell["cohort"], excluded=",".join(excluded), source=str(src.relative_to(ROOT)), source_sha256=sha(src),
                             inference="nominal; descriptive sensitivity of one pre-specified test"))
        for s, pid in enumerate(ids_mdd):
            cand_rows.append(dict(cell=cell["cell"], ID=pid, in_cell=True, candidate=cand["candidate"][s], d_baseline=D[s, i0], d_sham=D[s, conds.index("Sham")],
                                  d_selected=cand["selected"][s], advantage=cand["advantage"][s], HAMD17=clinical[s, 0], HAMD24=clinical[s, 1]))
        print(f"{cell['cell']}: n {len(ids_hc)}+{len(ids_mdd)}, rho17 {rows[-2]['rho']:.3f}, rho24 {rows[-1]['rho']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    # ---- paired contrasts against the primary configuration (matched draws only when the cohorts are identical)
    ref_key, ref_boot = boot_store[REFERENCE]
    ref_cand = pd.DataFrame(cand_rows).query("cell == @REFERENCE").set_index("ID").candidate
    for i, row in table.iterrows():
        key, boot = boot_store[row.cell]; k = SCALES.index(row.scale)
        if key == ref_key and row.cell != REFERENCE:
            diff = boot[:, k] - ref_boot[:, k]; ci = np.nanpercentile(diff, [2.5, 97.5])
            table.loc[i, ["delta_rho_vs_reference", "delta_ci_lo", "delta_ci_hi", "delta_method"]] = [
                row.rho - table.query("cell == @REFERENCE and scale == @row.scale").rho.iloc[0], ci[0], ci[1], "paired HC+MDD bootstrap, matched draws"]
        elif row.cell != REFERENCE:
            table.loc[i, "delta_method"] = "cohorts differ; no paired contrast"
        cc = pd.DataFrame(cand_rows).query("cell == @row.cell").set_index("ID").candidate
        shared = cc.index.intersection(ref_cand.index)
        table.loc[i, ["candidate_agreement", "candidate_shared_n"]] = [int((cc[shared] == ref_cand[shared]).sum()), len(shared)]
    table.to_csv(out / "sensitivity_table.csv", index=False)
    cands = pd.DataFrame(cand_rows); all_ids = sorted(cands.ID.unique())
    full = []
    for c in cands.cell.unique():
        sub = cands[cands.cell == c].set_index("ID")
        for pid in all_ids:
            full.append(sub.loc[pid].to_dict() | dict(cell=c, ID=pid) if pid in sub.index else dict(cell=c, ID=pid, in_cell=False))
    pd.DataFrame(full).to_csv(out / "candidates_long.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(dict(seed=A.seed, nboot=A.nboot, nperm=A.nperm, reference=REFERENCE, skipped=skipped,
                                                          cells=[c["cell"] for c in CELLS if c["cell"] in loaded]), indent=2))
    print(table[["cell", "scale", "n_mdd", "rho", "p_nominal", "ci_lo", "ci_hi", "candidate_agreement", "candidate_shared_n"]].to_string())
    if skipped:
        print("skipped:", skipped)


if __name__ == "__main__":
    main()
