"""Evaluate the main pipeline's quality rules on exported SCI / PSP arrays.

Defaults match run_variants.py: SCI >= 0.7 and PSP >= 0.1 in >= 60 % of windows;
>= 63 of 89 long channels; >= 2 retained channels per exclusive forward-model
DMN node (1 % weight floor); >= 210 seconds after window scrubbing. Duration is
retained samples / Fs. A good short channel is required unless the configured
fallback permits regression with the FT9-F9 / FT10-F10 extracerebral channels.

Inputs: results/qc/<ID>_<condition>.mat (matlab/pipeline/qc_export.m),
        inputs/channel_parcel_weights.csv, inputs/cohort.csv.
Outputs: results/qc/qc_rule_blocks<suffix>.csv and qc_rule_summary<suffix>.md.
Every participant needs all seven distinct conditions. This evaluates quality
and regressor availability; final assembly also checks finite connectivity.

    uv run python analysis/qc_rules.py [--block-pass 0.7 --win-min 3.5]
    uv run python analysis/qc_rules.py --ss-fallback exclude  # require short channels
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io

from node_aggregation import FOUR, WEIGHTS, four_node_definition

ROOT = Path(__file__).resolve().parents[1]
CONDS = ["RS0", "Sham", "2Hz", "10Hz", "25Hz", "40Hz", "RS1"]
NODES = list(FOUR)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sci", type=float, default=0.7); ap.add_argument("--psp", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.6); ap.add_argument("--block-pass", type=float, default=0.7)
    ap.add_argument("--node-min", type=int, default=2); ap.add_argument("--win-long-frac", type=float, default=0.7)
    ap.add_argument("--win-min", type=float, default=3.5, help="minimum retained samples / Fs, in minutes (default 210 seconds)")
    ap.add_argument("--ss-fallback", choices=["exclude", "skip", "extracerebral"], default="extracerebral",
                    help="behavior without a good short channel; default matches run_variants.py")
    ap.add_argument("--qc", type=Path, default=ROOT / "results/qc")
    ap.add_argument("--out", type=Path, default=None, help="output directory; default the QC input directory")
    ap.add_argument("--out-suffix", default="")
    return ap.parse_args(argv)


def load_block(path):
    m = io.loadmat(path, squeeze_me=True, struct_as_record=False)
    sci, psp = np.asarray(m["sci"], float), np.asarray(m["psp"], float)
    if sci.ndim == 1:
        sci, psp = sci[:, None], psp[:, None]
    if sci.shape[0] != 97 and sci.shape[1] == 97:
        sci, psp = sci.T, psp.T
    ml = np.asarray(m["MeasList"])
    pairs = ml[ml[:, 3] == ml[:, 3].min()][:, :2].astype(int)
    info = m["info"]
    assert sci.shape == psp.shape == (97, int(info.n_windows)) and len(pairs) == 97
    # The quality arrays use QT channel order; the short flags use probe order.
    probe_pairs = zip(np.asarray(m["link_source"]).ravel(), np.asarray(m["link_detector"]).ravel())
    short_by_pair = dict(zip(probe_pairs, np.asarray(m["link_short"], bool).ravel()))
    short = np.array([short_by_pair[tuple(pair)] for pair in pairs], bool)
    return dict(ID=str(info.ID), group=str(info.group), condition=str(info.condition), sci=sci, psp=psp,
                pairs=pairs, short=short, n_windows=int(info.n_windows), fs=float(info.fs),
                samp_per_window=int(info.samp_per_window), n_samples=int(info.n_samples))


def evaluate_block(b, weights, args, primary):
    """Evaluate a block in QT channel order with the same coverage and duration rules as MATLAB."""
    gw = (b["sci"] >= args.sci) & (b["psp"] >= args.psp)
    good = gw.mean(axis=1) >= args.frac
    long_ = ~b["short"]
    if long_.sum() != 89:
        raise ValueError("Expected the study montage's 89 long and 8 short channels")
    r = dict(ID=b["ID"], group=b["group"], condition=b["condition"], primary=b["ID"] in primary,
             n_windows=b["n_windows"], good_total=int(good.sum()), good_long=int((good & long_).sum()),
             good_short=int((good & b["short"]).sum()),
             block_pass=bool((good & long_).sum() >= np.ceil(args.block_pass * 89)),
             cell_good_frac_long=round(float(gw[long_].mean()), 3))
    definition = four_node_definition(weights, b["pairs"])
    node_ok = True
    for k, name in enumerate(definition["labels"]):
        w = definition["weights"][:, k]
        idx = (w > 0) & long_
        retained = idx & good
        r[f"{name}_n"] = int(idx.sum()); r[f"{name}_good"] = int(retained.sum())
        r[f"{name}_wshare"] = float(w[retained].sum() / w[idx].sum()) if idx.any() else np.nan
        r[f"{name}_win_ok_frac"] = float((gw[idx].sum(axis=0) >= args.node_min).mean())
        node_ok &= retained.sum() >= args.node_min
    r["node_pass"] = bool(node_ok)
    keep_ch = good & long_
    usable = (gw[keep_ch].mean(axis=0) >= args.win_long_frac if keep_ch.any()
              else np.zeros(b["n_windows"], bool))
    # Match MATLAB's smask, including a truncated last window and any uncovered tail.
    starts = np.arange(b["n_windows"]) * b["samp_per_window"]
    samples = np.clip(b["n_samples"] - starts, 0, b["samp_per_window"])
    r["kept_windows"] = int(usable.sum()); r["kept_samples"] = int(samples[usable].sum())
    r["kept_seconds"] = r["kept_samples"] / b["fs"]
    r["kept_minutes"] = r["kept_seconds"] / 60
    r["minutes"] = float(samples.sum() / b["fs"] / 60)
    r["kept_frac"] = float(usable.mean())
    r["window_pass"] = r["kept_seconds"] >= args.win_min * 60
    r["ss_ok"] = r["good_short"] >= 1
    extra = np.array([tuple(pair) in ((11, 11), (19, 19)) for pair in b["pairs"]])
    r["regression_ok"] = bool(r["ss_ok"] or args.ss_fallback == "skip" or
                              (args.ss_fallback == "extracerebral" and (good & extra).any()))
    r["all_pass"] = r["block_pass"] and r["node_pass"] and r["window_pass"] and r["regression_ok"]
    return r


def participant_summary(df):
    per = df.groupby("ID").agg(group=("group", "first"), primary=("primary", "first"),
                               block=("block_pass", "all"), node=("node_pass", "all"),
                               window=("window_pass", "all"), short=("ss_ok", "all"),
                               regression=("regression_ok", "all"), all=("all_pass", "all"),
                               min_good=("good_long", "min"), min_kept_min=("kept_minutes", "min"))
    per["complete"] = df.groupby("ID").condition.agg(lambda c: len(c) == len(CONDS) and set(c) == set(CONDS))
    per["all"] &= per.complete
    return per


def main(argv=None):
    A = parse_args(argv)
    OUT = A.out or A.qc
    cohort = pd.read_csv(ROOT / "inputs/cohort.csv")
    primary = set(cohort.ID[cohort.primary == 1])
    weights = pd.read_csv(WEIGHTS)
    files = sorted(A.qc.glob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No QC exports in {A.qc}; run make qc-export first")
    df = pd.DataFrame([evaluate_block(load_block(p), weights, A, primary) for p in files])
    OUT.mkdir(parents=True, exist_ok=True)
    suf = A.out_suffix or f"_sci{A.sci:g}_f{int(A.frac*100)}"
    df.to_csv(OUT / f"qc_rule_blocks{suf}.csv", index=False)
    per = participant_summary(df)
    def n(mask, grp): return int((mask & (per.group == grp)).sum())
    L = [f"# QC rule evaluation: SCI >= {A.sci:g}, PSP >= {A.psp:g}, >= {A.frac:.0%} good windows per channel; "
         f"block >= {A.block_pass:.0%} of 89 long channels; node >= {A.node_min} good long channels; window kept if >= {A.win_long_frac:.0%} of retained long channels good; block keeps >= {A.win_min:g} min (retained samples / Fs); short-channel fallback: {A.ss_fallback}", "",
         "Retention requires all seven distinct conditions and an available regression route. Final MATLAB assembly also checks finite connectivity.", "",
         f"Recorded participants with QC arrays: {len(per)} ({(per.group=='MDD').sum()} MDD, {(per.group=='HC').sum()} HC); in the primary cohort: {int(per.primary.sum())}.", "",
         "| criterion | retained MDD | retained HC | retained but not in the primary cohort | in the primary cohort but not retained |", "|---|---|---|---|---|"]
    for name in ["complete", "block", "node", "window", "short", "regression", "all"]:
        m = per[name]
        extra = sorted(i for i in per.index if m[i] and not per.primary[i])
        lost = sorted(i for i in per.index if not m[i] and per.primary[i])
        L.append(f"| {name} | {n(m,'MDD')} | {n(m,'HC')} | {', '.join(extra) or '–'} | {', '.join(lost) or '–'} |")

    L += ["", "## Blocks failing the node rule (good long channels per node; n = channels with weight > 0)", ""]
    fail = df[~df.node_pass]
    if fail.empty: L.append("none")
    for _, r in fail.iterrows():
        L.append(f"- {r.ID} {r.condition}{' (primary)' if r.primary else ''}: " + ", ".join(f"{k} {int(r[f'{k}_good'])}/{int(r[f'{k}_n'])} ({r[f'{k}_wshare']:.0%} of weight)" for k in NODES))

    L += ["", "## Thinnest nodes in the primary cohort (blocks where a node has <= 3 good long channels)", ""]
    thin = df[df.primary & (df[[f"{k}_good" for k in NODES]].min(axis=1) <= 3)]
    if thin.empty: L.append("none")
    for _, r in thin.iterrows():
        L.append(f"- {r.ID} {r.condition}: " + ", ".join(f"{k} {int(r[f'{k}_good'])}/{int(r[f'{k}_n'])}" for k in NODES if r[f"{k}_good"] <= 3))

    L += ["", "## Node coverage across all blocks of retained participants (good long channels per node)", ""]
    ret = df[df.ID.isin(per[per["all"]].index)]
    L += ["| node | channels with weight | median good | min good | blocks with < 3 good | median weight share |", "|---|---|---|---|---|---|"]
    for k in NODES if not ret.empty else []:
        L.append(f"| {k} | {int(ret[f'{k}_n'].iloc[0])} | {ret[f'{k}_good'].median():.0f} | {int(ret[f'{k}_good'].min())} | {int((ret[f'{k}_good'] < 3).sum())} of {len(ret)} | {ret[f'{k}_wshare'].median():.0%} |")

    L += ["", "## Window-level retention in retained participants", "",
          f"- kept minutes per block: median {ret.kept_minutes.median():.1f}, min {ret.kept_minutes.min():.1f} (block length median {ret.minutes.median():.1f} min)",
          f"- blocks keeping < 4 min: {', '.join(f'{r.ID} {r.condition} ({r.kept_minutes:.1f})' for _, r in ret[ret.kept_minutes < 4].iterrows()) or 'none'}",
          f"- share of good channel x window cells among long channels: median {ret.cell_good_frac_long.median():.2f}, min {ret.cell_good_frac_long.min():.2f}",
          "", "## Good channels per block in retained participants (median [min–max] of 89 long channels)", ""]
    for c in CONDS:
        g = ret[ret.condition == c].good_long
        L.append(f"- {c}: {g.median():.0f} [{g.min()}–{g.max()}]")
    L += ["", "## Participants with a failing or thin block, per block", ""]
    watch = sorted(set(fail.ID) | set(thin.ID))
    L += ["| ID | " + " | ".join(CONDS) + " |", "|" + "---|" * (len(CONDS) + 1)]
    for pid in watch:
        cells = []
        for c in CONDS:
            r = df[(df.ID == pid) & (df.condition == c)]
            if r.empty: cells.append("–"); continue
            r = r.iloc[0]
            cells.append(f"{int(r.good_total)} ch, {r.kept_minutes:.1f} min, nodes " + "/".join(str(int(r[f'{k}_good'])) for k in NODES) + ("" if r.all_pass else " *"))
        L.append(f"| {pid} | " + " | ".join(cells) + " |")
    L.append(""); L.append("nodes = good long channels in mPFC/IPL/dPPC/LTC; * = block fails the combined rule")
    (OUT / f"qc_rule_summary{suf}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
