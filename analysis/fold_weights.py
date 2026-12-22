"""Channel-to-parcel specificity of the montage from the fOLD toolbox tables, looked up by 10-5 labels.

The NIRx probe file (probeInfo.mat) stores the 10-5 label of every optode (labels_s, labels_d). Each long channel is a
source-detector label pair; the fOLD tables (10-10.xls, 10-5.xls; Zimeo Morais et al. 2018) list, for each label pair,
the parcels of an atlas and the specificity (share of the channel's brain sensitivity on that parcel) and brainSens
(share of sensitivity reaching the brain at all). Five atlases: AAL2, AICHA, Brodmann, Juelich, Loni. The fOLD tables
are not redistributed here; install the toolbox and point MNE_NIRS_FOLD_PATH at its Supplementary folder.

Usage:  uv run python analysis/fold_weights.py [--atlas AAL2 Brodmann Juelich Loni AICHA] [--rec data/raw/HCs/HC20]
Output: results/forward_model/fold_specificity_<atlas>.csv   one row per channel x parcel: channel, source, detector,
        src_label, det_label, distance_mm (fOLD's), parcel, specificity (%), brainSens (%)
        results/forward_model/fold_channel_labels.csv         optode labels and the fOLD coverage per channel
"""
import argparse, glob, pathlib, warnings, numpy as np, pandas as pd, scipy.io as sio, mne
from mne_nirs.io.fold._fold import _read_fold_xls
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--atlas", nargs="+", default=["AAL2"]); ap.add_argument("--rec", default="data/raw/HCs/HC20")
ap.add_argument("--interpolate", action="store_true", help="for label pairs absent from fOLD, use the listed pair whose two labels are closest on the standard 10-5 head (flagged in the output)")
A = ap.parse_args(); ROOT = pathlib.Path(__file__).resolve().parents[1]; REC = ROOT / A.rec; OUT = ROOT / "results/forward_model"; OUT.mkdir(parents=True, exist_ok=True)
FOLD = pathlib.Path(mne.get_config("MNE_NIRS_FOLD_PATH"))

pi = sio.loadmat(glob.glob(str(REC / "*_probeInfo.mat"))[0], squeeze_me=True, struct_as_record=False)["probeInfo"].probes
lab_s = [str(x) for x in np.atleast_1d(pi.labels_s)]; lab_d = [str(x) for x in np.atleast_1d(pi.labels_d)]
idx = np.asarray(pi.index_c).astype(int)                     # channel list: source, detector (1-based)
chan = pd.DataFrame(dict(source=idx[:, 0], detector=idx[:, 1]))
chan["src_label"] = [lab_s[s - 1] for s in chan.source]; chan["det_label"] = [lab_d[d - 1] for d in chan.detector]
chan["short"] = chan.detector >= 31; chan["channel"] = [f"S{s}_D{d}" for s, d in zip(chan.source, chan.detector)]
print(f"channels {len(chan)} ({(~chan.short).sum()} long); optode labels: sources {lab_s[:6]}..., detectors {lab_d[:6]}...")

for atlas in A.atlas:
    tabs = pd.concat([_read_fold_xls(FOLD / f, atlas=atlas).assign(table=f) for f in ("10-10.xls", "10-5.xls")], ignore_index=True)
    tabs["Source"] = tabs.Source.astype(str).str.strip(); tabs["Detector"] = tabs.Detector.astype(str).str.strip()
    rows, missing = [], []
    std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]          # label -> position (m)
    def pair_dist(a1, a2, b1, b2):
        try: return 1000 * (np.linalg.norm(std[a1] - std[b1]) + np.linalg.norm(std[a2] - std[b2]))
        except KeyError: return np.inf
    for _, c in chan[~chan.short].iterrows():
        hit = tabs[((tabs.Source == c.src_label) & (tabs.Detector == c.det_label)) | ((tabs.Source == c.det_label) & (tabs.Detector == c.src_label))]
        interp = ""
        if hit.empty and A.interpolate:
            pairs = tabs[["Source", "Detector", "table"]].drop_duplicates()
            d = np.array([min(pair_dist(c.src_label, c.det_label, s_, d_), pair_dist(c.src_label, c.det_label, d_, s_)) for s_, d_ in zip(pairs.Source, pairs.Detector)])
            if np.isfinite(d.min()):
                best = pairs.iloc[int(d.argmin())]; hit = tabs[(tabs.Source == best.Source) & (tabs.Detector == best.Detector) & (tabs.table == best.table)]
                interp = f"{best.Source}-{best.Detector} ({d.min():.0f} mm summed label offset)"
        if hit.empty: missing.append(c.channel); continue
        if hit.table.nunique() > 1: hit = hit[hit.table == hit.table.iloc[0]]          # same pair in both tables: keep the first
        for _, r in hit.iterrows():
            rows.append(dict(channel=c.channel, source=c.source, detector=c.detector, src_label=c.src_label, det_label=c.det_label,
                             distance_mm=r.get("Distance (mm)", np.nan), parcel=str(r["Landmark"]).strip(), specificity=r["Specificity"], brainSens=r["brainSens"], table=r.table, interpolated_from=interp))
    t = pd.DataFrame(rows); t.to_csv(OUT / f"fold_specificity_{atlas}.csv", index=False)
    ni = t[t.interpolated_from != ""].drop_duplicates("channel")
    print(f"{atlas}: {t.channel.nunique()}/{(~chan.short).sum()} long channels found in fOLD ({len(ni)} by nearest listed pair); missing {missing}; parcels {t.parcel.nunique()}; median brainSens {t.groupby('channel').brainSens.first().median():.0f}%")
    for _, r in ni.iterrows(): print(f"   interpolated {r.channel} {r.src_label}-{r.det_label} <- {r.interpolated_from}: " + ", ".join(f"{p} {sp:.0f}%" for p, sp in t[t.channel == r.channel].sort_values('specificity', ascending=False)[['parcel', 'specificity']].head(3).itertuples(index=False)))
    if atlas == A.atlas[0]:
        chan["fold_found"] = chan.channel.isin(t.channel); chan.to_csv(OUT / "fold_channel_labels.csv", index=False)
