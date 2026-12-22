"""Forward-model sensitivity of the montage on the ICBM152 head (Cedalion + MCX on the GPU).

Registers the optodes of one recording to the standard ICBM152 head model (fiducials and 10-5 landmarks from the SNIRF
geometry), simulates photon fluence for every optode with Monte Carlo eXtreme, builds the sensitivity matrix (Jacobian)
by the adjoint method, and aggregates the brain-vertex sensitivity per Schaefer-2018 parcel (600 parcels, 7 networks).
Output per channel: brain share of total sensitivity (brainSens) and the share of the brain sensitivity per parcel
(specificity, %), directly comparable to the fOLD tables (analysis/fold_weights.py). The channel weights of the reported
analysis (inputs/channel_parcel_weights.csv) are the weights_<rec>_general_1e+08.csv of this script.

Run from the repository root (separate environment):
  uv run --project forward_model python forward_model/montage_sensitivity.py [--rec data/raw/HCs/HC20] [--nphoton 1e8]
Outputs in results/forward_model/: fluence_<rec>.h5 (deleted after use unless --keep-fluence), Adot_<rec>.nc,
  sensitivity_parcels_<rec>.csv (channel x parcel), sensitivity_channels_<rec>.csv (brainSens), weights_<rec>.csv, summary.md
"""
import argparse, glob, pathlib, time, warnings, numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")
import cedalion, cedalion.io as cio, cedalion.dot.head_model as hm, cedalion.dot.forward_model as fw
ap = argparse.ArgumentParser(); ap.add_argument("--rec", default="data/raw/HCs/HC20"); ap.add_argument("--nphoton", type=float, default=1e8)
ap.add_argument("--keep-fluence", action="store_true"); ap.add_argument("--mode", default="general", help="registration: general | trans_rot_isoscale")
A = ap.parse_args(); ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/forward_model"; OUT.mkdir(parents=True, exist_ok=True)
tag = f"{pathlib.Path(A.rec).name}_{A.mode}_{A.nphoton:.0e}"; t0 = time.time()
log = lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

rec = cio.read_snirf(glob.glob(str(ROOT / A.rec / "*.snirf"))[0])[0]
ml = rec._measurement_lists["amp"]; geo3d = rec.geo3d
log(f"recording {tag}: {len(ml)//2} channels, geometry {geo3d.shape}, wavelengths {sorted(ml.wavelength.unique())}")
head = hm.get_standard_headmodel("icbm152"); log(f"head model icbm152: {head.brain.nvertices} brain vertices, crs {head.crs}")
geo3d_snapped = head.align_and_snap_to_scalp(geo3d, mode=A.mode)
common = sorted(set(geo3d.label.values) & set(head.landmarks.label.values)); log(f"registered with {len(common)} common landmarks ({A.mode}); optodes snapped to scalp")

fwm = fw.ForwardModel(head, geo3d_snapped, ml)
flu = OUT / f"fluence_{tag}.h5"; adot_f = OUT / f"Adot_{tag}.nc"
if not adot_f.exists():
    log(f"MCX fluence: {A.nphoton:.0e} photons per optode ..."); fwm.compute_fluence_mcx(str(flu), nphoton=int(A.nphoton)); log(f"fluence done ({flu.stat().st_size/1e9:.2f} GB)")
    fwm.compute_sensitivity(str(flu), str(adot_f)); log("sensitivity (Adot) done")
    if not A.keep_fluence: flu.unlink(missing_ok=True)
Adot = xr.load_dataarray(adot_f); log(f"Adot dims {Adot.dims} shape {Adot.shape}; vertex coords {list(Adot.vertex.coords)}")

# ---- aggregate: brain share and parcel share per channel (first wavelength)
A0 = Adot.isel(wavelength=0) if "wavelength" in Adot.dims else Adot
is_brain = A0.vertex.is_brain.values.astype(bool) if "is_brain" in A0.vertex.coords else np.ones(A0.sizes["vertex"], bool)
S = np.abs(np.asarray(A0.values, float))                       # channel x vertex, absolute sensitivity
tot = S.sum(1); brain = S[:, is_brain].sum(1); brainSens = 100 * brain / np.maximum(tot, 1e-30)
parcels = A0.vertex.parcel.values.astype(str)[is_brain] if "parcel" in A0.vertex.coords else np.array(head.brain.vertices.parcel.values.astype(str))[:is_brain.sum()]
chan = [str(c) for c in A0.channel.values]
df = pd.DataFrame(S[:, is_brain], index=chan, columns=parcels).T.groupby(level=0).sum().T          # channel x parcel (summed over vertices)
spec = 100 * df.div(df.sum(1).replace(0, np.nan), axis=0)
long = spec.stack().reset_index(); long.columns = ["channel", "parcel", "specificity"]; long = long[long.specificity > 0.5]
long["network"] = long.parcel.str.split("_").str[0]; long["region"] = long.parcel.str.split("_").str[1]; long["hemi"] = long.parcel.str[-2:]
long.to_csv(OUT / f"sensitivity_parcels_{tag}.csv", index=False)
chdf = pd.DataFrame(dict(channel=chan, brainSens=brainSens, total_sens=tot)); chdf["short"] = chdf.channel.str.extract(r"D(\d+)$")[0].astype(int) >= 31
chdf.to_csv(OUT / f"sensitivity_channels_{tag}.csv", index=False)
weights = long.copy()
weights["weight"] = (weights.specificity *
                     weights.channel.map(chdf.set_index("channel").brainSens) / 10000)
weights.to_csv(OUT / f"weights_{tag}.csv", index=False)

# ---- DMN nodes from the Schaefer network labels
nodes = {"mPFC (Default PFCm+PFCd)": r"^Default[ABC]_PFC[md]", "IPL (Default IPL)": r"^Default[ABC]_IPL", "pCunPCC (Default)": r"^Default[ABC]_pCunPCC", "Temp (Default Temp)": r"^Default[ABC]_Temp"}
L = [f"# Cedalion forward model, {tag}: {A.nphoton:.0e} photons/optode, registration {A.mode}, {len(common)} landmarks", "",
     f"- channels {len(chan)} ({int((~chdf.short).sum())} long); brainSens long channels: median {chdf[~chdf.short].brainSens.median():.1f} %, range {chdf[~chdf.short].brainSens.min():.1f}–{chdf[~chdf.short].brainSens.max():.1f} %; short channels: median {chdf[chdf.short].brainSens.median():.1f} %",
     "", "## DMN node coverage (Schaefer Default-network parcels; channel counted if its summed specificity >= threshold)", "", "| node | >= 10 % | >= 20 % | >= 30 % | top channels (>= 20 %) |", "|---|---|---|---|---|"]
lc = long[~long.channel.isin(chdf[chdf.short].channel)]
for name, pat in nodes.items():
    s = lc[lc.parcel.str.contains(pat, regex=True)].groupby("channel").specificity.sum().sort_values(ascending=False)
    L.append(f"| {name} | {int((s >= 10).sum())} | {int((s >= 20).sum())} | {int((s >= 30).sum())} | " + ", ".join(f"{c} {v:.0f}%" for c, v in s[s >= 20].head(8).items()) + " |")
L += ["", "## Networks reached (summed specificity over long channels)", ""]
L += [f"- {n}: {v:.0f}" for n, v in lc.groupby("network").specificity.sum().sort_values(ascending=False).items()]
(OUT / f"summary_{tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); log(f"finished in {(time.time()-t0)/60:.1f} min")
