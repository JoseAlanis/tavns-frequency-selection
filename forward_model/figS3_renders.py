"""Supplementary figure: forward-model sensitivity of the montage on the ICBM152 cortex (Cedalion + MCX, same model as the
channel weights), rendered off screen with pyvista in the views of Figure 1B.

Panel A: summed absolute sensitivity of the 89 long channels at 760 nm per brain vertex, log10 relative to its maximum.
Panel B: the four DMN nodes of the primary analysis, each vertex coloured by the node whose assigned channels (long channels,
weight >= 1 %) carry the largest summed sensitivity there, drawn where that sum exceeds a fraction of the panel-A maximum.
Inputs : results/forward_model/Adot_HC20_general_1e+08.nc (montage_sensitivity.py), inputs/node_assignment.csv, data/raw/HCs/HC20 (optodes)
Outputs: results/forward_model/renders/FigS3_<panel>_<view>.png and FigS3_meta.json (colour range, node colours, counts)
Run from the repository root:  uv run --project forward_model python forward_model/figS3_renders.py
"""
import glob, json, pathlib, warnings, numpy as np, pandas as pd, xarray as xr
warnings.filterwarnings("ignore")
import pyvista as pv, matplotlib
import cedalion.io as cio, cedalion.dot.head_model as hm
pv.OFF_SCREEN = True
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/forward_model/renders"; OUT.mkdir(parents=True, exist_ok=True)
NODE_COLORS = {"mPFC": "#0072B2", "IPL": "#009E73", "dPPC": "#D55E00", "LTC": "#CC79A7"}      # Okabe-Ito, as in the other figures
LOG_FLOOR, NODE_FRAC = -3.0, 0.02                                                           # three decades; node drawn above 2 % of the global maximum
SURF, SCALP = "#d9d9d9", "#d8c6b6"

head = hm.get_standard_headmodel("icbm152")
A = xr.load_dataarray(ROOT / "results/forward_model/Adot_HC20_general_1e+08.nc").sel(wavelength=760)
ib = A.vertex.is_brain.values; S = np.abs(A.values[:, ib])                                   # channel x brain vertex
chan = [str(c) for c in A.channel.values]; det = np.array([int(c.split("D")[1]) for c in chan]); long = det <= 30
assign = pd.read_csv(ROOT / "inputs/node_assignment.csv").set_index("channel")
total = S[long].sum(0); smax = total.max(); logrel = np.log10(np.maximum(total / smax, 10 ** LOG_FLOOR))
node_sum = {n: S[[c in assign.index and assign.node[c] == n for c in chan]].sum(0) for n in NODE_COLORS}
stack = np.vstack([node_sum[n] for n in NODE_COLORS]); best = stack.argmax(0); bestval = stack.max(0)
node_mask = bestval >= NODE_FRAC * smax

# optodes on the scalp, as in the forward model; the registered template positions are cached so that re-rendering does not
# need the raw-data drive (the montage geometry is identical for all participants and carries no participant data)
cache = ROOT / "results/forward_model/optodes_registered_HC20_general.npz"
if cache.exists():
    z = np.load(cache, allow_pickle=True); labels = list(z["labels"]); pos = z["pos"]
else:
    rec = cio.read_snirf(glob.glob(str(ROOT / "data/raw/HCs/HC20/*.snirf"))[0])[0]
    geo = head.align_and_snap_to_scalp(rec.geo3d, mode="general")
    labels = [str(l) for l in geo.label.values]; pos = np.asarray(geo.values, float)
    np.savez(cache, labels=np.array(labels), pos=pos)
src = pos[[l.startswith("S") for l in labels]]; dets = pos[[l.startswith("D") for l in labels]]
lm = {str(l): np.asarray(v, float) for l, v in zip(head.landmarks.label.values, head.landmarks.values)}
centre = np.asarray(head.brain.mesh.vertices, float).mean(0)
unit = lambda v: v / np.linalg.norm(v)
up_z = unit(lm["Cz"] - centre); front = unit(lm["Nz"] - centre); front -= up_z * (front @ up_z); front = unit(front)
left = unit(np.cross(up_z, front)); left = left if (lm["LPA"] - centre) @ left > 0 else -left
VIEWS = {"left": (left, up_z), "right": (-left, up_z), "top": (up_z, front), "back": (-front, up_z)}

def surface(mesh):
    v = np.asarray(mesh.vertices, float); f = np.asarray(mesh.faces, int)
    return pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
brain, scalp = surface(head.brain.mesh), surface(head.scalp.mesh)
cmap = matplotlib.colormaps["viridis"]
rgb_A = (cmap((logrel - LOG_FLOOR) / -LOG_FLOOR)[:, :3] * 255).astype(np.uint8)
rgb_B = np.tile(np.array(matplotlib.colors.to_rgb(SURF)) * 255, (len(best), 1)).astype(np.uint8)
for k, n in enumerate(NODE_COLORS):
    sel = node_mask & (best == k); rgb_B[sel] = (np.array(matplotlib.colors.to_rgb(NODE_COLORS[n])) * 255).astype(np.uint8)

def render(panel, view, rgb, size=(1400, 1200)):
    pl = pv.Plotter(off_screen=True, window_size=size); pl.set_background("white")
    b = brain.copy(); b.point_data["rgb"] = rgb; pl.add_mesh(b, scalars="rgb", rgb=True, smooth_shading=True, specular=0.15)
    pl.add_mesh(scalp, color=SCALP, opacity=0.12, smooth_shading=True)
    pl.add_points(src, color="#ff2e2e", point_size=20, render_points_as_spheres=True)
    pl.add_points(dets, color="#1f6fff", point_size=20, render_points_as_spheres=True)
    vec, up = VIEWS[view]; pl.view_vector(vec, viewup=up); pl.camera.parallel_projection = True; pl.camera.zoom(1.6)
    f = OUT / f"FigS3_{panel}_{view}.png"; pl.screenshot(str(f)); pl.close(); return f.name

files = {f"{p}_{v}": render(p, v, rgb) for p, rgb in (("sens", rgb_A), ("nodes", rgb_B)) for v in VIEWS}
meta = dict(log_floor=LOG_FLOOR, node_frac=NODE_FRAC, node_colors=NODE_COLORS, files=files,
            n_long=int(long.sum()), n_assigned=assign.node.value_counts().to_dict(),
            share_above_floor=float((logrel > LOG_FLOOR).mean()), node_vertices={n: int((node_mask & (best == k)).sum()) for k, n in enumerate(NODE_COLORS)})
(OUT / "FigS3_meta.json").write_text(json.dumps(meta, indent=2)); print(json.dumps(meta, indent=1))
