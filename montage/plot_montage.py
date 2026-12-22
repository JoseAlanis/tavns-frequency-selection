"""Figure 1B: the fNIRS montage rendered on the fsaverage head with MNE-Python and pyvista.

Optode positions come from the NIRx digpts.txt of one recording (template 10-20 positions, mm): fiducials
nz / al / ar, 32 sources, 38 detector positions (D31-D38 are the eight bundles of the split short-channel
detector). Channel pairs come from the SNIRF file. The template head is aligned to fsaverage by a similarity
fit of the three fiducials (rotation, translation, one scale) and every optode is projected onto the fsaverage
scalp, because the template head and fsaverage differ in shape. The scene is rendered off screen with pyvista.

Colours follow the manuscript caption: sources red, detectors blue, long channels blue lines, short channels black.

Run from the repository root:  uv run python montage/plot_montage.py [data/raw/HCs/HC20] [--channel-color '#f2f2f2']
Colour test:                   uv run python montage/plot_montage.py --compare '#f2f2f2' '#ffb86b' '#7fd67f'
Outputs: results/figures/montage/Fig1B_mne.png (opaque head, left/top/right), Fig1B_mne_brain.png (pial surface under a
         translucent scalp) and the single views Fig1B_mne_<variant>_<view>.png.
"""
import glob, pathlib, sys
import numpy as np, mne, pyvista as pv
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mne.set_log_level("ERROR"); pv.OFF_SCREEN = True
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]})   # house-style font, as in figures/style.py
ROOT = pathlib.Path(__file__).resolve().parents[1]
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("rec", nargs="?", default=str(ROOT / "data/raw/HCs/HC20"))
_ap.add_argument("--channel-color", default="#3ec9a0", help="colour of the long-channel lines")
_ap.add_argument("--compare", nargs="*", metavar="COLOR", help="render the left head view in each colour into one comparison image and exit")
_ap.add_argument("--single", nargs=2, metavar=("VIEW", "VARIANT"), help="render one view (left|right|top|front|back) of one variant (head|brain) and exit")
_ap.add_argument("--no-rings", action="store_true", help="omit the yellow rings around the short channels")
ARGS = _ap.parse_args(); REC = pathlib.Path(ARGS.rec)
OUT = ROOT / "results/figures/montage"; OUT.mkdir(parents=True, exist_ok=True)
SUBJECTS_DIR = pathlib.Path(mne.datasets.fetch_fsaverage(verbose=False)).parent

# ---------------------------------------------------------------- optode positions and channel pairs
pts = {}
for line in (REC / "digpts.txt").read_text().splitlines():
    if ":" in line:
        k, v = line.split(":"); pts[k.strip().lower()] = np.array(v.split(), float) / 1000.0     # mm -> m
ch_pos = {k.upper(): v for k, v in pts.items() if k[0] in "sd" and k[1:].isdigit()}
montage = mne.channels.make_dig_montage(ch_pos=ch_pos, nasion=pts["nz"], lpa=pts["al"], rpa=pts["ar"], coord_frame="unknown")
raw = mne.io.read_raw_snirf(glob.glob(str(REC / "*.snirf"))[0], preload=False)
raw.set_montage(montage)                                                                          # -> head frame via fiducials
pairs = sorted({tuple(int(x[1:]) for x in n.split()[0].split("_")) for n in raw.ch_names})     # (source, detector), 97 unique
short = np.array([d >= 31 for _, d in pairs])

# ---------------------------------------------------------------- align the template head to fsaverage
fs_fid = {str(d["ident"]): d["r"] for d in mne.io.read_fiducials(SUBJECTS_DIR / "fsaverage/bem/fsaverage-fiducials.fif")[0]}
P = raw.get_montage().get_positions()
src_fid = np.array([P["lpa"], P["nasion"], P["rpa"]])
tgt_fid = np.array([fs_fid["1 (FIFFV_POINT_LPA)"], fs_fid["2 (FIFFV_POINT_NASION)"], fs_fid["3 (FIFFV_POINT_RPA)"]])
sim = mne.coreg.fit_matched_points(src_fid, tgt_fid, scale=1, out="trans")                      # head -> MRI, uniform scale
head = mne.read_bem_surfaces(SUBJECTS_DIR / "fsaverage/bem/fsaverage-head.fif")[0]              # the dense surface draws contour artefacts
tree = cKDTree(head["rr"]); centre = head["rr"].mean(0)
def project(p):
    """Nearest scalp point, pushed 1.5 mm outward so the spheres sit on the surface."""
    d, i = tree.query(p); q = head["rr"][i]; n = q - centre; n /= np.linalg.norm(n); return q + 0.0015 * n, d
pos, disp = {}, []
for k, v in P["ch_pos"].items():
    q, d = project(mne.transforms.apply_trans(sim, v)); pos[k] = q; disp.append(d)
src = np.array([pos[f"S{i}"] for i in range(1, 33)]); det = np.array([pos[f"D{i}"] for i in range(1, 39)])
print(f"{len(pairs)} channels ({(~short).sum()} long, {short.sum()} short); fit scale {np.cbrt(np.linalg.det(sim[:3, :3])):.3f}; "
      f"optode-to-scalp distance before projection: median {1000*np.median(disp):.1f} mm, max {1000*np.max(disp):.1f} mm")

# ---------------------------------------------------------------- surfaces
def polydata(rr, tris): return pv.PolyData(rr, np.c_[np.full(len(tris), 3), tris].ravel())
head_mesh = polydata(head["rr"], head["tris"])
brain = []
for h in ("lh", "rh"):
    rr, tris = mne.read_surface(SUBJECTS_DIR / f"fsaverage/surf/{h}.pial"); brain.append(polydata(rr / 1000.0, tris))

# ---------------------------------------------------------------- render
VIEWS = {"left": ((-1, 0, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1)), "top": ((0, 0, 1), (0, 1, 0)),
         "front": ((0, 1, 0), (0, 0, 1)), "back": ((0, -1, 0), (0, 0, 1))}
SRC, DET, LONG, SHORT, RING = "#ff2e2e", "#1f6fff", ARGS.channel_color, "#1a1a1a", "#ffd200"
HEAD, BRAIN = "#d8c6b6", "#bdbdbd"

def ring(centre_pt, radius=0.0095, tube=0.0009):
    """Yellow torus around a short-channel midpoint, lying in the local scalp plane."""
    n = centre_pt - centre; n /= np.linalg.norm(n)
    t = pv.ParametricTorus(ringradius=radius, crosssectionradius=tube)
    z = np.array([0, 0, 1.0]); v = np.cross(z, n); c = float(np.dot(z, n))
    if np.linalg.norm(v) > 1e-9:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + vx + vx @ vx / (1 + c)
    else:
        R = np.eye(3)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = centre_pt + 0.001 * n
    return t.transform(T, inplace=False)

def render(view, variant="head", size=(1400, 1200), long_color=None, tag=""):
    pl = pv.Plotter(off_screen=True, window_size=size); pl.set_background("white")
    if variant == "head":
        pl.add_mesh(head_mesh, color=HEAD, smooth_shading=True, specular=0.15)
    else:
        pl.enable_depth_peeling(number_of_peels=10)
        for b in brain: pl.add_mesh(b, color=BRAIN, smooth_shading=True)
        pl.add_mesh(head_mesh, color=HEAD, opacity=0.22, smooth_shading=True)
    for (s_, d_), sh in zip(pairs, short):
        pl.add_mesh(pv.Tube(pointa=pos[f"S{s_}"], pointb=pos[f"D{d_}"], radius=0.0008 if sh else 0.0012), color=SHORT if sh else (long_color or LONG))
        if sh and not ARGS.no_rings: pl.add_mesh(ring((pos[f"S{s_}"] + pos[f"D{d_}"]) / 2), color=RING, smooth_shading=True)
    pl.add_mesh(pv.PolyData(src).glyph(geom=pv.Sphere(radius=0.0042), scale=False, orient=False), color=SRC, smooth_shading=True)
    pl.add_mesh(pv.PolyData(det[:30]).glyph(geom=pv.Sphere(radius=0.0042), scale=False, orient=False), color=DET, smooth_shading=True)
    pl.add_mesh(pv.PolyData(det[30:]).glyph(geom=pv.Sphere(radius=0.0025), scale=False, orient=False), color=DET, smooth_shading=True)
    vec, up = VIEWS[view]; pl.view_vector(vec, viewup=up)
    pl.camera.focal_point = tuple(centre + np.array([0, 0.01, 0.02])); pl.camera.zoom(1.45); pl.enable_anti_aliasing("ssaa")
    f = OUT / f"Fig1B_mne_{variant}_{view}{tag}.png"; pl.screenshot(str(f)); pl.close(); return f

def composite(variant, views=("left", "top", "right")):
    files = {v: render(v, variant) for v in VIEWS}
    # trim the white margins of the renders with one common crop box, so all panels keep the same scale
    imgs = {v: plt.imread(files[v]) for v in views}
    boxes = {}
    for v, im in imgs.items():
        mask = (im[..., :3] < 0.98).any(axis=2); ys, xs = np.where(mask); boxes[v] = (ys.min(), ys.max(), xs.min(), xs.max())
    top, bottom = min(b[0] for b in boxes.values()), max(b[1] for b in boxes.values())
    width = max(b[3] - b[2] for b in boxes.values()); pad = 20
    fig, axes = plt.subplots(1, len(views), figsize=(3.4 * len(views), 5.2))
    for ax, v in zip(axes, views):
        im, (_, _, x0, x1) = imgs[v], boxes[v]; cx = (x0 + x1) // 2; xa = max(cx - width // 2 - pad, 0); xb = min(cx + width // 2 + pad, im.shape[1])
        ax.imshow(im[max(top - pad, 0):bottom + pad, xa:xb]); ax.set_axis_off()
        ax.set_title(v.capitalize(), fontsize=24, y=-0.13)                       # view label below the panel
    fig.legend(handles=[Line2D([], [], marker="o", color=SRC, ls="", ms=17, label="Sources (32)"),
                        Line2D([], [], marker="o", color=DET, ls="", ms=17, label="Detectors (31)"),
                        Line2D([], [], color=LONG, lw=5, label="Long-separation channels (89)"),
                        Line2D([], [], marker="o", color=RING, markerfacecolor="none", markeredgewidth=3.5, ls="", ms=20, label="Short-separation channels (8)")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=20, handletextpad=0.6, columnspacing=2.5, labelspacing=0.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.85), h_pad=0)
    out = OUT / ("Fig1B_mne.png" if variant == "head" else f"Fig1B_mne_{variant}.png"); fig.savefig(out, dpi=300); plt.close(fig); print("wrote", out)

if ARGS.single:
    view, variant = ARGS.single; f = render(view, variant, tag="_norings" if ARGS.no_rings else ""); print("wrote", f); sys.exit()
if ARGS.compare:
    fig, axes = plt.subplots(1, len(ARGS.compare), figsize=(4.6 * len(ARGS.compare), 4.6))
    for ax, c in zip(np.atleast_1d(axes), ARGS.compare):
        f = render("left", "head", long_color=c, tag="_cmp"); ax.imshow(plt.imread(f)); ax.set_axis_off(); ax.set_title(c, fontsize=12)
    f.unlink(); fig.tight_layout(); out = OUT / "Fig1B_mne_color_compare.png"; fig.savefig(out, dpi=150); print("wrote", out); sys.exit()
for variant in ("head", "brain"):
    composite(variant)
