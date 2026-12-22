"""Validate the pipeline switches on the smoke-test exports (run_variants.py --smoke) before any full run.

Checks (each fails loudly; a missing required fixture is a failure, not a skip):
  --compare-full  also check that smoke_primary reproduces the full primary export (run after the full pipeline)
  alignment   every configuration shares probe order, conditions, Fs, onsets, sample counts, QC and scrub masks
  hbt         XC_pre(hbt) == XC_pre(hbo) + XC_pre(hbr) on matched channels/samples (single precision)
  regressors  regressor channels are unchanged by the regression (XC_pre == XC_post); the held-out P9/P10 are residualised
  highpass    analytic filtfilt response (constant -> 0, sinusoid gains) and the exported spectral ratio at the cutoff
  metadata    rules.chromophore / highpass and channels{}.chromophore as expected; FC finite
  --config-check  MATLAB rejects reusing a configuration name with different settings (ConfigurationMismatch)

    uv run python analysis/validate_variants.py [--config-check] [--compare-full]
"""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import io, signal

ROOT = Path(__file__).resolve().parents[1]
EXPECT = {"primary": ("hbo", None), "hbr": ("hbr", None), "hbt": ("hbt", None),
          "highpass_0.04": ("hbo", 0.04), "highpass_0.01": ("hbo", 0.01)}
CTRL = {"FT9F9": (11, 11), "FT10F10": (19, 19), "P9": (15, 15), "P10": (23, 23)}


def load(config, pid):
    path = ROOT / "results/pipeline" / config / "participants" / f"{pid}.mat"
    if not path.exists():
        raise FileNotFoundError(f"Missing fixture {path}")
    return io.loadmat(path, simplify_cells=True)


def nan_equal(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-check", action="store_true", help="also run the MATLAB configuration-rejection check")
    ap.add_argument("--compare-full", action="store_true", help="require full primary exports and compare them with smoke_primary (after the full run)")
    ap.add_argument("--ids", default=None, help="comma-separated participant IDs of the smoke run (default: first HC and first MDD of the cohort)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/pipeline/runs/smoke/validation.md")
    A = ap.parse_args(argv)
    if A.ids:
        IDS = A.ids.split(",")
    else:
        c = pd.read_csv(ROOT / "inputs/cohort.csv"); c = c[c.primary == 1]
        IDS = [c[c.group == "HC"].ID.iloc[0], c[c.group == "MDD"].ID.iloc[0]]
    prefix = "smoke_"
    L, failures = ["# Smoke validation of the pipeline configurations", ""], []

    def check(ok, text):
        L.append(("- PASS " if ok else "- **FAIL** ") + text)
        if not ok:
            failures.append(text)

    files = {(name, pid): load(prefix + name, pid) for name in EXPECT for pid in IDS}
    # ---- parity with the full primary export
    L += ["## Parity of the smoke run with the full primary export", ""]
    if A.compare_full:
        for pid in IDS:
            m, r = files[("primary", pid)], load("primary", pid)
            for key in ("FC", "FC_pre", "FC_ctrl", "FC_pre_ctrl", "TS"):
                check(nan_equal(m[key], r[key]), f"{pid}: {key} identical")
            same = len(m["channels"]) == len(r["channels"]) == 7 and all(
                nan_equal(a[k], b[k]) for a, b in zip(m["channels"], r["channels"])
                for k in ("XC_pre", "XC_post", "smask", "chgood", "winmask"))
            check(same, f"{pid}: channel exports and masks identical in all 7 blocks")
    else:
        L.append("- NOT RUN: full-run parity is optional; rerun with --compare-full after the full pipeline.")

    # ---- alignment across configurations
    L += ["", "## Cross-configuration alignment", ""]
    for pid in IDS:
        base = files[("primary", pid)]
        for name in EXPECT:
            m = files[(name, pid)]
            ok = np.array_equal(m["pairs97"], base["pairs97"]) and list(m["info"]["conditions"]) == list(base["info"]["conditions"])
            for a, b in zip(m["channels"], base["channels"]):
                ok &= (a["condition"] == b["condition"] and float(a["Fs"]) == float(b["Fs"]) and float(a["onset"]) == float(b["onset"])
                       and np.asarray(a["XC_pre"]).shape == np.asarray(b["XC_pre"]).shape
                       and np.array_equal(a["chgood"], b["chgood"]) and np.array_equal(a["smask"], b["smask"]) and np.array_equal(a["winmask"], b["winmask"]))
            check(bool(ok), f"{pid} {name}: probe order, conditions, Fs, onsets, sample counts, chgood, smask, winmask match the primary configuration")

    # ---- HbT identity before regression
    L += ["", "## HbT = HbO + HbR before regression (single-precision exports)", ""]
    for pid in IDS:
        worst = 0.
        for o, r_, t in zip(files[("primary", pid)]["channels"], files[("hbr", pid)]["channels"], files[("hbt", pid)]["channels"]):
            hbo, hbr, hbt = (np.asarray(x["XC_pre"], np.float64) for x in (o, r_, t))
            ok_nan = np.array_equal(np.isnan(hbt), np.isnan(hbo) | np.isnan(hbr))
            s = hbo + hbr; good = np.isfinite(s) & np.isfinite(hbt)
            rel = np.max(np.abs(hbt[good] - s[good])) / max(np.max(np.abs(s[good])), 1e-12)
            worst = max(worst, rel)
            if not ok_nan:
                failures.append(f"{pid}: HbT missing pattern differs from HbO/HbR union")
        check(worst < 1e-5, f"{pid}: max |HbT - (HbO + HbR)| / max|HbO + HbR| = {worst:.2e} over 7 blocks")

    # ---- regressor channels unchanged, held-out controls residualised
    L += ["", "## Regression bookkeeping", ""]
    for pid in IDS:
        for name in ("primary", "hbr", "hbt"):
            m = files[(name, pid)]; pairs = np.asarray(m["pairs97"])
            idx = {k: int(np.flatnonzero((pairs == v).all(axis=1))[0]) for k, v in CTRL.items()}
            unchanged, changed_heldout, changed_long = True, True, []
            for blk in m["channels"]:
                pre, post = np.asarray(blk["XC_pre"], float), np.asarray(blk["XC_post"], float)
                reg = np.asarray(blk["regressors"], bool); good = np.asarray(blk["chgood"], bool)
                for c in np.flatnonzero(reg & good):
                    unchanged &= nan_equal(pre[c], post[c])
                for k in ("P9", "P10"):
                    c = idx[k]
                    if good[c] and reg.any():
                        changed_heldout &= not nan_equal(pre[c], post[c])
                longs = np.flatnonzero(good & ~reg & (pairs[:, 1] <= 30))
                if reg.any():
                    changed_long.append(np.mean([not nan_equal(pre[c], post[c]) for c in longs]))
            check(unchanged, f"{pid} {name}: regressor channels (short + FT9/FT10 when good) unchanged by the regression, XC_pre == XC_post")
            check(changed_heldout, f"{pid} {name}: held-out P9/P10 are residualised (XC_post differs)")
            L.append(f"- info {pid} {name}: fraction of good non-regressor long channels changed by the regression per block {np.round(changed_long, 3).tolist()}")

    # ---- high-pass response
    L += ["", "## High-pass filter response (3rd-order Butterworth, filtfilt)", ""]
    fs = float(files[("primary", IDS[0])]["channels"][0]["Fs"])
    for name, fc in (("highpass_0.04", .04), ("highpass_0.01", .01)):
        b, a = signal.butter(3, fc, btype="high", fs=fs)
        n = int(600 * fs); t = np.arange(n) / fs
        const = signal.filtfilt(b, a, np.ones(n), padlen=3 * (max(len(a), len(b)) - 1))
        check(np.max(np.abs(const)) < 1e-6, f"{name}: constant signal -> max |output| {np.max(np.abs(const)):.1e}")
        rows = []
        for f in (.01, .02, .04, .1, .5):
            y = signal.filtfilt(b, a, np.sin(2 * np.pi * f * t), padlen=3 * (max(len(a), len(b)) - 1))
            mid = slice(n // 4, 3 * n // 4)
            gain = np.sqrt(np.mean(y[mid] ** 2) / np.mean(np.sin(2 * np.pi * f * t)[mid] ** 2))
            _, h = signal.freqz(b, a, worN=[f], fs=fs); analytic = np.abs(h[0]) ** 2
            rows.append((f, gain, analytic))
        L.append(f"- info {name}: amplitude gain measured / analytic |H|^2: " + ", ".join(f"{f} Hz {g:.3f}/{h:.3f}" for f, g, h in rows))
        cutoff = [g for f, g, _ in rows if f == fc][0]
        check(abs(cutoff - .5) < .03, f"{name}: composite amplitude gain at the cutoff {cutoff:.3f} (expected 0.5, -6 dB; power ratio 0.25)")
        for pid in IDS:
            blk = files[(name, pid)]["channels"][0]; sp = blk["spectra"]
            wav, fil = sp["wavelet_hbo"], sp["filtered_hbo"]
            freq = np.asarray(wav["frequency"], float).ravel(); good = np.isfinite(np.asarray(fil["power"], float)).all(axis=0)
            pw = np.nanmean(np.asarray(wav["power"], float)[:, good], axis=1); pf = np.nanmean(np.asarray(fil["power"], float)[:, good], axis=1)
            ratio = {f: float(pf[np.argmin(np.abs(freq - f))] / pw[np.argmin(np.abs(freq - f))]) for f in (.02, .04, .1, .5)}
            L.append(f"- info {name} {pid}: exported power ratio filtered/wavelet (mean over good channels, baseline block; bin width {freq[1]-freq[0]:.4f} Hz): "
                     + ", ".join(f"{f} Hz {v:.3f}" for f, v in ratio.items()))
            if fc == .04:
                check(.1 <= ratio[.04] <= .5, f"{name} {pid}: power ratio at 0.04 Hz {ratio[.04]:.3f} within [0.1, 0.5] (analytic 0.25, Welch leakage)")
            check(ratio[.5] > .8, f"{name} {pid}: power ratio at 0.5 Hz {ratio[.5]:.3f} > 0.8 (pass band)")

    # ---- metadata and finiteness
    L += ["", "## Metadata and connectivity", ""]
    for (name, pid), m in files.items():
        chrom, hp = EXPECT[name]; rules = m["info"]["rules"]
        stored_hp = rules["highpass"]; stored_hp = None if np.size(stored_hp) == 0 else float(np.ravel(stored_hp)[0])
        check(rules["chromophore"] == chrom and stored_hp == hp and all(b["chromophore"] == chrom for b in m["channels"]),
              f"{pid} {name}: rules.chromophore={rules['chromophore']}, rules.highpass={stored_hp}, channel metadata consistent")
        check(rules["wavelet_scaling"] == ("keep" if hp else "remove"), f"{pid} {name}: wavelet_scaling={rules['wavelet_scaling']}")
        fc = np.asarray(m["FC"], float)
        check(np.isfinite(fc).all(), f"{pid} {name}: primary four-node FC finite in all 7 blocks (max |r| {np.nanmax(np.abs(fc)):.3f})")
        if not all(sp_key.endswith(chrom) for sp_key in m["channels"][0]["spectra"]):
            failures.append(f"{pid} {name}: spectrum fields not keyed by {chrom}")

    # ---- configuration rejection
    if A.config_check:
        L += ["", "## Configuration rejection", ""]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PIPELINE_", "ALT_"))}
        env.update(PIPELINE_CONFIG=prefix + "primary", PIPELINE_IDS=IDS[1], PIPELINE_GLOBAL_REG="1", PIPELINE_SS_FALLBACK="extracerebral",
                   PIPELINE_COHORT=str(ROOT / "inputs/cohort.csv"), PIPELINE_WAVELET_SCALING="remove",
                   PIPELINE_CHROMOPHORE="hbr", PIPELINE_SAVE_CHANNELS="1")
        expr = "try; run('matlab/pipeline/run_pipeline.m'); disp('UNEXPECTED_COMPLETION'); catch e; disp(e.identifier); disp(e.message); end; exit(0);"
        res = subprocess.run(["matlab", "-batch", expr], cwd=ROOT, env=env, capture_output=True, text=True)
        out = res.stdout + res.stderr
        check("pipeline:ConfigurationMismatch" in out and "UNEXPECTED_COMPLETION" not in out,
              f"MATLAB rejects reuse of {prefix}primary with PIPELINE_CHROMOPHORE=hbr (ConfigurationMismatch)")

    L += ["", f"## Result: {'all checks passed' if not failures else str(len(failures)) + ' failure(s)'}", ""] + [f"- {f}" for f in failures]
    A.out.parent.mkdir(parents=True, exist_ok=True); A.out.write_text("\n".join(L) + "\n"); print("\n".join(L))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
