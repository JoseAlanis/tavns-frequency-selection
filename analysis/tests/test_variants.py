"""Checks of the pipeline configurations on the smoke exports (run_variants.py --smoke); skipped while the exports are absent.
    uv run python -m unittest discover -s analysis/tests -t analysis
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import io, signal

from node_aggregation import ROOT, WEIGHTS, aggregate, four_node_definition
from fc_core import edges
from robust_fc import robust_corrcoef

PIPE = ROOT / "results/pipeline"
cohort = pd.read_csv(ROOT / "inputs/cohort.csv"); cohort = cohort[cohort.primary == 1]
IDS = [cohort[cohort.group == "HC"].ID.iloc[0], cohort[cohort.group == "MDD"].ID.iloc[0]]


def load(config, pid):
    path = PIPE / config / "participants" / f"{pid}.mat"
    if not path.exists():
        raise unittest.SkipTest(f"Export missing: {path}")
    return io.loadmat(path, simplify_cells=True)


class HighPassDesign(unittest.TestCase):
    def test_filtfilt_response_matches_analytic_square(self):
        fs = 5.0862630184023
        for fc in (.04, .01):
            b, a = signal.butter(3, fc, btype="high", fs=fs)
            n = int(900 * fs); t = np.arange(n) / fs; pad = 3 * (max(len(a), len(b)) - 1)
            self.assertLess(np.max(np.abs(signal.filtfilt(b, a, np.ones(n), padlen=pad))), 1e-6)
            for f in (fc, 2 * fc, 10 * fc):
                x = np.sin(2 * np.pi * f * t); y = signal.filtfilt(b, a, x, padlen=pad); mid = slice(n // 4, 3 * n // 4)
                gain = np.sqrt(np.mean(y[mid] ** 2) / np.mean(x[mid] ** 2))
                _, h = signal.freqz(b, a, worN=[f], fs=fs)
                self.assertAlmostEqual(gain, np.abs(h[0]) ** 2, places=2)
            _, h = signal.freqz(b, a, worN=[fc], fs=fs)
            self.assertAlmostEqual(np.abs(h[0]) ** 2, .5, places=3)       # composite gain at the cutoff is 0.5, not 1/sqrt(2)


class SmokeFixtures(unittest.TestCase):
    def test_hbt_is_sum_before_regression_and_masks_align(self):
        for pid in IDS:
            o, r, t = (load(f"smoke_{k}", pid) for k in ("primary", "hbr", "hbt"))
            self.assertTrue(np.array_equal(o["pairs97"], r["pairs97"]) and np.array_equal(o["pairs97"], t["pairs97"]))
            for bo, br, bt in zip(o["channels"], r["channels"], t["channels"]):
                for key in ("chgood", "smask", "regressors"):
                    self.assertTrue(np.array_equal(bo[key], br[key]) and np.array_equal(bo[key], bt[key]))
                hbo, hbr, hbt = (np.asarray(x["XC_pre"], np.float64) for x in (bo, br, bt))
                s = hbo + hbr; good = np.isfinite(s) & np.isfinite(hbt)
                self.assertTrue(np.array_equal(np.isnan(hbt), np.isnan(hbo) | np.isnan(hbr)))
                self.assertLess(np.max(np.abs(hbt[good] - s[good])) / np.max(np.abs(s[good])), 1e-5)

    def test_smoke_primary_reproduces_the_full_primary_export(self):
        for pid in IDS:
            m, r = load("smoke_primary", pid), load("primary", pid)
            np.testing.assert_array_equal(np.isnan(m["FC"]), np.isnan(r["FC"]))
            np.testing.assert_array_equal(np.nan_to_num(m["FC"]), np.nan_to_num(r["FC"]))
            for a, b in zip(m["channels"], r["channels"]):
                np.testing.assert_array_equal(np.nan_to_num(np.asarray(a["XC_post"], float)), np.nan_to_num(np.asarray(b["XC_post"], float)))

    def test_regressor_channels_unchanged_and_metadata(self):
        for pid in IDS:
            for name, chrom, hp in (("hbr", "hbr", None), ("hbt", "hbt", None), ("highpass_0.04", "hbo", .04), ("highpass_0.01", "hbo", .01)):
                m = load(f"smoke_{name}", pid); rules = m["info"]["rules"]
                self.assertEqual(rules["chromophore"], chrom)
                stored = rules["highpass"]; stored = None if np.size(stored) == 0 else float(np.ravel(stored)[0])
                self.assertEqual(stored, hp)
                self.assertTrue(np.isfinite(np.asarray(m["FC"], float)).all())
                for blk in m["channels"]:
                    self.assertEqual(blk["chromophore"], chrom)
                    pre, post = np.asarray(blk["XC_pre"], float), np.asarray(blk["XC_post"], float)
                    for c in np.flatnonzero(np.asarray(blk["regressors"], bool) & np.asarray(blk["chgood"], bool)):
                        np.testing.assert_array_equal(np.nan_to_num(pre[c]), np.nan_to_num(post[c]))

    def test_python_aggregation_and_robust_estimator_match_matlab(self):
        weights = pd.read_csv(WEIGHTS); tested = 0
        for config in ("smoke_hbr", "smoke_hbt", "smoke_highpass_0.04", "smoke_highpass_0.01"):
            for pid in IDS:
                m = load(config, pid)
                definition = four_node_definition(weights, m["pairs97"])
                for k, block in enumerate(m["channels"]):
                    ts, counts = aggregate(np.asarray(block["XC_post"], float).T, definition)
                    self.assertTrue((counts >= 2).all())
                    r = robust_corrcoef(ts[np.asarray(block["smask"], bool)])
                    np.testing.assert_allclose(edges(r), edges(m["FC"][k]), atol=1e-6, rtol=0); tested += 1
        self.assertGreaterEqual(tested, 56)


class FullExports(unittest.TestCase):
    def test_full_hbr_and_highpass_exports_agree_with_matlab(self):
        weights = pd.read_csv(WEIGHTS)
        for config in ("hbr", "highpass_0.04"):
            files = sorted((PIPE / config / "participants").glob("*.mat"))[:4]
            if len(files) < 4:
                self.skipTest(f"Requires four participant exports of the {config} configuration")
            for f in files:
                m = io.loadmat(f, simplify_cells=True); definition = four_node_definition(weights, m["pairs97"])
                for k, block in enumerate(m["channels"]):
                    ts, _ = aggregate(np.asarray(block["XC_post"], float).T, definition)
                    np.testing.assert_allclose(edges(robust_corrcoef(ts[np.asarray(block["smask"], bool)])), edges(m["FC"][k]), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
