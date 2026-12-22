"""Numerical checks of the statistics helpers and, when pipeline exports exist, of the node aggregation against MATLAB.
    uv run python -m unittest discover -s analysis/tests -t analysis
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import io, spatial, stats

from node_aggregation import ROOT, WEIGHTS, aggregate, filter_channels, four_node_definition
from pattern_statistics import clinical_family, distances, rank_correlation, selection_test
from fc_core import edges
from robust_fc import robust_corrcoef


class StatisticsChecks(unittest.TestCase):
    def test_distance_and_rank_against_scipy(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(5, 6)); template = rng.normal(size=6)
        for metric in ("correlation", "cosine"):
            expected = spatial.distance.cdist(x, template[None], metric=metric).ravel()
            np.testing.assert_allclose(distances(x, template, metric), expected, atol=1e-14)
        tied = np.array([1, 2, 2, 4, 4, 6])
        np.testing.assert_allclose(rank_correlation(x, tied), [stats.spearmanr(a, tied).statistic for a in x])

    def test_family_permutations_with_ties_and_missing_feature(self):
        rng = np.random.default_rng(921)
        clinical = rng.integers(5, 30, size=(19, 2)).astype(float)
        features = {"a": rng.normal(size=19), "b": rng.normal(size=19)}
        features["b"][:5] = np.nan
        seed, nperm = 345, 199
        result, _ = clinical_family(features, clinical, np.random.default_rng(seed), nperm)
        rng = np.random.default_rng(seed)
        permutations = np.array([rng.permutation(19) for _ in range(nperm)])
        nulls, observations = [], []
        for row in result.itertuples():
            x = features[row.feature]; mask = np.isfinite(x)
            scale = ["HAMD24", "HAMD17"].index(row.scale)
            observed = stats.spearmanr(x[mask], clinical[mask, scale]).statistic
            null = np.array([stats.spearmanr(x[mask], clinical[p[mask], scale]).statistic for p in permutations])
            self.assertAlmostEqual(row.rho, observed, places=13)
            self.assertEqual(row.p, (1 + (np.abs(null) >= abs(observed) - 1e-12).sum()) / (nperm + 1))
            nulls.append(null); observations.append(observed)
        maximum = np.max(np.abs(nulls), axis=0)
        expected = [(1 + (maximum >= abs(r) - 1e-12).sum()) / (nperm + 1) for r in observations]
        np.testing.assert_allclose(result.p_maxstat, expected)
        self.assertTrue((result.p_maxstat >= result.p).all())

    def test_selection_test_preserves_within_participant_structure(self):
        # With identical conditions, observed and every null advantage are zero.
        five = np.repeat(np.arange(19, dtype=float)[:, None], 5, axis=1)
        self.assertEqual(selection_test(five, np.random.default_rng(91), 201), 1)

    def test_aggregation_requires_coverage_and_renormalises(self):
        definition = dict(weights=np.array([[1., 0.], [3., 0.], [0., 1.]]), minimum=2)
        x = np.column_stack([np.arange(20.), 2 * np.arange(20.), np.full(20, np.nan)])
        ts, count = aggregate(x, definition)
        np.testing.assert_allclose(ts[:, 0], 1.75 * np.arange(20.))
        self.assertTrue(np.isnan(ts[:, 1]).all())
        np.testing.assert_array_equal(count, [2, 0])
        filtered = filter_channels(x, 5.086, (.1, .5))
        self.assertTrue(np.isfinite(filtered[:, :2]).all())
        self.assertTrue(np.isnan(filtered[:, 2]).all())


class SavedMatlabChecks(unittest.TestCase):
    def test_export_aggregation_and_robust_estimator(self):
        path = ROOT / "results/pipeline/primary/participants"
        files = sorted(path.glob("*.mat"))[:4]
        if len(files) < 4:
            self.skipTest("Requires four participant exports of the primary configuration")
        weights = pd.read_csv(WEIGHTS)
        tested = 0
        for f in files:
            m = io.loadmat(f, simplify_cells=True)
            definition = four_node_definition(weights, m["pairs97"])
            expected = m["nodeW"].copy(); expected[expected < .01] = 0
            expected[m["pairs97"][:, 1] > 30] = 0
            np.testing.assert_allclose(definition["weights"], expected, atol=1e-14)
            for k, block in enumerate(m["channels"]):
                ts, counts = aggregate(np.asarray(block["XC_post"], float).T, definition)
                self.assertTrue((counts >= 2).all())
                r = robust_corrcoef(ts[np.asarray(block["smask"], bool)])
                np.testing.assert_allclose(edges(r), edges(m["FC"][k]), atol=1e-6, rtol=0)
                tested += 1
        self.assertGreaterEqual(tested, 20)


if __name__ == "__main__":
    unittest.main()
