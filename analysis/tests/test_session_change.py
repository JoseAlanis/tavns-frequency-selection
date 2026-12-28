"""Deterministic checks for session_change.py and, when outputs exist, consistency with the saved distances."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import stats

from pattern_statistics import distances
from fc_core import edges, load_fc
from session_change import ROOT, bootstrap_contrast, evaluate, loo_references, paired_change


class References(unittest.TestCase):
    def test_hand_calculated_loo_templates_and_duplicate_exclusion(self):
        E = np.array([[1., 0, 0, 0, 0, 0], [0, 1., 0, 0, 0, 0], [0, 0, 1., 0, 0, 0]])
        uniq, T, valid = loo_references(["a", "b", "c"], E)
        np.testing.assert_allclose(T[list(uniq).index("a")], E[[1, 2]].mean(axis=0))
        uniq, T, valid = loo_references(["a", "a", "b", "c"], E[[0, 0, 1, 2]])
        np.testing.assert_allclose(T[list(uniq).index("a")], E[[1, 2]].mean(axis=0))      # both copies of a excluded
        np.testing.assert_allclose(T[list(uniq).index("b")], np.array([2., 0, 1, 0, 0, 0]) / 3)
        uniq, T, valid = loo_references(["a", "a"], E[[0, 0]])
        self.assertFalse(valid.any())                                                      # empty exclusion pool -> invalid

    def test_identical_rest_blocks_give_zero_change_and_zero_contrast(self):
        rng = np.random.default_rng(5); E_hc = rng.normal(size=(6, 7, 6)); E_mdd = rng.normal(size=(5, 7, 6))
        E_hc[:, 6] = E_hc[:, 0]; E_mdd[:, 6] = E_mdd[:, 0]
        ids = [f"H{k}" for k in range(6)]
        d_hc, d_mdd, ok = evaluate(ids, E_hc[:, 0], ids, E_hc, E_mdd, "full", "correlation")
        self.assertTrue(ok); np.testing.assert_allclose(paired_change(d_hc, 0, 6), 0, atol=1e-14); np.testing.assert_allclose(paired_change(d_mdd, 0, 6), 0, atol=1e-14)
        boot = bootstrap_contrast(ids, E_hc, E_mdd, 0, 6, "full", "correlation", np.random.default_rng(1), 50)
        np.testing.assert_allclose(boot["draws"][:, 2], 0, atol=1e-14)

    def test_one_draw_matches_manual_calculation_and_shares_the_hc_pool(self):
        rng = np.random.default_rng(11); E_hc = rng.normal(size=(6, 7, 6)); E_mdd = rng.normal(size=(5, 7, 6)); ids = np.array([f"H{k}" for k in range(6)])
        boot = bootstrap_contrast(ids, E_hc, E_mdd, 0, 6, "full", "correlation", np.random.default_rng(3), 1, return_draws=True)
        ih, im = boot["indices"][0]
        pool = E_hc[ih, 0]; full = pool.mean(axis=0)
        manual_mdd = (distances(E_mdd[im][:, 6], full, "correlation") - distances(E_mdd[im][:, 0], full, "correlation")).mean()
        manual_hc = []
        for k, i in enumerate(ih):                                                          # own-ID-excluded reference from the SAME pool
            keep = ids[ih] != ids[i]; t = pool[keep].mean(axis=0)
            manual_hc.append(distances(E_hc[i, 6], t, "correlation") - distances(E_hc[i, 0], t, "correlation"))
        np.testing.assert_allclose(boot["draws"][0], [np.mean(manual_hc), manual_mdd, manual_mdd - np.mean(manual_hc)], atol=1e-12)

    def test_matched_rule_averages_distances_not_templates(self):
        rng = np.random.default_rng(2); E_hc = rng.normal(size=(4, 7, 6)); E_mdd = rng.normal(size=(3, 7, 6)); ids = [f"H{k}" for k in range(4)]
        _, d_full, _ = evaluate(ids, E_hc[:, 0], ids, E_hc, E_mdd, "full", "correlation")
        _, d_matched, _ = evaluate(ids, E_hc[:, 0], ids, E_hc, E_mdd, "matched", "correlation")
        manual = np.mean([distances(E_mdd, np.delete(E_hc[:, 0], k, axis=0).mean(axis=0), "correlation") for k in range(4)], axis=0)
        np.testing.assert_allclose(d_matched, manual, atol=1e-12)
        self.assertGreater(np.abs(d_matched - d_full).max(), 1e-6)


class AgainstSavedOutputs(unittest.TestCase):
    def test_full_template_mdd_baseline_distances_and_loo_rank_stability(self):
        fc = ROOT / "results/pipeline/primary/FC.mat"; d_csv = ROOT / "results/analysis/fc_distances_primary.csv"
        f3 = ROOT / "results/analysis/fc_fig3_primary.csv"
        if not all(p.exists() for p in (fc, d_csv, f3)):
            self.skipTest("Requires the primary FC file and the fc_analysis outputs")
        hc, mdd, ids_hc, ids_mdd, conds, nodes, _ = load_fc(fc); E_hc, E_mdd = edges(hc[..., :4, :4]), edges(mdd[..., :4, :4]); i0 = conds.index("RS0")
        d_hc, d_mdd, ok = evaluate(ids_hc, E_hc[:, i0], ids_hc, E_hc, E_mdd, "full", "correlation")
        saved = pd.read_csv(d_csv).set_index("ID").loc[ids_mdd, "RS0"].to_numpy()
        np.testing.assert_allclose(d_mdd[:, i0], saved, atol=1e-10)
        uniq, T, valid = loo_references(ids_hc, E_hc[:, i0])
        fig3 = pd.read_csv(f3).query("kind == 'loo_hc_template' and scale == 'HAMD24'").set_index("label")
        for k, u in enumerate(uniq):
            d_loo = distances(E_mdd[:, i0], T[k], "correlation")
            self.assertAlmostEqual(stats.spearmanr(d_mdd[:, i0], d_loo).statistic, fig3.loc[u, "rank_stability"], places=10)


if __name__ == "__main__":
    unittest.main()
