"""Checks of the smoke-run validation, the quality-control rules and the cache of the sensitivity analysis."""
import contextlib
import io as textio
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import io

import qc_rules as qc
import sensitivity_summary as sensitivity
import validate_variants as validation


class QualityRules(unittest.TestCase):
    def setUp(self):
        self.args = qc.parse_args([])
        self.pairs = np.array([(i // 30 + 1, i % 30 + 1) for i in range(89)] + [(i, 30 + i) for i in range(1, 9)])
        self.pairs[87:89] = [(11, 11), (19, 19)]
        parcels = ['DefaultA_PFCm', 'DefaultA_IPL', 'DorsAttnA_SPL', 'DefaultA_Temp']
        self.weights = pd.DataFrame([
            dict(channel=f'S{s}D{d}', parcel=parcels[i // 2], weight=.2)
            for i, (s, d) in enumerate(self.pairs[:8])
        ] + [dict(channel='S1D1', parcel=parcels[1], weight=.1),
             dict(channel='S1D9', parcel=parcels[0], weight=.005)])

    def block(self, nlong=63, nshort=1, windows=80, fs=5.1):
        good = np.zeros(97, bool); good[:nlong] = True; good[89:89+nshort] = True
        return dict(ID='H1', group='HC', condition='RS0', pairs=self.pairs, short=self.pairs[:, 1] > 30,
                    sci=np.repeat(good[:, None], windows, axis=1).astype(float), psp=np.ones((97, windows)),
                    n_windows=windows, fs=fs, samp_per_window=15, n_samples=windows * 15)

    def evaluate(self, b):
        return qc.evaluate_block(b, self.weights, self.args, {'H1'})

    def test_short_channels_do_not_count_toward_long_channel_threshold(self):
        self.assertFalse(self.evaluate(self.block(nlong=62, nshort=8))['block_pass'])
        self.assertTrue(self.evaluate(self.block(nlong=63, nshort=1))['block_pass'])
        self.args.block_pass = .5
        self.assertFalse(self.evaluate(self.block(nlong=44, nshort=8))['block_pass'])
        self.assertTrue(self.evaluate(self.block(nlong=45))['block_pass'])

    def test_exclusive_nodes_and_weight_floor(self):
        r = self.evaluate(self.block())
        self.assertTrue(r['node_pass'])
        self.assertEqual([r[f'{n}_good'] for n in qc.NODES], [2, 2, 2, 2])
        b = self.block(); b['sci'][2] = 0
        self.assertFalse(self.evaluate(b)['node_pass'])

    def test_actual_sample_duration_and_clipped_last_window(self):
        self.assertTrue(self.evaluate(self.block())['window_pass'])  # 235.29 s: above the 210-s minimum
        r = self.evaluate(self.block(windows=71))  # nominal 213 s; actual duration below 210 s
        self.assertFalse(r['window_pass'])
        self.assertAlmostEqual(r['kept_seconds'], 71 * 15 / 5.1)
        b = self.block(windows=72); self.assertTrue(self.evaluate(b)['window_pass'])
        b['n_samples'] = 1070
        r = self.evaluate(b); self.assertEqual(r['kept_samples'], 1070)
        self.assertFalse(r['window_pass'])
        self.assertTrue(self.evaluate(self.block(windows=70, fs=5))['window_pass'])  # exactly 210 s

    def test_regression_availability_and_explicit_short_requirement(self):
        b = self.block(nshort=0)
        self.assertFalse(self.evaluate(b)['regression_ok'])
        b['sci'][87] = 1
        self.assertTrue(self.evaluate(b)['all_pass'])
        self.args.ss_fallback = 'exclude'
        self.assertFalse(self.evaluate(b)['all_pass'])

    def test_participant_needs_every_condition_exactly_once(self):
        row = self.evaluate(self.block())
        full = pd.DataFrame([row | {'condition': c} for c in qc.CONDS])
        self.assertTrue(qc.participant_summary(full).loc['H1', 'all'])
        self.assertFalse(qc.participant_summary(full.iloc[:-1]).loc['H1', 'all'])
        duplicated = pd.concat([full.iloc[:-1], full.iloc[:1]])
        self.assertFalse(qc.participant_summary(duplicated).loc['H1', 'all'])


class SmokeValidation(unittest.TestCase):
    def fixtures(self):
        pairs = np.array([(11, 11), (19, 19), (15, 15), (23, 23), (1, 31), (2, 32), (1, 1)])
        pre = np.arange(70., dtype=float).reshape(7, 10) + 1
        reg = np.array([True, True, False, False, True, True, False])
        fixtures = {}
        for name, (chrom, hp) in validation.EXPECT.items():
            factor = {'hbo': 1., 'hbr': 2., 'hbt': 3.}[chrom]
            before = pre * factor; after = before.copy(); after[~reg] *= .5
            spectrum = dict(frequency=np.array([.02, .04, .1, .5]), power=np.ones((4, 7)))
            filtered = dict(frequency=spectrum['frequency'], power=np.ones((4, 7)))
            if hp == .04: filtered['power'][1] *= .25
            blocks = [dict(condition=c, Fs=5.086, onset=float(k * 360), XC_pre=before, XC_post=after,
                           chgood=np.ones(7, bool), smask=np.ones(10, bool), winmask=np.ones((2, 7), bool),
                           regressors=reg, chromophore=chrom,
                           spectra={f'wavelet_{chrom}': spectrum, f'filtered_{chrom}': filtered})
                      for k, c in enumerate(qc.CONDS)]
            m = dict(pairs97=pairs, channels=blocks,
                     info=dict(conditions=qc.CONDS, rules=dict(chromophore=chrom, highpass=[] if hp is None else hp,
                                                               wavelet_scaling='keep' if hp else 'remove')))
            m.update({key: np.ones((7, 4, 4)) for key in ('FC', 'FC_pre', 'FC_ctrl', 'FC_pre_ctrl', 'TS')})
            fixtures['smoke_' + name] = m
        return fixtures

    def test_fresh_smoke_succeeds_and_full_comparison_is_explicit(self):
        fixtures = self.fixtures()
        def load(config, pid):
            if config not in fixtures: raise FileNotFoundError(config)
            return fixtures[config]
        with tempfile.TemporaryDirectory() as tmp, patch.object(validation, 'load', side_effect=load), contextlib.redirect_stdout(textio.StringIO()):
            args = ['--ids', 'H1,M1', '--out', str(Path(tmp) / 'report.md')]
            with self.assertRaises(SystemExit) as status: validation.main(args)
            self.assertEqual(status.exception.code, 0)
            self.assertIn('NOT RUN', (Path(tmp) / 'report.md').read_text())
            with self.assertRaises(FileNotFoundError): validation.main(args + ['--compare-full'])
            fixtures['primary'] = fixtures['smoke_primary']
            with self.assertRaises(SystemExit) as status: validation.main(args + ['--compare-full'])
            self.assertEqual(status.exception.code, 0)
            fixtures['primary'] = fixtures['primary'] | {'FC': np.zeros((7, 4, 4))}
            with self.assertRaises(SystemExit) as status: validation.main(args + ['--compare-full'])
            self.assertEqual(status.exception.code, 1)


class SensitivityCache(unittest.TestCase):
    def test_reuses_identical_sources_but_invalidates_changed_data_and_unfingerprinted_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); participants = root / 'participants'; participants.mkdir()
            cache = root / 'cache'; cache.mkdir()
            conditions = ['RS0', 'Sham', '2 Hz', '10 Hz', '25 Hz', '40 Hz', 'RS1']
            labels = np.array(['mPFC', 'IPL', 'dPPC', 'LTC'], dtype=object)
            fc = {f'FC_{g}_all': np.ones((1, 7, 4, 4)) for g in ('HC', 'MDD')}
            fc.update(Desired_subjects_HC=np.array(['H1'], dtype=object), Desired_subjects_MDD=np.array(['M1'], dtype=object),
                      node_labels=labels, condition_names=np.array(conditions, dtype=object))
            io.savemat(root / 'FC.mat', fc)
            rng = np.random.default_rng(3)
            def write(pid):
                io.savemat(participants / f'{pid}.mat', dict(info=dict(node_labels=labels), TS=rng.normal(size=(7, 30, 4))))
            write('H1'); write('M1')
            cell = dict(cell='example', path=str(root), fc_from='node_time_series')
            def load(): return sensitivity.load_cell(cell, pd.DataFrame(), cache)[3]
            initial = load()
            with patch.object(sensitivity, 'robust_corrcoef', side_effect=AssertionError('Unchanged sources should reuse the cache')):
                np.testing.assert_array_equal(initial, load())
            write('M1'); changed = load()
            self.assertFalse(np.allclose(initial, changed))
            fresh = root / 'fresh'; fresh.mkdir()
            np.testing.assert_allclose(changed, sensitivity.load_cell(cell, pd.DataFrame(), fresh)[3])
            # A cache without a fingerprint is rebuilt even when the participant IDs match.
            np.savez(cache / 'recomputed_example.npz', ids_hc=['H1'], ids_mdd=['M1'], E_hc=np.zeros((1, 7, 6)), E_mdd=np.zeros((1, 7, 6)))
            np.testing.assert_allclose(changed, load())
            # The assembled FC file is also part of the cache identity.
            fc['created_on'] = 'changed'; io.savemat(root / 'FC.mat', fc)
            with patch.object(sensitivity, 'robust_corrcoef', wraps=sensitivity.robust_corrcoef) as estimator:
                load()
                self.assertEqual(estimator.call_count, 14)


if __name__ == '__main__':
    unittest.main()
