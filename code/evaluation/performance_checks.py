"""Independent tests of the released performance tables and figures' underlying data."""
import unittest

import numpy as np
import pandas as pd
from scipy.stats import chi2

from performance import ALPHAS, ORDER, OUT, PLOT, SEEDS, WINDOWS, coverage, score


class PerformanceChecks(unittest.TestCase):
    def test_hand_computed_hit_loss_and_likelihood(self):
        y = np.array([-.03, 0, -.02, .01, -.03])
        q = np.repeat(-.02, 5)
        a = .2
        np.testing.assert_allclose(score(y, q, a), [.008, .004, 0, .006, .008])
        hits = (y < q).astype(int)
        np.testing.assert_array_equal(hits, [1, 0, 0, 0, 1])
        # UC uses 2/5 hits; CC uses 0->0 twice, 0->1 and 1->0 once each.
        uc_lr = 2 * np.log((.4**2 * .6**3) / (a**2 * (1-a)**3))
        cc_lr = 2 * np.log(((2/3)**2 * (1/3)) / (a * (1-a)**3))
        np.testing.assert_allclose(coverage(hits, a), [chi2.sf(uc_lr, 1), chi2.sf(cc_lr, 2)])
        for constant in (np.zeros(5, dtype=int), np.ones(5, dtype=int)):
            self.assertTrue(np.isfinite(coverage(constant, a)).all())

    def test_all_daily_points_and_rendered_table_rows(self):
        daily = pd.read_csv(PLOT / "daily_forecasts_hits_losses.csv.gz", float_precision="round_trip")
        self.assertEqual(daily.date.nunique(), 2618)
        self.assertEqual(daily.groupby("date").realized_return.nunique().max(), 1)
        self.assertFalse(daily.duplicated(["date", "model", "alpha"]).any())
        np.testing.assert_array_equal(daily.hit, daily.realized_return < daily.forecast_quantile)
        residue = daily.realized_return - daily.forecast_quantile
        from_forecasts = np.where(residue >= 0, daily.alpha * residue, (daily.alpha - 1) * residue)
        np.testing.assert_allclose(daily.pinball, from_forecasts, rtol=0, atol=1e-15)
        for _, g in daily.groupby(["model", "alpha"]):
            self.assertTrue(g.date.is_monotonic_increasing)
            self.assertEqual(len(g), 2618)
            self.assertTrue(g.rolling60_pinball_x10000.iloc[:59].isna().all())
            expected = np.convolve(g.pinball, np.ones(60) / 60, mode="valid") * 10000
            np.testing.assert_allclose(g.rolling60_pinball_x10000.iloc[59:], expected, atol=1e-12)
        tables = pd.concat([pd.read_csv(OUT / f"{s}_performance_table.csv")
                            for s in ("full_sample", "market_regime")])
        self.assertEqual(len(tables), 90)
        for (period, a), table in tables.groupby(["period", "alpha"]):
            self.assertEqual(set(table.model), set(ORDER))
            g = daily[daily.alpha == a]
            if period == "Post-GFC":
                g = g[g.date >= "2010-01-01"]
            elif period == "GFC-related stress":
                g = g[g.date < "2010-01-01"]
            t = table.set_index("model").sort_index()
            by_model = g.groupby("model")
            np.testing.assert_array_equal(by_model.hit.sum(), t.actual_hits)
            np.testing.assert_allclose(by_model.pinball.mean() * 10000, t.mean_pinball_x10000)
            np.testing.assert_allclose(t.actual_hits / t.n, t.failure_rate)
            np.testing.assert_allclose(a * t.n, t.expected_hits)
            np.testing.assert_array_equal(t.uc_p >= .05, t.uc_nonrejection_5pct)
            np.testing.assert_array_equal(t.cc_p >= .05, t.cc_nonrejection_5pct)
            np.testing.assert_array_equal(t.mean_pinball == t.mean_pinball.min(), t.lowest_loss)

    def test_supplementary_data(self):
        windows = pd.read_csv(PLOT / "classical_windows.csv")
        full = windows[windows.period == "full"]
        self.assertEqual(set(full.window), set(WINDOWS))
        self.assertEqual(len(full), 5 * len(ALPHAS) * len(WINDOWS))
        seed = pd.read_csv(PLOT / "seed_stability.csv")
        groups = seed.groupby(["model", "alpha"])
        self.assertEqual(len(groups), 12)
        for _, g in groups:
            self.assertEqual(set(g.seed), {str(s) for s in SEEDS} | {"ensemble"})
        lags = pd.read_csv(PLOT / "lookback_performance.csv")
        self.assertEqual(len(lags), 27)
        self.assertEqual(set(lags.model), {"LSTM-L5", "LSTM-L10", "LSTM-L22"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
