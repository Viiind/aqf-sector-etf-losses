import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import analysis
from analysis import (adjusted_prices, bootstrap, decode_prices, decompose,
                      draw_blocks, split_periods, summarize, validate_calendar, worst_days)


class AnalysisTests(unittest.TestCase):
    def test_csv_prices_match_the_chart_price_adjustment(self):
        chart_result = {
            "meta": {"exchangeTimezoneName": "UTC"},
            "timestamp": [1577923200, 1578009600],
            "indicators": {
                "quote": [{"open": [100, 105], "close": [102, 110]}],
                "adjclose": [{"adjclose": [98, 107]}],
            },
        }
        with TemporaryDirectory() as root:
            data = Path(root) / "data"
            data.mkdir()
            (data / "XLB.csv").write_text(
                "Date,Open,Close,Adj Close,Volume\n"
                "2020-01-02,100,102,98,1\n"
                "2020-01-03,105,110,107,2\n",
                encoding="utf-8",
            )
            with patch.object(analysis, "ROOT", Path(root)):
                self.assertEqual(analysis.load_prices("XLB"), decode_prices(chart_result))

    def test_log_decomposition(self):
        parts, daily = decompose(np.array([100, 96]), np.array([100, 95]))
        np.testing.assert_allclose(parts[0], np.log([0.96, 95 / 96]), rtol=0, atol=1e-14)
        self.assertAlmostEqual(daily[0], np.log(0.95))

    def test_adjusted_open(self):
        self.assertEqual(adjusted_prices(95, 100, 80), (76, 80))

    def test_invalid_prices(self):
        for value in (None, float("nan"), float("inf"), 0, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid"):
                adjusted_prices(value, 100, 90)

    def test_duplicate_session(self):
        result = {"meta": {"exchangeTimezoneName": "UTC"},
                  "timestamp": [1577923200, 1577923201],
                  "indicators": {"quote": [{"open": [100, 101], "close": [100, 101]}],
                                 "adjclose": [{"adjclose": [99, 100]}]}}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            decode_prices(result)

    def test_exact_tail_count(self):
        for n, k5, k1 in ((4254, 213, 43), (2515, 126, 26), (1739, 87, 18)):
            self.assertEqual(len(worst_days(np.arange(n), 0.05)), k5)
            self.assertEqual(len(worst_days(np.arange(n), 0.01)), k1)

    def test_tied_returns_keep_date_order(self):
        np.testing.assert_array_equal(worst_days(np.array([-2, -3, -3]), 0.5), [1, 2])

    def test_difference_sign(self):
        self.assertAlmostEqual(summarize(np.array([[-0.01, -0.035]]), 0.05)["difference"], 0.025)

    def test_bootstrap_preserves_paired_rows_and_tails(self):
        parts = np.column_stack((np.linspace(-2, 1, 100), np.linspace(-2, 1, 100) - 0.25))
        indices = draw_blocks(100, 5, 12)
        np.testing.assert_allclose(bootstrap(parts, indices), 0.25, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(np.diff(indices.reshape(12, -1, 5), axis=-1), 1)

    def test_bootstrap_reproducibility(self):
        np.testing.assert_array_equal(draw_blocks(31, 5, 12, 42), draw_blocks(31, 5, 12, 42))

    def test_period_boundary(self):
        before, after = split_periods(np.array(["2019-12-31", "2020-01-02"]))
        np.testing.assert_array_equal(before, [True, False])
        np.testing.assert_array_equal(after, [False, True])

    def test_synthetic_tail_reversal(self):
        data = np.zeros((100, 2))
        data[0] = [-10, 0]
        data[1:5] = [0, -4]
        result = bootstrap(data, np.arange(100)[None, :])
        np.testing.assert_allclose(result[0], [1.2, -10], rtol=0, atol=1e-14)

    def test_xnys_calendar_detects_missing_sessions(self):
        sessions = validate_calendar({})
        self.assertEqual(
            (len(sessions), sessions[0], sessions[1], sessions[-1]),
            (4255, "2010-01-04", "2010-01-05", "2026-12-02"),
        )
        with self.assertRaisesRegex(ValueError, "missing=.*2010-01-05"):
            validate_calendar({"XLB": dict.fromkeys(sessions[:1] + sessions[2:])})


if __name__ == "__main__":
    unittest.main()
