import unittest

import numpy as np
import pandas as pd

from build_features import BOOK, TRADE, check, features


class WindowTest(unittest.TestCase):
    def test_boundaries_and_roll(self):
        seconds = [0, 1, 2, 3, 30, 31, 60, 80, 82, 84, 90, 100, 110, 120,
                   135, 139, 140, 169, 170, 198, 199, 200, 369, 370, 399,
                   400, 539, 540, 569, 570, 599]
        b = pd.DataFrame([[i, s, 99. + j, 101. + j, 20, 80]
                          for i in (8, 5) for j, s in enumerate([0, 20, 45, 170, 200, 400, 599])],
                         columns=BOOK)
        t = pd.DataFrame([[i, s, 100., j + 1, 1] for i in (8, 5)
                          for j, s in enumerate(seconds)], columns=TRADE)
        out = features(b.iloc[::-1], t.iloc[::-1], 3)
        check(out, t, 3)
        self.assertEqual(out.shape, (2 * sum(0 < t < w for t in seconds
                                             for w in (200, 400, 600)), 43))
        for _, g in out.groupby(["time_id", "window_seconds"]):
            g = g.set_index("seconds_in_bucket")
            self.assertEqual(g.loc[1, "is_large_trade"], 0)
            self.assertTrue(np.isnan(g.loc[1, "side_pressure"]))
            self.assertEqual(g.loc[2, "signed_pressure"], 0)
            self.assertAlmostEqual(g.loc[2, "avg_depth_consumption_10"], 0.025)
            self.assertAlmostEqual(g.loc[2, "large_trade_rate_10"], 0.5)
            self.assertTrue(np.isnan(g.loc[30, "past30"]))
            self.assertAlmostEqual(g.loc[31, "past30"], 1e4 * np.log(100.4 / 99.4))
            self.assertAlmostEqual(g.loc[169, "future_mid_1"], 1e4 * np.log(103. / 102.))
            self.assertTrue(np.isnan(g.iloc[-1].future_wap_1))
        with self.assertRaises(ValueError):
            features(b.loc[b.seconds_in_bucket != 0], t, 3)


if __name__ == "__main__":
    unittest.main()
