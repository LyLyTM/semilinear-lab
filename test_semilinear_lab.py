import unittest
from fractions import Fraction

import semilinear_lab as sl


class TestSpeedup(unittest.TestCase):
    def test_time_remaining(self):
        self.assertEqual(sl.time_remaining(), Fraction(100, 149))
        self.assertAlmostEqual(float(sl.time_remaining()), 0.6711, places=4)

    def test_time_saved(self):
        self.assertEqual(sl.time_saved_fraction(), Fraction(49, 149))
        self.assertAlmostEqual(float(sl.time_saved_fraction()), 0.3289, places=4)

    def test_absolute_times(self):
        new, saved = sl.absolute_times(10)
        self.assertEqual(new, Fraction(1000, 149))
        self.assertAlmostEqual(float(saved), 3.2886, places=4)
        new1, saved1 = sl.absolute_times(1)
        self.assertAlmostEqual(float(saved1), 0.3289, places=4)

    def test_amdahl_floor(self):
        # At least 32.89% of baseline compute must be skipped, overhead aside.
        self.assertEqual(sl.min_skipped_compute_fraction(), Fraction(49, 149))

    def test_up_to_mean_can_be_below_one(self):
        # Max 1.49x over a 9-cell grid, other cells 0.9x: mean ~0.966x.
        mean = sl.mean_speedup_bounds(9)
        self.assertLess(mean, 1)
        self.assertAlmostEqual(float(mean), 0.9656, places=4)


class TestOverhead(unittest.TestCase):
    def test_overhead_total(self):
        self.assertEqual(sl.overhead_total_ms(20), Fraction(25))
        self.assertEqual(sl.overhead_total_ms(40), Fraction(50))

    def test_overhead_batch_scaling(self):
        self.assertEqual(sl.overhead_total_ms(20, batch_rows=8), Fraction(200))

    def test_overhead_share_of_step(self):
        self.assertEqual(sl.overhead_share_of_step(5), Fraction(1, 4))
        self.assertEqual(sl.overhead_share_of_step(100), Fraction(1, 80))

    def test_net_saving_per_skip(self):
        self.assertEqual(sl.net_saving_per_skip_ms(100), Fraction(395, 4))
        # A 1 ms step would lose time by skipping it.
        self.assertLess(sl.net_saving_per_skip_ms(1), 0)

    def test_overhead_share_of_total(self):
        # 20 skips on a 0.5 s generation: 25 ms = 5% of total.
        self.assertEqual(sl.overhead_share_of_total(20, "0.5"), Fraction(1, 20))
        self.assertEqual(sl.overhead_share_of_total(20, 10), Fraction(1, 400))


class TestBDWins(unittest.TestCase):
    def test_sign_p_18_of_18(self):
        self.assertEqual(sl.sign_test_p(18, 18), Fraction(1, 262144))

    def test_fragility(self):
        # 13/18 still p=0.048; 12/18 p=0.119 -> 6 flips to cross 0.05.
        self.assertEqual(sl.fragility(), 6)
        self.assertLessEqual(float(sl.sign_test_p(13, 18)), 0.05)
        self.assertGreater(float(sl.sign_test_p(12, 18)), 0.05)

    def test_wilson(self):
        lo, hi = sl.wilson_interval(18, 18)
        self.assertAlmostEqual(lo, 0.8241, places=4)
        self.assertAlmostEqual(hi, 1.0, places=9)

    def test_split_scenarios(self):
        splits = sl.split_scenarios()
        self.assertIn((9, 9), splits)
        self.assertIn((17, 1), splits)
        # 9/9 on one model is p=1/512; 1/1 is p=1/2.
        self.assertEqual(sl.sign_test_p(9, 9), Fraction(1, 512))
        self.assertEqual(sl.sign_test_p(1, 1), Fraction(1, 2))


class TestCoverage(unittest.TestCase):
    def test_win_claim_coverage(self):
        explicit, qualitative, total = sl.win_claim_coverage()
        self.assertEqual((explicit, qualitative, total), (3, 2, 5))


if __name__ == "__main__":
    unittest.main()
