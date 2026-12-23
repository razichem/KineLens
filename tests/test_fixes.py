import unittest, numpy as np
from kinelens import studio, inference as kin


class Fixes(unittest.TestCase):
    def test_interval_not_collapsed(self):
        r = kin.analyze(*kin.example(), sigma=0.012, grid=121)
        for lo, mid, hi in r["best"]["intervals"]:
            self.assertLess(lo, mid)
            self.assertLess(mid, hi)

    def test_names(self):
        _, y, _ = studio.mass("Fe3+ + متانول -> ethyl acetate ; 1", {"Fe3+": 1, "متانول": 1}, 1)
        self.assertEqual(set(y), {"Fe3+", "متانول", "ethyl acetate"})
        self.assertEqual(studio.initial("A=1, 1,3-butadiene=2"), {"A": 1, "1,3-butadiene": 2})
