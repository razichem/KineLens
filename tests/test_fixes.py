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


class Warnings(unittest.TestCase):
    def test_reversible_suggested(self):
        t = np.linspace(0, 12, 25)
        a = (0.2 + 0.4 * np.exp(-0.6 * t)) / 0.6
        self.assertIn("reversible", kin.analyze(t, dict(A=a, B=1 - a), sigma=0.01)["flags"])

    def test_fast_step_and_not_decisive(self):
        t = np.linspace(0, 12, 25)
        y = kin.predict(0, t, 1, 0.3, 0)
        self.assertIn("fast-step", kin.analyze(t, dict(y))["flags"])
        data = "A=1\nt A B\n" + "\n".join(f"{i} {a} {b}" for i, a, b in zip(t, y["A"], y["B"]))
        noisy = studio.np.random.default_rng(1).normal(0, 0.01, (2, 25))
        data = "A=1\nt A B\n" + "\n".join(f"{i} {a} {b}" for i, a, b in zip(t, y["A"] + noisy[0], y["B"] + noisy[1]))
        self.assertRegex(studio_compare(data), "NOT DECISIVE|قطعی نیست")


def studio_compare(data):
    from kinelens import fitting

    return fitting.compare(data)["text"]
