import unittest, tempfile
from pathlib import Path
import numpy as np
from kinelens import api, lab, inference as kin, iofiles as io


class Models(unittest.TestCase):
    def test_equal_rates(self):
        t = np.arange(6.0)
        v = kin.predict(1, t, 1, 0.5, 0.5)
        np.testing.assert_allclose(v["I"], 0.5 * t * np.exp(-0.5 * t))
        for m in range(3):
            np.testing.assert_allclose(sum(kin.predict(m, t, 1, 0.5, 0.4).values()), 1)

    def test_schemes(self):
        for m in range(3):
            t = np.linspace(0, 12, 25)
            v = kin.predict(m, t, 1, 0.52, 0.23)
            r = kin.analyze(t, dict(A=v["A"], B=v["B"]), sigma=0.025)
            self.assertEqual(r["best"]["model"], m)
            np.testing.assert_allclose(r["best"]["params"][0], 0.52, atol=0.00001)

    def test_ambiguity(self):
        r = kin.analyze(*kin.example(True), costs=[1, 1, 0, 0])
        np.testing.assert_allclose(r["fingerprint"][2:], 1 / 3)
        self.assertEqual(r["design"][0], "B")
        self.assertIn("A-only", r["flags"])

    def test_bad(self):
        for t in [[0, 0, 1], [0, np.nan, 1], [1, 3, 2], [-1, 0, 1]]:
            with self.assertRaises(ValueError):
                kin.analyze(t, dict(A=[1, 1, 0.1]))
        with self.assertRaises(ValueError):
            kin.analyze(*kin.example(), sigma=0)

    def test_bad_balance(self):
        r = kin.analyze([0, 1, 2], dict(A=[1, 2, -1]))
        self.assertTrue({"negative", "balance", "outlier"} <= set(r["flags"]))

    def test_simulation(self):
        t, v, mc = lab.network([[0, 1, 0.5], [1, 2, 0.5]])
        np.testing.assert_allclose(v.sum(1), 1)
        np.testing.assert_allclose(mc.sum(1), 1)
        np.testing.assert_allclose(v[:, 1], kin.predict(1, t, 1, 0.5, 0.5)["I"])
        np.testing.assert_array_equal(mc, lab.network([[0, 1, 0.5], [1, 2, 0.5]])[2])

    def test_thermo(self):
        self.assertAlmostEqual(lab.experiment(0, [0, 0, 300])[1][75], 0)
        self.assertAlmostEqual(lab.experiment(1, [0.34, 2, 298])[1][80], 0.34)
        self.assertAlmostEqual(lab.experiment(3, [1, 1, 1])[1][-1], 0.5)
        self.assertAlmostEqual(lab.experiment(4, [1, 0, 300])[1][0], 0)
        c = np.arange(4.0)
        self.assertAlmostEqual(lab.uv_fit(c, 6 * c + 0.1, 2)[0], 3)

    def test_io(self):
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as d:
            for ext in ["xlsx", "csv"]:
                f = Path(d) / ("data." + ext)
                if ext == "csv":
                    io.save_table(f, [0, 1, 2], dict(A=[1, 0.5, 0.25]))
                else:
                    wb = Workbook()
                    for row in [("t", "A"), (0, 1), (1, 0.5), (2, 0.25)]:
                        wb.active.append(row)
                    wb.save(f)
                self.assertEqual(io.read_table(f)[2]["A"][-1], 0.25)

    def test_qe(self):
        sample = "!    total energy = -1.0 Ry\nJOB DONE."
        self.assertAlmostEqual(io.qe_output(sample)[1][0], -13.60569, places=4)
        for v in ["", "convergence NOT achieved\n" + sample, sample[:-10]]:
            with self.assertRaises(ValueError):
                io.qe_output(v)

    def test_ext(self):
        api.register("test", lambda r: r["best"]["model"])
        self.assertEqual(api.evaluate("test", api.analyze(*api.example())), 1)
