import unittest
from pathlib import Path
import numpy as np
from kinelens import fitting

EX = Path(__file__).resolve().parents[1] / "examples"


def table(initial, T, t, **y):
    rows = "\n".join(" ".join(map(str, r)) for r in zip(t, *y.values()))
    return f"{initial} | T={T}\nt {' '.join(y)}\n{rows}"


class Fitting(unittest.TestCase):
    t = np.linspace(0, 10, 15)

    def test_reversible(self):
        a = (0.2 + 0.4 * np.exp(-0.6 * self.t)) / 0.6
        r = fitting.fit("A <-> B", table("A=1", 298, self.t, A=a, B=1 - a))
        np.testing.assert_allclose(r["k"], [0.4, 0.2], rtol=1e-4)

    def test_second_order(self):
        a = 1 / (1 + 2 * 0.3 * self.t)
        r = fitting.fit("2 A -> B", table("A=1", 298, self.t, A=a))
        np.testing.assert_allclose(r["k"], [0.3], rtol=1e-4)

    def test_global_arrhenius(self):
        ea = 50000
        blocks = []
        for T, a0 in ((290, 1), (310, 2), (330, 1)):
            k = 0.2 * np.exp(-ea / fitting.R * (1 / T - 1 / 310))
            blocks.append(table(f"A={a0}", T, self.t, A=a0 * np.exp(-k * self.t)))
        r = fitting.fit("A -> B", "\n\n".join(blocks))
        self.assertAlmostEqual(r["x"][1], 50, places=2)

    def test_absorbance(self):
        a = np.exp(-0.3 * self.t)
        data = table("A=1", 298, self.t, A=1200 * a).replace("\nt ", "\nε A = 1200\nt ")
        np.testing.assert_allclose(fitting.fit("A -> B", data)["k"], [0.3], rtol=1e-4)

    def test_two_wavelengths(self):
        a = np.exp(-0.3 * self.t)
        data = table("A=1", 298, self.t, w1=100 * a + 20 * (1 - a), w2=10 * a + 90 * (1 - a))
        data = data.replace("\nt ", "\nε A = 100 10\nε B = 20 90\nt ")
        np.testing.assert_allclose(fitting.fit("A -> B", data)["k"], [0.3], rtol=1e-4)

    def test_compare(self):
        a = (0.2 + 0.4 * np.exp(-0.6 * self.t)) / 0.6
        text = fitting.compare(table("A=1", 298, self.t, A=a, B=1 - a))["text"]
        self.assertIn("Best: A <-> B", text)

    def test_real_pinene(self):
        r = fitting.fit((EX / "pinene-reactions.txt").read_text(), (EX / "pinene-data.txt").read_text("utf8"))
        # published least-squares optimum of the COPS benchmark
        self.assertAlmostEqual(r["sse"], 19.872, places=2)
