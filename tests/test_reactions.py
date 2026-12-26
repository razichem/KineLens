import tempfile, unittest
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from scipy.integrate import solve_ivp
from kinelens import fitting

t = np.linspace(0, 8, 21)


def data(start, **y):
    rows = "\n".join(" ".join(map(str, r)) for r in zip(t, *y.values()))
    return f"{start}\nt {' '.join(y)}\n{rows}"


def ode(f, x0):
    return solve_ivp(f, [0, 8], x0, t_eval=t, rtol=1e-10, atol=1e-12).y


class Reactions(unittest.TestCase):
    def check(self, rx, block, expected):
        np.testing.assert_allclose(fitting.fit(rx, block)["k"], expected, rtol=1e-3)

    def test_split(self):
        a = np.exp(-0.3 * t)
        self.check("A -> B + C", data("A=1", A=a, B=1 - a, C=1 - a), [0.3])

    def test_termolecular(self):
        a, b, c = ode(lambda _, x: 0.2 * x[0] ** 2 * x[1] * np.array([-2, -1, 1]), [1, 1, 0])
        self.check("2 A + B -> C", data("A=1, B=1", A=a, C=c), [0.2])

    def test_reversible_bimolecular(self):
        def f(_, x):
            r = 0.6 * x[0] * x[1] - 0.2 * x[2] * x[3]
            return [-r, -r, r, r]

        a, _, c, _ = ode(f, [1, 1.5, 0, 0])
        self.check("A + B <-> C + D", data("A=1, B=1.5", A=a, C=c), [0.6, 0.2])

    def test_zero_and_half_order(self):
        self.check("A -> B ; order A=0", data("A=1", A=1 - 0.1 * t), [0.1])
        self.check("A -> B ; order A=0.5", data("A=1", A=(1 - 0.05 * t) ** 2), [0.1])

    def test_michaelis_menten(self):
        s, p = ode(lambda _, x: 0.4 * x[0] / (0.5 + x[0]) * np.array([-1, 1]), [2, 0])
        r = fitting.fit("S -> P ; mm S", data("S=2", S=s, P=p))
        np.testing.assert_allclose([r["k"][0], 10 ** r["x"][1]], [0.4, 0.5], rtol=1e-3)

    def test_excel_template_and_blanks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.xlsx")
            fitting.write_template(path)
            r = fitting.fit(*fitting.read_workbook(path))
            np.testing.assert_allclose(r["x"][1], 34.5, rtol=0.02)
            book = Workbook()
            book.active.title = "reactions"
            book.active.append(["A -> B"])
            ws = book.create_sheet("one")
            for row in (["A", 1], ["t", "A", "B"], [0, 1, 0], [1, 0.74082, None], [2, None, 0.45119], [3, 0.40657, 0.59343]):
                ws.append(row)
            book.save(path)
            np.testing.assert_allclose(fitting.fit(*fitting.read_workbook(path))["k"], [0.3], rtol=1e-3)
