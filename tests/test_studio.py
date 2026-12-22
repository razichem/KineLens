import unittest, numpy as np
from kinelens import studio, inference


class Studio(unittest.TestCase):
    def test_graph(self):
        first = studio.discovery(*inference.example(), 1, 0.03)
        self.assertIn("A→I, I→B", first[2].splitlines()[1])

    def test_mass(self):
        t, y, _ = studio.mass("2 A -> B ; 1", {"A": 1}, 1)
        np.testing.assert_allclose(y["A"] + 2 * y["B"], 1)
        self.assertAlmostEqual(y["A"][-1], 1 / 3, 6)

    def test_chemistry(self):
        x, y, _ = studio.models(2, [1, 0.5, 5, 1])
        np.testing.assert_allclose(y["AB"], 5 * y["A"] * y["B"], atol=1e-10)
        for i in range(3, 7):
            x, y, _ = studio.models(
                i, [0.2, 0.1, 298, 1e-9] if i != 4 else [0.1, 0.1, 0.5, 298]
            )
            self.assertTrue(all(np.isfinite(v).all() for v in y.values()))

    def test_neb(self):
        profile, _ = studio.qe_read(
            "activation energy (->) = 2 eV\nimage energy (eV) error\n1 -3 0 T\n2 -1 0 F\n3 -3 0 T\nneb: convergence achieved\nJOB DONE."
        )
        self.assertEqual(profile.max(), 2.0)
