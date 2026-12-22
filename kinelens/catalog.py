"""Small editable teaching library. Rates are illustrative, not empirical."""

NETWORKS = {
    "Direct   A → B": [[0, 2, 0.52]],
    "Sequential   A → I → B": [[0, 1, 0.52], [1, 2, 0.23]],
    "Parallel   A → B, C": [[0, 2, 0.32], [0, 3, 0.2]],
    "Reversible   A ⇌ B": [[0, 2, 0.4], [2, 0, 0.2]],
    "Cycle   A → I → B → A": [[0, 1, 0.5], [1, 2, 0.3], [2, 0, 0.2]],
}
# formula, molar mass (g/mol, approximate), net charge
COMPOUNDS = {
    "H2O": (18.015, 0),
    "CO2": (44.01, 0),
    "O2": (31.998, 0),
    "H2": (2.016, 0),
    "N2": (28.014, 0),
    "NaCl": (58.44, 0),
    "CO": (28.01, 0),
    "Na+": (22.990, 1),
    "Cl-": (35.45, -1),
    "Cu2+": (63.546, 2),
}
COMPOUNDS.update(
    {
        s: (m, 0)
        for s, m in zip(
            "HCl NaOH KOH Na2SO4 NH3 CaCO3 H2SO4 HNO3 CH4 C2H6O C3H6O H2O2 N2O NO NO2 SO2 SO3 ZnO Fe2O3 Al2O3 SiO2 TiO2 CuSO4 NaHCO3 MgO KCl".split(),
            [
                36.46,
                40,
                56.11,
                142.04,
                17.031,
                100.09,
                98.08,
                63.01,
                16.043,
                46.07,
                58.08,
                34.015,
                44.01,
                30.01,
                46.01,
                64.07,
                80.06,
                81.38,
                159.69,
                101.96,
                60.08,
                79.87,
                159.61,
                84.01,
                40.30,
                74.55,
            ],
        )
    }
)
