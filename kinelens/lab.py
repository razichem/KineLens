"""Small physical chemistry models. Concentrations in mol/L, times in seconds."""

import numpy as np
from scipy.constants import R, physical_constants
from scipy.linalg import expm

F = physical_constants["Faraday constant"][0]


def network(edges, duration=12, a0=1, count=300, seed=42):
    """Four conserved states A,I,B,C with directed unimolecular transitions."""
    if not (0 < duration <= 1e7 and 0 < a0 <= 1e5 and 1 <= count <= 100000):
        raise ValueError("Invalid simulation range")
    Q = np.zeros((4, 4))
    for src, dst, k in edges:
        if src == dst or not 0 <= src < 4 or not 0 <= dst < 4 or not 0 <= k <= 1e6:
            raise ValueError("Check edge")
        Q[src, dst] += k
    Q -= np.diag(Q.sum(axis=1))
    if duration * np.max(-np.diag(Q)) > 1e6:
        raise ValueError("Reduce rate × time")
    t = np.linspace(0, duration, 121)
    P = expm(Q * t[1])
    if P.min() < -1e-8 or not np.allclose(P.sum(axis=1), 1):
        raise ArithmeticError("Transition error")
    P = P.clip(0, 1)
    P /= P.sum(axis=1)[:, None]
    exact = np.zeros((len(t), 4))
    exact[0, 0] = a0
    mc = np.zeros_like(exact, dtype=int)
    mc[0, 0] = count
    rng = np.random.default_rng(seed)
    for j in range(1, len(t)):
        exact[j] = exact[j - 1] @ P
        mc[j] = sum(rng.multinomial(n, p) for n, p in zip(mc[j - 1], P))
    return t, exact, mc * a0 / count


def experiment(mode, p):
    x, y, z = map(float, p)
    if not np.isfinite(p).all() or max(map(abs, p)) > 1e25:
        raise ValueError("Invalid parameter")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if mode == 0:
            if z <= 0:
                raise ValueError("T > 0 K")
            T = np.linspace(0.7 * z, 1.3 * z, 151)
            logK = (y - x * 1000 / T) / R
            return (
                T,
                logK,
                "T (K)",
                "ln K°",
                f"ΔG° = {x - z * y / 1000:.5g} kJ/mol     log₁₀ K° = {(y - x * 1000 / z) / R / np.log(10):.5g}",
            )
        if mode == 1:
            if y < 1 or int(y) != y or z <= 0:
                raise ValueError("n = positive integer, T > 0")
            q = np.linspace(-4, 4, 161)
            slope = R * z * np.log(10) / (y * F)
            return (
                q,
                x - slope * q,
                "log₁₀ Q",
                "E (V)",
                f"Slope = {-slope * 1000:.5g} mV/decade",
            )
        if mode == 2:
            if min(p) <= 0:
                raise ValueError("Positive ε, l, c required")
            c = np.linspace(0, z, 120)
            return c, x * y * c, "c (M)", "Absorbance", f"A(max) = {x * y * z:.5g}"
        if mode == 3:
            if min(p) <= 0:
                raise ValueError("Positive K, r_max, c required")
            c = np.linspace(0, z, 120)
            return (
                c,
                y * x * c / (1 + x * c),
                "c (M)",
                "Rate (M/s)",
                f"θ(max) = {x * z / (1 + x * z):.5g}",
            )
        if mode == 4:
            if x <= 0 or z <= 0:
                raise ValueError("A, T > 0")
            T = np.linspace(0.7 * z, 1.3 * z, 121)
            return (
                1000 / T,
                np.log(x) - 1000 * y / (R * T),
                "1000 / T (1/K)",
                "ln(k / s⁻¹)",
                f"ln k(T) = {np.log(x) - 1000 * y / R / z:.5g}",
            )
    raise ValueError("Unknown mode")


def uv_fit(c, absorbance, path):
    if path <= 0 or len(c) < 3 or np.ptp(c) <= 0 or min(c) < 0:
        raise ValueError("Check c, path")
    slope, offset = np.polyfit(c, absorbance, 1)
    return slope / path, offset, slope * c + offset
