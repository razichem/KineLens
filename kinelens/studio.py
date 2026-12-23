import os, re, itertools, subprocess, tempfile, shutil, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, brentq, nnls
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.constants import R, physical_constants

F = physical_constants["Faraday constant"][0]


def discovery(t, y, a0, sigma):
    if len(t) > 300:
        raise ValueError("Maximum 300 times")
    data = np.array(list(y.values())).T
    names = "ABIC"
    idx = [names.index(i) for i in y]
    results = []
    for n in (1, 2, 3):
        for edges in itertools.combinations(
            [(0, 1), (0, 2), (0, 3), (2, 1), (2, 3)], n
        ):
            if any(i == 2 for i, j in edges) and (0, 2) not in edges:
                continue

            def sim(p):
                q = np.zeros((4, 4))
                for (i, j), k in zip(edges, np.exp(p) / t[-1]):
                    q[i, j] = k
                q -= np.diag(q.sum(1))
                if t[0] == 0 and np.allclose(
                    t, t[1] * np.arange(len(t)), atol=1e-14, rtol=1e-11
                ):
                    m = expm(q * t[1])
                    v = np.zeros((len(t), 4))
                    v[0, 0] = a0
                    for i in range(1, len(t)):
                        v[i] = v[i - 1] @ m
                    return v
                return a0 * expm(t[:, None, None] * q)[:, 0, :]

            fit = min(
                [
                    least_squares(
                        lambda p: ((sim(p)[:, idx] - data) / sigma).ravel(),
                        np.full(n, h),
                        bounds=(-7, 7),
                        max_nfev=400,
                    )
                    for h in (0.0, 2.0)
                ],
                key=lambda f: f.cost,
            )
            title = ", ".join(names[i] + "→" + names[j] for i, j in edges)
            rank = np.linalg.matrix_rank(
                fit.jac, tol=max(np.linalg.norm(fit.jac) * 1e-5, 1e-6)
            )
            results.append(
                (
                    2 * fit.cost + n * np.log(data.size),
                    title,
                    rank,
                    np.exp(fit.x) / t[-1],
                    sim(fit.x),
                    fit.success,
                )
            )
    results.sort(key=lambda f: f[0])
    score, title, rank, k, z, _ = results[0]
    message = "ΔBIC   rank    reactions    k (s⁻¹)\n" + "\n".join(
        f"{v - score:.2f}     {r}/{len(p)}     {s}   {p.round(4)}" + ("" if ok else "   (not converged)")
        for v, s, r, p, _, ok in results
    )
    if set(y) == {"A"}:
        message = "A alone cannot identify downstream steps.\n" + message
    if score - len(k) * np.log(data.size) > 4 * data.size:
        message = "Poor fit across candidates.\n" + message
    return t, dict(zip(names, z.T)), message


def side(v):
    d = {}
    v = v.strip()
    split = r"\s+\+\s+" if re.search(r"\s\+\s", v) else r"(?<=[^+\s])\+(?=[^+\s])"
    for term in re.split(split, v):
        hit = re.fullmatch(r"(?:([1-4])(?:\s+|(?=[^\W\d_])))?(.+)", term.strip())
        if not hit:
            raise ValueError("2 A + B -> C ; 0.3")
        d[hit[2]] = d.get(hit[2], 0) + int(hit[1] or 1)
    if sum(d.values()) > 4:
        raise ValueError("Order > 4")
    return d

def mass(text, start, duration):
    edges = []
    for row in text.splitlines():
        if not row.strip():
            continue
        arrow, k = row.replace("→", "->").rsplit(";", 1)
        a, b = map(side, arrow.split("->"))
        edges.append((a, b, float(k)))
    names = sorted({n for a, b, k in edges for n in a | b})
    if not 0 < len(edges) <= 30 or set(start) - set(names) or not 0 < duration <= 1e5:
        raise ValueError("Invalid network")
    L, P = [np.array([[e[h].get(n, 0) for n in names] for e in edges]) for h in (0, 1)]
    S = P - L
    k = np.array([e[2] for e in edges])
    v = np.array([start.get(n, 0) for n in names], float)
    if not np.all((k > 0) & (k <= 1e7)) or not np.all((v >= 0) & (v <= 1000)):
        raise ValueError("Rates or concentrations")

    def limit(t, x):
        return 1e5 - max(x)

    limit.terminal = True
    r = solve_ivp(
        lambda t, x: (k * np.prod(x.clip(0) ** L, axis=1)) @ S,
        [0, duration],
        v,
        t_eval=np.linspace(0, duration, 150),
        events=limit,
        method="BDF",
        atol=1e-11,
        rtol=1e-8,
    )
    if r.status or r.y.min() < -1e-7:
        raise ValueError("Unstable solution")
    return (
        r.t,
        dict(zip(names, r.y.clip(0))),
        "Final (M)\n"
        + "\n".join(f"{n} = {c:.6g}" for n, c in zip(names, r.y[:, -1]))
        + "\nStoichiometry\n"
        + str(S),
    )


def models(i, v):
    a, b, c, d = map(float, v)
    if not np.isfinite(v).all() or min(v) <= 0:
        raise ValueError("Positive values required")
    if i == 2:
        x = np.linspace(0, a, 151)
        z = np.array(
            [brentq(lambda p: p - c * (u - p) * (b - p), 0, min(u, b)) for u in x]
        )
        return (
            x,
            {"A": x - z, "B": b - z, "AB": z},
            "A + B ⇌ AB  ·  [AB] = %.6g M" % z[-1],
        )
    if i == 3:
        x = np.linspace(0, a, 151)
        return (
            x,
            {"A": d * b * x / (1 + b * x + c), "B": d * c / (1 + b * x + c)},
            "Competitive Langmuir · Kb[B] fixed",
        )
    if i == 4:
        if c > 1 or d < 1 or a > 2:
            raise ValueError("α ≤ 1, T ≥ 1 K, E ≤ 2 V")
        x = np.linspace(-a, a, 201)
        u = x * F / R / d
        if max(u) > 500:
            raise ValueError("Check T")
        return (
            x,
            {"j": b * (np.exp(c * u) - np.exp(-(1 - c) * u))},
            "Butler–Volmer · one electron",
        )
    if i == 5:
        if a > 1 or c < 50:
            raise ValueError("E ≤ 1 V, T ≥ 50 K")
        x = np.r_[np.linspace(-a, a, 301), np.linspace(a, -a, 301)[1:]]
        theta = 1 / (1 + np.exp(-F * x / R / c))
        return (
            x,
            {"i": F * d * np.gradient(theta, 2 * a / (300 * b))},
            "Reversible surface CV · ΓA in mol",
        )
    x = np.linspace(200, 850, 651)
    u = a * np.exp(-0.5 * ((x - 320) / 32) ** 2)
    w = b * np.exp(-0.5 * ((x - 465) / 55) ** 2)
    return (
        x,
        {"Abs": d * (u + w) + c, "Abs A": d * u, "Abs B": d * w},
        "Synthetic Gaussian bands · 320, 465 nm",
    )


def initial(text):
    """'name=1, other=0.5' or the older JSON form."""
    if text.strip().startswith("{"):
        return json.loads(text)
    pattern = r"\s*(.+?)\s*=\s*([-+.\deE]+)\s*(?:[,;،]|$)"
    found = re.findall(pattern, text)
    if not found or re.sub(pattern, "", text).strip():
        raise ValueError("A=1, B=0.8")
    return {n: float(v) for n, v in found}
