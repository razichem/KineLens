"""Mass-action fitting: custom reactions, global multi-experiment, Arrhenius, absorbance."""
import re
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .studio import side, initial

R = 8.314462618
CANDIDATES = {
    "A -> B": "A -> B",
    "A <-> B": "A <-> B",
    "2A -> B": "2 A -> B",
    "2A <-> B": "2 A <-> B",
    "A -> I -> B": "A -> I\nI -> B",
    "A <-> I -> B": "A <-> I\nI -> B",
    "A -> B, A -> C": "A -> B\nA -> C",
}


def reactions(text):
    edges = []
    for row in text.replace("→", "->").replace("⇌", "<->").splitlines():
        row = row.split(";")[0].strip()
        if not row:
            continue
        two = "<->" in row
        a, b = map(side, row.split("<->" if two else "->"))
        edges.append((a, b))
        if two:
            edges.append((b, a))
    if not 0 < len(edges) <= 8:
        raise ValueError("1 to 8 rate constants")
    return edges


def datasets(text):
    """Blocks separated by blank lines: 'A=1 | T=298', optional 'ε A = 1200', table."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = [r.strip() for r in block.splitlines() if r.strip() and r[0] != "#"]
        if not rows:
            continue
        head, _, temp = rows.pop(0).partition("|")
        eps, path = {}, 1.0
        while rows and rows[0].split()[0] != "t":
            line = rows.pop(0)
            if line.startswith("l="):
                path = float(line[2:])
            else:
                name, values = line.lstrip("ε ").split("=")
                eps[name.strip()] = np.array(values.split(), float)
        if len(rows) < 3:
            raise ValueError("Each experiment needs a t header and 2+ rows")
        names = rows[0].split()[1:]
        v = np.array([r.split() for r in rows[1:]], float)
        t, y = v[:, 0], v[:, 1:]
        if y.shape[1] != len(names) or np.any(t < 0) or not np.isfinite(v).all():
            raise ValueError("Bad data table")
        if eps:  # Beer-Lambert: absorbance = c @ eps * path
            if all(n in eps and len(eps[n]) == 1 for n in names):
                y = y / (np.array([eps[n][0] for n in names]) * path)
            else:
                E = np.array(list(eps.values())) * path
                if E.shape[1] != len(names) or np.linalg.matrix_rank(E) < len(eps):
                    raise ValueError("ε matrix cannot separate the species")
                y = np.linalg.lstsq(E.T, y.T, rcond=None)[0].T
                names = list(eps)
        T = float(temp.split("=")[1]) if temp.strip() else 298.15
        out.append((initial(head), T, t, dict(zip(names, y.T))))
    if not out:
        raise ValueError("No data")
    return out


def fit(text, data):
    edges, sets = reactions(text), datasets(data)
    species = sorted({n for e in edges for s in e for n in s})
    for start, _, _, y in sets:
        if set(start) - set(species) or set(y) - set(species):
            raise ValueError("Species missing from reactions: " + ", ".join(species))
    L, P = [np.array([[e[h].get(n, 0) for n in species] for e in edges]) for h in (0, 1)]
    temps = np.array([s[1] for s in sets])
    thermal = np.ptp(temps) > 1
    Tref = 1 / np.mean(1 / temps)
    m = len(edges)
    tmax = max(s[2].max() for s in sets)

    def simulate(p, start, T, t):
        k = 10 ** p[:m]
        if thermal:
            k = k * np.exp(-p[m:] * 1000 / R * (1 / T - 1 / Tref))
        grid, inverse = np.unique(t, return_inverse=True)
        sol = solve_ivp(
            lambda _, x: (k * np.prod(x.clip(0) ** L, axis=1)) @ (P - L),
            [0, grid[-1]],
            [start.get(n, 0) for n in species],
            t_eval=grid,
            method="LSODA",
            rtol=1e-8,
            atol=1e-11,
        )
        return sol.y[:, inverse] if sol.success else np.full((len(species), len(t)), 1e6)

    def residual(p):
        res = []
        for start, T, t, y in sets:
            x = simulate(p, start, T, t)
            res += [x[species.index(n)] - v for n, v in y.items()]
        return np.concatenate(res)

    best = None
    for shift in (0.3, -0.7, 1.0):
        p0 = np.r_[np.full(m, shift - np.log10(tmax)), np.full(m * thermal, 50.0)]
        p0[1:m:2] -= 0.3
        lo = np.r_[np.full(m, -12.0), np.zeros(m * thermal)]
        hi = np.r_[np.full(m, 7.0), np.full(m * thermal, 400.0)]
        sol = least_squares(residual, np.clip(p0, lo, hi), bounds=(lo, hi), max_nfev=200)
        if best is None or sol.cost < best.cost:
            best = sol
    n, q = len(best.fun), len(best.x)
    if n <= q:
        raise ValueError("Not enough data points")
    sse = float(2 * best.cost)
    J = best.jac
    sv = np.linalg.svd(J, compute_uv=False)
    identifiable = sv[-1] > 1e-6 * sv[0]
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T @ J)) * sse / (n - q), 0, None))
    lines = [] if best.success else ["WARNING: optimiser did not converge"]
    if not identifiable:
        lines.append("WARNING: constants are not all identifiable from these data")
    for i, (a, b) in enumerate(edges):
        k = 10 ** best.x[i]
        name = " + ".join(a) + " -> " + " + ".join(b)
        half = 1.96 * se[i]
        lines.append(f"{name}:  k = {k:.5g}  [95%: {k * 10**-half:.4g}, {k * 10**half:.4g}]")
        if thermal:
            lines.append(f"    Ea = {best.x[m+i]:.4g} ± {1.96 * se[m+i]:.3g} kJ/mol (k at {Tref:.1f} K)")
    ll = n * np.log(max(sse, 1e-300) / n)
    lines.append(f"RMSE = {np.sqrt(sse / n):.4g}   SSE = {sse:.6g}   BIC = {ll + q * np.log(n):.2f}")
    curves = []
    for start, T, t, y in sets:
        x = np.linspace(0, t.max(), 200)
        curves.append((x, dict(zip(species, simulate(best.x, start, T, x))), t, y))
    return dict(
        text="\n".join(lines), k=10 ** best.x[:m], x=best.x, sse=sse,
        bic=ll + q * np.log(n), curves=curves,
    )


def compare(data):
    measured = {n for s in datasets(data) for n in [*s[0], *s[3]]}
    found = []
    for title, text in CANDIDATES.items():
        if measured <= {n for e in reactions(text) for s in e for n in s}:
            found.append((title, fit(text, data)))
    if not found:
        raise ValueError("Use species names A, B, I, C")
    found.sort(key=lambda f: f[1]["bic"])
    best = found[0][1]
    table = "\n".join(f"{t:16} ΔBIC = {r['bic'] - best['bic']:.1f}" for t, r in found)
    return dict(best, text=table + f"\n\nBest: {found[0][0]}\n" + best["text"])
