"""Mass-action fitting: custom reactions, global multi-experiment, Arrhenius, absorbance."""
import re
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .studio import side, initial
from .i18n import t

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


def parse(text):
    """Edges and rate laws. Law: None (mass action), ("mm", S) or ("order", {name: n})."""
    edges, laws = [], []
    for row in text.replace("→", "->").replace("⇌", "<->").splitlines():
        row, _, law = row.partition(";")
        if not row.strip():
            continue
        two = "<->" in row
        a, b = map(side, row.split("<->" if two else "->"))
        words = law.replace(",", " ").split()
        rule = None
        if words[:1] == ["mm"]:
            rule = ("mm", law.strip()[2:].strip())
        elif words[:1] == ["order"]:
            pairs = law.strip()[5:].split(",")
            rule = ("order", {n.strip(): float(v) for n, v in (p.split("=") for p in pairs)})
        if rule and two:
            raise ValueError("mm/order: write each direction as its own -> line")
        if rule:
            used = [rule[1]] if rule[0] == "mm" else list(rule[1])
            if set(used) - set(a):
                raise ValueError("mm/order species must be a reactant")
        edges.append((a, b))
        laws.append(rule)
        if two:
            edges.append((b, a))
            laws.append(None)
    if not 0 < len(edges) <= 20:
        raise ValueError("1 to 20 rate constants")
    return edges, laws


def reactions(text):
    return parse(text)[0]


def read_workbook(path):
    """Sheet 'reactions' + one sheet per experiment -> the two text boxes."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    rx, blocks = [], []
    for sheet in book:
        rows = [list(r) for r in sheet.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c not in (None, "") for c in r)]
        title = sheet.title.strip().lower()
        if title == "help" or not rows:
            continue
        if title == "reactions":
            rx = [str(r[0]) for r in rows if r[0]]
            continue
        head = next((i for i, r in enumerate(rows) if str(r[0]).strip() == "t"), None)
        if head is None:
            raise ValueError(f"{sheet.title}: no row starting with t")
        start, extra, temp = [], [], ""
        for r in rows[:head]:
            key, values = str(r[0]).strip(), [c for c in r[1:] if c not in (None, "")]
            if not values:
                continue
            if key == "T":
                temp = f" | T={values[0]}"
            elif key == "l":
                extra.append(f"l={values[0]}")
            elif key.startswith("ε"):
                extra.append(f"{key} = " + " ".join(map(str, values)))
            else:
                start.append(f"{key}={values[0]}")
        names = [str(c).strip() for c in rows[head] if c not in (None, "")]
        width = len(names)
        table = [(r + [None] * width)[:width] for r in rows[head + 1 :]]
        first = ", ".join(start) + temp
        full = all(c not in (None, "") for r in table for c in r)
        if full or extra:
            groups = [(names[1:], [r for r in table if None not in r])]
        else:  # missing cells: one block per measured column
            groups = [
                ([n], [[r[0], r[j]] for r in table if r[j] not in (None, "")])
                for j, n in enumerate(names[1:], 1)
            ]
        for cols, data in groups:
            lines = [first, *extra, "t\t" + "\t".join(cols)]
            lines += ["\t".join(map(str, r)) for r in data]
            blocks.append("\n".join(lines))
    if not rx or not blocks:
        raise ValueError("Need a 'reactions' sheet and at least one experiment sheet")
    return "\n".join(rx), "\n\n".join(blocks)


def write_template(path):
    from openpyxl import Workbook

    book = Workbook()
    ws = book.active
    ws.title = "reactions"
    ws.append(["A + B -> C"])
    t = np.arange(0, 11.0)
    for name, T, k in (("exp1", 298, 0.5), ("exp2", 318, 1.2)):
        ws = book.create_sheet(name)
        for row in (["A", 1], ["B", 2], ["T", T], ["t", "A", "C"]):
            ws.append(row)
        c = 2 * (1 - np.exp(-k * t)) / (2 - np.exp(-k * t))
        for x, y in zip(t, c):
            ws.append([float(x), round(float(1 - y), 5), round(float(y), 5)])
    ws = book.create_sheet("help")
    for line in (
        "reactions: one per row.  A -> B + C  |  A + B <-> C  |  2 A -> B",
        "A -> B ; order A=0.5   (zero or fractional order)",
        "S + E -> P + E ; mm S   (Michaelis-Menten: k = Vmax, plus Km)",
        "Experiment sheet: initial concentrations, T (K), then a row starting with t. Empty cells are allowed.",
        "Absorbance columns: add rows 'ε A' (values per wavelength) and 'l' (cm).",
    ):
        ws.append([line])
    book.save(path)


def cells(line):
    """Tab-separated when tabs are present, so molecule names may contain spaces."""
    return [c.strip() for c in line.split("\t")] if "\t" in line else line.split()


def datasets(text):
    """Blocks separated by blank lines: 'A=1 | T=298', optional 'ε A = 1200', table."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = [r.strip() for r in block.splitlines() if r.strip() and r[0] != "#"]
        if not rows:
            continue
        head, _, temp = rows.pop(0).partition("|")
        eps, path = {}, 1.0
        while rows and cells(rows[0])[0] != "t":
            line = rows.pop(0)
            if line.startswith("l="):
                path = float(line[2:])
            else:
                name, values = line.lstrip("ε ").split("=")
                eps[name.strip()] = np.array(values.split(), float)
        if len(rows) < 3:
            raise ValueError("Each experiment needs a t header and 2+ rows")
        names = cells(rows[0])[1:]
        v = np.array([cells(r) for r in rows[1:]], float)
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
    (edges, laws), sets = parse(text), datasets(data)
    species = sorted({n for e in edges for s in e for n in s})
    for start, _, _, y in sets:
        if set(start) - set(species) or set(y) - set(species):
            raise ValueError("Species missing from reactions: " + ", ".join(species))
    L, P = [np.array([[e[h].get(n, 0) for n in species] for e in edges]) for h in (0, 1)]
    orders = L.astype(float)
    mm = []
    for i, law in enumerate(laws):
        if law and law[0] == "order":
            for n, v in law[1].items():
                orders[i, species.index(n)] = v
        elif law:
            orders[i] = 0
            mm.append((i, species.index(law[1])))
    temps = np.array([s[1] for s in sets])
    thermal = np.ptp(temps) > 1
    Tref = 1 / np.mean(1 / temps)
    m = len(edges)
    tmax = max(s[2].max() for s in sets)

    def simulate(p, start, T, t):
        k = 10 ** p[:m]
        Km = 10 ** p[m : m + len(mm)]
        if thermal:
            k = k * np.exp(-p[m + len(mm) :] * 1000 / R * (1 / T - 1 / Tref))

        def rate(_, x):
            x = x.clip(0)
            # a step stops when a reactant runs out, even at zero order
            v = k * np.prod(x**orders * np.where(L > 0, x / (x + 1e-9), 1), axis=1)
            for (i, j), K in zip(mm, Km):
                v[i] *= x[j] / (K + x[j])
            return v @ (P - L)

        grid, inverse = np.unique(t, return_inverse=True)
        sol = solve_ivp(
            rate,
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
        p0 = np.r_[np.full(m, shift - np.log10(tmax)), np.zeros(len(mm)), np.full(m * thermal, 50.0)]
        p0[1:m:2] -= 0.3
        lo = np.r_[np.full(m, -12.0), np.full(len(mm), -9.0), np.zeros(m * thermal)]
        hi = np.r_[np.full(m, 7.0), np.full(len(mm), 4.0), np.full(m * thermal, 400.0)]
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
        half = min(1.96 * se[i], 100)
        lines.append(f"{name}:  k = {k:.5g}  [95%: {k * 10**-half:.4g}, {k * 10**half:.4g}]")
        if thermal:
            e = m + len(mm) + i
            lines.append(f"    Ea = {best.x[e]:.4g} ± {1.96 * se[e]:.3g} kJ/mol (k at {Tref:.1f} K)")
    for j, (i, sj) in enumerate(mm):
        lines.append(f"    Km ({species[sj]}) = {10 ** best.x[m + j]:.5g}   (k above is Vmax)")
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


def simulate(rx, ks, kms, start, duration):
    """Any reaction set. ks: one per -> line (two per <->). kms: one per mm step."""
    edges, laws = parse(rx)
    species = sorted({n for e in edges for s in e for n in s})
    if len(ks) != len(edges) or set(start) - set(species) or not 0 < duration <= 1e7:
        raise ValueError("Check rate constants, species names and time")
    L, P = [np.array([[e[h].get(n, 0) for n in species] for e in edges]) for h in (0, 1)]
    orders, mm, k, kms = L.astype(float), [], np.array(ks, float), iter(kms)
    for i, law in enumerate(laws):
        if law and law[0] == "order":
            for n, v in law[1].items():
                orders[i, species.index(n)] = v
        elif law:
            orders[i] = 0
            mm.append((i, species.index(law[1]), float(next(kms))))

    def rate(_, x):
        x = x.clip(0)
        v = k * np.prod(x**orders * np.where(L > 0, x / (x + 1e-9), 1), axis=1)
        for i, j, K in mm:
            v[i] *= x[j] / (K + x[j])
        return v @ (P - L)

    t = np.linspace(0, duration, 200)
    r = solve_ivp(rate, [0, duration], [start.get(n, 0) for n in species], t_eval=t,
                  method="LSODA", rtol=1e-8, atol=1e-11)
    if not r.success or not np.isfinite(r.y).all():
        raise ValueError("The solution diverged")
    return t, dict(zip(species, r.y.clip(0)))


def variants(rx):
    """The given mechanism plus its all-irreversible and all-reversible forms."""
    one = rx.replace("⇌", "<->")
    out = {"mechanism": one, "irreversible": one.replace("<->", "->")}
    if ";" not in one:
        out["reversible"] = out["irreversible"].replace("->", "<->")
    return {k: v for i, (k, v) in enumerate(out.items()) if v not in list(out.values())[:i]}


def compare(data, mechanisms=()):
    measured = {n for s in datasets(data) for n in [*s[0], *s[3]]}
    found = []
    pool = dict(CANDIDATES) if measured <= {"A", "B", "I", "C"} else {}
    for i, rx in enumerate(mechanisms, 1):
        for kind, text in variants(rx).items():
            pool[f"M{i} {kind}: " + text.replace("\n",  t(" ، ", "; "))] = text
    skipped = []
    for title, text in pool.items():
        if measured <= {n for e in reactions(text) for s in e for n in s}:
            try:
                found.append((title, fit(text, data)))
            except ValueError as e:
                skipped.append(f"{title}: {e}")
    if not found:
        raise ValueError("\n".join(skipped) or "No candidate contains all measured species: add your mechanisms")
    found.sort(key=lambda f: f[1]["bic"])
    best = found[0][1]
    table = "\n".join(f"{t:16} ΔBIC = {r['bic'] - best['bic']:.1f}" for t, r in found)
    note = ""
    if len(found) > 1 and found[1][1]["bic"] - best["bic"] < 6:
        note = "\n" + t(
            f"قطعی نیست: {found[1][0]} تقریباً همان‌قدر خوب برازش می‌شود. زمان‌های ابتدایی‌تر یا حدواسط را اندازه بگیر. "
            "اگر رقیب فقط یک واکنش برگشت اضافه دارد، داده برگشت خیلی کند را رد نمی‌کند.",
            f"NOT DECISIVE: {found[1][0]} fits almost as well. Sample earlier or measure an intermediate. "
            "A rival with only an extra reverse step means a very slow reverse cannot be excluded.",
        )
    if skipped:
        table += "\nSkipped:\n" + "\n".join(skipped)
    text = table + f"\n\nBest: {found[0][0]}{note}\n" + best["text"]
    w = np.exp(-0.5 * np.array([r["bic"] - best["bic"] for _, r in found]))
    return dict(best, text=text, winner=found[0][0], weights=(w / w.sum()).tolist(),
                ranking=[(t, r["bic"]) for t, r in found])


def better_outside(t, y, a0):
    """Name of a mechanism outside the three main ones that fits clearly better, else None."""
    rows = "\n".join(" ".join(map(str, r)) for r in zip(t, *y.values()))
    ranking = compare(f"A={a0}\nt {' '.join(y)}\n{rows}")["ranking"]
    main = {"A -> B", "A -> I -> B", "A -> B, A -> C"}
    inside = min((b for name, b in ranking if name in main), default=None)
    name, bic = ranking[0]
    return name if name not in main and inside is not None and inside - bic > 10 else None
