"""Finite-prior Bayesian comparison of closed, irreversible, first-order schemes."""

import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares

SCHEMES = ("A → B", "A → I → B", "A → B, A → C")
SPECIES = "ABIC"


def validate(t, y, a0, sigma):
    if not (
        np.isfinite(a0)
        and np.isfinite(sigma)
        and 1e-10 <= a0 <= 1e5
        and 1e-10 <= sigma <= 1e5
    ):
        raise ValueError("Check A0 and sigma (M)")
    if (
        not 3 <= len(t) <= 5000
        or not np.isfinite(t).all()
        or t[0] < 0
        or t[-1] > 1e10
        or np.any(np.diff(t) < 0)
        or len(np.unique(t)) < 3
    ):
        raise ValueError("Use 3–5000 nondecreasing nonnegative times (s), at least 3 distinct")
    if (
        not y
        or not set(y) <= set(SPECIES)
        or any(
            np.shape(v) != t.shape
            or not np.isfinite(v).all()
            or np.max(np.abs(v)) > 1e6
            for v in y.values()
        )
    ):
        raise ValueError(
            "Invalid data. Use t,A and optional B,I,C (M), with no blanks."
        )
    if t[-1] <= 1e-10:
        raise ValueError("Rescale your time axis")


def predict(m, t, a0, k, q=0.5):
    """k is total A loss rate. q is second rate or B branching fraction."""
    t = np.asarray(t, float)
    k, q = np.asarray(k)[..., None], np.asarray(q)[..., None]
    a = a0 * np.exp(-k * t)
    loss = -a0 * np.expm1(-k * t)
    i = c = np.zeros_like(a)
    if m == 1:
        d = abs(q - k)
        phi = np.divide(
            -np.expm1(-d * t),
            d,
            out=np.broadcast_to(t, np.broadcast(d, t).shape).copy(),
            where=d != 0,
        )
        i = a0 * k * np.exp(-np.minimum(k, q) * t) * phi
    elif m == 2:
        c = (1 - q) * loss
    elif m != 0:
        raise ValueError("Unknown scheme")
    return dict(A=a, B=loss - i - c, I=i, C=c)


def example(only_a=False):
    t = np.linspace(0, 12, 25)
    r = np.random.default_rng(42)
    values = predict(1, t, 1.0, 0.52, 0.23)
    return t, {
        s: values[s] + r.normal(0, 0.012, len(t)) for s in ("A" if only_a else "AB")
    }


def quantile(x, w):
    u, inv = np.unique(x, return_inverse=True)
    mass = np.bincount(inv, w)
    return np.interp([0.025, 0.5, 0.975], np.cumsum(mass) - mass / 2, u)


def analyze(t, y, a0=1.0, sigma=0.015, costs=(1, 1, 2, 2), grid=61):
    t = np.asarray(t, float)
    y = {s: np.asarray(v, float) for s, v in y.items()}
    validate(t, y, a0, sigma)
    costs = np.asarray(costs, float)
    if (
        costs.shape != (4,)
        or not np.all(np.isfinite(costs) & (costs >= 0))
        or not costs.any()
    ):
        raise ValueError("Cost > 0 for at least one species")
    if not 11 <= grid <= 161:
        raise ValueError("grid must be between 11 and 161")
    rates = np.geomspace(0.05 / t[-1], 50 / t[-1], grid)
    times = np.linspace(t[-1] / 60, t[-1], 60)
    fits = []
    for m in range(3):
        ks, qs = (
            (rates, np.zeros(grid))
            if m == 0
            else (
                np.repeat(rates, grid),
                np.tile(rates if m == 1 else np.linspace(0.01, 0.99, grid), grid),
            )
        )
        def loglike(ks, qs):
            out = np.zeros(len(ks))
            for start in range(0, len(ks), 128):
                sl = slice(start, start + 128)
                pred = predict(m, t, a0, ks[sl], qs[sl])
                out[sl] = -0.5 * sum(
                    np.sum(((pred[s] - v) / sigma) ** 2, axis=-1) for s, v in y.items()
                )
            return out

        # u = prior-uniform coordinates: log rates, linear branching fraction
        logged = [True, m == 1][: 2 if m else 1]
        lim = np.array(
            [np.log(rates[[0, -1]]) if g else [0.01, 0.99] for g in logged]
        )

        def natural(u):
            return [np.exp(v) if g else v for v, g in zip(u, logged)]

        def error(p):
            curves = predict(m, t, a0, *p)
            return np.concatenate([(curves[s] - v) / sigma for s, v in y.items()])

        coarse = loglike(ks, qs)
        U = np.array(
            [np.log(v) if g else v for v, g in zip([ks, qs], logged)]
        )
        # several starts so a second mode is not missed
        starts = [U[:, j] for j in np.argsort(coarse)[::-1][:: max(1, len(ks) // 50)][:4]]
        sols = [
            least_squares(lambda u: error(natural(u)), u0, bounds=lim.T)
            for u0 in starts
        ]
        fit = min(sols, key=lambda f: f.cost)
        params = np.array(natural(fit.x))
        # zoom the grid onto the posterior mass so intervals do not collapse
        pts = [U[:, coarse > coarse.max() - 25].T]
        for f in sols:
            if f.cost < fit.cost + 25:
                sd = np.sqrt(np.clip(np.diag(np.linalg.pinv(f.jac.T @ f.jac)), 0, None))
                pts.append(np.array([f.x - 8 * sd, f.x + 8 * sd]))
        pts = np.vstack(pts)
        pad = (lim[:, 1] - lim[:, 0]) / (grid - 1)
        lo, hi = pts.min(0), pts.max(0)
        narrow = hi - lo < 1e-9
        lo[narrow] -= pad[narrow]
        hi[narrow] += pad[narrow]
        for _ in range(3):
            lo, hi = np.maximum(lo, lim[:, 0]), np.minimum(hi, lim[:, 1])
            step = (hi - lo) / grid
            axes = [l + d * (np.arange(grid) + 0.5) for l, d in zip(lo, step)]
            mesh = [g.ravel() for g in np.meshgrid(*axes, indexing="ij")]
            vals = natural(mesh)
            ks, qs = vals[0], vals[1] if m else np.zeros(grid)
            ll = loglike(ks, qs)
            keep = np.array(mesh)[:, ll > ll.max() - 25]
            new_lo, new_hi = keep.min(1) - step, keep.max(1) + step
            if np.all(new_hi - new_lo > 0.5 * (hi - lo)):
                break
            lo, hi = new_lo, new_hi
        z = logsumexp(ll)
        w = np.exp(ll - z)
        w /= w.sum()
        volume = np.prod(step * grid / (lim[:, 1] - lim[:, 0]))
        mean, var = [], []
        for s, v in predict(m, times, a0, ks, qs).items():
            avg = w @ v
            mean.append(avg)
            var.append(w @ ((v - avg) ** 2))
        intervals = [quantile(ks, w)] + ([quantile(qs, w)] if m else [])
        fits.append(
            dict(
                model=m,
                logz=z - np.log(len(ll)) + np.log(volume),
                params=params,
                intervals=intervals,
                mean=np.array(mean),
                var=np.array(var),
                residuals=error(params).reshape(len(y), -1),
                rmse=np.sqrt(np.mean(error(params) ** 2)) * sigma,
            )
        )
    z = np.array([f["logz"] for f in fits])
    weights = np.exp(z - logsumexp(z))
    weights /= weights.sum()
    for f, p in zip(fits, weights):
        f["weight"] = p
    avg = sum(f["mean"] * f["weight"] for f in fits)
    between = sum((f["mean"] - avg) ** 2 * f["weight"] for f in fits)
    within = sum(f["var"] * f["weight"] for f in fits)
    score = (
        between
        / (within + sigma**2)
        / np.where(costs[:, None] > 0, costs[:, None], np.inf)
    )
    if len(y) == 1 and "A" in y:
        score[0] = 0
    if set(y) == {"A"}:
        # All three models share an exactly identical marginal distribution of A.
        weights[:] = 1 / 3
        for f in fits:
            f["weight"] = 1 / 3
    best = fits[np.argmax(weights)]
    flags = []
    if max(weights) < 0.8:
        flags.append("ambiguous")
    if set(y) == {"A"}:
        flags.append("A-only")
    if max(abs(best["residuals"]).flat) > 3:
        flags.append("outlier")
    if any((v < -3 * sigma).any() for v in y.values()):
        flags.append("negative")
    if (sum(y.values()) > a0 + 3 * np.sqrt(len(y)) * sigma).any():
        flags.append("balance")
    if len(y) == 4 and (sum(y.values()) < a0 - 6 * sigma).any():
        flags.append("balance-low")
    checked = best["params"][: 2 if best["model"] == 1 else 1]
    if any(np.isclose(k / rates[j], 1, rtol=1e-3) for k in checked for j in (0, -1)):
        flags.append("boundary")
    if best["model"] == 0:
        flags.append("fast-step")
    if "outlier" in flags:
        from .fitting import better_outside

        try:
            other = better_outside(t, y, a0)
        except ValueError:
            other = None
        if other and "<->" in other:
            flags.append("reversible")
    if any(lo == hi for lo, _, hi in best["intervals"]):
        flags.append("grid")
    i, j = np.unravel_index(score.argmax(), score.shape)
    design = (SPECIES[i], times[j], score[i, j]) if score.max() > 1e-8 else None
    return dict(
        fits=fits,
        best=best,
        flags=flags,
        design=design,
        score=score,
        times=times,
        fingerprint=[best["params"][0], np.log(2) / best["params"][0], *weights],
    )


def summary(r):
    lines = ["Scheme | P(model | data) | RMSE (M) | ML parameters"]
    for f in r["fits"]:
        m = f["model"]
        estimate = f["params"][:1] if "A-only" in r["flags"] else f["params"]
        lines.append(f"{SCHEMES[m]}   {f['weight']:.4f}   {f['rmse']:.5g}   {estimate}")
        for key, (a, b, c) in zip(
            ["k_loss (1/s)", "k2 (1/s)" if m == 1 else "B fraction"], f["intervals"]
        ):
            lines.append(
                f"   {key} median {b:.5g}   95% grid interval [{a:.5g}, {c:.5g}]"
            )
    lines += [
        "Flags: " + (", ".join(r["flags"]) or "none"),
        "Fingerprint [k_loss, half-life (s), P1, P2, P3] = "
        + str(np.round(r["fingerprint"], 6)),
    ]
    if r["design"]:
        lines.append("Next: %s at %.4g s | separation/cost %.4g" % r["design"])
    else:
        lines.append("No useful separation within the given time window and costs.")
    return "\n".join(lines)
