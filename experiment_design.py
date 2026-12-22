"""One follow-up measurement in independent simulated replicate runs.
Compare our heuristic to cheap fixed and uniform random draws under equal cost.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.special import logsumexp
from kinelens.inference import predict, analyze


def follow_up(t, A, sigma, s, time, value, grid):
    # Refit evidence with one extra likelihood term, keeping the prior fixed.
    rates = np.geomspace(0.05 / t[-1], 50 / t[-1], grid)
    ll = -0.5 * np.sum(((predict(0, t, 1, rates)["A"] - A) / sigma) ** 2, axis=1)
    Z = []
    for m in range(3):
        q = rates if m == 1 else np.linspace(0.01, 0.99, grid)
        est = predict(m, [time], 1, rates[:, None], q[None, :])[s][..., 0]
        logjoint = ll[:, None] - 0.5 * ((est - value) / sigma) ** 2
        Z.append(logsumexp(logjoint) - np.log(logjoint.size))
    return np.exp(Z - logsumexp(Z))


def run(n=30, grid=61):
    rng = np.random.default_rng(116)
    t = np.linspace(0, 12, 16)
    sigma = 0.04
    histories = {key: [] for key in ("score", "B at 6 s", "I at 1 s", "random B/I/C")}
    chosen = {s: 0 for s in "BIC"}
    for m in range(3):
        for _ in range(n):
            k = rng.uniform(0.25, 0.95)
            q = rng.uniform(0.15, 0.85)
            A = predict(m, t, 1, k, q)["A"] + rng.normal(0, sigma, len(t))
            result = analyze(t, dict(A=A), sigma=sigma, costs=(0, 1, 1, 1), grid=grid)
            s, time, _ = result["design"]
            chosen[s] += 1
            epsilon = rng.normal(0, sigma)
            plans = [
                (s, time),
                ("B", 6.0),
                ("I", 1.0),
                (rng.choice(list("BIC")), rng.choice(result["times"])),
            ]
            for (method, history), (species, ts) in zip(histories.items(), plans):
                obs = predict(m, [ts], 1, k, q)[species][0] + epsilon
                posterior = follow_up(t, A, sigma, species, ts, obs, grid)
                history.append((posterior[m], np.sum((posterior - np.eye(3)[m]) ** 2)))
    print(
        "Seed 116; N =",
        3 * n,
        "grid =",
        grid,
        "sigma =",
        sigma,
        "M; one equal-cost follow-up, prior fixed.",
    )
    print("Score choices:", chosen)
    for method, history in histories.items():
        prob, brier = np.mean(history, axis=0)
        print(
            f"{method}: mean mass on generating scheme {prob:.4f}, multiclass Brier {brier:.4f} (lower is better)"
        )


if __name__ == "__main__":
    run()
