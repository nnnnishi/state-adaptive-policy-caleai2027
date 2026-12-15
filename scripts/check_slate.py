# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///
"""Slate-size check of the separable ranking rule (K > 1).

    uv run scripts/check_slate.py      # writes results/slate_check.json (~30 s)

Under the single-choice model of the paper, P_any(J') = sum_j P_user(j) and
ranking by delta_j = a_j (P_comp_j + B) is exact for every K. If actions on
different jobs were instead independent, P_any = 1 - prod_j (1 - a_j), and the
separable rule is a first-order approximation. For one period we compare the
selection-dependent part of the Bellman bracket,

    sum_{j in J'} a_j P_comp_j + B (1 - prod_{j in J'} (1 - a_j)),

of the top-K slate by delta_j with that of the best slate (exhaustive search
for 20 candidates, swap local search started from the top-K slate for 50).
B = (1 - P_churn) dV is drawn from the value table of Experiment II
(kappa = 0.3, full horizon) over F, R <= 50, and a_j = m(F, R) P_user(j).
"""

from __future__ import annotations

import itertools
import json

import numpy as np

import sim

N_DRAWS = 300
SEED = 0
CASES = [(20, 2), (20, 3), (20, 5), (50, 5), (50, 10), (50, 20)]
SCALES = [1.0, 0.1]   # P_user ~ U(0, 0.3 * scale)


def bracket(a, p, B, S):
    return (a[S] * p[S]).sum(-1) + B * (1 - np.prod(1 - a[S], axis=-1))


def local_search(a, p, B, S):
    S = list(S)
    cur = bracket(a, p, B, S)
    improved = True
    while improved:
        improved = False
        for i in range(len(S)):
            for j in range(len(a)):
                if j in S:
                    continue
                T = S.copy()
                T[i] = j
                v = bracket(a, p, B, T)
                if v > cur + 1e-15:
                    S, cur, improved = T, v, True
    return cur


def main() -> None:
    kappa = 0.3
    c = sim.churn_grid(kappa)
    V = sim.value_tables(True, kappa)[sim.HORIZON].astype(float)
    F, R = np.meshgrid(np.arange(51), np.arange(51), indexing="ij")
    dV = V[np.minimum(F + 1, sim.F_MAX), 0] - V[F, np.minimum(R + 1, sim.R_MAX)]
    B_all = ((1 - c[:51, :51]) * dV).ravel()
    m_all = sim.M_GRID[:51, :51].ravel()

    out = {"B_percentiles_10_50_90": np.percentile(B_all, [10, 50, 90]).tolist(),
           "cases": []}
    for scale in SCALES:
        rng = np.random.default_rng(SEED)
        for n, k in CASES:
            loss = []
            combos = np.array(list(itertools.combinations(range(n), k))) if n <= 20 else None
            for _ in range(N_DRAWS):
                s = rng.integers(len(B_all))
                B, m = B_all[s], m_all[s]
                a = rng.uniform(0, sim.P_MAX * scale, n) * m
                p = rng.uniform(0, sim.P_MAX, n) * rng.uniform(0, sim.P_MAX, n)
                top = np.argsort(-a * (p + B))[:k]
                v_top = bracket(a, p, B, top)
                if combos is not None:
                    v_opt = bracket(a, p, B, combos).max()
                else:
                    v_opt = max(local_search(a, p, B, top), v_top)
                loss.append((v_opt - v_top) / v_opt)
            loss = np.array(loss)
            row = {"scale": scale, "n_candidates": n, "K": k,
                   "search": "exhaustive" if combos is not None else "local",
                   "mean_loss": float(loss.mean()),
                   "p95_loss": float(np.percentile(loss, 95)),
                   "max_loss": float(loss.max()),
                   "share_suboptimal": float(np.mean(loss > 1e-12))}
            out["cases"].append(row)
            print(row)
    (sim.RESULTS / "slate_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
