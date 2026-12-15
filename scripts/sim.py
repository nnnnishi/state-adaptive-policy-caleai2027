# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///
"""Reproducible simulations for the paper (no proprietary data).

    uv run scripts/sim.py                 # everything (about 2-3 minutes)
    uv run scripts/sim.py --only exp2     # one part: exp1 | exp2 | exp3 | logs

Outputs (all under results/):
    exp1.json      Experiment I  : surrogate objective vs. greedy
    exp2.json      Experiment II : state-adaptive policy vs. surrogate vs. greedy
    exp3.json      robustness    : misspecified model (static) and estimated model
    tables.npz     environment grids and value tables used by the figures
    logs_demo.npz  synthetic-log demo of the shape-constrained estimator

The environment (candidate distribution, state multiplier, seeds) is shared by
both experiments. The two experiments differ only in how a search ends:

    Experiment I  ("match ends the search"): a matched jobseeker leaves; no churn.
    Experiment II ("churn ends the search"): churn is the only absorbing event;
                  a match is credited at the time of the action.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
N_USERS = 1000      # jobseekers per trial
N_ITEMS = 10        # candidate jobs per jobseeker per period
HORIZON = 50        # periods
N_TRIALS = 100      # independent trials
SEED = 42
F_MAX = 100         # cap of cumulative actions (Frequency)
R_MAX = 100         # cap of periods since the last action (Recency)
P_MAX = 0.3         # P_user ~ U(0, P_MAX), P_comp ~ U(0, P_MAX) * U(0, P_MAX)

GAMMAS_EXP1 = [0.01, 0.1, 1.0]
GAMMAS_EXP2 = [0.01, 0.1, 1.0, 10.0]
CHURN_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

VI_NUM_SETS = 200   # candidate sets used for the expectation in value iteration
VI_SEED = 12345


def multiplier_grid() -> np.ndarray:
    """Engagement multiplier m(F, R) = (1 + log(1+F)/log(101)) * 0.05^(R/100).

    m(0, 0) = 1; it grows logarithmically with the number of past actions and
    decays exponentially with the time since the last action.
    """
    decay = 0.05 ** (1 / R_MAX)
    m = np.empty((F_MAX + 1, R_MAX + 1))
    for f in range(F_MAX + 1):
        base = 1.0 if f == 0 else 1.0 + np.log1p(f) / np.log1p(F_MAX)
        for r in range(R_MAX + 1):
            m[f, r] = base * (decay ** r)
    return m


M_GRID = multiplier_grid()
# Oracle future-effect table of the surrogate: Delta(F, R) = m(F+1, 0) - m(F, R)
DELTA_GRID = M_GRID[np.minimum(np.arange(F_MAX + 1) + 1, F_MAX), 0][:, None] - M_GRID


def churn_grid(kappa: float) -> np.ndarray:
    """Per-period churn probability P_churn(F, R) = kappa * (1 - m(F, R) / 2)."""
    return np.clip(kappa * (1.0 - M_GRID / 2.0), 0.0, 1.0)


def trial_data(trial: int):
    """Initial states and candidate probabilities of one trial.

    Returns F0, R0 with shape (N_USERS,) and P_user, P_comp with shape
    (N_USERS, HORIZON, N_ITEMS).
    """
    rs = np.random.RandomState(SEED + trial)
    f0 = rs.randint(0, 51, size=N_USERS)
    r0 = rs.randint(0, 51, size=N_USERS)
    rs = np.random.RandomState(SEED + trial)
    d = rs.uniform(0, P_MAX, size=(N_USERS, HORIZON, N_ITEMS, 3))
    return f0, r0, d[..., 0], d[..., 1] * d[..., 2]


# ----------------------------------------------------------------------------
# Experiment I: surrogate objective vs. greedy (a match ends the search)
# ----------------------------------------------------------------------------
def run_exp1_trial(args):
    """One trial of Experiment I. gamma = 0 is the greedy baseline."""
    trial, gamma, dynamic = args
    f0, r0, p_user, p_comp = trial_data(trial)
    rnd = random.Random(SEED + trial)
    draw = rnd.random

    F = f0.copy()
    R = r0.copy()
    searching = np.ones(N_USERS, dtype=bool)
    rows = np.arange(N_USERS)
    n_action = n_match = 0

    for t in range(HORIZON):
        f = np.minimum(F, F_MAX)
        r = np.minimum(R, R_MAX)
        m = M_GRID[f, r]
        pu, pc = p_user[:, t], p_comp[:, t]
        if gamma == 0:
            score = pu * pc
        else:
            score = pu * pc + gamma * pu * DELTA_GRID[f, r][:, None]
        j = np.argmax(score, axis=1)
        p_act = pu[rows, j] * m if dynamic else pu[rows, j]
        p_acc = pc[rows, j]

        # Sequential draws (one stream per trial, jobseekers visited in order).
        for u in np.flatnonzero(searching):
            if draw() < p_act[u]:
                n_action += 1
                F[u] += 1
                R[u] = 0
                if draw() < p_acc[u]:
                    n_match += 1
                    searching[u] = False
            else:
                R[u] += 1

    return {"user_action": n_action, "match": n_match}


def run_exp1(pool) -> dict:
    out = {"protocol": "match ends the search", "gammas": GAMMAS_EXP1, "envs": {}}
    for env, dynamic in [("static", False), ("dynamic", True)]:
        out["envs"][env] = {}
        for gamma in [0.0] + GAMMAS_EXP1:
            jobs = [(trial, gamma, dynamic) for trial in range(N_TRIALS)]
            trials = list(pool.map(run_exp1_trial, jobs, chunksize=4))
            key = "greedy" if gamma == 0 else f"surrogate_{gamma:g}"
            out["envs"][env][key] = {
                "user_action": [x["user_action"] for x in trials],
                "match": [x["match"] for x in trials],
            }
            a = np.mean(out["envs"][env][key]["user_action"])
            mt = np.mean(out["envs"][env][key]["match"])
            print(f"  exp1 {env:8s} {key:15s} actions={a:9.2f} matches={mt:7.2f}")
    return out


# ----------------------------------------------------------------------------
# Value iteration for the churn-absorbing MDP
# ----------------------------------------------------------------------------
def value_tables(dynamic: bool, kappa: float, horizon: int = HORIZON,
                 mult_grid: np.ndarray | None = None,
                 churn: np.ndarray | None = None) -> np.ndarray:
    """Backward induction. V[h, F, R] = expected cumulative matches with h periods left.

    V_h(F,R) = E_J max_j { a_j Pcomp_j + (1-c)[a_j V_{h-1}(F+1,0) + (1-a_j) V_{h-1}(F,R+1)] }
             = (1-c) V_{h-1}(F,R+1) + m(F,R) E_J max_j Puser_j (Pcomp_j + (1-c) dV_{h-1})
    with a_j = m(F,R) Puser_j, c = P_churn(F,R), and one job shown per period (K = 1).
    The expectation over candidate sets J uses common random numbers for all states.
    mult_grid and churn override the model (misspecified or estimated tables).
    """
    rng = np.random.default_rng(VI_SEED)
    pu = rng.uniform(0, P_MAX, size=(VI_NUM_SETS, N_ITEMS))
    pc = rng.uniform(0, P_MAX, size=(VI_NUM_SETS, N_ITEMS)) * rng.uniform(
        0, P_MAX, size=(VI_NUM_SETS, N_ITEMS)
    )
    if mult_grid is None:
        mult_grid = M_GRID if dynamic else np.ones_like(M_GRID)
    mult = mult_grid.reshape(-1)
    c = (churn_grid(kappa) if churn is None else churn).reshape(-1)

    n_f, n_r = M_GRID.shape
    f_idx, r_idx = np.meshgrid(np.arange(n_f), np.arange(n_r), indexing="ij")
    f_next = np.minimum(f_idx + 1, F_MAX)
    r_next = np.minimum(r_idx + 1, R_MAX)

    V = np.zeros((horizon + 1, n_f, n_r), dtype=np.float32)
    chunk = 20
    for h in range(1, horizon + 1):
        v_prev = V[h - 1].astype(np.float64)
        va = v_prev[f_next, 0].reshape(-1)       # V_{h-1}(F+1, 0)
        vr = v_prev[f_idx, r_next].reshape(-1)   # V_{h-1}(F, R+1)
        b = (1.0 - c) * (va - vr)                # (1 - P_churn) * dV
        g = np.zeros(n_f * n_r)
        for s in range(0, VI_NUM_SETS, chunk):
            vals = pu[None, s:s + chunk] * (pc[None, s:s + chunk] + b[:, None, None])
            g += vals.max(axis=2).sum(axis=1)
        g /= VI_NUM_SETS
        v_new = (1.0 - c) * vr + mult * g
        V[h] = np.maximum(v_new, 0.0).reshape(n_f, n_r).astype(np.float32)
    return V


# ----------------------------------------------------------------------------
# Experiment II: state-adaptive policy vs. surrogate vs. greedy (churn ends the search)
# ----------------------------------------------------------------------------
def run_exp2_trial(trial: int, method: str, gamma: float, dynamic: bool,
                   kappa: float, V: np.ndarray | None,
                   model: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """One trial of Experiment II.

    method "adaptive" uses the true model (V computed from it). With `model`
    = (value table V, churn table) the adaptive policy instead ranks by
    P_user (P_comp + (1 - c_model) dV_model), the same rule with a misspecified
    or estimated model. Method "surrogate_table" is the surrogate with the
    Delta table passed as `model` instead of the oracle DELTA_GRID.
    """
    f0, r0, p_user, p_comp = trial_data(trial)
    rng = np.random.default_rng(SEED * 1000 + trial)
    U = rng.uniform(size=(HORIZON, N_USERS, 3))  # common random numbers across policies

    F = f0.copy()
    R = r0.copy()
    active = np.ones(N_USERS, dtype=bool)
    n_action = n_match = n_churn = 0

    for t in range(HORIZON):
        if not active.any():
            break
        idx = np.flatnonzero(active)
        f = np.minimum(F[idx], F_MAX)
        r = np.minimum(R[idx], R_MAX)
        m = M_GRID[f, r]
        c = np.clip(kappa * (1.0 - m / 2.0), 0, 1) if kappa > 0 else np.zeros_like(m)
        pu, pc = p_user[idx, t], p_comp[idx, t]

        if method == "greedy":
            score = pu * pc
        elif method == "surrogate":
            score = pu * pc + gamma * pu * DELTA_GRID[f, r][:, None]
        elif method == "adaptive" and model is not None:
            v_next = model[0][HORIZON - t - 1]
            dv = (v_next[np.minimum(f + 1, F_MAX), 0]
                  - v_next[f, np.minimum(r + 1, R_MAX)])
            score = pu * (pc + ((1 - model[1][f, r]) * dv)[:, None])
        elif method == "surrogate_table":
            score = pu * pc + gamma * pu * model[f, r][:, None]
        elif method == "adaptive":
            v_next = V[HORIZON - t - 1]
            va = v_next[np.minimum(f + 1, F_MAX), 0][:, None]
            vr = v_next[f, np.minimum(r + 1, R_MAX)][:, None]
            a = np.minimum(pu * (m[:, None] if dynamic else 1.0), 1.0)
            score = a * pc + (1 - c[:, None]) * (a * va + (1 - a) * vr)
        else:
            raise ValueError(method)

        j = np.argmax(score, axis=1)
        rows = np.arange(len(idx))
        p_act = pu[rows, j] * m if dynamic else pu[rows, j]

        act = U[t, idx, 0] < p_act
        match = act & (U[t, idx, 1] < pc[rows, j])
        churned = U[t, idx, 2] < c

        n_action += int(act.sum())
        n_match += int(match.sum())
        n_churn += int(churned.sum())
        F[idx] = np.where(act, F[idx] + 1, F[idx])
        R[idx] = np.where(act, 0, R[idx] + 1)
        active[idx[churned]] = False

    return {"user_action": n_action, "match": n_match, "churned": n_churn}


def _exp2_config(args):
    env, dynamic, kappa, method, gamma = args
    V = value_tables(dynamic, kappa).astype(np.float64) if method == "adaptive" else None
    trials = [run_exp2_trial(t, method, gamma, dynamic, kappa, V) for t in range(N_TRIALS)]
    key = f"surrogate_{gamma:g}" if method == "surrogate" else method
    res = {k: [x[k] for x in trials] for k in ["user_action", "match", "churned"]}
    return env, key, res


def run_exp2(pool) -> dict:
    envs = [("static", False, 0.0)] + [(f"dynamic_{k:g}", True, k) for k in CHURN_GRID]
    jobs = []
    for env, dynamic, kappa in envs:
        jobs.append((env, dynamic, kappa, "greedy", 0.0))
        jobs.append((env, dynamic, kappa, "adaptive", 0.0))
        for gamma in GAMMAS_EXP2:
            jobs.append((env, dynamic, kappa, "surrogate", gamma))
    out = {"protocol": "churn ends the search", "gammas": GAMMAS_EXP2,
           "churn_grid": CHURN_GRID, "envs": {env: {} for env, _, _ in envs}}
    for env, key, res in pool.map(_exp2_config, jobs):
        out["envs"][env][key] = res
    for env in out["envs"]:
        g = np.array(out["envs"][env]["greedy"]["match"], float)
        for key, res in out["envs"][env].items():
            ratio = np.array(res["match"], float) / g
            print(f"  exp2 {env:13s} {key:15s} matches={np.mean(res['match']):7.2f} "
                  f"ratio={ratio.mean():.4f}")
    return out


# ----------------------------------------------------------------------------
# Synthetic-log demo of the shape-constrained estimator
# ----------------------------------------------------------------------------
LOG_USERS = 10000   # jobseekers in the synthetic log
LOG_STEPS = 50      # observed periods
LOG_WINDOW = 50     # look-ahead window that defines the future match rate
LOG_GRID = 50       # the table is estimated on F, R in 0..LOG_GRID
LOG_SEED = 2027


def greedy_moments(n: int = 4_000_000, seed: int = 7) -> tuple[float, float]:
    """a = E[P_user(j*)], b = E[P_user(j*) P_comp(j*)] for the greedy choice j*."""
    rng = np.random.default_rng(seed)
    a = b = 0.0
    step = 500_000
    for _ in range(n // step):
        pu = rng.uniform(0, P_MAX, size=(step, N_ITEMS))
        pc = rng.uniform(0, P_MAX, size=(step, N_ITEMS)) * rng.uniform(
            0, P_MAX, size=(step, N_ITEMS))
        j = np.argmax(pu * pc, axis=1)
        rows = np.arange(step)
        a += pu[rows, j].sum()
        b += (pu[rows, j] * pc[rows, j]).sum()
    return a / n, b / n


def exact_future_match(window: int, a: float, b: float) -> np.ndarray:
    """Exact P(match within `window` periods | state) under greedy, dynamic env.

    W_h(F,R) = m b + m (a - b) W_{h-1}(F+1, 0) + (1 - m a) W_{h-1}(F, R+1).
    """
    n_f, n_r = M_GRID.shape
    f_idx, r_idx = np.meshgrid(np.arange(n_f), np.arange(n_r), indexing="ij")
    f_next = np.minimum(f_idx + 1, F_MAX)
    r_next = np.minimum(r_idx + 1, R_MAX)
    W = np.zeros_like(M_GRID)
    for _ in range(window):
        W = M_GRID * b + M_GRID * (a - b) * W[f_next, 0] + (1 - M_GRID * a) * W[f_idx, r_next]
    return W


def simulate_logs(n_users: int, seed: int):
    """Greedy logs in the dynamic environment where a match ends the search.

    Returns per-cell counts and match counts on the (F, R) grid 0..LOG_GRID:
    an observation is a searching jobseeker at one period, labelled 1 if the
    jobseeker is matched within the next LOG_WINDOW periods.
    """
    rng = np.random.default_rng(seed)
    total = LOG_STEPS + LOG_WINDOW
    F = rng.integers(0, 51, size=n_users)
    R = rng.integers(0, 51, size=n_users)
    match_time = np.full(n_users, np.iinfo(np.int64).max)
    f_hist = np.empty((LOG_STEPS, n_users), dtype=np.int64)
    r_hist = np.empty((LOG_STEPS, n_users), dtype=np.int64)
    searching = np.ones(n_users, dtype=bool)
    rows = np.arange(n_users)
    for t in range(total):
        if t < LOG_STEPS:
            f_hist[t] = np.where(searching, F, -1)
            r_hist[t] = np.where(searching, R, -1)
        pu = rng.uniform(0, P_MAX, size=(n_users, N_ITEMS))
        pc = rng.uniform(0, P_MAX, size=(n_users, N_ITEMS)) * rng.uniform(
            0, P_MAX, size=(n_users, N_ITEMS))
        j = np.argmax(pu * pc, axis=1)
        m = M_GRID[np.minimum(F, F_MAX), np.minimum(R, R_MAX)]
        act = searching & (rng.uniform(size=n_users) < pu[rows, j] * m)
        match = act & (rng.uniform(size=n_users) < pc[rows, j])
        F = np.where(act, F + 1, F)
        R = np.where(act, 0, np.where(searching, R + 1, R))
        match_time[match] = t
        searching &= ~match

    n = LOG_GRID + 1
    count = np.zeros((n, n))
    hits = np.zeros((n, n))
    for t in range(LOG_STEPS):
        ok = (f_hist[t] >= 0) & (f_hist[t] <= LOG_GRID) & (r_hist[t] <= LOG_GRID)
        y = (match_time[ok] < t + LOG_WINDOW).astype(float)
        np.add.at(count, (f_hist[t][ok], r_hist[t][ok]), 1.0)
        np.add.at(hits, (f_hist[t][ok], r_hist[t][ok]), y)
    return count, hits


def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        vals.append(yi)
        wts.append(wi)
        sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tot = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tot
            wts[-2] = tot
            sizes[-2] += sizes[-1]
            vals.pop()
            wts.pop()
            sizes.pop()
    return np.repeat(vals, sizes)


def monotone_fit(x_hat: np.ndarray, w: np.ndarray, max_iter: int = 5000,
                 tol: float = 1e-10) -> np.ndarray:
    """Solve  min sum w (x - x_hat)^2  s.t. x non-decreasing in F (axis 0) and
    non-increasing in R (axis 1), by Dykstra's alternating projections."""
    w = np.maximum(w.astype(float), 1e-9)
    x = x_hat.astype(float).copy()
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    for _ in range(max_iter):
        x_prev = x
        z = x + p
        y = np.stack([_pava(z[:, r], w[:, r]) for r in range(z.shape[1])], axis=1)
        p = z - y
        z = y + q
        x = np.stack([-_pava(-z[f, :], w[f, :]) for f in range(z.shape[0])], axis=0)
        q = z - x
        if np.max(np.abs(x - x_prev)) < tol:
            break
    return x


def future_effect(x: np.ndarray) -> np.ndarray:
    """Delta(F, R) = x(F+1, 0) - x(F, R) on the grid (last F row uses F itself)."""
    n = x.shape[0]
    return x[np.minimum(np.arange(n) + 1, n - 1), 0][:, None] - x


def run_logs_demo() -> dict:
    a, b = greedy_moments()
    exact = exact_future_match(LOG_WINDOW, a, b)[:LOG_GRID + 1, :LOG_GRID + 1]
    count, hits = simulate_logs(LOG_USERS, LOG_SEED)
    seen = count > 0
    raw = np.where(seen, hits / np.maximum(count, 1), 0.0)
    fit = monotone_fit(raw, count)

    d_raw, d_fit, d_exact = future_effect(raw), future_effect(fit), future_effect(exact)
    inner = seen.copy()
    inner[-1, :] = False  # Delta of the last F row is not defined on the grid
    rmse = lambda u, v, mask: float(np.sqrt(np.mean((u[mask] - v[mask]) ** 2)))
    stats = {
        "greedy_moment_a": a, "greedy_moment_b": b,
        "n_users": LOG_USERS, "n_obs": float(count.sum()),
        "cells": int(seen.size), "cells_seen": int(seen.sum()),
        "median_cell_count": float(np.median(count[seen])),
        "cells_under_20": float(np.mean(count[seen] < 20)),
        "rmse_raw": rmse(raw, exact, seen), "rmse_fit": rmse(fit, exact, seen),
        "rmse_delta_raw": rmse(d_raw, d_exact, inner),
        "rmse_delta_fit": rmse(d_fit, d_exact, inner),
        "neg_delta_raw": float(np.mean(d_raw[inner] < 0)),
        "neg_delta_fit": float(np.mean(d_fit[inner] < -1e-9)),
        "exact_monotone_F": bool(np.all(np.diff(exact, axis=0) >= -1e-12)),
        "exact_monotone_R": bool(np.all(np.diff(exact, axis=1) <= 1e-12)),
        # exact future effect by stage (onboarding / established / lapsing)
        "delta_exact_onboarding": float(d_exact[:6, :6].mean()),
        "delta_exact_established": float(d_exact[30:LOG_GRID, :6].mean()),
        "delta_exact_lapsing": float(d_exact[:LOG_GRID, 30:].mean()),
        "min_cell_count": float(count[seen].min()),
        "max_cell_count": float(count[seen].max()),
    }
    np.savez_compressed(RESULTS / "logs_demo.npz", count=count, raw=raw, fit=fit,
                        exact=exact, seen=seen)
    for k, v in stats.items():
        print(f"  logs {k:20s} {v}")
    return stats


# ----------------------------------------------------------------------------
# Experiment III (robustness; reported inside Figure 6a):
#   (a) static environment, state-adaptive policy given the dynamic model,
#       i.e. the same misspecification as the surrogate's oracle table;
#   (b) dynamic environment, the full estimated pipeline: action multiplier and
#       churn (state-adaptive) or the future match rate (surrogate) are
#       estimated from greedy logs with the shape-constrained program.
# ----------------------------------------------------------------------------
EST_LOG_SIZES = [1000, 10000]
EST_GAMMAS = [0.1, 0.3, 1.0, 3.0, 10.0]
EST_SEED = 2027
MIS_KAPPAS = [0.0, 0.3]


def simulate_logs_churn(n_users: int, kappa: float, seed: int) -> dict:
    """Greedy logs in the Experiment II environment (dynamic, churn kappa).

    Per (F, R) cell over the first LOG_STEPS periods: observations, the summed
    P_user of the shown job, actions, churns, and the label "at least one match
    in the next LOG_WINDOW periods" that defines the future match rate.
    """
    rng = np.random.default_rng(seed)
    total = LOG_STEPS + LOG_WINDOW
    F = rng.integers(0, 51, size=n_users)
    R = rng.integers(0, 51, size=n_users)
    active = np.ones(n_users, dtype=bool)
    rows = np.arange(n_users)
    n = F_MAX + 1
    cnt, spu, act_n, churn_n = (np.zeros((n, n)) for _ in range(4))
    f_hist = np.full((LOG_STEPS, n_users), -1)
    r_hist = np.full((LOG_STEPS, n_users), -1)
    matched = np.zeros((total, n_users), dtype=bool)
    for t in range(total):
        f = np.minimum(F, F_MAX)
        r = np.minimum(R, R_MAX)
        pu = rng.uniform(0, P_MAX, size=(n_users, N_ITEMS))
        pc = rng.uniform(0, P_MAX, size=(n_users, N_ITEMS)) * rng.uniform(
            0, P_MAX, size=(n_users, N_ITEMS))
        j = np.argmax(pu * pc, axis=1)
        m = M_GRID[f, r]
        act = active & (rng.uniform(size=n_users) < pu[rows, j] * m)
        matched[t] = act & (rng.uniform(size=n_users) < pc[rows, j])
        churned = active & (rng.uniform(size=n_users) < kappa * (1 - m / 2))
        if t < LOG_STEPS:
            a = active
            np.add.at(cnt, (f[a], r[a]), 1.0)
            np.add.at(spu, (f[a], r[a]), pu[rows, j][a])
            np.add.at(act_n, (f[a], r[a]), act[a].astype(float))
            np.add.at(churn_n, (f[a], r[a]), churned[a].astype(float))
            f_hist[t] = np.where(a, f, -1)
            r_hist[t] = np.where(a, r, -1)
        F = np.where(act, F + 1, F)
        R = np.where(act, 0, np.where(active, R + 1, R))
        active &= ~churned
    cum = np.cumsum(matched, axis=0)
    hits = np.zeros((n, n))
    for t in range(LOG_STEPS):
        ok = f_hist[t] >= 0
        before = cum[t - 1] if t > 0 else 0
        y = (cum[t + LOG_WINDOW - 1] - before > 0).astype(float)
        np.add.at(hits, (f_hist[t][ok], r_hist[t][ok]), y[ok])
    return {"cnt": cnt, "spu": spu, "act": act_n, "churn": churn_n, "hits": hits}


def _nearest_fill(raw: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Start values for unobserved cells: the value of the nearest observed cell."""
    out = raw.copy()
    obs = np.argwhere(seen)
    miss = np.argwhere(~seen)
    for s in range(0, len(miss), 2000):
        d = ((miss[s:s + 2000, None, :] - obs[None, :, :]) ** 2).sum(-1)
        out[tuple(miss[s:s + 2000].T)] = raw[seen][d.argmin(1)]
    return out


def estimate_tables(logs: dict) -> dict:
    """Shape-constrained estimates from logs (program (qp) of the paper).

    m_hat: action multiplier = actions / summed P_user, non-decreasing in F and
           non-increasing in R;
    c_hat: churn rate, non-increasing in F and non-decreasing in R;
    delta_hat: future effect x(F+1, 0) - x(F, R) of the future match rate x.
    Unobserved cells get zero weight and are filled through the constraints.
    """
    seen = logs["cnt"] > 0
    def fit(num, den, sign):
        raw = np.where(seen, num / np.maximum(den, 1e-12), 0.0)
        raw = _nearest_fill(raw, seen)
        w = np.where(seen, den, 0.0)
        return sign * monotone_fit(sign * raw, w)
    m_hat = np.maximum(fit(logs["act"], logs["spu"], 1.0), 0.0)
    c_hat = np.clip(fit(logs["churn"], logs["cnt"], -1.0), 0.0, 1.0)
    x_hat = np.clip(fit(logs["hits"], logs["cnt"], 1.0), 0.0, 1.0)
    return {"m": m_hat, "c": c_hat, "delta": future_effect(x_hat),
            "cells_seen": float(seen.mean()),
            "median_cell_count": float(np.median(logs["cnt"][seen]))}


def _exp3_config(args):
    env, dynamic, kappa, key, method, gamma, model = args
    trials = [run_exp2_trial(t, method, gamma, dynamic, kappa, None, model)
              for t in range(N_TRIALS)]
    return env, key, {k: [x[k] for x in trials] for k in ["user_action", "match", "churned"]}


def run_exp3(pool) -> dict:
    jobs = []
    # (a) misspecified model in the static environment
    for k in MIS_KAPPAS:
        model = (value_tables(True, k).astype(np.float64), churn_grid(k))
        jobs.append(("static", False, 0.0, f"adaptive_mis_{k:g}", "adaptive", 0.0, model))
    # (b) estimated pipeline in the dynamic environment
    diag = {}
    for k in CHURN_GRID:
        env = f"dynamic_{k:g}"
        diag[env] = {}
        for n in EST_LOG_SIZES:
            est = estimate_tables(simulate_logs_churn(n, k, EST_SEED + n))
            V = value_tables(True, k, mult_grid=est["m"], churn=est["c"]).astype(np.float64)
            jobs.append((env, True, k, f"adaptive_est_{n}", "adaptive", 0.0, (V, est["c"])))
            for g in EST_GAMMAS:
                jobs.append((env, True, k, f"surrogate_est_{n}_{g:g}", "surrogate_table",
                             g, est["delta"]))
            diag[env][str(n)] = {"cells_seen": est["cells_seen"],
                                 "median_cell_count": est["median_cell_count"]}
            print(f"  exp3 {env} logs={n} {diag[env][str(n)]}")
    out = {"mis_kappas": MIS_KAPPAS, "log_sizes": EST_LOG_SIZES, "gammas": EST_GAMMAS,
           "diag": diag, "envs": {}}
    for env, key, res in pool.map(_exp3_config, jobs):
        out["envs"].setdefault(env, {})[key] = res
        print(f"  exp3 {env:13s} {key:24s} matches={np.mean(res['match']):7.2f}")
    return out


# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["exp1", "exp2", "exp3", "logs"], default=None)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()

    with ProcessPoolExecutor() as pool:
        if args.only in (None, "exp1"):
            print("Experiment I")
            (RESULTS / "exp1.json").write_text(json.dumps(run_exp1(pool)))
        if args.only in (None, "exp2"):
            print("Experiment II")
            (RESULTS / "exp2.json").write_text(json.dumps(run_exp2(pool)))
            V = {f"V_dynamic_{k:g}": value_tables(True, k)[HORIZON] for k in CHURN_GRID}
            V["V_static"] = value_tables(False, 0.0)[HORIZON]
            np.savez_compressed(RESULTS / "tables.npz", m=M_GRID, delta=DELTA_GRID, **V)
        if args.only in (None, "exp3"):
            print("Experiment III (robustness)")
            (RESULTS / "exp3.json").write_text(json.dumps(run_exp3(pool)))
    if args.only in (None, "logs"):
        print("Synthetic-log demo")
        (RESULTS / "logs_demo.json").write_text(json.dumps(run_logs_demo(), indent=2))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
