# State-adaptive policy for long-term matching (CALEAI @ AAAI-27)

Code for the paper

> Naoki Nishimura and Sotetsu Koyamada.
> **Long-Term Matching Maximization in Two-Sided Job Recommendation: Formalizing and Evaluating a Practitioner Heuristic.**
> CALEAI Workshop at AAAI-27, 2027.

All numbers and figures in the paper come from simulations on synthetic data. No proprietary data is used.

## What is in the paper

Two-sided recommenders usually rank jobs by the greedy score `P_user × P_comp`.
The paper studies two ways of adding a long-term term to that score, both of the form `P_user × (P_comp + future term)`:

- **Surrogate objective**: `P_user × (P_comp + γ Δ(s))`, where `Δ(s)` is the increase in the future match rate when a jobseeker acts in frequency–recency state `s = (F, R)`. `Δ` is estimated from logs by a convex quadratic program with monotonicity constraints, and `γ` is tuned by experiment.
- **State-adaptive policy**: the optimal policy of an MDP in which churn is the only absorbing state. Under a single-choice model it ranks by `P_user × (P_comp + (1 − P_churn) ΔV(s))`, with `ΔV` taken from the value function, so it needs no tuning.

## Layout

| Path | Contents |
| --- | --- |
| `scripts/sim.py` | Environment, policies (greedy, surrogate, state-adaptive), value iteration, and the shape-constrained estimator. Runs Experiments I and II, the robustness checks, and the synthetic-log demo. |
| `scripts/check_slate.py` | Slate-size check (K > 1): separable top-K ranking vs. the best slate under an independent-action model. |
| `scripts/make_figures.py` | Figures 2, 3, 4 and 6 and the numbers quoted in the text (`results/numbers.json`). |
| `scripts/build_figures.sh` | Builds every figure, including the TikZ diagrams. |
| `figures/src/` | TikZ sources of Figure 1 (recommendation by stage) and Figure 5 (MDP transitions). |
| `results/` | The simulation results used in the paper (JSON). |

## Reproducing the results

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or `pip install numpy matplotlib`).

```sh
uv run scripts/sim.py          # ~8 min on 4 cores; writes results/*.json and results/*.npz
uv run scripts/check_slate.py  # ~30 s; writes results/slate_check.json
uv run scripts/make_figures.py # figures/*.pdf and results/numbers.json
```

`sim.py --only {exp1,exp2,exp3,logs}` runs one part. The seeds are fixed, so a rerun reproduces the JSON files in `results/`.

| Paper | Script | Output |
| --- | --- | --- |
| Experiment I (Fig. 4) | `sim.py --only exp1` | `results/exp1.json` |
| Experiment II (Fig. 6) | `sim.py --only exp2` | `results/exp2.json` |
| Robustness: misspecified and estimated models (open markers in Fig. 6a) | `sim.py --only exp3` | `results/exp3.json` |
| Estimation demo (Fig. 2) | `sim.py --only logs` | `results/logs_demo.json` |
| Slate size K > 1 | `check_slate.py` | `results/slate_check.json` |

Figures use LaTeX for text (`text.usetex`, newtx fonts), so a TeX installation with `newtx` is needed for `make_figures.py`.
`sh scripts/build_figures.sh` runs `make_figures.py` and also compiles Figures 1 and 5 from `figures/src/` with `pdflatex` (TikZ).

## Citation

```bibtex
@inproceedings{nishimura2027longterm,
  title     = {Long-Term Matching Maximization in Two-Sided Job Recommendation: Formalizing and Evaluating a Practitioner Heuristic},
  author    = {Nishimura, Naoki and Koyamada, Sotetsu},
  booktitle = {CALEAI Workshop at AAAI-27},
  year      = {2027}
}
```
