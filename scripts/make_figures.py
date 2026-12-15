# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///
"""Figures of the paper, generated from results/ (run scripts/sim.py first).

    uv run scripts/make_figures.py            # all figures -> figures/*.pdf
    uv run scripts/make_figures.py exp1 exp2  # selected figures

One visual language for every figure:
  * quantities on the (F, R) state grid -> one blue ramp, light to dark
  * matches (final outcome)             -> blue
  * jobseeker actions (engagement)      -> vermilion
  * state-adaptive policy               -> bluish green
  * surrogate objective                 -> neutral greys (darker = larger gamma)
  * greedy baseline                     -> dotted reference line at 1
Text uses the same Times-like face as the paper (LaTeX + newtx, Type 1 fonts).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# ---- palette (categorical slots checked for colour-vision deficiency) -------
C_MATCH = "#0072B2"
C_ACTION = "#D55E00"
C_ADAPT = "#009E73"
C_GREYS = ["#A9B1B9", "#77818B", "#454E57"]   # surrogate, gamma = 0.1, 1, 10
C_SURR = "#77818B"
INK = "#1A1A1A"
MUTED = "#5E6770"
GRID = "#E3E6E9"
SEQ = LinearSegmentedColormap.from_list(
    "paper_blue",
    ["#EAF3FA", "#BFDCEE", "#8CBFDF", "#4F9BCB", "#0072B2", "#00568A", "#003A5F"],
)

COL_W = 3.33   # AAAI column width (in)
TEXT_W = 7.0   # AAAI text width (in)

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 0,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "savefig.pad_inches": 0.01,
})

HALO = [patheffects.withStroke(linewidth=1.8, foreground="white")]
REF = dict(color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)   # greedy reference line


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")


def ratio_ci(num, den):
    """Ratio of totals and its 95% CI half-width (delta method over paired trials).

    Trial t of both policies uses the same jobseekers and candidate jobs, so the
    linearised residuals num_t - ratio * den_t carry the pairing.
    """
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    ratio = num.sum() / den.sum()
    resid = num - ratio * den
    half = 1.96 * resid.std(ddof=1) / (np.sqrt(len(num)) * den.mean())
    return float(ratio), float(half)


# ---- 3D surface on the (F, R) grid, same viewpoint in every figure ----------
def surface(ax, Z: np.ndarray, vmin=None, vmax=None, zlim=None, ticks=None,
            tick_labels=None, zoom: float = 0.92) -> None:
    """Z[F, R]. High F and R = 0 sit at the back right, where the surface peaks."""
    n_f, n_r = Z.shape
    FF, RR = np.meshgrid(np.arange(n_f), np.arange(n_r), indexing="ij")
    ax.plot_surface(FF, RR, Z, cmap=SEQ, vmin=vmin, vmax=vmax, rstride=1, cstride=1,
                    linewidth=0.12, edgecolor="#FFFFFF66", antialiased=True,
                    shade=False, rasterized=True)
    ax.view_init(elev=28, azim=-32)
    ax.patch.set_alpha(0.0)   # neighbouring 3D axes may overlap
    ax.set_xlim(n_f - 1, 0)
    ax.set_ylim(n_r - 1, 0)
    ax.set_xlabel(r"actions $F$", labelpad=-10)
    ax.set_ylabel(r"recency $R$", labelpad=-10)
    if ticks is None:
        ticks = np.linspace(0, n_f - 1, 3).astype(int)
    labels = tick_labels or [str(v) for v in ticks]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, ha="right", va="center")
    ax.set_yticklabels(labels, ha="left", va="top")
    if zlim is not None:
        ax.set_zlim(*zlim)
    ax.tick_params(axis="x", pad=-6, labelsize=6.5)
    ax.tick_params(axis="y", pad=-6, labelsize=6.5)
    ax.tick_params(axis="z", pad=-1.5, labelsize=6.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.pane.set_edgecolor("#C9CED3")
        axis.line.set_color("#9AA1A8")
        axis.line.set_linewidth(0.5)
        axis._axinfo["grid"].update(color=GRID, linewidth=0.4)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.2)
    ax.set_box_aspect((1, 1, 0.7), zoom=zoom)


def on_surface(ax, f: float, r: float, z: float):
    """Projected 2D position of a 3D point (data coordinates of the 3D axes)."""
    x2, y2, _ = proj3d.proj_transform(f, r, z, ax.get_proj())
    return x2, y2


# ---- Figure: shape-constrained estimation of the future match rate ----------
def fig_estimation() -> None:
    d = np.load(RESULTS / "logs_demo.npz")
    raw, fit = d["raw"], d["fit"]
    n = raw.shape[0]
    # Delta(F, R) = x(F+1, 0) - x(F, R); F+1 is capped at the edge of the grid
    delta = fit[np.minimum(np.arange(n) + 1, n - 1), 0][:, None] - fit

    fig = plt.figure(figsize=(TEXT_W, 1.98))
    ax1 = fig.add_axes([-0.005, -0.03, 0.345, 0.98], projection="3d")
    ax2 = fig.add_axes([0.330, -0.03, 0.345, 0.98], projection="3d")
    ax3 = fig.add_axes([0.752, 0.200, 0.188, 0.655])
    cax = fig.add_axes([0.949, 0.200, 0.011, 0.655])

    for ax, Z in ((ax1, raw), (ax2, fit)):
        surface(ax, Z, vmin=0.30, vmax=0.66, zlim=(0.15, 0.85), ticks=[0, 25, 50])
        ax.set_zticks([0.2, 0.5, 0.8])
    fig.text(0.008, 0.975, r"(a) Raw aggregate $\hat{x}_{f,r}$", ha="left", va="top")
    fig.text(0.343, 0.975, r"(b) Shape-constrained estimate $x_{f,r}$", ha="left",
             va="top")
    fig.text(0.700, 0.975, r"(c) Future effect $\Delta(s)=x_{F+1,0}-x_{F,R}$",
             ha="left", va="top")

    # Stage call-outs: an action moves the state (F, R) -> (F+1, 0).
    lift = 0.03

    def arrow(p0, p1, label, offset, ha):
        a = on_surface(ax2, p0[0], p0[1], fit[p0] + lift)
        b = on_surface(ax2, p1[0], p1[1], fit[p1] + lift)
        ax2.annotate("", xy=b, xytext=a, zorder=20,
                     arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45",
                                     color=INK, lw=0.9, shrinkA=0, shrinkB=0))
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax2.annotate(label, xy=mid, xytext=offset, textcoords="offset points",
                     ha=ha, va="center", fontsize=7, zorder=21, path_effects=HALO)

    arrow((0, 2), (12, 0), "onboarding", (-7, -7), "right")
    arrow((36, 0), (50, 0), "established", (-4, 8), "right")
    arrow((24, 47), (26, 1), "lapsing", (-6, 9), "right")

    vmax = float(np.ceil(delta.max() * 20) / 20)
    im = ax3.imshow(delta, origin="lower", aspect="auto", cmap=SEQ, vmin=0, vmax=vmax,
                    extent=(-0.5, n - 0.5, -0.5, n - 0.5), interpolation="nearest")
    ax3.grid(False)
    ax3.set_xlabel(r"recency $R$")
    ax3.set_ylabel(r"actions $F$", labelpad=1)
    ax3.set_xticks([0, 25, 50])
    ax3.set_yticks([0, 25, 50])
    for side in ("top", "right"):
        ax3.spines[side].set_visible(True)
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)
    ax3.text(10.5, 4.0, "onboarding", fontsize=6.5, ha="center", va="center", bbox=box)
    ax3.text(10.5, 42, "established", fontsize=6.5, ha="center", va="center", bbox=box)
    ax3.text(39.5, 25, "lapsing", fontsize=6.5, ha="center", va="center", bbox=box)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.5, length=2)
    save(fig, "fig_estimation")


# ---- Figure: simulation environment -----------------------------------------
def fig_environment() -> None:
    m = np.load(RESULTS / "tables.npz")["m"]
    cont = 1.0 - 0.1 * (1.0 - m / 2.0)

    fig = plt.figure(figsize=(COL_W, 1.55))
    ax1 = fig.add_axes([-0.075, -0.07, 0.60, 1.04], projection="3d")
    ax2 = fig.add_axes([0.425, -0.07, 0.60, 1.04], projection="3d")
    lab = ["0", "50", "100"]
    surface(ax1, m[::2, ::2], zlim=(0, 2), ticks=[0, 25, 50], tick_labels=lab, zoom=0.8)
    surface(ax2, cont[::2, ::2], zlim=(0.9, 1.0), ticks=[0, 25, 50], tick_labels=lab,
            zoom=0.8)
    # the lowest z tick would collide with the R = 0 label at the right corner
    ax1.set_zticks([0, 1, 2])
    ax1.set_zticklabels(["", "1", "2"])
    ax2.set_zticks([0.90, 0.95, 1.00])
    ax2.set_zticklabels(["", "0.95", "1.00"])
    fig.text(0.015, 0.985, r"(a) Multiplier $m(F,R)$", ha="left", va="top")
    fig.text(0.515, 0.985, r"(b) $1-P_{\mathrm{churn}}(F,R)$ for $\kappa=0.1$",
             ha="left", va="top")
    save(fig, "fig_environment")


# ---- Figure: Experiment I ---------------------------------------------------
def fig_exp1() -> dict:
    res = json.loads((RESULTS / "exp1.json").read_text())
    gammas = res["gammas"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.82), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.195, top=0.80, wspace=0.10)
    numbers = {}
    titles = {"static": "(a) Static environment", "dynamic": "(b) Dynamic environment"}
    series = [("user_action", C_ACTION, "o", "Jobseeker actions"),
              ("match", C_MATCH, "^", "Matches")]
    for ax, env in zip(axes, ["static", "dynamic"]):
        e = res["envs"][env]
        ax.axhline(1.0, **REF)
        for key, color, marker, label in series:
            stats = [ratio_ci(e[f"surrogate_{g:g}"][key], e["greedy"][key]) for g in gammas]
            mean = np.array([s[0] for s in stats])
            ci = np.array([s[1] for s in stats])
            ax.fill_between(gammas, mean - ci, mean + ci, color=color, alpha=0.2, lw=0)
            ax.plot(gammas, mean, color=color, marker=marker, label=label, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.5)
            numbers[f"{env}_{key}"] = {f"{g:g}": [a, b] for g, a, b in
                                       zip(gammas, mean.tolist(), ci.tolist())}
        ax.set_xscale("log")
        ax.set_xticks(gammas)
        ax.set_xticklabels(["0.01", "0.1", "1"])
        ax.set_xlim(0.0065, 1.55)
        ax.set_xlabel(r"future-effect weight $\gamma$")
        ax.set_title(titles[env], loc="left", pad=4)
    axes[0].set_ylabel("ratio to greedy")
    axes[0].set_ylim(0.855, 1.225)
    axes[0].set_yticks([0.9, 1.0, 1.1, 1.2])
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], **{k: v for k, v in REF.items() if k != "zorder"}))
    labels.append("Greedy (baseline)")
    fig.legend(handles, labels, loc="upper center", ncol=3, handlelength=1.7,
               columnspacing=1.2, handletextpad=0.5, borderaxespad=0,
               bbox_to_anchor=(0.56, 0.995))

    def note(ax, env, key, g, offset, ha, va):
        v = numbers[f"{env}_{key}"][f"{g:g}"][0]
        ax.annotate(f"${(v - 1) * 100:+.1f}\\%$", xy=(g, v), xytext=offset,
                    textcoords="offset points", ha=ha, va=va, fontsize=6.5)

    note(axes[0], "static", "user_action", 1.0, (-6, 1), "right", "center")
    note(axes[0], "static", "match", 1.0, (-5, -2), "right", "center")
    note(axes[1], "dynamic", "user_action", 1.0, (-5, 1), "right", "center")
    note(axes[1], "dynamic", "match", 0.1, (0, -5), "center", "top")
    note(axes[1], "dynamic", "match", 1.0, (-2, -5), "center", "top")
    save(fig, "fig_exp1")
    return numbers


# ---- Figure: Experiment II --------------------------------------------------
def fig_exp2() -> dict:
    res = json.loads((RESULTS / "exp2.json").read_text())
    t = np.load(RESULTS / "tables.npz")
    kappas = res["churn_grid"]

    def stat(env, key):
        e = res["envs"][env]
        return ratio_ci(e[key]["match"], e["greedy"]["match"])

    numbers = {env: {k: list(stat(env, k)) for k in res["envs"][env] if k != "greedy"}
               for env in res["envs"]}

    fig = plt.figure(figsize=(TEXT_W, 1.9))
    ax1 = fig.add_axes([0.062, 0.185, 0.345, 0.715])
    ax2 = fig.add_axes([0.468, 0.185, 0.225, 0.715])
    ax3 = fig.add_axes([0.762, 0.185, 0.178, 0.715])
    cax = fig.add_axes([0.949, 0.185, 0.011, 0.715])
    mk = dict(markeredgecolor="white", markeredgewidth=0.5, capsize=1.6, elinewidth=0.7)

    # (a) ratio vs churn strength; the static environment is a separate group
    x_static = -0.085
    styles = [("surrogate_0.1", C_GREYS[0], "^", (0, (1, 1.2)), r"Surrogate, $\gamma=0.1$"),
              ("surrogate_1", C_GREYS[1], "s", (0, (4, 1.5)), r"Surrogate, $\gamma=1$"),
              ("surrogate_10", C_GREYS[2], "D", (0, (5, 1.5, 1, 1.5)),
               r"Surrogate, $\gamma=10$"),
              ("adaptive", C_ADAPT, "o", "-", "State-adaptive, true model")]
    ax1.axhline(1.0, **REF)
    for key, color, marker, ls, label in styles:
        top = key == "adaptive"
        size = dict(ms=4.6 if top else 3.8, zorder=5 if top else 3)
        ys = [stat(f"dynamic_{k:g}", key) for k in kappas]
        ax1.errorbar(kappas, [y[0] for y in ys], yerr=[y[1] for y in ys], color=color,
                     marker=marker, ls=ls, lw=1.7 if top else 1.2, label=label,
                     **size, **mk)
        s = stat("static", key)
        ax1.errorbar([x_static], [s[0]], yerr=[s[1]], color=color, marker=marker,
                     ls="none", **size, **mk)
    # robustness (Experiment III): the same rule with a misspecified model in the
    # static environment, and with tables estimated from 1,000 jobseekers' logs
    e3 = json.loads((RESULTS / "exp3.json").read_text())["envs"]

    def stat3(env, key):
        return ratio_ci(e3[env][key]["match"], res["envs"][env]["greedy"]["match"])

    hollow = dict(markerfacecolor="white", markeredgecolor=C_ADAPT, markeredgewidth=0.9,
                  capsize=1.6, elinewidth=0.7, ms=4.2, zorder=4)
    ys = [stat3(f"dynamic_{k:g}", "adaptive_est_1000") for k in kappas]
    ax1.errorbar(kappas, [y[0] for y in ys], yerr=[y[1] for y in ys], color=C_ADAPT,
                 marker="o", ls=(0, (2, 1.2)), lw=1.1,
                 label="State-adaptive, estimated", **hollow)
    s = stat3("static", "adaptive_mis_0")
    ax1.errorbar([x_static + 0.022], [s[0]], yerr=[s[1]], color=C_ADAPT, marker="o",
                 ls="none", **hollow)
    numbers["robustness"] = {
        env: {k: list(stat3(env, k)) for k in e3[env]} for env in e3}
    ax1.axvline(-0.043, color="#C9CED3", lw=0.6)
    ax1.set_xlim(-0.128, 0.525)
    ax1.set_xticks([x_static] + kappas)
    ax1.set_xticklabels(["static", "0", "0.05", "0.1", "0.2", "0.3", "0.5"])
    ax1.set_xlabel(r"churn strength $\kappa$ (dynamic environment)")
    ax1.set_ylabel("matches, ratio to greedy")
    ax1.set_ylim(0.455, 1.075)
    ax1.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.legend(loc="lower right", ncol=2, handlelength=2.0, columnspacing=0.7,
               handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2, fontsize=6.5)
    ax1.set_title("(a) Match gain vs. churn strength", loc="left", pad=4)

    # (b) gamma sensitivity at kappa = 0.3
    env = "dynamic_0.3"
    gammas = res["gammas"]
    a_mean, a_ci = stat(env, "adaptive")
    ax2.axhline(1.0, **REF)
    ax2.axhspan(a_mean - a_ci, a_mean + a_ci, color=C_ADAPT, alpha=0.2, lw=0)
    ax2.axhline(a_mean, color=C_ADAPT, lw=1.7)
    ys = [stat(env, f"surrogate_{g:g}") for g in gammas]
    ax2.errorbar(gammas, [y[0] for y in ys], yerr=[y[1] for y in ys], color=C_SURR,
                 marker="s", ls=(0, (4, 1.5)), ms=3.8, zorder=3, **mk)
    ax2.set_xscale("log")
    ax2.set_xticks(gammas)
    ax2.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax2.set_xlim(0.006, 16)
    ax2.set_ylim(0.84, 1.075)
    ax2.set_yticks([0.85, 0.90, 0.95, 1.00, 1.05])
    ax2.set_xlabel(r"future-effect weight $\gamma$")
    ax2.text(14, a_mean - a_ci - 0.005, f"state-adaptive: {a_mean:.3f}", fontsize=6.5,
             ha="right", va="top")
    ax2.text(1.9, 0.955, "surrogate", fontsize=6.5, ha="right", va="center")
    ax2.text(14, 0.997, "greedy", fontsize=6.5, color=MUTED, ha="right", va="top")
    ax2.set_title(r"(b) Sensitivity to $\gamma$ at $\kappa=0.3$", loc="left", pad=4)

    # (c) future-value term of the state-adaptive policy at kappa = 0.3
    V = t["V_dynamic_0.3"].astype(float)
    m = t["m"]
    idx = np.arange(101)
    nxt = np.minimum(idx + 1, 100)
    dV = V[nxt, 0][:, None] - V[idx[:, None], nxt[None, :]]
    term = ((1.0 - np.clip(0.3 * (1.0 - m / 2.0), 0, 1)) * dV)[:51, :51]
    im = ax3.imshow(term, origin="lower", aspect="auto", cmap=SEQ, vmin=0, vmax=0.3,
                    extent=(-0.5, 50.5, -0.5, 50.5), interpolation="nearest")
    ax3.grid(False)
    for side in ("top", "right"):
        ax3.spines[side].set_visible(True)
    ax3.set_xticks([0, 25, 50])
    ax3.set_yticks([0, 25, 50])
    ax3.set_xlabel(r"recency $R$")
    ax3.set_ylabel(r"actions $F$", labelpad=1)
    ax3.set_title(r"(c) $(1-P_{\mathrm{churn}})\,\Delta V(s)$ at $\kappa=0.3$",
                  loc="left", pad=4)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.set_ticks([0, 0.1, 0.2, 0.3])
    cb.ax.tick_params(labelsize=6.5, length=2)
    numbers["term_0.3"] = {"min": float(term.min()), "max": float(term.max())}
    save(fig, "fig_exp2")
    return numbers


def robustness_numbers(res: dict) -> dict:
    """Experiment III numbers quoted in the text (ratios to greedy)."""
    e3 = json.loads((RESULTS / "exp3.json").read_text())
    out = {"diag": e3["diag"]}
    s, g = e3["envs"]["static"], res["envs"]["static"]["greedy"]
    out["static_misspecified"] = {
        k: {"match": ratio_ci(v["match"], g["match"]),
            "action": ratio_ci(v["user_action"], g["user_action"])} for k, v in s.items()}
    out["estimated"] = {}
    for env, d in e3["envs"].items():
        if env == "static":
            continue
        g = res["envs"][env]["greedy"]
        r = {k: ratio_ci(v["match"], g["match"]) for k, v in d.items()}
        for n in e3["log_sizes"]:
            best = max((k for k in r if k.startswith(f"surrogate_est_{n}_")),
                       key=lambda k: r[k][0])
            r[f"surrogate_est_{n}_best"] = [best, *r[best]]
        out["estimated"][env] = r
    return out


def text_numbers() -> dict:
    """Numbers quoted in the text that are not read off a figure."""
    res = json.loads((RESULTS / "exp2.json").read_text())
    t = np.load(RESULTS / "tables.npz")
    e3, e005 = res["envs"]["dynamic_0.3"], res["envs"]["dynamic_0.05"]
    mean = lambda v: float(np.mean(v))

    # future term of the state-adaptive policy relative to the surrogate's Delta
    V, m, delta = t["V_dynamic_0.3"].astype(float), t["m"], t["delta"]
    idx = np.arange(101)
    nxt = np.minimum(idx + 1, 100)
    dV = V[nxt, 0][:, None] - V[idx[:, None], nxt[None, :]]
    term = (1.0 - np.clip(0.3 * (1.0 - m / 2.0), 0, 1)) * dV
    rel = term[:51, :51] / delta[:51, :51]

    return {
        "kappa0.3_adaptive_over_surrogate0.1": list(
            ratio_ci(e3["adaptive"]["match"], e3["surrogate_0.1"]["match"])),
        "kappa0.3_actions_ratio": {
            k: ratio_ci(e3[k]["user_action"], e3["greedy"]["user_action"])[0]
            for k in e3 if k != "greedy"},
        "kappa0.3_actions_per_match": {
            k: float(np.sum(e3[k]["user_action"]) / np.sum(e3[k]["match"]))
            for k in ("greedy", "adaptive")},
        "kappa0.05_churned_per_1000": {
            k: mean(e005[k]["churned"]) for k in ("greedy", "adaptive")},
        "robustness": robustness_numbers(res),
        "kappa0.3_term_over_delta": {
            "median": float(np.median(rel)),
            "share_in_0.1_0.3": float(np.mean((rel >= 0.1) & (rel <= 0.3)))},
    }


def main() -> None:
    which = set(sys.argv[1:]) or {"estimation", "environment", "exp1", "exp2"}
    numbers = {}
    if "estimation" in which:
        fig_estimation()
    if "environment" in which:
        fig_environment()
    if "exp1" in which:
        numbers["exp1"] = fig_exp1()
    if "exp2" in which:
        numbers["exp2"] = fig_exp2()
    if {"exp1", "exp2"} <= which:
        numbers["text"] = text_numbers()
        numbers["estimation"] = json.loads((RESULTS / "logs_demo.json").read_text())
        (RESULTS / "numbers.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
