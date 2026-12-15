"""Figures for the planner ablation.

Regenerate (from the repository root):
    .venv/bin/python figs/make_figures.py figs/episodes.jsonl

All three figures use clean-air missions only (12 tanks, 12 boilers per planner); dust
and steam are in Table III.  Bands and error bars are 95% percentile-bootstrap intervals
over vessels (see analysis.py).
"""
import sys

import numpy as np
from analysis import BUDGET, INFL, KINDS, STRUCT, boot_band, boot_mean, cell, load, vec
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from figstyle import BASELINE, MUTED, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

NAMES = {"grid": "Grid", "tree": "Tree", "hybrid": "Hybrid"}
COLORS = {"grid": PALETTE["blue"], "tree": PALETTE["orange"], "hybrid": PALETTE["green"]}
MARK = {"grid": "s", "tree": "^", "hybrid": "o"}


def fig_curves(rows):
    use_style()
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.36, sharey=True)
    t = np.arange(0, BUDGET + 1e-9, 20.0)
    for ax, kind in zip(axes, KINDS):
        for k, s in enumerate(STRUCT):
            for i in INFL:
                rs = cell(rows, kind, False, f"{s}_{i}")
                m, lo, hi = boot_band([r["curve"] for r in rs], f"curve|{kind}|{s}_{i}")
                ax.plot(t, m, color=COLORS[s], ls="-" if i == "adaptive" else "--",
                        marker=MARK[s], markevery=(2 * k + 1, 6), ms=3.2,
                        mfc="white" if i == "fixed" else COLORS[s],
                        label=f"{NAMES[s]}, {i}" if kind == "tank" else None)
                ax.fill_between(t, lo, hi, color=COLORS[s], alpha=0.12, linewidth=0)
        ax.set_xlabel("Flight time (s)")
        ax.set_xlim(0, BUDGET)
        ax.set_ylim(0, 1)
        ax.text(0.97, 0.05, f"{kind}s, clean air, n={len(rs)}", transform=ax.transAxes, ha="right", va="bottom")
    axes[0].set_ylabel("Inspection coverage $C(t)$")
    panel_labels(axes)
    fig.legend(loc="outside right center", frameon=False, handlelength=2.6)
    save(fig, "figs/coverage_curves")


def fig_tradeoff(rows):
    use_style()
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.36, sharey=True)
    for ax, kind in zip(axes, KINDS):
        for s in STRUCT:
            pts = []
            for i in INFL:
                p = f"{s}_{i}"
                x = vec(rows, kind, False, p, "contacts")
                y = vec(rows, kind, False, p, "c600")
                ax.scatter(x, y, s=7, marker=MARK[s], alpha=0.35, linewidths=0.6,
                           facecolors="none" if i == "fixed" else COLORS[s], edgecolors=COLORS[s])
                mx, mxl, mxh = boot_mean(x, f"fig|{kind}|{p}|contacts")
                my, myl, myh = boot_mean(y, f"fig|{kind}|{p}|c600")
                ax.errorbar(mx, my, xerr=[[mx - mxl], [mxh - mx]], yerr=[[my - myl], [myh - my]],
                            color=COLORS[s], marker=MARK[s], ms=5, mfc="white" if i == "fixed" else COLORS[s],
                            capsize=1.5, lw=0.9, label=f"{NAMES[s]}, {i}" if kind == "tank" else None, zorder=3)
                pts.append((mx, my))
            ax.annotate("", xy=pts[1], xytext=pts[0],
                        arrowprops=dict(arrowstyle="->", color=COLORS[s], lw=0.7, alpha=0.8))
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.3, None)
        ax.set_xlabel("Contact events per mission (lower is better)")
        ax.text(0.97, 0.05, f"{kind}s, clean air", transform=ax.transAxes, ha="right", va="bottom")
    axes[0].set_ylabel("Coverage at 600 s\n(higher is better)")
    panel_labels(axes)
    fig.legend(loc="outside right center", frameon=False)
    save(fig, "figs/tradeoff")


def fig_reachability(rows):
    """Coverage against the share of cage-reachable space the fixed 0.25 m margin leaves connected."""
    use_style()
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.36, sharey=True)
    adaptive_color = PALETTE["purple"]
    for ax, kind in zip(axes, KINDS):
        seeds = sorted({r["env_seed"] for r in rows if r["kind"] == kind and not r["dust"]})
        for k in seeds:
            share = next(r for r in rows if r["kind"] == kind and r["env_seed"] == k)["env_params"]["reach_rho_cons"]
            y = {i: np.mean([next(r for r in cell(rows, kind, False, f"{s}_{i}") if r["env_seed"] == k)["c600"]
                             for s in STRUCT]) for i in INFL}
            ax.plot([share, share], [y["fixed"], y["adaptive"]], color=MUTED, lw=0.9, zorder=1)
            ax.scatter([share], [y["fixed"]], s=22, facecolors="white", edgecolors=BASELINE, linewidths=1.0, zorder=3)
            ax.scatter([share], [y["adaptive"]], s=22, color=adaptive_color, zorder=4)
        ax.set_xlim(0.15, 0.85)
        ax.set_ylim(0.3, 1.0)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Connected share at the fixed 0.25 m margin")
        ax.text(0.5, 0.04, f"{kind}s, clean air, n={len(seeds)}", transform=ax.transAxes, ha="center", va="bottom")
    axes[0].text(0.325, 0.62, "8 tanks:\nbaffle opening\n$\\leq$ 0.88 m", ha="left", va="center", fontsize=6)
    axes[0].text(0.675, 0.62, "4 tanks:\nbaffle opening\n$\\geq$ 0.95 m", ha="right", va="center", fontsize=6)
    axes[0].set_ylabel("Coverage at 600 s")
    panel_labels(axes)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=BASELINE, mew=1.0, label="Fixed margin"),
               Line2D([], [], marker="o", ls="", color=adaptive_color, label="Adaptive margin")]
    fig.legend(handles=handles, loc="outside right center", frameon=False)
    save(fig, "figs/reachability")


if __name__ == "__main__":
    rows = load(sys.argv[1] if len(sys.argv) > 1 else "figs/episodes.jsonl")
    fig_curves(rows)
    fig_tradeoff(rows)
    fig_reachability(rows)
