"""Validate and summarize the clearance sweep from committed mission records.

Run from the repository root with `python -m figs.make_clearance_sweep`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from sim import compare_runs
from sim.clearance_sweep import NOISES, RADII, VESSELS
from sim.episode import SIGMA
from sim.planners import RHO_CONS, RHO_MIN

from .analysis import boot_mean, holm, load, signflip_p
from .figstyle import PALETTE, WIDE, figure_grid, panel_labels, save, use_style

OUTPUT = Path("figs")
OUTCOMES = ("c600", "contacts")
SWEEP_FIELDS = {"rho_min", "sigma", "connected_share"}
# Compare each intermediate radius to both original policies, plus fixed vs. 0.13 m.
CONTRASTS = [(radius, RHO_MIN) for radius in RADII[1:]]
CONTRASTS += [(radius, RHO_CONS) for radius in RADII[1:-1]]


def verify_reference(rows, baseline_path):
    original = [r for r in compare_runs.load(baseline_path, legacy=True)
                if r["structure"] == "grid" and not r["dust"]]
    repeated = [{k: v for k, v in r.items() if k not in SWEEP_FIELDS}
                for r in rows if r["sigma"] == SIGMA and r["rho_min"] in (RHO_MIN, RHO_CONS)]
    differences = compare_runs.compare(repeated, original)
    if len(repeated) != 48 or len(original) != 48 or any(differences):
        raise ValueError(f"Original Grid cells did not reproduce: {differences}")
    return len(repeated), compare_runs.fingerprint(original)


def sweep_cells(rows):
    by_mission = {}
    geometry = {}
    for row in rows:
        kind, seed, sigma, rho = (row[k] for k in ("kind", "env_seed", "sigma", "rho_min"))
        mission = (kind, seed, sigma, rho)
        inflation = "fixed" if rho == RHO_CONS else "adaptive"
        if mission in by_mission or row["dust"] or row["planner"] != f"grid_{inflation}":
            raise ValueError(f"Invalid or duplicated sweep mission {mission}")
        by_mission[mission] = row
        share = row["connected_share"]
        geometry_key = kind, seed, rho
        if not 0 <= share <= 1 or geometry.setdefault(geometry_key, share) != share:
            raise ValueError(f"Inconsistent connected share for {geometry_key}")

    expected = {(kind, seed, sigma, rho) for kind, seeds in VESSELS.items() for seed in seeds
                for sigma in NOISES for rho in RADII}
    if expected != by_mission.keys():
        raise ValueError(f"Missing missions: {sorted(expected - by_mission.keys())}; "
                         f"unexpected missions: {sorted(by_mission.keys() - expected)}")
    return {(kind, sigma, rho): [by_mission[kind, seed, sigma, rho] for seed in seeds]
            for kind, seeds in VESSELS.items() for sigma in NOISES for rho in RADII}


def analyze(cells):
    summary = {}
    for key, rows in cells.items():
        summary[key] = {metric: boot_mean([r[metric] for r in rows], f"sweep|{key}|{metric}")
                        for metric in OUTCOMES}
        summary[key].update(hit80=sum(r["hit80"] for r in rows),
                            rmst=np.mean([r["rmst"] for r in rows]),
                            connected=np.mean([r["connected_share"] for r in rows]),
                            any_contact=sum(r["contacts"] > 0 for r in rows), n=len(rows))

    tests = {}
    for metric in OUTCOMES:
        family = {}
        for kind in VESSELS:
            for sigma in NOISES:
                for radius, reference in CONTRASTS:
                    key = kind, sigma, radius, reference, metric
                    pairs = zip(cells[kind, sigma, radius], cells[kind, sigma, reference], strict=True)
                    diffs = np.array([a[metric] - b[metric] for a, b in pairs])
                    family[key] = (*boot_mean(diffs, f"sweep|{key}"), signflip_p(diffs))
        adjusted = holm([p for *_, p in family.values()])
        tests.update({key: (*result, adj) for (key, result), adj in zip(family.items(), adjusted, strict=True)})
    return summary, tests


def write_report(summary, tests, n_reproduced, reference_hash, sweep_hash):
    lines = ["Grid clearance and tracking-noise sensitivity, original clean-air vessels",
             f"{sum(s['n'] for s in summary.values())} missions in {len(summary)} cells",
             f"Reproduced {n_reproduced} Grid missions from both original policies at sigma = {SIGMA} m",
             f"48-mission reference fingerprint {reference_hash}", f"Sweep fingerprint {sweep_hash}", "",
             "Per-cell means [95% vessel bootstrap intervals], 12 vessels per cell.",
             "Contacts are counted through mission termination. C(600) and target attainment stop at 600 s.",
             "Connected share is a geometric proxy based on ground-truth 26-connectivity among voxel centers.",
             "Family  sigma[m] radius[m] C(600) [95% CI]        contacts [95% CI]   any   hit80 RMST80[s] connected"]
    for (kind, sigma, rho), s in summary.items():
        c, c_lo, c_hi = s["c600"]
        n, n_lo, n_hi = s["contacts"]
        lines.append(f"{kind:6s} {sigma:8.4f}      {rho:.2f}   {c:.3f} [{c_lo:.3f}, {c_hi:.3f}]   "
                     f"{n:5.2f} [{n_lo:5.2f}, {n_hi:5.2f}]  {s['any_contact']:2d}/12  "
                     f"{s['hit80']:2d}/12   {s['rmst']:6.1f}    {s['connected']:.3f}")
    lines += ["", "Paired contrasts (first radius minus reference radius) within each family and noise level.",
              "Mean and pointwise 95% paired percentile intervals (10,000 vessel resamples).",
              "Exact two-sided sign-flip p-values with Holm correction across 42 contrasts per endpoint.",
              "Family  sigma[m] radii[m]     outcome   mean difference [95% CI]     raw p     Holm p"]
    for (kind, sigma, rho, reference, metric), (m, lo, hi, p, adj) in tests.items():
        lines.append(f"{kind:6s} {sigma:8.4f} {rho:.2f} - {reference:.2f}  {metric:8s}  "
                     f"{m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]   {p:8.6f}  {adj:8.6f}")
    lines.extend(f"{m}: {sum(k[-1] == m and adj < 0.05 for k, (*_, adj) in tests.items())}/42 Holm p < 0.05"
                 for m in OUTCOMES)
    (OUTPUT / "report_clearance_sweep.txt").write_text("\n".join(lines) + "\n")


def write_table(summary):
    out = [r"\begin{tabular}{@{}rrcccccccc@{}}", r"\toprule",
           r"& & \multicolumn{4}{c}{Tanks (12 vessels)} & \multicolumn{4}{c}{Boilers (12 vessels)} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"$\sigma$ [cm] & $\rho$ [cm] & $C(600)$ & Contacts & $\ge0.8$ & RMST$_{80}$ [s] "
           r"& $C(600)$ & Contacts & $\ge0.8$ & RMST$_{80}$ [s] \\", r"\midrule"]
    for sigma in NOISES:
        if sigma != NOISES[0]:
            out.append(r"\midrule")
        for i, rho in enumerate(RADII):
            label = f"{100 * rho:.0f}" + (" (fixed)" if rho == RHO_CONS else "")
            values = [f"{100 * sigma:g}" if i == 0 else "", label]
            for kind in VESSELS:
                s = summary[kind, sigma, rho]
                values.extend([f"{s['c600'][0]:.3f}", f"{s['contacts'][0]:.2f}",
                               f"{s['hit80']}/{s['n']}", f"{s['rmst']:.0f}"])
            out.append(" & ".join(values) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}"])
    (OUTPUT / "table_clearance_sweep.tex").write_text("\n".join(out) + "\n")


def plot_tradeoff(summary):
    use_style()
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.40, sharex=True, sharey=True)
    styles = [(PALETTE["blue"], "-"), (PALETTE["red"], "--"), (PALETTE["green"], ":")]
    markers = ("o", "s", "^", "D", "o")
    for ax, kind in zip(axes, VESSELS, strict=True):
        for sigma, (color, line) in zip(NOISES, styles, strict=True):
            cells = [summary[kind, sigma, rho] for rho in RADII]
            ax.plot([s["contacts"][0] for s in cells], [s["c600"][0] for s in cells],
                    color=color, linestyle=line, lw=0.8, alpha=0.85)
            for rho, marker, s in zip(RADII, markers, cells, strict=True):
                x, xlo, xhi = s["contacts"]
                y, ylo, yhi = s["c600"]
                ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]],
                            color=color, marker=marker, linestyle="none", lw=0.6, ms=3.4,
                            mfc="white" if rho == RHO_CONS else color, capsize=1.3)
        ax.set_xscale("symlog", linthresh=1)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlim(left=-0.08)
        ax.set_ylim(top=1.01)
        ax.set_xlabel("Contact events per mission")
    axes[0].set_ylabel("Coverage at 600 s")
    panel_labels(axes)
    handles = [Line2D([], [], color=color, linestyle=line, label=rf"$\sigma$ {100 * sigma:g} cm")
               for sigma, (color, line) in zip(NOISES, styles, strict=True)]
    handles += [Line2D([], [], color="0.25", marker=marker, linestyle="none", ms=3.4,
                       mfc="white" if rho == RHO_CONS else "0.25",
                       label=f"{100 * rho:.0f} cm" + (" fixed" if rho == RHO_CONS else ""))
                for rho, marker in zip(RADII, markers, strict=True)]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    save(fig, str(OUTPUT / "clearance_tradeoff"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", default=OUTPUT / "clearance_sweep.jsonl")
    parser.add_argument("--baseline", default=OUTPUT / "episodes.jsonl")
    args = parser.parse_args()
    raw = compare_runs.load(args.records)
    n_reproduced, reference_hash = verify_reference(raw, args.baseline)
    cells = sweep_cells(load(args.records))
    summary, tests = analyze(cells)
    write_report(summary, tests, n_reproduced, reference_hash, compare_runs.fingerprint(raw))
    write_table(summary)
    plot_tradeoff(summary)
    print(f"Verified {n_reproduced} reference missions; analyzed {len(cells)} cells and {len(tests)} contrasts.")


if __name__ == "__main__":
    main()
