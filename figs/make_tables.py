"""LaTeX tables and a text report for the planner ablation.

Regenerate (from the repository root):
    .venv/bin/python figs/make_tables.py figs/episodes.jsonl

Writes figs/table_main.tex, figs/table_contrasts.tex, figs/table_dust.tex (included by
paper.tex) and figs/report.txt (every number quoted in the paper's text, with raw and
Holm-adjusted p-values).  See analysis.py for the statistics.
"""
import sys

import numpy as np
from analysis import (BUDGET, INFL, KINDS, METRICS, STRUCT, boot_mean, cell, holm, load,
                      median_latency, paired, rel_reduction, vec)

TEX = {"grid": r"\pgrid{}", "tree": r"\ptree{}", "hybrid": r"\phyb{}"}
KIND_TITLE = {"tank": "Tanks", "boiler": "Boilers"}
SIGNED = {"c600": "{:+.3f}", "auc": "{:+.3f}", "rmst": "{:+.0f}", "contacts": "{:+.1f}"}


def fmt_ci(m, lo, hi, d):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def fmt_signed(metric, m, lo, hi):
    f = SIGNED[metric]
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]".replace("-", "$-$")


def table_main(rows):
    out = [r"\begin{tabular}{@{}llllccccccc@{}}", r"\toprule",
           r" & Planner & Margin & $C(600)$ & $\bar C$ & $\ge0.8$ & RMST$_{80}$ [s] & Contacts & Any "
           r"& Decision [ms] & Repair [ms] ($n$) \\", r"\midrule"]
    for kind in KINDS:
        first = True
        for s in STRUCT:
            for i in INFL:
                rs = cell(rows, kind, False, f"{s}_{i}")
                n = len(rs)
                c = boot_mean(vec(rows, kind, False, f"{s}_{i}", "c600"), f"cell|{kind}|{s}_{i}|c600")
                k = boot_mean(vec(rows, kind, False, f"{s}_{i}", "contacts"), f"cell|{kind}|{s}_{i}|contacts")
                dec, _ = median_latency(rs, "dec_lat_med")
                rep, nrep = median_latency(rs, "rep_lat_med")
                lead = rf"\multirow{{6}}{{*}}{{{KIND_TITLE[kind]}}}" if first else ""
                first = False
                out.append(f"{lead} & {TEX[s]} & {i} & {fmt_ci(*c, 2)} & {np.mean([r['auc'] for r in rs]):.2f} & "
                           f"{sum(r['hit80'] for r in rs)}/{n} & {np.mean([r['rmst'] for r in rs]):.0f} & "
                           f"{fmt_ci(*k, 1)} & {sum(r['contacts'] > 0 for r in rs)}/{n} & {dec:.0f} & {rep:.0f} ({nrep}) \\\\")
        out.append(r"\midrule" if kind == KINDS[0] else r"\bottomrule")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


CONTRASTS = [  # (label, a, b)  -> a - b
    ("infl", "Adaptive $-$ fixed margin", None, None),
    ("infl", TEX["grid"], "grid_adaptive", "grid_fixed"),
    ("infl", TEX["tree"], "tree_adaptive", "tree_fixed"),
    ("infl", TEX["hybrid"], "hybrid_adaptive", "hybrid_fixed"),
    ("struct", r"\phyb{} $-$ other structure, fixed margin", None, None),
    ("struct", "vs.\\ " + TEX["grid"], "hybrid_fixed", "grid_fixed"),
    ("struct", "vs.\\ " + TEX["tree"], "hybrid_fixed", "tree_fixed"),
    ("struct", r"\phyb{} $-$ other structure, adaptive margin", None, None),
    ("struct", "vs.\\ " + TEX["grid"], "hybrid_adaptive", "grid_adaptive"),
    ("struct", "vs.\\ " + TEX["tree"], "hybrid_adaptive", "tree_adaptive"),
]


def contrast_table(rows):
    """Returns (latex, report lines, dict of adjusted p-values)."""
    res = {}
    for kind in KINDS:
        for fam, label, a, b in CONTRASTS:
            if a is None:
                continue
            for m in METRICS:
                res[(kind, a, b, m)] = paired(rows, kind, a, b, m)
    # Holm families: primary = coverage, adaptive - fixed (6 tests); structure = 24 tests;
    # secondary inflation = the other 3 metrics of the adaptive - fixed contrasts (18 tests).
    fams = {"primary": [], "structure": [], "inflation-secondary": []}
    for (kind, a, b, m), v in res.items():
        infl = a.split("_")[1] == "adaptive" and b.split("_")[1] == "fixed" and a.split("_")[0] == b.split("_")[0]
        if infl and m == "c600":
            fams["primary"].append((kind, a, b, m))
        elif infl:
            fams["inflation-secondary"].append((kind, a, b, m))
        elif m != "auc":
            fams["structure"].append((kind, a, b, m))
    adj = {}
    for name, keys in fams.items():
        ps = holm([res[k]["p"] for k in keys])
        for k, p in zip(keys, ps):
            adj[k] = (name, p)

    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Contrast & $\Delta C(600)$ & $\Delta\bar C$ & $\Delta$RMST$_{80}$ [s] & $\Delta$ contacts \\", r"\midrule"]
    for kind in KINDS:
        out.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{KIND_TITLE[kind]}, 12 clean-air vessels}}}} \\")
        for fam, label, a, b in CONTRASTS:
            if a is None:
                out.append(rf"\quad {label} \\")
                continue
            cells = []
            for m in METRICS:
                v = res[(kind, a, b, m)]
                s = fmt_signed(m, v["mean"], v["lo"], v["hi"])
                family, p_adj = adj.get((kind, a, b, m), ("", 1.0))
                if family == "primary" and p_adj < 0.05:
                    s += r"$^\dagger$"
                cells.append(s)
            out.append(rf"\quad\quad {label} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule" if kind == KINDS[0] else r"\bottomrule")
    out.append(r"\end{tabular}")

    rep = ["== paired contrasts, clean air (mean diff [95% bootstrap CI], raw sign-flip p, Holm-adjusted p within family)"]
    for (kind, a, b, m), v in res.items():
        name, p = adj.get((kind, a, b, m), ("exploratory", float("nan")))
        rep.append(f"  {kind:6s} {a:16s} - {b:14s} {m:8s} {fmt_signed(m, v['mean'], v['lo'], v['hi']):>34s} "
                   f"p={v['p']:.4f} holm[{name}]={p:.4f} (+{v['pos']}/-{v['neg']}/={v['zero']})")
    for name, keys in fams.items():
        sig = [k for k in keys if adj[k][1] < 0.05]
        raw = [k for k in keys if (res[k]["lo"] > 0 or res[k]["hi"] < 0)]
        rep.append(f"  family {name}: {len(keys)} tests; CI excludes 0 in {len(raw)}; Holm p<0.05 in {len(sig)}")
    return "\n".join(out) + "\n", rep, res, adj


def table_dust(rows):
    out = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Tanks (6 vessels)} & \multicolumn{3}{c}{Boilers (6 vessels)} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"Planner & Margin & $C(600)$ & $\ge0.8$ & Contacts & $C(600)$ & $\ge0.8$ & Contacts \\", r"\midrule"]
    for s in STRUCT:
        for i in INFL:
            cs = []
            for kind in KINDS:
                rs = cell(rows, kind, True, f"{s}_{i}")
                c = vec(rows, kind, True, f"{s}_{i}", "c600")
                cs += [f"{c.mean():.2f} ({c.min():.2f}--{c.max():.2f})",
                       f"{sum(r['hit80'] for r in rs)}/{len(rs)}",
                       f"{np.mean([r['contacts'] for r in rs]):.1f}"]
            out.append(f"{TEX[s]} & {i} & " + " & ".join(cs) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def report_extra(rows, res):
    rep = ["\n== reachability: share of cage-reachable free space left connected by each margin (18 vessels per kind)"]
    for kind in KINDS:
        envs = {r["vessel"]: r["env_params"] for r in rows if r["kind"] == kind}
        for key in ("reach_rho_cons", "reach_rho_min"):
            v = np.array([e[key] for e in envs.values()])
            rep.append(f"  {kind:6s} {key:15s} mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f} n={len(v)}")
    rep.append("\n== clean-air tanks: coverage by how much the fixed margin leaves connected")
    envs = {r["env_seed"]: r["env_params"]["reach_rho_cons"] for r in rows if r["kind"] == "tank" and not r["dust"]}
    for s in STRUCT:
        hi_v = [r for r in cell(rows, "tank", False, f"{s}_fixed") if envs[r["env_seed"]] > 0.5]
        lo_v = [r for r in cell(rows, "tank", False, f"{s}_fixed") if envs[r["env_seed"]] <= 0.5]
        ad_lo = [r for r in cell(rows, "tank", False, f"{s}_adaptive") if envs[r["env_seed"]] <= 0.5]
        rep.append(f"  {s:6s} fixed: {len(hi_v)} vessels with >50% connected: C(600) {min(r['c600'] for r in hi_v):.2f}-{max(r['c600'] for r in hi_v):.2f}; "
                   f"{len(lo_v)} vessels with <=50%: {min(r['c600'] for r in lo_v):.2f}-{max(r['c600'] for r in lo_v):.2f}; "
                   f"adaptive on those {len(lo_v)}: {min(r['c600'] for r in ad_lo):.2f}-{max(r['c600'] for r in ad_lo):.2f}; "
                   f"connected share {min(envs[r['env_seed']] for r in lo_v):.2f}-{max(envs[r['env_seed']] for r in lo_v):.2f} (low), "
                   f"{min(envs[r['env_seed']] for r in hi_v):.2f}-{max(envs[r['env_seed']] for r in hi_v):.2f} (high); "
                   f"fixed missions ended early: {sum(r['termination'] != 'budget' for r in cell(rows, 'tank', False, f'{s}_fixed'))}/12")
    rep.append("\n== coverage versus connected share of the 0.25 m margin, clean air (the reachability figure)")
    for kind in KINDS:
        sh = {r["env_seed"]: r["env_params"]["reach_rho_cons"] for r in rows if r["kind"] == kind and not r["dust"]}
        rep.append(f"  {kind:6s} connected shares ({len(sh)} vessels): " + " ".join(f"{v:.2f}" for v in sorted(sh.values())))
        groups = [("share<=0.5", lambda v: v <= 0.5), ("share>0.5", lambda v: v > 0.5)] if kind == "tank" else [("all", lambda v: True)]
        for name, sel in groups:
            seeds = [k for k in sh if sel(sh[k])]
            if not seeds:
                continue
            for i in INFL:
                c = [r["c600"] for s_ in STRUCT for r in cell(rows, kind, False, f"{s_}_{i}") if r["env_seed"] in seeds]
                rep.append(f"    {kind:6s} {name:10s} {i:8s} vessels={len(seeds):2d} missions={len(c):2d} "
                           f"C(600) mean {np.mean(c):.3f} range {min(c):.2f}-{max(c):.2f}")
        gains = []
        for k in sh:
            f_ = np.mean([r["c600"] for s_ in STRUCT for r in cell(rows, kind, False, f"{s_}_fixed") if r["env_seed"] == k])
            a_ = np.mean([r["c600"] for s_ in STRUCT for r in cell(rows, kind, False, f"{s_}_adaptive") if r["env_seed"] == k])
            gains.append(a_ - f_)
        rep.append(f"    {kind:6s} per-vessel gain from the adaptive margin (mean of the three structures): "
                   f"min {min(gains):+.3f} max {max(gains):+.3f}")
    spread = []
    for kind in KINDS:
        for i in INFL:
            for k in sorted({r["env_seed"] for r in rows if r["kind"] == kind and not r["dust"]}):
                v = [next(r for r in cell(rows, kind, False, f"{s_}_{i}") if r["env_seed"] == k)["c600"] for s_ in STRUCT]
                spread.append(max(v) - min(v))
    rep.append(f"  within-vessel spread of C(600) across the three structures: median {np.median(spread):.3f}, max {max(spread):.2f}")
    rep.append("\n== which generator parameter splits the clean-air tanks (fixed margin stalls vs not)")
    par = {r["env_seed"]: r["env_params"] for r in rows if r["kind"] == "tank" and not r["dust"]}
    stalled = sorted(k for k in par if par[k]["reach_rho_cons"] <= 0.5)
    free = sorted(k for k in par if par[k]["reach_rho_cons"] > 0.5)
    for name, grp in (("stalled (<=50% connected)", stalled), ("not stalled (>50%)", free)):
        for key in ("h_open", "coil_gap", "coil_pitch", "R", "n_baffles"):
            v = [par[k][key] for k in grp]
            rep.append(f"  {name:26s} n={len(grp):2d} {key:10s} min {min(v):.2f} max {max(v):.2f}")
    rep.append("\n== original hypothesis: relative reduction of RMST80 (1 - new/base), 95% bootstrap CI; 0.80 would be a fivefold speed-up")
    for kind in KINDS:
        for base, new in (("grid_fixed", "hybrid_adaptive"), ("tree_fixed", "hybrid_adaptive"),
                          ("grid_fixed", "hybrid_fixed"), ("tree_fixed", "hybrid_fixed"),
                          ("grid_adaptive", "hybrid_adaptive"), ("tree_adaptive", "hybrid_adaptive")):
            m, lo, hi = rel_reduction(rows, kind, base, new)
            rep.append(f"  {kind:6s} {new:16s} vs {base:14s} {100 * m:+6.1f}% [{100 * lo:+6.1f}%, {100 * hi:+6.1f}%]")
    rep.append("\n== reach 0.8 coverage within 600 s (clean air, vessels)")
    for kind in KINDS:
        rep.append("  " + kind + ": " + ", ".join(
            f"{p} {sum(r['hit80'] for r in cell(rows, kind, False, p))}/12" for p in
            [f"{s}_{i}" for s in STRUCT for i in INFL]))
    rep.append("\n== latency (median over missions of the per-mission median, ms; clean air; repair n = missions with >=1 repair)")
    for kind in KINDS:
        for s in STRUCT:
            for i in INFL:
                rs = cell(rows, kind, False, f"{s}_{i}")
                d, _ = median_latency(rs, "dec_lat_med")
                r_, n_ = median_latency(rs, "rep_lat_med")
                rep.append(f"  {kind:6s} {s:6s} {i:8s} decision {d:6.1f}  repair {r_:6.1f} (n={n_})")
    rep.append("\n== dust/steam (6 vessels per kind): descriptive")
    for kind in KINDS:
        for s in STRUCT:
            for i in INFL:
                rs = cell(rows, kind, True, f"{s}_{i}")
                c = vec(rows, kind, True, f"{s}_{i}", "c600")
                term = sum(r["termination"] != "budget" for r in rs)
                rep.append(f"  {kind:6s} {s:6s} {i:8s} C(600) mean {c.mean():.3f} range {c.min():.2f}-{c.max():.2f} "
                           f"reach80 {sum(r['hit80'] for r in rs)}/6 contacts {np.mean([r['contacts'] for r in rs]):.1f} ended early {term}/6")
    rep.append("\n== multiplicity count")
    rep.append(f"  paired comparisons computed (clean air): {len(res)}")
    return rep


def main(path):
    rows = load(path)
    assert len(rows) == 216, len(rows)
    open("figs/table_main.tex", "w").write(table_main(rows))
    latex, rep, res, adj = contrast_table(rows)
    open("figs/table_contrasts.tex", "w").write(latex)
    open("figs/table_dust.tex", "w").write(table_dust(rows))
    rep += report_extra(rows, res)
    text = "\n".join(rep) + "\n"
    open("figs/report.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figs/episodes.jsonl")
