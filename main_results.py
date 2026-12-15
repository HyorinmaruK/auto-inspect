"""Main results of the AutoInspect study, recomputed from the released records.

    python main_results.py                  # print the main tables
    python main_results.py --out results/main_results.txt

Reads `figs/episodes.jsonl` (216 ablation missions), `figs/clearance_sweep.jsonl`
(360 sensitivity missions) and the external-study records `figs/nbvp_study.jsonl`
(192), `figs/realscan_study.jsonl` (168) and `figs/drift_study.jsonl` (480), so it
runs in a few seconds and needs neither the simulator nor Matplotlib. The numbers
are the ones reported in the manuscript; `figs/make_external.py` gives the full
external-study statistics.

Exits nonzero if the records are missing, incomplete, or fail a sanity check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "figs"))

from analysis import (BUDGET, INFL, KINDS, STRUCT, boot_mean, cell, holm, load,  # noqa: E402
                      signflip_p, vec)

EPISODES = ROOT / "figs" / "episodes.jsonl"
SWEEP = ROOT / "figs" / "clearance_sweep.jsonl"
NBVP = ROOT / "figs" / "nbvp_study.jsonl"
REALSCAN = ROOT / "figs" / "realscan_study.jsonl"
DRIFT = ROOT / "figs" / "drift_study.jsonl"
SECTIONS = ("fpso2_db", "ot_side", "fpso1_side")
SIGMA_REF = 0.025
RHO_LOW, RHO_HIGH = 0.13, 0.16


def main_table(rows, out):
    out.append("Clean-air planner ablation (12 tanks and 12 boilers per planner)")
    out.append(f"{'kind':6s} {'planner':16s} {'n':>3s}  {'C(600) [95% CI]':>24s} "
               f"{'>=0.8':>7s} {'RMST80[s]':>9s} {'contacts':>8s} {'any':>5s}")
    for kind in KINDS:
        for s in STRUCT:
            for i in INFL:
                p = f"{s}_{i}"
                rs = cell(rows, kind, False, p)
                if len(rs) != 12:
                    raise SystemExit(f"expected 12 clean-air {kind} missions for {p}, "
                                     f"found {len(rs)}")
                c, lo, hi = boot_mean(vec(rows, kind, False, p, "c600"), f"cell|{kind}|{p}|c600")
                n = np.mean(vec(rows, kind, False, p, "contacts"))
                out.append(f"{kind:6s} {p:16s} {len(rs):3d}  "
                           f"[{c:.3f} {lo:+.3f} {hi:+.3f}] ".rjust(25) +
                           f"{sum(r['hit80'] for r in rs):3d}/{len(rs):<2d} "
                           f"{np.mean([r['rmst'] for r in rs]):9.0f} {n:8.2f} "
                           f"{sum(r['contacts'] > 0 for r in rs):2d}/{len(rs):<2d}")
    out.append("")


def primary_contrasts(rows, out):
    out.append("Adaptive minus fixed margin on C(600), the six primary contrasts")
    out.append("(paired exact sign-flip p-values, Holm over the family of six)")
    keys, res = [], {}
    for kind in KINDS:
        for s in STRUCT:
            a, b = f"{s}_adaptive", f"{s}_fixed"
            ra, rb = cell(rows, kind, False, a), cell(rows, kind, False, b)
            d = np.array([x["c600"] - y["c600"] for x, y in zip(ra, rb)], float)
            res[kind, s] = (d.mean(), boot_mean(d, f"prim|{kind}|{s}")[1:], signflip_p(d))
            keys.append((kind, s))
    adjusted = holm([res[k][2] for k in keys])
    for (kind, s), adj in zip(keys, adjusted):
        m, (lo, hi), p = res[kind, s]
        star = "*" if adj < 0.05 else " "
        out.append(f"  {star} {kind:6s} {s:6s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                   f"raw p={p:.4f}  Holm p={adj:.4f}")
    out.append("")


def sweep_headline(rows, out):
    out.append(f"Grid sensitivity, clean-air tanks at sigma = {SIGMA_REF} m: "
               f"{RHO_LOW:.2f} m versus {RHO_HIGH:.2f} m minimum radius")
    out.append(f"{'rho[m]':>7s} {'n':>3s} {'C(600)':>7s} {'contacts':>9s} "
               f"{'>=0.8':>6s} {'RMST80[s]':>9s}")
    for rho in sorted({r["rho_min"] for r in rows}):
        rs = sorted((r for r in rows if r["kind"] == "tank" and r["sigma"] == SIGMA_REF
                     and r["rho_min"] == rho), key=lambda r: r["env_seed"])
        if len(rs) != 12:
            raise SystemExit(f"expected 12 tank missions at rho={rho}, {SIGMA_REF} m")
        out.append(f"{rho:7.2f} {len(rs):3d} {np.mean([r['c600'] for r in rs]):7.3f} "
                   f"{np.mean([r['contacts'] for r in rs]):9.2f} "
                   f"{sum(r['hit80'] for r in rs):3d}/{len(rs):<2d} "
                   f"{np.mean([r['rmst'] for r in rs]):9.0f}")
    lo = sorted((r for r in rows if r["kind"] == "tank" and r["sigma"] == SIGMA_REF
                 and r["rho_min"] == RHO_LOW), key=lambda r: r["env_seed"])
    hi = sorted((r for r in rows if r["kind"] == "tank" and r["sigma"] == SIGMA_REF
                 and r["rho_min"] == RHO_HIGH), key=lambda r: r["env_seed"])
    for field, label in (("c600", "coverage"), ("contacts", "contacts")):
        d = np.array([a[field] - b[field] for a, b in zip(hi, lo)], float)
        m, (ci_lo, ci_hi), p = d.mean(), boot_mean(d, f"sweep|{field}")[1:], signflip_p(d)
        out.append(f"  {RHO_HIGH:.2f} - {RHO_LOW:.2f} {label:9s} {m:+.3f} "
                   f"[{ci_lo:+.3f}, {ci_hi:+.3f}]  raw p={p:.4f} (exploratory)")
    out.append("")


def paired_family(name, pairs, out):
    """Paired adaptive-minus-fixed (or a-minus-b) C(600) contrasts with Holm over the family."""
    out.append(f"{name} (paired exact sign-flip p-values, Holm over the family of {len(pairs)})")
    res = []
    for label, ra, rb, boot_label in pairs:   # boot_label: the same resampling as figs/make_external.py
        assert [r["env_seed"] for r in ra] == [r["env_seed"] for r in rb] and len(ra) == 12, label
        d = np.array([x["c600"] - y["c600"] for x, y in zip(ra, rb)], float)
        res.append((label, d.mean(), boot_mean(d, boot_label)[1:], signflip_p(d)))
    for (label, m, (lo, hi), p), adj in zip(res, holm([r[3] for r in res])):
        out.append(f"  {'*' if adj < 0.05 else ' '} {label:34s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                   f"raw p={p:.4f}  Holm p={adj:.4f}")
    out.append("")


def nbvp_headline(rows, out):
    out.append("NBVP ported to the harness, clean air (C(600) means; 12 vessels per cell)")
    for kind in KINDS:
        out.append(f"  {kind:6s} " + "  ".join(
            f"{p} {np.mean(vec(rows, kind, False, p, 'c600')):.3f}"
            for p in ("grid_fixed", "grid_adaptive", "nbvp_fixed", "nbvp_adaptive", "nbvpi_fixed", "nbvpi_adaptive")))
    out.append("")
    paired_family("NBVP: adaptive minus fixed margin on C(600)",
                  [(f"{kind} {s}", cell(rows, kind, False, f"{s}_adaptive"), cell(rows, kind, False, f"{s}_fixed"),
                    f"nbvp|margin|{kind}|{s}")
                   for s in ("nbvp", "nbvpi") for kind in KINDS], out)
    paired_family("NBVP minus Grid on C(600), same margin",
                  [(f"{kind} {s} - grid ({i})", cell(rows, kind, False, f"{s}_{i}"), cell(rows, kind, False, f"grid_{i}"),
                    f"nbvp|structure|{kind}|{s}|{i}")
                   for s in ("nbvp", "nbvpi") for i in INFL for kind in KINDS], out)


def realscan_headline(raw, out):
    out.append("Reconstructed ballast-tank sections: C(600) mean of 4 replicates (fixed / adaptive)")
    for w in SECTIONS + tuple(f"{x}_std" for x in SECTIONS):
        rw = [r for r in raw if r["world"] == w]
        share = rw[0]["env_params"]["reach_rho_cons"]
        cells_ = []
        for s in ("grid", "tree", "hybrid", "nbvp", "nbvpi"):
            f = [r["curve"][-1] for r in rw if r["planner"] == f"{s}_fixed"]
            a = [r["curve"][-1] for r in rw if r["planner"] == f"{s}_adaptive"]
            if f and a:
                cells_.append(f"{s} {np.mean(f):.2f}/{np.mean(a):.2f}")
        real = [r for r in rw if r["planner"] == "real_flight"]
        out.append(f"  {w:15s} share@0.25m {share:.2f}  " + "  ".join(cells_) +
                   f"  | real flight {np.mean([r['curve'][-1] for r in real]):.3f} in {real[0]['distance']:.0f} m")
    out.append("")


def drift_headline(rows, out):
    levels = sorted({r["drift"] for r in rows})
    out.append("Localization drift, Grid on the clean-air vessels (C(600) and contacts, fixed / adaptive)")
    for kind in KINDS:
        for k in levels:
            f = sorted((r for r in rows if r["kind"] == kind and r["drift"] == k and r["planner"] == "grid_fixed"),
                       key=lambda r: r["env_seed"])
            a = sorted((r for r in rows if r["kind"] == kind and r["drift"] == k and r["planner"] == "grid_adaptive"),
                       key=lambda r: r["env_seed"])
            out.append(f"  {kind:6s} drift {k:.3f}  C(600) {np.mean([r['c600'] for r in f]):.3f} / "
                       f"{np.mean([r['c600'] for r in a]):.3f}   contacts {np.mean([r['contacts'] for r in f]):5.2f} / "
                       f"{np.mean([r['contacts'] for r in a]):5.2f}")
    out.append("")
    paired_family("Drift: adaptive minus fixed margin on C(600) at each level",
                  [(f"{kind} drift {k:.3f}",
                    sorted((r for r in rows if r["kind"] == kind and r["drift"] == k and r["planner"] == "grid_adaptive"),
                           key=lambda r: r["env_seed"]),
                    sorted((r for r in rows if r["kind"] == kind and r["drift"] == k and r["planner"] == "grid_fixed"),
                           key=lambda r: r["env_seed"]),
                    f"drift|margin|{kind}|{k}")
                   for kind in KINDS for k in levels], out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="write the report here instead of stdout")
    args = parser.parse_args(argv)

    expected = {EPISODES: 216, SWEEP: 360, NBVP: 192, REALSCAN: 168, DRIFT: 480}
    for path in expected:
        if not path.exists():
            raise SystemExit(f"missing records: {path}")
    episodes, sweep, nbvp, drift = load(EPISODES), load(SWEEP), load(NBVP), load(DRIFT)
    realscan = [json.loads(x) for x in REALSCAN.read_text().splitlines() if x.strip()]
    for path, rows in ((EPISODES, episodes), (SWEEP, sweep), (NBVP, nbvp), (REALSCAN, realscan), (DRIFT, drift)):
        if len(rows) != expected[path]:
            raise SystemExit(f"expected {expected[path]} records in {path.name}, found {len(rows)}")

    out = [f"AutoInspect main results, recomputed from the released records",
           f"ablation: {EPISODES.relative_to(ROOT)} ({len(episodes)} missions); "
           f"sweep: {SWEEP.relative_to(ROOT)} ({len(sweep)} missions)", ""]
    main_table(episodes, out)
    primary_contrasts(episodes, out)
    sweep_headline(sweep, out)
    nbvp_headline(nbvp, out)
    realscan_headline(realscan, out)
    drift_headline(drift, out)
    out.append(f"Note: C(600) is the final coverage sample; RMST80 counts missions that "
               f"never reach 0.8 as {BUDGET:.0f} s.")
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
