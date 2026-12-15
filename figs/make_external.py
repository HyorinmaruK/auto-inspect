"""External-validity studies: a published planner (NBVP) in the harness, reconstructed
ballast-tank sections with replays of the real flights, and localization drift with
camera-grade scoring.

Run from the repository root with `python -m figs.make_external`, after placing each study's
results/<study>.jsonl in figs/ (nbvp_study.jsonl, realscan_study.jsonl, drift_study.jsonl).
Writes figs/report_external.txt, figs/table_nbvp.tex, figs/table_realscan.tex,
figs/table_drift.tex, figs/table_camera.tex, figs/drift.pdf and figs/realscan_distance.pdf.

Statistics follow figs/analysis.py.  On the generated vessels the vessel is the unit, with 95%
percentile bootstrap intervals over vessels, exact sign-flip tests and Holm correction within
the families named in the report.  Each reconstructed section is a single vessel flown with
four replicate seeds, so the real-scan results are descriptive.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim import compare_runs
from sim.camera import CAMERA_FIELDS

from .analysis import BUDGET, boot_band, boot_mean, holm, load, median_latency, signflip_p
from .figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

OUT = Path("figs")
KINDS = ("tank", "boiler")
INFL = ("fixed", "adaptive")
NAME = {"grid": r"\pgrid{}", "tree": r"\ptree{}", "hybrid": r"\phyb{}", "nbvp": "NBVP", "nbvpi": "NBVP-I"}
WORLDS = ("fpso2_db", "ot_side", "fpso1_side")
WORLD_NAME = {"fpso2_db": "FPSO2 double bottom", "ot_side": "Oil-tanker side tank",
              "fpso1_side": "FPSO1 side tank"}
DRIFTS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04)
MID_DRIFT = 0.01


def c600(r, field="proxy_1.0"):
    """Coverage at the last sweep within the budget, from the camera summary when given one."""
    if field == "proxy_1.0" or "camera" not in r:
        return r["curve"][-1]
    return r["camera"][field]["curve_t"][-1]


def cells(rows, **match):
    out = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    return sorted(out, key=lambda r: (r["kind"], r["env_seed"]))


def paired(a, b, label, field=None, value=None):
    """Paired difference a - b over vessels (lists aligned by vessel)."""
    assert [(r["kind"], r["env_seed"]) for r in a] == [(r["kind"], r["env_seed"]) for r in b], label
    get = value or (lambda r: r[field])
    d = np.array([get(x) - get(y) for x, y in zip(a, b)], float)
    m, lo, hi = boot_mean(d, label)
    return dict(mean=m, lo=lo, hi=hi, p=signflip_p(d), n=len(d), pos=int((d > 0).sum()), neg=int((d < 0).sum()))


def fmt_ci(m, lo, hi, digits=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def holm_family(name, tests, lines):
    adj = holm([t["p"] for t in tests.values()])
    lines.append(f"Holm family '{name}' ({len(tests)} contrasts):")
    for (key, t), a in zip(tests.items(), adj):
        t["holm"] = float(a)
        lines.append(f"  {key:52s} {fmt_ci(t['mean'], t['lo'], t['hi'], sign=True)}  "
                     f"+{t['pos']}/-{t['neg']} of {t['n']}  p={t['p']:.4f}  Holm p={a:.4f}")
    return tests


# --------------------------------------------------------------------------- NBVP
def nbvp(lines):
    raw = compare_runs.load(OUT / "nbvp_study.jsonl")
    released = compare_runs.load(OUT / "episodes.jsonl", legacy=True)
    check = [r for r in raw if r["structure"] == "grid"]
    ref = [r for r in released if r["structure"] == "grid" and not r["dust"]]
    only_a, only_b, diffs = compare_runs.compare(check, ref)
    if len(check) != 48 or only_a or only_b or diffs:
        raise SystemExit(f"NBVP study: Grid check does not reproduce the released records: {diffs[:3]}")
    rows = load(OUT / "nbvp_study.jsonl")
    lines += ["== External baseline: NBVP (Bircher et al. 2016) ported to the harness ==",
              f"records: {len(rows)}; fingerprint {compare_runs.fingerprint(raw)}",
              f"Grid check: all {len(check)} clean-air Grid missions identical to figs/episodes.jsonl "
              "on every deterministic field", ""]
    planners = [f"{s}_{i}" for s in ("grid", "nbvp", "nbvpi") for i in INFL]
    summary = {}
    for kind in KINDS:
        for dust in (False, True):
            for p in planners:
                rs = cells(rows, kind=kind, dust=dust, planner=p)
                if not rs:
                    continue
                summary[kind, dust, p] = dict(
                    n=len(rs), c600=boot_mean([r["c600"] for r in rs], f"nbvp|{kind}|{dust}|{p}|c600"),
                    hit80=sum(r["hit80"] for r in rs), rmst=float(np.mean([r["rmst"] for r in rs])),
                    contacts=boot_mean([r["contacts"] for r in rs], f"nbvp|{kind}|{dust}|{p}|contacts"),
                    any=sum(r["contacts"] > 0 for r in rs), lat=median_latency(rs, "dec_lat_med")[0],
                    dist=float(np.mean([r["distance"] for r in rs])),
                    budget=sum(r["termination"] == "budget" for r in rs))
    lines.append("kind   dust planner          n  C(600) [95% CI]        >=0.8  RMST80  contacts [95% CI]   any  "
                 "dec[ms] dist[m] budget-terminated")
    for (kind, dust, p), s in summary.items():
        lines.append(f"{kind:6s} {int(dust)}    {p:15s} {s['n']:3d}  {fmt_ci(*s['c600'])}  {s['hit80']:2d}/{s['n']:<2d} "
                     f"{s['rmst']:6.0f}  {fmt_ci(*s['contacts'], digits=2)}  {s['any']:2d}  {s['lat']:6.0f} "
                     f"{s['dist']:6.0f}  {s['budget']}")
    lines.append("")
    margin = {f"{kind} {s} adaptive-fixed C(600)": paired(cells(rows, kind=kind, dust=False, planner=f"{s}_adaptive"),
                                                          cells(rows, kind=kind, dust=False, planner=f"{s}_fixed"),
                                                          f"nbvp|margin|{kind}|{s}", "c600")
              for s in ("nbvp", "nbvpi") for kind in KINDS}
    holm_family("NBVP margin, C(600)", margin, lines)
    structure = {f"{kind} {s}-grid ({i}) C(600)": paired(cells(rows, kind=kind, dust=False, planner=f"{s}_{i}"),
                                                         cells(rows, kind=kind, dust=False, planner=f"grid_{i}"),
                                                         f"nbvp|structure|{kind}|{s}|{i}", "c600")
                 for s in ("nbvp", "nbvpi") for i in INFL for kind in KINDS}
    holm_family("NBVP versus Grid, C(600)", structure, lines)
    lines.append("Descriptive (uncorrected): contacts and RMST80")
    for s in ("nbvp", "nbvpi"):
        for kind in KINDS:
            a, b = (cells(rows, kind=kind, dust=False, planner=f"{s}_{i}") for i in ("adaptive", "fixed"))
            c = paired(a, b, f"nbvp|contacts|{kind}|{s}", "contacts")
            t = paired(a, b, f"nbvp|rmst|{kind}|{s}", "rmst")
            lines.append(f"  {kind} {s} adaptive-fixed contacts {fmt_ci(c['mean'], c['lo'], c['hi'], 2, True)}; "
                         f"RMST80 {fmt_ci(t['mean'], t['lo'], t['hi'], 0, True)} s")
        for i in INFL:
            for kind in KINDS:
                a = cells(rows, kind=kind, dust=False, planner=f"{s}_{i}")
                b = cells(rows, kind=kind, dust=False, planner=f"grid_{i}")
                t = paired(a, b, f"nbvp|rmst-grid|{kind}|{s}|{i}", "rmst")
                lines.append(f"  {kind} {s}-grid ({i}) RMST80 {fmt_ci(t['mean'], t['lo'], t['hi'], 0, True)} s")
    lines.append("Dust (descriptive): NBVP flew the 6 dusty vessels per family of the original study "
                 "(seeds 112-117, 212-217); Grid's dusty records on those vessels come from figs/episodes.jsonl")
    rel = load(OUT / "episodes.jsonl")
    for kind in KINDS:
        seeds = sorted({r["env_seed"] for r in rows if r["kind"] == kind and r["dust"]})
        dusty = {}
        for p in planners:
            src = rel if p.startswith("grid") else rows
            dusty[p] = sorted((r for r in src if r["kind"] == kind and r["dust"] and r["planner"] == p
                               and r["env_seed"] in seeds), key=lambda r: r["env_seed"])
            rs = dusty[p]
            lines.append(f"  {kind} {p:15s} n={len(rs)} C(600) {np.mean([r['c600'] for r in rs]):.3f}  contacts "
                         f"{np.mean([r['contacts'] for r in rs]):.2f}  >=0.8 {sum(r['hit80'] for r in rs)}/{len(rs)}")
        for s_ in ("nbvp", "nbvpi"):
            m = paired(dusty[f"{s_}_adaptive"], dusty[f"{s_}_fixed"], f"nbvp|dust-margin|{kind}|{s_}", "c600")
            lines.append(f"  {kind} {s_} adaptive-fixed under dust C(600) {fmt_ci(m['mean'], m['lo'], m['hi'], 3, True)}"
                         f"  +{m['pos']}/-{m['neg']}")
            for i in INFL:
                g = paired(dusty[f"{s_}_{i}"], dusty[f"grid_{i}"], f"nbvp|dust-grid|{kind}|{s_}|{i}", "c600")
                lines.append(f"  {kind} {s_}-grid ({i}) under dust C(600) {fmt_ci(g['mean'], g['lo'], g['hi'], 3, True)}"
                             f"  +{g['pos']}/-{g['neg']}")
    lines.append("Decision latency of the same Grid missions: this run versus the released records "
                 "(the ratio measures host load)")
    for kind in KINDS:
        for i in INFL:
            here = median_latency(cells(rows, kind=kind, dust=False, planner=f"grid_{i}"), "dec_lat_med")[0]
            there = median_latency([r for r in rel if r["kind"] == kind and not r["dust"]
                                    and r["planner"] == f"grid_{i}"], "dec_lat_med")[0]
            lines.append(f"  {kind} grid_{i}: {here:.0f} ms here, {there:.0f} ms released, ratio {here / there:.2f}")
    lines.append("")
    write_table_nbvp(summary)
    return summary, margin, structure


def write_table_nbvp(summary):
    out = [r"\begin{tabular}{@{}llcccccccccc@{}}", r"\toprule",
           r" & & \multicolumn{5}{c}{Tanks (12 clean-air vessels)} & \multicolumn{5}{c}{Boilers (12 clean-air vessels)} \\",
           r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
           r"Planner & Margin & $C(600)$ & $\ge0.8$ & RMST$_{80}$ [s] & Contacts & Dec.\ [ms] "
           r"& $C(600)$ & $\ge0.8$ & RMST$_{80}$ [s] & Contacts & Dec.\ [ms] \\", r"\midrule"]
    for s in ("grid", "nbvp", "nbvpi"):
        for i in INFL:
            vals = [NAME[s] if i == "fixed" else "", i]
            for kind in KINDS:
                c = summary[kind, False, f"{s}_{i}"]
                vals += [f"{c['c600'][0]:.2f} [{c['c600'][1]:.2f}, {c['c600'][2]:.2f}]", f"{c['hit80']}/{c['n']}",
                         f"{c['rmst']:.0f}", f"{c['contacts'][0]:.1f}", f"{c['lat']:.0f}"]
            out.append(" & ".join(vals) + r" \\")
        if s != "nbvpi":
            out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_nbvp.tex").write_text("\n".join(out) + "\n")


def path_clearance(name):
    """Clearance of a logged real flight from the reconstructed surfaces, every 5 cm of path.

    Exact distance to the nearest occupied voxel cube within a 7^3 window, so exact below 0.3 m."""
    from sim.episode import DS
    from sim.world import REALSCAN_DIR, RES, load_realscan
    world = load_realscan(name)
    d = np.load(REALSCAN_DIR / f"{name}.npz")
    traj = d["traj"]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(traj, axis=0), axis=1))])
    q = np.arange(0.0, s[-1], DS)
    pts = np.stack([np.interp(q, s, traj[:, k]) for k in range(3)], -1)
    nb = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cells = np.floor(pts / RES).astype(np.int64)[:, None, :] + nb[None]
    shp = np.array(world.shape)
    inb = np.all((cells >= 0) & (cells < shp), -1)
    cc = np.clip(cells, 0, shp - 1)
    occ = world.occ[cc[..., 0], cc[..., 1], cc[..., 2]] | ~inb
    gap = np.linalg.norm(np.maximum(np.abs(pts[:, None, :] - (cells + 0.5) * RES) - RES / 2, 0.0), axis=-1)
    return np.where(occ, gap, np.inf).min(1)


# ----------------------------------------------------------------------- real scans
def realscan(lines):
    raw = [json.loads(x) for x in (OUT / "realscan_study.jsonl").read_text().splitlines() if x.strip()]
    fp = compare_runs.fingerprint(raw)
    for r in raw:
        r["c600"] = r["curve"][-1]
    lines += ["== Reconstructed ballast-tank sections (NTNU ballast water tank dataset) ==",
              f"records: {len(raw)}; fingerprint {fp}",
              "Each section is one vessel; 4 replicate seeds per configuration (descriptive).", ""]
    summary, shares = {}, {}
    for w in sorted({r["world"] for r in raw}):
        rw = [r for r in raw if r["world"] == w]
        par = rw[0]["env_params"]
        shares[w] = (par["reach_rho_cons"], par["reach_rho_min"])
        lines.append(f"{w}: connected share at 0.25 m {par['reach_rho_cons']:.3f}, at 0.13 m {par['reach_rho_min']:.3f}; "
                     f"target surface voxels {rw[0]['n_target']}")
        for p in sorted({r["planner"] for r in rw}):
            rs = [r for r in rw if r["planner"] == p]
            cam = {k: float(np.mean([r["camera"][k]["curve_t"][-1] for r in rs])) for k in rs[0]["camera"]}
            s = dict(n=len(rs), c600=float(np.mean([r["c600"] for r in rs])), lo=min(r["c600"] for r in rs),
                     hi=max(r["c600"] for r in rs), contacts=float(np.mean([r["contacts"] for r in rs])),
                     any=sum(r["contacts"] > 0 for r in rs), dist=float(np.mean([r["distance"] for r in rs])),
                     cam=cam, lat=median_latency(rs, "dec_lat_med")[0] if p != "real_flight" else None,
                     curve_d=np.mean([r["camera"]["proxy_1.0"]["curve_d"] for r in rs], axis=0))
            summary[w, p] = s
            lines.append(f"  {p:16s} n={s['n']} C(600) {s['c600']:.3f} ({s['lo']:.3f}-{s['hi']:.3f}) contacts "
                         f"{s['contacts']:5.2f} any {s['any']}/{s['n']} dist {s['dist']:5.0f} | proxy1.5 "
                         f"{cam['proxy_1.5']:.3f} travel {cam['travel_1.0']:.3f}/{cam['travel_1.5']:.3f} greedy "
                         f"{cam['greedy_1.0']:.3f}/{cam['greedy_1.5']:.3f}"
                         + (f" logged {cam['logged_1.0']:.3f}/{cam['logged_1.5']:.3f}" if "logged_1.0" in cam else ""))
        real = [r for r in rw if r["planner"] == "real_flight"]
        r0 = real[0]
        lines.append(f"  real flight: {r0['distance']:.0f} m in {r0['flight_time']:.0f} s, {r0['sweeps']} sweeps, "
                     f"{r0['scans_inside_wall']} poses inside reconstructed walls, contacts "
                     f"{sorted({r['contacts'] for r in real})}, min clearance {r0['min_clearance']:.3f} m, 5th percentile "
                     f"{r0['clearance_p05']:.3f} m, share of path within 0.19 m (RMF-Owl half-width) "
                     f"{r0['frac_below_rmf_owl']:.3f}")
        d_real = r0["distance"]
        cl = path_clearance(w)
        lines.append("  real flight path within 0.25 / 0.19 / 0.13 / 0.10 m of the reconstruction: " + " / ".join(
            f"{np.mean(cl < x):.3f}" for x in (0.25, 0.19, 0.13, 0.10)) + f" (of {len(cl)} points every 5 cm)")
        # matched distance: planners at the real flight's length
        k = int(np.floor(d_real / 5.0))
        def at(rs, f):
            return float(np.mean([r["camera"][f]["curve_d"][k] for r in rs]))
        real_rs = [r for r in rw if r["planner"] == "real_flight"]
        lines.append(f"  real flight at {5 * k} m: proxy 1.0 {at(real_rs, 'proxy_1.0'):.3f}, proxy 1.5 "
                     f"{at(real_rs, 'proxy_1.5'):.3f}, logged camera 1.0 {at(real_rs, 'logged_1.0'):.3f}, logged camera "
                     f"1.5 {at(real_rs, 'logged_1.5'):.3f}, best camera 1.5 {at(real_rs, 'greedy_1.5'):.3f}")
        for p in sorted({r["planner"] for r in rw} - {"real_flight"}):
            rs = [r for r in rw if r["planner"] == p]
            lines.append(f"  {p:16s} at {5 * k} m: proxy 1.0 {at(rs, 'proxy_1.0'):.3f}, proxy 1.5 {at(rs, 'proxy_1.5'):.3f}, "
                         f"travel camera 1.5 {at(rs, 'travel_1.5'):.3f}, best camera 1.5 {at(rs, 'greedy_1.5'):.3f}")
        lines.append("")
    write_table_realscan(summary, shares)
    plot_realscan(summary)
    return summary, shares


def write_table_realscan(summary, shares):
    out = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
           " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{WORLD_NAME[w]}}}" for w in WORLDS) + r" \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
           r"\multicolumn{2}{@{}l}{Connected share, 0.25 / 0.13\,m} & " + " & ".join(
               rf"\multicolumn{{2}}{{c}}{{{shares[w][0]:.2f} / {shares[w][1]:.2f}}}" for w in WORLDS) + r" \\",
           r"\addlinespace",
           r"Planner & Margin & " + " & ".join([r"$C(600)$ & Contacts"] * 3) + r" \\", r"\midrule"]
    for s in ("grid", "tree", "hybrid", "nbvp", "nbvpi"):
        for i in INFL:
            vals = [NAME[s] if i == "fixed" else "", i]
            for w in WORLDS:
                c = summary[w, f"{s}_{i}"]
                vals += [f"{c['c600']:.2f} ({c['lo']:.2f}--{c['hi']:.2f})", f"{c['contacts']:.1f}"]
            out.append(" & ".join(vals) + r" \\")
    out.append(r"\midrule")
    vals = [r"Real flight", "logged"]
    for w in WORLDS:
        c = summary[w, "real_flight"]
        vals += [rf"{c['c600']:.2f} ({c['dist']:.0f}\,m)", f"{c['contacts']:.0f}"]
    out.append(" & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_realscan.tex").write_text("\n".join(out) + "\n")


def plot_realscan(summary):
    use_style()
    fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.30, sharey=False)
    styles = {"grid_adaptive": (PALETTE["blue"], "-"), "grid_fixed": (PALETTE["blue"], "--"),
              "nbvp_adaptive": (PALETTE["orange"], "-"), "nbvp_fixed": (PALETTE["orange"], "--")}
    label = {"grid_adaptive": "Grid, adaptive", "grid_fixed": "Grid, fixed",
             "nbvp_adaptive": "NBVP, adaptive", "nbvp_fixed": "NBVP, fixed"}
    d = np.arange(0.0, 300.0 + 1e-9, 5.0)
    xmax = 100.0
    for ax, w in zip(axes, WORLDS):
        for p, (color, ls) in styles.items():
            ax.plot(d, summary[w, p]["curve_d"], color=color, linestyle=ls, lw=1.0, label=label[p])
        real = summary[w, "real_flight"]
        m = d <= real["dist"] + 1e-9
        ax.plot(d[m], real["curve_d"][m], color=PALETTE["black"], lw=1.4, label="Real flight (replayed)")
        ax.plot(d[m][-1], real["curve_d"][m][-1], "o", color=PALETTE["black"], ms=3)
        ax.set_xlim(0, xmax)
        ax.set_ylim(bottom=0)
        ax.set_title(WORLD_NAME[w])
        ax.set_xlabel("Distance flown [m]")
    axes[0].set_ylabel("Coverage (LiDAR proxy)")
    panel_labels(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    save(fig, str(OUT / "realscan_distance"))


# --------------------------------------------------------------------------- drift
def drift(lines):
    path = OUT / "drift_study.jsonl"
    if not path.exists():
        lines += ["== Drift study: figs/drift_study.jsonl not present ==", ""]
        return None
    raw = compare_runs.load(path)
    released = {(r["kind"], r["env_seed"], r["planner"]): compare_runs.deterministic(r)
                for r in compare_runs.load(OUT / "episodes.jsonl", legacy=True) if not r["dust"]}
    ref_n = ref_same = 0
    for r in raw:
        if r["drift"] == 0.0:
            ref_n += 1
            mine = {k: v for k, v in compare_runs.deterministic(r).items() if k not in CAMERA_FIELDS and k != "drift"}
            ref_same += mine == released[r["kind"], r["env_seed"], r["planner"]]
    rows = load(path)
    lines += ["== Localization drift and camera-grade coverage (24 clean-air generated vessels) ==",
              f"records: {len(rows)}; fingerprint {compare_runs.fingerprint(raw)}",
              f"drift-free reference: {ref_same}/{ref_n} missions identical to figs/episodes.jsonl "
              "(camera fields excluded)", ""]
    if ref_same != ref_n:
        raise SystemExit("drift study: the drift-free reference does not reproduce the released records")
    summary = {}
    for kind in KINDS:
        for p in sorted({r["planner"] for r in rows}):
            for k in sorted({r["drift"] for r in rows}):
                rs = cells(rows, kind=kind, planner=p, drift=k)
                if not rs:
                    continue
                summary[kind, p, k] = dict(
                    n=len(rs), c600=boot_mean([r["c600"] for r in rs], f"drift|{kind}|{p}|{k}|c600"),
                    contacts=boot_mean([r["contacts"] for r in rs], f"drift|{kind}|{p}|{k}|contacts"),
                    any=sum(r["contacts"] > 0 for r in rs), hit80=sum(r["hit80"] for r in rs),
                    rmst=float(np.mean([r["rmst"] for r in rs])),
                    drift_final=float(np.mean([r.get("drift_final", 0.0) for r in rs])),
                    dist=float(np.mean([r["distance"] for r in rs])),
                    rate=float(np.mean([100.0 * r["contacts"] / max(r["distance"], 1e-9) for r in rs])),
                    complete=sum(r["termination"] == "complete" for r in rs),
                    early=sum(r["termination"] == "complete" and r["c600"] < 0.5 for r in rs),
                    cam={f: float(np.mean([c600(r, f) for r in rs])) for f in rs[0]["camera"]})
    lines.append("kind   planner           drift  C(600) [95% CI]        contacts [95% CI]     any  >=0.8 RMST80 "
                 "|d| end[m] dist  per100m  complete(<0.5)  camera travel/best (1.0 m)")
    for (kind, p, k), s in summary.items():
        lines.append(f"{kind:6s} {p:16s} {k:6.3f}  {fmt_ci(*s['c600'])}  {fmt_ci(*s['contacts'], digits=2)}  "
                     f"{s['any']:2d}  {s['hit80']:2d}   {s['rmst']:5.0f}  {s['drift_final']:6.3f}  {s['dist']:4.0f}  "
                     f"{s['rate']:6.2f}   {s['complete']:2d}({s['early']})   "
                     f"{s['cam']['travel_1.0']:.3f}/{s['cam']['greedy_1.0']:.3f}")
    lines.append("")
    tests = {}
    for kind in KINDS:
        for k in DRIFTS:
            a = cells(rows, kind=kind, planner="grid_adaptive", drift=k)
            b = cells(rows, kind=kind, planner="grid_fixed", drift=k)
            tests[f"{kind} drift {k:.3f} Grid adaptive-fixed C(600)"] = paired(a, b, f"drift|margin|{kind}|{k}", "c600")
    holm_family("margin under drift, C(600)", tests, lines)
    lines.append("Descriptive (uncorrected): contacts, adaptive - fixed, and each policy against its drift-free self")
    for kind in KINDS:
        for k in DRIFTS:
            a = cells(rows, kind=kind, planner="grid_adaptive", drift=k)
            b = cells(rows, kind=kind, planner="grid_fixed", drift=k)
            c = paired(a, b, f"drift|contacts|{kind}|{k}", "contacts")
            lines.append(f"  {kind} drift {k:.3f}: adaptive-fixed contacts {fmt_ci(c['mean'], c['lo'], c['hi'], 2, True)}")
        for i in INFL:
            for k in DRIFTS[1:]:
                a = cells(rows, kind=kind, planner=f"grid_{i}", drift=k)
                b = cells(rows, kind=kind, planner=f"grid_{i}", drift=0.0)
                c = paired(a, b, f"drift|self|{kind}|{i}|{k}|c600", "c600")
                n = paired(a, b, f"drift|self|{kind}|{i}|{k}|contacts", "contacts")
                lines.append(f"  {kind} grid_{i} drift {k:.3f} minus drift-free: C(600) "
                             f"{fmt_ci(c['mean'], c['lo'], c['hi'], 3, True)}, contacts {fmt_ci(n['mean'], n['lo'], n['hi'], 2, True)}")
    lines.append("Structures at the middle drift level (descriptive): adaptive-fixed C(600) and contacts")
    for kind in KINDS:
        for s in ("grid", "tree", "hybrid"):
            a = cells(rows, kind=kind, planner=f"{s}_adaptive", drift=MID_DRIFT)
            b = cells(rows, kind=kind, planner=f"{s}_fixed", drift=MID_DRIFT)
            if a and b:
                c = paired(a, b, f"drift|mid|{kind}|{s}|c600", "c600")
                n = paired(a, b, f"drift|mid|{kind}|{s}|contacts", "contacts")
                lines.append(f"  {kind} {s}: C(600) {fmt_ci(c['mean'], c['lo'], c['hi'], 3, True)}, contacts "
                             f"{fmt_ci(n['mean'], n['lo'], n['hi'], 2, True)}")
    lines.append("")
    camera = camera_block(rows, lines)
    write_table_drift(summary)
    plot_drift(rows, summary)
    return summary, tests, camera


def camera_block(rows, lines):
    """Camera-grade coverage of the six ablation planners without drift."""
    lines.append("Camera-grade coverage, drift-free reference (means over 12 vessels per family; C at 600 s)")
    out = {}
    for kind in KINDS:
        for s in ("grid", "tree", "hybrid"):
            for i in INFL:
                rs = cells(rows, kind=kind, planner=f"{s}_{i}", drift=0.0)
                v = {f: float(np.mean([c600(r, f) for r in rs])) for f in rs[0]["camera"]}
                out[kind, s, i] = v
                lines.append(f"  {kind:6s} {s}_{i:8s} proxy {v['proxy_1.0']:.3f}/{v['proxy_1.5']:.3f} travel "
                             f"{v['travel_1.0']:.3f}/{v['travel_1.5']:.3f} greedy {v['greedy_1.0']:.3f}/{v['greedy_1.5']:.3f}"
                             f"  greedy/proxy {v['greedy_1.0'] / v['proxy_1.0']:.2f}")
    diffs = {}
    for kind in KINDS:
        for s in ("grid", "tree", "hybrid"):
            a = cells(rows, kind=kind, planner=f"{s}_adaptive", drift=0.0)
            b = cells(rows, kind=kind, planner=f"{s}_fixed", drift=0.0)
            for f in ("proxy_1.0", "travel_1.0", "greedy_1.0", "proxy_1.5", "travel_1.5", "greedy_1.5"):
                diffs[kind, s, f] = paired(a, b, f"camera|margin|{kind}|{s}|{f}", value=lambda r, f=f: c600(r, f))
    tests = {f"{kind} {s} adaptive-fixed greedy camera C(600)": diffs[kind, s, "greedy_1.0"]
             for kind in KINDS for s in ("grid", "tree", "hybrid")}
    holm_family("margin under camera-grade scoring (greedy heading, 1.0 m)", tests, lines)
    lines.append("Descriptive (uncorrected): adaptive - fixed under each scoring")
    for (kind, s, f), t in diffs.items():
        lines.append(f"  {kind} {s} {f:11s} {fmt_ci(t['mean'], t['lo'], t['hi'], 3, True)}  +{t['pos']}/-{t['neg']}")
    lines.append("")
    write_table_camera(out, diffs)
    return out, diffs


def write_table_drift(summary):
    out = [r"\begin{tabular}{@{}rcccccccc@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Tanks (12 vessels)} & \multicolumn{4}{c}{Boilers (12 vessels)} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
           r"Drift & \multicolumn{2}{c}{$C(600)$} & \multicolumn{2}{c}{Contacts} "
           r"& \multicolumn{2}{c}{$C(600)$} & \multicolumn{2}{c}{Contacts} \\",
           r"{[cm/100\,m]} & F & A & F & A & F & A & F & A \\", r"\midrule"]
    for k in DRIFTS:
        vals = [f"{1000 * k:g}"]
        for kind in KINDS:
            f, a = summary[kind, "grid_fixed", k], summary[kind, "grid_adaptive", k]
            vals += [f"{f['c600'][0]:.2f}", f"{a['c600'][0]:.2f}", f"{f['contacts'][0]:.1f}", f"{a['contacts'][0]:.1f}"]
        out.append(" & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_drift.tex").write_text("\n".join(out) + "\n")


def write_table_camera(cam, diffs):
    out = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
           r" & & \multicolumn{3}{c}{Tanks (12 vessels)} & \multicolumn{3}{c}{Boilers (12 vessels)} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"Planner & Margin & Proxy & Travel & Best & Proxy & Travel & Best \\", r"\midrule"]
    for s in ("grid", "tree", "hybrid"):
        for i in INFL:
            vals = [NAME[s] if i == "fixed" else "", i]
            for kind in KINDS:
                v = cam[kind, s, i]
                vals += [f"{v['proxy_1.0']:.2f}", f"{v['travel_1.0']:.2f}", f"{v['greedy_1.0']:.2f}"]
            out.append(" & ".join(vals) + r" \\")
        vals = ["", r"$\Delta$"]
        for kind in KINDS:
            for f in ("proxy_1.0", "travel_1.0", "greedy_1.0"):
                t = diffs[kind, s, f]
                star = r"$^{\ast}$" if f == "greedy_1.0" and t.get("holm", 1.0) < 0.05 else ""
                m = t["mean"] if abs(t["mean"]) >= 0.005 else 0.0
                vals.append(("0.00" if m == 0.0 else f"{m:+.2f}") + star)
        out.append(" & ".join(vals) + r" \\")
        if s != "hybrid":
            out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_camera.tex").write_text("\n".join(out) + "\n")


def plot_drift(rows, summary):
    use_style()
    fig, axes = figure_grid(1, 4, width=WIDE, ratio=0.27)
    x = np.arange(len(DRIFTS))
    colors = {"grid_fixed": PALETTE["blue"], "grid_adaptive": PALETTE["red"]}
    names = {"grid_fixed": "Grid, fixed 0.25 m", "grid_adaptive": "Grid, adaptive (0.13 m minimum)"}
    for j, kind in enumerate(KINDS):
        for p in ("grid_fixed", "grid_adaptive"):
            for col, metric in enumerate(("c600", "contacts")):
                ax = axes[2 * j + col]
                m = np.array([summary[kind, p, k][metric] for k in DRIFTS])
                ax.fill_between(x, m[:, 1], m[:, 2], color=colors[p], alpha=0.18, lw=0)
                ax.plot(x, m[:, 0], color=colors[p], marker="o" if p == "grid_adaptive" else "s",
                        mfc=colors[p] if p == "grid_adaptive" else "white", ms=3, lw=1.0,
                        linestyle="-" if p == "grid_adaptive" else "--", label=names[p])
        axes[2 * j].set_title(f"{kind.capitalize()}s: coverage")
        axes[2 * j + 1].set_title(f"{kind.capitalize()}s: contacts")
        axes[2 * j].set_ylim(0, 1.0)
        axes[2 * j].set_ylabel("Coverage at 600 s")
        axes[2 * j + 1].set_ylabel("Contacts per mission")
    for ax in axes:
        ax.set_xticks(x, [f"{1000 * k:g}" for k in DRIFTS])
        ax.set_xlabel("Drift [cm per 100 m]")
    panel_labels(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save(fig, str(OUT / "drift"))


def main():
    lines = ["External-validity studies (figs/make_external.py)",
             "Intervals: 95% percentile bootstrap over vessels (10,000 resamples); p: exact two-sided sign-flip;",
             "Holm correction within each named family; everything else is descriptive.", ""]
    nbvp(lines)
    realscan(lines)
    drift(lines)
    (OUT / "report_external.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
