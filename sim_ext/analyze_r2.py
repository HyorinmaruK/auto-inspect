"""Round-5 analysis: FUEL-style baseline, sigma = 5 cm robustness, Holm for the SCORE-inspired contrasts.

Run from the repo root: python -m sim_ext.analyze_r2
Writes figs_ext/report_r2.txt, figs_ext/macros_r2.tex, figs_ext/table_fuel.tex.
Same statistics as sim_ext/analyze_ext.py (bootstrap over vessels, 10,000 resamples; sign-flip tests,
exact for n <= 20 and Monte Carlo with 200,000 sign vectors otherwise; Holm within stated families).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "figs")
from analysis import load, boot_mean, signflip_p, holm  # noqa: E402
sys.path.pop(0)

OUT = Path("figs_ext")
lines, M = [], {}
def say(s=""):
    print(s); lines.append(s)
def ld(p):
    return load(p) if Path(p).exists() else []
def sf_p(d):
    d = np.asarray(d, float)
    if len(d) <= 20:
        return signflip_p(d)
    rng = np.random.default_rng(20261214)
    s = rng.choice([-1.0, 1.0], size=(200_000, len(d)))
    return float(((np.abs(s @ d) >= abs(d.sum()) - 1e-12).sum() + 1) / (200_000 + 1))
def fmt(m, lo, hi, d=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"
def by_seed(rows, **kw):
    return {r["env_seed"]: r for r in rows if all(r.get(k) == v for k, v in kw.items())}
def pm(p):
    return f"={p:.2g}" if p >= 0.001 else "<0.001"

CLEAN = {"tank": set(range(100, 112)), "boiler": set(range(200, 212))}
HELD = {"tank": set(range(1000, 1024)), "boiler": set(range(2000, 2024))}
fu = ld("results_ext/fuel.jsonl")
ho = ld("results_ext/heldout.jsonl")
gf = ld("results_ext/gridfix.jsonl")
ref = [r for r in ld("results_ext/ref.jsonl") if abs((r.get("ext_rho") or 0) - 0.13) < 1e-9 and r.get("ext_beta") == 3.0]

def grid_rows(kind, vs, inf):
    if vs == "held":
        return by_seed(ho, kind=kind, inflation=inf)
    return by_seed(gf if inf == "fixed" else ref, kind=kind, inflation=inf)

def fuel_rows(kind, vs, inf):
    S = HELD[kind] if vs == "held" else CLEAN[kind]
    return {k: v for k, v in by_seed(fu, kind=kind, inflation=inf).items() if k in S}

table = []
if fu:
    say("FUEL-STYLE FRONTIER BASELINE (our reimplementation; sim_ext/fuel_style.py), clean air, sigma = 2.5 cm")
    say("Path length = distance flown in the 600 s budget (0.5 m/s, so at most 300 m).")
    # (A) margin effect within FUEL-style; Holm per endpoint over the 4 (vessel set x kind) contrasts
    recs = []
    for vs in ("orig", "held"):
        for kind in ("tank", "boiler"):
            f, a = fuel_rows(kind, vs, "fixed"), fuel_rows(kind, vs, "adaptive")
            ks = sorted(set(f) & set(a))
            if len(ks) < 6: continue
            out = {"vs": vs, "kind": kind, "n": len(ks)}
            for fld in ("c600", "contacts", "distance"):
                d = np.array([a[k][fld] - f[k][fld] for k in ks])
                out[fld] = (boot_mean([f[k][fld] for k in ks], f"fu f {fld}{vs}{kind}"),
                            boot_mean([a[k][fld] for k in ks], f"fu a {fld}{vs}{kind}"),
                            boot_mean(d, f"fu d {fld}{vs}{kind}"), sf_p(d))
            out["share"] = np.array([f[k]["connected_share"] for k in ks]) if "connected_share" in f[ks[0]] else None
            dc = np.array([a[k]["c600"] - f[k]["c600"] for k in ks])
            out["corr"] = float(np.corrcoef(out["share"], dc)[0, 1]) if out["share"] is not None and np.std(out["share"]) > 0 else float("nan")
            out["hit"] = (sum(f[k]["hit80"] for k in ks), sum(a[k]["hit80"] for k in ks))
            recs.append(out)
    for fld in ("c600", "contacts", "distance"):
        adj = holm([r[fld][3] for r in recs])
        for r, p in zip(recs, adj):
            r[fld + "_holm"] = p
    say("\n(A) adaptive minus fixed, FUEL-style (Holm over the 4 vessel-set x kind contrasts, per endpoint)")
    for r in recs:
        c, k, dd = r["c600"], r["contacts"], r["distance"]
        say(f"  {r['vs']:4s} {r['kind']:6s} n={r['n']}: C(600) fixed {fmt(*c[0])} adaptive {fmt(*c[1])} diff {fmt(*c[2], sign=True)} Holm p{pm(r['c600_holm'])}; "
            f"contacts {k[0][0]:.2f} -> {k[1][0]:.2f} diff {fmt(*k[2], d=2, sign=True)} Holm p{pm(r['contacts_holm'])}; "
            f"path {dd[0][0]:.0f} -> {dd[1][0]:.0f} m diff {fmt(*dd[2], d=1, sign=True)} Holm p{pm(r['distance_holm'])}; "
            f"reach0.8 {r['hit'][0]}->{r['hit'][1]}/{r['n']}; corr(share,dC)={r['corr']:.2f}")
        K = ("O" if r["vs"] == "orig" else "H") + r["kind"].capitalize()
        M.update({f"Fu{K}N": str(r["n"]), f"Fu{K}Cf": f"{c[0][0]:.2f}", f"Fu{K}Ca": f"{c[1][0]:.2f}",
                  f"Fu{K}D": f"{c[2][0]:+.3f}", f"Fu{K}Dlo": f"{c[2][1]:+.3f}", f"Fu{K}Dhi": f"{c[2][2]:+.3f}",
                  f"Fu{K}P": pm(r["c600_holm"]), f"Fu{K}Kf": f"{k[0][0]:.1f}", f"Fu{K}Ka": f"{k[1][0]:.1f}",
                  f"Fu{K}DK": f"{k[2][0]:+.1f}", f"Fu{K}DKlo": f"{k[2][1]:+.1f}", f"Fu{K}DKhi": f"{k[2][2]:+.1f}",
                  f"Fu{K}PK": pm(r["contacts_holm"]), f"Fu{K}Lf": f"{dd[0][0]:.0f}", f"Fu{K}La": f"{dd[1][0]:.0f}",
                  f"Fu{K}Corr": f"{r['corr']:.2f}"})
    # (B) structure: FUEL-style minus Grid at the same margin, same machine; Holm per endpoint over 8 contrasts
    srec = []
    for vs in ("orig", "held"):
        for kind in ("tank", "boiler"):
            for inf in ("fixed", "adaptive"):
                g, f = grid_rows(kind, vs, inf), fuel_rows(kind, vs, inf)
                ks = sorted(set(g) & set(f))
                if len(ks) < 6: continue
                o = {"vs": vs, "kind": kind, "inf": inf, "n": len(ks)}
                for fld in ("c600", "contacts", "distance"):
                    d = np.array([f[k][fld] - g[k][fld] for k in ks])
                    o[fld] = (np.mean([g[k][fld] for k in ks]), np.mean([f[k][fld] for k in ks]), boot_mean(d, f"st {fld}{vs}{kind}{inf}"), sf_p(d))
                o["wins"] = int(sum(f[k]["c600"] > g[k]["c600"] for k in ks))
                srec.append(o)
    for fld in ("c600", "contacts", "distance"):
        adj = holm([o[fld][3] for o in srec])
        for o, p in zip(srec, adj):
            o[fld + "_holm"] = p
    say("\n(B) FUEL-style minus Grid at the same margin (same-machine Grid; Holm over 8 contrasts per endpoint)")
    for o in srec:
        c, k, dd = o["c600"], o["contacts"], o["distance"]
        say(f"  {o['vs']:4s} {o['kind']:6s} {o['inf']:8s} n={o['n']}: C(600) Grid {c[0]:.3f} FUEL {c[1]:.3f} diff {fmt(*c[2], sign=True)} Holm p{pm(o['c600_holm'])} (FUEL higher in {o['wins']}/{o['n']}); "
            f"contacts {k[0]:.2f} vs {k[1]:.2f} diff {fmt(*k[2], d=2, sign=True)} Holm p{pm(o['contacts_holm'])}; path {dd[0]:.0f} vs {dd[1]:.0f} m Holm p{pm(o['distance_holm'])}")
        K = ("O" if o["vs"] == "orig" else "H") + o["kind"].capitalize() + o["inf"].capitalize()
        M.update({f"St{K}D": f"{c[2][0]:+.3f}", f"St{K}Dlo": f"{c[2][1]:+.3f}", f"St{K}Dhi": f"{c[2][2]:+.3f}", f"St{K}P": pm(o["c600_holm"]),
                  f"St{K}DK": f"{k[2][0]:+.1f}", f"St{K}PK": pm(o["contacts_holm"]), f"St{K}G": f"{c[0]:.2f}", f"St{K}F": f"{c[1]:.2f}"})
        table.append(o)
    # LaTeX table: per vessel set and kind, Grid/FUEL x fixed/adaptive C(600), contacts, path, plus margin diff for FUEL
    with open(OUT / "table_fuel.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}llrcccc@{}}\n\\toprule\n & & & \\multicolumn{2}{c}{$C(600)$} & \\multicolumn{2}{c}{Contacts / path [m]}\\\\\n"
                 "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nVessels & Planner & $n$ & fixed & adaptive & fixed & adaptive\\\\\n\\midrule\n")
        for vs, lab in (("orig", "Original"), ("held", "Held-out")):
            for kind in ("tank", "boiler"):
                for st in ("Grid", "FUEL-style"):
                    get = grid_rows if st == "Grid" else fuel_rows
                    f, a = get(kind, vs, "fixed"), get(kind, vs, "adaptive")
                    ks = sorted(set(f) & set(a) & set(fuel_rows(kind, vs, "fixed")) & set(grid_rows(kind, vs, "fixed")))
                    if not ks: continue
                    m = lambda D, fld: np.mean([D[k][fld] for k in ks])
                    name = f"{lab} {kind}s" if st == "Grid" else ""
                    stn = "\\pgrid{}" if st == "Grid" else "FUEL-style"
                    fh.write(f"{name} & {stn} & {len(ks)} & {m(f,'c600'):.2f} & {m(a,'c600'):.2f} & {m(f,'contacts'):.1f} / {m(f,'distance'):.0f} & {m(a,'contacts'):.1f} / {m(a,'distance'):.0f}\\\\\n")
            if vs == "orig": fh.write("\\midrule\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

# (C) sigma = 5 cm robustness on held-out vessels
nz = ld("results_ext/noise.jsonl")
if nz:
    say("\n(C) TRACKING NOISE sigma = 5 cm (held-out vessels; adaptive minus fixed; Holm over 4 contrasts per endpoint)")
    rr = []
    for st in ("grid", "fuel"):
        for kind in ("tank", "boiler"):
            f, a = by_seed(nz, kind=kind, structure=st, inflation="fixed"), by_seed(nz, kind=kind, structure=st, inflation="adaptive")
            ks = sorted(set(f) & set(a))
            if len(ks) < 6: continue
            dc = np.array([a[k]["c600"] - f[k]["c600"] for k in ks]); dk = np.array([a[k]["contacts"] - f[k]["contacts"] for k in ks])
            base = (ho + ld("results_ext/heldout_th.jsonl")) if st == "grid" else fu
            a25 = by_seed([r for r in base if r["structure"] == st], kind=kind, inflation="adaptive")
            k2 = sorted(set(a25) & set(a))
            dn = np.array([a[k]["contacts"] - a25[k]["contacts"] for k in k2])
            rr.append(dict(st=st, kind=kind, n=len(ks), cf=np.mean([f[k]["c600"] for k in ks]), ca=np.mean([a[k]["c600"] for k in ks]),
                           bdc=boot_mean(dc, f"nz dc{st}{kind}"), pc=sf_p(dc), kf=np.mean([f[k]["contacts"] for k in ks]),
                           ka=np.mean([a[k]["contacts"] for k in ks]), bdk=boot_mean(dk, f"nz dk{st}{kind}"), pk=sf_p(dk),
                           ka25=np.mean([a25[k]["contacts"] for k in k2]), bdn=boot_mean(dn, f"nz dn{st}{kind}")))
    for key in ("pc", "pk"):
        for r, p in zip(rr, holm([r[key] for r in rr])):
            r[key + "h"] = p
    for r in rr:
        say(f"  {r['st']:4s} {r['kind']:6s} n={r['n']}: C(600) fixed {r['cf']:.3f} adaptive {r['ca']:.3f} diff {fmt(*r['bdc'], sign=True)} Holm p{pm(r['pch'])}; "
            f"contacts fixed {r['kf']:.2f} adaptive {r['ka']:.2f} (diff {fmt(*r['bdk'], d=2, sign=True)} Holm p{pm(r['pkh'])}); "
            f"adaptive contacts at sigma 2.5 cm {r['ka25']:.2f} -> 5 cm {r['ka']:.2f}, diff {fmt(*r['bdn'], d=2, sign=True)}")
        K = ("G" if r["st"] == "grid" else "F") + r["kind"].capitalize()
        M.update({f"Nz{K}D": f"{r['bdc'][0]:+.3f}", f"Nz{K}Dlo": f"{r['bdc'][1]:+.3f}", f"Nz{K}Dhi": f"{r['bdc'][2]:+.3f}",
                  f"Nz{K}P": pm(r["pch"]), f"Nz{K}Kf": f"{r['kf']:.1f}", f"Nz{K}Ka": f"{r['ka']:.1f}", f"Nz{K}Kb": f"{r['ka25']:.1f}",
                  f"Nz{K}DN": f"{r['bdn'][0]:+.1f}", f"Nz{K}DNlo": f"{r['bdn'][1]:+.1f}", f"Nz{K}DNhi": f"{r['bdn'][2]:+.1f}"})

# (D) Holm over the SCORE-inspired contrasts against the adaptive policy
fam = []
for tag, fn in (("perc", "results_ext/score.jsonl"), ("track", "results_ext/score_track.jsonl")):
    sc = ld(fn)
    for kind in ("tank", "boiler"):
        q = by_seed(sc, kind=kind); a = by_seed(ho, kind=kind, inflation="adaptive")
        ks = sorted(set(q) & set(a))
        if len(ks) < 24: continue
        for fld in ("c600", "contacts"):
            d = np.array([q[k][fld] - a[k][fld] for k in ks])
            fam.append((tag, kind, fld, float(d.mean()), sf_p(d)))
if fam:
    adj = holm([x[4] for x in fam])
    say("\n(D) SCORE-INSPIRED vs adaptive policy: Holm over the 8 contrasts (2 variants x 2 kinds x {C(600), contacts})")
    for (tag, kind, fld, m, p), ph in zip(fam, adj):
        say(f"  {tag:5s} {kind:6s} {fld:8s} mean diff {m:+.3f} raw p={p:.3g} Holm p={ph:.3g}")
        M[f"ScH{tag.capitalize()}{kind.capitalize()}{'C' if fld == 'c600' else 'K'}"] = pm(ph)

with open(OUT / "macros_r2.tex", "w") as fh:
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\x{k}}}{{{v}}}\n")
(OUT / "report_r2.txt").write_text("\n".join(lines) + "\n")
