"""Analyse the new experiments in results_ext/ (see sim_ext/run_ext.py).

Run from the repo root: python -m sim_ext.analyze_ext
Writes figs_ext/report_ext.txt, figs_ext/table_ext.tex and figs_ext/macros_ext.tex.
Uses the released statistics helpers (figs/analysis.py). Exact sign-flip tests for
n <= 20; for larger n a Monte Carlo sign-flip test with 200,000 random sign vectors.
"""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "figs")
from analysis import load, boot_mean, signflip_p, holm, BUDGET  # noqa: E402
sys.path.pop(0)
from sim.compare_runs import deterministic  # noqa: E402

OUT = Path("figs_ext"); OUT.mkdir(exist_ok=True)
lines = []
def say(s=""):
    print(s); lines.append(s)

def sf_p(d):
    d = np.asarray(d, float)
    if len(d) <= 20:
        return signflip_p(d)
    rng = np.random.default_rng(20261214)
    s = rng.choice([-1.0, 1.0], size=(200_000, len(d)))
    return float(((np.abs(s @ d) >= abs(d.sum()) - 1e-12).sum() + 1) / (200_000 + 1))

def ld(p):
    return load(p) if Path(p).exists() else []

def pair(a, b, field):
    """a, b: dict seed->row; returns paired diffs b-a over common seeds."""
    ks = sorted(set(a) & set(b))
    return np.array([b[k][field] - a[k][field] for k in ks]), ks

def fmt(m, lo, hi, d=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"

ep = load("figs/episodes.jsonl"); sw = load("figs/clearance_sweep.jsonl")
M = {}  # macros for the paper

# ---- verify
def close(x, y, tol=1e-9):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k], tol) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(close(u, v, tol) for u, v in zip(x, y))
    if isinstance(x, float) or isinstance(y, float):
        try: return abs(x - y) <= tol * max(1.0, abs(x), abs(y))
        except TypeError: return False
    return x == y
ver = ld("results_ext/verify.jsonl")
if ver:
    ref = {(r["kind"], r["env_seed"], r["planner"]): r for r in ep}
    drop = {"wall", "dec_lat_med", "rep_lat_med", "rep_lat_p95", "vessel", "c600", "hit80", "rmst",
            "ext_phase", "ext_rho", "ext_beta", "connected_share"}
    exact = near = 0; div = []
    for r in ver:
        o = ref[(r["kind"], r["env_seed"], r["planner"])]
        a = {k: v for k, v in o.items() if k not in drop}; b = {k: v for k, v in r.items() if k not in drop}
        if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True): exact += 1
        elif close(a, b): near += 1
        else: div.append((r["kind"], r["env_seed"], r["planner"], r["c600"] - o["c600"], r["contacts"] - o["contacts"]))
    say(f"VERIFY: {len(ver)} re-flown released missions (Python 3.13.5 here; records made with 3.15.2): "
        f"{exact} bit-identical, {near} identical up to floating-point rounding (rel. 1e-9), {len(div)} diverged")
    for d in div: say(f"  diverged {d[0]} {d[1]} {d[2]}: dC(600) {d[3]:+.4f}, dContacts {d[4]:+d}")
    M["VerN"] = str(len(ver)); M["VerExact"] = str(exact + near); M["VerDiv"] = str(len(div))
    M["VerMaxDC"] = f"{max([abs(d[3]) for d in div], default=0):.4f}"

# ---- uniform margin and beta
uni = ld("results_ext/uniform.jsonl"); bet = ld("results_ext/beta.jsonl")
REF = ld("results_ext/ref.jsonl")
def swcell(kind, rho):
    """Adaptive beta=3 reference at rho_m=rho: same-platform rerun if complete, else the released sweep records."""
    loc = {r["env_seed"]: r for r in REF if r["kind"] == kind and abs(r["ext_rho"] - rho) < 1e-9}
    if len(loc) == 12:
        return loc
    return {r["env_seed"]: r for r in sw if r["kind"] == kind and abs(r["sigma"] - 0.025) < 1e-9 and abs(r["rho_min"] - rho) < 1e-9}
if REF:
    say(f"REFERENCE: {len(REF)} same-platform adaptive (beta=3) missions; used for the contrasts below where complete")
    for kind in ("tank", "boiler"):
        for rho in (0.13, 0.16, 0.19, 0.22):
            loc = {r["env_seed"]: r for r in REF if r["kind"] == kind and abs(r["ext_rho"] - rho) < 1e-9}
            rel = {r["env_seed"]: r for r in sw if r["kind"] == kind and abs(r["sigma"] - 0.025) < 1e-9 and abs(r["rho_min"] - rho) < 1e-9}
            ks = sorted(set(loc) & set(rel))
            if ks:
                dc = [loc[k]["c600"] - rel[k]["c600"] for k in ks]; dk = [loc[k]["contacts"] - rel[k]["contacts"] for k in ks]
                say(f"  platform drift {kind} {rho:.2f} (n={len(ks)}): mean dC {np.mean(dc):+.4f} (max |dC| {np.max(np.abs(dc)):.4f}), mean dContacts {np.mean(dk):+.2f}")
rows_tex = []
if uni:
    say("\nUNIFORM MARGIN (Grid, no clearance penalty, sigma = 2.5 cm, 12 clean-air vessels per family)")
    say("kind   rho   C(600) mean [95% CI]   contacts mean [CI]   conn.share | vs adaptive(rho_m=rho,beta=3): dC  dContacts | vs adaptive 0.13: dC")
    ps = []; recs = []
    for kind in ("tank", "boiler"):
        for rho in (0.13, 0.16, 0.19, 0.22):
            u = {r["env_seed"]: r for r in uni if r["kind"] == kind and abs(r["ext_rho"] - rho) < 1e-9}
            if len(u) < 12:
                continue
            c = boot_mean([u[k]["c600"] for k in sorted(u)], f"uni c {kind} {rho}")
            k_ = boot_mean([u[k]["contacts"] for k in sorted(u)], f"uni k {kind} {rho}")
            cs = np.mean([u[k]["connected_share"] for k in u])
            ad = swcell(kind, rho)
            dc, _ = pair(ad, u, "c600"); dk, _ = pair(ad, u, "contacts")
            bdc = boot_mean(dc, f"uni-ad c {kind} {rho}"); bdk = boot_mean(dk, f"uni-ad k {kind} {rho}")
            p1 = sf_p(dc); p2 = sf_p(dk); ps += [p1, p2]
            a13 = swcell(kind, 0.13); d13, _ = pair(a13, u, "c600"); b13 = boot_mean(d13, f"uni-a13 c {kind} {rho}")
            recs.append((kind, rho, c, k_, cs, bdc, bdk, p1, p2, b13))
    adj = holm(ps) if ps else []
    for i, (kind, rho, c, k_, cs, bdc, bdk, p1, p2, b13) in enumerate(recs):
        say(f"{kind:6s} {rho:.2f}  {fmt(*c)}   {fmt(*k_, d=2)}   {cs:.3f} | {fmt(*bdc, sign=True)} (Holm p={adj[2*i]:.3f})  {fmt(*bdk, d=2, sign=True)} (Holm p={adj[2*i+1]:.3f}) | {fmt(*b13, sign=True)}")
        rows_tex.append((kind, f"uniform {int(round(rho*100))}\\,cm", c, k_, bdc, bdk))
        L_ = 'ABCD'[[0.13,0.16,0.19,0.22].index(rho)]; K_ = kind.capitalize()
        ad_ = swcell(kind, rho); ak = boot_mean([ad_[k]["contacts"] for k in sorted(ad_)], f"ad k {kind} {rho}")
        ac = boot_mean([ad_[k]["c600"] for k in sorted(ad_)], f"ad c {kind} {rho}")
        M.update({f"Uni{K_}{L_}DC": f"{bdc[0]:+.3f}", f"Uni{K_}{L_}DClo": f"{bdc[1]:+.3f}", f"Uni{K_}{L_}DChi": f"{bdc[2]:+.3f}",
                  f"Uni{K_}{L_}DK": f"{bdk[0]:+.1f}", f"Uni{K_}{L_}DKlo": f"{bdk[1]:+.1f}", f"Uni{K_}{L_}DKhi": f"{bdk[2]:+.1f}",
                  f"Uni{K_}{L_}PC": f"{adj[2*i]:.3f}", f"Uni{K_}{L_}PK": f"{adj[2*i+1]:.3f}",
                  f"Ad{K_}{L_}K": f"{ak[0]:.2f}", f"Ad{K_}{L_}C": f"{ac[0]:.3f}"})
        M[f"Uni{kind.capitalize()}{'ABCD'[[0.13,0.16,0.19,0.22].index(rho)]}C"] = f"{c[0]:.3f}"
        M[f"Uni{kind.capitalize()}{'ABCD'[[0.13,0.16,0.19,0.22].index(rho)]}K"] = f"{k_[0]:.2f}"
    say("  (Holm family: the 16 uniform-vs-adaptive contrasts above, C(600) and contacts.)")
if bet:
    say("\nPENALTY WEIGHT beta = 10 vs beta = 3 (Grid adaptive, rho_m = 0.13, sigma = 2.5 cm)")
    for kind in ("tank", "boiler"):
        b = {r["env_seed"]: r for r in bet if r["kind"] == kind}
        if len(b) < 12: continue
        a = swcell(kind, 0.13)
        c = boot_mean([b[k]["c600"] for k in sorted(b)], f"b10 c {kind}"); k_ = boot_mean([b[k]["contacts"] for k in sorted(b)], f"b10 k {kind}")
        dc, _ = pair(a, b, "c600"); dk, _ = pair(a, b, "contacts")
        say(f"{kind:6s} beta=10: C(600) {fmt(*c)}  contacts {fmt(*k_, d=2)} | minus beta=3: dC {fmt(*boot_mean(dc, 'b10dc'+kind), sign=True)} p={sf_p(dc):.3f}  dContacts {fmt(*boot_mean(dk, 'b10dk'+kind), d=2, sign=True)} p={sf_p(dk):.3f}")
        rows_tex.append((kind, "adaptive 13\\,cm, $\\beta=10$", c, k_, boot_mean(dc, 'b10dc'+kind), boot_mean(dk, 'b10dk'+kind)))
        _bk = boot_mean(dk, 'b10dk'+kind); _bc = boot_mean(dc, 'b10dc'+kind); K_ = kind.capitalize()
        M.update({f"Beta{K_}DK": f"{_bk[0]:+.2f}", f"Beta{K_}DKlo": f"{_bk[1]:+.2f}", f"Beta{K_}DKhi": f"{_bk[2]:+.2f}",
                  f"Beta{K_}DC": f"{_bc[0]:+.3f}", f"Beta{K_}DClo": f"{_bc[1]:+.3f}", f"Beta{K_}DChi": f"{_bc[2]:+.3f}",
                  f"Beta{K_}PK": f"{sf_p(dk):.2f}", f"Beta{K_}PC": f"{sf_p(dc):.3f}"})
        M[f"Beta{kind.capitalize()}C"] = f"{c[0]:.3f}"; M[f"Beta{kind.capitalize()}K"] = f"{k_[0]:.2f}"

# ---- held-out vessels
ho = ld("results_ext/heldout.jsonl")
held_tex = []; held_all = []
if ho:
    say("\nHELD-OUT VESSELS (Grid, seeds never used in pilots or earlier studies; clean air; sigma = 2.5 cm)")
    ps = []; recs = []
    for kind in ("tank", "boiler"):
        f = {r["env_seed"]: r for r in ho if r["kind"] == kind and r["inflation"] == "fixed"}
        a = {r["env_seed"]: r for r in ho if r["kind"] == kind and r["inflation"] == "adaptive"}
        ks = sorted(set(f) & set(a))
        if len(ks) < 4: continue
        n = len(ks)
        cf = boot_mean([f[k]["c600"] for k in ks], f"ho cf {kind}"); ca = boot_mean([a[k]["c600"] for k in ks], f"ho ca {kind}")
        kf = np.mean([f[k]["contacts"] for k in ks]); ka = boot_mean([a[k]["contacts"] for k in ks], f"ho ka {kind}")
        dc = np.array([a[k]["c600"] - f[k]["c600"] for k in ks]); bdc = boot_mean(dc, f"ho dc {kind}"); p = sf_p(dc); ps.append(p)
        sh = np.array([f[k]["connected_share"] for k in ks])
        hit_f = sum(f[k]["hit80"] for k in ks); hit_a = sum(a[k]["hit80"] for k in ks)
        lo = sh <= 0.5
        sub = ""
        if lo.any() and (~lo).any():
            sub = f"; share<=0.5: n={lo.sum()} dC mean {dc[lo].mean():+.3f}; share>0.5: n={(~lo).sum()} dC mean {dc[~lo].mean():+.3f}"
        r_ = np.corrcoef(sh, dc)[0, 1]
        early = [k for k in ks if f[k]["flight_time"] < 60]
        say(f"  {kind}: fixed-margin missions ending before 60 s: {len(early)} (seeds {early}, C(600) {[round(f[k]['c600'],3) for k in early]})")
        M[f"Ho{kind.capitalize()}Early"] = str(len(early))
        recs.append((kind, n, cf, ca, kf, ka, bdc, p, sh, hit_f, hit_a, sub, r_))
    adj = holm(ps)
    for i, (kind, n, cf, ca, kf, ka, bdc, p, sh, hit_f, hit_a, sub, r_) in enumerate(recs):
        say(f"{kind:6s} n={n}: fixed C(600) {fmt(*cf)}, adaptive {fmt(*ca)}; adaptive-fixed {fmt(*bdc, sign=True)} (sign-flip p={p:.4g}, Holm p={adj[i]:.4g}); "
            f"contacts fixed {kf:.2f}, adaptive {fmt(*ka, d=2)}; reach 0.8: {hit_f}/{n} -> {hit_a}/{n}; fixed-margin connected share mean {sh.mean():.3f} (range {sh.min():.3f}-{sh.max():.3f}); corr(share, dC) = {r_:.2f}{sub}")
        K = kind.capitalize()
        M.update({f"Ho{K}N": str(n), f"Ho{K}Cf": f"{cf[0]:.2f}", f"Ho{K}Ca": f"{ca[0]:.2f}", f"Ho{K}D": f"{bdc[0]:+.3f}",
                  f"Ho{K}Dlo": f"{bdc[1]:+.3f}", f"Ho{K}Dhi": f"{bdc[2]:+.3f}", f"Ho{K}P": f"{adj[i]:.2g}",
                  f"Ho{K}Kf": f"{kf:.1f}", f"Ho{K}Ka": f"{ka[0]:.1f}", f"Ho{K}Share": f"{100*sh.mean():.0f}",
                  f"Ho{K}ShareLo": f"{100*sh.min():.0f}", f"Ho{K}ShareHi": f"{100*sh.max():.0f}", f"Ho{K}Corr": f"{r_:.2f}",
                  f"Ho{K}Hitf": str(hit_f), f"Ho{K}Hita": str(hit_a)})
        held_tex.append((kind, n, cf, ca, bdc, kf, ka, sh.mean()))

# ---- penalty under drift
dp = ld("results_ext/driftpen.jsonl")
if dp:
    say("\nPENALTY UNDER DRIFT (Grid, rho_m = 0.13, drift 5 cm per 100 m, beta = 0 vs 3)")
    for kind in ("tank", "boiler"):
        u = {r["env_seed"]: r for r in dp if r["kind"] == kind and r["ext_beta"] == 0.0}
        a = {r["env_seed"]: r for r in dp if r["kind"] == kind and r["ext_beta"] == 3.0}
        ks = sorted(set(u) & set(a))
        if len(ks) < 12: continue
        ku = boot_mean([u[k]["contacts"] for k in ks], "dpku"+kind); ka = boot_mean([a[k]["contacts"] for k in ks], "dpka"+kind)
        cu = boot_mean([u[k]["c600"] for k in ks], "dpcu"+kind); ca = boot_mean([a[k]["c600"] for k in ks], "dpca"+kind)
        dk = np.array([u[k]["contacts"] - a[k]["contacts"] for k in ks]); dc = np.array([u[k]["c600"] - a[k]["c600"] for k in ks])
        bk = boot_mean(dk, "dpdk"+kind); bc = boot_mean(dc, "dpdc"+kind)
        say(f"{kind:6s} n={len(ks)}: uniform contacts {fmt(*ku, d=2)}, adaptive {fmt(*ka, d=2)}, diff {fmt(*bk, d=2, sign=True)} p={sf_p(dk):.4f}; C(600) uniform {cu[0]:.3f}, adaptive {ca[0]:.3f}, diff {fmt(*bc, sign=True)} p={sf_p(dc):.3f}")
        K = kind.capitalize()
        M.update({f"Dp{K}Ku": f"{ku[0]:.1f}", f"Dp{K}Ka": f"{ka[0]:.1f}", f"Dp{K}DK": f"{bk[0]:+.1f}", f"Dp{K}DKlo": f"{bk[1]:+.1f}",
                  f"Dp{K}DKhi": f"{bk[2]:+.1f}", f"Dp{K}PK": f"{sf_p(dk):.4f}", f"Dp{K}DC": f"{bc[0]:+.3f}",
                  f"Dp{K}DClo": f"{bc[1]:+.3f}", f"Dp{K}DChi": f"{bc[2]:+.3f}"})

# ---- held-out, Tree and Hybrid
hth = ld("results_ext/heldout_th.jsonl")
if hth:
    say("\nHELD-OUT VESSELS, ALL STRUCTURES (same 48 vessels, clean air, sigma = 2.5 cm; Holm over the six adaptive-vs-fixed C(600) contrasts)")
    allho = ho + hth
    recs = []; ps = []
    for st in ("grid", "tree", "hybrid"):
        for kind in ("tank", "boiler"):
            f = {r["env_seed"]: r for r in allho if r["kind"] == kind and r["structure"] == st and r["inflation"] == "fixed"}
            a = {r["env_seed"]: r for r in allho if r["kind"] == kind and r["structure"] == st and r["inflation"] == "adaptive"}
            ks = sorted(set(f) & set(a))
            if len(ks) < 24: continue
            dc = np.array([a[k]["c600"] - f[k]["c600"] for k in ks]); p_ = sf_p(dc); ps.append(p_)
            recs.append((st, kind, ks, f, a, dc, p_))
    adj = holm(ps)
    for i, (st, kind, ks, f, a, dc, p_) in enumerate(recs):
        cf = boot_mean([f[k]["c600"] for k in ks], f"hth cf {st}{kind}"); ca = boot_mean([a[k]["c600"] for k in ks], f"hth ca {st}{kind}")
        bd = boot_mean(dc, f"hth dc {st}{kind}"); kf = np.mean([f[k]["contacts"] for k in ks]); ka = boot_mean([a[k]["contacts"] for k in ks], f"hth ka {st}{kind}")
        hf = sum(f[k]["hit80"] for k in ks); ha = sum(a[k]["hit80"] for k in ks)
        sh = np.array([f[k]["connected_share"] for k in ks]); r_ = np.corrcoef(sh, dc)[0, 1]
        npos = int((dc > 0).sum()); nneg = int((dc < 0).sum())
        say(f"{st:6s} {kind:6s} n={len(ks)}: fixed {fmt(*cf)}, adaptive {fmt(*ca)}; diff {fmt(*bd, sign=True)} (Holm p={adj[i]:.2g}); contacts fixed {kf:.2f}, adaptive {fmt(*ka, d=2)}; reach 0.8: {hf}/{len(ks)} -> {ha}/{len(ks)}; corr(share, dC) = {r_:.2f}; adaptive better in {npos}, worse in {nneg}")
        K = kind.capitalize(); S = st.capitalize()
        M.update({f"Hs{S}{K}Cf": f"{cf[0]:.2f}", f"Hs{S}{K}Ca": f"{ca[0]:.2f}", f"Hs{S}{K}D": f"{bd[0]:+.3f}", f"Hs{S}{K}Dlo": f"{bd[1]:+.3f}",
                  f"Hs{S}{K}Dhi": f"{bd[2]:+.3f}", f"Hs{S}{K}P": f"{adj[i]:.2g}", f"Hs{S}{K}Ka": f"{ka[0]:.1f}", f"Hs{S}{K}Hf": str(hf),
                  f"Hs{S}{K}Ha": str(ha), f"Hs{S}{K}Corr": f"{r_:.2f}"})
        held_all.append((st, kind, len(ks), cf, ca, bd, kf, ka[0]))

# ---- SCORE-inspired keep-out
for _lab, _fn, _pre in (("perception-only", "results_ext/score.jsonl", "Sc"), ("tracking-augmented", "results_ext/score_track.jsonl", "St")):
    sc = ld(_fn)
    if not sc: continue
    cal = json.load(open("results_ext/score_calibration.json"))
    say(f"\nSCORE-INSPIRED SDF KEEP-OUT [{_lab}] (Grid, hard keep-out at r + delta, beta = 0; delta from split-conformal one-sided clearance error, alpha = {cal['alpha']}, calibration vessels disjoint)")
    say("  calibration: " + "; ".join(f"{k}: delta={v['delta']:.3f} m (k={v['k']:.3g} voxels, mean error {v['mean']:.4f} m, {100*v['frac_pos']:.3f}% positive)" for k, v in cal.items() if isinstance(v, dict) and 'delta' in v))
    for kind in ("tank", "boiler"):
        q = {r["env_seed"]: r for r in sc if r["kind"] == kind}
        f = {r["env_seed"]: r for r in ho if r["kind"] == kind and r["inflation"] == "fixed"}
        a = {r["env_seed"]: r for r in ho if r["kind"] == kind and r["inflation"] == "adaptive"}
        ks = sorted(set(q) & set(f) & set(a))
        if len(ks) < 24: continue
        cq = boot_mean([q[k]["c600"] for k in ks], f"sc c {kind}"); kq = boot_mean([q[k]["contacts"] for k in ks], f"sc k {kind}")
        dA = np.array([q[k]["c600"] - a[k]["c600"] for k in ks]); dF = np.array([q[k]["c600"] - f[k]["c600"] for k in ks])
        kA = np.array([q[k]["contacts"] - a[k]["contacts"] for k in ks])
        bA = boot_mean(dA, f"sc dA {kind}"); bF = boot_mean(dF, f"sc dF {kind}"); bK = boot_mean(kA, f"sc dK {kind}")
        sh = np.mean([q[k]["connected_share"] for k in ks])
        say(f"{kind:6s} n={len(ks)}: keep-out C(600) {fmt(*cq)}, contacts {fmt(*kq, d=2)}, connected share {sh:.3f}; vs adaptive: dC {fmt(*bA, sign=True)} p={sf_p(dA):.3g}, dContacts {fmt(*bK, d=2, sign=True)} p={sf_p(kA):.3g}; vs fixed: dC {fmt(*bF, sign=True)} p={sf_p(dF):.3g}; reach 0.8 {sum(q[k]['hit80'] for k in ks)}/{len(ks)}")
        K = kind.capitalize()
        M.update({f"{_pre}{K}C": f"{cq[0]:.2f}", f"{_pre}{K}K": f"{kq[0]:.1f}", f"{_pre}{K}DA": f"{bA[0]:+.3f}", f"{_pre}{K}DAlo": f"{bA[1]:+.3f}", f"{_pre}{K}DAhi": f"{bA[2]:+.3f}",
                  f"{_pre}{K}DF": f"{bF[0]:+.3f}", f"{_pre}{K}DFlo": f"{bF[1]:+.3f}", f"{_pre}{K}DFhi": f"{bF[2]:+.3f}", f"{_pre}{K}Share": f"{100*sh:.0f}",
                  f"{_pre}{K}DK": f"{bK[0]:+.1f}", f"{_pre}{K}DKlo": f"{bK[1]:+.1f}", f"{_pre}{K}DKhi": f"{bK[2]:+.1f}"})
    if _pre == 'Sc':
        for k, v in cal.items():
            if isinstance(v, dict) and 'delta' in v: M[f"ScDelta{k.capitalize()}"] = f"{100*v['delta']:.1f}"
        M["ScRho"] = f"{100*(cal['r_safe']+cal['pooled']['delta']):.1f}"
    

if os.path.exists("results_ext/score_track_rho.json"):
    _tr = json.load(open("results_ext/score_track_rho.json")); M["StRho"] = f"{100*_tr['rho']:.1f}"; M["StDelta"] = f"{100*_tr['delta']:.1f}"

# ---- LaTeX outputs
with open(OUT / "table_ext.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}llccc@{}}\n\\toprule\n & Policy & $C(600)$ & Contacts & $\\Delta C(600)$ vs.\\ adaptive$^\\ddagger$ \\\\\n\\midrule\n")
    for kind in ("tank", "boiler"):
        rs = [r for r in rows_tex if r[0] == kind]
        for j, (_, name, c, k_, bdc, bdk) in enumerate(rs):
            lab = (f"\\multirow{{{len(rs)}}}{{*}}{{{'Tanks' if kind == 'tank' else 'Boilers'}}}" if j == 0 else "")
            fh.write(f"{lab} & {name} & {fmt(*c, d=2)} & {k_[0]:.2f} & {fmt(*bdc, sign=True)} \\\\\n")
        if kind == "tank" and rs: fh.write("\\midrule\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(OUT / "table_heldout.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrrcr@{}}\n\\toprule\n & $n$ & Share & $C_F$ & $C_A$ & $\\Delta C$ [95\\% CI] & Cont.\\ F/A \\\\\n\\midrule\n")
    for kind, n, cf, ca, bdc, kf, ka, sh in held_tex:
        fh.write(f"{'Tanks' if kind=='tank' else 'Boilers'} & {n} & {100*sh:.0f}\\% & {cf[0]:.2f} & {ca[0]:.2f} & {fmt(*bdc, d=2, sign=True)} & {kf:.1f} / {ka[0]:.1f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
if held_all:
    with open(OUT / "table_heldout_all.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}llrrrcr@{}}\n\\toprule\n & Planner & $n$ & $C_F$ & $C_A$ & $\\Delta C$ [95\\% CI] & Cont.\\ A\\\\\n\\midrule\n")
        for st, kind, n, cf, ca, bd, kf, ka in sorted(held_all, key=lambda t: (t[1] != 'tank', ['grid','tree','hybrid'].index(t[0]))):
            fh.write(f"{'Tanks' if kind=='tank' else 'Boilers'} & \\p{'grid' if st=='grid' else ('tree' if st=='tree' else 'hyb')}{{}} & {n} & {cf[0]:.2f} & {ca[0]:.2f} & {fmt(*bd, d=2, sign=True)} & {ka:.1f} \\\\\n")
            if st == "hybrid" and kind == "tank": fh.write("\\midrule\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
with open(OUT / "macros_ext.tex", "w") as fh:
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\x{k}}}{{{v}}}\n")
(OUT / "report_ext.txt").write_text("\n".join(lines) + "\n")
