"""Statistics for the planner ablation (shared by make_tables.py and make_figures.py).

Units and pairing.  The independent unit is the vessel.  All six planners fly every
vessel with the same tracking-noise and sensing seeds, so comparisons between
planners are paired per vessel.

Time to 0.8 coverage is a right-censored quantity: a mission that never reaches 0.8
within the 600 s budget (it plateaus, or it stops because nothing informative is
left within reach) has no t80.  We therefore report (i) how many vessels reach 0.8
and (ii) the restricted mean time to 0.8 coverage, RMST = mean over vessels of
min(t80, 600 s), with non-reaching missions counted as 600 s.  Differences of RMST are
differences of means of a bounded variable, so a paired bootstrap interval is valid;
we do not condition on both planners reaching 0.8 (that would discard exactly the
vessels in which the planners differ most).

Intervals are 95% percentile bootstrap intervals over vessels (10,000 resamples,
seeded per contrast).  P-values are exact two-sided sign-flip permutation tests of the
paired differences.  Holm correction is applied only within the families named in
make_tables.py; every other interval is descriptive and uncorrected.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

BUDGET = 600.0
STRUCT = ("grid", "tree", "hybrid")
INFL = ("fixed", "adaptive")
KINDS = ("tank", "boiler")
N_BOOT = 10_000
SEED = 20261118
LEGACY = {"astar": "grid", "rrt": "tree"}  # records from commit 167938f


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = LEGACY.get(r["structure"], r["structure"])
            r["structure"], r["planner"] = s, f'{s}_{r["inflation"]}'
            r["vessel"] = (r["kind"], r["env_seed"])
            r["c600"] = r["curve"][-1]  # coverage at the last sweep at or before 600 s
            r["hit80"] = r["t80"] is not None and r["t80"] <= BUDGET
            r["rmst"] = r["t80"] if r["hit80"] else BUDGET
            rows.append(r)
    return rows


def cell(rows, kind, dust, planner):
    return sorted((r for r in rows if r["kind"] == kind and r["dust"] == dust and r["planner"] == planner),
                  key=lambda r: r["env_seed"])


def vec(rows, kind, dust, planner, field):
    return np.array([r[field] for r in cell(rows, kind, dust, planner)], float)


def _rng(label):
    return np.random.default_rng([SEED, zlib.crc32(label.encode())])


def boot_mean(x, label):
    """Mean and 95% percentile-bootstrap interval of x over vessels."""
    x = np.asarray(x, float)
    idx = _rng(label).integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_band(runs, label):
    """Per-column mean and bootstrap band of a (vessels x time) array."""
    runs = np.asarray(runs, float)
    idx = _rng(label).integers(0, runs.shape[0], size=(N_BOOT, runs.shape[0]))
    m = runs[idx].mean(axis=1)  # (N_BOOT, time)
    return runs.mean(axis=0), np.percentile(m, 2.5, axis=0), np.percentile(m, 97.5, axis=0)


def signflip_p(d):
    """Exact two-sided sign-flip permutation p-value of mean(d) = 0 (n <= 20)."""
    d = np.asarray(d, float)
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
    return float((np.abs(signs @ d) >= abs(d.sum()) - 1e-12).mean())


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


METRICS = {"c600": "C(600)", "auc": "mean C", "rmst": "RMST80 [s]", "contacts": "contacts"}


def paired(rows, kind, a, b, field, dust=False):
    """Paired difference a - b of `field` over vessels: mean, CI, raw p, discordant counts."""
    ra, rb = cell(rows, kind, dust, a), cell(rows, kind, dust, b)
    assert [r["env_seed"] for r in ra] == [r["env_seed"] for r in rb]
    d = np.array([x[field] - y[field] for x, y in zip(ra, rb)], float)
    m, lo, hi = boot_mean(d, f"{kind}|{dust}|{a}|{b}|{field}")
    return dict(mean=m, lo=lo, hi=hi, p=signflip_p(d), n=len(d),
                pos=int((d > 0).sum()), neg=int((d < 0).sum()), zero=int((d == 0).sum()))


def rel_reduction(rows, kind, base, new, dust=False):
    """Relative reduction of RMST80 of `new` versus `base`: 1 - mean(new)/mean(base), bootstrap CI."""
    xb = vec(rows, kind, dust, base, "rmst")
    xn = vec(rows, kind, dust, new, "rmst")
    idx = _rng(f"rel|{kind}|{dust}|{base}|{new}").integers(0, len(xb), size=(N_BOOT, len(xb)))
    red = 1.0 - xn[idx].mean(axis=1) / xb[idx].mean(axis=1)
    return float(1.0 - xn.mean() / xb.mean()), float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5))


def median_latency(rs, field):
    v = [r[field] for r in rs if r[field] is not None]
    return (1000.0 * float(np.median(v)) if v else float("nan")), len(v)
