"""Benchmark: 6 planners x procedurally generated tank / boiler interiors.

Prints the effective configuration, one `RESULT {json}` line per episode, a
FINGERPRINT line (SHA-256 of the deterministic fields, see compare_runs.py) and a
summary table; records are also written, sorted, to results/episodes.jsonl.
Environment variables:
  BENCH_N_CLEAN   clean-air environments per vessel kind   (default 12)
  BENCH_N_DUST    dust/steam environments per vessel kind  (default 6)
  BENCH_WORKERS   worker processes                         (default cpu_count - 2)
  BENCH_PLANNERS  comma list of structure_inflation        (default all six)
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import episode as E
from . import planners as P
from . import world as W
from . import mapping as M
from .compare_runs import fingerprint

DUST_MFP = 20.0  # mean free path of backscatter in dust/steam trials [m]

STRUCTURES = ("grid", "tree", "hybrid")
PLANNERS = [(s, i) for s in STRUCTURES for i in ("fixed", "adaptive")]


def job(args):
    kind, env_seed, structure, inflation, dust = args
    world = W.make_world(kind, env_seed)
    return run_job(world, env_seed, structure, inflation, dust)


def run_job(world, env_seed, structure, inflation, dust, **episode_options):
    t0 = time.perf_counter()
    r = E.run_episode(world, structure, inflation, seed=10_000 + env_seed,
                      dust_mfp=(DUST_MFP if dust else None), **episode_options)
    r.update(kind=world.kind, env_seed=env_seed, dust=dust, wall=time.perf_counter() - t0,
             n_target=int(world.target.sum()), env_params=world.params)
    return r


def main():
    n_clean = int(os.environ.get("BENCH_N_CLEAN", 12))
    n_dust = int(os.environ.get("BENCH_N_DUST", 6))
    workers = int(os.environ.get("BENCH_WORKERS", max(1, (os.cpu_count() or 4) - 2)))
    sel = os.environ.get("BENCH_PLANNERS")
    planners = [tuple(p.split("_")) for p in sel.split(",")] if sel else PLANNERS
    cfg = dict(n_clean=n_clean, n_dust=n_dust, workers=workers, planners=["_".join(p) for p in planners],
               RES=W.RES, R_DRONE=W.R_DRONE, D_INSP=W.D_INSP, RHO_CONS=P.RHO_CONS, RHO_MIN=P.RHO_MIN,
               W_PEN=P.W_PEN, LAMBDA=P.LAMBDA, G_MIN=P.G_MIN, LOCAL_BOX=P.LOCAL_BOX,
               SPEED=E.SPEED, SCAN_EVERY=E.SCAN_EVERY, SIGMA=E.SIGMA, PHI=E.PHI, BUDGET=E.BUDGET,
               dust_mfp=DUST_MFP, L_OCC=M.L_OCC, R_MIN=M.R_MIN, COS_INSP=W.COS_INSP, commit=os.environ.get("GIT_COMMIT"))
    print("CONFIG " + json.dumps(cfg), flush=True)
    jobs = []
    for kind, base in (("tank", 100), ("boiler", 200)):
        for k in range(n_clean + n_dust):
            for s, i in planners:
                jobs.append((kind, base + k, s, i, k >= n_clean))
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print("RESULT " + json.dumps(r), flush=True)
            print(f"progress {n}/{len(jobs)} elapsed {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r["kind"], r["env_seed"], r["planner"]))
    os.makedirs("results", exist_ok=True)
    with open("results/episodes.jsonl", "w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    # Deterministic fields only (timings excluded): equal across runs of the same code.
    print("FINGERPRINT " + fingerprint(results), flush=True)
    summarize(results)


def summarize(results):
    def fmt(x):
        return "  -  " if x is None else f"{x:6.3f}"
    print(f"\nSUMMARY (means over environments; rmst80 = mean time to 0.8 coverage, "
          f"missions that never reach it counted as the {E.BUDGET:.0f} s budget)")
    hdr = f"{'cond':12s} {'planner':18s} {'n':>3s} {'cov':>6s} {'auc':>6s} {'rmst80':>7s} {'reach80':>7s} {'contacts':>8s} {'ep_w_contact':>12s} {'rep_ms':>7s} {'dist[m]':>7s}"
    print(hdr)
    for cond in ("tank/clean", "tank/dust", "boiler/clean", "boiler/dust", "all"):
        for p in sorted({r["planner"] for r in results}, key=lambda s: list(STRUCTURES).index(s.split("_")[0]) * 2 + (s.endswith("adaptive"))):
            rs = [r for r in results if r["planner"] == p and (cond == "all" or (
                r["kind"] == cond.split("/")[0] and r["dust"] == (cond.split("/")[1] == "dust")))]
            if not rs:
                continue
            t80 = [r["t80"] if r["t80"] is not None else E.BUDGET for r in rs]
            rl = [r["rep_lat_med"] for r in rs if r["rep_lat_med"] is not None]
            print(f"{cond:12s} {p:18s} {len(rs):3d} {np.mean([r['coverage'] for r in rs]):6.3f} "
                  f"{np.mean([r['auc'] for r in rs]):6.3f} {np.mean(t80):7.1f} "
                  f"{np.mean([r['t80'] is not None for r in rs]):7.2f} {np.mean([r['contacts'] for r in rs]):8.2f} "
                  f"{np.mean([r['contacts'] > 0 for r in rs]):12.2f} {1000 * np.median(rl) if rl else float('nan'):7.1f} "
                  f"{np.mean([r['distance'] for r in rs]):7.1f}")


if __name__ == "__main__":
    main()
