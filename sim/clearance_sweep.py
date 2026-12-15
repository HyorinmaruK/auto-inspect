"""Grid sensitivity study on the original clean-air vessels.

Run from the repository root with `python -m sim.clearance_sweep`.
Writes one RESULT line per mission and results/clearance_sweep.jsonl.
BENCH_WORKERS controls the process count.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from . import episode as E
from . import planners as P
from . import world as W
from .benchmark import run_job
from .compare_runs import fingerprint

RADII = (P.RHO_MIN, 0.16, 0.19, 0.22, P.RHO_CONS)
NOISES = (0.0125, E.SIGMA, 0.05)
VESSELS = {"tank": range(100, 112), "boiler": range(200, 212)}


def job(kind, env_seed, rho_min, sigma):
    world = W.make_world(kind, env_seed)
    inflation = "fixed" if rho_min == P.RHO_CONS else "adaptive"
    row = run_job(world, env_seed, "grid", inflation, False, rho_min=rho_min, sigma=sigma)
    row.update(rho_min=rho_min, sigma=sigma, connected_share=world.connected_share(rho_min))
    return row


def main():
    workers = int(os.environ.get("BENCH_WORKERS", max(1, (os.cpu_count() or 4) - 2)))
    jobs = [(kind, seed, radius, sigma) for sigma in NOISES for radius in RADII
            for kind, seeds in VESSELS.items() for seed in seeds]
    config = dict(study="clearance_sweep", structure="grid", dust=False, workers=workers,
                  rho_min=RADII, rho_fixed=P.RHO_CONS, sigma=NOISES, phi=E.PHI,
                  budget=E.BUDGET, scan_every=E.SCAN_EVERY, speed=E.SPEED,
                  res=W.RES, r_drone=W.R_DRONE, penalty_weight=P.W_PEN,
                  vessel_seeds={kind: list(seeds) for kind, seeds in VESSELS.items()},
                  mission_seed_offset=10_000, missions=len(jobs), commit=os.environ.get("GIT_COMMIT"))
    print("CONFIG " + json.dumps(config), flush=True)

    results = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, *args) for args in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            results.append(row)
            print("RESULT " + json.dumps(row), flush=True)
            print(f"progress {n}/{len(jobs)} elapsed {time.monotonic() - start:.0f}s",
                  file=sys.stderr, flush=True)

    results.sort(key=lambda r: (r["kind"], r["env_seed"], r["sigma"], r["rho_min"]))
    path = Path("results/clearance_sweep.jsonl")
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in results))
    print("FINGERPRINT " + fingerprint(results), flush=True)
    print("SUMMARY (means over vessels; coverage at 600 s; contacts through mission end)")
    print("kind    sigma[m] radius[m]  n   C(600) contacts  reach80   RMST80[s] connected")
    for kind in VESSELS:
        for sigma in NOISES:
            for radius in RADII:
                rows = [r for r in results if (r["kind"], r["sigma"], r["rho_min"]) == (kind, sigma, radius)]
                reached = [r["t80"] for r in rows if r["t80"] is not None and r["t80"] <= E.BUDGET]
                rmst = (sum(reached) + E.BUDGET * (len(rows) - len(reached))) / len(rows)
                print(f"{kind:6s}   {sigma:.4f}      {radius:.2f}  {len(rows):2d}    "
                      f"{mean(r['curve'][-1] for r in rows):.3f}     {mean(r['contacts'] for r in rows):5.2f} "
                      f"    {len(reached):2d}     {rmst:7.1f}    {mean(r['connected_share'] for r in rows):.3f}")


if __name__ == "__main__":
    main()
