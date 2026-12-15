"""Real ballast-tank geometry: all planners, both clearance policies, and the real flights.

Run from the repository root with `python -m sim.realscan_study`.

Worlds are the three sections in data/realscan reconstructed from RMF-Owl flights in the NTNU
ballast water tank dataset (tools/build_realscan.py): FPSO2 double bottom (manholes down to
0.7 x 0.5 m), oil-tanker side tank (0.8 x 0.6 and 1.2 x 0.6 m) and FPSO1 side tank.  The primary
("calibrated") builds use the occupancy threshold that reproduces the documented manhole size;
the "_std" builds use the OctoMap-default threshold, which narrows openings by one to two voxels.

Per primary section and replicate (REPS sensing/tracking/planner seeds; the specular field is
also re-drawn per replicate): the five structures (grid, tree, hybrid, nbvp, nbvpi) under the
fixed and the adaptive policy, and a replay of the real logged flight (sim/replay.py).
Per standard build and replicate: Grid under both policies and the replay, as a sensitivity check.
Same sensing, execution model and 600 s budget as the generated-vessel studies.  Every mission
also scores camera-grade coverage of RMF-Owl's 85 x 64 degree camera under two heading policies
(along travel, greedy); the replay additionally scores it with the real camera's logged attitude.

Writes one RESULT line per mission, results/realscan_study.jsonl and a FINGERPRINT line.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import numpy as np

from . import episode as E
from . import world as W
from .compare_runs import fingerprint
from .replay import replay_flight

PRIMARY = ("fpso2_db", "ot_side", "fpso1_side")
REPS = 4
STRUCTURES = ("grid", "tree", "hybrid", "nbvp", "nbvpi")
SEED_BASE = 20_000


def mission_seed(rep):
    return SEED_BASE + 100 * rep


def job(name, rep, structure, inflation):
    world = W.load_realscan(name, seed=rep)
    t0 = time.perf_counter()
    if structure == "real":
        d = np.load(W.REALSCAN_DIR / f"{name}.npz")
        r = replay_flight(world, d["traj_t"], d["traj"], mission_seed(rep), cam_q=d["cam_q"])
    else:
        r = E.run_episode(world, structure, inflation, seed=mission_seed(rep), camera=True)
    r.update(kind=world.kind, world=name, build="standard" if name.endswith("_std") else "calibrated",
             env_seed=rep, rep=rep, dust=False, wall=time.perf_counter() - t0,
             n_target=int(world.target.sum()), env_params=world.params)
    return r


def main():
    workers = int(os.environ.get("BENCH_WORKERS", max(1, (os.cpu_count() or 4) - 2)))
    jobs = []
    for name in PRIMARY:                       # largest section first keeps the pool busy
        for rep in range(REPS):
            jobs += [(name, rep, s, i) for s in STRUCTURES for i in ("fixed", "adaptive")]
            jobs.append((name, rep, "real", "none"))
    for name in PRIMARY:
        for rep in range(REPS):
            jobs += [(f"{name}_std", rep, "grid", i) for i in ("fixed", "adaptive")]
            jobs.append((f"{name}_std", rep, "real", "none"))
    config = dict(study="realscan_study", workers=workers, worlds=list(PRIMARY), reps=REPS,
                  structures=list(STRUCTURES), seed_base=SEED_BASE, budget=E.BUDGET,
                  specular=W.REALSCAN_SPECULAR, missions=len(jobs), commit=os.environ.get("GIT_COMMIT"))
    print("CONFIG " + json.dumps(config), flush=True)
    results, start = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, *a) for a in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            results.append(row)
            print("RESULT " + json.dumps(row), flush=True)
            print(f"progress {n}/{len(jobs)} elapsed {time.monotonic() - start:.0f}s", file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r["world"], r["rep"], r["planner"]))
    Path("results").mkdir(exist_ok=True)
    Path("results/realscan_study.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print("FINGERPRINT " + fingerprint(results), flush=True)
    print("SUMMARY (means over replicates; C(600) = coverage at the last sweep within 600 s)")
    for name in sorted({r["world"] for r in results}):
        for p in sorted({r["planner"] for r in results if r["world"] == name}):
            rows = [r for r in results if r["world"] == name and r["planner"] == p]
            print(f"{name:16s} {p:16s} n={len(rows)} C600 {mean(r['curve'][-1] for r in rows):.3f} "
                  f"cam {mean(r['coverage_cam'] for r in rows):.3f} greedy {mean(r['coverage_cam_greedy'] for r in rows):.3f} "
                  f"contacts {mean(r['contacts'] for r in rows):5.2f} dist {mean(r['distance'] for r in rows):5.0f} "
                  f"term {sorted({r['termination'] for r in rows})}")


if __name__ == "__main__":
    main()
