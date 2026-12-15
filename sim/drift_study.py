"""Localization drift and the camera's field of view, on the 24 clean generated vessels.

Run from the repository root with `python -m sim.drift_study`.

Three blocks, all on the clean-air vessels of the ablation (tank 100-111, boiler 200-211), with
the ablation's seeds, sensing, execution model and 600 s budget, and camera-grade coverage
scored in every mission (sim/episode.py, camera=True):

* reference: the six ablation configurations without drift.  Apart from the camera fields these
  are the released missions; the script checks them field for field against
  figs/episodes.jsonl and prints REFERENCE_CHECK.
* sweep: Grid under the fixed and the adaptive clearance policy with the pose estimate drifting
  as a 3-D random walk in distance flown, at DRIFTS m/sqrt(m) (per-axis standard deviation of
  2, 5, 10, 20 and 40 cm after 100 m flown).
* structures: Tree and Hybrid, both policies, at the middle drift level, to check that the drift
  response does not depend on the planner's search structure.

Drift draws come from their own stream (seed + 3), so at a given vessel the fixed and the
adaptive policy see the same drift per metre flown, and higher levels scale the same draws.

Writes one RESULT line per mission, results/drift_study.jsonl, a FINGERPRINT line and a summary.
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
from . import world as W
from .benchmark import PLANNERS, run_job
from .compare_runs import deterministic, fingerprint
from .camera import CAMERA_FIELDS

VESSELS = {"tank": 100, "boiler": 200}
N_CLEAN = 12
DRIFTS = (0.002, 0.005, 0.01, 0.02, 0.04)
MID_DRIFT = 0.01
RELEASED = Path(__file__).resolve().parent.parent / "figs" / "episodes.jsonl"


def job(kind, env_seed, structure, inflation, drift):
    r = run_job(W.make_world(kind, env_seed), env_seed, structure, inflation, False, drift=drift, camera=True)
    r["drift"] = drift
    return r


def reference_check(results):
    """Drift-free missions against the released ablation records (camera fields excluded)."""
    released = {}
    if RELEASED.exists():
        for line in RELEASED.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                released[(r["kind"], r["env_seed"], r["planner"])] = deterministic(r)
    n = same = 0
    bad = []
    for r in results:
        if r["drift"] != 0.0:
            continue
        k = (r["kind"], r["env_seed"], r["planner"])
        if k not in released:
            continue
        n += 1
        mine = {f: v for f, v in deterministic(r).items() if f not in CAMERA_FIELDS and f != "drift"}
        diff = sorted(f for f in set(mine) | set(released[k]) if mine.get(f) != released[k].get(f))
        if diff:
            bad.append((k, diff))
        else:
            same += 1
    return n, same, bad


def main():
    workers = int(os.environ.get("BENCH_WORKERS", max(1, (os.cpu_count() or 4) - 2)))
    seeds = [(kind, base + k) for kind, base in VESSELS.items() for k in range(N_CLEAN)]
    jobs = []
    for kind, seed in seeds:
        jobs += [(kind, seed, s, i, 0.0) for s, i in PLANNERS]
        jobs += [(kind, seed, "grid", i, d) for d in DRIFTS for i in ("fixed", "adaptive")]
        jobs += [(kind, seed, s, i, MID_DRIFT) for s in ("tree", "hybrid") for i in ("fixed", "adaptive")]
    jobs.sort(key=lambda a: a[2] == "grid")                  # slower structures first keeps the pool busy
    config = dict(study="drift_study", workers=workers, drifts=list(DRIFTS), mid_drift=MID_DRIFT,
                  vessels=[f"{k}{s}" for k, s in seeds], budget=E.BUDGET, ds=E.DS,
                  missions=len(jobs), commit=os.environ.get("GIT_COMMIT"))
    print("CONFIG " + json.dumps(config), flush=True)
    results, start = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, *a) for a in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            results.append(row)
            print("RESULT " + json.dumps(row), flush=True)
            print(f"progress {n}/{len(jobs)} elapsed {time.monotonic() - start:.0f}s", file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r["kind"], r["env_seed"], r["planner"], r["drift"]))
    Path("results").mkdir(exist_ok=True)
    Path("results/drift_study.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print("FINGERPRINT " + fingerprint(results), flush=True)
    n, same, bad = reference_check(results)
    print(f"REFERENCE_CHECK {same}/{n} drift-free missions identical to the released records", flush=True)
    for k, diff in bad[:10]:
        print(f"  differs: {k} {diff}", flush=True)
    print("SUMMARY (means over the 24 vessels; C600 = LiDAR-proxy coverage at 600 s, cam = camera-grade)")
    for p in sorted({r["planner"] for r in results}):
        for d in sorted({r["drift"] for r in results if r["planner"] == p}):
            rows = [r for r in results if r["planner"] == p and r["drift"] == d]
            print(f"{p:16s} drift {d:5.3f} n={len(rows):2d} C600 {mean(r['curve'][-1] for r in rows):.3f} "
                  f"cam {mean(r['coverage_cam'] for r in rows):.3f} greedy {mean(r['coverage_cam_greedy'] for r in rows):.3f} "
                  f"contacts {mean(r['contacts'] for r in rows):5.2f} "
                  f"dist {mean(r['distance'] for r in rows):5.0f}", flush=True)


if __name__ == "__main__":
    main()
