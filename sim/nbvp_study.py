"""External baseline: NBVP (Bircher et al. 2016) on the 36 generated vessels of the ablation.

Run from the repository root with `python -m sim.nbvp_study`.  Flies NBVP as published (`nbvp`,
exploration gain) and with its occupied-voxel term enabled for not-yet-inspected surfaces
(`nbvpi`), each under the fixed and the adaptive clearance policy, on the same vessels, seeds,
sensing, execution model and budget as the 216-mission ablation.  It also re-flies the two Grid
policies on the 24 clean-air vessels; those 48 records must match the released ablation records
field for field, which checks that NBVP runs in the same harness that produced them.

Writes one RESULT line per mission, results/nbvp_study.jsonl and a FINGERPRINT line.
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
from . import nbvp as N
from . import world as W
from .benchmark import DUST_MFP, run_job
from .compare_runs import fingerprint

VESSELS = {"tank": 100, "boiler": 200}
N_CLEAN, N_DUST = 12, 6
NBVP_CONFIGS = [(s, i) for s in N.NBVP_STRUCTURES for i in ("fixed", "adaptive")]
CHECK_CONFIGS = [("grid", "fixed"), ("grid", "adaptive")]


def job(kind, env_seed, structure, inflation, dust):
    return run_job(W.make_world(kind, env_seed), env_seed, structure, inflation, dust)


def main():
    workers = int(os.environ.get("BENCH_WORKERS", max(1, (os.cpu_count() or 4) - 2)))
    jobs = []
    for kind, base in VESSELS.items():
        for k in range(N_CLEAN + N_DUST):
            dust = k >= N_CLEAN
            for s, i in NBVP_CONFIGS:
                jobs.append((kind, base + k, s, i, dust))
            if not dust:
                for s, i in CHECK_CONFIGS:
                    jobs.append((kind, base + k, s, i, dust))
    config = dict(study="nbvp_study", workers=workers, nbvp_configs=["_".join(c) for c in NBVP_CONFIGS],
                  check_configs=["_".join(c) for c in CHECK_CONFIGS], n_clean=N_CLEAN, n_dust=N_DUST,
                  extension_range=N.EXTENSION_RANGE, overshoot=N.OVERSHOOT, degressive=N.DEGRESSIVE,
                  gain_range=N.GAIN_RANGE, init_iters=N.INIT_ITERS, cutoff_iters=N.CUTOFF_ITERS,
                  budget=E.BUDGET, dust_mfp=DUST_MFP, missions=len(jobs), commit=os.environ.get("GIT_COMMIT"))
    print("CONFIG " + json.dumps(config), flush=True)
    results, start = [], time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, *a) for a in jobs]
        for n, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            results.append(row)
            print("RESULT " + json.dumps(row), flush=True)
            print(f"progress {n}/{len(jobs)} elapsed {time.monotonic() - start:.0f}s", file=sys.stderr, flush=True)
    results.sort(key=lambda r: (r["kind"], r["env_seed"], r["planner"]))
    Path("results").mkdir(exist_ok=True)
    Path("results/nbvp_study.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print("FINGERPRINT " + fingerprint(results), flush=True)
    print("SUMMARY (means over vessels; C(600) = coverage at the last sweep within 600 s)")
    for kind in VESSELS:
        for dust in (False, True):
            for p in sorted({r["planner"] for r in results}):
                rows = [r for r in results if r["kind"] == kind and r["dust"] == dust and r["planner"] == p]
                if rows:
                    print(f"{kind:6s} dust={int(dust)} {p:15s} n={len(rows):2d} C600 {mean(r['curve'][-1] for r in rows):.3f} "
                          f"contacts {mean(r['contacts'] for r in rows):5.2f} dist {mean(r['distance'] for r in rows):5.0f}")


if __name__ == "__main__":
    main()
