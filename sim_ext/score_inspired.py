"""SCORE-inspired SDF keep-out baseline (NOT the SCORE method; see notes).

Inspired by Kim & Kim, "SCORE: Shape-Conforming Regions for Flight in Enclosed, Degraded
Environments" (arXiv:2608.15289). What is reproduced from its description:
  * the keep-out is the level set of a signed distance field, {phi <= r_safe + delta},
    i.e. a HARD constraint, traversable iff estimated clearance > r_safe + delta;
  * delta is a split-conformal quantile of the one-sided clearance error
    A = max(0, phi_hat - phi) (estimated minus true clearance; over-estimating clearance
    is the unsafe direction), computed on the observed band (voxels the belief map marks free),
    on calibration vessels disjoint from every evaluation vessel;
    delta = the ceil((k+1)(1-alpha))-th smallest of k scores.
What is NOT reproduced: multi-sensor per-voxel fusion, label-free visibility (severity)
conditioning of delta, the MPC planner, and any guarantee (our scores are pooled voxels of final
belief maps, which are not exchangeable). There is no "narrow-passage relaxation" in SCORE's
description to reproduce: SCORE's remedy for sealed passages is the tighter non-convex shape.

Run from the repo root:  python -m sim_ext.score_inspired calibrate | evaluate [perc|track]
"""
from __future__ import annotations
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

from sim import planners as P
from sim import world as W
from sim import episode as E
from sim import mapping as M
from sim.benchmark import run_job

OUT = Path("results_ext")
CAL = {"tank": list(range(3000, 3012)), "boiler": list(range(4000, 4012))}
HELD = {"tank": list(range(1000, 1024)), "boiler": list(range(2000, 2024))}
ALPHA = 0.05
R_SAFE = W.R_DRONE


def calib_job(args):
    kind, seed = args
    last = {}
    class Rec(M.BeliefMap):
        def __init__(self, world):
            super().__init__(world); last["bm"] = self; last["w"] = world
    E.BeliefMap = Rec
    world = W.make_world(kind, seed)
    P.W_PEN = 3.0
    row = run_job(world, seed, "grid", "adaptive", False)
    bm, w = last["bm"], last["w"]
    bm.refresh()
    band = bm.known_free & ~w.occ
    a = np.maximum(0.0, bm.clear[band] - w.clear[band]).astype(np.float32)
    # subsample deterministically to keep memory small, keep exact quantile via sorted full array per mission
    return kind, seed, a, row["coverage"]


def calibrate():
    jobs = [(k, s) for k, ss in CAL.items() for s in ss]
    workers = int(os.environ.get("BENCH_WORKERS", 2))
    scores = {"tank": [], "boiler": []}; log = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(calib_job, j) for j in jobs]):
            kind, seed, a, cov = f.result(); scores[kind].append(a); log.append((kind, seed, len(a), cov))
            print("cal", kind, seed, len(a), flush=True)
    res = {}
    def q(arr):
        a = np.sort(np.concatenate(arr)); k = len(a)
        idx = math.ceil((k + 1) * (1 - ALPHA)) - 1
        return float(a[min(idx, k - 1)]), k, float(a.mean()), float((a > 0).mean())
    for kind in scores:
        res[kind] = q(scores[kind])
    res["pooled"] = q(scores["tank"] + scores["boiler"])
    out = {k: dict(delta=v[0], k=v[1], mean=v[2], frac_pos=v[3]) for k, v in res.items()}
    out["alpha"] = ALPHA; out["r_safe"] = R_SAFE; out["cal_seeds"] = CAL
    OUT.mkdir(exist_ok=True); (OUT / "score_calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def eval_job(args):
    kind, seed, rho, tag = args
    P.W_PEN = 0.0
    world = W.make_world(kind, seed)
    row = run_job(world, seed, "grid", "adaptive", False, rho_min=rho)
    row.update(ext_phase=tag, ext_rho=rho, ext_beta=0.0, connected_share=world.connected_share(rho))
    return row


def track_delta():
    """95% quantile of the 3-D tracking-error magnitude (per-axis std E.SIGMA), by Monte Carlo (fixed seed)."""
    rng = np.random.default_rng(20261214)
    n = np.linalg.norm(rng.normal(0.0, E.SIGMA, size=(2_000_000, 3)), axis=1)
    return float(np.quantile(n, 1 - ALPHA))


def evaluate(variant="perc"):
    cal = json.loads((OUT / "score_calibration.json").read_text())
    delta = cal["pooled"]["delta"]
    if variant == "track":
        dt = track_delta(); delta += dt
        print("tracking delta", dt)
    rho = R_SAFE + delta
    tag = "score" if variant == "perc" else "score_track"
    print("delta", delta, "rho", rho, flush=True)
    if not (R_SAFE <= rho < P.RHO_CONS):
        print(f"rho={rho:.3f} outside [r, 0.25): cannot be run as a uniform margin"); sys.exit(1)
    (OUT / f"{tag}_rho.json").write_text(json.dumps(dict(delta=delta, rho=rho)))
    path = OUT / f"{tag}.jsonl"; done = set()
    if path.exists():
        done = {(r["kind"], r["env_seed"]) for r in map(json.loads, path.read_text().splitlines())}
    jobs = [(k, s, rho, tag) for k, ss in HELD.items() for s in ss if (k, s) not in done]
    workers = int(os.environ.get("BENCH_WORKERS", 4)); t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex, path.open("a") as fh:
        for n, f in enumerate(as_completed([ex.submit(eval_job, j) for j in jobs]), 1):
            fh.write(json.dumps(f.result()) + "\n"); fh.flush(); print(n, len(jobs), int(time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate": calibrate()
    else: evaluate(sys.argv[2] if len(sys.argv) > 2 else "perc")
