"""New experiments for the Dec 2026 revision (do not modify sim/).

Run from the repo root:  python -m sim_ext.run_ext [phase ...]
Phases (default: all, in this order):
  verify   - re-fly 36 released ablation missions (tank 100,101,112; boiler 200,201,212;
             all six planners) to check the released records reproduce on this machine.
  uniform  - Grid with a UNIFORM small margin (traversable iff clearance >= rho, no clearance
             penalty; beta = 0) at rho in {0.13,0.16,0.19,0.22} m on the 24 clean-air vessels,
             sigma = 2.5 cm.  Asks whether the adaptive policy's penalty matters, or whether a
             uniformly smaller inflation does the same.
  beta     - Grid adaptive (rho_m = 0.13 m) with penalty weight beta = 10 (paper uses 3).
  ref      - Grid adaptive (beta = 3) at rho_m in {0.13,...,0.22} on the 24 clean-air vessels, re-flown on THIS
             machine so uniform/beta contrasts are not confounded by cross-platform floating-point drift.
  driftpen - Grid adaptive rho_m = 0.13 with beta in {0, 3} under drift kappa = 0.005 m/sqrt(m), 24 clean-air vessels.
  heldout_th - Tree and Hybrid, fixed and adaptive, on the same 48 held-out vessels as 'heldout'.
  fuel     - FUEL-style frontier baseline (our reimplementation), fixed and adaptive, on the 24 original
             clean-air vessels and the 48 held-out vessels.
  gridfix  - Grid fixed on the 24 original clean-air vessels, re-flown on this machine.
  noise    - sigma = 5 cm tracking noise, Grid and FUEL-style, both margins, 48 held-out vessels.
  heldout  - Grid fixed and adaptive on 24 NEW clean-air tanks (seeds 1000-1023) and 24 new
             boilers (2000-2023) never used in pilots: held-out replication of the primary contrast.
Each finished mission is appended to results_ext/<phase>.jsonl at once; a restart skips done jobs.
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sim import planners as P
from sim import world as W
from sim import episode as E
from sim.benchmark import run_job
from sim_ext.fuel_style import install as _install_fuel

_install_fuel()   # adds structure 'fuel' (FUEL-style frontier baseline) without modifying sim/

OUT = Path("results_ext")
CLEAN = {"tank": list(range(100, 112)), "boiler": list(range(200, 212))}
HELD = {"tank": list(range(1000, 1024)), "boiler": list(range(2000, 2024))}


def jobs_for(phase):
    J = []
    if phase == "verify":
        for kind, seeds in (("tank", (100, 101, 112)), ("boiler", (200, 201, 212))):
            for s in seeds:
                for st in ("grid", "tree", "hybrid"):
                    for inf in ("fixed", "adaptive"):
                        J.append(dict(phase=phase, kind=kind, seed=s, structure=st, inflation=inf,
                                      dust=(s % 100) >= 12, rho=None, beta=P.W_PEN))
    elif phase == "uniform":
        for kind, seeds in CLEAN.items():
            for s in seeds:
                for rho in (0.13, 0.16, 0.19, 0.22):
                    J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation="adaptive",
                                  dust=False, rho=rho, beta=0.0))
    elif phase == "beta":
        for kind, seeds in CLEAN.items():
            for s in seeds:
                J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation="adaptive",
                              dust=False, rho=0.13, beta=10.0))
    elif phase == "ref":
        # same-platform reference for the uniform/beta contrasts: Grid adaptive, beta = 3, rho_m in {0.13,...,0.22}
        for kind, seeds in CLEAN.items():
            for s in seeds:
                for rho in (0.13, 0.16, 0.19, 0.22):
                    J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation="adaptive",
                                  dust=False, rho=rho, beta=3.0))
    elif phase == "driftpen":
        # does the penalty still cut contacts under localization drift? kappa = 0.005 m/sqrt(m) (5 cm per 100 m)
        for kind, seeds in CLEAN.items():
            for s in seeds:
                for beta in (0.0, 3.0):
                    J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation="adaptive",
                                  dust=False, rho=0.13, beta=beta, drift=0.005))
    elif phase == "heldout_th":
        for kind, seeds in HELD.items():
            for s in seeds:
                for st in ("tree", "hybrid"):
                    for inf in ("fixed", "adaptive"):
                        J.append(dict(phase=phase, kind=kind, seed=s, structure=st, inflation=inf,
                                      dust=False, rho=None, beta=P.W_PEN))
    elif phase == "fuel":
        # FUEL-style frontier baseline (sim_ext/fuel_style.py), both margins, original clean-air and held-out vessels
        for kind in ("tank", "boiler"):
            for s in CLEAN[kind] + HELD[kind]:
                for inf in ("fixed", "adaptive"):
                    J.append(dict(phase=phase, kind=kind, seed=s, structure="fuel", inflation=inf,
                                  dust=False, rho=None, beta=P.W_PEN))
    elif phase == "gridfix":
        # same-platform Grid fixed on the original clean-air vessels (the adaptive reference is in 'ref')
        for kind, seeds in CLEAN.items():
            for s in seeds:
                J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation="fixed",
                              dust=False, rho=None, beta=P.W_PEN))
    elif phase == "noise":
        # robustness: doubled tracking noise sigma = 5 cm on the held-out vessels, Grid and FUEL-style, both margins
        for kind, seeds in HELD.items():
            for s in seeds:
                for st in ("grid", "fuel"):
                    for inf in ("fixed", "adaptive"):
                        J.append(dict(phase=phase, kind=kind, seed=s, structure=st, inflation=inf,
                                      dust=False, rho=None, beta=P.W_PEN, sigma=0.05))
    elif phase == "heldout":
        for kind, seeds in HELD.items():
            for s in seeds:
                for inf in ("fixed", "adaptive"):
                    J.append(dict(phase=phase, kind=kind, seed=s, structure="grid", inflation=inf,
                                  dust=False, rho=None, beta=P.W_PEN))
    return J


def key(j):
    return (j["kind"], j["seed"], j["structure"], j["inflation"], j["rho"], j["beta"])


def run(j):
    P.W_PEN = j["beta"]  # module global read at call time by the planners
    world = W.make_world(j["kind"], j["seed"])
    opts = {} if j["rho"] is None else {"rho_min": j["rho"]}
    if j.get("drift"):
        opts["drift"] = j["drift"]
    if j.get("sigma") is not None:
        opts["sigma"] = j["sigma"]
    row = run_job(world, j["seed"], j["structure"], j["inflation"], j["dust"], **opts)
    row.update(ext_phase=j["phase"], ext_rho=j["rho"], ext_beta=j["beta"], ext_sigma=j.get("sigma"),
               connected_share=world.connected_share(j["rho"] if j["rho"] else
                                                     (P.RHO_CONS if j["inflation"] == "fixed" else P.RHO_MIN)))
    P.W_PEN = 3.0
    return j, row


def main(argv):
    phases = argv or ["verify", "uniform", "beta", "heldout"]
    workers = int(os.environ.get("BENCH_WORKERS", 5))
    OUT.mkdir(exist_ok=True)
    for phase in phases:
        path = OUT / f"{phase}.jsonl"
        done = set()
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                done.add((r["kind"], r["env_seed"], r["structure"], r["inflation"], r["ext_rho"], r["ext_beta"]))
        todo = [j for j in jobs_for(phase) if key(j) not in done]
        print(f"PHASE {phase}: {len(todo)} to run, {len(done)} done", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex, path.open("a") as fh:
            futs = [ex.submit(run, j) for j in todo]
            for n, f in enumerate(as_completed(futs), 1):
                j, row = f.result()
                fh.write(json.dumps(row) + "\n"); fh.flush()
                print(f"{phase} {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
