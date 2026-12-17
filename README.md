# AutoInspect: clearance policy versus planner structure (simulation study)

Code, data and analysis for the simulation study *AutoInspect: Clearance Policy
versus Planner Structure in Simulated Drone Inspection of Confined Vessels*.

**Paper:** https://www.alphaxiv.org/abs/2612.autoinspect-clearance-policy-drone-inspection

This package is the code and the records; the manuscript is a separate document.
`PAPER.md` in the full repository documents its build.

## What this is

A seeded simulator of caged-drone inspection missions inside procedurally generated
storage tanks and boilers, with six planner variants and 216 ablation records. The
360-mission Grid sensitivity study revisits the same clean-air vessels across
clearance policies and execution tracking-noise levels. Three external-validity studies
test the ablation's conclusions:

* **NBVP study** (192 missions): the receding-horizon next-best-view planner (Bircher et
  al., ICRA 2016), ported to the harness from its reference implementation, under both
  clearance policies on the generated vessels.
* **Real-scan study** (168 missions): every planner, NBVP included, on three ballast-tank
  sections reconstructed from real RMF-Owl flights in the NTNU ballast water tank dataset,
  plus replays of those flights through the same sensor model and metric.
* **Drift study** (480 missions): localization drift as a random walk in distance flown,
  at five levels, on the clean-air generated vessels.

Every mission of the real-scan and drift studies also scores camera-grade coverage (an
85 x 64 degree frustum under two heading policies) as a measurement no planner sees. The
analysis scripts reproduce the paper's tables and figures from the records.

## What this is not

* It has no state estimator and no hardware code. Localization is perfect except in the
  drift study, where the error is a modelled random walk, not an estimator.
* The six ablation planners are our own variants. They share one mapping module, one
  inspection utility, one shortcutting step and one termination rule. The one published
  planner is a port of NBVP with three documented adaptations (`sim/nbvp.py`), not the
  authors' code; FUEL, GBPlanner and OmniPlanner are not included.
* Effect sizes are properties of the vessel generator (`sim/world.py`) and of three
  reconstructed sections, each from one flight.
* The replayed real flights are not a comparison of autonomy stacks: the real robot
  pursued a camera-based objective, and its logged path is only as accurate as its
  odometry and the reconstruction.

## Layout

| Path | Contents |
| --- | --- |
| `sim/world.py` | Seeded tank and boiler generator; ground-truth voxel grids; connected shares of the two margins |
| `sim/mapping.py` | Dome-LiDAR model (specular dropout, dust/steam backscatter) and the log-odds belief map |
| `sim/planners.py` | The six planners: `{grid, tree, hybrid}` x `{fixed, adaptive}` |
| `sim/nbvp.py` | NBVP (`nbvp`) and its inspection-gain variant (`nbvpi`), ported to the harness |
| `sim/episode.py` | One mission: scan, map, decide, fly with tracking noise (and optional drift), count contacts |
| `sim/camera.py` | Camera-grade coverage scoring (measurement only; no planner sees it) |
| `sim/replay.py` | Replays a logged real flight through the sensor model and metric |
| `sim/benchmark.py` | The 216-mission study: prints one `RESULT` line per mission, a `FINGERPRINT` line and a summary |
| `sim/clearance_sweep.py` | The 360-mission clean-air Grid sensitivity study |
| `sim/nbvp_study.py`, `sim/realscan_study.py`, `sim/drift_study.py` | The three external-validity studies |
| `tools/build_realscan.py` | Rebuilds a section in `data/realscan` from a dataset rosbag (needs `requirements-realscan.txt`) |
| `data/realscan/` | The six reconstructed sections (three sections, two occupancy thresholds) and their provenance, `NOTICE.md` |
| `sim/compare_runs.py` | Compare two record files on their deterministic fields; print a fingerprint |
| `tests/test_smoke.py` | Smoke, determinism and radius-parameter tests |
| `main_results.py` | Prints the paper's main tables from the released records in about a second |
| `figs/episodes.jsonl` | The 216 per-mission ablation records |
| `figs/clearance_sweep.jsonl` | The 360 per-mission sensitivity records |
| `figs/nbvp_study.jsonl`, `figs/realscan_study.jsonl`, `figs/drift_study.jsonl` | The 192, 168 and 480 external-study records |
| `figs/analysis.py` | Statistics: bootstrap intervals, sign-flip tests, Holm correction, restricted mean time |
| `figs/make_tables.py` | Writes `figs/table_*.tex` and `figs/report.txt` |
| `figs/make_figures.py` | Writes `figs/coverage_curves`, `figs/tradeoff` and `figs/reachability` (each `.pdf` and `.svg`) |
| `figs/make_clearance_sweep.py` | Checks the repeated Grid cells and writes the sweep table, trade-off figure and full statistical report |
| `figs/make_external.py` | Checks the repeated reference missions and writes the external-study tables, figures and `figs/report_external.txt` |
| `figs/check_target.py` | Checks that the viewing distance excludes no surface from the coverage denominator; writes `figs/report_target.txt` |
| `figs/figstyle.py` | Plot style for the figures (MIT); no other plotting dependency |
| `LICENSE`, `LICENSE-DATA.md` | MIT for code; CC BY 4.0 for records, figures and manuscript; `data/realscan` is BSD-3-Clause (see its `NOTICE.md`) |

## Setup

Developed with Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 (`requirements.txt`) and
Matplotlib 3.11.2 for the figures (`requirements-analysis.txt`).

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-analysis.txt
.venv/bin/python -m unittest tests.test_smoke -v     # about 15 s
```

## Running the study

```sh
.venv/bin/python -m sim.benchmark                    # all 216 missions
BENCH_N_CLEAN=1 BENCH_N_DUST=1 .venv/bin/python -m sim.benchmark   # 24 missions, a few minutes
.venv/bin/python -m sim.clearance_sweep              # all 360 sweep missions
.venv/bin/python -m sim.nbvp_study                   # 192 missions
.venv/bin/python -m sim.realscan_study               # 168 missions
.venv/bin/python -m sim.drift_study                  # 480 missions
```

The full study took about 15 minutes with 8 worker processes on a 10-core laptop. Other
settings (`BENCH_WORKERS`, `BENCH_PLANNERS`) are documented at the top of
`sim/benchmark.py`. Records are written, sorted, to `results/episodes.jsonl`
(git-ignored) and printed as `RESULT {json}` lines.

The sweep uses clean-air tank seeds 100–111 and boiler seeds 200–211, with
the Grid planner. At each per-axis tracking-noise scale (1.25, 2.5, and 5 cm),
it tests four adaptive minimum radii (13, 16, 19, and 22 cm) and the original
fixed 25 cm policy. `BENCH_WORKERS` also applies to the sweep. Results go to
`results/clearance_sweep.jsonl` and the run log.

On the same laptop, shared with other work, the NBVP study took about 45 minutes, the
real-scan study about 75 and the drift study about 47. Each external study
re-flies reference missions and checks them against the released records: the NBVP
study re-flies the 48 clean-air Grid missions, and the drift study the 144 clean-air
ablation missions at zero drift.

The sweep is a sensitivity study, not a second comparison of planner structures:
it runs one structure (Grid, the one with the largest margin effect) and
revisits the 24 clean-air vessels of the ablation. Its contrasts are exploratory
and are corrected within one Holm family of 42 tests per endpoint in the paper;
the sweep is not part of the ablation's primary family.

## Reproducing the paper's numbers

```sh
.venv/bin/python main_results.py                             # all main tables, ~1 s
.venv/bin/python figs/make_tables.py figs/episodes.jsonl     # needs all 216 records
.venv/bin/python figs/make_figures.py figs/episodes.jsonl
.venv/bin/python figs/check_target.py                         # needs the simulator, not the records
.venv/bin/python -m figs.make_clearance_sweep
.venv/bin/python -m figs.make_external                        # the three external studies
```

`main_results.py` is the quickest check: it reads both records files, prints the
ablation table, the six primary contrasts with Holm-adjusted p-values and the
sweep headline, and exits nonzero if a file is missing or a cell is incomplete.
It needs only NumPy and not Matplotlib.

Run these from the repository root. The original ablation statistics are in
`figs/report.txt`. The sweep statistics are in `figs/report_clearance_sweep.txt`,
including raw and Holm-adjusted p-values and pointwise paired bootstrap intervals.
The analysis verifies both original clean-air Grid settings at 2.5 cm noise
against the 48 corresponding records in `figs/episodes.jsonl`. The external-study
statistics are in `figs/report_external.txt`; `figs/make_external.py` first checks the
NBVP study's 48 Grid missions and the drift study's 144 zero-drift missions against
`figs/episodes.jsonl` (camera fields excluded) and stops if any differs.

## Checking a re-run

Every field of a record except the wall-clock timings (`wall`, `dec_lat_med`,
`rep_lat_med`, `rep_lat_p95`) is a deterministic function of the seeds.

```sh
.venv/bin/python -m sim.compare_runs results/episodes.jsonl figs/episodes.jsonl   # exit code 0: identical
.venv/bin/python -m sim.compare_runs --fingerprint figs/episodes.jsonl
.venv/bin/python -m sim.compare_runs results/clearance_sweep.jsonl figs/clearance_sweep.jsonl
.venv/bin/python -m sim.compare_runs --fingerprint figs/clearance_sweep.jsonl
.venv/bin/python -m sim.compare_runs --fingerprint figs/nbvp_study.jsonl
.venv/bin/python -m sim.compare_runs --fingerprint figs/realscan_study.jsonl
.venv/bin/python -m sim.compare_runs --fingerprint figs/drift_study.jsonl
```

The fingerprint of the released 216 ablation records is

```
ab80f01b83c06415ed23da46769b50097b24ff96d993ac3ee29cc7ac955c22b2
```

The fingerprint of the 360 sweep records is

```
7c4ae71d56c22f7fe3122e48eb95029b6f6cbfe26727507f26ec84bde58594e2
```

The fingerprints of the external-study records are

```
f6c81ef74f46d753299d9d77161c2aec34f81c969e2e8a4de4f511156493f031   nbvp_study.jsonl (192)
b4896afc833444296d7790829c022d207fe754f37a01839d31a3cc12fb8543fa   realscan_study.jsonl (168)
9818417cb9e7f1667d91d7c3c70937acc3ce28bb30d9db90cce290dfd02403a9   drift_study.jsonl (480)
```

A second full run reproduced the ablation records exactly. The sweep reproduced
all 48 reference Grid records. Floating-point
results can differ across platforms and library versions, so a mismatch on another
machine is a reason to look, not necessarily a defect.

**Measured cross-platform drift.** The fingerprints above hold for the platform that made the
records (Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1). We re-flew 36 released ablation
missions (tanks 100, 101, 112 and boilers 200, 201, 212, all six planners) with Python 3.13.5
and the same NumPy, SciPy and Matplotlib versions (`sim_ext/run_ext.py verify`,
`sim_ext/analyze_ext.py`). Result: 6 missions were bit-identical, 18 more were identical up to
floating-point rounding (relative difference below 1e-9, so the fingerprint would still differ),
and 12 diverged because a rounding difference changed a later decision. The largest change in
coverage at 600 s was 0.0044, and contact counts moved by up to 9 events (one boiler mission).
Conclusions drawn from these records are unaffected, but do not expect the SHA-256 fingerprints
to reproduce on other Python versions. Re-fly the reference missions on your own platform before
comparing new variants with the released records. Details: `figs_ext/report_ext.txt`.

## Record format

One JSON object per mission:

| Field | Meaning |
| --- | --- |
| `kind`, `env_seed`, `dust` | Vessel family (`tank`/`boiler`), generator seed, whether the mission has dust and steam |
| `rho_min`, `sigma`, `connected_share` | Sweep-only fields: minimum admissible radius (m), stationary per-axis tracking-noise scale (m), and share of cage-reachable ground-truth voxel centers connected to the start at that radius |
| `planner`, `structure`, `inflation` | e.g. `grid_fixed`, `grid`, `fixed` |
| `coverage` | Coverage when the mission ended (up to 1 s after the 600 s budget); the paper's C(600) is `curve[-1]` |
| `curve` | Coverage at 0, 20, ..., 600 s (31 values), held at its final value after a mission ends early |
| `auc` | Mean of `curve` (the paper's mean coverage) |
| `t50`, `t80`, `t90` | Time (s) at which coverage first reached 0.5, 0.8, 0.9; `null` if never |
| `contacts` | Number of times the cage entered contact |
| `min_clearance` | Smallest true clearance of the executed path (m) |
| `flight_time`, `distance` | Seconds flown and metres flown |
| `decisions`, `repairs`, `fallbacks` | Planning decisions, path repairs, global-selection fallbacks |
| `termination` | `budget`, `complete` (three decisions found nothing informative) or `max_decisions` |
| `explored` | Fraction of cage-reachable free space known free at the end |
| `n_target` | Number of surface voxels |S| (the denominator of coverage) |
| `env_params` | Generator parameters and the connected shares `reach_rho_cons`, `reach_rho_min` |
| `world`, `build`, `rep` | Real-scan only: section name (`_std`: OctoMap-default threshold), `calibrated` or `standard`, replicate |
| `drift`, `drift_final`, `drift_max` | Drift study only: drift rate (m per square-root metre), norm of the drift at the end and its maximum (m) |
| `coverage_cam`, `coverage_cam_greedy`, `camera` | Real-scan and drift studies: camera-grade coverage with the travel and the best heading at the end of the mission, and per policy and viewing distance (`proxy_1.0`, `travel_1.5`, ...) the final value and curves over time (`curve_t`) and distance (`curve_d`, every 5 m) |
| `coverage_cam_logged`, `curve_dist`, `clearance_p05`, `frac_below_rmf_owl`, `scans_inside_wall`, `sweeps` | Replays only: camera coverage with the logged attitude, coverage every 5 m flown, 5th-percentile clearance, share of the path within 0.19 m of a surface, logged poses inside reconstructed walls, sweeps taken |
| `dec_lat_med`, `rep_lat_med`, `rep_lat_p95` | Median decision latency, median and 95th-percentile repair latency (s) |
| `wall` | Wall-clock seconds of the mission |

## Planner names

`grid` is global selection with Dijkstra's algorithm (not A*: it scores every reachable
voxel). `tree` is a finite-sample RRT*-style tree (choose-parent and rewire inside a
shrinking radius capped at 1 m; the radius constant is ad hoc, so RRT*'s asymptotic
optimality does not apply). `hybrid` selects goals with the tree and plans the path with
Dijkstra. `fixed` is a 0.25 m margin everywhere; `adaptive` prefers 0.25 m and admits
0.13 m only where the vessel is tight. See `sim/planners.py`. `nbvp` is NBVP as published
(exploration gain only) and `nbvpi` adds a gain for mapped surface not yet seen at
inspection grade; see `sim/nbvp.py`. `real_flight` marks a replayed real flight.

Records produced before commit `b010b2b` (the first full run, commit `167938f`) use the
legacy structure names `astar` and `rrt` for `grid` and `tree`; `figs/analysis.py` and the
`--legacy` / `--legacy-a` / `--legacy-b` flags of `sim.compare_runs` map them.

## Adding a planner

Add the structure name to `STRUCTURES` in `sim/benchmark.py`, handle it in
`Planner.decide` and `Planner.repair` in `sim/planners.py`, and add a colour and marker in
`figs/make_figures.py`. The mapping module, utility, shortcutting and termination rule
are shared, which is what keeps the comparison controlled.

## Provenance

* The records in `figs/episodes.jsonl` come from a full run of commit `b010b2b`. An
  earlier full run of commit `167938f`, which differs only in planner identifiers,
  docstrings and tooling, produced identical deterministic fields.
* The records in `figs/clearance_sweep.jsonl` come from a full run of the
  parameterized sweep (24 clean-air vessels, five clearance policies, three
  tracking-noise levels). It postdates the 216-mission ablation and is exploratory;
  `figs/make_clearance_sweep.py` re-runs the 48 reference Grid missions and checks
  them field-for-field against `figs/episodes.jsonl` before analysing the sweep.
* The external-study records come from full runs of the study scripts: the NBVP study
  at commit `ad3d2c5`, before camera scoring existed, and the real-scan and drift studies
  at commit `390ab45`. All three were designed after the ablation's results were known.
* The vessel dimensions, inspection criterion and mapping rules were adjusted in pilot runs
  on four vessels that remain in the study set (seeds 100, 101, 200, 201) before the full
  run; see Sec. V-F of the paper.

## Citation and license

If you use the code or the records, cite the manuscript
(https://www.alphaxiv.org/abs/2612.autoinspect-clearance-policy-drone-inspection) and the archive:

```bibtex
@misc{kenges2026autoinspect,
  author       = {Kenges, Islam},
  title        = {{AutoInspect}: Clearance Policy versus Planner Structure in
                  Simulated Drone Inspection of Confined Vessels},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.XXXXXXX},
  note         = {Code, data and analysis}
}
```

The DOI is inserted at deposit; `ZENODO.md` gives the order of operations.

- Source code (`sim/`, `figs/`, `tests/`, `tools/`): MIT, see `LICENSE`.
- Records, generated tables and figures, and the manuscript: CC BY 4.0, see
  `LICENSE-DATA.md`.
- `data/realscan/`: derived from the NTNU ballast water tank dataset (Dharmadhikari et
  al., 2024) and redistributed under its BSD 3-Clause license, see `data/realscan/NOTICE.md`.
