# Revision notes (Dec 14 2026, Pumpkin PM for Islam Kenges)

Source of truth: AutoInspect v1.1.0 repo (incoming/autoinspect-1.1.0, untouched). The original manuscript is kept as
paper_v1.1.tex. The new manuscript is assembled from rev/*.tex by rev/build.sh into paper.tex and built with tectonic.

## Build
    rev/build.sh                      # -> paper.pdf (13 pages: ~7 main + refs, appendix A-E)
    python -m sim_ext.analyze_ext     # regenerates figs_ext/* (tables, macros, report_ext.txt)

## Re-verification of v1.1.0 numbers
- figs/make_tables.py, make_figures.py, make_clearance_sweep.py, make_external.py and check_target.py were re-run on the
  released records. All 8 table_*.tex and all 4 report*.txt files are byte-identical to the released ones. Figures differ
  only in SVG/PDF layout coordinates (font metrics), not in data.
- main_results.py runs cleanly. tests.test_smoke passes (OK, 100 s).
- Prose check: 445 decimal numbers in the v1.1 text were matched against the regenerated reports and tables. All
  reconcile, either verbatim or by rounding and range notation, with spot checks: connected shares 99.3-99.8%, 50.4/50.1%,
  CI bound 27.1 (27.083), latency ratio 2.3-2.9x (2.28-2.93), drift contacts 27.7 (27.67). No mismatch found.
  Integers and percentages written in words were not checked automatically.
- Simulation re-run: 36 released ablation missions were re-flown on this box (Python 3.13.5; the records were made with
  3.15.2, same NumPy/SciPy/Matplotlib). 24 match to floating-point rounding (6 bit-identical). 12 diverged slightly
  through rounding-induced trajectory changes: max |dC(600)| 0.0044 and contacts up to +/-9 in one boiler mission. So the
  README's SHA-256 fingerprints are platform-specific. Same-machine references were re-flown for all new contrasts.

## New experiments (sim_ext/, results_ext/, figs_ext/report_ext.txt)
See figs_ext/report_ext.txt for every value. In summary:
- Held-out replication, 48 new vessels: tanks +0.330 [+0.243, +0.409], boilers +0.113 [+0.036, +0.222].
- Uniform small margin (no penalty) versus adaptive: same coverage, about 3x the contacts.
- beta = 10 versus 3: no clear change.
- Under drift of 5 cm per 100 m, the uniform margin has about 2x the contacts of the adaptive policy.

## Not done / open
- paper_partial.tex is not supported by the new paper.tex (paper_anon.tex is).
- No new published planner (FUEL/GBPlanner/OmniPlanner) and no SCORE/KEPT-style keepout baseline.
- Zenodo DOI is still a placeholder. Nothing was pushed or published.

## Round 3 (Dec 14, 2026)
- Held-out Tree and Hybrid: 192 missions on the same 48 held-out vessels (results_ext/heldout_th.jsonl); Holm over six contrasts. Table V now shows all three structures.
- SCORE-inspired SDF keep-out (NOT SCORE): perception-only delta = 0 so rho = 10.0 cm; tracking-augmented rho = 17.0 cm (results_ext/score*.jsonl, sim_ext/score_inspired.py). Fidelity caveat is in the paper: no multi-sensor fusion, visibility conditioning or MPC, and SCORE's description has no separate narrow-passage relaxation.
- Abstract cut to 199 words. Uniform-margin table moved to new Appendix F. Studies table and mission count updated (2,100 missions, twelve studies).
- paper_partial.tex removed from the repo and from PAPER.md's build notes.
- README: cross-platform fingerprint drift note added.
- Fixed missing space "affordable.The" in the conclusion.

## Round 4 (Dec 14, 2026): reviewer pass and shortening
- Conclusion and contribution 2 no longer say structure never matters: qualified to our own planners, and the NBVP result (margin effect holds, structure matters) is stated.
- Conclusion "four to six contacts" qualified to the original clean-air tanks (held-out Grid contacts are 12.1).
- Results opening said re-flown reference missions reproduced released records "on every deterministic field"; qualified to the original platform, pointing to the cross-platform re-fly.
- "Three experiments" corrected; platform re-fly paragraph moved to Appendix F.
- Main text now ends on page 7 (references start on page 7). Real-scan table moved to the appendix (now Table X); related work, real-scan replay, latency and SCORE-inspired text trimmed.
- Studies table: study names no longer wrap; caption says rows below the rule are revision additions.
- Total length is 14 pages because the moved table and paragraph went to the appendix.

## Round 5 (Dec 15, 2026): journal-direction improvements
- New baseline: FUEL-style frontier tour (sim_ext/fuel_style.py; our reimplementation, not the FUEL code; no LKH, local refinement, yaw or
  B-spline optimisation). 144 missions (24 original + 48 held-out vessels x 2 margins) plus 24 same-machine Grid fixed missions.
- Robustness: sigma = 5 cm tracking noise, Grid and FUEL-style x 2 margins on the 48 held-out vessels (192 missions).
- Holm correction over the eight SCORE-inspired contrasts; the tracking-augmented coverage drop no longer reads as significant.
- Related work states exactly what is new relative to KEPT and SCORE (alphaXiv notes in lit/LITERATURE.md).
- Analysis: sim_ext/analyze_r2.py -> figs_ext/report_r2.txt, macros_r2.tex, table_fuel.tex.

## Float placement (Dec 15, 2026)
- Appendix floats: added stfloats; double-column floats use [!tbp], single-column [!htbp]. Total pages 15 -> 13; pages 1-8 unchanged (text identical).
