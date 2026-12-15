# Literature check (alphaXiv, Dec 14 2026)

Every arXiv ID below was opened through the alphaXiv connector (get_paper_content), and the
title and authors were read from the paper text. Raw outputs: lit/alphaxiv_raw.json and
lit/paper_content_*.json. The Office Marathon was confirmed on dblp (conf/icra/Marder-EppsteinBFGK10).

## Existing arXiv citations in v1.1, verified (title and authors match)
2311.03838 (ballast-tank GVI), 2404.19045 (maritime tank dataset), 2202.11055 (RMF-Owl),
2610.13788 (LiDAR fades / radar), 2603.04284 (OmniPlanner), 2610.37217 (KEPT),
2505.19657 (narrow tunnels), 2512.08653 (lidar degradation framework).

## Added to the revision
- marder2010office: ROS costmap inflation (lethal radius + decaying cost). Prior art for the adaptive-margin mechanism.
- oleynikova2017voxblox (1611.03631): ESDF clearance for MAV planning.
- kim2026score (2608.15289): shape-conforming SDF keepouts that avoid consuming narrow passages in enclosed, degraded spaces. Same authors as KEPT.
- liu2026teod (2611.37054): clearance adapted to predicted tracking error (USVs, narrow waterways).
- koley2026bounce (2609.27145): planning trajectories that deliberately bounce off walls (collision-tolerant robots).
- patnaik2023xplorer (2305.17217): tactile exploration and ricochet primitives on a collision-resilient quadrotor.
- bredenbeck2024tactile (2410.14249): tactile path recovery after impacts for collision-resilient drones.

## Novelty risks (stated in the paper's Related Work)
1. The adaptive margin itself (a hard minimum radius plus a cost that rises as clearance drops below a preferred radius) is
   standard costmap/ESDF practice (Office Marathon, Voxblox). The paper does not claim the mechanism. The
   contribution is the controlled measurement of coverage against contacts and the connected-share explanation.
2. KEPT and SCORE (Kim & Kim, 2026) state the same tension, that margins close narrow passages in enclosed spaces. They
   solve it for vehicles that must not collide, via calibrated or shape-conforming keepouts. A reviewer may ask for a
   comparison. A SCORE-style SDF keepout is a natural extra baseline.
3. Contact-exploiting planners (reflection classes, XPLORER) go further than tolerating contact. The paper's
   positioning is "how much the margin decides", not a contact-planning method.
4. Comparator breadth: FUEL, GBPlanner and OmniPlanner are still not run. Only one published planner (NBVP port) is.

## Considered but not cited (less relevant)
ASIP-Planner 2605.11119, Adaptive UAV surface inspection 2504.09294, Inspection-SPARS 2609.35516, AgiPIX 2604.08009,
ARENA 2502.19401, UPP 2505.23197, VacFlow 2612.16977.

## SCORE-inspired baseline (round 3)
SCORE (Kim & Kim, arXiv:2608.15289) uses a hard SDF level-set keep-out with a conformal clearance margin. A faithful reproduction was not feasible in the budget (no fusion, visibility conditioning or MPC in our harness), and the description has no separate narrow-passage relaxation. We therefore report a "SCORE-inspired" hard keep-out only, with that caveat. It does not remove the novelty risk that SCORE/KEPT already frame the margin-versus-narrow-passage tension.

## Round 5 (Dec 15, 2026): novelty positioning vs SCORE and KEPT (alphaXiv answer_pdf_queries; raw text in lit/r2_score.txt, lit/r2_kept.txt)
- SCORE (2608.15289): contribution is the keep-out *shape*, a non-convex SDF level set calibrated by split conformal prediction, so that at matched
  *statistical* coverage (1-alpha of true obstacle cells inside the region) it retains more free space than convex boxes/hulls. Evaluation: offline on
  real adverse-weather and SubT LiDAR data plus a simulator, then closed-loop flight; baselines are box / oriented box / convex hull. Vehicle must not
  collide; "coverage" means conformal coverage, not inspection coverage.
- KEPT (2610.37217): states that a conformal keepout plus the planner's own clearance buffer close narrow passages; contributions are per-view-direction
  margins from a label-free severity estimate, barrier-function enforcement and a planner without the stock clearance term; baseline is a fixed 0.3 m
  inflation. Again collision-free navigation, no inspection objective.
- What is new here relative to both: (i) the vehicle may touch, so contacts are a cost and the margin is a policy choice; (ii) the outcome is
  inspection coverage of a vessel under a time budget, not keep-out tightness or route existence; (iii) the connected share s(rho), computable from a
  map before flight, is shown to predict the coverage loss across structures, vessels and real geometry; (iv) a SCORE-inspired hard keep-out is run
  in the same harness. Not new: the narrow-passage tension itself (stated by KEPT and SCORE) and the penalty mechanism (costmaps, ESDF planners).
- discover_papers (collision-tolerant, inflation, inspection coverage) returned no paper that measures margin vs inspection coverage vs contacts;
  nearest were reflection-class bounce planning (2609.27145, cited), Inspection-SPARS (2609.35516), TRACE (2609.21777), Coverage-first NBV (2603.16471).
