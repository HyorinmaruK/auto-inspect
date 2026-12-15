"""Replay a real flight through the simulator's sensor and inspection model.

The RMF-Owl robot flew the ballast-tank sections in data/realscan under NTNU's published
exploration-and-inspection autonomy (Dharmadhikari et al. 2023, 2024).  Its logged path is
flown here exactly as recorded (no tracking noise) through the same reconstructed world, LiDAR
model and inspection metric as the simulated planners, so the real flight and the planners are
scored on identical geometry.  The record has the fields of a simulated mission plus a coverage
curve over distance flown, because the real robot's speed differs from the simulated 0.5 m/s.

A simulated robot sweeps every SCAN_EVERY = 0.5 m flown, which at its constant 0.5 m/s is once a
second.  The real robot's speed varies and it hovers and turns in place to aim its camera, so
the replay sweeps after 0.5 m flown or 1 s elapsed, whichever comes first: never less often
than the simulated robot in either distance or time.

Camera-grade coverage (sim/camera.py) is scored with the two heading policies applied to the
simulated planners (along travel, greedy) and with the attitude the real camera actually had,
from the logged odometry and the cam0 extrinsic (coverage_cam_logged; needs cam_q).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import DIST_DT, DIST_MAX, CameraScorer
from .episode import BUDGET, CURVE_DT, DS, SCAN_EVERY, SPEED, box_clearance
from .mapping import BeliefMap, Lidar
from .world import R_DRONE

SCAN_PERIOD = SCAN_EVERY / SPEED    # [s] the simulated robot's sweep interval


def sweep_indices(traj_t, s):
    """Trajectory samples at which a sweep is taken: after SCAN_EVERY metres or SCAN_PERIOD
    seconds since the previous sweep, whichever comes first."""
    idx, last = [0], 0
    for i in range(1, len(s)):
        if s[i] - s[last] >= SCAN_EVERY - 1e-9 or traj_t[i] - traj_t[last] >= SCAN_PERIOD - 1e-9:
            idx.append(i)
            last = i
    return np.array(idx)


def replay_flight(world, traj_t, traj, seed, cam_q=None):
    rng_sense = np.random.default_rng(seed + 1)
    lidar, bm = Lidar(), BeliefMap(world)
    cams = CameraScorer(world, logged=cam_q is not None)
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    # contacts along the path, resampled every DS as in a simulated mission
    q = np.arange(0.0, s[-1], DS)
    dense = np.stack([np.interp(q, s, traj[:, k]) for k in range(3)], -1)
    cl = box_clearance(world, dense)
    contacts, inside = 0, False
    for c in cl < R_DRONE:
        contacts += int(c and not inside)
        inside = bool(c)
    rows = [(0.0, 0.0, 0.0)]     # time, distance, coverage
    skipped, yaw, prev = 0, 0.0, traj[0]
    for i in sweep_indices(traj_t, s):
        p = traj[i]
        h = p[:2] - prev[:2]
        if np.hypot(*h) > 1e-6:
            yaw = float(np.arctan2(h[1], h[0]))     # direction of travel since the previous sweep
        prev = p
        if world.occ[world.cell(p)]:
            skipped += 1               # the reconstruction places this pose inside a wall
            continue
        scan = lidar.scan(world, p, rng_sense)
        bm.integrate(*scan)
        R_logged = Rotation.from_quat(cam_q[i]).as_matrix() if cam_q is not None else None
        cams.score(scan, lidar.last_dirs, yaw, traj_t[i], s[i], R_logged=R_logged)
        rows.append((float(traj_t[i]), float(s[i]), float(bm.coverage())))
    rows = np.array(rows)
    grid_t = np.arange(0, BUDGET + 1e-9, CURVE_DT)
    grid_d = np.arange(0, DIST_MAX + 1e-9, DIST_DT)

    def on_grid(axis, grid):
        return [float(rows[rows[:, axis] <= g, 2].max()) for g in grid]

    cov_curve, dist_curve = on_grid(0, grid_t), on_grid(1, grid_d)
    extra = dict(coverage_cam=cams.coverage("travel"), coverage_cam_greedy=cams.coverage("greedy"),
                 camera=cams.summary(grid_t))
    if cam_q is not None:
        extra["coverage_cam_logged"] = cams.coverage("logged")

    def t_reach(level):
        hit = rows[rows[:, 2] >= level]
        return float(hit[0, 0]) if len(hit) else None

    finite = cl[np.isfinite(cl)]
    return dict(
        planner="real_flight", structure="real", inflation="none",
        coverage=float(bm.coverage()), explored=float(bm.explored()),
        t50=t_reach(0.5), t80=t_reach(0.8), t90=t_reach(0.9),
        flight_time=float(traj_t[-1] - traj_t[0]), distance=float(s[-1]), contacts=contacts,
        min_clearance=float(cl.min()),
        clearance_p05=float(np.percentile(finite, 5)) if len(finite) else None,
        frac_below_rmf_owl=float(np.mean(cl < 0.19)),   # RMF-Owl frame half-width 0.19 m
        scans_inside_wall=skipped, sweeps=int(len(rows) - 1), decisions=None, repairs=None, fallbacks=None,
        dec_lat_med=None, rep_lat_med=None, rep_lat_p95=None,
        termination="logged", curve=cov_curve, auc=float(np.mean(cov_curve)), curve_dist=dist_curve,
        **extra,
    )
