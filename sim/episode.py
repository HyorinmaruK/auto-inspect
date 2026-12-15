"""One autonomous inspection mission: scan -> map -> decide -> fly, with tracking
noise and contact detection against the ground-truth geometry.

Two optional realism layers, both off by default (the released records are produced with them
off, and switching them off reproduces those records exactly):

* drift > 0 [m / sqrt(m)]: the pose estimate drifts from the truth as a 3-D random walk in
  distance flown, d += N(0, drift^2 * DS) per sub-step.  The planner, its map and its own
  inspection record live in the estimated frame; the vehicle flies, senses and collides in the
  true one.  Each sweep is filed in the map displaced by the current estimate error, so walls
  observed at different times disagree by the drift accumulated in between.
* camera=True: also scores camera-grade coverage (sim/camera.py): a surface counts only if it
  was also inside the field of view of RMF-Owl's 85 x 64 degree inspection camera, under a
  heading along the direction of travel (coverage_cam) and a greedy heading towards surfaces the
  robot has not yet imaged (coverage_cam_greedy), at 1.0 and 1.5 m viewing distance, over time
  and over distance flown (record field `camera`).  A measurement only; no planner sees it.
"""
from __future__ import annotations

import time

import numpy as np

from .camera import CameraScorer
from .mapping import BeliefMap, Lidar
from .nbvp import NBVP_STRUCTURES, NBVPPlanner
from .planners import Planner, RHO_MIN
from .world import RES, R_DRONE

SPEED = 0.5          # cruise speed [m/s]
SCAN_EVERY = 0.5     # metres flown between LiDAR sweeps
DS = 0.05            # execution sub-step for contact checking [m]
SIGMA = 0.025        # stationary per-axis tracking error [m]
PHI = 0.95           # AR(1) correlation of tracking error per sub-step
BUDGET = 600.0       # flight-time budget [s]
MAX_DECISIONS = 1000
HOVER_RETRY = 1.0     # hover-and-rescan time before declaring the mission complete [s]
N_RETRY = 2
CURVE_DT = 20.0

_NB = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)


def box_clearance(world, pts):
    """Exact distance from points to the nearest occupied voxel cube (5^3 window)."""
    c = np.floor(pts / RES).astype(np.int64)
    cells = c[:, None, :] + _NB[None]
    shp = np.array(world.shape)
    inb = np.all((cells >= 0) & (cells < shp), -1)
    cc = np.clip(cells, 0, shp - 1)
    occ = world.occ[cc[..., 0], cc[..., 1], cc[..., 2]] | ~inb
    centre = (cells + 0.5) * RES
    d = np.linalg.norm(np.maximum(np.abs(pts[:, None, :] - centre) - RES / 2, 0.0), axis=-1)
    d = np.where(occ, d, np.inf)
    return d.min(1)


def _resample(path, ds):
    seg = np.diff(path, axis=0)
    L = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0], np.cumsum(L)])
    if s[-1] < 1e-9:
        return path[:1], s[-1]
    q = np.arange(ds, s[-1] + 1e-9, ds)
    if q.size == 0 or q[-1] < s[-1] - 1e-9:
        q = np.append(q, s[-1])
    out = np.stack([np.interp(q, s, path[:, k]) for k in range(3)], -1)
    return out, s[-1]


def run_episode(world, structure, inflation, seed, dust_mfp=None, *, rho_min=RHO_MIN, sigma=SIGMA,
                drift=0.0, camera=False):
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Tracking noise must be finite and nonnegative")
    if not np.isfinite(drift) or drift < 0:
        raise ValueError("Drift must be finite and nonnegative")
    innovation_sigma = sigma * np.sqrt(1 - PHI ** 2)
    rng_noise = np.random.default_rng(seed)        # common random numbers across planners
    rng_sense = np.random.default_rng(seed + 1)
    rng_plan = np.random.default_rng(seed + 2)
    rng_drift = np.random.default_rng(seed + 3) if drift > 0 else None
    drift_step = drift * np.sqrt(DS)
    lidar = Lidar()
    bm = BeliefMap(world)
    if structure in NBVP_STRUCTURES:
        pl = NBVPPlanner(structure, inflation, rng_plan, rho_min=rho_min)
    else:
        pl = Planner(structure, inflation, rng_plan, rho_min=rho_min)
    goal_gain_check = getattr(pl, "goal_gain_check", True)
    visited = np.zeros(world.shape, bool)
    vr = 4
    ball = np.stack(np.meshgrid(*[np.arange(-vr, vr + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ball = ball[np.linalg.norm(ball, axis=1) <= vr]

    def mark_visited(p):
        c = np.floor(p / RES).astype(int) + ball
        c = c[np.all((c >= 0) & (c < np.array(world.shape)), 1)]
        visited[c[:, 0], c[:, 1], c[:, 2]] = True

    pos_nom = world.start.copy()
    err = np.zeros(3)
    d = np.zeros(3)              # true minus estimated position (drift)
    d_max = 0.0
    yaw = 0.0                    # direction of travel, for the camera scoring
    cams = CameraScorer(world) if camera else None
    t = 0.0
    dist_flown = 0.0
    curve = [(0.0, 0.0)]
    contacts = 0
    in_contact = False
    min_clear = np.inf
    dec_lat, rep_lat = [], []
    n_dec = n_rep = n_fallback = 0
    reason = "budget"

    def sense(p_exec):
        shift = None
        if drift > 0:
            p = p_exec if not world.occ[world.cell(p_exec)] else pos_nom + d
            scan = lidar.scan(world, p, rng_sense, dust_mfp=dust_mfp)
            shift = -np.rint(d / RES).astype(np.int64)
            bm.integrate(*scan, shift=shift)
        else:
            p = p_exec if not world.occ[world.cell(p_exec)] else pos_nom
            scan = lidar.scan(world, p, rng_sense, dust_mfp=dust_mfp)
            bm.integrate(*scan)
        if camera:
            cams.score(scan, lidar.last_dirs, yaw, t, dist_flown, shift=shift)
        curve.append((t, float(bm.coverage())))

    sense(pos_nom)
    empty = 0
    while t < BUDGET:
        if n_dec >= MAX_DECISIONS:
            reason = "max_decisions"; break
        t0 = time.perf_counter()
        path, fb = pl.decide(bm, pos_nom, visited)
        dec_lat.append(time.perf_counter() - t0)
        n_dec += 1
        n_fallback += int(fb)
        if path is None:
            empty += 1
            if empty > N_RETRY:
                reason = "complete"; break
            t += HOVER_RETRY
            sense(pos_nom + d if drift > 0 else pos_nom)
            continue
        empty = 0
        goal = path[-1].copy()
        gidx = world.cell(goal)
        g0 = float(bm.gain[gidx])
        reached = False
        while True:
            pts, L = _resample(path, DS)
            if L < 1e-6:
                reached = True; break
            # fly until the next scan point (or the goal)
            n_leg = min(len(pts), int(round(SCAN_EVERY / DS)))
            leg = pts[:n_leg]
            noise = np.empty_like(leg)
            for i in range(n_leg):
                err = PHI * err + rng_noise.normal(0, innovation_sigma, 3)
                noise[i] = err
            if drift > 0:
                walk = np.cumsum(rng_drift.normal(0.0, drift_step, (n_leg, 3)), axis=0) + d
                d = walk[-1].copy()
                d_max = max(d_max, float(np.linalg.norm(walk, axis=1).max()))
                ex = leg + noise + walk
            else:
                ex = leg + noise
            if camera:
                h = leg[-1, :2] - pos_nom[:2]          # this leg's horizontal displacement
                if np.hypot(*h) > 1e-6:
                    yaw = float(np.arctan2(h[1], h[0]))
            cl = box_clearance(world, ex)
            min_clear = min(min_clear, float(cl.min()))
            for v in cl < R_DRONE:
                if v and not in_contact:
                    contacts += 1
                in_contact = bool(v)
            step_len = n_leg * DS if n_leg < len(pts) else L
            t += step_len / SPEED
            dist_flown += step_len
            pos_nom = leg[-1].copy()
            path = np.vstack([pos_nom[None], pts[n_leg:]]) if n_leg < len(pts) else pos_nom[None]
            sense(ex[-1])
            if len(path) < 2:
                reached = True; break
            if t >= BUDGET:
                break
            if goal_gain_check and float(bm.gain[gidx]) < 0.3 * g0:   # goal already observed en route
                reached = True; break
            if not pl.path_valid(bm, path):
                t1 = time.perf_counter()
                new = pl.repair(bm, pos_nom, goal, visited)
                rep_lat.append(time.perf_counter() - t1)
                n_rep += 1
                if new is None:
                    mark_visited(goal); break
                path = new
                goal = path[-1].copy(); gidx = world.cell(goal); g0 = max(float(bm.gain[gidx]), 1.0)
        if reached:
            mark_visited(goal)

    cov = np.array(curve)
    grid_t = np.arange(0, BUDGET + 1e-9, CURVE_DT)
    # coverage is monotone; carry the final value forward after termination
    cov_curve = [float(cov[cov[:, 0] <= g, 1].max()) for g in grid_t]

    def t_reach(level):
        hit = cov[cov[:, 1] >= level]
        return float(hit[0, 0]) if len(hit) else None

    extra = {}
    if drift > 0:
        extra.update(drift=drift, drift_final=float(np.linalg.norm(d)), drift_max=d_max)
    if camera:
        extra.update(coverage_cam=cams.coverage("travel"), coverage_cam_greedy=cams.coverage("greedy"),
                     camera=cams.summary(grid_t))
    return dict(
        planner=pl.name, structure=structure, inflation=inflation,
        coverage=float(bm.coverage()), explored=float(bm.explored()),
        t50=t_reach(0.5), t80=t_reach(0.8), t90=t_reach(0.9),
        flight_time=t, distance=dist_flown, contacts=contacts,
        min_clearance=min_clear, decisions=n_dec, repairs=n_rep, fallbacks=n_fallback,
        dec_lat_med=float(np.median(dec_lat)) if dec_lat else None,
        rep_lat_med=float(np.median(rep_lat)) if rep_lat else None,
        rep_lat_p95=float(np.percentile(rep_lat, 95)) if rep_lat else None,
        termination=reason, curve=cov_curve,
        auc=float(np.mean(cov_curve)),
        **extra,
    )
