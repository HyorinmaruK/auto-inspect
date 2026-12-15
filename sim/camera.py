"""Camera-grade inspection scoring: a measurement only; no planner sees it.

The inspection metric of the main study credits a target surface voxel when a LiDAR return hits
it from at most D_INSP = 1.0 m at an incidence of at most 60 degrees: a proxy for the camera,
because the dome LiDAR sees every direction at once.  Here the same returns are credited only if
they also fall inside the field of view of RMF-Owl's inspection camera, an 85 x 64 degree FLIR
Blackfly S (Dharmadhikari et al. 2023, Sec. V-B) whose optical axis is pitched 10.5 degrees below
the body's x-y plane (the imu_frame <- cam0 extrinsic of the ballast-tank dataset).

Because the LiDAR sees all around, the heading never changes the path, so several heading
policies can be scored in the same mission:

* proxy:  no field-of-view limit (the main study's metric, reproduced as a check);
* travel: the camera looks along the direction of travel;
* greedy: at every sweep, among 12 headings, the one whose view holds the most inspection-grade
  returns on surfaces the robot has not yet imaged by its own record.  The choice uses only what
  the robot has: its current sweep and its record, kept in the map frame (displaced like the map
  under localization drift).  It assumes the heading can change between sweeps (1 s apart);
* logged (replays only): the attitude the real camera had, from the flight's odometry.

Each is scored at the main study's viewing distance D_INSP and at D_RELAXED = 1.5 m, the largest
viewing distance accepted in NTNU's field missions (delta_max = 1.25-1.5 m, ibid. Table I).
"""
from __future__ import annotations

import numpy as np

from .world import COS_INSP, D_INSP

CAM_HFOV_DEG, CAM_VFOV_DEG = 85.0, 64.0
CAM_TILT_DEG = 10.5
D_RELAXED = 1.5
YAW_CANDIDATES = np.radians(np.arange(0.0, 360.0, 30.0))
DIST_DT, DIST_MAX = 5.0, 300.0      # coverage-over-distance grid [m]
CAMERA_FIELDS = frozenset({"coverage_cam", "coverage_cam_greedy", "coverage_cam_logged", "camera"})


def camera_in_view(dirs, R_wc):
    """Pinhole field-of-view test.  R_wc's columns are the camera's right, down and optical axes
    in the world (ROS optical convention); `dirs` are unit ray directions in the world."""
    x, y, z = dirs @ R_wc[:, 0], dirs @ R_wc[:, 1], dirs @ R_wc[:, 2]
    return ((z > 1e-6) & (np.abs(x) <= np.tan(np.radians(CAM_HFOV_DEG / 2)) * z)
            & (np.abs(y) <= np.tan(np.radians(CAM_VFOV_DEG / 2)) * z))


def heading_camera(yaw, tilt_deg=CAM_TILT_DEG):
    """Camera axes (columns: right, down, optical) of a level vehicle with heading `yaw` whose
    forward camera is pitched down by `tilt_deg`."""
    c, s = np.cos(yaw), np.sin(yaw)
    ct, st = np.cos(np.radians(tilt_deg)), np.sin(np.radians(tilt_deg))
    right = np.array([s, -c, 0.0])
    optical = np.array([ct * c, ct * s, -st])
    return np.stack([right, np.cross(optical, right), optical], axis=1)


class CameraScorer:
    """Ground-truth inspection credit of one mission under several heading policies."""

    def __init__(self, world, logged=False):
        self.target = world.target.ravel()
        self.shape = world.shape
        self.n_target = max(int(self.target.sum()), 1)
        self.policies = ("proxy", "travel", "greedy") + (("logged",) if logged else ())
        self.records = {(p, d): np.zeros(world.occ.size, bool) for p in self.policies for d in (D_INSP, D_RELAXED)}
        self.belief = np.zeros(world.occ.size, bool)     # what the robot believes the greedy camera imaged
        self.rows = [(0.0, 0.0) + (0.0,) * len(self.records)]

    def _to_map(self, flat, shift):
        idx = np.stack(np.unravel_index(flat, self.shape), -1) + shift
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
        out = np.zeros(len(flat), np.int64)
        out[ok] = np.ravel_multi_index(tuple(idx[ok].T), self.shape)
        return out, ok

    def score(self, scan, dirs, yaw, t, dist, shift=None, R_logged=None):
        """Credit one sweep.  `scan` is Lidar.scan's tuple and `dirs` its returns' ray directions
        (Lidar.last_dirs); `yaw` is the direction of travel; `shift` the map displacement under
        drift; `R_logged` the real camera's axes for a replay."""
        _, hit_flat, hit_range, real, cos_inc = scan
        good = (hit_range <= D_INSP) & (cos_inc >= COS_INSP)
        if shift is not None and np.any(shift):
            mapped, ok = self._to_map(hit_flat, shift)
            good &= ok
        else:
            mapped = hit_flat
        fresh = good & ~self.belief[mapped]
        counts = [np.count_nonzero(camera_in_view(dirs[fresh], heading_camera(y))) for y in YAW_CANDIDATES]
        views = {"proxy": np.ones(len(hit_flat), bool),
                 "travel": camera_in_view(dirs, heading_camera(yaw)),
                 "greedy": camera_in_view(dirs, heading_camera(YAW_CANDIDATES[int(np.argmax(counts))]))}
        self.belief[mapped[good & views["greedy"]]] = True
        if "logged" in self.policies:
            views["logged"] = camera_in_view(dirs, R_logged)
        for (policy, d_max), rec in self.records.items():
            tr = hit_flat[(hit_range <= d_max) & (cos_inc >= COS_INSP) & real & views[policy]]
            rec[tr[self.target[tr]]] = True
        self.rows.append((float(t), float(dist)) + tuple(rec.sum() / self.n_target for rec in self.records.values()))

    def coverage(self, policy, d_max=D_INSP):
        return float(self.records[(policy, d_max)].sum() / self.n_target)

    def summary(self, grid_t):
        """{policy_distance: {final, curve_t (on grid_t), curve_d (every DIST_DT m)}}."""
        rows = np.array(self.rows)
        grid_d = np.arange(0.0, DIST_MAX + 1e-9, DIST_DT)
        out = {}
        for j, (policy, d_max) in enumerate(self.records, start=2):
            out[f"{policy}_{d_max:.1f}"] = dict(
                final=self.coverage(policy, d_max),
                curve_t=[float(rows[rows[:, 0] <= g, j].max()) for g in grid_t],
                curve_d=[float(rows[rows[:, 1] <= g, j].max()) for g in grid_d])
        return out
