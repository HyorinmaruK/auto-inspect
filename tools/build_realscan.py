"""Reconstruct a voxel world from a real ballast-tank flight (NTNU ballast water tank dataset).

    python tools/build_realscan.py BAG NAME [--every 2]

BAG is one rosbag of the dataset released with Dharmadhikari et al. (2024),
huggingface.co/datasets/ntnu-arl/ballast_water_tank_dataset (BSD-3-Clause), recorded by the
RMF-Owl aerial robot.  The script needs `rosbags` (requirements-realscan.txt) but no ROS.

Pipeline:
  1. Poses: /msf_core/odometry (world <- imu, 200 Hz), composed with the static imu_frame <-
     os_sensor extrinsic from /tf_static.  Only the longest stretch in which the odometry implies
     no speed above V_MAX is used, which drops SLAM divergence and re-initialisation.  Positions are interpolated linearly, orientations by
     slerp, per block of 64 LiDAR columns (motion de-skew with the Ouster per-point time).
  2. Evidence: every EVERY-th sweep of /os_cloud_node/points (Ouster OS0-64, 64 x 512).  Returns
     with range in [R_NEAR, R_FAR] count as hits in a 0.1 m grid; free space is carved along a
     subsample of the rays (every 2nd ring and 4th column), OctoMap style.
  3. World: a voxel is occupied if it has >= 2 hits and hits >= 0.3 (hits + misses); free if
     carved at least twice and not occupied.  Free voxels connected to the flown trajectory form
     the interior; everything else (including never-observed space) is solid.  Inspection
     targets are occupied voxels that were actually hit and face the interior, so the boundary of
     unobserved space is solid but never counted as a surface to inspect.

Writes data/realscan/NAME.npz: occ (bool), target (bool), start, trajectory (t, x, y, z in the
grid frame), the inspection camera's orientation along it (cam_q, quaternions x y z w: odometry
attitude composed with the static imu_frame <- cam0 extrinsic), and provenance (bag file name and
size, parameters).  The grid frame has its origin
at the minimum corner of the interior's bounding box, padded by PAD voxels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation, Slerp

RES = 0.10
R_NEAR, R_FAR = 0.5, 15.0     # [m] drop the cage/propellers and very long, sparse returns
PAD = 3                       # voxels of solid padding around the interior
CARVE_RING, CARVE_COL = 2, 4  # ray subsampling for free-space carving
BLOCKS = 8                    # de-skew blocks per sweep (64 columns each)
V_MAX = 2.5                   # [m/s] odometry implying faster motion is treated as diverged
TOPIC_PTS = "/os_cloud_node/points"
TOPIC_ODOM = "/msf_core/odometry"


def read_bag(path, every):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    ts = get_typestore(Stores.ROS1_NOETIC)
    odo_t, odo_p, odo_q, extr, cam, sweeps = [], [], [], None, None, []
    with Reader(path) as r:
        conns = [c for c in r.connections if c.topic in (TOPIC_PTS, TOPIC_ODOM, "/tf_static")]
        for c in conns:
            ts.register(get_types_from_msg(c.msgdef.data, c.msgtype))
        n_pts = 0
        for c, _, raw in r.messages(connections=conns):
            m = ts.deserialize_ros1(raw, c.msgtype)
            if c.topic == "/tf_static":
                for tr in m.transforms:
                    q, tt = tr.transform.rotation, tr.transform.translation
                    if tr.header.frame_id == "imu_frame" and tr.child_frame_id == "os_sensor":
                        extr = (Rotation.from_quat([q.x, q.y, q.z, q.w]), np.array([tt.x, tt.y, tt.z]))
                    elif tr.header.frame_id == "imu_frame" and tr.child_frame_id == "cam0":
                        cam = [q.x, q.y, q.z, q.w]
            elif c.topic == TOPIC_ODOM:
                p, q = m.pose.pose.position, m.pose.pose.orientation
                odo_t.append(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
                odo_p.append((p.x, p.y, p.z)); odo_q.append((q.x, q.y, q.z, q.w))
            else:
                n_pts += 1
                if (n_pts - 1) % every:
                    continue
                dt = np.dtype({"names": ["x", "y", "z", "t", "range"],
                               "formats": ["<f4", "<f4", "<f4", "<u4", "<u4"],
                               "offsets": [0, 4, 8, 20, 32], "itemsize": m.point_step})
                a = np.frombuffer(bytes(m.data), dtype=dt).reshape(m.height, m.width)
                stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                sweeps.append((stamp, np.stack([a["x"], a["y"], a["z"]], -1).astype(np.float32),
                               (a["t"] * 1e-9).astype(np.float32), (a["range"] * 1e-3).astype(np.float32)))
    if extr is None or cam is None:
        raise SystemExit("no imu_frame -> os_sensor or imu_frame -> cam0 transform in /tf_static")
    order = np.argsort(odo_t)
    return (np.asarray(odo_t)[order], np.asarray(odo_p)[order], np.asarray(odo_q)[order], extr, cam, sweeps)


def camera_attitude(poses, traj_t, cam):
    """Orientation of the inspection camera (cam0) along the trajectory, quaternions x y z w."""
    R_wi, _ = poses(traj_t)
    return (R_wi * Rotation.from_quat(cam)).as_quat()


class Poses:
    def __init__(self, t, p, q):
        keep = np.concatenate([[True], np.diff(t) > 0])
        self.t, self.p = t[keep], p[keep]
        self.slerp = Slerp(self.t, Rotation.from_quat(q[keep]))

    def __call__(self, tq):
        tq = np.clip(tq, self.t[0], self.t[-1])
        p = np.stack([np.interp(tq, self.t, self.p[:, k]) for k in range(3)], -1)
        return self.slerp(tq), p


def transform_sweeps(poses, extr, sweeps):
    """Yields (sensor origin per point, endpoint per point, valid mask, ring/col indices) in world."""
    R_is, t_is = extr
    for stamp, xyz, toff, rng in sweeps:
        h, w, _ = xyz.shape
        valid = (rng >= R_NEAR) & (rng <= R_FAR)
        cols = np.arange(w)
        blk = np.minimum(cols * BLOCKS // w, BLOCKS - 1)
        ends = np.empty_like(xyz); orig = np.empty_like(xyz)
        for b in range(BLOCKS):
            sel = blk == b
            tb = stamp + float(np.median(toff[:, sel]))
            R_wi, p_wi = poses(np.array([tb]))
            R_ws = R_wi[0] * R_is
            o = R_wi[0].apply(t_is) + p_wi[0]
            pts = xyz[:, sel].reshape(-1, 3).astype(np.float64)
            ends[:, sel] = (R_ws.apply(pts) + o).reshape(h, -1, 3)
            orig[:, sel] = o
        yield orig, ends, valid


def plausible_interval(poses, v_max=V_MAX):
    """Longest time interval in which the odometry never implies a speed above v_max.

    Onboard SLAM can diverge and re-initialise (fpso2_auto_4 jumps at 15 m/s in its first
    seconds); sweeps registered with such poses would smear phantom geometry into the map."""
    tt = np.arange(poses.t[0], poses.t[-1], 0.05)
    _, pp = poses(tt)
    k = 10                                                   # 0.5 s window
    v = np.linalg.norm(pp[k:] - pp[:-k], axis=1) / (tt[k:] - tt[:-k])
    good = np.concatenate([v <= v_max, np.ones(k, bool)])
    best, run_start, best_span = (0, len(tt)), None, 0
    for i, g in enumerate(np.append(good, False)):
        if g and run_start is None:
            run_start = i
        elif not g and run_start is not None:
            if i - run_start > best_span:
                best, best_span = (run_start, i), i - run_start
            run_start = None
    a, b = best
    return float(tt[a] + (1.0 if a > 0 else 0.0)), float(tt[b - 1]), float(v.max())


def build(bag, name, every, ratio=0.3, evidence=None):
    t, p, q, extr, cam, sweeps = read_bag(bag, every)
    poses = Poses(t, p, q)
    t_a, t_b, v_peak = plausible_interval(poses)
    sweeps = [s for s in sweeps if t_a <= s[0] <= t_b]
    excluded_s = float((t_a - poses.t[0]) + (poses.t[-1] - t_b))
    print(f"plausible odometry {t_a - poses.t[0]:.1f}-{t_b - poses.t[0]:.1f} s (peak speed {v_peak:.1f} m/s); "
          f"{len(sweeps)} sweeps kept", file=sys.stderr)
    traj_t = np.arange(t_a, t_b, 0.05)
    _, traj = poses(traj_t)
    cam_q = camera_attitude(poses, traj_t, cam)
    # pass 1: bounds from the valid endpoints
    lo, hi = traj.min(0), traj.max(0)
    all_end = []
    for orig, ends, valid in transform_sweeps(poses, extr, sweeps):
        e = ends[valid]
        all_end.append(e[:: max(1, len(e) // 4000)])
    e = np.concatenate(all_end)
    lo = np.minimum(lo, np.percentile(e, 0.5, axis=0)) - 0.5
    hi = np.maximum(hi, np.percentile(e, 99.5, axis=0)) + 0.5
    shape = tuple(int(x) for x in np.ceil((hi - lo) / RES))
    n = int(np.prod(shape))
    print(f"grid {shape} = {n / 1e6:.1f} M voxels, {len(sweeps)} sweeps", file=sys.stderr)
    hits = np.zeros(n, np.int32); miss = np.zeros(n, np.int32)

    def flat(pts):
        idx = np.floor((pts - lo) / RES).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=-1)
        return np.ravel_multi_index(tuple(idx[ok].T), shape), ok

    for k, (orig, ends, valid) in enumerate(transform_sweeps(poses, extr, sweeps)):
        f, _ = flat(ends[valid])
        u, cnt = np.unique(f, return_counts=True)
        hits[u] += cnt.astype(np.int32)
        sub = valid[::CARVE_RING, ::CARVE_COL]
        o = orig[::CARVE_RING, ::CARVE_COL][sub]; d = ends[::CARVE_RING, ::CARVE_COL][sub] - o
        L = np.linalg.norm(d, axis=1)
        steps = np.arange(0.0, L.max() if len(L) else 0.0, RES / 2)
        for s0 in range(0, len(steps), 64):
            s = steps[s0:s0 + 64]
            frac = s[None, :] / L[:, None]
            inside = frac < 1.0 - (RES / 2) / L[:, None]          # stop short of the endpoint voxel
            pts = o[:, None, :] + frac[..., None] * d[:, None, :]
            fi, ok = flat(pts[inside])
            miss[np.unique(fi)] += 1
        if k % 50 == 0:
            print(f"  sweep {k}/{len(sweeps)}", file=sys.stderr)
    hits = hits.reshape(shape); miss = miss.reshape(shape)
    if evidence:
        np.savez_compressed(evidence, hits=hits, miss=miss, lo=lo, traj=traj, traj_t=traj_t)
    scanned_occ = (hits >= 2) & (hits >= ratio * (hits + miss))
    free = (miss >= 2) & ~scanned_occ
    # interior: free space connected to the flown trajectory
    lab, _ = ndi.label(free, structure=np.ones((3, 3, 3), bool))
    tidx = np.floor((traj - lo) / RES).astype(np.int64)
    tidx = tidx[np.all((tidx >= 0) & (tidx < np.array(shape)), 1)]
    labels = np.unique(lab[tuple(tidx.T)])
    labels = labels[labels > 0]
    interior = np.isin(lab, labels)
    # crop to the interior's bounding box, pad with solid
    nz = np.argwhere(interior)
    a, b = nz.min(0) - PAD, nz.max(0) + PAD + 1
    a = np.maximum(a, 0); b = np.minimum(b, np.array(shape))
    sl = tuple(slice(int(x), int(y)) for x, y in zip(a, b))
    interior, scanned_occ = interior[sl], scanned_occ[sl]
    origin = lo + a * RES
    occ = ~interior
    occ[[0, -1], :, :] = True; occ[:, [0, -1], :] = True; occ[:, :, [0, -1]] = True
    target = scanned_occ & occ & ndi.binary_dilation(~occ, structure=ndi.generate_binary_structure(3, 1))
    traj_g = traj - origin
    os.makedirs("data/realscan", exist_ok=True)
    meta = dict(name=name, bag=os.path.basename(bag), bag_bytes=os.path.getsize(bag), every=every, occ_ratio=ratio,
                res=RES, r_near=R_NEAR, r_far=R_FAR, carve=[CARVE_RING, CARVE_COL], blocks=BLOCKS,
                odometry=TOPIC_ODOM, points=TOPIC_PTS, shape=list(occ.shape),
                flight_s=float(t_b - t_a), excluded_odometry_s=excluded_s, odometry_peak_speed=v_peak, v_max=V_MAX,
                path_m=float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum()),
                interior_voxels=int((~occ).sum()), target_voxels=int(target.sum()),
                camera=dict(frame="cam0", q_imu_cam=[float(x) for x in cam]),
                dataset="huggingface.co/datasets/ntnu-arl/ballast_water_tank_dataset (BSD-3-Clause)")
    np.savez_compressed(f"data/realscan/{name}.npz", occ=np.packbits(occ), target=np.packbits(target),
                        shape=np.array(occ.shape), start=traj_g[0], traj_t=traj_t - traj_t[0], traj=traj_g,
                        cam_q=cam_q, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("name"); ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--ratio", type=float, default=0.3, help="occupied if hits >= ratio * (hits + misses)")
    ap.add_argument("--evidence", help="also save the raw hit/miss counts to this .npz")
    args = ap.parse_args()
    build(args.bag, args.name, args.every, args.ratio, args.evidence)
