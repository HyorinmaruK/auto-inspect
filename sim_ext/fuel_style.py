"""FUEL-style frontier baseline (our reimplementation; NOT the FUEL code).

Follows the structure of FUEL (Zhou, Zhang, Chen & Shen, RA-L 2021, "FUEL: Fast UAV exploration
using incremental frontier structure and hierarchical planning") inside this harness:

* Frontier information structure.  Target voxels are clustered into connected components
  (26-connected); a cluster whose extent along its first principal axis exceeds SPLIT_EXTENT is
  split recursively at its mean along that axis (FUEL's PCA-based splitting).  Clusters smaller
  than MIN_CLUSTER voxels are ignored.
* Viewpoints.  For each cluster, candidate positions are sampled in a cylindrical shell around the
  cluster centroid (radius VP_R_MIN..VP_R_MAX, height +-VP_DZ), kept if traversable under the
  active clearance policy and not already visited, and scored by how many (sub-sampled) cluster
  voxels lie within VIEW_RANGE with a line of sight free of known-occupied voxels.  The best
  candidate is the cluster's viewpoint (FUEL keeps a few ranked viewpoints and also optimises yaw;
  the dome LiDAR sees every azimuth, so yaw is not planned).
* Global tour.  An open asymmetric TSP from the vehicle through all cluster viewpoints is solved
  heuristically (nearest neighbour + 2-opt).  Costs from the vehicle are clearance-weighted
  Dijkstra path costs (the same graph as the other planners); viewpoint-to-viewpoint costs are
  Euclidean distances (FUEL uses A* path lengths maintained incrementally and solves the ATSP with
  LKH).  The vehicle flies the Dijkstra path to the first viewpoint of the tour.
* Not reproduced: the local viewpoint refinement over the next few clusters, the minimum-time
  B-spline trajectory optimisation, and yaw planning.

Targets.  FUEL explores frontiers only; inspection here also needs close views of mapped surface.
Targets are therefore the same informative voxels the harness's other planners use: frontier voxels
plus mapped surface voxels not yet seen at inspection grade (as for NBVP-I).  The clearance policy
(fixed / adaptive with penalty) is shared with the harness, so only the planning structure changes.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from sim.planners import Planner, RES
from sim.world import CONN6

MIN_CLUSTER = 8
SPLIT_EXTENT = 1.5      # [m]
VP_R_MIN, VP_R_MAX, VP_DZ = 0.4, 1.0, 0.5
N_CAND = 24
VIEW_RANGE = 1.0        # inspection distance delta [m]
N_SUB = 40
MAX_CLUSTERS = 40
_C26 = np.ones((3, 3, 3), bool)


class FuelStylePlanner(Planner):
    def __init__(self, structure, inflation, rng, *, rho_min):
        super().__init__("grid", inflation, rng, rho_min=rho_min)
        self.structure = structure
        self.name = f"{structure}_{inflation}"

    # --------------------------------------------------------------- clusters
    def _targets(self, bm):
        shp = bm.w.shape
        unknown = ~bm.obs.reshape(shp)
        frontier = bm.known_free & ndi.binary_dilation(unknown, structure=CONN6) & ~bm.border
        surf = (bm.known_occ & ~bm.insp_belief.reshape(shp)
                & ndi.binary_dilation(bm.known_free, structure=CONN6))
        return frontier | surf

    def _split(self, pts):
        if len(pts) < 2 * MIN_CLUSTER:
            return [pts]
        mu = pts.mean(0)
        X = pts - mu
        w, V = np.linalg.eigh(X.T @ X / len(pts))
        ax = V[:, -1]
        proj = X @ ax
        if proj.max() - proj.min() <= SPLIT_EXTENT:
            return [pts]
        return self._split(pts[proj < 0]) + self._split(pts[proj >= 0])

    def clusters(self, bm):
        T = self._targets(bm)
        lab, n = ndi.label(T, structure=_C26)
        if n == 0:
            return []
        idx = np.flatnonzero(lab)
        lv = lab.ravel()[idx]
        order = np.argsort(lv, kind="stable")
        idx, lv = idx[order], lv[order]
        cuts = np.flatnonzero(np.diff(lv)) + 1
        out = []
        for grp in np.split(idx, cuts):
            if len(grp) < MIN_CLUSTER:
                continue
            pts = (np.stack(np.unravel_index(grp, T.shape), -1) + 0.5) * RES
            out += [p for p in self._split(pts) if len(p) >= MIN_CLUSTER]
        return out

    # ------------------------------------------------------------- viewpoints
    def _los_free(self, occ, a, b):
        """a: (3,), b: (k,3) -> bool (k,) line of sight from a to each b crosses no occupied voxel
        (the target voxel itself and its immediate neighbourhood excluded)."""
        n = 12
        t = np.linspace(0.05, 0.85, n)[None, :, None]
        P = a[None, None, :] + t * (b[:, None, :] - a[None, None, :])
        idx = np.clip(np.floor(P / RES).astype(np.int64), 0, np.array(occ.shape) - 1)
        return ~occ[idx[..., 0], idx[..., 1], idx[..., 2]].any(1)

    def viewpoint(self, cl, trav, occ, visited):
        c = cl.mean(0)
        th = self.rng.uniform(0, 2 * np.pi, N_CAND)
        rr = self.rng.uniform(VP_R_MIN, VP_R_MAX, N_CAND)
        dz = self.rng.uniform(-VP_DZ, VP_DZ, N_CAND)
        cand = np.stack([c[0] + rr * np.cos(th), c[1] + rr * np.sin(th), c[2] + dz], -1)
        ci = np.floor(cand / RES).astype(np.int64)
        shp = np.array(trav.shape)
        ok = np.all((ci >= 0) & (ci < shp), 1)
        cand, ci = cand[ok], ci[ok]
        ok = trav[ci[:, 0], ci[:, 1], ci[:, 2]] & ~visited[ci[:, 0], ci[:, 1], ci[:, 2]]
        cand = cand[ok]
        if len(cand) == 0:
            return None, 0
        sub = cl if len(cl) <= N_SUB else cl[self.rng.choice(len(cl), N_SUB, replace=False)]
        best, bs = None, 0
        for p in cand:
            d = np.linalg.norm(sub - p, axis=1)
            near = d <= VIEW_RANGE
            if not near.any():
                continue
            s = int(self._los_free(occ, p, sub[near]).sum())
            if s > bs:
                best, bs = p, s
        return best, bs

    # ------------------------------------------------------------------- tour
    @staticmethod
    def _tour(c0, D):
        """Open tour from the vehicle: c0 (m,) start costs, D (m,m) symmetric; NN + 2-opt."""
        m = len(c0)
        left = set(range(m))
        cur = int(np.argmin(c0)); order = [cur]; left.discard(cur)
        while left:
            l = np.array(sorted(left))
            nxt = int(l[np.argmin(D[cur, l])]); order.append(nxt); left.discard(nxt); cur = nxt

        def cost(o):
            return c0[o[0]] + sum(D[o[k], o[k + 1]] for k in range(len(o) - 1))
        best = cost(order)
        improved = True
        while improved and m > 2:
            improved = False
            for i in range(0, m - 1):
                for j in range(i + 1, m):
                    o2 = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    c2 = cost(o2)
                    if c2 < best - 1e-9:
                        order, best, improved = o2, c2, True
        return order

    # --------------------------------------------------------------- decision
    def decide(self, bm, pos, visited):
        trav, pen = self.fields(bm)
        shp = trav.shape
        src = tuple(np.clip(np.floor(pos / RES).astype(int), 0, np.array(shp) - 1))
        nodes, node_of, dist, pred = self.grid_search(trav, pen, src)
        cls = self.clusters(bm)
        if not cls:
            return None, False
        # reachable clusters only, nearest first (by path cost to the centroid's voxel neighbourhood)
        occ = bm.known_occ
        trav_r = np.zeros(trav.size, bool)
        trav_r[nodes[np.isfinite(dist)]] = True
        trav_r = trav_r.reshape(shp)
        vps, c0 = [], []
        cents = np.array([c.mean(0) for c in cls])
        dc = np.linalg.norm(cents - pos, axis=1)
        for k in np.argsort(dc)[:MAX_CLUSTERS * 2]:
            p, s = self.viewpoint(cls[k], trav_r, occ, visited)
            if p is None or s == 0:
                continue
            n = node_of[np.ravel_multi_index(tuple(np.floor(p / RES).astype(int)), shp)]
            if n < 0 or not np.isfinite(dist[n]):
                continue
            vps.append((p, n)); c0.append(dist[n])
            if len(vps) >= MAX_CLUSTERS:
                break
        if not vps:
            return None, False
        P = np.array([v[0] for v in vps])
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        order = self._tour(np.array(c0), D)
        goal_node = vps[order[0]][1]
        path = self.extract(nodes, pred, goal_node, shp)
        path = np.vstack([pos[None], path[1:]]) if len(path) > 1 else np.vstack([pos[None], path])
        return self.shortcut(trav, pen, path), False

    def repair(self, bm, pos, goal, visited):
        trav, pen = self.fields(bm)
        p = self.grid_path_to(trav, pen, pos, goal)
        if p is None:
            return self.decide(bm, pos, visited)[0]
        p = np.vstack([pos[None], p[1:]]) if len(p) > 1 else np.vstack([pos[None], p])
        return self.shortcut(trav, pen, p)


def install():
    """Route structure 'fuel' in sim.episode to FuelStylePlanner without modifying sim/."""
    from sim import episode as E
    base = E.Planner
    if getattr(base, "_fuel_wrapped", False):
        return

    def factory(structure, inflation, rng, *, rho_min):
        if structure == "fuel":
            return FuelStylePlanner(structure, inflation, rng, rho_min=rho_min)
        return base(structure, inflation, rng, rho_min=rho_min)
    factory._fuel_wrapped = True
    E.Planner = factory
