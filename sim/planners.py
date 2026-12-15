"""Goal selection and path generation.

Six planners form a 3 x 2 design:
  structure  in {grid, tree, hybrid}
  inflation  in {fixed, adaptive}

  grid    : global grid search.  Dijkstra's algorithm from the vehicle over the
            clearance-weighted voxel graph gives the path cost to every reachable
            voxel; the utility  gain * exp(-LAMBDA * cost)  is maximised over all of
            them and the shortest path to the winner is the plan.  This is
            Dijkstra, not A*: A* is a single-target search guided by a heuristic and
            cannot score every voxel.  (Frontier-style global selection.)
  tree    : receding-horizon tree.  A finite-sample RRT*-style tree (choose-parent
            and rewire steps inside a shrinking radius capped at 1 m) is grown in the
            traversable space around the vehicle; the node with the best utility is
            the goal and its tree branch is the path.  When the local tree finds no
            gain, a larger tree is grown over the whole domain.  The radius constant
            is ad hoc and the sample counts are small, so the asymptotic optimality
            of RRT* does not apply.  (Next-best-view-style selection.)
  hybrid  : the local tree chooses the goal (as in `tree`); the path to it is the
            Dijkstra shortest path on the clearance-weighted graph (the tree branch
            is used only if the goal is not on the grid graph); global selection by
            `grid` is the fallback when the local tree finds no gain.

  fixed   : traversable iff clearance >= RHO_CONS (conservative inflation).
  adaptive: traversable iff clearance >= RHO_MIN; edges are penalised as clearance
            drops below RHO_CONS, so the conservative margin is kept wherever space
            allows and is relaxed only in tightly constrained regions.

Every graph search here is Dijkstra's algorithm run to completion from the
vehicle (scipy.sparse.csgraph.dijkstra); for a point-to-point query A* with an
admissible heuristic would return a path of the same cost with less search effort,
so the repair latencies measured here are those of Dijkstra, not of A*.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .world import RES, R_DRONE

RHO_CONS = 0.25     # conservative inflation radius [m]
RHO_MIN = 0.13      # minimum inflation in tight regions [m]
W_PEN = 3.0         # clearance penalty weight
LAMBDA = 0.25       # distance discount in utility gain * exp(-LAMBDA * cost)
G_MIN = 30.0        # minimum gain (voxels) for a goal to be worth visiting
LOCAL_BOX = 3.0     # half-width of the local tree's sampling box [m]

_OFFS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
         if (dx, dy, dz) > (0, 0, 0)]


class Planner:
    def __init__(self, structure, inflation, rng, *, rho_min=RHO_MIN):
        if inflation == "adaptive" and not R_DRONE <= rho_min < RHO_CONS:
            raise ValueError(f"Adaptive minimum radius must be in [{R_DRONE}, {RHO_CONS}) m")
        self.structure, self.inflation, self.rng = structure, inflation, rng
        self.rho_min = rho_min if inflation == "adaptive" else RHO_CONS
        self.name = f"{structure}_{inflation}"

    # ------------------------------------------------------------------ fields
    def fields(self, bm):
        trav = bm.known_free & (bm.clear >= self.rho_min)
        if self.inflation == "adaptive":
            pen = np.clip((RHO_CONS - bm.clear) / (RHO_CONS - self.rho_min), 0.0, 1.0).astype(np.float32)
        else:
            pen = np.zeros(bm.w.shape, np.float32)
        return trav, pen

    # ------------------------------------------------------------- grid search
    def grid_search(self, trav, pen, src_cell):
        """Dijkstra from src_cell over the traversable, clearance-weighted 26-connected graph."""
        shp = trav.shape
        trav = trav.copy()
        trav[src_cell] = True
        FI = np.arange(trav.size).reshape(shp)
        rows, cols, ws = [], [], []
        for off in _OFFS:
            sa = tuple(slice(max(0, -o), shp[d] - max(0, o)) for d, o in enumerate(off))
            sb = tuple(slice(max(0, o), shp[d] - max(0, -o)) for d, o in enumerate(off))
            m = trav[sa] & trav[sb]
            a, b = FI[sa][m], FI[sb][m]
            length = RES * float(np.sqrt(sum(o * o for o in off)))
            pf = pen.ravel()
            rows.append(a); cols.append(b)
            ws.append(length * (1.0 + W_PEN * 0.5 * (pf[a] + pf[b])))
        nodes = np.flatnonzero(trav)
        node_of = -np.ones(trav.size, np.int64)
        node_of[nodes] = np.arange(len(nodes))
        r = node_of[np.concatenate(rows)]
        c = node_of[np.concatenate(cols)]
        w = np.concatenate(ws)
        G = csr_matrix((w, (r, c)), shape=(len(nodes), len(nodes)))
        src = node_of[np.ravel_multi_index(src_cell, shp)]
        dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
        return nodes, node_of, dist, pred

    @staticmethod
    def extract(nodes, pred, goal_node, shp):
        seq = []
        n = goal_node
        while n >= 0:
            seq.append(nodes[n])
            n = pred[n]
        seq = np.array(seq[::-1])
        return (np.stack(np.unravel_index(seq, shp), -1) + 0.5) * RES

    # ------------------------------------------------------------ validity
    def seg_ok(self, trav, pen, p, q, pen_cap=None):
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / (RES / 2))) + 1)
        pts = p[None] + np.linspace(0, 1, n)[:, None] * (q - p)[None]
        idx = np.floor(pts / RES).astype(np.int64)
        shp = np.array(trav.shape)
        if np.any(idx < 0) or np.any(idx >= shp):
            return False
        t = trav[idx[:, 0], idx[:, 1], idx[:, 2]]
        if not t[1:].all():
            return False
        if pen_cap is not None and pen[idx[:, 0], idx[:, 1], idx[:, 2]][1:].max() > pen_cap + 1e-6:
            return False
        return True

    def seg_cost(self, pen, p, q):
        d = float(np.linalg.norm(q - p))
        n = max(2, int(np.ceil(d / RES)) + 1)
        pts = p[None] + np.linspace(0, 1, n)[:, None] * (q - p)[None]
        idx = np.clip(np.floor(pts / RES).astype(np.int64), 0, np.array(pen.shape) - 1)
        return d * (1.0 + W_PEN * float(pen[idx[:, 0], idx[:, 1], idx[:, 2]].mean()))

    def shortcut(self, trav, pen, pts):
        if len(pts) <= 2:
            return pts
        idx = np.clip(np.floor(pts / RES).astype(np.int64), 0, np.array(trav.shape) - 1)
        pp = pen[idx[:, 0], idx[:, 1], idx[:, 2]]
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = min(len(pts) - 1, i + 40)
            while j > i + 1 and not self.seg_ok(trav, pen, pts[i], pts[j], pen_cap=pp[i:j + 1].max()):
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out)

    # ------------------------------------------------------- RRT*-style tree
    def rrt_star(self, trav, pen, start, gain, visited, box, n_iter, step):
        """Finite-sample RRT*-style tree (choose-parent + rewire, ad hoc radius); returns the best-utility branch."""
        shp = np.array(trav.shape)
        c = np.floor(start / RES).astype(int)
        if box is None:
            cand = np.flatnonzero(trav)
        else:
            h = int(box / RES)
            lo, hi = np.maximum(c - h, 0), np.minimum(c + h + 1, shp)
            sub = np.zeros(trav.shape, bool)
            sub[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
            cand = np.flatnonzero(trav & sub)
        if len(cand) == 0:
            return None
        pick = cand[self.rng.integers(0, len(cand), n_iter)]
        samples = (np.stack(np.unravel_index(pick, trav.shape), -1)
                   + self.rng.uniform(0.15, 0.85, (n_iter, 3))) * RES
        V = np.zeros((n_iter + 1, 3)); V[0] = start
        parent = -np.ones(n_iter + 1, np.int64)
        cost = np.zeros(n_iter + 1)
        ecost = np.zeros(n_iter + 1)
        n = 1
        for x in samples:
            d = np.linalg.norm(V[:n] - x, axis=1)
            near_i = int(np.argmin(d))
            if d[near_i] > step:
                x = V[near_i] + (x - V[near_i]) * (step / d[near_i])
                d = np.linalg.norm(V[:n] - x, axis=1)
            rn = min(3.0 * (np.log(n + 1) / (n + 1)) ** (1 / 3), 1.0)
            near = np.flatnonzero(d <= max(rn, d[near_i] + 1e-9))
            near = near[np.argsort(cost[near] + d[near])]
            best = -1
            for j in near:
                if self.seg_ok(trav, pen, V[j], x):
                    best = j
                    break
            if best < 0:
                continue
            V[n] = x; parent[n] = best
            ecost[n] = self.seg_cost(pen, V[best], x)
            cost[n] = cost[best] + ecost[n]
            for j in near:      # rewire
                if j == best:
                    continue
                ec = self.seg_cost(pen, x, V[j])
                if cost[n] + ec < cost[j] and self.seg_ok(trav, pen, x, V[j]):
                    parent[j] = n; ecost[j] = ec; cost[j] = cost[n] + ec
            n += 1
        V, parent, ecost = V[:n], parent[:n], ecost[:n]
        # rewiring leaves descendants' costs stale: recompute along parent pointers
        cost = np.full(n, np.nan); cost[0] = 0.0
        for k in range(1, n):
            chain, j = [], k
            while np.isnan(cost[j]) and len(chain) <= n:
                chain.append(j); j = int(parent[j])
            for m in reversed(chain):
                cost[m] = cost[int(parent[m])] + ecost[m]
        idx = np.clip(np.floor(V / RES).astype(int), 0, shp - 1)
        g = gain[idx[:, 0], idx[:, 1], idx[:, 2]].copy()
        g[visited[idx[:, 0], idx[:, 1], idx[:, 2]]] = 0
        g[0] = 0
        u = g * np.exp(-LAMBDA * cost)
        u[(g < G_MIN) | ~np.isfinite(u)] = -1
        k = int(np.argmax(u))
        if u[k] <= 0:
            return None
        path = [V[k]]
        while parent[k] >= 0 and len(path) <= n:
            k = int(parent[k]); path.append(V[k])
        return np.array(path[::-1])

    # ------------------------------------------------------------ decisions
    def grid_select(self, trav, pen, bm, pos, visited):
        src = tuple(np.clip(np.floor(pos / RES).astype(int), 0, np.array(trav.shape) - 1))
        nodes, node_of, dist, pred = self.grid_search(trav, pen, src)
        g = bm.gain.ravel()[nodes].copy()
        g[visited.ravel()[nodes]] = 0
        u = np.where(np.isfinite(dist) & (g >= G_MIN), g * np.exp(-LAMBDA * np.nan_to_num(dist, posinf=1e9)), -1)
        k = int(np.argmax(u))
        if u[k] <= 0:
            return None
        return self.extract(nodes, pred, k, trav.shape)

    def grid_path_to(self, trav, pen, pos, goal):
        shp = trav.shape
        src = tuple(np.clip(np.floor(pos / RES).astype(int), 0, np.array(shp) - 1))
        gc = np.ravel_multi_index(tuple(np.clip(np.floor(goal / RES).astype(int), 0, np.array(shp) - 1)), shp)
        if not trav.ravel()[gc]:
            return None
        nodes, node_of, dist, pred = self.grid_search(trav, pen, src)
        k = node_of[gc]
        if k < 0 or not np.isfinite(dist[k]):
            return None
        return self.extract(nodes, pred, k, shp)

    def decide(self, bm, pos, visited):
        """Returns (path, used_global_fallback) or (None, _) when nothing is left."""
        trav, pen = self.fields(bm)
        path, fallback = None, False
        if self.structure == "grid":
            path = self.grid_select(trav, pen, bm, pos, visited)
        else:
            branch = self.rrt_star(trav, pen, pos, bm.gain, visited, LOCAL_BOX, 300, 0.6)
            if branch is not None:
                if self.structure == "tree":
                    path = branch
                else:
                    path = self.grid_path_to(trav, pen, pos, branch[-1])
                    if path is None:
                        path = branch
            else:
                fallback = True
                if self.structure == "tree":
                    path = self.rrt_star(trav, pen, pos, bm.gain, visited, None, 1200, 0.8)
                else:
                    path = self.grid_select(trav, pen, bm, pos, visited)
        if path is None:
            return None, fallback
        path = np.vstack([pos[None], path[1:]]) if len(path) > 1 else np.vstack([pos[None], path])
        return self.shortcut(trav, pen, path), fallback

    def repair(self, bm, pos, goal, visited):
        """Path repair after the current path is invalidated by new map data."""
        if self.structure == "tree":
            return self.decide(bm, pos, visited)[0]
        trav, pen = self.fields(bm)
        p = self.grid_path_to(trav, pen, pos, goal)
        if p is None:
            return self.decide(bm, pos, visited)[0]
        p = np.vstack([pos[None], p[1:]]) if len(p) > 1 else np.vstack([pos[None], p])
        return self.shortcut(trav, pen, p)

    def path_valid(self, bm, path):
        trav, _ = self.fields(bm)
        for p, q in zip(path[:-1], path[1:]):
            if not self.seg_ok(trav, None, p, q):
                return False
        return True
