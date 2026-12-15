"""Receding-horizon next-best-view planner (NBVP; Bircher et al., ICRA 2016), ported to this harness.

The port follows the authors' reference implementation (github.com/ethz-asl/nbvplanner:
nbvplanner/src/rrt.cpp, nbvplanner/include/nbvplanner/nbvp.hpp) and its default parameters
(interface_nbvp_rotors/resource/exploration.yaml):

* Plain RRT, regrown at every call.  A sample is drawn uniformly in a sphere around the root
  whose radius is the diagonal of the exploration box (samples outside the box are rejected),
  attached to its nearest node, and moved to at most EXTENSION_RANGE = 1.0 m from it.  The edge
  is accepted only if the segment, extended by OVERSHOOT = 0.5 m, is collision-free in known
  free space.
* Node gain  g(n) = g(parent) + Visible(n) * exp(-DEGRESSIVE * d(n)),  with d(n) the path length
  from the root and DEGRESSIVE = 0.5.  Visible(n) is the number of unknown voxels within
  GAIN_RANGE = 1.5 m of n whose line of sight from n crosses no occupied voxel, times the voxel
  volume (the reference implementation's igUnmapped = 1, igFree = igOccupied = 0).
* The tree grows to at least INIT_ITERS = 15 nodes and on until some node has gain above
  ZERO_GAIN = 0.  If more than CUTOFF_ITERS = 200 nodes are added without gain, exploration is
  complete.  After 1000 * (nodes + 1) failed samples the planner gives up for this call.
* Only the first edge of the best branch is executed.  The rest of the best branch is stored
  and re-inserted (collision-checked, gain recomputed) at the next call, whose root is the end of
  the executed edge.

Adaptations, all shared with the harness's other planners:

* Collision volume: the clearance policy replaces NBVP's bounding box.  An edge sample must lie
  on a known-free voxel whose believed clearance is at least rho_min (0.25 m for the fixed
  policy).  Under the adaptive policy the clearance penalty scales edge lengths in d(n), exactly
  as it scales edge costs for the other planners.
* Sensor: the gain uses the vehicle's dome LiDAR, which sees every azimuth, instead of a 90 x 60
  degree camera frustum, so yaw is not sampled.
* Termination: the harness's rule (three empty decisions separated by a hover and re-scan)
  instead of shutting down after the first empty call.

`nbvp` is NBVP as published (exploration gain only).  `nbvpi` additionally counts mapped
surface voxels not yet seen at inspection grade, the occupied-voxel term the reference
implementation exposes (igOccupied) but sets to 0; it is the inspection-aware variant.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .planners import Planner
from .world import CONN6, RES

EXTENSION_RANGE = 1.0   # [m]
OVERSHOOT = 0.5         # [m]
DEGRESSIVE = 0.5        # [1/m]
GAIN_RANGE = 1.5        # [m]
INIT_ITERS = 15
CUTOFF_ITERS = 200
ZERO_GAIN = 0.0
NBVP_STRUCTURES = ("nbvp", "nbvpi")


def _gain_stencil(radius_vox):
    """Voxel offsets within the gain sphere, and for each the voxels its line of sight crosses."""
    r = int(radius_vox)
    g = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = np.linalg.norm(g, axis=1)
    offs = g[(d <= radius_vox) & (d > 0)]
    n_steps = int(np.ceil(radius_vox * 2)) + 1
    t = (np.arange(1, n_steps) / n_steps)[None, :, None]          # strictly inside (0, 1)
    los = np.rint(offs[:, None, :] * t).astype(np.int64)          # (n_offs, n_steps-1, 3)
    endpoint = np.all(los == offs[:, None, :], axis=-1)           # do not test the target itself
    origin = np.all(los == 0, axis=-1)                            # nor the node's own voxel
    valid = ~(endpoint | origin)
    return offs.astype(np.int64), los, valid


class NBVPPlanner(Planner):
    """NBVP behind the harness's planner interface (decide / repair / path_valid)."""

    goal_gain_check = False   # NBVP replans after every edge; the harness's goal check does not apply

    def __init__(self, structure, inflation, rng, *, rho_min):
        if structure not in NBVP_STRUCTURES:
            raise ValueError(structure)
        super().__init__(structure, inflation, rng, rho_min=rho_min)
        self.inspection = structure == "nbvpi"
        self.offs, self.los, self.los_valid = _gain_stencil(GAIN_RANGE / RES)
        self.memory = []          # remainder of the previous best branch, root side first

    # ------------------------------------------------------------------ gain
    def _gain(self, bm, cell, occ, interest):
        shp = np.array(occ.shape)
        tgt = cell[None] + self.offs
        inb = np.all((tgt >= 0) & (tgt < shp), axis=1)
        tgt_c = np.clip(tgt, 0, shp - 1)
        hit = interest[tgt_c[:, 0], tgt_c[:, 1], tgt_c[:, 2]] & inb
        if not hit.any():
            return 0.0
        los = cell[None, None] + self.los[hit]
        los_c = np.clip(los, 0, shp - 1)
        blocked = (occ[los_c[..., 0], los_c[..., 1], los_c[..., 2]] & self.los_valid[hit]).any(axis=1)
        return float((~blocked).sum()) * RES ** 3

    def _interest(self, bm):
        unknown = ~bm.obs.reshape(bm.w.shape)
        if not self.inspection:
            return unknown
        todo = (bm.known_occ & ~bm.insp_belief.reshape(bm.w.shape)
                & ndi.binary_dilation(bm.known_free, structure=CONN6))
        return unknown | todo

    # -------------------------------------------------------------- collision
    def _edge_ok(self, trav, p, q):
        v = q - p
        n = np.linalg.norm(v)
        if n < 1e-9:
            return False
        end = q + v / n * OVERSHOOT
        return self.seg_ok(trav, None, p, end)

    # ----------------------------------------------------------------- decide
    def decide(self, bm, pos, visited):
        trav, pen = self.fields(bm)
        occ = bm.known_occ
        interest = self._interest(bm)
        shp = np.array(trav.shape)
        lo = np.full(3, self.rho_min)
        hi = shp * RES - self.rho_min
        radius = float(np.linalg.norm(shp * RES))

        V = [pos.copy()]; parent = [-1]; dist = [0.0]; gain = [ZERO_GAIN]
        best, best_gain = 0, ZERO_GAIN

        def add(x, j):
            nonlocal best, best_gain
            v = x - V[j]
            n = np.linalg.norm(v)
            if n > EXTENSION_RANGE:
                x = V[j] + v * (EXTENSION_RANGE / n)
            if not self._edge_ok(trav, V[j], x):
                return False
            d = dist[j] + self.seg_cost(pen, V[j], x)
            cell = np.clip(np.floor(x / RES).astype(np.int64), 0, shp - 1)
            g = gain[j] + self._gain(bm, cell, occ, interest) * np.exp(-DEGRESSIVE * d)
            V.append(x); parent.append(j); dist.append(d); gain.append(g)
            if g > best_gain:
                best, best_gain = len(V) - 1, g
            return True

        for x in self.memory:                       # re-insert the previous best branch
            Va = np.asarray(V)
            add(np.asarray(x, float), int(np.argmin(np.linalg.norm(Va - x, axis=1))))
        counter = len(V) - 1

        loop = 0
        while best_gain <= ZERO_GAIN or counter < INIT_ITERS:
            if counter > CUTOFF_ITERS:
                self.memory = []
                return None, False                  # no gain anywhere: exploration complete
            if loop > 1000 * (counter + 1):
                self.memory = []
                return None, False
            loop += 1
            while True:   # as in RrtTree::iterate, rejection sampling is not a failed iteration
                u = self.rng.uniform(-1.0, 1.0, 3)
                if u @ u > 1.0:
                    continue
                x = pos + radius * u
                if np.all(x >= lo) and np.all(x <= hi):
                    break
            Va = np.asarray(V)
            if add(x, int(np.argmin(np.linalg.norm(Va - x, axis=1)))):
                counter += 1

        branch = []
        k = best
        while k > 0:
            branch.append(k); k = parent[k]
        branch = branch[::-1]                       # first node after the root, ..., best
        self.memory = [V[k].copy() for k in branch[1:]]
        first = V[branch[0]]
        return np.vstack([pos[None], first[None]]), False

    def repair(self, bm, pos, goal, visited):
        return self.decide(bm, pos, visited)[0]
