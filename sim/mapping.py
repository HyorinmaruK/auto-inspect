"""Simulated dome LiDAR with specular dropout and dust/steam backscatter, and the
robot's log-odds occupancy map built from it."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .world import RES, D_INSP, COS_INSP, CONN6

L_HIT, L_MISS, L_MIN, L_MAX = 0.85, -0.4, -2.0, 3.5
L_OCC = 1.2        # occupied only after >= 2 net hits (rejects one-off backscatter)
R_MIN = 0.4        # near-field returns (cage, props, backscatter) are discarded
GAIN_RADIUS = D_INSP


class Lidar:
    def __init__(self, n_az=120, n_el=24, el_min=-60.0, el_max=60.0, rmax=6.0, step=0.05):
        az = np.deg2rad(np.arange(n_az) * 360.0 / n_az)
        el = np.deg2rad(np.linspace(el_min, el_max, n_el))
        A, E = np.meshgrid(az, el, indexing="ij")
        self.dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        self.ts = np.arange(step, rmax + 1e-9, step)
        self.rmax = rmax

    def scan(self, world, pos, rng, dust_mfp=None, p_spec=0.8):
        """Returns (free_flat, hit_flat, hit_range, hit_is_real, cos_incidence) for one sweep."""
        N, S = len(self.dirs), len(self.ts)
        P = pos[None, None, :] + self.ts[None, :, None] * self.dirs[:, None, :]
        idx = np.floor(P / RES).astype(np.int64)
        shp = np.array(world.shape)
        inb = np.all((idx >= 0) & (idx < shp), axis=-1)
        idx = np.clip(idx, 0, shp - 1)
        flat = np.ravel_multi_index((idx[..., 0], idx[..., 1], idx[..., 2]), world.shape)
        occ_along = world.occ.ravel()[flat] | ~inb
        has = occ_along.any(1)
        k_end = np.where(has, occ_along.argmax(1), S)
        hit_flat = flat[np.arange(N), np.minimum(k_end, S - 1)]
        real = has.copy()
        # specular dropout: polished patches return nothing, more so at grazing incidence
        drop = np.zeros(N, bool)
        sp = has & world.specular.ravel()[hit_flat]
        if sp.any():
            nrm = world.normal.reshape(-1, 3)[hit_flat[sp]]
            cos = np.abs(np.sum(nrm * self.dirs[sp], axis=1))
            pd = np.where(cos < 0.707, p_spec, 0.25 * p_spec)
            drop[np.flatnonzero(sp)] = rng.random(sp.sum()) < pd
        # dust / steam: early backscatter return in free space (phantom obstacle)
        if dust_mfp is not None:
            rb = rng.exponential(dust_mfp, N)
            kb = np.floor(rb / (self.ts[1] - self.ts[0])).astype(np.int64)
            scat = (kb < k_end) & (rb > 0.15) & ~drop
            k_end = np.where(scat, kb, k_end)
            hit_flat = np.where(scat, flat[np.arange(N), np.minimum(kb, S - 1)], hit_flat)
            real = real & ~scat
            has = has | scat
        keep = ~drop & (self.ts[np.minimum(k_end, S - 1)] >= R_MIN)
        free_mask = (np.arange(S)[None, :] < k_end[:, None]) & keep[:, None] & inb
        free_flat = np.unique(flat[free_mask])
        hm = has & keep
        cos_inc = np.abs(np.sum(world.normal.reshape(-1, 3)[hit_flat] * self.dirs, axis=1))
        hit_flat, hit_range, real = hit_flat[hm], self.ts[np.minimum(k_end[hm], S - 1)], real[hm]
        self.last_cos = cos_inc[hm]
        self.last_dirs = self.dirs[hm]     # ray directions of the returned hits (sim/camera.py)
        free_flat = np.setdiff1d(free_flat, hit_flat, assume_unique=False)
        return free_flat, hit_flat, hit_range, real, self.last_cos


class BeliefMap:
    def __init__(self, world):
        self.w = world
        n = world.occ.size
        self.L = np.zeros(n, np.float32)
        self.obs = np.zeros(n, bool)
        self.insp_belief = np.zeros(n, bool)   # robot's own record of what it inspected
        self.insp_true = np.zeros(n, bool)     # ground-truth inspected surface voxels
        border = np.ones(world.shape, bool)
        border[1:-1, 1:-1, 1:-1] = False
        self.border = border
        self.n_target = int(world.target.sum())

    def _shift(self, flat, shift):
        idx = np.stack(np.unravel_index(flat, self.w.shape), -1) + shift
        ok = np.all((idx >= 0) & (idx < np.array(self.w.shape)), axis=1)
        out = np.zeros(len(flat), np.int64)
        out[ok] = np.ravel_multi_index(tuple(idx[ok].T), self.w.shape)
        return out, ok

    def integrate(self, free_flat, hit_flat, hit_range, real, cos_inc, shift=None):
        """Fuse one sweep.  `shift` (integer voxels) files the sweep where a drifting pose estimate
        believes it was taken: the map and the robot's own inspection record move with it, the
        ground-truth inspection credit does not."""
        if shift is not None and np.any(shift):
            free_flat, okf = self._shift(free_flat, shift)
            free_flat = free_flat[okf]
            hit_m, okh = self._shift(hit_flat, shift)
        else:
            hit_m, okh = hit_flat, np.ones(len(hit_flat), bool)
        self.L[free_flat] = np.maximum(self.L[free_flat] + L_MISS, L_MIN)
        uh = np.unique(hit_m[okh])
        self.L[uh] = np.minimum(self.L[uh] + L_HIT, L_MAX)
        self.obs[free_flat] = True
        self.obs[uh] = True
        close = (hit_range <= D_INSP) & (cos_inc >= COS_INSP)
        self.insp_belief[hit_m[close & okh]] = True
        tr = hit_flat[close & real]
        self.insp_true[tr[self.w.target.ravel()[tr]]] = True
        self.refresh()

    def refresh(self):
        shp = self.w.shape
        obs = self.obs.reshape(shp)
        L = self.L.reshape(shp)
        self.known_free = obs & (L < 0)
        self.known_occ = obs & (L >= L_OCC)
        unknown = ~obs
        self.clear = ndi.distance_transform_edt(~self.known_occ) * RES - RES / 2
        frontier = self.known_free & ndi.binary_dilation(unknown, structure=CONN6) & ~self.border
        surf_todo = (self.known_occ & ~self.insp_belief.reshape(shp)
                     & ndi.binary_dilation(self.known_free, structure=CONN6))
        G = (frontier | surf_todo).astype(np.float32)
        size = 2 * int(round(GAIN_RADIUS / RES)) + 1
        self.gain = ndi.uniform_filter(G, size=size, mode="constant") * float(size ** 3)

    def coverage(self):
        return self.insp_true.sum() / max(self.n_target, 1)

    def explored(self):
        r = self.w.reach
        return (self.known_free & r).sum() / max(r.sum(), 1)
