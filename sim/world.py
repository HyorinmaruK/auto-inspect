"""Confined-space interiors: procedurally generated storage tanks and boilers, and ship
ballast-tank sections reconstructed from real flights (data/realscan, tools/build_realscan.py).

Ground truth is a boolean voxel grid at RES metres; voxel (i, j, k) has its centre
at ((i + .5) RES, (j + .5) RES, (k + .5) RES).  Everything outside the vessel shell
is solid, so the domain border is always occupied.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

RES = 0.10          # map / world voxel size [m]
R_DRONE = 0.10      # collision radius of the caged micro-drone [m]
D_INSP = 1.0        # max stand-off at which a surface counts as inspected [m]
COS_INSP = 0.5      # max incidence angle 60 deg for an inspection-grade view

CONN6 = ndi.generate_binary_structure(3, 1)
CONN26 = np.ones((3, 3, 3), dtype=bool)


class World:
    def __init__(self, occ, specular_frac, start, kind, params, rng, target_mask=None):
        self.occ = occ
        self.shape = occ.shape
        self.kind = kind
        self.params = dict(params)
        free = ~occ
        # clearance of a free voxel centre to the nearest occupied voxel surface
        self.clear = ndi.distance_transform_edt(free) * RES - RES / 2
        self.start = self._safe_start(np.asarray(start, float))
        s = self.cell(self.start)
        lab, _ = ndi.label(free & (self.clear >= R_DRONE), structure=CONN26)
        self.reach = lab == lab[s]
        for rho, key in ((0.13, "reach_rho_min"), (0.25, "reach_rho_cons")):
            self.params[key] = self.connected_share(rho)
        self.surface = occ & ndi.binary_dilation(free, structure=CONN6)
        d_reach = ndi.distance_transform_edt(~self.reach) * RES
        # inspection targets: surface voxels within stand-off of drone-reachable space
        self.target = self.surface & (d_reach <= D_INSP)
        if target_mask is not None:          # real scans: only surfaces the robot actually hit
            self.target &= target_mask
        # surface normals from the smoothed occupancy gradient (for specular dropout)
        sm = ndi.gaussian_filter(occ.astype(np.float32), 1.0)
        g = np.stack(np.gradient(sm), axis=-1)
        n = np.linalg.norm(g, axis=-1, keepdims=True)
        self.normal = (g / np.maximum(n, 1e-6)).astype(np.float32)
        # specular patches: thresholded smooth random field covering `specular_frac`
        field = ndi.gaussian_filter(rng.standard_normal(occ.shape).astype(np.float32), 3.0)
        thr = np.quantile(field[self.surface], 1 - specular_frac) if specular_frac > 0 else np.inf
        self.specular = self.surface & (field >= thr)
        self.params["specular_frac"] = float(specular_frac)

    def cell(self, p):
        return tuple(np.clip((np.asarray(p) / RES).astype(int), 0, np.array(self.shape) - 1))

    def connected_share(self, rho):
        """Ground-truth start component at radius rho, relative to cage reachability."""
        labels, _ = ndi.label(~self.occ & (self.clear >= rho), structure=CONN26)
        start_label = labels[self.cell(self.start)]
        return float((labels == start_label).sum() / self.reach.sum()) if start_label else 0.0

    def _safe_start(self, p):
        c = np.array(self.cell(p))
        lo = np.maximum(c - 6, 0)
        hi = np.minimum(c + 7, self.shape)
        sub = self.clear[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        k = np.unravel_index(np.argmax(sub), sub.shape)
        return (lo + np.array(k) + 0.5) * RES


def _grid(lx, ly, lz):
    n = [int(np.ceil(v / RES)) for v in (lx, ly, lz)]
    axes = [(np.arange(k) + 0.5) * RES for k in n]
    return np.meshgrid(*axes, indexing="ij")


def _vpipe(X, Y, Z, px, py, r, z_lo, z_hi):
    return (np.hypot(X - px, Y - py) <= r + RES / 2) & (Z >= z_lo) & (Z <= z_hi)


def make_tank(rng):
    """Vertical cylindrical storage tank with heating-coil ring, segmental baffles
    and an agitator shaft with impeller."""
    R = rng.uniform(2.0, 3.0)
    H = rng.uniform(3.5, 5.0)
    pad = 0.3
    L = 2 * R + 2 * pad
    X, Y, Z = _grid(L, L, H + 2 * pad)
    cx = cy = L / 2
    z0, z1 = pad, pad + H
    occ = (np.hypot(X - cx, Y - cy) > R) | (Z < z0) | (Z > z1)
    # heating-coil ring of vertical pipes close to the shell
    a = rng.uniform(0.32, 0.45)
    Rc = R - a
    pitch = rng.uniform(0.30, 0.50)
    n_coil = int(2 * np.pi * Rc / pitch)
    coil_top = z0 + rng.uniform(0.5, 0.8) * H
    ph = rng.uniform(0, 2 * np.pi)
    for k in range(n_coil):
        t = ph + 2 * np.pi * k / n_coil
        occ |= _vpipe(X, Y, Z, cx + Rc * np.cos(t), cy + Rc * np.sin(t), 0.04, z0 + 0.3, coil_top)
    # radial wall baffles (standard in agitated vessels), 4 at 90 deg
    wb = rng.uniform(0, np.pi / 2)
    rr = np.hypot(X - cx, Y - cy)
    ang = np.arctan2(Y - cy, X - cx)
    for k in range(4):
        t = wb + k * np.pi / 2
        perp = np.abs(-(X - cx) * np.sin(t) + (Y - cy) * np.cos(t))
        along = (X - cx) * np.cos(t) + (Y - cy) * np.sin(t)
        occ |= (perp <= 0.05) & (along > 0) & (rr >= R - 0.25) & (Z >= z0) & (Z <= z1 - 0.3)
    # segmental baffles (horizontal plates leaving an open segment of height h_open)
    n_b = int(rng.integers(1, 3))
    th = rng.uniform(0, 2 * np.pi)
    zs = np.linspace(z0 + 0.4 * H, z0 + 0.85 * H, n_b)
    h_open = rng.uniform(0.7, 1.1)
    for i, zb in enumerate(zs):
        u = th + np.pi * i
        proj = (X - cx) * np.cos(u) + (Y - cy) * np.sin(u)
        occ |= (np.abs(Z - zb) <= 0.05) & (proj < R - h_open)
    # agitator shaft from the roof with an impeller disc
    shaft_bot = z0 + rng.uniform(0.35, 0.55) * H
    occ |= _vpipe(X, Y, Z, cx, cy, 0.05, shaft_bot, z1)
    occ |= (np.hypot(X - cx, Y - cy) <= rng.uniform(0.3, 0.5)) & (np.abs(Z - shaft_bot) <= 0.05)
    start = (cx + (R - 0.8), cy, z0 + 0.6)
    params = dict(R=R, H=H, coil_gap=a, coil_pitch=pitch, n_coil=n_coil,
                  n_baffles=n_b, h_open=h_open)
    spec = rng.uniform(0.2, 0.6)   # coated / polished shell: more specular
    return occ, spec, start, params


def make_boiler(rng):
    """Rectangular boiler furnace with pendant tube banks hanging from the roof."""
    Lx = rng.uniform(3.6, 4.6)
    Ly = rng.uniform(3.0, 4.0)
    H = rng.uniform(4.0, 5.0)
    pad = 0.3
    X, Y, Z = _grid(Lx + 2 * pad, Ly + 2 * pad, H + 2 * pad)
    x0, y0, z0 = pad, pad, pad
    occ = ((X < x0) | (X > x0 + Lx) | (Y < y0) | (Y > y0 + Ly) | (Z < z0) | (Z > z0 + H))
    pitch = rng.uniform(0.30, 0.50)
    n_banks = int(rng.integers(2, 5))
    banks = []
    xc = x0 + 1.0
    for b in range(n_banks):
        rows = int(rng.integers(2, 4))
        depth = (rows - 1) * pitch
        if xc + depth > x0 + Lx - 0.4:
            break
        z_bot = z0 + rng.uniform(0.9, 1.5)
        for r in range(rows):
            px = xc + r * pitch
            ys = np.arange(y0 + rng.uniform(0.1, pitch), y0 + Ly - 0.05, pitch)
            for py in ys:
                occ |= _vpipe(X, Y, Z, px, py, 0.03, z_bot, z0 + H)
        banks.append(dict(x=xc, rows=rows, z_bot=z_bot - z0))
        xc += depth + rng.uniform(0.6, 0.9)
    start = (x0 + 0.5, y0 + Ly / 2, z0 + 0.6)
    params = dict(Lx=Lx, Ly=Ly, H=H, tube_pitch=pitch, n_banks=len(banks), banks=banks)
    spec = rng.uniform(0.05, 0.25)  # oxide-scaled tubes: mostly diffuse
    return occ, spec, start, params


def make_world(kind, seed):
    rng = np.random.default_rng(seed)
    occ, spec, start, params = (make_tank if kind == "tank" else make_boiler)(rng)
    return World(occ, spec, start, kind, params, rng)


REALSCAN_DIR = Path(__file__).resolve().parent.parent / "data" / "realscan"
REALSCAN_SPECULAR = 0.2   # coated steel; the generated tanks use 0.2-0.6, the boilers 0.05-0.25


def realscan_names():
    return sorted(p.stem for p in REALSCAN_DIR.glob("*.npz"))


def load_realscan(name, seed=0):
    """A ballast-tank section reconstructed from a real RMF-Owl flight (tools/build_realscan.py)."""
    d = np.load(REALSCAN_DIR / f"{name}.npz")
    shape = tuple(int(x) for x in d["shape"])
    n = int(np.prod(shape))
    occ = np.unpackbits(d["occ"])[:n].reshape(shape).astype(bool)
    target = np.unpackbits(d["target"])[:n].reshape(shape).astype(bool)
    meta = json.loads(str(d["meta"]))
    params = dict(source="realscan", name=name, bag=meta["bag"])
    rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
    return World(occ, REALSCAN_SPECULAR, d["start"], "ballast", params, rng, target_mask=target)
