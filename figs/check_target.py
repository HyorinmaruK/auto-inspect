"""Check the coverage denominator: is any surface voxel excluded by the viewing distance?

Regenerate (from the repository root):
    .venv/bin/python figs/check_target.py

For every one of the 36 vessels, computes the distance from each surface voxel to the
space the cage can reach (R_r) and compares the target set built with the viewing
distance (sim/world.py: `World.target`) with the full surface set.  Writes
figs/report_target.txt; the paper's statement that the viewing distance excludes no
surface from the denominator rests on this output.
"""
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, ".")
from sim import world as W  # noqa: E402

lines = []
for kind, base in (("tank", 100), ("boiler", 200)):
    ratio, max_d, med_d = [], [], []
    for k in range(18):
        w = W.make_world(kind, base + k)
        d = ndi.distance_transform_edt(~w.reach) * W.RES      # distance to the cage-reachable space
        ratio.append(w.target.sum() / w.surface.sum())
        max_d.append(d[w.surface].max())
        med_d.append(np.median(d[w.surface]))
    lines.append(f"{kind:6s} vessels=18  |T|/|S| min {min(ratio):.4f} max {max(ratio):.4f}  "
                 f"farthest surface voxel from reachable space {max(max_d):.2f} m  "
                 f"(median per vessel up to {max(med_d):.2f} m; viewing distance {W.D_INSP:.1f} m)")
text = "\n".join(lines) + "\n"
open("figs/report_target.txt", "w").write(text)
print(text)
