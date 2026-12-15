# Reconstructed ballast-tank worlds: provenance and license

The `.npz` files in this directory are 0.1 m occupancy grids reconstructed with
`tools/build_realscan.py` from flights of the RMF-Owl aerial robot in the **ballast water tank
dataset** released by the NTNU Autonomous Robots Lab with

> M. Dharmadhikari, N. Khedekar, P. De Petris, M. Kulkarni, M. Nissov and K. Alexis,
> "Maritime vessel tank inspection using aerial robots: Experience from the field and dataset
> release," IEEE ICRA Workshop on Field Robotics, 2024 (arXiv:2404.19045).

Source: https://huggingface.co/datasets/ntnu-arl/ballast_water_tank_dataset
(GitHub: https://github.com/ntnu-arl/ballast_water_tank_dataset). The dataset card declares the
**BSD 3-Clause License** and gives no copyright line; the GitHub repository has no license file.
These derived grids are redistributed under that license, with this attribution to the dataset's
authors and the NTNU Autonomous Robots Lab. The license's conditions and disclaimer are
reproduced at the end of this file.

| File | Source bag | Section | Occupancy threshold |
| --- | --- | --- | --- |
| `fpso2_db.npz` | `RMF-Owl/FPSO2/Autonomous/fpso2_auto_4.bag` | FPSO2 double bottom | 0.7 (calibrated) |
| `fpso2_db_std.npz` | same | same | 0.3 (OctoMap default) |
| `ot_side.npz` | `RMF-Owl/Oil Tanker/Autonomous/ot_auto_1.bag` | oil-tanker side tank | 0.7 |
| `ot_side_std.npz` | same | same | 0.3 |
| `fpso1_side.npz` | `RMF-Owl/FPSO1/Autonomous/fpso1_auto_3.bag` | FPSO1 side tank | 0.7 |
| `fpso1_side_std.npz` | same | same | 0.3 |

Each file holds the occupancy grid, the inspection-target mask (surfaces the robot actually hit),
the start pose and the logged trajectory in the grid frame, and a JSON `meta` record with the
build parameters. Rebuild with `pip install -r requirements-realscan.txt` and
`python tools/build_realscan.py BAG NAME --ratio 0.7` (or `--ratio 0.3`).

## BSD 3-Clause License (conditions and disclaimer of the source dataset)

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions
   and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of
   conditions and the following disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific prior written
   permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
