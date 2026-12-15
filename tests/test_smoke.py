"""Smoke and determinism tests.  From the repository root:

    python -m unittest tests.test_smoke -v        # about 15 seconds

They use a 40 s flight budget instead of 600 s, so they check behaviour, not results.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from sim import episode as E
from sim import world as W
from sim.benchmark import PLANNERS, STRUCTURES
from sim.compare_runs import deterministic
from sim.planners import Planner


class TestWorlds(unittest.TestCase):
    def test_generation_is_seeded(self):
        for kind in ("tank", "boiler"):
            a, b = W.make_world(kind, 101), W.make_world(kind, 101)
            self.assertTrue(np.array_equal(a.occ, b.occ))
            self.assertTrue(np.array_equal(a.specular, b.specular))
            self.assertFalse(np.array_equal(a.occ, W.make_world(kind, 102).occ))

    def test_start_is_free_and_clear(self):
        for kind, seed in (("tank", 100), ("boiler", 200)):
            w = W.make_world(kind, seed)
            c = w.cell(w.start)
            self.assertFalse(w.occ[c])
            self.assertGreaterEqual(w.clear[c], W.R_DRONE)

    def test_smaller_margin_connects_more_space(self):
        for kind, seed in (("tank", 100), ("boiler", 200)):
            p = W.make_world(kind, seed).params
            self.assertGreaterEqual(p["reach_rho_min"], p["reach_rho_cons"])


class TestEpisodes(unittest.TestCase):
    def setUp(self):
        self._budget, E.BUDGET = E.BUDGET, 40.0

    def tearDown(self):
        E.BUDGET = self._budget

    def test_structure_names(self):
        self.assertEqual(STRUCTURES, ("grid", "tree", "hybrid"))
        self.assertEqual(len(PLANNERS), 6)

    def test_swept_radius_controls_traversability_and_penalty(self):
        bm = SimpleNamespace(known_free=np.ones(4, bool), clear=np.array([0.15, 0.19, 0.22, 0.25]),
                             w=np.zeros(4))
        adaptive = Planner("grid", "adaptive", None, rho_min=0.19)
        fixed = Planner("grid", "fixed", None, rho_min=0.19)
        traversable, penalty = adaptive.fields(bm)
        np.testing.assert_array_equal(traversable, [False, True, True, True])
        np.testing.assert_allclose(penalty, [1, 1, 0.5, 0])
        traversable, penalty = fixed.fields(bm)
        np.testing.assert_array_equal(traversable, [False, False, False, True])
        np.testing.assert_array_equal(penalty, np.zeros(4))

    def test_every_planner_runs_and_is_reproducible(self):
        w = W.make_world("boiler", 200)
        for structure, inflation in PLANNERS:
            r1 = E.run_episode(w, structure, inflation, seed=10_200)
            r2 = E.run_episode(w, structure, inflation, seed=10_200)
            self.assertEqual(r1["planner"], f"{structure}_{inflation}")
            self.assertEqual(deterministic(r1), deterministic(r2), f"{structure}_{inflation}")
            self.assertTrue(0.0 <= r1["coverage"] <= 1.0)
            self.assertTrue(np.all(np.diff(r1["curve"]) >= 0), "coverage never decreases")
            self.assertGreaterEqual(r1["contacts"], 0)
            self.assertGreater(r1["coverage"], 0.05, "the vehicle must inspect something")



class TestExternalValidity(unittest.TestCase):
    """NBVP port, reconstructed ballast-tank worlds and real-flight replay (short budgets)."""

    def setUp(self):
        self._budget, E.BUDGET = E.BUDGET, 30.0

    def tearDown(self):
        E.BUDGET = self._budget

    def test_nbvp_runs_and_is_reproducible(self):
        w = W.make_world("boiler", 200)
        for structure in ("nbvp", "nbvpi"):
            r1 = E.run_episode(w, structure, "fixed", seed=10_200)
            r2 = E.run_episode(w, structure, "fixed", seed=10_200)
            self.assertEqual(deterministic(r1), deterministic(r2), structure)
            self.assertGreater(r1["coverage"], 0.05)

    def test_realscan_worlds_load(self):
        names = W.realscan_names()
        self.assertTrue({"fpso2_db", "ot_side", "fpso1_side"} <= set(names))
        for name in names:
            w = W.load_realscan(name)
            self.assertGreater(int(w.target.sum()), 1000, name)
            self.assertFalse(w.occ[w.cell(w.start)], name)
            self.assertGreaterEqual(w.params["reach_rho_min"], w.params["reach_rho_cons"], name)

    def test_real_flight_replay(self):
        from sim.replay import replay_flight
        w = W.load_realscan("ot_side")
        d = np.load(W.REALSCAN_DIR / "ot_side.npz")
        r = replay_flight(w, d["traj_t"], d["traj"], seed=20_000, cam_q=d["cam_q"])
        self.assertGreater(r["distance"], 10.0)
        self.assertTrue(0.0 < r["coverage"] <= 1.0)
        self.assertTrue(np.all(np.diff(r["curve"]) >= 0))
        self.assertAlmostEqual(r["camera"]["proxy_1.0"]["final"], r["coverage"], places=12)
        self.assertTrue(0.0 < r["coverage_cam_logged"] <= r["coverage"])


class TestRealismLayers(unittest.TestCase):
    """Localization drift and camera-grade scoring (sim/camera.py), short budgets."""

    def setUp(self):
        self._budget, E.BUDGET = E.BUDGET, 40.0

    def tearDown(self):
        E.BUDGET = self._budget

    def test_camera_scoring_is_measurement_only(self):
        from sim.camera import CAMERA_FIELDS
        w = W.make_world("tank", 100)
        plain = E.run_episode(w, "grid", "adaptive", seed=10_100)
        cam = E.run_episode(w, "grid", "adaptive", seed=10_100, camera=True)
        strip = lambda r: {k: v for k, v in deterministic(r).items() if k not in CAMERA_FIELDS}
        self.assertEqual(strip(plain), strip(cam))
        c = cam["camera"]
        self.assertAlmostEqual(c["proxy_1.0"]["final"], cam["coverage"], places=12)
        for policy in ("travel", "greedy"):
            for d in ("1.0", "1.5"):
                self.assertLessEqual(c[f"{policy}_{d}"]["final"], c[f"proxy_{d}"]["final"] + 1e-12)
            self.assertLessEqual(c[f"{policy}_1.0"]["final"], c[f"{policy}_1.5"]["final"] + 1e-12)

    def test_camera_frame(self):
        from sim.camera import camera_in_view, heading_camera
        for yaw in (0.0, 1.0, -2.5):
            R = heading_camera(yaw)
            self.assertTrue(np.allclose(R.T @ R, np.eye(3)))
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0)
            fwd = np.array([[np.cos(yaw), np.sin(yaw), 0.0]])
            self.assertTrue(camera_in_view(fwd, R)[0])
            self.assertFalse(camera_in_view(-fwd, R)[0])
            self.assertFalse(camera_in_view(np.array([[0.0, 0.0, 1.0]]), R)[0])

    def test_drift_runs_and_is_reproducible(self):
        w = W.make_world("boiler", 200)
        r1 = E.run_episode(w, "grid", "fixed", seed=10_200, drift=0.02, camera=True)
        r2 = E.run_episode(w, "grid", "fixed", seed=10_200, drift=0.02, camera=True)
        self.assertEqual(deterministic(r1), deterministic(r2))
        self.assertGreater(r1["drift_final"], 0.0)
        self.assertGreaterEqual(r1["drift_max"], r1["drift_final"])
        r0 = E.run_episode(w, "grid", "fixed", seed=10_200)
        self.assertNotIn("drift", r0)
        with self.assertRaises(ValueError):
            E.run_episode(w, "grid", "fixed", seed=10_200, drift=-1.0)


if __name__ == "__main__":
    unittest.main()
