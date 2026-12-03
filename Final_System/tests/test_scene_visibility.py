"""
Tests for scene_visibility.py: showing / hiding obstacles and terrain during a mission so the
operator can look at just the probability map.

  VIEW     three views: everything / obstacles hidden / probability map only (obstacles and terrain
           hidden); cycling goes back to everything and every body returns exactly as it was
  SORT     bodies built with the world are sorted into obstacles (taller than 0.2 m: trees,
           buildings, walls) and terrain (flat: roads, water, ground areas)
  SAFE     only the drawing changes: bodies with a collision shape are never moved (made
           transparent instead), so the drone's rays hit a hidden obstacle exactly as before

Uses PyBullet in DIRECT mode (no window). Run from the Sprint folder:
    python -m unittest tests.test_scene_visibility -v
"""
import os
import sys
import unittest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Sprint folder
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import scene_visibility as sv                       # noqa: E402

try:
    import pybullet as p
except ImportError:                                 # pragma: no cover
    p = None


@unittest.skipIf(p is None, "needs PyBullet")
class SceneVisibilityTests(unittest.TestCase):
    def setUp(self):
        p.connect(p.DIRECT)
        self.view = sv.SceneVisibility()

    def tearDown(self):
        p.disconnect()

    def build_small_world(self):
        with self.view.record(p):
            # tree: trunk (collision) + canopy link, like geo_obstacles
            trunk_c = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.2, height=2.5)
            canopy_c = p.createCollisionShape(p.GEOM_SPHERE, radius=0.75)
            trunk_v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.2, length=2.5, rgbaColor=[0.4, 0.2, 0.05, 1])
            canopy_v = p.createVisualShape(p.GEOM_SPHERE, radius=0.75, rgbaColor=[0.1, 0.5, 0.1, 1])
            self.tree = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=trunk_c, baseVisualShapeIndex=trunk_v,
                basePosition=[2, 0, 1.25], linkMasses=[0], linkCollisionShapeIndices=[canopy_c],
                linkVisualShapeIndices=[canopy_v], linkPositions=[[0, 0, 1.75]],
                linkOrientations=[[0, 0, 0, 1]], linkInertialFramePositions=[[0, 0, 0]],
                linkInertialFrameOrientations=[[0, 0, 0, 1]], linkParentIndices=[0],
                linkJointTypes=[p.JOINT_FIXED], linkJointAxis=[[0, 0, 1]])
            # visual-only building mesh (detailed look), world-coordinate vertices
            verts = [[-1, 3, 0], [1, 3, 0], [1, 5, 0], [-1, 5, 0], [-1, 3, 6], [1, 3, 6], [1, 5, 6], [-1, 5, 6]]
            idx = [0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7, 4, 5, 6, 4, 6, 7]
            self.house = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_MESH, vertices=verts, indices=idx),
                                           [0, 0, 0])
            # flat road strip (terrain) and a flat water mesh
            self.road = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_BOX, halfExtents=[3, 0.5, 0.005]),
                                          [0, -3, 0.006])
            flat = [[-2, -6, 0.01], [2, -6, 0.01], [2, -5, 0.01]]
            self.water = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_MESH, vertices=flat, indices=[0, 1, 2]),
                                           [0, 0, 0])
        # made after recording: never touched (like the heatmap tiles, the person and the drone)
        self.later = p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=0.5), [0, 0, 3])

    # ------------------------------------------------------------------ SORT
    def test_bodies_are_sorted_into_obstacles_and_terrain(self):
        self.build_small_world()
        kinds = {uid: b["kind"] for uid, b in self.view.bodies.items()}
        self.assertEqual(kinds[self.tree], "obstacle")
        self.assertEqual(kinds[self.house], "obstacle")
        self.assertEqual(kinds[self.road], "terrain")
        self.assertEqual(kinds[self.water], "terrain")
        self.assertNotIn(self.later, self.view.bodies)
        self.assertTrue(self.view.bodies[self.tree]["solid"])
        self.assertFalse(self.view.bodies[self.house]["solid"])
        self.assertEqual(self.view.counts(), {"obstacle": 2, "terrain": 2})

    def test_recording_restores_pybullet(self):
        orig = p.createMultiBody
        with self.view.record(p):
            self.assertIsNot(p.createMultiBody, orig)
        self.assertIs(p.createMultiBody, orig)

    # ------------------------------------------------------------------ VIEW
    def test_no_obstacles_hides_obstacles_only(self):
        self.build_small_world()
        self.view.set_mode(p, "no-obstacles")
        self.assertTrue(self.view.is_hidden(self.tree))
        self.assertTrue(self.view.is_hidden(self.house))
        self.assertFalse(self.view.is_hidden(self.road))
        self.assertFalse(self.view.is_hidden(self.water))

    def test_map_only_hides_terrain_too_and_cycle_restores_everything(self):
        self.build_small_world()
        before = {u: p.getBasePositionAndOrientation(u) for u in (self.house, self.road, self.tree)}
        colours = {row[1]: row[7] for row in p.getVisualShapeData(self.tree)}
        modes = []
        for _ in range(3):
            mode = self.view.next_mode()
            self.view.set_mode(p, mode)
            modes.append(mode)
            if mode == "map-only":
                self.assertTrue(all(self.view.is_hidden(u) for u in (self.tree, self.house, self.road, self.water)))
        self.assertEqual(modes, ["no-obstacles", "map-only", "all"])
        self.assertFalse(any(self.view.is_hidden(u) for u in self.view.bodies))
        for u, (pos, orn) in before.items():
            now = p.getBasePositionAndOrientation(u)
            self.assertEqual([round(c, 6) for c in now[0]], [round(c, 6) for c in pos])
        after = {row[1]: row[7] for row in p.getVisualShapeData(self.tree)}
        for link, rgba in colours.items():
            self.assertEqual([round(c, 4) for c in after[link]], [round(c, 4) for c in rgba])

    def test_hidden_visual_only_body_goes_below_the_floor(self):
        self.build_small_world()
        self.view.set_mode(p, "no-obstacles")
        self.assertLess(p.getBasePositionAndOrientation(self.house)[0][2], -100)

    def test_bad_mode_and_repeat(self):
        self.build_small_world()
        with self.assertRaises(ValueError):
            self.view.set_mode(p, "invisible")
        self.assertEqual(self.view.set_mode(p, "no-obstacles"), 2)
        self.assertEqual(self.view.set_mode(p, "no-obstacles"), 0)     # nothing left to change

    # ------------------------------------------------------------------ SAFE
    def test_solid_obstacle_is_never_moved_and_still_blocks_rays(self):
        self.build_small_world()
        ray = ([-3, 0, 1.0], [6, 0, 1.0])                  # straight through the trunk
        hit_before = p.rayTest(*ray)[0]
        pos_before = p.getBasePositionAndOrientation(self.tree)[0]
        self.view.set_mode(p, "map-only")
        hit_after = p.rayTest(*ray)[0]
        self.assertEqual(hit_before[0], self.tree)
        self.assertEqual(hit_after[0], self.tree)
        self.assertAlmostEqual(hit_before[2], hit_after[2], places=6)
        self.assertEqual(p.getBasePositionAndOrientation(self.tree)[0], pos_before)
        alphas = [row[7][3] for row in p.getVisualShapeData(self.tree)]
        self.assertTrue(alphas and all(a == 0.0 for a in alphas))

    def test_world_build_is_recorded(self):
        import env_sim
        with self.view.record(p):
            env_sim.DETAILED_VISUALS = True
            p.disconnect()                                  # build_world connects itself
            _floor, _drone, obstacle_ids = env_sim.build_world(gui=False)
        c = self.view.counts()
        self.assertGreaterEqual(c["obstacle"], len(obstacle_ids))
        for uid in obstacle_ids:                            # every real obstacle can be hidden
            self.assertEqual(self.view.bodies[uid]["kind"], "obstacle")
            self.assertTrue(self.view.bodies[uid]["solid"])
        self.view.set_mode(p, "no-obstacles")
        for uid in obstacle_ids:                            # ...without moving its collision shape
            self.assertGreater(p.getBasePositionAndOrientation(uid)[0][2], -1)


class ModeTextTests(unittest.TestCase):
    def test_modes_and_labels(self):
        self.assertEqual(sv.MODES, ("all", "no-obstacles", "map-only"))
        self.assertEqual(set(sv.MODE_LABELS), set(sv.MODES))

    def test_main_has_the_option_and_the_panel_button(self):
        with open(os.path.join(CODE_DIR, "main.py"), encoding="utf-8") as f:
            main_src = f.read()
        with open(os.path.join(CODE_DIR, "operator_panel.py"), encoding="utf-8") as f:
            panel_src = f.read()
        self.assertIn('"--scene-view"', main_src)
        self.assertIn('kind == "scene"', main_src)
        self.assertIn("scene_view.record(p)", main_src)
        self.assertIn('("scene",)', panel_src)


if __name__ == "__main__":
    unittest.main()
