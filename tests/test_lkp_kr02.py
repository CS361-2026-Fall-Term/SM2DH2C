"""
KR-02 tests: last known position (LKP) separate from the map center.

  "As a search-and-rescue operator, I want to configure and reuse search scenarios by specifying
   information about the missing person, their Last Known Position, environmental conditions, and
   drone capabilities, so that I can simulate missions under different initial conditions."

This change covers the initial conditions part: the map is built around its center (--lat/--lon,
"Map center latitude/longitude" in the setup window), and the LKP is entered separately (Missing
Person section, or --lkp LAT LON / --lkp-xy X Y) anywhere inside the search area.

  SETUP     the setup window takes the LKP (blank = map center); real map: latitude / longitude
            inside the search square; practice world: x / y metres inside the map; clear messages
  WHERE     the LKP is converted to sim metres with the same projection as the map data
  PRIOR     the probability map's distance rings are centered on the LKP, so the zone order and the
            hot spot follow it
  PERSON    the person is placed from the LKP and the person category (ring shares and radii):
            children / elderly stay closer to the LKP than hikers / runners; same seed = same spot
  REUSE     the LKP is saved with the setup (--resume rebuilds the same scenario) and shown in the
            mission review

Run from the Sprint folder:  python -m unittest tests.test_lkp_kr02 -v
                             SKIP_SLOW=1 ...   skips the full missions
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import unittest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Sprint folder
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import operator_setup                                   # noqa: E402
import mission_state                                    # noqa: E402
import sim_config                                       # noqa: E402
import terrain_prior                                    # noqa: E402

SLOW = os.environ.get("SKIP_SLOW") == "1"
CENTER = ("44.565296", "-123.276016")


def pybullet_ok():
    try:
        import pybullet  # noqa: F401
        return True
    except ImportError:
        return False


def osm_raw(**kw):
    return dict(operator_setup.DEFAULTS, lat=CENTER[0], lon=CENTER[1], area="200", source="download", **kw)


class SetupWindowTests(unittest.TestCase):
    def test_blank_lkp_is_the_map_center(self):
        cfg, msg = operator_setup.validate_inputs(osm_raw())
        self.assertIsNotNone(cfg, msg)
        self.assertIsNone(cfg["lkp"])
        self.assertIn("map center", msg["lkp"][1])

    def test_lkp_inside_the_search_area(self):
        cfg, msg = operator_setup.validate_inputs(osm_raw(lkp_a="44.5660", lkp_b="-123.2750"))
        self.assertIsNotNone(cfg, msg)
        self.assertEqual(cfg["lkp"], (44.566, -123.275))
        self.assertTrue(msg["lkp"][0])
        self.assertIn("east", msg["lkp"][1])
        self.assertIn("north", msg["lkp"][1])
        self.assertIn("Last known position 44.566000", operator_setup.describe(cfg))
        raw = operator_setup.cfg_to_raw(dict(cfg, summary=""))
        self.assertEqual((raw["lkp_a"], raw["lkp_b"]), ("44.566", "-123.275"))   # remembered

    def test_bad_lkp_inputs(self):
        cases = {"outside": ("44.5700", "-123.2760"), "half": ("44.566", ""), "text": ("abc", "1"),
                 "range": ("95", "0")}
        for name, (a, b) in cases.items():
            with self.subTest(case=name):
                cfg, msg = operator_setup.validate_inputs(osm_raw(lkp_a=a, lkp_b=b))
                self.assertIsNone(cfg)
                self.assertFalse(msg["lkp"][0])
        _, msg = operator_setup.validate_inputs(osm_raw(lkp_a="44.5700", lkp_b="-123.2760"))
        self.assertIn("outside the search area", msg["lkp"][1])

    def test_practice_world_lkp_in_metres(self):
        raw = dict(operator_setup.DEFAULTS, mode="practice", area="26")
        cfg, msg = operator_setup.validate_inputs(dict(raw, lkp_a="5", lkp_b="-3"))
        self.assertIsNotNone(cfg, msg)
        self.assertEqual(cfg["lkp_xy"], (5.0, -3.0))
        self.assertIsNone(cfg["lkp"])
        cfg, msg = operator_setup.validate_inputs(dict(raw, lkp_a="20", lkp_b="0"))
        self.assertIsNone(cfg)
        self.assertIn("inside the map", msg["lkp"][1])

    def test_offset_matches_the_map_projection(self):
        import osm_world
        lat0, lon0 = 44.565296, -123.276016
        e, n = operator_setup.lkp_offset_m(lat0, lon0, 44.5660, -123.2750)
        x, y = osm_world.make_projector(lat0, lon0, 1.0)(44.5660, -123.2750)
        self.assertAlmostEqual(e, x, places=6)
        self.assertAlmostEqual(n, y, places=6)


@unittest.skipUnless(pybullet_ok(), "needs PyBullet (main.py imports it)")
class MainLkpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import main
        cls.main = main

    def setUp(self):
        sim_config.set_map_size(60.0)

    def tearDown(self):
        sim_config.set_map_size(sim_config.BASE_MAP_SIZE)

    def args(self, **kw):
        base = dict(lat=None, lon=None, lkp=None, lkp_xy=None)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_resolve_lkp(self):
        r = (-30.0, 30.0)
        xy, text = self.main.resolve_lkp(self.args(), 200, 60, r, r)
        self.assertEqual(xy, (0.0, 0.0))
        self.assertIn("map center", text)
        xy, _ = self.main.resolve_lkp(self.args(lkp_xy=[6, -4]), 200, 60, r, r)
        self.assertEqual(xy, (6.0, -4.0))
        a = self.args(lat=44.565296, lon=-123.276016, lkp=[44.5660, -123.2750])
        xy, text = self.main.resolve_lkp(a, 200, 60, r, r)
        e, n = operator_setup.lkp_offset_m(44.565296, -123.276016, 44.5660, -123.2750)
        self.assertAlmostEqual(xy[0], e * 0.3, places=2)          # scale = 60 / 200
        self.assertAlmostEqual(xy[1], n * 0.3, places=2)
        self.assertIn("east", text)
        with self.assertRaises(ValueError):
            self.main.resolve_lkp(self.args(lkp_xy=[40, 0]), 200, 60, r, r)

    def test_search_area_covers_the_lkp(self):
        (x0, x1), _ = self.main.search_bounds(include=(27.0, 0.0))
        self.assertGreaterEqual(x1, 27.0)
        self.assertLessEqual(x1, sim_config.MAP_HALF)

    def test_prior_and_zone_order_follow_the_lkp(self):
        from probability_map import ProbabilityMap
        h = sim_config.MAP_HALF
        b = ProbabilityMap(x_range=(-h, h), y_range=(-h, h), cell_size=2.0)
        self.main.build_initial_belief(b, None, "hiker", (12.0, -12.0))     # in zone D's corner
        iy, ix = divmod(int(b.grid.argmax()), b.grid.shape[1])
        self.assertLess(math.dist((b.cx[iy, ix], b.cy[iy, ix]), (12.0, -12.0)), 8.0)
        order, _ = self.main.zones_by_probability(b, h)
        self.assertEqual(order[0], "D")
        self.main.build_initial_belief(b, None, "hiker", (-12.0, 12.0))     # zone B's corner
        self.assertEqual(self.main.zones_by_probability(b, h)[0][0], "B")

    def test_person_depends_on_lkp_and_category(self):
        r = (-30.0, 30.0)
        lkp = (12.0, -8.0)
        med = {}
        for cat in terrain_prior.PERSON_CATEGORIES:
            spots = [self.main.random_person_spot(s, r, r, lkp=lkp, category=cat) for s in range(300)]
            for x, y in spots:
                self.assertTrue(-30 < x < 30 and -30 < y < 30)
            med[cat] = statistics.median(math.dist(xy, lkp) for xy in spots)
            mx = statistics.mean(x for x, _ in spots)
            my = statistics.mean(y for _, y in spots)
            self.assertLess(math.dist((mx, my), lkp), 6.0)          # centered on the LKP
        self.assertLess(med["elderly/dementia"], med["hiker"])
        self.assertLess(med["child"], med["hiker"])
        self.assertLess(med["hiker"], med["runner"])
        a = self.main.random_person_spot(7, r, r, lkp=lkp, category="child")
        self.assertEqual(a, self.main.random_person_spot(7, r, r, lkp=lkp, category="child"))

    def test_without_lkp_the_old_uniform_spot_is_kept(self):
        r = (-13.0, 13.0)
        sim_config.set_map_size(26.0)
        self.assertEqual(self.main.random_person_spot(7, r, r), self.main.random_person_spot(7, r, r, lkp=None))


class LkpSiteTests(unittest.TestCase):
    """What is at the LKP, and where its marker goes (lkp_site.py)."""

    def setUp(self):
        from types import SimpleNamespace
        import geo_obstacles
        self.square = [(4, 4), (8, 4), (8, 8), (4, 8)]
        self.lake = [(-10, -10), (-4, -10), (-4, -4), (-10, -4)]
        self.scene = SimpleNamespace(
            buildings=[(self.square, 6.0, {"visual_height": 9.5, "name": "Library"})],
            water=[self.lake], bridges=[([(-12, -7), (-2, -7)], 1.0, "path")], trees=[(0.0, 9.0)],
            surfaces=[], roads=[], barriers=[])
        self.obs = [
            geo_obstacles.Obstacle("building", 'building "Library"', 0, 0, 0, height=6.0, radius=3,
                                   cx=6, cy=6, footprint=self.square, meta={"index": 0}),
            geo_obstacles.Obstacle("tree", "tree 1", 0.0, 9.0, 0.5, height=3.2, radius=0.75, cx=0.0, cy=9.0),
            geo_obstacles.Obstacle("wall", "wall 1", -6.0, 6.0, 1.0, height=2.0, radius=2, cx=-6, cy=6,
                                   meta={"half_extents": (2.0, 0.2, 1.0)})]

    def site(self, xy, detailed=True):
        import lkp_site
        return lkp_site.find_site(xy, self.scene, self.obs, detailed=detailed)

    def test_each_kind_of_place(self):
        cases = {(0.0, 0.0): ("ground", True), (6.0, 6.0): ("building", False),
                 (-7.0, -5.0): ("water", False), (-7.0, -7.0): ("bridge", True),
                 (0.1, 9.1): ("tree", True), (-6.5, 6.05): ("wall", False)}
        for xy, (kind, ok) in cases.items():
            with self.subTest(xy=xy):
                s = self.site(xy)
                self.assertEqual((s.kind, s.reasonable), (kind, ok))
                self.assertTrue(s.note)
                if not ok:
                    self.assertTrue(s.note.startswith("Warning"))

    def test_marker_height_is_on_the_object(self):
        import osm_world
        self.assertEqual(self.site((6, 6)).top, 9.5)                  # drawn roof (detailed look)
        self.assertEqual(self.site((6, 6), detailed=False).top, 6.0)  # simple look: solid height
        self.assertEqual(self.site((0.1, 9.1)).top, 3.2)              # treetop
        self.assertEqual(self.site((-7, -5)).top, osm_world.SURFACE_LAYERS["water"][0])
        deck = self.site((-7, -7)).top                                # bridge deck, above the water
        self.assertGreater(deck, osm_world.SURFACE_LAYERS["water"][0])
        self.assertLessEqual(deck, osm_world.BRIDGE_MAX_DECK)
        self.assertEqual(self.site((0, 0)).top, 0.0)

    def test_practice_world_without_scene(self):
        import lkp_site
        self.assertEqual(lkp_site.find_site((0.1, 9.1), None, self.obs).kind, "tree")
        self.assertEqual(lkp_site.find_site((-3, -3), None, self.obs).kind, "ground")

    @unittest.skipUnless(pybullet_ok(), "needs PyBullet")
    def test_marker_bodies(self):
        import pybullet as p
        import lkp_site
        p.connect(p.DIRECT)
        try:
            ids, z = lkp_site.add_marker(p, self.site((6, 6)), (6, 6))
            self.assertEqual(len(ids), 1)                              # just the dot, on the roof
            self.assertAlmostEqual(p.getBasePositionAndOrientation(ids[0])[0][2], 9.5 + lkp_site.DOT_RADIUS)
            self.assertAlmostEqual(z, 9.5 + lkp_site.DOT_RADIUS)
            ids, z = lkp_site.add_marker(p, self.site((0, 0)), (0, 0))
            self.assertEqual(len(ids), 2)                              # post + dot on open ground
            hit = p.rayTest([0, 0, 5], [0, 0, -1])[0]
            self.assertNotIn(hit[0], ids)                              # visual only: never sensed
        finally:
            p.disconnect()

    @unittest.skipUnless(pybullet_ok(), "needs PyBullet (main.py imports it)")
    def test_panel_text(self):
        import main
        s = self.site((6, 6))
        text = main.lkp_panel_text((6, 6), "sim (6.0, 6.0), 6 m east, 6 m north of the map center", s)
        self.assertIn("Last known position: sim (6.0, 6.0)", text)
        self.assertIn("Warning", text)
        self.assertNotIn("\n", main.lkp_panel_text((0, 0), "the map center (0, 0)", self.site((0, 0))))


class HeatmapRedOnlyForImpossibleTests(unittest.TestCase):
    """Unlikely is not impossible: for every person category the heatmap shows red only for places
    the person cannot be (water, buildings) and excluded zones; everything else is orange or better."""

    def grid(self, half=13.0):
        from probability_map import ProbabilityMap
        return ProbabilityMap(x_range=(-half, half), y_range=(-half, half), cell_size=1.0)

    def test_no_red_on_open_ground_for_any_category(self):
        for cat in terrain_prior.PERSON_CATEGORIES:
            with self.subTest(category=cat):
                b = self.grid()
                b.set_initial(terrain_prior.build_initial_map(None, b, (0, 0), cat, 13.0)[0])
                self.assertFalse(b.red_mask().any())
                self.assertEqual(int((b.heat_levels() == 0).sum()), 0)
                self.assertTrue((b.grid > 0).all())               # beyond the rings: small, not 0

    def test_far_cells_for_a_child_are_orange(self):
        from probability_map import heat_colour, level_value
        b = self.grid()
        b.set_initial(terrain_prior.build_initial_map(None, b, (0, 0), "child", 13.0)[0])
        corner = b.heat_levels()[0, 0]
        self.assertEqual(corner, 1)                               # the least likely colour ...
        r, g, _ = heat_colour(level_value(corner), 1)[:3]
        self.assertEqual(r, 1.0)
        self.assertGreaterEqual(g, 0.5)                           # ... is orange, not red

    def test_red_is_water_buildings_and_excluded_zones(self):
        from types import SimpleNamespace
        b = self.grid()
        lake = [(-12, -12), (-6, -12), (-6, -6), (-12, -6)]
        scene = SimpleNamespace(surfaces=[], water=[lake], buildings=[], roads=[], bridges=[],
                                barriers=[], trees=[])
        b.set_initial(terrain_prior.build_initial_map(scene, b, (0, 0), "child", 13.0)[0])
        cells = terrain_prior.terrain_grid(scene, b)
        self.assertTrue((b.red_mask() == (cells == terrain_prior.WATER)).all())
        b.exclude_zone("A", (2, 2, 12, 12))
        self.assertTrue(b.red_mask()[b._box((2, 2, 12, 12))].all())
        b.add_sighting((-9, -9), 2.0, 0.9)                        # a sighting by the lake ...
        self.assertTrue((b.grid[cells == terrain_prior.WATER] == 0).all())   # ... not in it
        b.include_zone("A")
        self.assertFalse(b.red_mask()[b._box((2, 2, 12, 12)) & (cells != terrain_prior.WATER)].any())

    def test_searched_cells_turn_orange_not_red(self):
        b = self.grid()
        b.set_initial(terrain_prior.build_initial_map(None, b, (0, 0), "hiker", 13.0)[0])
        for _ in range(40):
            b.observe((0.5, 0.5))                                 # searched over and over
        self.assertGreaterEqual(int(b.heat_levels()[b.to_cell((0.5, 0.5))[::-1]]), 1)

    @unittest.skipUnless(pybullet_ok(), "needs PyBullet (main.py imports it)")
    def test_child_can_be_placed_in_the_outer_ring(self):
        import main
        sim_config.set_map_size(60.0)
        try:
            r = (-30.0, 30.0)
            radii = terrain_prior.ring_radii("child", sim_config.MAP_HALF)
            b = self.grid(30.0)
            b.set_initial(terrain_prior.build_initial_map(None, b, (0, 0), "child", 30.0)[0])
            far = [xy for xy in (main.random_person_spot(s, r, r, belief=b, lkp=(0, 0), category="child")
                                 for s in range(400)) if math.dist(xy, (0, 0)) > radii[3]]
            self.assertTrue(far)                                  # ~5%: possible, just unlikely
            self.assertLess(len(far), 60)
        finally:
            sim_config.set_map_size(sim_config.BASE_MAP_SIZE)


class ReuseTests(unittest.TestCase):
    def test_lkp_saved_with_the_setup(self):
        args = argparse.Namespace(lat=44.5, lon=-123.2, area=200.0, map_size=None, osm_file=None, seed=0,
                                  simple_visuals=False, camera="locked", max_time=None,
                                  person_category="child", exclude_zones=None, zone_order="map",
                                  lkp=(44.501, -123.199), lkp_xy=None)
        setup = mission_state.validate_setup(mission_state.setup_from_args(args, (3.0, 4.0)))
        self.assertEqual(setup["lkp"], [44.501, -123.199])
        back = mission_state.apply_setup_to_args(argparse.Namespace(), setup)
        self.assertEqual(back.lkp, [44.501, -123.199])
        self.assertIsNone(back.lkp_xy)
        for bad in ({"lkp": [99, 0]}, {"lkp": "x"}, {"lkp_xy": [1]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mission_state.validate_setup(bad)
        self.assertIsNone(mission_state.validate_setup({})["lkp"])        # old files: no LKP

    def test_review_shows_the_lkp(self):
        import mission_review as mr
        from operator_guidance import Mission
        m, rec = Mission(), mr.MissionRecorder()
        m.start()
        for i in range(20):
            rec.step(i * 0.5, (i * 0.5, 0, 2.5), "Z", m)
        m.found()
        rec.check_end(m, 10.0)
        review = mr.build_review(rec, m, map_half=13.0, person_xy=(3.0, 4.0), lkp=(6.0, -4.0))
        self.assertEqual(review["lkp"], [6.0, -4.0])
        self.assertIn("Last known position: (6.0, -4.0); the person was 8.5 m from it",
                      "\n".join(mr.summary_lines(review)))
        self.assertIn("Last known position</title>", mr.render_html(review))


@unittest.skipIf(SLOW, "SKIP_SLOW=1")
@unittest.skipUnless(pybullet_ok(), "needs PyBullet")
class EndToEndTests(unittest.TestCase):
    def run_main(self, d, *extra):
        out = subprocess.run([sys.executable, os.path.join(CODE_DIR, "main.py"), "--headless",
                              "--state-file", os.path.join(d, "ms.json"), *extra],
                             cwd=CODE_DIR, capture_output=True, text=True, timeout=1800)
        return out

    def test_practice_world_lkp(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_main(d, "--lkp-xy", "6", "-4", "--person", "child", "--person-seed", "5")
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            self.assertIn("Last known position: sim (6.0, -4.0)", out.stdout)
            self.assertIn("Zone order by probability: D", out.stdout)
            with open(os.path.join(d, "ms.json")) as f:
                setup = json.load(f)["payload"]["setup"]
            self.assertEqual(setup["lkp_xy"], [6.0, -4.0])
            px, py = setup["person_xy"]
            self.assertLess(math.dist((px, py), (6.0, -4.0)), 13.0)

    def test_osm_lkp_off_center(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_main(d, "--osm-file", os.path.join(CODE_DIR, "map.osm"), "--lat", "44.6488",
                                "--lon", "-123.3123", "--area", "200", "--lkp", "44.6493", "-123.3118",
                                "--person-seed", "3", "--max-time", "30")
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            self.assertIn("north of the map center", out.stdout)
            self.assertIn("Zone order by probability: A", out.stdout)       # LKP is north-east

    def test_bad_lkp_arguments_stop_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            for extra, needle in ((["--lkp-xy", "40", "0"], "outside the map"),
                                  (["--lkp", "44.6", "-123.3"], "needs a real map")):
                out = self.run_main(d, *extra)
                self.assertNotEqual(out.returncode, 0)
                self.assertIn(needle, out.stderr)
                self.assertNotIn("Traceback", out.stderr)


if __name__ == "__main__":
    unittest.main()
