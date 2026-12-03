"""
KR-11 tests: mission completion and review.

  "As a search-and-rescue operator, I want the system to recognize when a mission has ended, whether
   successfully or unsuccessfully, and allow me to review the drone's trajectory, searched areas,
   significant events, and outcome, so that I can understand and evaluate how the mission was
   executed."

  END       the end of the mission is recognised once: FOUND = successful; time limit, return to
            launch and navigation abort = unsuccessful; a program stopped before the end = ended
            early (never started = not started)
  PATH      the drone's trajectory is recorded (time, x, y, altitude, search phase), with distance
            flown and highest altitude, for the whole mission (long missions are thinned, not cut)
  AREA      the searched areas (cells that were in the camera view / under the sensor) are kept by
            the probability map and reported (cells, area, share of the map and of the allowed area)
  EVENTS    significant events (operator commands, zones searched, sightings, FOUND, obstacle
            alerts, mission end) are in a timeline with their sim time and the drone's position
  REVIEW    the review is written to JSON + a self-contained HTML map (flown path, searched cells,
            zones, obstacles, events, outcome, replay), printed in the terminal, shown in the
            operator panel, and can be opened again later (python mission_review.py)
  RESUME    the flown path and searched cells are saved with the mission state, so --resume keeps
            them; a damaged review part never stops a mission from being resumed

Most tests need no simulator. The mission tests run main.py headless (PyBullet DIRECT mode).
Run from the Sprint folder:  python -m unittest tests.test_mission_review_kr11 -v
                             SKIP_SLOW=1 ...   skips the full missions
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Sprint folder
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import numpy as np                                        # noqa: E402

import mission_review as mr                               # noqa: E402
from mission_review import MissionRecorder                # noqa: E402
from mission_state import MissionStateStore               # noqa: E402
from operator_guidance import Mission, Cmd, MissionEvent  # noqa: E402
from probability_map import ProbabilityMap                # noqa: E402

SLOW = os.environ.get("SKIP_SLOW") == "1"


def small_map():
    return ProbabilityMap(x_range=(-5, 5), y_range=(-5, 5), cell_size=1.0)


def fly(rec, mission, t0, t1, start=(0.0, 0.0, 2.5), vel=(1.0, 0.0, 0.0), phase="Z", dt=0.05):
    """Move the recorder along a straight line from t0 to t1."""
    t = t0
    while t <= t1 + 1e-9:
        pos = [start[i] + vel[i] * (t - t0) for i in range(3)]
        rec.step(t, pos, phase, mission)
        t = round(t + dt, 6)
    return pos


class FakeMonitor:
    """Just enough of SearchMonitor for ProbabilityMap.frustum_mask: camera straight down."""
    range = 6.0
    tan_h = tan_v = 1.0

    @staticmethod
    def _axes():
        return (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)


# ============================================================================ END
class EndOfMissionTests(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(mr.outcome_of("FOUND"), ("SUCCESSFUL", True))
        self.assertEqual(mr.outcome_of("COMPLETE"), ("UNSUCCESSFUL", False))
        self.assertEqual(mr.outcome_of("ABORT"), ("UNSUCCESSFUL", False))
        self.assertEqual(mr.outcome_of("SEARCHING"), ("ENDED EARLY", False))
        self.assertEqual(mr.outcome_of("IDLE"), ("NOT STARTED", False))

    def test_found_is_recognised_once(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 3.0)
        self.assertFalse(rec.check_end(m, 3.0))           # still searching
        m.found()
        self.assertTrue(rec.check_end(m, 3.1))
        self.assertFalse(rec.check_end(m, 3.2))           # only once
        self.assertEqual(rec.end_state, "FOUND")
        self.assertEqual(rec.end_t, 3.1)
        self.assertEqual(rec.timeline[-1]["source"], "END")
        self.assertIn("SUCCESSFUL", rec.timeline[-1]["message"])

    def test_time_limit_is_unsuccessful_with_reason(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 2.0)
        m.time_up((1.5, -2.5))
        self.assertTrue(rec.check_end(m, 2.0))
        review = mr.build_review(rec, m)
        self.assertEqual(review["outcome"], "UNSUCCESSFUL")
        self.assertEqual(review["end_state"], "COMPLETE")
        self.assertIn("Time limit reached", review["end_reason"])

    def test_abort_and_return_to_launch_are_unsuccessful(self):
        for state, msg in (("ABORT", "Navigation aborted: awaiting operator"),
                           ("COMPLETE", "Returned to launch")):
            with self.subTest(state=state):
                m, rec = Mission(), MissionRecorder()
                m.start()
                fly(rec, m, 0.0, 1.0)
                m.finish(state, "NAV", msg)
                self.assertTrue(rec.check_end(m, 1.0))
                review = mr.build_review(rec, m)
                self.assertEqual(review["outcome"], "UNSUCCESSFUL")
                self.assertEqual(review["end_reason"], msg)

    def test_stopped_early_and_never_started(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 1.0)
        self.assertTrue(rec.end_early(m, 1.0, "the operator closed the panel"))
        self.assertFalse(rec.end_early(m, 1.1, "again"))
        review = mr.build_review(rec, m)
        self.assertEqual(review["outcome"], "ENDED EARLY")
        self.assertIn("the operator closed the panel", review["end_reason"])
        m2, rec2 = Mission(), MissionRecorder()
        rec2.step(0.0, (0, 0, 0.5), "I", m2)
        rec2.end_early(m2, 0.5, "the 3D window was closed")
        self.assertEqual(mr.build_review(rec2, m2)["outcome"], "NOT STARTED")

    def test_after_the_end_the_path_stops_growing(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 2.0)
        m.found()
        rec.check_end(m, 2.0)
        n = len(rec.track)
        fly(rec, m, 2.0, 5.0, phase="E")                  # GUI keeps running for the review
        self.assertEqual(len(rec.track), n)
        self.assertEqual(rec.track[-1][4], "E")


# ============================================================================ PATH
class TrajectoryTests(unittest.TestCase):
    def test_one_point_per_half_second_with_altitude_and_phase(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 10.0, vel=(1.0, 0.5, 0.0))
        ts = [p[0] for p in rec.track]
        self.assertEqual(len(rec.track), 21)              # t = 0, 0.5, ..., 10
        self.assertTrue(all(abs(b - a - 0.5) < 0.06 for a, b in zip(ts, ts[1:])))
        t, x, y, z, ph = rec.track[-1]
        self.assertAlmostEqual(x, 10.0, places=1)
        self.assertAlmostEqual(y, 5.0, places=1)
        self.assertEqual((z, ph), (2.5, "Z"))

    def test_distance_and_max_altitude(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        end = fly(rec, m, 0.0, 4.0, vel=(3.0, 4.0, 0.0))          # 5 m/s for 4 s = 20 m
        fly(rec, m, 4.05, 6.0, start=end, vel=(0.0, 0.0, 1.0))    # climb ~2 m
        self.assertAlmostEqual(rec.distance, 22.0, delta=0.3)
        self.assertAlmostEqual(rec.max_alt, 4.5, delta=0.1)

    def test_phase_change_adds_a_point_right_away(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 1.0)
        rec.step(1.07, (1.07, 0, 2.5), "M", m)            # map-guided search starts mid-interval
        self.assertEqual(rec.track[-1][:1] + rec.track[-1][4:], [1.07, "M"])
        rec.step(1.1, (1.1, 0, 2.5), "C", m)              # confirming a sighting
        self.assertEqual(rec.track[-1][4], "C")

    def test_long_mission_is_thinned_not_cut(self):
        m, rec = Mission(), MissionRecorder(max_points=100)
        m.start()
        fly(rec, m, 0.0, 300.0, dt=0.25)
        self.assertLessEqual(len(rec.track), 101)
        self.assertEqual(rec.track[0][0], 0.0)            # still starts at the start ...
        self.assertGreaterEqual(rec.track[-1][0], 296.0)  # ... and reaches the end


# ============================================================================ AREA
class SearchedAreaTests(unittest.TestCase):
    def test_camera_view_marks_cells_searched(self):
        pm = small_map()
        self.assertFalse(pm.searched.any())
        pm.observe_camera(FakeMonitor(), (0.0, 0.0, 3.0), 0.1)
        seen = pm.frustum_mask(FakeMonitor(), (0.0, 0.0, 3.0))
        self.assertTrue(seen.any())
        self.assertTrue(np.array_equal(pm.searched, seen))
        self.assertAlmostEqual(float(pm.searched_time[seen].max()), 0.1)

    def test_searched_cells_add_up_and_survive_operator_commands(self):
        pm = small_map()
        pm.observe_camera(FakeMonitor(), (-3.0, -3.0, 3.0), 0.1)
        first = pm.searched.copy()
        pm.observe_camera(FakeMonitor(), (3.0, 3.0, 3.0), 0.1)
        self.assertTrue((pm.searched >= first).all())
        self.assertGreater(pm.searched.sum(), first.sum())
        n = pm.searched.sum()
        pm.exclude_zone("A", (0, 0, 5, 5))
        pm.include_all_zones()
        self.assertEqual(pm.searched.sum(), n)

    def test_sensor_footprint_counts_too(self):
        pm = small_map()
        pm.observe((0.5, 0.5))
        self.assertTrue(pm.searched[pm.to_cell((0.5, 0.5))[::-1]])

    def test_summary(self):
        pm = small_map()
        pm.searched[:5, :] = True                         # bottom half
        pm.excluded[:, :5] = True                         # left half excluded
        s = pm.searched_summary()
        self.assertEqual((s["cells"], s["total_cells"], s["area_m2"]), (50, 100, 50.0))
        self.assertEqual(s["fraction"], 0.5)
        self.assertEqual(s["fraction_allowed"], 0.5)      # 25 of the 50 allowed cells

    def test_mask_round_trip(self):
        rng = np.random.default_rng(3)
        mask = rng.random((17, 23)) < 0.4
        self.assertTrue(np.array_equal(mr.data_to_mask(mr.mask_to_data(mask)), mask))
        self.assertIsNone(mr.data_to_mask({"shape": [2, 2], "bits": "%%%"}))
        self.assertIsNone(mr.data_to_mask({"shape": [100, 100], "bits": "AA=="}))


# ============================================================================ EVENTS
class TimelineTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(mr.category_of("AVOID C"), "OPERATOR")
        self.assertEqual(mr.category_of("RETURN_PLAN"), "OPERATOR")
        self.assertEqual(mr.category_of("ARRIVED"), "SEARCH")
        self.assertEqual(mr.category_of("MAP", "Searching most likely cell (1.0, 2.0)"), "SEARCH")
        self.assertEqual(mr.category_of("MAP", "Warning: no map data"), "MISSION")
        self.assertEqual(mr.category_of("DETECT SIGHTING"), "DETECTION")
        self.assertEqual(mr.category_of("DETECT"), "MISSION")          # 'Person confirmed'
        self.assertEqual(mr.category_of("OBSTACLE UNSAFE"), "OBSTACLE")
        self.assertEqual(mr.category_of("TIME"), "MISSION")

    def test_events_get_sim_time_and_drone_position(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 5.0, vel=(1.0, 0.0, 0.0))
        m.handle(Cmd.AVOID, "C")
        m.handle(Cmd.SEARCH_FIRST, "Q")                   # rejected
        rec.step(5.05, (5.05, 0, 2.5), "Z", m)
        ops = [e for e in rec.timeline if e["category"] == "OPERATOR"]
        self.assertEqual(len(ops), 2)
        self.assertEqual(ops[0]["t"], 5.05)
        self.assertAlmostEqual(ops[0]["pos"][0], 5.05, places=1)
        self.assertTrue(ops[0]["message"].startswith("Received"))
        self.assertTrue(ops[1]["message"].startswith("Rejected"))
        review = mr.build_review(rec, m)
        self.assertEqual(review["commands"], {"total": 2, "accepted": 1, "rejected": 1})

    def test_detection_and_obstacle_alerts_reach_the_timeline(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        rec.step(0.0, (0, 0, 2.5), "Z", m)
        m.add_event(MissionEvent("SIGHTING", "WARNING", "target", (1, 1, 2.5), (3, 3, 0.5), 2.8, 7.0,
                                 message="possible person"))
        m.add_event(MissionEvent("UNSAFE", "CRITICAL", "obstacle", (1, 1, 2.5), (1.2, 1, 2), 0.2, 7.5,
                                 message="too close", response="backing away"))
        m.add_event(MissionEvent("FOUND", "INFO", "target", (1, 1, 2.5), (3, 3, 0.5), 2.8, 8.0,
                                 message="confirmed"))
        rec.step(8.0, (1, 1, 2.5), "C", m)
        cats = [e["category"] for e in rec.timeline]
        self.assertIn("DETECTION", cats)
        self.assertIn("OBSTACLE", cats)
        self.assertEqual(m.state, "FOUND")
        self.assertTrue(rec.check_end(m, 8.0))

    def test_timeline_is_capped(self):
        rec = MissionRecorder()
        for i in range(mr.TIMELINE_LIMIT + 50):
            rec.add_event(i, "MAP", "Searching most likely cell (0, 0)")
        self.assertEqual(len(rec.timeline), mr.TIMELINE_LIMIT)
        self.assertEqual(rec.timeline_count, mr.TIMELINE_LIMIT + 50)


# ============================================================================ REVIEW
def finished_review(found=True):
    pm = small_map()
    m, rec = Mission(), MissionRecorder(pm)
    m.start()
    end = fly(rec, m, 0.0, 4.0, start=(-4, -4, 2.5), vel=(1.5, 1.5, 0.0))
    pm.observe_camera(FakeMonitor(), (-2.0, -2.0, 3.0), 0.5)
    m.handle(Cmd.AVOID, "C")
    fly(rec, m, 4.05, 6.0, start=end, vel=(0.0, 1.0, 0.0), phase="M")
    if found:
        m.found()
    else:
        m.time_up((2.5, 2.5))
    rec.check_end(m, 6.0)
    zones = {"A": (3, 3), "B": (-3, 3), "C": (-3, -3), "D": (3, -3)}
    return mr.build_review(rec, m, belief=pm, zones=zones, map_half=5.0, person_xy=(2.0, 2.4),
                           max_time=60.0, most_likely=None if found else (2.5, 2.5))


class ReviewOutputTests(unittest.TestCase):
    def test_review_has_every_part(self):
        r = finished_review()
        for key in ("outcome", "end_state", "end_reason", "times", "flight", "track", "timeline",
                    "searched", "zones", "commands"):
            self.assertIn(key, r)
        self.assertEqual(r["outcome"], "SUCCESSFUL")
        self.assertGreater(r["flight"]["distance_m"], 10)
        self.assertGreater(r["searched"]["cells"], 0)
        self.assertEqual(r["zones"]["excluded"], ["C"])
        self.assertEqual(r["times"]["duration_s"], 6.0)
        json.dumps(r)                                     # plain data

    def test_write_and_load_json_and_html(self):
        r = finished_review(found=False)
        with tempfile.TemporaryDirectory() as d:
            jp, hp = mr.write_review(r, d)
            jp2, _ = mr.write_review(r, d, stem=os.path.basename(jp)[:-5])   # same name: not overwritten
            self.assertNotEqual(jp, jp2)
            back = mr.load_review(jp)
            self.assertEqual(back["outcome"], "UNSUCCESSFUL")
            with open(hp, encoding="utf-8") as f:
                page = f.read()
            for needle in ("<svg", "polyline", 'class="searched"', "Significant events", "slider",
                           "Mission UNSUCCESSFUL", "Most likely remaining cell", "AVOID C"):
                self.assertIn(needle, page)
            self.assertNotIn("http://", page.replace("http://www.w3.org/2000/svg", ""))   # offline
            with open(os.path.join(d, "bad.json"), "w") as f:
                json.dump({"hello": 1}, f)
            with self.assertRaises(ValueError):
                mr.load_review(os.path.join(d, "bad.json"))

    def test_text_summary_and_panel_text(self):
        r = finished_review()
        text = mr.format_summary(r, "x.html")
        for needle in ("Outcome: SUCCESSFUL", "Flight:", "Searched area:", "Zones:", "Key events",
                       "x.html"):
            self.assertIn(needle, text)
        short = mr.panel_text(r)
        self.assertTrue(short.startswith("SUCCESSFUL"))
        self.assertLessEqual(len(short.splitlines()), 5)

    def test_review_without_optional_parts(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 1.0)
        rec.end_early(m, 1.0, "stopped with Ctrl+C")
        r = mr.build_review(rec, m)
        self.assertIn("<svg", mr.render_html(r))
        mr.format_summary(r)

    def test_command_line_viewer(self):
        r = finished_review()
        with tempfile.TemporaryDirectory() as d:
            jp, hp = mr.write_review(r, d)
            os.remove(hp)
            out = subprocess.run([sys.executable, os.path.join(CODE_DIR, "mission_review.py"), jp],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("Outcome: SUCCESSFUL", out.stdout)
            self.assertTrue(os.path.exists(hp))           # the page is rebuilt from the data


# ============================================================================ RESUME
class ResumeTests(unittest.TestCase):
    def test_path_and_searched_cells_survive_a_save_and_load(self):
        pm = small_map()
        m, rec = Mission(), MissionRecorder(pm)
        m.start()
        fly(rec, m, 0.0, 5.0)
        pm.observe_camera(FakeMonitor(), (0.0, 0.0, 3.0), 0.2)
        with tempfile.TemporaryDirectory() as d:
            store = MissionStateStore(os.path.join(d, "ms.json"))
            store.save(store.build(m, [5, 0, 2.5], pm, 5.0, review=rec))
            loaded = store.load()
            self.assertIsNotNone(loaded.payload)
            data = loaded.payload["review"]
        pm2 = small_map()
        m2 = Mission()
        m2.restore(loaded.payload["mission"])
        rec2 = MissionRecorder(pm2)
        self.assertTrue(rec2.restore(data, m2))
        self.assertEqual(len(rec2.track), len(rec.track))
        self.assertAlmostEqual(rec2.distance, rec.distance, places=2)
        self.assertTrue(np.array_equal(pm2.searched, pm.searched))
        self.assertEqual(rec2.timeline[-1]["source"], "RESUME")
        fly(rec2, m2, 5.05, 7.0, start=(5.05, 0, 2.5))   # continues, no duplicated history lines
        self.assertEqual(sum(1 for e in rec2.timeline if e["source"] == "START"), 1)
        self.assertGreater(rec2.track[-1][0], 6.9)

    def test_damaged_review_part_is_dropped_not_fatal(self):
        m, rec = Mission(), MissionRecorder()
        m.start()
        fly(rec, m, 0.0, 1.0)
        with tempfile.TemporaryDirectory() as d:
            store = MissionStateStore(os.path.join(d, "ms.json"))
            payload = store.build(m, [1, 0, 2.5], None, 1.0, review=rec)
            payload["review"]["track"][0] = ["bad"]
            store.save(payload)
            loaded = store.load()
        self.assertIsNotNone(loaded.payload)              # the mission can still be resumed
        self.assertIsNone(loaded.payload["review"])

    def test_validate_snapshot(self):
        m, rec = Mission(), MissionRecorder(small_map())
        m.start()
        fly(rec, m, 0.0, 1.0)
        mr.validate_snapshot(rec.snapshot())
        for bad in ([], {"track": "x"}, {"track": [[0, 0, 0, 0, "?"]]},
                    {"track": [], "distance": -1}, {"track": [], "searched": {"shape": [1], "bits": ""}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mr.validate_snapshot(bad)


# ============================================================================ panel (needs Tk)
def _tk_ok():
    try:
        import tkinter
        r = tkinter.Tk()
        r.destroy()
        return True
    except Exception:
        return False


@unittest.skipUnless(_tk_ok(), "needs Tkinter and a display")
class PanelReviewTests(unittest.TestCase):
    def test_review_box_and_buttons(self):
        import operator_panel
        from operator_guidance import ZONES, ZONE_COMMANDS
        panel = operator_panel.OperatorPanel(ZONES, list(Cmd), ZONE_COMMANDS)
        try:
            self.assertFalse(panel.review_ready)
            self.assertIn("when the mission ends", panel.review_lbl.cget("text"))
            r = finished_review()
            panel.show_review(mr.panel_text(r), r["outcome"])
            self.assertTrue(panel.review_ready)
            self.assertTrue(panel.review_lbl.cget("text").startswith("SUCCESSFUL"))
            panel.set_trail_shown(False)
            self.assertEqual(panel.trail_btn.cget("text"), "Show flown path")
        finally:
            panel.close()


# ============================================================================ full missions
def _pybullet():
    try:
        import pybullet  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipIf(SLOW, "SKIP_SLOW=1")
@unittest.skipUnless(_pybullet(), "needs PyBullet")
class MissionReviewEndToEndTests(unittest.TestCase):
    def run_mission(self, *extra):
        d = tempfile.mkdtemp()
        cmd = [sys.executable, os.path.join(CODE_DIR, "main.py"), "--headless",
               "--state-file", os.path.join(d, "ms.json"), *extra]
        out = subprocess.run(cmd, cwd=CODE_DIR, capture_output=True, text=True, timeout=1800)
        files = sorted(f for f in os.listdir(os.path.join(d, "mission_reviews")) if f.endswith(".json"))
        self.assertEqual(len(files), 1, out.stdout[-3000:] + out.stderr[-3000:])
        review = mr.load_review(os.path.join(d, "mission_reviews", files[0]))
        return out.stdout, review

    def test_found_mission_is_reviewed_as_successful(self):
        out, r = self.run_mission("--person", "7", "-5.5")
        self.assertIn("Mission review", out)
        self.assertEqual((r["outcome"], r["end_state"]), ("SUCCESSFUL", "FOUND"))
        self.assertTrue(r["detection"]["found"])
        self.assertGreater(len(r["track"]), 10)
        self.assertGreater(r["searched"]["cells"], 0)
        self.assertEqual(r["timeline"][-1]["source"], "END")
        self.assertTrue(any(e["category"] == "DETECTION" for e in r["timeline"]))

    def test_time_limit_mission_is_reviewed_as_unsuccessful(self):
        out, r = self.run_mission("--person", "-12", "-12", "--max-time", "45",
                                  "--command-script", "5:AVOID:C")
        self.assertEqual((r["outcome"], r["end_state"]), ("UNSUCCESSFUL", "COMPLETE"))
        self.assertIsNotNone(r["most_likely_remaining"])
        self.assertEqual(r["times"]["end_s"], 45.0)
        self.assertEqual(r["zones"]["excluded"], ["C"])
        self.assertEqual(r["commands"]["accepted"], 1)
        self.assertGreater(r["flight"]["distance_m"], 20)


if __name__ == "__main__":
    unittest.main()
