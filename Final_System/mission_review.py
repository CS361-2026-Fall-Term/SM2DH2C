"""
File Description: Mission completion and review (KR-11).

As a search-and-rescue operator, I want the system to recognize when a mission has ended, whether
successfully or unsuccessfully, and allow me to review the drone's trajectory, searched areas,
significant events, and outcome, so that I can understand and evaluate how the mission was executed.

  MissionRecorder   runs alongside the mission (main.py calls step() every logic step):
                      * the flown path: one point every TRACK_EVERY_S of sim time (and whenever the
                        search phase changes), with altitude and phase (zone plan / map search /
                        confirming a sighting); distance flown and highest altitude
                      * a timeline of significant events with their sim time and drone position:
                        operator commands (accepted / rejected), zones searched, map cells chosen,
                        sightings, FOUND, obstacle alerts (UNSAFE, CLIMB, UNREACH, ...), mission end
                      * check_end() recognises the end of the mission: FOUND (success), time limit
                        or return to launch (COMPLETE, unsuccessful), navigation ABORT
                        (unsuccessful); end_early() covers a mission stopped before it finished
                        (operator closed the panel / window, Ctrl+C, error)
                    Its snapshot() is saved with the mission state, so --resume keeps the path.
  build_review()    collects everything into one plain-data review: outcome and reason, times,
                    path, searched cells (ProbabilityMap.searched: every cell that was in the
                    camera view), zones searched / excluded / never reached, detection result,
                    obstacles, operator commands and the event timeline.
  write_review()    writes mission_review_<date>_<time>.json and .html. The HTML page is a
                    self-contained map (no internet needed): searched cells, zones, obstacles,
                    the flown path coloured by phase, start / end / person / event markers, a
                    replay slider that moves the drone along its path, the key numbers and the
                    full event timeline.
  format_summary()  the same review as text for the terminal; panel_text() a short version for
                    the operator panel.

Review a saved mission again (no simulation needed):
    python mission_review.py                       # newest review in mission_reviews/
    python mission_review.py mission_reviews/mission_review_20261201_110000.json --open
"""
import base64
import datetime as _dt
import glob
import html
import json
import math
import os
import sys

TRACK_EVERY_S = 0.5            # one path point per half second of sim time
MAX_TRACK_POINTS = 6000        # past this, every other point is dropped (path stays complete)
TIMELINE_LIMIT = 1500          # significant events kept for the review
REVIEW_DIR = "mission_reviews"
END_STATES = ("FOUND", "COMPLETE", "ABORT")

# Phase of the search at each path point (stored as a short code).
PHASES = {"I": "not started", "Z": "zone plan", "M": "map-guided search", "C": "confirming a sighting",
          "E": "mission ended"}
PHASE_COLOURS = {"I": "#9e9e9e", "Z": "#1e88e5", "M": "#8e24aa", "C": "#ef6c00", "E": "#424242"}

# Timeline categories (from the mission history source) and their colours.
CATEGORY_COLOURS = {"OPERATOR": "#2e7d32", "SEARCH": "#1565c0", "DETECTION": "#c62828",
                    "OBSTACLE": "#e65100", "MISSION": "#37474f"}
OPERATOR_COMMANDS = ("INVESTIGATE", "SEARCH_FIRST", "AVOID", "REINCLUDE", "RETURN_PLAN")


def category_of(source, msg=""):
    """Timeline category of one mission-history line (source = its first field)."""
    head = str(source).split(" ")[0]
    if head in OPERATOR_COMMANDS:
        return "OPERATOR"
    if head == "DETECT":
        return "MISSION" if str(source) == "DETECT" else "DETECTION"   # plain DETECT = mission end
    if head == "OBSTACLE":
        return "OBSTACLE"
    if head in ("ARRIVED",) or (head == "MAP" and not str(msg).startswith("Warning")):
        return "SEARCH"
    return "MISSION"                       # START, ORDER, SETUP, TIME, NAV, map warnings, ...


def outcome_of(state, end_note=None):
    """(outcome, success) for a mission end state."""
    if state == "FOUND":
        return "SUCCESSFUL", True
    if state in ("COMPLETE", "ABORT"):
        return "UNSUCCESSFUL", False
    if state == "IDLE":
        return "NOT STARTED", False
    return "ENDED EARLY", False            # still SEARCHING when the program stopped


# ============================================================================ recorder
class MissionRecorder:
    """Records the flown path and the significant events while the mission runs."""

    def __init__(self, belief=None, every_s=TRACK_EVERY_S, max_points=MAX_TRACK_POINTS):
        self.belief = belief
        self.every_s = every_s
        self.max_points = max_points
        self.track = []                    # [t, x, y, z, phase]
        self.timeline = []                 # {"t", "category", "source", "message", "pos"}
        self.distance = 0.0                # metres flown (3D)
        self.max_alt = 0.0
        self.start_t = None                # sim time the mission started
        self.end_t = None
        self.end_state = None              # FOUND / COMPLETE / ABORT / SEARCHING (early) / IDLE
        self.end_reason = None             # text: why the mission ended
        self.end_note = None               # ended early: what stopped it
        self.ended = False
        self._next_t = 0.0
        self._last_pos = None
        self._last_phase = None
        self._hist_seen = 0                # mission.history_count already in the timeline
        self.timeline_count = 0

    # ---------------------------------------------------------------- recording
    def step(self, t, pos, phase, mission=None):
        """Call every logic step. phase: one of PHASES' codes."""
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        if self._last_pos is not None:
            self.distance += math.dist(self._last_pos, (x, y, z))
        self._last_pos = (x, y, z)
        self.max_alt = max(self.max_alt, z)
        if self.start_t is None and mission is not None and mission.state != "IDLE":
            self.start_t = round(float(t), 3)
        if not self.ended and (t >= self._next_t or phase != self._last_phase):
            self._add_point(t, x, y, z, phase)
        if mission is not None:
            self.collect(mission, t)

    def _add_point(self, t, x, y, z, phase):
        self.track.append([round(float(t), 2), round(x, 2), round(y, 2), round(z, 2), phase])
        self._last_phase = phase
        self._next_t = t + self.every_s
        if len(self.track) > self.max_points:          # keep the whole mission, at half the detail
            keep = self.track[::2]
            if keep[-1] is not self.track[-1]:
                keep.append(self.track[-1])
            self.track = keep
            self.every_s *= 2

    def collect(self, mission, t):
        """Copy new mission-history lines into the timeline, stamped with sim time + position."""
        count = getattr(mission, "history_count", len(mission.history))
        new = count - self._hist_seen
        if new <= 0:
            return
        self._hist_seen = count
        pos = [round(c, 2) for c in self._last_pos] if self._last_pos else None
        for _wall, source, msg in mission.history[-min(new, len(mission.history)):]:
            self.add_event(t, source, msg, pos)

    def add_event(self, t, source, msg, pos=None, category=None):
        self.timeline.append({"t": round(float(t), 2), "category": category or category_of(source, msg),
                              "source": str(source), "message": str(msg),
                              "pos": list(pos) if pos else None})
        self.timeline_count += 1
        if len(self.timeline) > TIMELINE_LIMIT:
            del self.timeline[:len(self.timeline) - TIMELINE_LIMIT]

    # ---------------------------------------------------------------- end of mission
    def check_end(self, mission, t):
        """True once, at the step the mission reaches FOUND / COMPLETE / ABORT."""
        if self.ended or mission.state not in END_STATES:
            return False
        self._end(mission, t, mission.state, mission.response)
        return True

    def end_early(self, mission, t, note):
        """The program is stopping before the mission ended (window closed, Ctrl+C, error)."""
        if self.ended:
            return False
        self.end_note = note
        state = mission.state
        if state == "IDLE":
            reason = f"Mission was never started ({note})"
        else:
            reason = f"Mission stopped before it finished: {note}"
        self._end(mission, t, state, reason)
        return True

    def _end(self, mission, t, state, reason):
        self.collect(mission, t)
        self.ended = True
        self.end_t = round(float(t), 2)
        self.end_state = state
        self.end_reason = reason
        if self._last_pos is not None:
            x, y, z = self._last_pos
            if not self.track or self.track[-1][0] < self.end_t:
                self.track.append([self.end_t, round(x, 2), round(y, 2), round(z, 2), "E"])
            else:
                self.track[-1][4] = "E"
        outcome, _ok = outcome_of(state)
        self.add_event(t, "END", f"Mission ended - {outcome}: {reason}",
                       [round(c, 2) for c in self._last_pos] if self._last_pos else None,
                       category="MISSION")

    # ---------------------------------------------------------------- saving (--resume)
    def snapshot(self):
        """Plain data for the mission-state file."""
        d = {"track": [list(p) for p in self.track], "timeline": list(self.timeline[-300:]),
             "distance": round(self.distance, 3), "max_alt": round(self.max_alt, 3),
             "start_t": self.start_t, "every_s": self.every_s}
        if self.belief is not None:
            d["searched"] = mask_to_data(self.belief.searched)
        return d

    def restore(self, data, mission=None):
        """Put a saved snapshot back (after validate_snapshot). Returns True if anything was used."""
        if not data:
            return False
        self.track = [list(p) for p in data.get("track", [])]
        self.timeline = list(data.get("timeline", []))
        self.timeline_count = len(self.timeline)
        self.distance = float(data.get("distance", 0.0))
        self.max_alt = float(data.get("max_alt", 0.0))
        self.start_t = data.get("start_t")
        self.every_s = float(data.get("every_s", self.every_s))
        if self.track:
            last = self.track[-1]
            self._next_t = last[0] + self.every_s
            self._last_phase = last[4]
        if mission is not None:                          # history already in the restored timeline
            self._hist_seen = getattr(mission, "history_count", len(mission.history))
        if self.belief is not None and data.get("searched"):
            mask = data_to_mask(data["searched"])
            if mask is not None and mask.shape == self.belief.searched.shape:
                self.belief.searched |= mask
        self.add_event(self.track[-1][0] if self.track else 0.0, "RESUME",
                       "Mission resumed after a restart - the flown path continues from here",
                       self.track[-1][1:4] if self.track else None, category="MISSION")
        return True


def validate_snapshot(d):
    """Raise ValueError unless d is a usable recorder snapshot (read from a possibly damaged file)."""
    if not isinstance(d, dict):
        raise ValueError("review must be an object")
    track = d.get("track")
    if not isinstance(track, list) or len(track) > 4 * MAX_TRACK_POINTS:
        raise ValueError("review.track must be a list of points")
    for pt in track:
        if not (isinstance(pt, list) and len(pt) == 5 and pt[4] in PHASES
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                        and abs(v) < 1e6 for v in pt[:4])):
            raise ValueError("review.track points must be [t, x, y, z, phase]")
    tl = d.get("timeline", [])
    if not isinstance(tl, list) or not all(isinstance(e, dict) and isinstance(e.get("message"), str)
                                           and isinstance(e.get("t"), (int, float)) for e in tl):
        raise ValueError("review.timeline must be a list of events")
    for key in ("distance", "max_alt"):
        v = d.get(key, 0.0)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
            raise ValueError(f"review.{key} must be a number >= 0")
    if d.get("searched") is not None and data_to_mask(d["searched"]) is None:
        raise ValueError("review.searched is not a valid cell mask")
    return d


def mask_to_data(mask):
    import numpy as np
    m = np.asarray(mask, dtype=bool)
    return {"shape": [int(m.shape[0]), int(m.shape[1])],
            "bits": base64.b64encode(np.packbits(m.ravel()).tobytes()).decode("ascii")}


def data_to_mask(data):
    import numpy as np
    try:
        ny, nx = int(data["shape"][0]), int(data["shape"][1])
        if ny <= 0 or nx <= 0 or ny * nx > 1_000_000:
            return None
        raw = np.frombuffer(base64.b64decode(data["bits"], validate=True), dtype=np.uint8)
        bits = np.unpackbits(raw)[:ny * nx]
        if bits.size != ny * nx:
            return None
        return bits.reshape(ny, nx).astype(bool)
    except Exception:
        return None


# ============================================================================ review
def build_review(recorder, mission, belief=None, monitor=None, nav=None, zones=None, setup=None,
                 person_xy=None, map_half=None, obstacles=None, max_time=None, most_likely=None,
                 commands=None, lkp=None, lkp_site=None):
    """Everything about the finished mission as plain data (JSON friendly)."""
    state = recorder.end_state or mission.state
    outcome, success = outcome_of(state)
    start_t = recorder.start_t if recorder.start_t is not None else 0.0
    end_t = recorder.end_t if recorder.end_t is not None else (recorder.track[-1][0] if recorder.track else 0.0)
    review = {
        "kind": "SAR mission review", "version": 1,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "outcome": outcome, "success": success, "end_state": state,
        "end_reason": recorder.end_reason or mission.response,
        "end_note": recorder.end_note,
        "times": {"start_s": start_t, "end_s": end_t, "duration_s": round(max(0.0, end_t - start_t), 2),
                  "time_limit_s": max_time},
        "flight": {"distance_m": round(recorder.distance, 2), "max_alt_m": round(recorder.max_alt, 2),
                   "points": len(recorder.track),
                   "end_position": recorder.track[-1][1:4] if recorder.track else None},
        "track": recorder.track,
        "timeline": recorder.timeline,
        "timeline_total": recorder.timeline_count,
        "setup": setup,
        "zones": None, "map": None, "searched": None, "detection": None, "obstacles": None,
        "commands": None, "most_likely_remaining": list(most_likely) if most_likely else None,
        "person_true": list(person_xy) if person_xy is not None else None,
        "lkp": list(lkp) if lkp is not None else None,          # KR-02: last known position
        "lkp_site": lkp_site,                                   # what is there (lkp_site.py)
    }
    if zones:
        review["zones"] = {
            "centers": {z: [round(c[0], 2), round(c[1], 2)] for z, c in zones.items()},
            "searched": list(mission.visited), "excluded": list(mission.excluded),
            "not_reached": [z for z in mission.plan if z not in mission.visited],
            "original_plan": list(mission.original_plan),
        }
    if map_half is not None:
        review["map"] = {"half": float(map_half)}
    if belief is not None:
        review["map"] = dict(review["map"] or {}, x_range=[belief.x0, belief.x1],
                             y_range=[belief.y0, belief.y1], cell=belief.cell)
        review["searched"] = dict(belief.searched_summary(), mask=mask_to_data(belief.searched),
                                  excluded=mask_to_data(belief.excluded))
    if monitor is not None:
        rep = monitor.report()
        review["detection"] = {k: rep.get(k) for k in (
            "found", "state", "confidence", "found_time", "found_by", "found_distance_m",
            "first_sighting_time", "sightings", "losses", "max_confidence", "estimate",
            "true_position", "estimate_error_m", "frames", "frames_in_view")}
    if nav is not None:
        review["obstacles"] = {
            "detected": len(getattr(nav, "detected", ()) or ()),
            "generated": len(obstacles or ()),
            "replans": getattr(nav, "replans", 0), "climbs": getattr(nav, "climbs", 0),
            "unsafe_alerts": getattr(nav, "unsafe_alerts", 0),
            "skipped_waypoints": len(getattr(nav, "skipped", ()) or ()),
            "closest_m": (None if getattr(nav, "min_sensed_clearance", math.inf) == math.inf
                          else round(nav.min_sensed_clearance, 2)),
        }
    if obstacles:
        review["obstacles"] = dict(review["obstacles"] or {}, shapes=obstacle_shapes(obstacles))
    ops = [e for e in recorder.timeline if e["category"] == "OPERATOR"]
    review["commands"] = {"total": len(ops),
                          "accepted": sum(1 for e in ops if e["message"].startswith("Received")),
                          "rejected": sum(1 for e in ops if e["message"].startswith("Rejected"))}
    if commands is not None:
        review["commands"]["confirm_ms_max"] = round(max(commands), 1) if commands else None
    return review


def obstacle_shapes(obstacles):
    """Map outlines of the obstacles (geo_obstacles.Obstacle records) for drawing."""
    out = []
    for ob in obstacles:
        try:
            if getattr(ob, "footprint", None):
                out.append({"kind": ob.kind, "name": ob.name, "height": round(ob.height, 1),
                            "poly": [[round(x, 2), round(y, 2)] for x, y in ob.footprint]})
            elif ob.kind == "wall" and "half_extents" in (ob.meta or {}):
                hx, hy = ob.meta["half_extents"][:2]
                out.append({"kind": "wall", "name": ob.name, "height": round(ob.height, 1),
                            "poly": [[round(ob.x - hx, 2), round(ob.y - hy, 2)], [round(ob.x + hx, 2), round(ob.y - hy, 2)],
                                     [round(ob.x + hx, 2), round(ob.y + hy, 2)], [round(ob.x - hx, 2), round(ob.y + hy, 2)]]})
            else:
                out.append({"kind": ob.kind, "name": ob.name, "height": round(ob.height, 1),
                            "circle": [round(ob.cx, 2), round(ob.cy, 2), round(min(ob.radius, 3.0), 2)]})
        except Exception:                 # never let one odd obstacle break the review
            continue
    return out


def write_review(review, folder=REVIEW_DIR, stem=None):
    """Write <stem>.json and <stem>.html into folder. Returns (json_path, html_path)."""
    os.makedirs(folder, exist_ok=True)
    stem = stem or "mission_review_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(folder, stem)
    n = 1
    while os.path.exists(base + ".json"):               # two missions in the same second
        n += 1
        base = os.path.join(folder, f"{stem}_{n}")
    json_path, html_path = base + ".json", base + ".html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(review, f, indent=1)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(review))
    return json_path, html_path


def load_review(path):
    with open(path, encoding="utf-8") as f:
        review = json.load(f)
    if not isinstance(review, dict) or review.get("kind") != "SAR mission review":
        raise ValueError(f"{path} is not a mission review file")
    return review


# ============================================================================ text
def _fmt_xy(xy):
    return f"({xy[0]:.1f}, {xy[1]:.1f})" if xy else "-"


def _fmt_t(t):
    return "-" if t is None else f"{t:.1f} s"


def summary_lines(review):
    """Key facts, one per line (terminal and operator panel)."""
    t, fl = review["times"], review["flight"]
    lines = [f"Outcome: {review['outcome']} ({review['end_state']}) - {review['end_reason']}",
             f"Time: {t['duration_s']:.1f} s searched (sim t {t['start_s']:.1f} -> {t['end_s']:.1f} s)"
             + (f", limit {t['time_limit_s']:.0f} s" if t.get("time_limit_s") else ""),
             f"Flight: {fl['distance_m']:.1f} m flown, max altitude {fl['max_alt_m']:.1f} m, "
             f"ended at {_fmt_xy(fl['end_position'])}"]
    s = review.get("searched")
    if s:
        lines.append(f"Searched area: {s['cells']} of {s['total_cells']} cells ({s['fraction']:.0%} of "
                     f"the map, {s['fraction_allowed']:.0%} of the allowed area, {s['area_m2']:.0f} m2)")
    z = review.get("zones")
    if z:
        lines.append(f"Zones: searched {', '.join(z['searched']) or 'none'} | excluded "
                     f"{', '.join(z['excluded']) or 'none'} | not reached {', '.join(z['not_reached']) or 'none'}")
    if review.get("lkp") is not None:
        lk = review["lkp"]
        line = f"Last known position: {_fmt_xy(lk)}"
        site = review.get("lkp_site") or {}
        if site.get("kind") not in (None, "ground"):
            line += f" (on {site.get('name')})"
        if review.get("person_true"):
            line += f"; the person was {math.dist(lk, review['person_true']):.1f} m from it"
        lines.append(line)
    d = review.get("detection")
    if d:
        if d.get("found"):
            lines.append(f"Person: found at t = {_fmt_t(d.get('found_time'))} by {d.get('found_by')}, "
                         f"{d.get('found_distance_m')} m away; estimate {_fmt_xy(d.get('estimate'))}, "
                         f"error {d.get('estimate_error_m')} m")
        else:
            first = d.get("first_sighting_time")
            lines.append(f"Person: not found ({d.get('sightings') or 0} sighting(s)"
                         + (f", first at t = {first:.1f} s" if first is not None else "") +
                         f", highest confidence {d.get('max_confidence') or 0:.2f})")
    if review.get("most_likely_remaining"):
        lines.append(f"Most likely remaining cell: {_fmt_xy(review['most_likely_remaining'])}")
    o = review.get("obstacles")
    if o:
        lines.append(f"Obstacles: {o.get('detected', 0)} detected, {o.get('replans', 0)} re-plans, "
                     f"{o.get('climbs', 0)} climbs, {o.get('unsafe_alerts', 0)} unsafe-distance alerts")
    c = review.get("commands") or {}
    lines.append(f"Operator commands: {c.get('total', 0)} ({c.get('accepted', 0)} accepted, "
                 f"{c.get('rejected', 0)} rejected) | significant events: {review.get('timeline_total', 0)}")
    return lines


def format_summary(review, path=None):
    lines = ["", "Mission review", "--------------"] + ["  " + l for l in summary_lines(review)]
    key = [e for e in review["timeline"] if e["category"] in ("OPERATOR", "DETECTION", "MISSION", "OBSTACLE")]
    if key:
        lines.append("  Key events:")
        for e in key[-12:]:
            lines.append(f"    t={e['t']:7.1f} s  {e['category']:<9} {e['message'][:110]}")
    if path:
        lines.append(f"  Full review (map, flown path, searched areas, all events): {path}")
    return "\n".join(lines)


def panel_text(review):
    """Short text for the operator panel's review box."""
    t, fl = review["times"], review["flight"]
    s = review.get("searched") or {}
    d = review.get("detection") or {}
    lines = [f"{review['outcome']}: {review['end_reason']}",
             f"{t['duration_s']:.0f} s, {fl['distance_m']:.0f} m flown, "
             f"{s.get('fraction_allowed', 0):.0%} of the allowed area searched"]
    z = review.get("zones")
    if z:
        lines.append(f"Zones searched: {', '.join(z['searched']) or 'none'}; not reached: "
                     f"{', '.join(z['not_reached']) or 'none'}")
    if d.get("found"):
        lines.append(f"Person found at t = {_fmt_t(d.get('found_time'))}, estimate {_fmt_xy(d.get('estimate'))}")
    elif review.get("most_likely_remaining"):
        lines.append(f"Most likely remaining cell {_fmt_xy(review['most_likely_remaining'])}")
    lines.append(f"{review.get('timeline_total', 0)} events, {(review.get('commands') or {}).get('total', 0)} "
                 "operator commands")
    return "\n".join(lines)


# ============================================================================ HTML
def _bounds(review):
    m = review.get("map") or {}
    if "x_range" in m:
        x0, x1 = m["x_range"]
        y0, y1 = m["y_range"]
    else:
        h = m.get("half", 13.0)
        x0, x1, y0, y1 = -h, h, -h, h
    h = m.get("half")
    if h:
        x0, x1, y0, y1 = min(x0, -h), max(x1, h), min(y0, -h), max(y1, h)
    for p in review["track"]:
        x0, x1, y0, y1 = min(x0, p[1]), max(x1, p[1]), min(y0, p[2]), max(y1, p[2])
    return x0 - 1, x1 + 1, y0 - 1, y1 + 1


def render_svg(review, width=760):
    """The review map as an SVG string. North is up (sim +y)."""
    x0, x1, y0, y1 = _bounds(review)
    w, h = x1 - x0, y1 - y0
    k = width / w                                  # px per metre
    height = h * k

    def X(x):
        return (x - x0) * k

    def Y(y):
        return (y1 - y) * k

    out = [f'<svg id="map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
           f'width="{width:.0f}" height="{height:.0f}" font-family="sans-serif">',
           f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#f1f5ec"/>']
    m = review.get("map") or {}
    if m.get("half"):
        hh = m["half"]
        out.append(f'<rect x="{X(-hh):.1f}" y="{Y(hh):.1f}" width="{2 * hh * k:.1f}" height="{2 * hh * k:.1f}" '
                   'fill="none" stroke="#9e9e9e" stroke-dasharray="4 3"/>')
    # searched cells / excluded cells
    s = review.get("searched")
    if s and "x_range" in m:
        cell = m["cell"]
        ex = data_to_mask(s["excluded"]) if s.get("excluded") else None
        sm = data_to_mask(s["mask"]) if s.get("mask") else None
        bx0, by0 = m["x_range"][0], m["y_range"][0]
        for name, mask, colour in (("excluded", ex, "#e57373"), ("searched", sm, "#66bb6a")):
            if mask is None:
                continue
            out.append(f'<g class="{name}" fill="{colour}" fill-opacity="0.35">')
            ny, nx = mask.shape
            for iy in range(ny):
                ix = 0
                while ix < nx:                          # merge runs of cells into one rect per row
                    if not mask[iy, ix]:
                        ix += 1
                        continue
                    j = ix
                    while j < nx and mask[iy, j]:
                        j += 1
                    cx0, cy1 = bx0 + ix * cell, by0 + (iy + 1) * cell
                    out.append(f'<rect x="{X(cx0):.1f}" y="{Y(cy1):.1f}" width="{(j - ix) * cell * k:.1f}" '
                               f'height="{cell * k:.1f}"/>')
                    ix = j
            out.append('</g>')
    # obstacles
    for ob in (review.get("obstacles") or {}).get("shapes", []):
        title = f'<title>{html.escape(ob["name"])} ({ob["height"]} m)</title>'
        if "poly" in ob:
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in ob["poly"])
            out.append(f'<polygon points="{pts}" fill="#8d8d8d" stroke="#555" stroke-width="0.6">{title}</polygon>')
        else:
            cx, cy, r = ob["circle"]
            out.append(f'<circle cx="{X(cx):.1f}" cy="{Y(cy):.1f}" r="{max(r * k, 2):.1f}" fill="#2e7d32" '
                       f'fill-opacity="0.55">{title}</circle>')
    # zones
    z = review.get("zones")
    if z:
        for name, (zx, zy) in z["centers"].items():
            st = ("excluded" if name in z["excluded"] else "searched" if name in z["searched"]
                  else "not reached")
            colour = {"excluded": "#c62828", "searched": "#616161", "not reached": "#1e88e5"}[st]
            out.append(f'<g><circle cx="{X(zx):.1f}" cy="{Y(zy):.1f}" r="13" fill="white" stroke="{colour}" '
                       f'stroke-width="2.5"/><text x="{X(zx):.1f}" y="{Y(zy) + 5:.1f}" text-anchor="middle" '
                       f'font-size="14" font-weight="bold" fill="{colour}">{name}</text>'
                       f'<title>Zone {name}: {st}</title></g>')
    # flown path, one polyline per phase run
    tr = review["track"]
    if len(tr) >= 2:
        run = [tr[0]]
        for a, b in zip(tr, tr[1:]):
            run.append(b)
            if b[4] != a[4] or b is tr[-1]:
                ph = a[4]
                pts = " ".join(f"{X(p[1]):.1f},{Y(p[2]):.1f}" for p in run)
                out.append(f'<polyline class="path" points="{pts}" fill="none" stroke="{PHASE_COLOURS.get(ph, "#000")}" '
                           f'stroke-width="2.4" stroke-linejoin="round" stroke-opacity="0.9">'
                           f'<title>{PHASES.get(ph, ph)}</title></polyline>')
                run = [b]
    # event markers (significant ones with a position)
    for i, e in enumerate(review["timeline"]):
        if e.get("pos") and e["category"] in ("OPERATOR", "DETECTION", "OBSTACLE"):
            colour = CATEGORY_COLOURS[e["category"]]
            out.append(f'<circle class="ev" data-i="{i}" cx="{X(e["pos"][0]):.1f}" cy="{Y(e["pos"][1]):.1f}" r="4.5" '
                       f'fill="{colour}" stroke="white" stroke-width="1"><title>t={e["t"]:.1f} s - '
                       f'{html.escape(e["message"][:160])}</title></circle>')
    # start / end / person
    if tr:
        sx, sy = X(tr[0][1]), Y(tr[0][2])
        out.append(f'<polygon points="{sx:.1f},{sy - 9:.1f} {sx - 8:.1f},{sy + 6:.1f} {sx + 8:.1f},{sy + 6:.1f}" '
                   'fill="#2e7d32" stroke="white"><title>Start</title></polygon>')
        ex_, ey_ = X(tr[-1][1]), Y(tr[-1][2])
        out.append(f'<rect x="{ex_ - 6:.1f}" y="{ey_ - 6:.1f}" width="12" height="12" fill="#212121" '
                   'stroke="white"><title>End of mission</title></rect>')
    if review.get("lkp"):                       # KR-02: last known position (orange diamond)
        lx, ly = X(review["lkp"][0]), Y(review["lkp"][1])
        out.append(f'<g><polygon points="{lx:.1f},{ly - 9:.1f} {lx + 9:.1f},{ly:.1f} {lx:.1f},{ly + 9:.1f} '
                   f'{lx - 9:.1f},{ly:.1f}" fill="#ff8c00" stroke="white" stroke-width="1.5"/>'
                   f'<text x="{lx + 11:.1f}" y="{ly + 4:.1f}" font-size="12" font-weight="bold" '
                   'fill="#e65100">LKP</text><title>Last known position</title></g>')
    if review.get("person_true"):
        px, py = X(review["person_true"][0]), Y(review["person_true"][1])
        out.append(f'<g stroke="#d50000" stroke-width="3"><line x1="{px - 7:.1f}" y1="{py - 7:.1f}" x2="{px + 7:.1f}" '
                   f'y2="{py + 7:.1f}"/><line x1="{px - 7:.1f}" y1="{py + 7:.1f}" x2="{px + 7:.1f}" y2="{py - 7:.1f}"/>'
                   '<title>Missing person (true position, simulation only)</title></g>')
    est = (review.get("detection") or {}).get("estimate")
    if est:
        out.append(f'<circle cx="{X(est[0]):.1f}" cy="{Y(est[1]):.1f}" r="9" fill="none" stroke="#ff6f00" '
                   'stroke-width="2.5"><title>Estimated person location</title></circle>')
    if review.get("most_likely_remaining"):
        mx, my = review["most_likely_remaining"]
        out.append(f'<circle cx="{X(mx):.1f}" cy="{Y(my):.1f}" r="8" fill="none" stroke="#6a1b9a" '
                   'stroke-dasharray="3 2" stroke-width="2.5"><title>Most likely remaining cell</title></circle>')
    # replay marker (moved by the slider)
    if tr:
        out.append(f'<circle id="drone" cx="{X(tr[-1][1]):.1f}" cy="{Y(tr[-1][2]):.1f}" r="6.5" fill="#ffeb3b" '
                   'stroke="#000" stroke-width="1.5"/>')
    # scale bar + north arrow
    bar = 5.0 if w < 80 else 20.0 if w < 300 else 50.0
    out.append(f'<g font-size="11"><line x1="12" y1="{height - 14:.1f}" x2="{12 + bar * k:.1f}" y2="{height - 14:.1f}" '
               f'stroke="#000" stroke-width="2"/><text x="12" y="{height - 19:.1f}">{bar:g} m (sim)</text>'
               f'<text x="{width - 18:.0f}" y="20" font-size="14" font-weight="bold">N</text>'
               f'<line x1="{width - 14:.0f}" y1="40" x2="{width - 14:.0f}" y2="24" stroke="#000" stroke-width="2"/></g>')
    out.append("</svg>")
    return "\n".join(out), (x0, y1, k)


def render_html(review):
    svg, (x0, y1, k) = render_svg(review)
    map_w = 760
    esc = html.escape
    banner = {"SUCCESSFUL": "#2e7d32", "UNSUCCESSFUL": "#c62828"}.get(review["outcome"], "#616161")
    rows = "".join(f"<li>{esc(l)}</li>" for l in summary_lines(review))
    legend = "".join(f'<span><i style="background:{c}"></i>{esc(PHASES[p])}</span>'
                     for p, c in PHASE_COLOURS.items() if p != "I")
    legend += ('<span><i style="background:#66bb6a;opacity:.6"></i>searched cells</span>'
               '<span><i style="background:#e57373;opacity:.6"></i>excluded cells</span>'
               '<span><i style="background:#8d8d8d"></i>obstacles</span>'
               '<span><b style="color:#2e7d32">&#9650;</b> start</span><span><b>&#9632;</b> end</span>'
               '<span><b style="color:#ff8c00">&#9670;</b> last known position</span>'
               '<span><b style="color:#d50000">&#10005;</b> person (true)</span>'
               '<span><b style="color:#ff6f00">&#9711;</b> person estimate</span>')
    trs = []
    for i, e in enumerate(review["timeline"]):
        c = CATEGORY_COLOURS.get(e["category"], "#000")
        pos = _fmt_xy(e["pos"]) if e.get("pos") else ""
        trs.append(f'<tr data-t="{e["t"]}" data-i="{i}"><td>{e["t"]:.1f}</td><td style="color:{c}"><b>{esc(e["category"])}</b></td>'
                   f'<td>{esc(e["source"])}</td><td>{esc(e["message"])}</td><td>{pos}</td></tr>')
    setup = review.get("setup") or {}
    setup_txt = ", ".join(f"{k}={v}" for k, v in setup.items() if v not in (None, "", False))
    track = json.dumps([[p[0], round((p[1] - x0) * k, 1), round((y1 - p[2]) * k, 1), p[3], p[4]] for p in review["track"]])
    t = review["times"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Mission review - {esc(review['outcome'])}</title>
<style>
body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:18px;color:#212121;background:#fafafa}}
.banner{{background:{banner};color:#fff;padding:12px 16px;border-radius:6px;font-size:20px}}
.banner small{{display:block;font-size:14px;opacity:.9;margin-top:4px}}
.wrap{{display:flex;flex-wrap:wrap;gap:18px;margin-top:14px;align-items:flex-start}}
.card{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 14px}}
ul{{margin:6px 0;padding-left:18px}} li{{margin:3px 0}}
.legend span{{display:inline-block;margin:2px 10px 2px 0;font-size:13px}}
.legend i{{display:inline-block;width:14px;height:10px;margin-right:4px;vertical-align:middle}}
table{{border-collapse:collapse;font-size:13px;width:100%}} td,th{{border-bottom:1px solid #eee;padding:3px 6px;text-align:left;vertical-align:top}}
tr.past td{{background:#f7f7f7}} tr.now td{{background:#fff59d}}
#slider{{width:100%}} .muted{{color:#666;font-size:12px}}
.filters label{{margin-right:10px;font-size:13px}}
</style></head><body>
<div class="banner">Mission {esc(review['outcome'])} &mdash; {esc(review['end_state'])}
<small>{esc(review['end_reason'] or '')}</small></div>
<div class="wrap">
<div class="card" style="width:{map_w}px">{svg}
<div class="legend">{legend}</div>
<div style="margin-top:8px"><b>Replay:</b> <span id="clock">t = {t['end_s']:.1f} s</span>
<input id="slider" type="range" min="0" max="{max(len(review['track']) - 1, 0)}" value="{max(len(review['track']) - 1, 0)}">
<span class="muted">Drag to move the drone (yellow) along its flown path; events up to that time are highlighted below.</span></div>
</div>
<div class="card" style="max-width:520px"><h3 style="margin:4px 0">Summary</h3><ul>{rows}</ul>
<p class="muted">Setup: {esc(setup_txt) or 'not recorded'}<br>Review written {esc(review['created'])}.
Positions are simulation metres (x east, y north) from the map center.</p></div>
</div>
<div class="card" style="margin-top:14px"><h3 style="margin:4px 0">Significant events ({review.get('timeline_total', len(review['timeline']))})</h3>
<div class="filters">{''.join(f'<label><input type="checkbox" class="cat" value="{c}" checked> <span style="color:{col}">{c.title()}</span></label>' for c, col in CATEGORY_COLOURS.items())}</div>
<table id="events"><tr><th>t (s)</th><th>Type</th><th>Source</th><th>Message</th><th>Drone at</th></tr>{''.join(trs)}</table></div>
<script>
const track = {track};
const slider = document.getElementById('slider'), drone = document.getElementById('drone'),
      clock = document.getElementById('clock'), rows = Array.from(document.querySelectorAll('#events tr[data-t]'));
function show(i) {{
  if (!track.length) return;
  const p = track[i]; drone.setAttribute('cx', p[1]); drone.setAttribute('cy', p[2]);
  clock.textContent = 't = ' + p[0].toFixed(1) + ' s, altitude ' + p[3].toFixed(1) + ' m';
  let last = null;
  rows.forEach(r => {{ const past = parseFloat(r.dataset.t) <= p[0] + 1e-6; r.classList.toggle('past', past);
                       r.classList.remove('now'); if (past) last = r; }});
  if (last) last.classList.add('now');
}}
slider.addEventListener('input', () => show(+slider.value));
document.querySelectorAll('.cat').forEach(cb => cb.addEventListener('change', () => {{
  const on = new Set(Array.from(document.querySelectorAll('.cat:checked')).map(c => c.value));
  rows.forEach(r => r.style.display = on.has(r.children[1].textContent) ? '' : 'none');
}}));
document.querySelectorAll('circle.ev').forEach(c => c.addEventListener('click', () => {{
  const r = rows.find(r => r.dataset.i === c.dataset.i); if (r) {{ r.scrollIntoView({{block:'center'}}); r.classList.add('now'); }}
}}));
</script>
</body></html>
"""


# ============================================================================ CLI
def newest_review(folder=REVIEW_DIR):
    files = sorted(glob.glob(os.path.join(folder, "mission_review_*.json")), key=os.path.getmtime)
    return files[-1] if files else None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Show a saved mission review (KR-11).")
    ap.add_argument("review", nargs="?", help="mission_review_*.json (default: newest in mission_reviews/)")
    ap.add_argument("--open", action="store_true", help="open the HTML review in the web browser")
    args = ap.parse_args(argv)
    path = args.review or newest_review(os.path.join(os.path.dirname(os.path.abspath(__file__)), REVIEW_DIR)) \
        or newest_review()
    if not path:
        print("No mission review found. Run a mission first (python main.py); the review is written "
              f"to {REVIEW_DIR}/ when it ends.")
        return 1
    try:
        review = load_review(path)
    except (OSError, ValueError) as exc:
        print(f"Could not read the review: {exc}")
        return 1
    html_path = os.path.splitext(path)[0] + ".html"
    with open(html_path, "w", encoding="utf-8") as f:       # (re)build the page from the data
        f.write(render_html(review))
    print(format_summary(review, html_path))
    if args.open:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(html_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
