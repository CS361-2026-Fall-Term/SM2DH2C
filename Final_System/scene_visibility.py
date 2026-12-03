"""
File Description: Show or hide the world's obstacles and terrain in the 3D view during a mission,
so the operator can look at just the probability map (heatmap).

Three scene views (operator panel "Scene" button, or main.py --scene-view):
    all            everything drawn (default)
    no-obstacles   trees, buildings and walls hidden; roads, water and ground areas still drawn
    map-only       obstacles AND terrain features hidden: only the floor, the probability map
                   (heatmap, switched on), the zones, the drone, the person and the flown path

ONLY THE DRAWING CHANGES. Every collision shape stays where it is, so the range sensor, the
camera's line of sight, route planning and obstacle avoidance behave exactly the same whether the
obstacles are shown or not (the drone still senses and avoids a hidden tree).

How: while env_sim.build_world() runs, record() notes every body that is created with a visual
shape, and how high its visual reaches:
    top above TERRAIN_MAX_Z  -> "obstacle" (tree trunk / canopy, building walls / roofs, walls)
    otherwise                -> "terrain"  (road strips, water, grass / parking / forest floor)
To hide a body:
    visual-only body (no collision shape, e.g. the detailed tree models and building meshes):
        moved HIDE_DEPTH metres below the floor; put back exactly where it was to show it again
    body WITH a collision shape (e.g. the simple-look trees and buildings): never moved; its
        colour is made fully transparent, and the saved colour is put back to show it again
"""
import contextlib

MODES = ("all", "no-obstacles", "map-only")
MODE_LABELS = {"all": "everything", "no-obstacles": "obstacles hidden",
               "map-only": "probability map only"}
TERRAIN_MAX_Z = 0.2            # visuals reaching higher than this (m) count as obstacles
HIDE_DEPTH = 500.0             # visual-only bodies are moved this far below the floor


def _shape_top(shape_type, kw, geom):
    """Highest z of a visual shape in its own frame (metres)."""
    frame_z = (kw.get("visualFramePosition") or [0, 0, 0])[2]
    verts = kw.get("vertices")
    if verts:
        return frame_z + max(float(v[2]) for v in verts)
    if shape_type == geom["box"]:
        return frame_z + float((kw.get("halfExtents") or [0, 0, 0.5])[2])
    if shape_type == geom["sphere"]:
        return frame_z + float(kw.get("radius", 0.5))
    if shape_type == geom["cylinder"]:
        return frame_z + float(kw.get("length", kw.get("height", 1.0))) / 2
    return frame_z + 1.0                          # unknown shape: assume it stands up


class SceneVisibility:
    def __init__(self):
        self.bodies = {}          # uid -> {"kind", "solid", "pos", "orn", "links"}
        self.mode = "all"
        self._colours = {}        # (uid, link) -> original rgba, saved when first hidden
        self._hidden = set()

    # ------------------------------------------------------------------ recording
    @contextlib.contextmanager
    def record(self, p):
        """Wrap world building: every body created inside the with-block is classified."""
        geom = {"box": p.GEOM_BOX, "sphere": p.GEOM_SPHERE, "cylinder": p.GEOM_CYLINDER}
        tops = {}                                  # visual shape index -> top z in its own frame
        orig_vis, orig_body = p.createVisualShape, p.createMultiBody

        def create_visual(shapeType, *a, **kw):
            idx = orig_vis(shapeType, *a, **kw)
            try:
                tops[idx] = _shape_top(shapeType, kw, geom)
            except Exception:
                tops[idx] = 1.0
            return idx

        def create_body(*a, **kw):
            uid = orig_body(*a, **kw)
            try:
                self._note(uid, a, kw, tops)
            except Exception:                      # never let bookkeeping break world building
                pass
            return uid

        p.createVisualShape, p.createMultiBody = create_visual, create_body
        try:
            yield self
        finally:
            p.createVisualShape, p.createMultiBody = orig_vis, orig_body

    def _note(self, uid, a, kw, tops):
        names = ("baseMass", "baseCollisionShapeIndex", "baseVisualShapeIndex", "basePosition",
                 "baseOrientation")
        args = dict(zip(names, a))
        args.update(kw)
        vis = args.get("baseVisualShapeIndex", -1)
        col = args.get("baseCollisionShapeIndex", -1)
        pos = list(args.get("basePosition") or [0, 0, 0])
        orn = list(args.get("baseOrientation") or [0, 0, 0, 1])
        link_vis = list(args.get("linkVisualShapeIndices") or [])
        link_col = list(args.get("linkCollisionShapeIndices") or [])
        link_pos = list(args.get("linkPositions") or [[0, 0, 0]] * len(link_vis))
        local_tops = [tops[vis]] if vis is not None and vis >= 0 and vis in tops else []
        for v, lp in zip(link_vis, link_pos):
            if v is not None and v >= 0 and v in tops:
                local_tops.append(lp[2] + tops[v])
        if not local_tops:                         # nothing drawn: nothing to show or hide
            return
        top = pos[2] + max(local_tops)
        solid = (col is not None and col >= 0) or any(c is not None and c >= 0 for c in link_col)
        self.bodies[uid] = {"kind": "obstacle" if top > TERRAIN_MAX_Z else "terrain",
                            "solid": solid, "pos": pos, "orn": orn, "links": len(link_vis)}

    def counts(self):
        out = {"obstacle": 0, "terrain": 0}
        for b in self.bodies.values():
            out[b["kind"]] += 1
        return out

    # ------------------------------------------------------------------ showing / hiding
    def kinds_hidden(self, mode):
        return {"all": set(), "no-obstacles": {"obstacle"}, "map-only": {"obstacle", "terrain"}}[mode]

    def set_mode(self, p, mode):
        """Show / hide bodies for this mode. Returns how many bodies changed."""
        if mode not in MODES:
            raise ValueError(f"unknown scene view {mode!r} (use one of {', '.join(MODES)})")
        hide_kinds = self.kinds_hidden(mode)
        changed = 0
        for uid, b in self.bodies.items():
            want_hidden = b["kind"] in hide_kinds
            if want_hidden == (uid in self._hidden):
                continue
            try:
                self._hide(p, uid, b) if want_hidden else self._show(p, uid, b)
            except Exception:                      # body gone / GUI closed: skip it
                continue
            changed += 1
        self.mode = mode
        return changed

    def next_mode(self):
        return MODES[(MODES.index(self.mode) + 1) % len(MODES)]

    def _links(self, b):
        return [-1] + list(range(b["links"]))

    def _hide(self, p, uid, b):
        if b["solid"]:
            for link in self._links(b):
                if (uid, link) not in self._colours:
                    self._colours[(uid, link)] = self._colour(p, uid, link)
                rgba = self._colours[(uid, link)]
                p.changeVisualShape(uid, link, rgbaColor=[rgba[0], rgba[1], rgba[2], 0.0])
        else:
            x, y, z = b["pos"]
            p.resetBasePositionAndOrientation(uid, [x, y, z - HIDE_DEPTH], b["orn"])
        self._hidden.add(uid)

    def _show(self, p, uid, b):
        if b["solid"]:
            for link in self._links(b):
                p.changeVisualShape(uid, link, rgbaColor=list(self._colours.get((uid, link), (1, 1, 1, 1))))
        else:
            p.resetBasePositionAndOrientation(uid, b["pos"], b["orn"])
        self._hidden.discard(uid)

    @staticmethod
    def _colour(p, uid, link):
        for row in p.getVisualShapeData(uid) or []:
            if row[1] == link:
                return tuple(row[7])
        return (1.0, 1.0, 1.0, 1.0)

    def is_hidden(self, uid):
        return uid in self._hidden
