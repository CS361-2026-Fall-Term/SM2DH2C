"""
File Description: What is at the last known position (KR-02), and the LKP marker in the 3D view.

The operator may enter a last known position that lands on something a person cannot stand on or
in: a building, a lake / river, a bridge, a tree, a wall. The LKP itself is never moved (it is
what was reported, e.g. "last seen near the library", and the probability rings stay centered on
it), but the operator is told what is there, and the marker is drawn ON that object so it is
visible and not buried inside it:

    open ground   orange dot on the ground                        (normal)
    building      dot on the roof, at the building's drawn height  (warning)
    bridge        dot on the bridge deck                          (note: reasonable, e.g. a trail)
    tree          dot on top of the canopy                        (note)
    wall          dot on top of the wall                          (warning)
    water         dot floating on the water surface               (warning)

find_site(xy, scene, obstacles)  -> LkpSite (kind, name, top z, reasonable?, operator note)
add_marker(p, site)              -> PyBullet body ids of the marker (visual only: no collision,
                                    so the drone's sensors never see it)
The person is still placed only on allowed spots (main.random_person_spot rejects water,
buildings, trees and red cells), so an unusual LKP never puts the person inside a building.
"""
import math
from dataclasses import dataclass

import osm_world

GROUND_Z = 0.0
DOT_RADIUS = 0.35
DOT_RGBA = [1.0, 0.55, 0.0, 1.0]           # orange (the same colour as the LKP label and review)
POST_HEIGHT = 1.4                          # a thin post under the dot on open ground (visible from above)


@dataclass
class LkpSite:
    kind: str           # "ground" | "building" | "bridge" | "tree" | "wall" | "water"
    name: str           # e.g. 'building "Kerr Library"', "tree 4", "water", "open ground"
    top: float          # z of the surface the marker sits on (sim m)
    reasonable: bool    # False = a person can't really be exactly here (building, wall, water)
    note: str           # one line for the operator panel / console

    def marker_text(self):
        return "LKP" if self.kind == "ground" else f"LKP (on {self.label()})"

    def label(self):
        return {"building": "building roof", "bridge": "bridge", "tree": "tree",
                "wall": "wall", "water": "water"}.get(self.kind, "ground")


def _bridge_deck(scene, xy):
    """(deck height, width) if xy is on a bridge deck, else None. Same profile as
    osm_world._bridge_bodies: ramps up from the road layer to the deck and back down."""
    for pts, width, cat in getattr(scene, "bridges", []) or []:
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.dist(a, b))
        total = cum[-1]
        if total < 1e-3:
            continue
        best = None
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((xy[0] - a[0]) * dx + (xy[1] - a[1]) * dy) / L2))
            d = math.hypot(xy[0] - a[0] - t * dx, xy[1] - a[1] - t * dy)
            if best is None or d < best[0]:
                best = (d, cum[i] + t * math.sqrt(L2))
        if best is None or best[0] > width / 2:
            continue
        base = osm_world.LINE_LAYERS.get(cat, (0.03,))[0]
        deck = min(osm_world.BRIDGE_MAX_DECK, max(0.25, 0.06 * total))
        ramp = min(0.3 * total, max(1.0, 4 * deck))
        u = max(0.0, min(1.0, min(best[1], total - best[1]) / ramp))
        return base + (deck - base) * u * u * (3 - 2 * u)
    return None


def find_site(xy, scene=None, obstacles=(), detailed=True):
    """What is at the LKP. scene: OSM scene (None for the practice world); obstacles:
    env_sim.OBSTACLE_INFO values (geo_obstacles.Obstacle: buildings, trees, walls)."""
    x, y = float(xy[0]), float(xy[1])
    where = f"({x:.1f}, {y:.1f})"
    # bridge first: a deck over water is a reasonable place to have been seen
    if scene is not None:
        deck = _bridge_deck(scene, (x, y))
        if deck is not None:
            return LkpSite("bridge", "bridge", deck, True,
                           f"Last known position {where} is on a bridge: the marker is on the deck.")
    # buildings, walls and trees (the same objects the drone senses)
    for ob in obstacles:
        kind = getattr(ob, "kind", "")
        if kind == "building" and ob.footprint and osm_world.point_in_polygon((x, y), ob.footprint):
            top = ob.height
            if detailed and scene is not None:
                i = (ob.meta or {}).get("index")
                if i is not None and 0 <= i < len(scene.buildings):
                    top = float(scene.buildings[i][2].get("visual_height") or top)
            return LkpSite("building", ob.name, top, False,
                           f"Warning: the last known position {where} is on {ob.name} "
                           f"(roof {top:.1f} m). The marker is on the roof. Nobody is placed inside "
                           "the building; the search still centers on this point.")
        if kind == "wall":
            hx, hy = (ob.meta or {}).get("half_extents", (0, 0, 0))[:2]
            if abs(x - ob.x) <= hx and abs(y - ob.y) <= hy:
                return LkpSite("wall", ob.name, ob.height, False,
                               f"Warning: the last known position {where} is on {ob.name}. The "
                               "marker is on top of it; the person is placed beside it.")
        if kind == "tree" and math.hypot(x - ob.cx, y - ob.cy) <= max(0.5, 0.6 * ob.radius):
            return LkpSite("tree", ob.name, ob.height, True,
                           f"Last known position {where} is under {ob.name}: the marker is on top "
                           "of the tree so it can be seen from above.")
    # water (lakes, rivers, ponds)
    if scene is not None and any(osm_world.point_in_polygon((x, y), w) for w in scene.water):
        z = osm_world.SURFACE_LAYERS["water"][0]
        return LkpSite("water", "water", z, False,
                       f"Warning: the last known position {where} is in water (lake or river). The "
                       "marker floats on the surface; the person is placed on dry land nearby.")
    return LkpSite("ground", "open ground", GROUND_Z, True, f"Last known position {where}.")


def add_marker(p, site, xy):
    """The orange LKP dot on whatever is at the LKP (a thin post under it on open ground).
    Visual only (no collision shape): the drone's range sensor and camera rays never hit it."""
    ids = []
    z = site.top + DOT_RADIUS
    if site.kind == "ground":
        post = p.createVisualShape(p.GEOM_CYLINDER, radius=0.05, length=POST_HEIGHT, rgbaColor=DOT_RGBA)
        ids.append(p.createMultiBody(0, -1, post, [xy[0], xy[1], POST_HEIGHT / 2]))
        z = POST_HEIGHT + DOT_RADIUS * 0.6
    dot = p.createVisualShape(p.GEOM_SPHERE, radius=DOT_RADIUS, rgbaColor=DOT_RGBA)
    ids.append(p.createMultiBody(0, -1, dot, [xy[0], xy[1], z]))
    return ids, z
