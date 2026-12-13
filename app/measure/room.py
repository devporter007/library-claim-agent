"""Room dimensions from the same sweep: one wide frame per wall plus in-plane anchors.

For each wall the vision model only *locates* the four wall corners (ceiling and
floor at the two room corners) and boxes doors, windows and shelving. Code does
the geometry:

1. The wall is a planar rectangle seen in perspective. Its true aspect ratio
   (width / height) is recovered from the image quadrilateral with Zhang & He's
   rectangle method ("Whiteboard scanning and image enhancement", 2007), which
   also yields the focal length when the view is oblique enough; otherwise the
   configured field of view is used.
2. A homography maps the quad onto a rectangle [0, aspect] x [0, 1] whose unit
   is the wall height. Anything of known metric size lying in the wall plane
   fixes that unit: a printed marker (exact), a door leaf (country standard
   height), or spines already measured on this wall's shelves (corrected for
   shelf depth, since spines stand in front of the wall).
3. Wall width = aspect x height. Room = walls in order; four walls make a
   rectangle and opposite walls cross-check each other.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

import cv2
import numpy as np

ANCHOR_WEIGHT = {"marker": 1.0, "book": 0.6, "door": 0.4}


def to_px(yx: list[int] | tuple[int, int], w: int, h: int) -> tuple[float, float]:
    return yx[1] / 1000.0 * w, yx[0] / 1000.0 * h


def box_to_px(box: list[int], w: int, h: int) -> tuple[float, float, float, float]:
    y0, x0, y1, x1 = box
    return x0 / 1000 * w, y0 / 1000 * h, x1 / 1000 * w, y1 / 1000 * h


def focal_from_fov(width_px: int, hfov_deg: float) -> float:
    return (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def rectangle_aspect(tl, tr, bl, br, image_size: tuple[int, int], fallback_f: float) -> tuple[float, float, str]:
    """True width/height of a rectangle seen as quad (tl, tr, bl, br). Returns (aspect, f, f_source)."""
    u0, v0 = image_size[0] / 2.0, image_size[1] / 2.0
    m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    f = None
    source = "fov"
    if abs(n2[2]) > 1e-6 and abs(n3[2]) > 1e-6:
        f2 = -((n2[0] - n2[2] * u0) * (n3[0] - n3[2] * u0) + (n2[1] - n2[2] * v0) * (n3[1] - n3[2] * v0)) / (n2[2] * n3[2])
        if f2 > 0:
            cand = math.sqrt(f2)
            # Only trust the recovered focal length within a sane band around the prior.
            if 0.6 * fallback_f < cand < 1.6 * fallback_f:
                f, source = cand, "recovered"
    if f is None:
        f = fallback_f
    A_inv = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
    a2 = A_inv @ n2
    a3 = A_inv @ n3
    aspect = math.sqrt(float(a2 @ a2) / float(a3 @ a3))
    return aspect, f, source


@dataclass
class Anchor:
    kind: str                         # marker | door | book
    known_cm: float
    # Endpoints (image pixels) of the known length, vertical for door/book, any side for marker.
    p0: tuple[float, float]
    p1: tuple[float, float]
    in_front_cm: float = 0.0          # distance in front of the wall plane
    ref: str = ""


@dataclass
class WallEstimate:
    label: str
    frame_ref: str
    width_cm: float | None
    height_cm: float | None
    aspect: float
    focal_source: str
    anchors_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    corners_estimated: int = 0
    shelved_area_cm2: float = 0.0
    openings_area_cm2: float = 0.0
    notes: list[str] = field(default_factory=list)


def measure_wall(label: str, frame_ref: str, image_size: tuple[int, int], corners: dict,
                 anchors: list[Anchor], shelving_boxes: list, opening_boxes: list,
                 hfov_deg: float) -> WallEstimate:
    """corners: {'tl','tr','br','bl'} -> (x, y) pixels, plus 'hidden' count."""
    w, h = image_size
    tl, tr, br, bl = corners["tl"], corners["tr"], corners["br"], corners["bl"]
    f0 = focal_from_fov(w, hfov_deg)
    aspect, f, fsrc = rectangle_aspect(tl, tr, bl, br, image_size, f0)
    est = WallEstimate(label=label, frame_ref=frame_ref, width_cm=None, height_cm=None,
                       aspect=round(aspect, 4), focal_source=fsrc, corners_estimated=corners.get("hidden", 0))
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [aspect, 0], [aspect, 1], [0, 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    def rect(p):
        q = H @ np.array([p[0], p[1], 1.0])
        return q[:2] / q[2]

    # Pixel height of the wall at the image centre column, for the depth correction.
    wall_px_h = (np.linalg.norm(np.subtract(bl, tl)) + np.linalg.norm(np.subtract(br, tr))) / 2
    estimates: list[tuple[float, float, str]] = []
    for a in anchors:
        span = float(np.linalg.norm(rect(a.p1) - rect(a.p0)))
        if span <= 1e-4:
            continue
        height_cm = a.known_cm / span
        if a.in_front_cm > 0:
            # Spines nearer the camera look larger, which shrinks the estimate.
            # Distance to the wall D ~ f * H / pixel height; correct by D / (D - d). Iterate.
            for _ in range(3):
                D = f * height_cm / max(wall_px_h, 1)
                if D <= a.in_front_cm * 1.5:
                    break
                height_cm = a.known_cm / span * D / (D - a.in_front_cm)
        if 150 <= height_cm <= 600:
            estimates.append((height_cm, ANCHOR_WEIGHT[a.kind], a.kind))
        else:
            est.notes.append(f"{a.kind} anchor gave implausible wall height {height_cm:.0f} cm; ignored")
    if not estimates:
        est.notes.append("no in-plane scale anchor on this wall")
        return est
    # Weighted median.
    estimates.sort()
    total = sum(wt for _, wt, _ in estimates)
    acc = 0.0
    height = estimates[-1][0]
    for value, wt, _ in estimates:
        acc += wt
        if acc >= total / 2:
            height = value
            break
    est.height_cm = round(height, 1)
    est.width_cm = round(aspect * height, 1)
    est.anchors_used = sorted({k for _, _, k in estimates})
    best_kind = max(estimates, key=lambda e: ANCHOR_WEIGHT[e[2]])[2]
    conf = {"marker": 0.85, "book": 0.65, "door": 0.5}[best_kind]
    if len(estimates) > 1:
        vals = [v for v, _, _ in estimates]
        spread = statistics.pstdev(vals) / statistics.mean(vals)
        conf -= min(0.3, spread)
        if spread > 0.1:
            est.notes.append(f"anchors disagree by {spread:.0%}")
    conf -= 0.08 * est.corners_estimated
    if fsrc == "fov":
        conf -= 0.05
    est.confidence = round(max(0.1, conf), 2)

    def rect_area_cm2(boxes):
        total = 0.0
        for (x0, y0, x1, y1) in boxes:
            pts = np.array([rect((x0, y0)), rect((x1, y0)), rect((x1, y1)), rect((x0, y1))])
            pts[:, 0] = pts[:, 0].clip(0, aspect)
            pts[:, 1] = pts[:, 1].clip(0, 1)
            total += abs(cv2.contourArea(pts.astype(np.float32))) * height * height
        return total

    est.shelved_area_cm2 = round(rect_area_cm2(shelving_boxes), 0)
    est.openings_area_cm2 = round(rect_area_cm2(opening_boxes), 0)
    return est


@dataclass
class RoomResult:
    length_m: float | None
    width_m: float | None
    height_m: float | None
    floor_area_m2: float | None
    wall_area_m2: float | None
    wall_area_net_m2: float | None
    shelved_wall_area_m2: float | None
    shape: str
    method: str
    confidence: float
    notes: list[str]
    walls: list[WallEstimate]


def combine_walls(walls: list[WallEstimate]) -> RoomResult:
    """Walls are in the order the agent walked them (clockwise or anticlockwise)."""
    good = [w for w in walls if w.width_cm and w.height_cm]
    notes: list[str] = []
    if not good:
        return RoomResult(None, None, None, None, None, None, None, "unknown", "", 0.0,
                          ["no wall could be measured"], walls)
    height = statistics.median(w.height_cm for w in good) / 100
    widths = {i: w.width_cm / 100 for i, w in enumerate(walls) if w.width_cm}
    n = len(walls)
    shape = "rectangle"
    conf = statistics.mean(w.confidence for w in good)

    def pair(i, j):
        vals = [widths[k] for k in (i, j) if k in widths]
        if len(vals) == 2:
            diff = abs(vals[0] - vals[1]) / max(vals)
            if diff > 0.1:
                notes.append(f"opposite walls {i + 1} and {j + 1} differ by {diff:.0%}")
            return sum(vals) / 2, diff
        return (vals[0], None) if vals else (None, None)

    if n == 4:
        length, d1 = pair(0, 2)
        width, d2 = pair(1, 3)
        for d in (d1, d2):
            if d is None:
                conf -= 0.15
                notes.append("one wall of a pair unmeasured; rectangle assumed")
            elif d > 0.1:
                conf -= 0.15
    elif n in (2, 3):
        length, _ = pair(0, 2) if n == 3 else (widths.get(0), None)
        width = widths.get(1)
        conf -= 0.2
        notes.append(f"only {n} walls captured; rectangle assumed from adjacent walls")
    else:
        shape = "non-rectangular (approximated)"
        xs = [widths[k] for k in widths if k % 2 == 0]
        ys = [widths[k] for k in widths if k % 2 == 1]
        length = sum(xs) / 2 if xs else None
        width = sum(ys) / 2 if ys else None
        conf -= 0.3
        notes.append(f"{n} walls: treated as rectilinear; floor area approximated by the bounding rectangle")
    if not length or not width:
        return RoomResult(length, width, round(height, 2), None, None, None, None, shape,
                          "wall rectification", round(max(conf, 0.1), 2), notes + ["insufficient walls for area"], walls)
    perimeter = (2 * (length + width)) if n in (2, 3, 4) else sum(widths.values())
    wall_area = perimeter * height
    openings = sum(w.openings_area_cm2 for w in walls) / 1e4
    shelved = sum(w.shelved_area_cm2 for w in walls) / 1e4
    methods = sorted({a for w in good for a in w.anchors_used})
    return RoomResult(
        length_m=round(max(length, width), 2), width_m=round(min(length, width), 2), height_m=round(height, 2),
        floor_area_m2=round(length * width, 2), wall_area_m2=round(wall_area, 2),
        wall_area_net_m2=round(wall_area - openings, 2), shelved_wall_area_m2=round(shelved, 2),
        shape=shape,
        method="per-wall perspective rectification (Zhang-He aspect) scaled by in-plane anchors: " + ", ".join(methods),
        confidence=round(max(conf, 0.1), 2), notes=notes, walls=walls,
    )
