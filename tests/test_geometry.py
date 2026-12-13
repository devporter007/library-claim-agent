import math

import cv2
import numpy as np
import pytest

from app.measure import room
from app.measure.scale import (FrameScale, choose, from_anchors, from_markers, refine_vertical_edges,
                               robust_ratio, spine_dims_px)

F, W, H = 1400.0, 1920, 1080
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def camera(yaw_deg, pitch_deg, dist):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    R, t = Rx @ Ry, np.array([0, 0, dist])

    def proj(x, y, z=0.0):
        q = K @ (R @ np.array([x, y, z]) + t)
        return (q[0] / q[2], q[1] / q[2])
    return proj


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (15, 5), (30, 0), (-25, 8)])
def test_rectangle_aspect_recovers_true_ratio(yaw, pitch):
    proj = camera(yaw, pitch, 600)
    tl, tr, bl, br = proj(-200, -125), proj(200, -125), proj(-200, 125), proj(200, 125)
    aspect, f, _ = room.rectangle_aspect(tl, tr, bl, br, (W, H), room.focal_from_fov(W, 66))
    assert aspect == pytest.approx(1.6, rel=0.04)


@pytest.mark.parametrize("yaw", [0, 20])
def test_wall_from_door_and_marker(yaw):
    # Wall 400 x 250 cm centred on the origin, y down. Door 203 cm tall, marker 15 cm.
    proj = camera(yaw, 4, 650)
    corners = {"tl": proj(-200, -125), "tr": proj(200, -125), "br": proj(200, 125), "bl": proj(-200, 125), "hidden": 0}
    door = room.Anchor("door", 203.2, proj(100, 125 - 203.2), proj(100, 125), 0.0)
    marker = room.Anchor("marker", 15.0, proj(-50, 0), proj(-50, 15), 0.0)
    est = room.measure_wall("w1", "f.jpg", (W, H), corners, [door, marker], [], [], 66)
    assert est.height_cm == pytest.approx(250, rel=0.03)
    assert est.width_cm == pytest.approx(400, rel=0.05)


def test_book_anchor_depth_correction():
    # Spines 25 cm in front of the wall plane look larger; the correction must undo that.
    proj = camera(0, 0, 400)
    corners = {"tl": proj(-200, -125), "tr": proj(200, -125), "br": proj(200, 125), "bl": proj(-200, 125), "hidden": 0}
    book = room.Anchor("book", 24.0, proj(0, 100, -25), proj(0, 124, -25), 25.0)
    naive = room.Anchor("book", 24.0, proj(0, 100, -25), proj(0, 124, -25), 0.0)
    est = room.measure_wall("w", "f", (W, H), corners, [book], [], [], 66)
    est_naive = room.measure_wall("w", "f", (W, H), corners, [naive], [], [], 66)
    assert abs(est.height_cm - 250) < abs(est_naive.height_cm - 250)
    assert est.height_cm == pytest.approx(250, rel=0.05)


def test_combine_rectangle_and_disagreement():
    walls = [room.WallEstimate(f"w{i}", "", w, 250, 1, "fov", ["marker"], 0.8) for i, w in enumerate([400, 300, 410, 300])]
    r = room.combine_walls(walls)
    assert r.length_m == pytest.approx(4.05)
    assert r.width_m == pytest.approx(3.0)
    assert r.floor_area_m2 == pytest.approx(12.15)
    assert r.wall_area_m2 == pytest.approx(2 * (4.05 + 3.0) * 2.5)
    walls[2].width_cm = 520
    assert any("differ" in n for n in room.combine_walls(walls).notes)


def test_combine_no_walls():
    r = room.combine_walls([])
    assert r.floor_area_m2 is None and r.confidence == 0.0


def test_marker_scale_and_skew_rejection():
    s = from_markers([{"side_px": 150.0, "skew": 1.05}], 15.0)
    assert s.px_per_cm == pytest.approx(10.0) and s.method == "marker"
    assert from_markers([{"side_px": 150.0, "skew": 1.6}], 15.0) is None


def test_anchor_scale_rejects_outlier_and_disagreement():
    s = from_anchors([(300, 20), (330, 22), (360, 24), (900, 24)], "catalog", 2)
    assert s.px_per_cm == pytest.approx(15.0, rel=0.01)
    assert from_anchors([(300, 20), (600, 20)], "catalog", 2) is None
    assert from_anchors([(300, 20)], "catalog", 2) is None


def test_choose_prefers_marker():
    a = FrameScale(10, "catalog", 3, 0.01)
    b = FrameScale(11, "marker", 1, 0.0)
    assert choose(a, None, b).method == "marker"


def test_robust_ratio():
    med, spread = robust_ratio([10, 10.2, 9.8, 30])
    assert med == pytest.approx(10.0, abs=0.2) and spread < 0.05


def test_spine_dims_orientation():
    assert spine_dims_px((0, 0, 40, 700), "upright") == (700, 40)
    assert spine_dims_px((0, 0, 700, 40), "flat") == (700, 40)


def test_refine_vertical_edges_snaps_to_spine_boundary():
    img = np.full((800, 400), 200, np.uint8)
    img[100:700, 150:200] = 40   # spine from x=150 to x=200
    x0, x1, ok = refine_vertical_edges(img, (143, 100, 207, 700))
    assert ok
    assert abs(x0 - 150) <= 1 and abs(x1 - 200) <= 1
