"""Cross-frame association: one physical book or item = one track.

A continuous sweep sees each spine in several overlapping frames. We estimate
a homography between frame pairs from SIFT matches (shelf fronts are close to
planar), project one frame's boxes into the other, and join boxes that overlap.
Joined detections are merged with union-find; each resulting group is a track.
Count = number of book tracks, so double counting only happens when the chain
of homographies breaks (logged per pair so it can be measured).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

FEATURE_WIDTH = 1000
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.25
IOU_LINK = 0.3


@dataclass
class Features:
    pts: np.ndarray          # N x 2 keypoint coordinates in full-resolution pixels
    desc: np.ndarray | None  # N x 128 float32
    size: tuple[int, int]    # (w, h) full resolution


def compute_features(img: np.ndarray) -> Features:
    # Fresh detector per call: these run in worker threads and OpenCV objects are not shared safely.
    sift = cv2.SIFT_create(nfeatures=3000)
    h, w = img.shape[:2]
    s = min(1.0, FEATURE_WIDTH / w)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kps, desc = sift.detectAndCompute(gray, None)
    pts = np.array([kp.pt for kp in kps], dtype=np.float32).reshape(-1, 2) / s
    return Features(pts=pts, desc=desc, size=(w, h))


def homography(a: Features, b: Features) -> tuple[np.ndarray | None, int]:
    """Homography mapping a's pixels into b's, and the RANSAC inlier count."""
    if a.desc is None or b.desc is None or len(a.pts) < 20 or len(b.pts) < 20:
        return None, 0
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
    pairs = matcher.knnMatch(a.desc, b.desc, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    src = a.pts[[m.queryIdx for m in good]]
    dst = b.pts[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if H is None:
        return None, 0
    inliers = int(mask.sum())
    if inliers < MIN_INLIERS or inliers / len(good) < MIN_INLIER_RATIO or not plausible(H, a.size):
        return None, inliers
    return H, inliers


def plausible(H: np.ndarray, size: tuple[int, int]) -> bool:
    """Reject degenerate warps: mirrored, wildly scaled, or non-convex."""
    w, h = size
    quad = project_points(H, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64))
    if quad is None or not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = abs(cv2.contourArea(quad.astype(np.float32)))
    return 0.25 < area / (w * h) < 4.0


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    if np.any(np.abs(p[:, 2]) < 1e-9) or np.any(p[:, 2] < 0):
        return None
    return p[:, :2] / p[:, 2:3]


def project_box(H: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = box
    q = project_points(H, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
    if q is None:
        return None
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def overlap_fraction(H: np.ndarray, size_a: tuple[int, int], size_b: tuple[int, int]) -> float:
    """Share of frame b covered by frame a after warping (for keyframe thinning)."""
    pb = project_box(H, (0, 0, size_a[0], size_a[1]))
    if pb is None:
        return 0.0
    wb, hb = size_b
    ix = max(0.0, min(pb[2], wb) - max(pb[0], 0))
    iy = max(0.0, min(pb[3], hb) - max(pb[1], 0))
    return ix * iy / (wb * hb)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_boxes(projected: list[tuple[str, tuple]], targets: list[tuple[str, tuple]],
                threshold: float = IOU_LINK) -> list[tuple[str, str, float]]:
    """Greedy one-to-one matching by IoU. Inputs are (key, box) pairs."""
    cands = []
    for ka, ba in projected:
        for kb, bb in targets:
            v = iou(ba, bb)
            if v >= threshold:
                cands.append((v, ka, kb))
    cands.sort(reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, ka, kb in cands:
        if ka in used_a or kb in used_b:
            continue
        used_a.add(ka)
        used_b.add(kb)
        out.append((ka, kb, v))
    return out


@dataclass
class UnionFind:
    parent: dict[str, str] = field(default_factory=dict)

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Keep the lexicographically smaller root so track IDs stay stable.
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return out
