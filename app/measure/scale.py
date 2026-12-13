"""Metric scale for each frame: pixels per centimetre at the plane of the spines.

Scale sources, strongest first. Each frame uses the best one available and the
method is written into every measurement it produces:

1. marker      printed ArUco marker of known side length lying flush with the spines
2. catalog     >=2 books in the frame whose resolved edition has a catalogue height
3. propagated  >=3 books already measured in a marker/catalog frame, seen again here
4. format      >=3 upright books, using standard format heights (paperback, hardcover)

No model estimates a size. A frame with none of these has no scale, and books
seen only there get no dimensions (and go to the review queue).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import cv2
import numpy as np

# Typical spine heights by format, cm. Sources: common trim sizes
# (mass-market 4.25x7in, B-format/trade 5.1-5.5x7.8-8.5in, hardcover ~6x9-9.5in).
FORMAT_HEIGHT_CM = {
    "mass_market_paperback": 17.8,
    "trade_paperback": 20.5,
    "hardcover": 24.0,
    "oversize": 30.0,
}

METHOD_CONFIDENCE = {"marker": 0.9, "catalog": 0.75, "propagated": 0.6, "format": 0.35}
METHOD_RANK = {"marker": 0, "catalog": 1, "propagated": 2, "format": 3}


@dataclass
class FrameScale:
    px_per_cm: float
    method: str
    n_anchors: int
    spread: float  # relative MAD of the anchor ratios (0 for a marker)

    @property
    def confidence(self) -> float:
        base = METHOD_CONFIDENCE[self.method]
        return round(max(0.1, base - min(self.spread, 0.3)), 2)

    def as_dict(self) -> dict:
        return {"px_per_cm": round(self.px_per_cm, 3), "method": self.method,
                "anchors": self.n_anchors, "spread": round(self.spread, 3), "confidence": self.confidence}


def robust_ratio(ratios: list[float]) -> tuple[float, float] | None:
    """Median ratio after dropping outliers beyond 2.5 MAD; returns (median, relative MAD)."""
    if not ratios:
        return None
    med = statistics.median(ratios)
    mad = statistics.median([abs(r - med) for r in ratios]) or 1e-9
    kept = [r for r in ratios if abs(r - med) <= 2.5 * 1.4826 * mad] or ratios
    med = statistics.median(kept)
    spread = statistics.median([abs(r - med) for r in kept]) / med if med else 1.0
    return med, spread


def from_markers(markers: list[dict], marker_size_cm: float) -> FrameScale | None:
    usable = [m for m in markers if m.get("skew", 9) < 1.25]
    if not usable:
        return None
    ratios = [m["side_px"] / marker_size_cm for m in usable]
    return FrameScale(statistics.median(ratios), "marker", len(usable), 0.0)


def from_anchors(pairs: list[tuple[float, float]], method: str, min_n: int) -> FrameScale | None:
    """pairs: (pixel length, known centimetres)."""
    ratios = [px / cm for px, cm in pairs if px > 0 and cm > 0]
    if len(ratios) < min_n:
        return None
    med, spread = robust_ratio(ratios)
    if spread > 0.25:
        return None  # anchors disagree too much to trust
    return FrameScale(med, method, len(ratios), spread)


def choose(*candidates: FrameScale | None) -> FrameScale | None:
    valid = [c for c in candidates if c is not None]
    if not valid:
        return None
    return min(valid, key=lambda c: (METHOD_RANK[c.method], c.spread))


def refine_vertical_edges(gray: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, bool]:
    """Snap the left/right edges of an upright spine box to the strongest nearby vertical edge.

    Model boxes are a few pixels loose; on a 40 px wide spine that is >10% of the
    thickness. Spine boundaries are strong vertical gradients, so we search a
    small window around each edge in the middle band of the spine.
    """
    x0, y0, x1, y1 = box
    h, w = gray.shape[:2]
    bw = x1 - x0
    if bw < 6 or y1 - y0 < 20:
        return x0, x1, False
    band_y0 = int(max(0, y0 + 0.2 * (y1 - y0)))
    band_y1 = int(min(h, y1 - 0.2 * (y1 - y0)))
    # Model boxes are off by a few pixels; a wider window reaches the neighbouring spine's edge.
    win = max(3, min(int(0.15 * bw), 10))
    lo = int(max(0, x0 - win))
    hi = int(min(w, x1 + win + 1))
    band = gray[band_y0:band_y1, lo:hi].astype(np.float32)
    if band.size == 0 or band.shape[1] < 3:
        return x0, x1, False
    gx = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    base = float(np.median(gx)) + 1e-6

    def snap(x: float) -> tuple[float, bool]:
        a = int(max(0, x - win - lo))
        b = int(min(len(gx), x + win - lo + 1))
        if b - a < 2:
            return x, False
        idx = np.arange(a, b)
        dist = np.abs(lo + idx - x)
        # Prefer the nearest strong edge over a slightly stronger one further away.
        i = int(idx[np.argmax(gx[a:b] / (1 + dist / 4.0))])
        if gx[i] < 1.5 * base:
            return x, False
        return float(lo + i), True

    nx0, ok0 = snap(x0)
    nx1, ok1 = snap(x1)
    if nx1 - nx0 < 0.5 * bw or nx1 - nx0 > 1.6 * bw:
        return x0, x1, False
    return nx0, nx1, ok0 or ok1


def spine_dims_px(box: tuple[float, float, float, float], orientation: str) -> tuple[float, float]:
    """(spine length px, thickness px) from an axis-aligned box."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    if orientation == "flat":
        return w, h
    return h, w
