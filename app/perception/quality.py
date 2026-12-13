"""Deterministic frame checks: blur, glare, darkness, and printed scale markers.

These run in code on every keyframe so the live agent can say "slow down" or
"there's glare" while the user is still in front of the shelf, without waiting
for a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import settings

QC_WIDTH = 640


@dataclass
class Quality:
    sharpness: float        # variance of Laplacian on a 640 px copy
    glare_fraction: float   # share of pixels in large saturated blobs
    mean_brightness: float
    blurry: bool
    glare: bool
    dark: bool

    @property
    def usable(self) -> bool:
        return not (self.blurry or self.dark)

    def issues(self) -> list[str]:
        out = []
        if self.blurry:
            out.append("blur")
        if self.glare:
            out.append("glare")
        if self.dark:
            out.append("dark")
        return out

    def as_dict(self) -> dict:
        return {
            "sharpness": round(self.sharpness, 1),
            "glare_fraction": round(self.glare_fraction, 4),
            "mean_brightness": round(self.mean_brightness, 1),
            "issues": self.issues(),
        }


def decode(jpeg: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode frame")
    return img


def _small_gray(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = QC_WIDTH / w if w > QC_WIDTH else 1.0
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def assess(img: np.ndarray) -> Quality:
    gray = _small_gray(img)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Glare: saturated regions big enough to hide spine text, not specular dots.
    _, sat = cv2.threshold(gray, 248, 255, cv2.THRESH_BINARY)
    sat = cv2.morphologyEx(sat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    glare = float(np.count_nonzero(sat)) / sat.size
    mean = float(gray.mean())
    return Quality(
        sharpness=sharp,
        glare_fraction=glare,
        mean_brightness=mean,
        blurry=sharp < settings.blur_laplacian_min,
        glare=glare > settings.glare_fraction_max,
        dark=mean < settings.dark_mean_min,
    )


def _aruco_detector():
    # Per call: detection runs in worker threads.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_markers(img: np.ndarray) -> list[dict]:
    """Return printed markers with corner pixels (full-resolution coordinates)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _aruco_detector().detectMarkers(gray)
    out = []
    if ids is None:
        return out
    for quad, marker_id in zip(corners, ids.flatten()):
        pts = quad.reshape(4, 2).astype(float)
        sides = [float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)]
        out.append({
            "id": int(marker_id),
            "corners": pts.round(2).tolist(),
            "side_px": float(np.mean(sides)),
            # Strong foreshortening makes the mean side a poor ruler.
            "skew": float(max(sides) / max(min(sides), 1e-6)),
        })
    return out
