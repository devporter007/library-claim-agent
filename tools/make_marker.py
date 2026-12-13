"""Write a printable ArUco marker (DICT_4X4_50, id 0) for metric scale.

  python tools/make_marker.py --cm 15 --out tools/marker.pdf

Print at 100% (no 'fit to page'), measure the black square with a ruler and set
MARKER_SIZE_CM to what you measured. Stand it on a shelf edge flush with the spines.
"""
import argparse

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cm", type=float, default=15.0)
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--id", type=int, default=0)
ap.add_argument("--out", default="tools/marker.pdf")
a = ap.parse_args()
side = int(round(a.cm / 2.54 * a.dpi))
marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), a.id, side)
border = side // 6
page = np.full((side + 2 * border, side + 2 * border), 255, np.uint8)
page[border:border + side, border:border + side] = marker
cv2.putText(page, f"ArUco 4x4 id {a.id} - black square = {a.cm:g} cm at 100% scale", (border, border // 2),
            cv2.FONT_HERSHEY_SIMPLEX, side / 1400, 0, max(1, side // 600))
from PIL import Image  # noqa: E402

# PDF with the resolution embedded, so the printed square has the stated physical size.
Image.fromarray(page).convert("L").save(a.out, resolution=a.dpi)
print(f"wrote {a.out}: {side}px square at {a.dpi} dpi")
