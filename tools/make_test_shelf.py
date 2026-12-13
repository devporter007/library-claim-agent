"""Draw a synthetic test shelf (6 spines with real titles) for checking the pipeline without real books.

    python tools/make_test_shelf.py out.jpg

This is NOT a substitute for a real sweep: printed text on flat coloured blocks is far easier to read
than real spines (glare, curvature, small type, angle). Used for samples/test-shelf-*.
"""

import random
import sys

from PIL import Image, ImageDraw, ImageFont

BOOKS = [("THE REMAINS OF THE DAY", "ISHIGURO", (120, 30, 30)), ("DUNE", "FRANK HERBERT", (200, 150, 40)),
         ("MIDDLEMARCH", "GEORGE ELIOT", (30, 60, 110)), ("THE GREAT GATSBY", "F. SCOTT FITZGERALD", (20, 90, 70)),
         ("BELOVED", "TONI MORRISON", (90, 20, 80)), ("ATONEMENT", "IAN McEWAN", (50, 50, 50))]


def font(name: str, size: int):
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)
    except OSError:
        return ImageFont.load_default()


def main(out: str) -> None:
    W, H = 1600, 1000
    img = Image.new("RGB", (W, H), (160, 120, 80))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 880, W, 920], fill=(110, 80, 50))
    big, small = font("Arial Bold.ttf", 34), font("Arial.ttf", 24)
    x = 200
    for title, author, colour in BOOKS:
        w, h = random.randint(70, 110), random.randint(560, 700)
        spine = Image.new("RGB", (h, w), colour)
        sd = ImageDraw.Draw(spine)
        sd.text((20, w // 2 - 20), title, fill=(240, 230, 200), font=big)
        sd.text((h - len(author) * 20 - 20, w // 2 - 20), author, fill=(240, 230, 200), font=small)
        spine = spine.rotate(90, expand=True)
        img.paste(spine, (x, 880 - spine.size[1]))
        x += spine.size[0] + 4
    img.save(out, quality=90)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_shelf.jpg")
