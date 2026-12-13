"""End-to-end pipeline on synthetic shelf images, with a scripted vision model and fake catalogue/prices.

Checks the parts that must hold regardless of model quality: tracks merge across
overlapping frames (no double count), scale comes from catalogue anchors with
leave-one-out, totals equal the sum of lines, contract fields exist, frames open.
"""

import asyncio
import hashlib
import json

import cv2
import numpy as np
import pytest

from app.finalize import finalize
from app.identify.catalog import Candidate
from app.metrics import Metrics
from app.perception.vision import FrameView, ItemGroup, ItemGroups, Point, RereadBatch, RoomView
from app.pricing.engine import Quote
from app.sweep import Sweep

PX_PER_CM = 30.0
FRAME_W, FRAME_H = 1700, 1100
OFFSETS = [0, 900]
rng = np.random.default_rng(7)

# (title, author, publisher, height_cm, thickness_cm, catalogue height or None, other text)
BOOKS = [
    ("Alpha Stories", "Ann Able", "Penguin", 19.8, 2.0, 19.8, ""),
    ("Bridges of Time", "Ben Bold", "", 24.0, 3.5, None, ""),
    ("Cedar House", "Cara Cole", "Penguin", 21.0, 1.6, 21.0, ""),
    ("", "", "", 23.0, 2.6, None, ""),                               # illegible
    ("Delta Lines", "Dan Drew", "Penguin", 17.8, 2.2, 17.8, ""),
    ("Echo Valley", "Eve East", "", 22.5, 3.0, None, "SIGNED"),      # special copy
    ("Fern Notes", "Finn Fox", "Penguin", 20.0, 2.4, 20.0, ""),
    ("Grey Harbour", "Gil Gray", "", 25.0, 4.0, None, ""),
    ("Hollow Hill", "Hana Hu", "Penguin", 19.0, 1.8, 19.0, ""),
    ("Iron Gate", "Ivo Ink", "Penguin", 23.4, 2.9, 23.4, ""),
    ("Juniper", "Jo Jay", "", 18.0, 2.0, None, ""),
    ("Kestrel", "Kit Kay", "Penguin", 21.6, 2.5, 21.6, ""),
]


def build_panorama():
    w = OFFSETS[-1] + FRAME_W
    base = rng.integers(60, 200, (FRAME_H, w, 3), dtype=np.uint8)
    pano = cv2.GaussianBlur(base, (0, 0), 1.2)
    placed, x = [], 60
    for b in BOOKS:
        bw, bh = int(b[4] * PX_PER_CM), int(b[3] * PX_PER_CM)
        y1, y0 = 1000, 1000 - bh
        color = rng.integers(20, 235, 3)
        tex = rng.integers(-40, 40, (bh, bw, 3))
        pano[y0:y1, x:x + bw] = np.clip(color + tex, 0, 255).astype(np.uint8)
        placed.append((x, y0, x + bw, y1))
        x += bw + 6
    lamp = (300, 60, 520, 260)
    art = (1150, 50, 1500, 330)
    for (x0, y0, x1, y1), c in ((lamp, (30, 160, 220)), (art, (200, 40, 90))):
        pano[y0:y1, x0:x1] = np.clip(np.array(c) + rng.integers(-50, 50, (y1 - y0, x1 - x0, 3)), 0, 255).astype(np.uint8)
    return pano, placed, lamp, art


def grid(box, off):
    x0, y0, x1, y1 = box
    return [round(y0 / FRAME_H * 1000), round((x0 - off) / FRAME_W * 1000),
            round(y1 / FRAME_H * 1000), round((x1 - off) / FRAME_W * 1000)]


class ScriptedVision:
    def __init__(self, views):
        self.views = views
        self.metrics = Metrics()

    async def analyze_frame(self, jpeg):
        return self.views[hashlib.md5(jpeg).hexdigest()]

    async def reread_spines(self, crops):
        return RereadBatch(spines=[])

    async def room_keypoints(self, jpeg):
        p = lambda y, x: Point(point=[y, x], visible=True)  # noqa: E731
        return RoomView(wall_fully_in_frame=True, ceiling_left=p(0, 0), ceiling_right=p(0, 1000),
                        floor_right=p(1000, 1000), floor_left=p(1000, 0), doors=[], windows=[], shelving_units=[], notes="")

    async def group_items(self, crops):
        return ItemGroups(groups=[ItemGroup(crop_indices=[i], reason="distinct") for i, _ in crops])


@pytest.fixture
def scenario(tmp_path):
    pano, placed, lamp, art = build_panorama()
    frames, views = [], {}
    for off in OFFSETS:
        img = pano[:, off:off + FRAME_W].copy()
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        jpeg = buf.tobytes()
        spines = []
        for b, box in zip(BOOKS, placed):
            if box[2] <= off or box[0] >= off + FRAME_W:
                continue
            cut = box[0] < off or box[2] > off + FRAME_W
            vis = (max(box[0], off), box[1], min(box[2], off + FRAME_W), box[3])
            spines.append({"box_2d": grid(vis, off), "orientation": "upright", "title_text": b[0], "author_text": b[1],
                           "publisher_text": b[2], "other_text": b[6], "legibility": "clear" if b[0] else "illegible",
                           "cut_off": cut, "format_guess": "unknown", "antiquarian_cues": False})
        items = [{"box_2d": grid(lamp, off), "category": "lighting", "description": "blue desk lamp", "material": "metal",
                  "brand_model_text": "", "is_artwork": False}] if lamp[2] > off and lamp[0] < off + FRAME_W else []
        items.append({"box_2d": grid(art, off), "category": "artwork", "description": "framed red painting",
                      "material": "canvas", "brand_model_text": "", "is_artwork": True})
        view = FrameView.model_validate({"view_type": "shelf_closeup", "issues": [], "spines": spines,
                                         "shelves": [{"box_2d": [150, 0, 1000, 1000], "unit_label": "test unit", "row_from_top": 1}],
                                         "items": items})
        views[hashlib.md5(jpeg).hexdigest()] = view
        frames.append(jpeg)
    sweep = Sweep("test", vision=ScriptedVision(views), root=tmp_path)
    sweep.set_locale("GB")

    async def search(title, author=""):
        b = next((b for b in BOOKS if b[0] and b[0] == title), None)
        if not b:
            return []
        return [Candidate("google_books", f"id-{title}", "https://books/x", title, authors=[b[1]], publisher=b[2] or "Other",
                          isbn13="978000000000" + str(len(title) % 10), height_cm=b[5], published_year=2015)]
    sweep.catalog.search = search

    async def no_detail(*a, **k):
        return None
    sweep.catalog.google_detail = no_detail
    sweep.catalog.openlibrary_isbn = no_detail

    async def price_book(title, author, isbn, loc):
        mk = lambda a, c: Quote(a, "GBP", "ebay EBAY_GB: median of 3", "https://ebay/search", "2026-12-13T00:00:00+00:00",  # noqa: E731
                                False, c, 3, a * 0.9, a * 1.1, ["https://ebay/item"])
        return mk(12.5, "New"), mk(4.25, "Used, good")
    sweep.pricer.price_book = price_book

    async def price_item(query, loc):
        return Quote(40.0, "GBP", "ebay", "https://ebay/s", "2026-12-13T00:00:00+00:00", False, "", 5, 30.0, 55.0, [])
    sweep.pricer.price_item = price_item

    async def threshold(loc):
        return 120.0
    sweep.pricer.threshold_local = threshold
    return sweep, frames, placed


def test_full_pipeline(scenario):
    sweep, frames, placed = scenario

    async def run():
        sweep.log_event("section", t=0.0, section_kind="shelf_unit", label="bookcase 1")
        for i, jpeg in enumerate(frames):
            await sweep.add_frame(jpeg, float(i))
        await sweep.drain()
        sweep.log_event("section", t=1.5, section_kind="wall", label="wall 1")
        return await finalize(sweep)

    packet = asyncio.run(run())
    t = packet["totals"]
    # One line per physical book, even though most books appear in both frames.
    assert t["book_count"] == len(BOOKS)
    assert sum(1 for l in sweep.links if l["merged"]) >= 1

    lines = {b["title"]: b for b in packet["books"]}
    assert t["books_identified"] == sum(1 for b in BOOKS if b[0])
    assert t["books_unidentified"] == 1
    assert lines["Echo Valley"]["status"] == "needs_appraisal"
    assert lines["Echo Valley"]["replacement_cost"]["amount"] is None

    # Catalogue-anchored scale: a non-anchor book measured within 5% of truth.
    g = lines["Grey Harbour"]
    assert g["dimension_method"] == "catalog"
    assert g["spine_height_cm"] == pytest.approx(25.0, rel=0.05)
    assert g["spine_thickness_cm"] == pytest.approx(4.0, rel=0.08)
    # Anchor books are measured leave-one-out, so their height is a measurement, not a copy.
    assert lines["Fern Notes"]["spine_height_cm"] == pytest.approx(20.0, rel=0.05)

    # Totals add up from the lines (in code).
    assert t["books_replacement_cost"] == pytest.approx(sum(b["replacement_cost"]["amount"] or 0 for b in packet["books"]))
    assert t["books_used_value"] == pytest.approx(sum(b["used_value"]["amount"] or 0 for b in packet["books"]))
    assert t["books_replacement_cost"] == pytest.approx(12.5 * t["books_with_replacement_price"])
    assert t["items_replacement_cost_low"] == pytest.approx(sum(i["replacement_cost"]["low"] or 0 for i in packet["items"]))

    # Items: the painting seen in both frames is one line and is held for appraisal.
    cats = sorted(i["category"] for i in packet["items"])
    assert cats == ["artwork", "lighting"]
    art = next(i for i in packet["items"] if i["category"] == "artwork")
    assert art["status"] == "needs_appraisal" and art["replacement_cost"]["low"] is None

    # Contract fields present; every frame_ref opens.
    for key in ("sweep", "room", "books", "items", "totals", "review_queue"):
        assert key in packet
    for b in packet["books"]:
        for k in ("id", "shelf", "position", "frame_ref", "status", "title", "author", "edition", "isbn",
                  "spine_height_cm", "spine_thickness_cm", "id_confidence", "replacement_cost", "used_value"):
            assert k in b
        assert (sweep.dir / b["frame_ref"].split("#")[0]).exists()
        assert b["shelf"].startswith("bookcase 1")
    reasons = " ".join(q["reason"] for q in packet["review_queue"])
    assert "unidentified" in reasons and "appraisal" in reasons
    assert (sweep.dir / "report.html").exists()
    saved = json.loads((sweep.dir / "claim_packet.json").read_text())
    assert saved["totals"] == t
    assert packet["metrics"]["time_to_packet_s"] is not None
    sc = packet["second_country"]
    assert sc["country"] == "US"            # home market is GB in this test
    priced_home = [b for b in packet["books"] if b["replacement_cost"]["amount"] is not None]
    assert len(sc["books"]) == min(10, len(priced_home))
    assert [b["id"] for b in sc["books"]] == sorted(b["id"] for b in sc["books"])
    assert sc["totals"]["replacement_cost"]["amount"] == pytest.approx(
        sum(b["replacement_cost"]["amount"] for b in sc["books"] if b["replacement_cost"]["amount"] is not None))


def test_voice_exclusion_removes_book_from_claim(scenario):
    sweep, frames, placed = scenario

    async def run():
        for i, jpeg in enumerate(frames):
            await sweep.add_frame(jpeg, float(i))
        await sweep.drain()
        sweep.correction("exclude_book", "not mine", t=1.0)
        return await finalize(sweep)

    packet = asyncio.run(run())
    assert packet["totals"]["book_count"] == len(BOOKS) - 1
    assert packet["totals"]["books_excluded_by_policyholder"] == 1
    assert len(packet["excluded_books"]) == 1
