"""After the sweep: finish identification, measure, price, measure the room, build the packet."""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
from collections import Counter
from dataclasses import asdict

import cv2
import numpy as np

from .config import settings
from .measure import room as roommod
from .measure.scale import FORMAT_HEIGHT_CM, METHOD_RANK, FrameScale, choose, from_anchors, from_markers, spine_dims_px
from .locales import resolve as resolve_locale
from .packet.assemble import assemble, price_block
from .packet.report import write_report
from .pricing.appraisal import book_appraisal_reasons, item_needs_appraisal, over_threshold
from .sweep import LEGIBILITY_RANK, Obs, Sweep

log = logging.getLogger(__name__)


def _crop(img: np.ndarray, box, pad_x: float = 0.15, pad_y: float = 0.04, min_long: int = 400) -> bytes:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    h, w = img.shape[:2]
    xa, xb = int(max(0, x0 - pad_x * max(bw, bh * 0.05))), int(min(w, x1 + pad_x * max(bw, bh * 0.05)))
    ya, yb = int(max(0, y0 - pad_y * bh)), int(min(h, y1 + pad_y * bh))
    crop = img[ya:yb, xa:xb]
    long_side = max(crop.shape[:2]) if crop.size else 0
    if 0 < long_side < min_long:
        s = min_long / long_side
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else b""


class FrameImages:
    def __init__(self, sweep: Sweep):
        self.sweep = sweep
        self._cache: dict[int, np.ndarray] = {}

    def get(self, idx: int) -> np.ndarray:
        if idx not in self._cache:
            if len(self._cache) > 24:
                self._cache.pop(next(iter(self._cache)))
            self._cache[idx] = cv2.imread(str(self.sweep.dir / self.sweep.frames[idx].file))
        return self._cache[idx]


# ----------------------------------------------------------------- re-read pass

async def reread_pass(sweep: Sweep, images: FrameImages) -> int:
    """Second look at unidentified spines: crop at full resolution and read again."""
    todo: list[Obs] = []
    for root, keys in sweep.tracks("book").items():
        ident, _, conflicts = sweep.identification_for(keys)
        if ident or conflicts:
            continue
        best = sweep.best_obs(keys)
        long_side = max(best.box[2] - best.box[0], best.box[3] - best.box[1])
        if best.cut_off or long_side < 60 or best.reread:
            continue
        todo.append(best)
    if not todo:
        return 0
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]

    async def run(batch: list[Obs]):
        crops = [_crop(images.get(o.frame), o.box) for o in batch]
        try:
            res = await sweep.vision.reread_spines(crops)
        except Exception as exc:
            log.warning("reread failed: %s", exc)
            return 0
        n = 0
        for r in res.spines:
            if not 0 <= r.crop_index < len(batch):
                continue
            o = batch[r.crop_index]
            o.reread = True
            if LEGIBILITY_RANK[r.legibility.value] >= LEGIBILITY_RANK.get(o.legibility, 0) and r.title_text.strip():
                o.title, o.author = r.title_text.strip(), r.author_text.strip()
                o.publisher, o.other = r.publisher_text.strip(), r.other_text.strip()
                o.legibility = r.legibility.value
                if o.spine_text().query_ok():
                    sweep.schedule_identify(o)
                    n += 1
        return n

    with sweep.metrics.stage("finalize.reread"):
        counts = await asyncio.gather(*(run(b) for b in batches))
    return sum(counts)


# ------------------------------------------------------------------ measurement

def _anchor_len(o: Obs) -> float:
    return spine_dims_px(o.box, o.orientation)[0]


def compute_measurements(sweep: Sweep) -> tuple[dict[int, FrameScale], dict[str, dict]]:
    """Per-frame scale and per-track spine dimensions."""
    book_tracks = sweep.tracks("book")
    root_of = {k: r for r, ks in book_tracks.items() for k in ks}
    ident_of = {r: sweep.identification_for(ks)[0] for r, ks in book_tracks.items()}

    def catalog_cm(o: Obs) -> float | None:
        ident = ident_of.get(root_of.get(o.key))
        if ident and ident.edition_resolved and ident.catalog_height_cm and o.orientation == "upright" and not o.cut_off:
            return ident.catalog_height_cm
        return None

    scales: dict[int, FrameScale] = {}
    analyzed = [f for f in sweep.frames.values() if f.status == "analyzed"]
    for f in analyzed:
        books = [sweep.obs[k] for k in sweep.frame_obs.get(f.idx, []) if sweep.obs[k].kind == "book"]
        pairs = [(_anchor_len(o), c) for o in books if (c := catalog_cm(o))]
        s = choose(from_markers(f.markers, settings.marker_size_cm), from_anchors(pairs, "catalog", 2))
        if s:
            scales[f.idx] = s

    def measure(o: Obs, s: FrameScale, f_idx: int) -> tuple[float, float, FrameScale] | None:
        if o.cut_off:
            return None
        if s.method == "catalog" and catalog_cm(o):
            # Leave-one-out: never measure an anchor book with a scale it helped set.
            books = [sweep.obs[k] for k in sweep.frame_obs.get(f_idx, []) if sweep.obs[k].kind == "book" and k != o.key]
            s2 = from_anchors([(_anchor_len(b), c) for b in books if (c := catalog_cm(b))], "catalog", 2)
            s2 = choose(from_markers(sweep.frames[f_idx].markers, settings.marker_size_cm), s2)
            if not s2:
                return None
            s = s2
        length_px, thick_px = spine_dims_px(o.box, o.orientation)
        return length_px / s.px_per_cm, thick_px / s.px_per_cm, s

    def measure_tracks() -> dict[str, dict]:
        out = {}
        for root, keys in book_tracks.items():
            results = []
            for k in keys:
                o = sweep.obs[k]
                s = scales.get(o.frame)
                if not s:
                    continue
                m = measure(o, s, o.frame)
                if m:
                    results.append((METHOD_RANK[m[2].method], m, o))
            if not results:
                continue
            best_rank = min(r[0] for r in results)
            tier = [r for r in results if r[0] == best_rank]
            hs = [r[1][0] for r in tier]
            ts = [r[1][1] for r in tier]
            s0 = tier[0][1][2]
            orient = Counter(r[2].orientation for r in tier).most_common(1)[0][0]
            conf = s0.confidence * (0.7 if orient == "leaning" else 1.0)
            out[root] = {"height_cm": round(statistics.median(hs), 1), "thickness_cm": round(statistics.median(ts), 1),
                         "method": s0.method, "confidence": round(conf, 2), "n_obs": len(tier),
                         "orientation": orient, "edge_refined": any(r[2].edge_refined for r in tier)}
        return out

    dims = measure_tracks()
    # Propagate: frames without their own scale borrow it from books measured elsewhere.
    for f in analyzed:
        if f.idx in scales:
            continue
        books = [sweep.obs[k] for k in sweep.frame_obs.get(f.idx, []) if sweep.obs[k].kind == "book"]
        pairs = []
        for o in books:
            d = dims.get(root_of.get(o.key))
            if d and d["method"] in ("marker", "catalog") and not o.cut_off and o.orientation == "upright":
                pairs.append((_anchor_len(o), d["height_cm"]))
        s = from_anchors(pairs, "propagated", 3)
        if s:
            scales[f.idx] = s
    for f in analyzed:
        if f.idx in scales:
            continue
        books = [sweep.obs[k] for k in sweep.frame_obs.get(f.idx, []) if sweep.obs[k].kind == "book"]
        pairs = [(_anchor_len(o), FORMAT_HEIGHT_CM[o.format]) for o in books
                 if o.format in FORMAT_HEIGHT_CM and o.orientation == "upright" and not o.cut_off]
        # Format heights vary more than catalogue heights; accept a looser spread.
        ratios = [p / c for p, c in pairs]
        if len(ratios) >= 3:
            med = statistics.median(ratios)
            spread = statistics.median(abs(r - med) for r in ratios) / med
            scales[f.idx] = FrameScale(med, "format", len(ratios), min(spread, 0.3))
    dims = measure_tracks()
    for d in dims.values():
        if not (8 <= d["height_cm"] <= 60) or not (0.3 <= d["thickness_cm"] <= 15):
            d["implausible"] = True
    return scales, dims


# ------------------------------------------------------------------------ room

async def measure_room(sweep: Sweep, images: FrameImages, scales: dict, dims: dict) -> roommod.RoomResult:
    walls = sweep.sections("wall")
    if not walls:
        return roommod.combine_walls([])
    all_sections = sweep.sections()
    root_of = {k: r for r, ks in sweep.tracks("book").items() for k in ks}
    estimates: list[roommod.WallEstimate] = []

    async def one_wall(i: int, sec: dict) -> roommod.WallEstimate:
        later = [s["t"] for s in all_sections if s["t"] > sec["t"]]
        end = min(later) if later else sweep.duration_s + 1
        frames = [f for f in sweep.frames.values()
                  if sec["t"] - 1 <= f.t <= end and f.status in ("analyzed", "redundant", "queued")]
        frames.sort(key=lambda f: (f.view_type not in ("wide_wall", "room_overview"), -f.quality["sharpness"]))
        tried = []
        for f in frames[:2]:
            img = images.get(f.idx)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            try:
                rv = await sweep.vision.room_keypoints(buf.tobytes())
            except Exception as exc:
                log.warning("room keypoints failed: %s", exc)
                continue
            w, h = f.w, f.h
            corners = {"tl": roommod.to_px(rv.ceiling_left.point, w, h), "tr": roommod.to_px(rv.ceiling_right.point, w, h),
                       "br": roommod.to_px(rv.floor_right.point, w, h), "bl": roommod.to_px(rv.floor_left.point, w, h),
                       "hidden": sum(not p.visible for p in (rv.ceiling_left, rv.ceiling_right, rv.floor_right, rv.floor_left))}
            shelves_px = [roommod.box_to_px(b, w, h) for b in rv.shelving_units if len(b) == 4]
            anchors: list[roommod.Anchor] = []
            for m in f.markers:
                if m["skew"] < 1.6:
                    c = m["corners"]
                    mx = sum(p[0] for p in c) / 4
                    my = sum(p[1] for p in c) / 4
                    on_shelf = any(x0 <= mx <= x1 and y0 <= my <= y1 for x0, y0, x1, y1 in shelves_px)
                    # Left edge of the marker, top to bottom: a known vertical length.
                    anchors.append(roommod.Anchor("marker", settings.marker_size_cm, tuple(c[0]), tuple(c[3]),
                                                  settings.shelf_depth_cm if on_shelf else 0.0, f"marker {m['id']}"))
            for b in rv.doors:
                if len(b) == 4:
                    x0, y0, x1, y1 = roommod.box_to_px(b, w, h)
                    xc = (x0 + x1) / 2
                    anchors.append(roommod.Anchor("door", sweep.locale.door_height_cm if sweep.locale else 200.0,
                                                  (xc, y0), (xc, y1), 0.0, "door leaf"))
            for k in sweep.frame_obs.get(f.idx, []):
                o = sweep.obs[k]
                d = dims.get(root_of.get(k))
                if o.kind == "book" and d and d["method"] in ("marker", "catalog") and o.orientation == "upright" and not o.cut_off:
                    xc = (o.box[0] + o.box[2]) / 2
                    anchors.append(roommod.Anchor("book", d["height_cm"], (xc, o.box[1]), (xc, o.box[3]),
                                                  settings.shelf_depth_cm * 0.9, root_of.get(k, "")))
            openings = [roommod.box_to_px(b, w, h) for b in list(rv.doors) + list(rv.windows) if len(b) == 4]
            est = roommod.measure_wall(sec.get("label") or f"wall {i + 1}", f.file, (w, h), corners, anchors,
                                       shelves_px, openings, settings.camera_hfov_deg)
            if not rv.wall_fully_in_frame:
                est.confidence = round(max(0.1, est.confidence - 0.2), 2)
                est.notes.append("wall not fully in frame; corners extended")
            tried.append(est)
        good = [e for e in tried if e.height_cm]
        if not good:
            return tried[0] if tried else roommod.WallEstimate(sec.get("label") or f"wall {i + 1}", "", None, None, 0, "",
                                                               notes=["no usable frame for this wall"])
        return max(good, key=lambda e: e.confidence)

    with sweep.metrics.stage("finalize.room"):
        estimates = await asyncio.gather(*(one_wall(i, s) for i, s in enumerate(walls)))
    return roommod.combine_walls(list(estimates))


# ------------------------------------------------------------------- pipeline

async def second_country_prices(sweep: Sweep, book_rows: list[dict]) -> dict | None:
    """Price the first N identified, priced books again for a second country (same queries, same filters).

    Kept outside the claim totals: it is a cross-market comparison, not part of the claim.
    """
    home = sweep.locale
    if not home:
        return None
    code = settings.second_country
    if code.upper() == home.country:
        code = settings.second_country_alt
    loc2 = resolve_locale(code)
    if not loc2 or loc2.country == home.country:
        return None
    picked = sorted((r for r in book_rows if r.get("line_id") and r["ident"] and not r["excluded"]
                     and not r["appraisal"] and r["new"] is not None and (r["new"].ok or r["used"].ok)),
                    key=lambda r: r["line_id"])[:settings.second_country_books]
    if not picked:
        return None
    with sweep.metrics.stage("finalize.price_second_country"):
        quotes = await asyncio.gather(*(sweep.pricer.price_book(r["ident"].title.split(":")[0], r["ident"].author,
                                                                r["ident"].isbn, loc2) for r in picked))
    lines = []
    for r, (new, used) in zip(picked, quotes):
        lines.append({
            "id": r["line_id"], "title": r["ident"].title, "author": r["ident"].author,
            "home": {"country": home.country, "currency": home.currency,
                     "replacement": r["new"].amount, "used": r["used"].amount},
            "replacement_cost": price_block(new, kind="replacement"),
            "used_value": price_block(used, kind="used"),
        })

    def total(key: str) -> dict:
        vals = [ln[key]["amount"] for ln in lines if ln[key]["amount"] is not None]
        return {"amount": round(sum(vals), 2), "lines_priced": len(vals), "lines_unpriced": len(lines) - len(vals)}

    return {
        "country": loc2.country, "currency": loc2.currency,
        "note": "Cross-market comparison for the first identified, priced books; not part of the claim totals. "
                "Same search queries and listing filters as the home market. Unpriced lines are excluded from these totals.",
        "books": lines,
        "totals": {"replacement_cost": total("replacement_cost"), "used_value": total("used_value")},
    }


async def finalize(sweep: Sweep) -> dict:
    sweep.ended = True
    sweep.metrics.sweep_ended_at = time.monotonic()
    images = FrameImages(sweep)
    with sweep.metrics.stage("finalize.drain_frames"):
        await sweep.drain()
    await reread_pass(sweep, images)
    with sweep.metrics.stage("finalize.drain_identify"):
        await sweep.drain()
    with sweep.metrics.stage("finalize.measure"):
        scales, dims = await asyncio.to_thread(compute_measurements, sweep)

    loc = sweep.locale
    threshold = await sweep.pricer.threshold_local(loc) if loc else None
    root_corrections: dict[str, list[dict]] = {}
    for ev in sweep.events:
        if ev["kind"] == "correction":
            for key in ev.get("targets", []):
                if key in sweep.obs:
                    root_corrections.setdefault(sweep.uf.find(key), []).append(ev)
    answers = {}
    for ev in sweep.events:
        if ev["kind"] == "answer" and ev.get("track") in sweep.obs:
            answers[sweep.uf.find(ev["track"])] = ev["answer"]

    # ---- books
    book_tracks = sweep.tracks("book")
    book_rows = []
    sem = asyncio.Semaphore(6)

    async def book_row(root: str, keys: list[str]) -> dict:
        ident, ident_obs, conflicts = sweep.identification_for(keys)
        best = ident_obs or sweep.best_obs(keys)
        frame = sweep.frames[best.frame]
        corr = root_corrections.get(root, [])
        excluded = any(c["correction"] in ("exclude_shelf", "exclude_book") for c in corr)
        said = [f"{c['correction'].replace('_', ' ')}{': ' + c['details'] if c.get('details') else ''}"
                for c in corr if c["correction"] in ("first_edition", "signed", "rare")]
        notes = [c.get("details", "") for c in corr if c["correction"] == "condition"]
        other_text = " ".join(sweep.obs[k].other for k in keys if sweep.obs[k].other)
        reasons = book_appraisal_reasons(
            other_text=other_text, antiquarian_cues=any(sweep.obs[k].antiquarian for k in keys),
            edition_year=ident.edition_year if ident else None, corrections=said)
        new = used = None
        if ident and not reasons and not excluded and loc:
            async with sem:
                new, used = await sweep.pricer.price_book(ident.title.split(":")[0], ident.author, ident.isbn, loc)
            if over_threshold([new.amount, used.amount], threshold):
                reasons.append(f"listing prices above the appraisal threshold ({threshold:.0f} {loc.currency})")
                new = used = None
        sec = sweep.section_at(frame.t)
        unit = (sec or {}).get("label") if (sec or {}).get("section_kind") == "shelf_unit" else ""
        return {
            "root": root, "keys": keys, "best": best, "frame": frame, "ident": ident, "conflicts": conflicts,
            "dims": dims.get(root), "scale": scales.get(best.frame), "excluded": excluded,
            "appraisal": reasons, "new": new, "used": used, "notes": notes,
            "unit": unit or best.unit_label or "unassigned", "row": best.row,
            "first_seen": min(sweep.frames[sweep.obs[k].frame].t for k in keys),
        }

    with sweep.metrics.stage("finalize.price_books"):
        book_rows = await asyncio.gather(*(book_row(r, ks) for r, ks in book_tracks.items()))

    # ---- items: merge duplicates the homography chain missed, then price.
    item_tracks = sweep.tracks("item")
    groups = [[r] for r in item_tracks]
    if 1 < len(item_tracks) <= 60:
        roots = list(item_tracks)
        crops = []
        for i, r in enumerate(roots):
            o = sweep.best_obs(item_tracks[r])
            crops.append((i, _crop(images.get(o.frame), o.box, 0.05, 0.05, 256)))
        try:
            res = await sweep.vision.group_items(crops)
            seen, merged = set(), []
            for g in res.groups:
                idx = [i for i in g.crop_indices if 0 <= i < len(roots) and i not in seen]
                seen.update(idx)
                if idx:
                    merged.append([roots[i] for i in idx])
            merged += [[roots[i]] for i in range(len(roots)) if i not in seen]
            groups = merged
        except Exception as exc:
            log.warning("item dedup failed, keeping tracker groups: %s", exc)

    async def item_row(group: list[str]) -> dict:
        keys = [k for r in group for k in item_tracks[r]]
        best = sweep.best_obs(keys)
        frame = sweep.frames[best.frame]
        category = Counter(sweep.obs[k].category for k in keys).most_common(1)[0][0]
        brand = next((sweep.obs[k].brand for k in keys if sweep.obs[k].brand), "")
        is_art = any(sweep.obs[k].is_artwork for k in keys)
        answer = next((answers[r] for r in group if r in answers), "")
        appraisal = item_needs_appraisal(category, is_art, answer)
        s = scales.get(best.frame)
        dims_cm = None
        if s and s.method in ("marker", "catalog", "propagated"):
            dims_cm = {"w": round((best.box[2] - best.box[0]) / s.px_per_cm, 0),
                       "h": round((best.box[3] - best.box[1]) / s.px_per_cm, 0), "d": None,
                       "method": f"frame scale ({s.method}); approximate, object may not be in the spine plane"}
        quote = None
        if not appraisal and loc:
            query = f"{brand} {best.description}".strip() if brand else best.description
            async with sem:
                quote = await sweep.pricer.price_item(query, loc)
        return {"group": group, "keys": keys, "best": best, "frame": frame, "category": category, "brand": brand,
                "appraisal": appraisal, "answer": answer, "dims": dims_cm, "quote": quote,
                "excluded": any(c["correction"] in ("exclude_shelf",) for r in group for c in root_corrections.get(r, []))}

    with sweep.metrics.stage("finalize.price_items"):
        item_rows = await asyncio.gather(*(item_row(g) for g in groups))

    room = await measure_room(sweep, images, scales, dims)

    with sweep.metrics.stage("finalize.assemble"):
        packet = assemble(sweep, book_rows, item_rows, room, scales, threshold)
        crops_dir = sweep.dir / "crops"
        crops_dir.mkdir(exist_ok=True)
        for row in list(book_rows) + list(item_rows):
            if row.get("line_id"):
                pad = (0.1, 0.02) if row["line_id"].startswith("B") else (0.03, 0.03)
                data = _crop(images.get(row["best"].frame), row["best"].box, pad[0], pad[1], 0)
                (crops_dir / f"{row['line_id']}.jpg").write_bytes(data)
    try:
        packet["second_country"] = await second_country_prices(sweep, book_rows)
    except Exception as exc:
        log.warning("second-country pricing failed: %s", exc)
        packet["second_country"] = None
    sweep.metrics.packet_ready_at = time.monotonic()
    packet["metrics"] = sweep.metrics.report()
    (sweep.dir / "claim_packet.json").write_text(json.dumps(packet, indent=2, default=str))
    write_report(packet, sweep.dir / "report.html")
    sweep.packet = packet
    return packet
