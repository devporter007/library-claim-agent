"""Build claim_packet.json from the stage outputs. Totals are summed here, in code.

Unknown values are null, never a placeholder: an empty field is correct when the
system does not know. Every line carries a frame_ref (saved JPEG + timestamp)
and every price a source, URL and retrieval date.
"""

from __future__ import annotations

from typing import Any

from ..config import settings
from ..identify.matcher import REVIEW_BELOW

M2_TO_FT2 = 10.7639


def _r(x, n=2):
    return round(x, n) if x is not None else None


def frame_ref(frame) -> str:
    return f"{frame.file}#t={frame.t:.2f}"


def price_block(q, *, kind: str) -> dict | None:
    if q is None or q.amount is None:
        empty = {"amount": None, "source": "", "url": "", "retrieved_at": "", "converted": False,
                 "note": (q.note if q else "not priced")}
        if kind != "replacement":
            empty["condition_assumed"] = ""
        return empty
    block = {"amount": q.amount, "currency": q.currency, "source": q.source, "url": q.url,
             "retrieved_at": q.retrieved_at, "n_listings": q.n_listings,
             "range_p25_p75": [q.low, q.high], "listing_urls": q.listing_urls}
    if kind == "replacement":
        block["converted"] = q.converted
    else:
        block["condition_assumed"] = q.condition_assumed
        block["converted"] = q.converted
    if q.fx:
        block["fx"] = q.fx
    return block


def _shelf_run_m(lines: list[dict], rows: list[dict]) -> tuple[float, str]:
    upright = sum(l["spine_thickness_cm"] or 0 for l in lines if l["orientation"] in ("upright", "leaning"))
    # Flat books: a stack occupies its longest spine length once.
    stacks: dict[tuple, list[tuple[float, float, float]]] = {}
    for l, r in zip(lines, rows):
        if l["orientation"] != "flat" or not l["spine_height_cm"]:
            continue
        b = r["best"].box
        stacks.setdefault((r["frame"].idx,), []).append((b[0], b[2], l["spine_height_cm"]))
    flat = 0.0
    for members in stacks.values():
        members.sort()
        groups: list[list] = []
        for x0, x1, length in members:
            if groups and min(x1, groups[-1][1]) - max(x0, groups[-1][0]) > 0.5 * (x1 - x0):
                g = groups[-1]
                g[1], g[2] = max(g[1], x1), max(g[2], length)
            else:
                groups.append([x0, x1, length])
        flat += sum(g[2] for g in groups)
    measured = sum(1 for l in lines if l["spine_thickness_cm"])
    note = (f"sum of measured spine thickness for upright/leaning books plus the longest spine of each flat stack; "
            f"{len(lines) - measured} book(s) without dimensions are not included")
    return round((upright + flat) / 100, 2), note


def assemble(sweep, book_rows: list[dict], item_rows: list[dict], room, scales: dict, threshold) -> dict[str, Any]:
    loc = sweep.locale
    review: list[dict] = []

    def queue(ref, reason):
        review.append({"ref_id": ref, "reason": reason})

    # ---- books
    for r in book_rows:
        b = r["best"].box
        r["_sort"] = (r["unit"], r["row"] if r["row"] is not None else 99, r["first_seen"], b[0])
    claimed = sorted((r for r in book_rows if not r["excluded"]), key=lambda r: r["_sort"])
    excluded = sorted((r for r in book_rows if r["excluded"]), key=lambda r: r["_sort"])
    books, excluded_books = [], []
    position: dict[tuple, int] = {}
    for n, r in enumerate(claimed + excluded, start=1):
        ident, best, frame, dims = r["ident"], r["best"], r["frame"], r["dims"]
        line_id = f"B{n:03d}"
        r["line_id"] = line_id
        shelf = f"{r['unit']} / row {r['row']}" if r["row"] is not None else r["unit"]
        position[shelf] = position.get(shelf, 0) + 1
        if r["appraisal"]:
            status = "needs_appraisal"
        elif ident:
            status = "identified"
        else:
            status = "unidentified"
        dim_ok = dims and not dims.get("implausible")
        line = {
            "id": line_id, "shelf": shelf, "position": position[shelf], "frame_ref": frame_ref(frame),
            "status": status,
            "title": ident.title if ident else "", "author": ident.author if ident else "",
            "edition": ident.edition if ident else "", "isbn": ident.isbn if ident else "",
            "spine_height_cm": dims["height_cm"] if dim_ok else None,
            "spine_thickness_cm": dims["thickness_cm"] if dim_ok else None,
            "id_confidence": ident.confidence if ident else 0.0,
            "replacement_cost": price_block(r["new"], kind="replacement"),
            "used_value": price_block(r["used"], kind="used"),
            # Additional fields
            "orientation": (dims or {}).get("orientation") or best.orientation,
            "spine_text_read": {"title": best.title, "author": best.author, "publisher": best.publisher,
                                "other": best.other, "legibility": best.legibility, "second_read": best.reread},
            "catalog": {"source": ident.catalog_source, "url": ident.catalog_url, "first_published": ident.published_year,
                        "edition_resolved": ident.edition_resolved} if ident else None,
            "possible_match_for_reviewer": "" if ident else "",
            "dimension_method": (dims or {}).get("method"), "dimension_confidence": (dims or {}).get("confidence"),
            "scale": r["scale"].as_dict() if r["scale"] else None,
            "frame_box_px": [round(v) for v in best.box],
            "observations": [frame_ref(sweep.frames[sweep.obs[k].frame]) for k in r["keys"]],
            "appraisal_reasons": r["appraisal"], "policyholder_notes": r["notes"],
            "crop": f"crops/{line_id}.jpg",
        }
        if not ident:
            texts = [sweep.idents.get(sweep.obs[k].text_key()) for k in r["keys"]]
            pm = next((t.possible_match for t in texts if t and t.possible_match), "")
            line["possible_match_for_reviewer"] = pm
        if r["excluded"]:
            line["excluded_reason"] = "policyholder said these are not theirs"
            excluded_books.append(line)
            queue(line_id, "excluded by voice correction ('not mine'); confirm the shelf mapping")
            continue
        books.append(line)
        # review queue
        if status == "unidentified":
            why = "spine not readable" if best.legibility == "illegible" else "spine text did not match a catalogue record confidently"
            if r["conflicts"]:
                why = r["conflicts"][0]
            if line["possible_match_for_reviewer"]:
                why += f" (closest record: {line['possible_match_for_reviewer']})"
            queue(line_id, f"unidentified: {why}")
        elif ident and ident.confidence < REVIEW_BELOW:
            queue(line_id, f"title match confidence {ident.confidence:.2f}; check against the crop")
        if status == "needs_appraisal":
            queue(line_id, "needs human appraisal, not auto-priced: " + "; ".join(r["appraisal"]))
        if not dims:
            queue(line_id, "no metric scale in any frame where this spine was fully visible; dimensions left blank")
        elif dims.get("implausible"):
            queue(line_id, f"measured {dims['height_cm']} x {dims['thickness_cm']} cm is implausible; dimensions withheld")
        elif dims["method"] == "format":
            queue(line_id, "dimensions use the standard-format scale (no marker or catalogue anchor in frame), roughly +/-15-20%")
        elif dims["orientation"] == "leaning":
            queue(line_id, "leaning book: axis-aligned box, dimensions approximate")
        if status == "identified":
            for label, q in (("replacement", r["new"]), ("used", r["used"])):
                if q is None or q.amount is None:
                    queue(line_id, f"no {label} price found in any configured source; excluded from the {label} total")
                elif q.converted:
                    queue(line_id, f"{label} price converted from another market ({q.note})")
                elif q.n_listings < settings.min_listings_for_price:
                    queue(line_id, f"{label} price rests on {q.n_listings} listing")

    # ---- items
    items = []
    for n, r in enumerate(item_rows, start=1):
        line_id = f"I{n:03d}"
        r["line_id"] = line_id
        best, frame, q = r["best"], r["frame"], r["quote"]
        if r["appraisal"]:
            status, price = "needs_appraisal", None
        elif q and q.amount is not None:
            tight = q.low and q.high and q.high <= 1.6 * q.low
            status = "priced" if r["brand"] and q.n_listings >= 3 and tight else "range"
            low, high = (q.amount, q.amount) if status == "priced" else (q.low, q.high)
            price = {"low": low, "high": high, "median": q.amount, "currency": q.currency, "source": q.source,
                     "url": q.url, "retrieved_at": q.retrieved_at, "converted": q.converted,
                     "n_listings": q.n_listings, "listing_urls": q.listing_urls}
            if q.fx:
                price["fx"] = q.fx
        else:
            status, price = "unpriced", None
        if price is None:
            price = {"low": None, "high": None, "source": "", "url": "", "retrieved_at": "",
                     "note": "held for appraisal" if status == "needs_appraisal" else "no matching listing found"}
        conf = 0.6 + (0.15 if len({sweep.obs[k].frame for k in r["keys"]}) > 1 else 0) + (0.1 if r["brand"] else 0)
        line = {
            "id": line_id, "category": r["category"], "description": best.description, "brand_model": r["brand"],
            "frame_ref": frame_ref(frame), "dimensions_cm": r["dims"] or {"w": None, "h": None, "d": None},
            "status": status,
            "replacement_cost": price, "confidence": round(conf, 2),
            "material": best.material, "observations": [frame_ref(sweep.frames[sweep.obs[k].frame]) for k in r["keys"]],
            "frame_box_px": [round(v) for v in best.box], "policyholder_answer": r["answer"],
            "crop": f"crops/{line_id}.jpg",
        }
        items.append(line)
        if status == "needs_appraisal":
            queue(line_id, f"needs appraisal: {r['appraisal']}")
        elif status == "unpriced":
            queue(line_id, "no matching listing found; excluded from item totals")
        elif status == "range":
            queue(line_id, "brand/model not legible or listings spread widely; priced as a sourced range")
        if q and q.converted:
            queue(line_id, f"price converted from another market ({q.note})")
        if r["dims"] is None:
            queue(line_id, "no metric scale for this object; dimensions left blank")

    # ---- room
    room_block = {
        "length_m": room.length_m, "width_m": room.width_m, "height_m": room.height_m,
        "floor_area_m2": room.floor_area_m2, "floor_area_ft2": _r(room.floor_area_m2 * M2_TO_FT2, 1) if room.floor_area_m2 else None,
        "wall_area_m2": room.wall_area_m2, "wall_area_ft2": _r(room.wall_area_m2 * M2_TO_FT2, 1) if room.wall_area_m2 else None,
        "wall_area_net_of_openings_m2": room.wall_area_net_m2,
        "shelved_wall_area_m2": room.shelved_wall_area_m2,
        "shelved_wall_area_ft2": _r(room.shelved_wall_area_m2 * M2_TO_FT2, 1) if room.shelved_wall_area_m2 else None,
        "scale_method": room.method, "confidence": room.confidence, "shape": room.shape, "notes": room.notes,
        "walls": [{"label": w.label, "frame_ref": w.frame_ref, "width_m": _r(w.width_cm / 100) if w.width_cm else None,
                   "height_m": _r(w.height_cm / 100) if w.height_cm else None, "aspect": w.aspect,
                   "anchors": w.anchors_used, "focal_length_source": w.focal_source, "confidence": w.confidence,
                   "corners_extrapolated": w.corners_estimated, "notes": w.notes} for w in room.walls],
        "wall_area_definition": "gross: perimeter x ceiling height, openings included; net figure subtracts doors and windows",
    }
    if room.floor_area_m2 is None:
        queue("room", "room could not be measured: " + "; ".join(room.notes or ["no wall captured"]))
    elif room.confidence < 0.6 or room.notes:
        queue("room", f"room measurement confidence {room.confidence:.2f}: " + "; ".join(room.notes))

    # ---- totals (code, from lines)
    def amt(block, key="amount"):
        return block[key] if block and block.get(key) is not None else None

    book_new = [amt(l["replacement_cost"]) for l in books]
    book_used = [amt(l["used_value"]) for l in books]
    item_low = [amt(l["replacement_cost"], "low") for l in items]
    item_high = [amt(l["replacement_cost"], "high") for l in items]
    shelf_run, shelf_note = _shelf_run_m(books, [r for r in claimed])
    excl_books = [l["id"] for l, a, b in zip(books, book_new, book_used) if a is None and b is None]
    excl_items = [l["id"] for l, a in zip(items, item_low) if a is None]
    totals = {
        "book_count": len(books),
        "books_identified": sum(1 for l in books if l["title"]),
        "books_unidentified": sum(1 for l in books if not l["title"]),
        "shelf_run_m": shelf_run,
        "books_replacement_cost": round(sum(a for a in book_new if a is not None), 2),
        "books_used_value": round(sum(a for a in book_used if a is not None), 2),
        "items_replacement_cost_low": round(sum(a for a in item_low if a is not None), 2),
        "items_replacement_cost_high": round(sum(a for a in item_high if a is not None), 2),
        "excluded_from_totals": len(excl_books) + len(excl_items),
        # Additional fields
        "currency": loc.currency if loc else None,
        "books_needs_appraisal": sum(1 for l in books if l["status"] == "needs_appraisal"),
        "books_with_replacement_price": sum(1 for a in book_new if a is not None),
        "books_with_used_price": sum(1 for a in book_used if a is not None),
        "items_count": len(items),
        "items_needs_appraisal": sum(1 for l in items if l["status"] == "needs_appraisal"),
        "excluded_line_ids": excl_books + excl_items,
        "books_excluded_by_policyholder": len(excluded_books),
        "shelf_run_note": shelf_note,
        "appraisal_threshold_local": _r(threshold),
    }
    failed = [f.file for f in sweep.frames.values() if f.status == "failed"]
    if failed:
        queue("sweep", f"{len(failed)} keyframe(s) could not be analysed (model error); anything seen only there is missing")
    if not sweep.locale_confirmed:
        queue("sweep", "country/currency was not confirmed by the policyholder during the sweep")

    frames = sweep.frames.values()
    scale_methods = sorted({s.method for s in scales.values()})
    return {
        "sweep": {
            "id": sweep.id, "captured_at": sweep.started_at.isoformat(), "device": sweep.device,
            "duration_s": round(sweep.duration_s, 1), "country": loc.country if loc else "",
            "currency": loc.currency if loc else "",
            "frames_received": len(sweep.frames), "frames_analyzed": sum(1 for f in frames if f.status == "analyzed"),
            "frames_rejected_quality": sum(1 for f in frames if f.status == "rejected"),
            "frames_redundant": sum(1 for f in frames if f.status == "redundant"),
            "frames_failed_analysis": sum(1 for f in frames if f.status == "failed"),
            "video": "sweep.webm" if (sweep.dir / "sweep.webm").exists() else None,
            "book_scale_methods_used": scale_methods,
            "frames_with_book_scale": len(scales),
        },
        "room": room_block,
        "books": books,
        "items": items,
        "totals": totals,
        "review_queue": review,
        "excluded_books": excluded_books,
        "corrections": [e for e in sweep.events if e["kind"] in ("correction", "answer")],
    }
