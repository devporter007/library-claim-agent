"""Score a claim packet against hand-collected ground truth, one row per pass bar.

  python eval/score.py --packet sweeps/<id>/claim_packet.json --gt eval/ground_truth

Ground truth folder (templates in eval/ground_truth_template/):
  books.csv  one row per physical book on the shelves, in shelf order:
             shelf,position,title,author,legible,height_cm,thickness_cm,
             price_replacement,price_used,price_source_url,notes
             legible = yes if a person can read the title from the spine where it stands.
             Fill height/thickness for your 20-book sample and prices for your 15-book sample.
  items.csv  name,category       (every non-book item, categories as in the packet)
  room.json  {"length_m":..,"width_m":..,"height_m":..,"wall_area_m2":..(optional),
              "shelved_wall_area_m2":..(optional),"door_window_area_m2":..(optional)}

All books are scored, not a chosen subset. Output: results.md and results.json next to the packet.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.identify.matcher import norm  # noqa: E402


def main_title(t: str) -> str:
    return norm((t or "").split(":")[0])


def title_match(a: str, b: str) -> bool:
    return bool(a and b) and fuzz.token_sort_ratio(main_title(a), main_title(b)) >= 85


def num(v):
    try:
        return float(v) if str(v).strip() else None
    except ValueError:
        return None


def pct(a, b):
    return abs(a - b) / b if b else None


def match_titles(gt_rows: list[dict], books: list[dict]) -> dict[int, dict]:
    """One-to-one greedy match of GT rows to identified packet lines by title."""
    pairs = []
    for i, g in enumerate(gt_rows):
        for b in books:
            if b.get("title") and g.get("title"):
                s = fuzz.token_sort_ratio(main_title(g["title"]), main_title(b["title"]))
                if s >= 85:
                    pairs.append((s, i, b["id"]))
    pairs.sort(reverse=True)
    used_g, used_b, out = set(), set(), {}
    by_id = {b["id"]: b for b in books}
    for s, i, bid in pairs:
        if i in used_g or bid in used_b:
            continue
        used_g.add(i)
        used_b.add(bid)
        out[i] = by_id[bid]
    return out


def score(packet: dict, gt_dir: Path) -> dict:
    books_gt = list(csv.DictReader((gt_dir / "books.csv").open()))
    items_gt = list(csv.DictReader((gt_dir / "items.csv").open())) if (gt_dir / "items.csv").exists() else []
    room_gt = json.loads((gt_dir / "room.json").read_text()) if (gt_dir / "room.json").exists() else {}
    books = packet["books"]
    rows = []

    # 1. Count
    true_n, got_n = len(books_gt), packet["totals"]["book_count"]
    err = pct(got_n, true_n)
    rows.append(("Book count", f"{got_n} vs {true_n} true ({err:.1%} off)", err is not None and err <= 0.05, "within 5%"))

    # 2. Titles
    legible = [g for g in books_gt if g.get("legible", "").strip().lower() in ("yes", "y", "1", "true") and g.get("title")]
    matched = match_titles(legible, books)
    correct_rate = len(matched) / len(legible) if legible else 0
    identified = [b for b in books if b.get("title")]
    all_titles = [g["title"] for g in books_gt if g.get("title")]
    wrong = [b for b in identified if not any(title_match(b["title"], t) for t in all_titles)]
    wrong_rate = len(wrong) / len(identified) if identified else 0
    rows.append(("Titles correct", f"{len(matched)}/{len(legible)} legible spines ({correct_rate:.1%})", correct_rate >= 0.70, ">= 70%"))
    rows.append(("Titles confidently wrong", f"{len(wrong)}/{len(identified)} identified lines ({wrong_rate:.1%})",
                 wrong_rate <= 0.03, "<= 3%"))

    # 3. Dimensions (sample)
    sample = [g for g in books_gt if num(g.get("height_cm")) and num(g.get("thickness_cm"))]
    sm = match_titles(sample, books)
    dim_detail, dim_pass = [], 0
    for i, g in enumerate(sample):
        b = sm.get(i)
        if not b or not b.get("spine_height_cm"):
            dim_detail.append({"title": g["title"], "result": "not measured / not matched"})
            continue
        eh = pct(b["spine_height_cm"], num(g["height_cm"]))
        et = pct(b["spine_thickness_cm"], num(g["thickness_cm"]))
        ok = eh <= 0.15 and et <= 0.15
        dim_pass += ok
        dim_detail.append({"title": g["title"], "height_err": round(eh, 3), "thickness_err": round(et, 3),
                           "method": b.get("dimension_method"), "pass": ok})
    errs = [d[k] for d in dim_detail for k in ("height_err", "thickness_err") if k in d]
    mape = f", mean abs error {sum(errs) / len(errs):.1%}" if errs else ""
    rows.append(("Spine dimensions", f"{dim_pass}/{len(sample)} within 15% on both{mape}",
                 bool(sample) and dim_pass / len(sample) >= 0.8, "within 15% (scored as >=80% of sample)"))

    # 4. Prices (sample)
    psample = [g for g in books_gt if num(g.get("price_used")) or num(g.get("price_replacement"))]
    pm = match_titles(psample, books)
    price_detail, price_ok, price_n = [], 0, 0
    for i, g in enumerate(psample):
        b = pm.get(i)
        for field, key in (("price_replacement", "replacement_cost"), ("price_used", "used_value")):
            truth = num(g.get(field))
            if truth is None:
                continue
            price_n += 1
            got = (b or {}).get(key, {}) or {}
            amount = got.get("amount")
            e = pct(amount, truth) if amount is not None else None
            ok = e is not None and e <= 0.25
            price_ok += ok
            price_detail.append({"title": g["title"], "field": field, "truth": truth, "got": amount,
                                 "err": round(e, 3) if e is not None else None, "source": got.get("source", "")})
    rows.append(("Book prices", f"{price_ok}/{price_n} within 25%", bool(price_n) and price_ok / price_n >= 0.8,
                 "within 25% (scored as >=80% of sample)"))

    # 5. Items
    from collections import Counter
    gt_c = Counter(i["category"].strip().lower() for i in items_gt)
    got_c = Counter(i["category"].lower() for i in packet["items"])
    found = sum(min(n, got_c.get(c, 0)) for c, n in gt_c.items())
    recall = found / sum(gt_c.values()) if gt_c else 0
    rows.append(("Non-book items", f"{found}/{sum(gt_c.values())} found with correct category ({recall:.1%}); "
                 f"{len(packet['items'])} reported", recall >= 0.8, ">= 80%"))

    # 6. Room
    room = packet["room"]
    if room_gt:
        L, W, H = room_gt["length_m"], room_gt["width_m"], room_gt["height_m"]
        floor_true = room_gt.get("floor_area_m2") or L * W
        wall_true = room_gt.get("wall_area_m2") or 2 * (L + W) * H
        fe = pct(room["floor_area_m2"], floor_true) if room["floor_area_m2"] else None
        we = pct(room["wall_area_m2"], wall_true) if room["wall_area_m2"] else None
        rows.append(("Floor area", f"{room['floor_area_m2']} vs {floor_true:.2f} m² ({fe:.1%} off)" if fe is not None else "not measured",
                     fe is not None and fe <= 0.10, "within 10%"))
        rows.append(("Wall area", f"{room['wall_area_m2']} vs {wall_true:.2f} m² ({we:.1%} off)" if we is not None else "not measured",
                     we is not None and we <= 0.15, "within 15%"))

    # 7. Time
    ttp = (packet.get("metrics") or {}).get("time_to_packet_s")
    rows.append(("Time to packet", f"{ttp} s" if ttp is not None else "unknown", ttp is not None and ttp < 300, "< 300 s"))

    return {
        "rows": [{"measure": m, "result": r, "pass": p, "bar": b} for m, r, p, b in rows],
        "wrong_titles": [{"id": b["id"], "title": b["title"], "confidence": b["id_confidence"],
                          "spine_read": b["spine_text_read"]} for b in wrong],
        "dimension_detail": dim_detail, "price_detail": price_detail,
        "missed_item_categories": {c: n - got_c.get(c, 0) for c, n in gt_c.items() if got_c.get(c, 0) < n},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    a = ap.parse_args()
    packet = json.loads(a.packet.read_text())
    res = score(packet, a.gt)
    lines = ["| Measure | Result | Pass bar | Pass |", "|---|---|---|---|"]
    lines += [f"| {r['measure']} | {r['result']} | {r['bar']} | {'PASS' if r['pass'] else 'FAIL'} |" for r in res["rows"]]
    md = "\n".join(lines)
    out = a.packet.parent
    (out / "results.md").write_text(md + "\n")
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(md)


if __name__ == "__main__":
    main()
