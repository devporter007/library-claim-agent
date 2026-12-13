# Architecture

```
 phone browser                         server (FastAPI)                                   outputs (sweeps/<id>/)
 ─────────────                         ────────────────                                   ──────────────────────
 mic 16 kHz PCM ──ws──►  Gemini Live (voice agent) ◄── "CAPTURE QC" / "ARTWORK SEEN" notices
 1 fps 768px JPEG ─ws─►     tools: set_locale, mark_section, record_correction,           events.jsonl
 agent voice ◄──ws──            get_progress, end_sweep
                                      │
 1920px keyframe /0.7s ─POST─►  [1 capture QC]  blur / glare / dark (OpenCV), ArUco markers  frames/*.jpg, frames.jsonl
                                      │   keyframe thinning by homography overlap
                                [2 perception]  Gemini Flash, structured JSON per frame:       vision/<frame>.json
                                      │   spine boxes + verbatim spine text + legibility,
                                      │   shelf rows, non-book objects (no titles, no sizes)
                                [3 tracking]    SIFT + RANSAC homography between frame pairs,   links.jsonl
                                      │   project boxes, IoU link, union-find → 1 track = 1 book
                                [4 identify]    Google Books + Open Library search on the       identify.jsonl
                                      │   transcribed text; fuzzy match in code; edition only if
                                      │   the spine shows a publisher a catalogue volume carries
 ── sweep ends ──────────────────────►│
                                [5 re-read]     full-res crops of unread spines → Gemini again
                                [6 measure]     per-frame px/cm (marker > catalogue > propagated > format),
                                      │   leave-one-out for anchor books, edge snapping on spine sides
                                [7 price]       eBay Browse (per marketplace) / SerpAPI Shopping (per country),
                                      │   listing filter in code, median, FX (ECB) when converted
                                [8 room]        per wall: Gemini locates corners/doors/shelving;
                                      │   code: Zhang-He rectangle aspect + in-plane anchors
                                [9 packet]      lines, review queue, totals summed in code          claim_packet.json
                                                                                                    report.html, crops/
```

## Which model does what

| Stage | Model / library | What it is allowed to produce |
|---|---|---|
| Live conversation | `gemini-3.8-live` (native audio; AI Studio or Vertex AI, `app/genai_client.py`) | Speech, tool calls. Reads back only numbers returned by `end_sweep`. |
| Spine / item detection | `gemini-3.8-flash`, structured output, temperature 0 | Boxes, verbatim visible text, legibility, coarse format, object category. Never a title it did not read, never a size or price. |
| Spine re-read | same, on full-resolution crops | Verbatim text only. |
| Room keypoints | same | Pixel locations of wall corners, door/window/shelving boxes. |
| Item dedup | same, on crops | Which crops show the same object. |
| Quality, markers, features, homographies | OpenCV (Laplacian, ArUco, SIFT, RANSAC) | Deterministic. |
| Title resolution | rapidfuzz over Google Books / Open Library records | The packet title is always a catalogue title. |
| Prices | eBay Browse API, SerpAPI, Frankfurter (ECB) | Listing prices; median in code. |

## Where metric scale comes from

Books (`app/measure/scale.py`), per frame, best available:

1. **Printed ArUco marker** (`tools/make_marker.py`, side length in `MARKER_SIZE_CM`) standing on a shelf edge flush with the spines. px/cm = marker side in pixels / printed size. Rejected when foreshortened (side ratio > 1.25).
2. **Catalogue heights**: ≥2 books in the frame whose *edition* was resolved (publisher visible on the spine) and whose catalogue record has a physical height (Google Books `dimensions`, Open Library `physical_dimensions`). Median of px/cm after MAD outlier rejection; frame rejected if anchors disagree by >25%. An anchor book is measured with the scale from the *other* anchors (leave-one-out), so its own catalogue height is never copied into the packet.
3. **Propagated**: ≥3 books already measured in a marker/catalogue frame and seen again here (same track).
4. **Standard formats**: ≥3 upright books with a recognised format (mass-market 17.8 cm, trade 20.5 cm, hardcover 24 cm). Low confidence; every such line goes to the review queue.

No source → no dimensions (null) and a review-queue entry. Spine thickness uses the box width after snapping each side to the strongest vertical gradient nearby (model boxes are a few pixels loose, which is >10% of a thin spine).

Room (`app/measure/room.py`): during the sweep the agent marks each wall (`mark_section wall`) and asks for a corner-to-corner, floor-to-ceiling view. For each wall the model only locates the four wall corners and boxes doors, windows and shelving. The wall is a planar rectangle seen in perspective; its true width/height ratio comes from the quadrilateral (Zhang & He 2007), which also recovers the focal length on oblique views (else `CAMERA_HFOV_DEG`). A homography maps the wall to a rectangle whose unit is the wall height, and anything of known size in that plane fixes the unit: the marker (exact), a door leaf (country standard height, weak), or spines already measured on that wall (corrected for shelf depth). Four walls → rectangle, opposite walls cross-checked; other counts are flagged. Shelved wall area = shelving boxes mapped into the same rectangle.

## Where prices come from

- **Replacement cost (books)**: new-condition fixed-price listings, SerpAPI Google Shopping first when configured (retailers in that country), else eBay Browse API `conditionIds:{1000}` on the country's marketplace; ISBN (`gtin`) when the edition is resolved, else title + author surname.
- **Used value (books)**: eBay used conditions (Used/Very Good/Good/Acceptable); condition assumed "used, good", asking price, postage excluded. Without eBay developer keys the same eBay sites are searched through SerpAPI's eBay engine.
- **Listing filter (code)**: excludes lots, sets, signed/1st, audio, ebooks; the listing must lead with the title once author and format words are removed (so *Children of Dune* or *Dune Messiah* never price *Dune*). Median of matching listings, interquartile range kept.
- **No local match**: the same search on `FALLBACK_COUNTRY`, converted at the ECB rate (Frankfurter), `converted: true`, rate and date cited.
- **Nothing**: amount null, excluded from totals, review queue.
- **Second country**: the first 10 identified, priced books, same queries and filters, in `SECOND_COUNTRY`; a separate `second_country` section, not in the claim totals.
- **Never auto-priced**: signed / first-edition / limited text on the spine, antiquarian visual cues, a resolved edition older than `ANTIQUARIAN_BEFORE_YEAR`, anything the policyholder calls first edition/signed/rare, any listing median above `APPRAISAL_THRESHOLD_USD` (converted to local currency), and all art unless the policyholder says it is a print.
- **Items**: brand/model text when legible, else the visual description; new-condition listings; status `priced` only with legible brand, ≥3 listings and a tight spread, otherwise a sourced `range` (25th–75th percentile).
