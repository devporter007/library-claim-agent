# Requirements map

Every requirement in the brief, where it is built, and how far it was checked.

**Evidence levels**
- **Live**: run against the real service (Gemini on Vertex AI, Google Books, Open Library, SerpAPI, Frankfurter) on
  the synthetic test shelf (`samples/`).
- **Test**: covered by `pytest` (scripted models and APIs; `tests/`).
- **Built**: implemented, but not exercised on a real room. No real sweep was done (see [LIMITATIONS](LIMITATIONS.md)).
- **Not done**: missing.

## 1. Live sweep agent

| Requirement | Where | Evidence |
|---|---|---|
| Real-time voice + camera | `web/app.js` (mic PCM16 16 kHz, 1 fps preview, full-res keyframes), `app/server.py` `/ws/live` bridge | Live: Vertex `gemini-3.8-live` session connects in about 0.2 s; first audio about 1 s after the user's turn |
| Agent confirms country / currency | `app/live.py` `set_locale` tool, `app/locales.py` (20 countries) | Live: "I'm in the UK" → `set_locale(UK)` → "we'll use Pounds" |
| Directs capture: blur, glare | `app/perception/quality.py` (Laplacian, saturated blobs, darkness) → `Sweep.notice` → injected into the live session | Test (thresholds); Built (spoken on a real sweep) |
| Directs capture: occlusion, cut-off, unreadable spines, missed shelves | `app/sweep.py` `_capture_feedback`, `progress_for_agent`; prompt in `app/live.py` | Built |
| Live inventory updates | `Sweep.emit_inventory` → WebSocket → `web/app.js` list | Built (server path run in smoke test) |
| Voice corrections | `record_correction` tool → `Sweep.correction` / `apply_scope` (one book, shelf, artwork by time window) | Test: "not mine" on one book removes it from count and totals; shelf and artwork scopes built, not tested |

## 2. Books from spines

| Requirement | Where | Evidence |
|---|---|---|
| Count, incl. flat / stacked | Vision schema `SpineDet` (orientation), tracker union-find: one track = one book (`app/perception/tracker.py`) | Live: 6/6 on test shelf. Test: 12/12 across two overlapping frames (after fixing a double count, see failure log) |
| Read spine text verbatim, no guessing | `app/perception/vision.py` prompt + schema; re-read pass on crops (`finalize.reread_pass`) | Live: 6/6 spines transcribed exactly |
| Resolve to work / edition | `app/identify/catalog.py` (Google Books + Open Library), `matcher.py` (rapidfuzz; edition only if spine publisher matches) | Live: 6/6 identified; Test: matcher thresholds, contradiction caps |
| Unreadable → logged unidentified, no guessed title | `matcher.resolve` returns `unidentified`; packet line with null title + review entry | Test |
| Height and thickness in cm | `app/measure/scale.py`, `finalize.compute_measurements` | Test: 25.0 / 4.0 cm within 5% / 8% (catalogue scale). Live: standard-format scale only (no marker on synthetic shelf) |
| Explain metric scale | `dimension_method` per line; hierarchy marker > catalogue (leave-one-out) > propagated > format; [ARCHITECTURE](ARCHITECTURE.md#where-metric-scale-comes-from) | Test |
| Shelf run in metres | `assemble._shelf_run_m` | Live: 0.2 m on the test shelf (not checked against truth) |

## 3. Local-currency valuation

| Requirement | Where | Evidence |
|---|---|---|
| Replacement + used value | `app/pricing/engine.py` `price_book` | Live: GB and US, all 6 books |
| Source, URL, date, condition on every price | `price_block` in `app/packet/assemble.py` | Live (see `samples/test-shelf-replay/claim_packet.json`) |
| No LLM prices | Prices only from `providers.py` responses; the model never outputs a number used as a price | By construction |
| Converted prices labelled | `Pricer._quote` fallback market + Frankfurter ECB rate, `converted: true`, rate/date/URL | Test; Live FX rate fetched |
| Missing prices excluded from totals | `assemble` totals over non-null amounts only | Test |
| Rare / signed / high-value flagged, not priced | `app/pricing/appraisal.py`; threshold USD 150 converted to local | Test |
| Same 10 books priced for a second country | `finalize.second_country_prices` → `second_country` section (outside claim totals) | Live: 6 books (all the test shelf has) priced in US; Test |

## 4. Non-book items

| Requirement | Where | Evidence |
|---|---|---|
| Category, material, dimensions, brand | Vision `ItemDet`; dims from frame scale when one exists | Test |
| Priced or sourced range | `price_item`; status `priced` / `range` / `unpriced` | Test |
| Art → needs appraisal unless user says print | `item_needs_appraisal`; voice answer recorded against the artwork | Test |
| Duplicates merged | `Vision.group_items` on crops after tracking | Test (scripted model) |

## 5. Room

| Requirement | Where | Evidence |
|---|---|---|
| L / W / H, floor and wall area in m² and ft² | `app/measure/room.py` `measure_wall`, `combine_walls` | Test: synthetic wall from door + marker |
| Non-rectangular handling | `combine_walls` flags wall counts ≠ 4 or opposite walls disagreeing; `shape` field | Test (flagging only; L-shaped rooms are approximated, see limitations) |
| Shelved wall area | Shelving boxes mapped into the wall rectangle | Test |
| From the same sweep | Wall sections marked by voice (`mark_section wall`) inside one sweep | Built |

## 6. Claim packet

| Requirement | Where | Evidence |
|---|---|---|
| `claim_packet.json` contract fields | `app/packet/assemble.py` | Test (field presence); Live sample |
| HTML / PDF report | `app/packet/report.py` (HTML; print to PDF from the browser) | Live sample `report.html` |
| Review queue | `assemble.queue(...)` rules | Live sample (format-scale, unconfirmed country, no room) |
| Totals computed in code | `assemble` | Test: totals equal sum of lines |
| Every figure traceable to a frame and a source | `frame_ref` (saved JPEG + timestamp), `crops/`, price `url` + `listing_urls` | Test: every `frame_ref` file exists |
| Packet within 5 minutes | `metrics.time_to_packet_s` | Live: 14.6 s on the test shelf (one frame; a real sweep will be longer) |

## Rules

| Rule | How it is met |
|---|---|
| No LLM prices from memory | See section 3 |
| No hardcoded catalogue, prices, room dimensions | Catalogue and prices fetched live; only country-standard door heights and book-format heights are constants, both reported as weak scale sources and sent to review |
| Never ask for barcodes, pulling books, single-item photos | Agent prompt (`app/live.py`) forbids it; the pipeline needs only the sweep |
| Cost per sweep, latency per stage | `app/metrics.py` → `claim_packet.json → metrics`; token prices via `COST_*` (unset = tokens counted, not costed) |
| README: kept / changed / thrown away | [README](../README.md#reference-app-kept-changed-thrown-away) |
| Privacy: no people or personal documents | Agent prompt tells the user to avoid them; nothing is uploaded beyond the configured APIs. No automatic face/document blurring (see limitations) |

## Deliverables

| Deliverable | Status |
|---|---|
| 1. Repo runnable in < 15 min, `.env.example`, no secrets | Done |
| 2. Unedited demo video ≤ 6 min | **Not done**: no books available for a real sweep |
| 3. Packet + frames | Synthetic test shelf only: `samples/` |
| 4. Ground truth + results sheet | Template and scorer ready (`eval/`); **not scored**: [RESULTS](../eval/RESULTS.md) |
| 5. One-page architecture note | [ARCHITECTURE](ARCHITECTURE.md) |
| 6. One-page failure log | [FAILURE_LOG](FAILURE_LOG.md) (failures found in development and live service checks) |
