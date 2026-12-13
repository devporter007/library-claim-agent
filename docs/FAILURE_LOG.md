# Failure log

No real sweep was run (see [LIMITATIONS](LIMITATIONS.md)), so these are the failures found while building and while
checking against live services. Each one has a number, a cause, and the measured effect of the fix.

## Three worst errors

| # | Error (with numbers) | Root cause | Fix and measured effect |
|---|---|---|---|
| 1 | **Price 9× too high**: *The Remains of the Day* US new priced at **$139.50**; mainstream retailers were $10–20. | The listing filter required the author's surname in the listing title. Retailer listings ("The Remains of The Day", Target $14.48) were dropped, while a study guide ($2), a collector copy ($217) and a dealer listing ($343) that named the author passed. Median of 4 bad listings. | No-author listings now match only when nothing but the title remains; translations, study guides, collector and bulk words rejected unless in the real title. Same search: **$17.65** from 10 listings. New test cases in `tests/test_identify_pricing.py`. |
| 2 | **Currency conversion silently off.** Every conversion and the USD 150 appraisal threshold returned nothing. | The ECB rate service (Frankfurter) moved from `api.frankfurter.app` to `api.frankfurter.dev/v1`; the old URL answers 301 and the client did not follow redirects. Errors were logged as warnings, so the packet still built, just without conversions or the high-value check. | New URL plus `follow_redirects`. USD→GBP 0.7718 (ECB, 11 Dec 2026) returned. Lesson: a failed rate should put a review-queue entry in the packet, not only a log line (not yet done). |
| 3 | **Double count: 14 books instead of 12** in the two-frame pipeline test. | Consecutive frames shared 36 SIFT inliers; the minimum was 40, so no homography → every overlapping book became a new track. | Minimum lowered to 25 with an inlier-ratio check (≥ 0.25) and a plausibility test on the homography. 12 / 12. On real sweeps, fast pans will still break the chain; `links.jsonl` shows the gaps. |

## Other failures

- **Thickness +10%** (4.4 cm vs 4.0 cm true): spine-edge snapping searched too wide and locked onto the
  neighbouring spine. Window narrowed to `min(15% of box width, 10 px)` and edges weighted by distance → 4.0 cm.
- **Outlier kept**: a £250 listing among £8–11 survived trimming because quartiles were computed "exclusive" on
  6 values. Switched to inclusive quartiles → trimmed; median £9.50.
- **Gemini key refused (403)**: the key was a Google Cloud key for the Gemini platform API (Vertex AI), not AI
  Studio. Added Vertex mode (`GOOGLE_GENAI_USE_VERTEXAI`).
- **Live voice failed on Vertex** (WebSocket close 1007 "invalid resource", then 1008 "model not found") for every
  model name tried. With an API key the SDK opens live sessions on the global host, which rejects them; ordinary
  calls work there. Fixed by using the regional host (`asia-south1-aiplatform…`) plus the full
  `projects/…/locations/…/publishers/google/models/gemini-3.8-live` path. Verified in us-central1, asia-south1, us.
- **No used prices without eBay keys** (eBay developer approval pending): added eBay results through SerpAPI's
  eBay engine. Its category filter returned 6 results vs 60 without it, so it searches without the category and
  relies on the listing filter.

## Cost per sweep and latency per stage

Synthetic test shelf, one frame, live services (`samples/test-shelf-live-run/claim_packet.json → metrics`):

| Stage | Calls | Total s | p50 s |
|---|---|---|---|
| quality (OpenCV) | 1 | 0.03 | 0.03 |
| features (SIFT) | 1 | 0.05 | 0.05 |
| vision.frame (Gemini Flash) | 1 | 7.08 | 7.08 |
| identify.catalog_search | 6 | 8.50 | 1.54 |
| pricing.book (2 searches each) | 6 | 16.85 | 3.36 |
| finalize total (time to packet) | | 14.6 | |

Usage: Gemini Flash 2,626 tokens in / 850 out; Google Books 6, Open Library 6, SerpAPI 12, Frankfurter 1.
Cost in USD is not stated: token prices are not set in `COST_*`, and I did not want to guess them. SerpAPI free
plan: 12 of 250 monthly searches. A real sweep makes one vision call about every 0.7 s of new view, so vision
cost and latency scale with sweep length.
