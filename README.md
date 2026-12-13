# Library contents claim agent

A live voice-and-camera agent that inventories a home library in one walk-through and produces a contents claim
packet: every book identified from its spine and priced in the policyholder's currency, every other item
identified and priced, and the room's floor and wall area. All of it traces back to saved frames and dated price sources.

Docs: [architecture](docs/ARCHITECTURE.md) · [requirements map](docs/REQUIREMENTS_MAP.md) ·
[status and limitations](docs/LIMITATIONS.md) · [failure log](docs/FAILURE_LOG.md) · [results](eval/RESULTS.md) ·
[ground truth guide](docs/GROUND_TRUTH.md) · [sample output](samples/)

## Status

All six capabilities are built, and 28 tests pass. The pipeline was checked end to end against the live services
(Gemini on Vertex AI, Google Books, Open Library, SerpAPI, ECB rates) on a synthetic test shelf: 6/6 spines read
and identified, priced in GB and US, packet 14.6 s after sweep end.

**Not done: a real sweep.** No home library was available, so there is no demo video, no ground truth, and none
of the brief's pass bars has been measured. See [LIMITATIONS](docs/LIMITATIONS.md).

## Run it (about 10 minutes)

Requires Python 3.11+ and a Gemini API key (AI Studio, or a Google Cloud key for Vertex AI: see `.env.example`). For prices you need a SerpAPI key, free eBay developer keys
(Production), or both. With only SerpAPI, eBay listings are fetched through SerpAPI's eBay engine (same national
eBay sites and condition filters; each search counts against the SerpAPI quota).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add GOOGLE_API_KEY and SERPAPI_API_KEY and/or EBAY_CLIENT_ID + EBAY_CLIENT_SECRET
python tools/make_marker.py   # optional but recommended: print tools/marker.pdf at 100%
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

On the same computer open http://localhost:8000. On a phone the camera and mic need HTTPS. Either:

```bash
# a) quick tunnel (no install of certificates)
cloudflared tunnel --url http://localhost:8000
# b) local certificates
mkcert -install && mkcert 192.168.1.20 && uvicorn app.server:app --host 0.0.0.0 --port 8443 \
  --ssl-keyfile 192.168.1.20-key.pem --ssl-certfile 192.168.1.20.pem
```

Press **Start sweep**. The agent greets you, confirms country and currency, and walks you through each bookcase and
wall. Press **Finish**, or say you are done. The packet appears in `sweeps/<id>/` as `claim_packet.json`,
`report.html`, `frames/` and `crops/`, and can be downloaded as a zip from the page.

Tests (no keys needed; models and APIs are scripted):

```bash
pytest -q
```

Replay a saved sweep through the pipeline (for tuning and for the failure log), then score it:

```bash
python -m app.replay sweeps/<id> --cached-vision     # reuse stored vision output: no model cost
python eval/score.py --packet sweeps/<id>-replay-*/claim_packet.json --gt eval/ground_truth
```

## Capture tips the agent will also give

- Walk each bookcase at arm's length, top row to bottom, slowly. Spines need roughly 25 px of text height to read.
- Stand the printed marker on a shelf edge, flush with the spines, on each bookcase. Without it, scale comes from
  catalogue heights of books whose edition is visible, which is weaker.
- For each wall, step back so both room corners, the ceiling line and the floor line are in frame.

## Reference app: kept, changed, thrown away

Reference: `awesome-llm-apps/voice_ai_agents/insurance_claim_live_agent_team` (Gemini Live + ADK).

- **Kept**: the interaction pattern (voice and camera in, a file that builds itself live, background work that
  doesn't block the conversation); the FastAPI WebSocket bridge to `client.aio.live.connect`; PCM16 16 kHz in and
  24 kHz out; tool results that interrupt only when urgent; transcription on both sides.
- **Changed**: the camera feed. The reference sends one stream to the live model, which describes it. Here the
  live model gets a 1 fps preview for conversation, while full-resolution keyframes go over HTTP to a separate
  pipeline. The pipeline does the counting, reading and measuring, and pushes QC notices back into the
  conversation. The tools are rebuilt around capture (`mark_section`, `record_correction`, `get_progress`,
  `end_sweep`). Context-window compression and session resumption are added because a sweep plus readback runs
  longer than an uncompressed audio and video session allows.
- **Thrown away**: the ADK claim graph, policy directory and mock policies, FNOL intake rules, sketch generation,
  avatar, and the narrative notebook. None of them measure, count or price anything.

## Assumptions (where the brief is ambiguous)

- **"Local market value"**: replacement = new-condition asking prices from retailers (SerpAPI) or eBay new
  listings; used = eBay used asking prices (not sold prices, which the public Browse API does not expose). Postage
  is excluded. The condition is stated on every line.
- **Wall area**: gross (perimeter × ceiling height). A net figure without doors and windows is also reported.
- **"Not mine" books**: listed under `excluded_books`. They are not counted in `book_count` or the totals.
- **Unidentified books**: counted and measured, never priced (no title means no source), so they are excluded from
  totals and listed in the review queue.
- **Status values added**: items may be `unpriced` when no listing matched, in addition to `priced`, `range` and
  `needs_appraisal`. Unknown values are `null`.
- **Thresholds**: anything with a listing median above USD 150 (converted) is held for appraisal, as is any book
  in an edition before 1930. Both are configurable.
- **Second country**: the first 10 identified, priced books are priced again in `SECOND_COUNTRY` (default US;
  `SECOND_COUNTRY_ALT`, default GB, when the policyholder is in the US). Reported in `second_country`, outside the
  claim totals.
- **Pass bars on samples** (dimensions, prices): scored as the share of the sample within tolerance, with 80%
  required. The per-book errors are in `results.json`.

## Tools used

Gemini Live and Gemini Flash (Google GenAI SDK), OpenCV (ArUco, SIFT, homographies), rapidfuzz, Google Books API,
Open Library API, eBay Browse API, SerpAPI (Google Shopping and eBay engines), Frankfurter (ECB rates), FastAPI. Written with help from Claude
(Anthropic) as an AI coding tool.

## Layout

```
app/server.py          HTTP + Live WebSocket bridge          app/live.py        agent prompt, tools, Live config
app/sweep.py           ingest, live inventory, corrections   app/finalize.py    post-sweep stages
app/perception/        quality.py, vision.py, tracker.py     app/identify/      catalog.py, matcher.py
app/measure/           scale.py (books), room.py (walls)     app/pricing/       providers.py, engine.py, appraisal.py
app/packet/            assemble.py (totals), report.py       app/replay.py      offline re-run
app/genai_client.py    AI Studio / Vertex AI clients         eval/score.py      pass-bar scorer
tools/make_marker.py   printable ArUco marker                tools/make_test_shelf.py  synthetic shelf
samples/               synthetic test-shelf outputs
```
