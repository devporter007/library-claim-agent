# Sample output (synthetic test shelf)

**Not a real sweep.** The frame is a drawn shelf of 6 spines (`tools/make_test_shelf.py`), used to check the
pipeline against the real services because no home library was available.

- `test-shelf-live-run/`: run through the server with live Gemini (Vertex AI), Google Books, Open Library and
  SerpAPI. Its `metrics` hold the real timings (time to packet 14.6 s). Built before second-country pricing
  existed, and while the currency-rate URL was broken (see failure log).
- `test-shelf-replay/`: the same frame replayed with `python -m app.replay ... --cached-vision` after both fixes.
  It includes the `second_country` section (US). Timings here are not meaningful because vision came from cache.

Each folder has `claim_packet.json`, `report.html`, `frames/`, `crops/` and the stage logs.
