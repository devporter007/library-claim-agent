# Status and limitations

## What was not done

- **No real sweep.** I had no home library available, so the app has never run on real shelves, a real room, or
  a phone camera. Every pass bar in the brief (count ±5%, titles ≥70%, dimensions ±15%, prices ±25%, items ≥80%,
  floor ±10%, wall ±15%) is **unmeasured**.
- **No demo video.**
- **No ground truth.** `eval/score.py` and the templates in `eval/ground_truth_template/` are ready. With a
  real sweep plus a tape-measure ground truth, `python eval/score.py --packet ... --gt ...` produces the results sheet.

## What was checked against real services

On a synthetic shelf (`tools/make_test_shelf.py`: 6 flat coloured spines with printed titles):

- Gemini Flash on Vertex AI: 6/6 spines boxed and transcribed exactly, about 7 s per frame.
- Gemini Live on Vertex AI: session with the app's real tools and prompt. It called `set_locale` and replied in
  speech about 1 s after the user's turn.
- Google Books + Open Library: 6/6 identified.
- SerpAPI (Google Shopping + eBay engine): new and used prices for all 6 books in GB and US, each with source, URL,
  listing links and date.
- Frankfurter ECB rates.
- Time to packet: 14.6 s after sweep end.

The synthetic shelf is much easier than real spines: no glare, curvature, small type, or angle.
Expect real accuracy to be lower; these numbers show the plumbing works, not that the pass bars are met.

## Known limitations of the design

- **Used prices are asking prices**, not sold prices. Neither public eBay route exposes sold listings. Asking
  prices run higher.
- **Without eBay developer keys**, eBay listings come through SerpAPI's eBay engine: same sites and condition
  filters, but each search uses SerpAPI quota (free plan: 250 searches/month, about 2 per book per country).
- **Retail median can be pulled up** by dealer listings (AbeBooks, Biblio) that look like plain new copies.
  Example: *The Remains of the Day* US new = $17.65, where mainstream retailers are $10–20.
- **Book dimensions without the printed marker** fall back to catalogue heights (needs the publisher readable on ≥2
  spines in a frame) or standard format heights (±15–20%, sent to review).
- **Room**: assumes planar walls seen whole from corner to corner. L-shaped or irregular rooms are flagged and
  approximated, not modelled. A door as the only anchor carries about ±5% door-height variation.
- **Double counting** when the homography chain between frames breaks (fast pans, bare shelves). The tracker logs
  every link in `links.jsonl` so gaps can be found.
- **Privacy** depends on the user and the agent's prompt; there is no automatic face or document blurring.
- **Cost** is reported as token counts. Per-token prices are left unset (`COST_*` in `.env`) rather than guessed.
- **Vertex AI live sessions with an API key** need the regional endpoint and the full model path; handled in
  `app/genai_client.py`, but it relies on undocumented SDK behaviour (see failure log).
