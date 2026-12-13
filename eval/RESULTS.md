# Results sheet

**No real sweep was scored.** No home library was available, so there is no ground truth and no measured pass bar.
`eval/score.py` writes this sheet automatically (as `results.md` / `results.json`) once a real sweep and ground
truth exist.

## Pass bars

| Bar | Target | Real sweep | Synthetic test shelf (not a substitute) |
|---|---|---|---|
| Book count | within 5% | not measured | 6 / 6 |
| Titles correct | ≥ 70% | not measured | 6 / 6 |
| Titles confidently wrong | ≤ 3% | not measured | 0 / 6 |
| Dimensions (20 books) | within 15% | not measured | not measured (no marker or true sizes; format scale only) |
| Prices (15 books) | within 25% | not measured | not measured against an independent price check |
| Items found | ≥ 80% | not measured | no items on the test shelf |
| Floor area | within 10% | not measured | no room in the test image |
| Wall area | within 15% | not measured | no room in the test image |
| Packet after sweep end | < 5 min | not measured | 14.6 s |

## Second-country check (synthetic shelf, live prices, 13 Dec 2026)

| Book | GB new / used (GBP) | US new / used (USD) |
|---|---|---|
| The Remains of the Day | 13.35 / 6.16 | 17.64 / 11.99 |
| Dune | 19.59 / 6.90 | 27.42 / 24.99 |
| Middlemarch | 10.99 / 6.34 | 27.37 / 13.05 |
| The Great Gatsby | 9.49 / 3.70 | 16.76 / 4.46 |
| Beloved | 9.99 / 8.56 | 14.11 / 8.14 |
| Atonement | 11.37 / 3.67 | 28.00 / 4.30 |
| **Total** | **74.78 / 35.33** | **131.30 / 66.93** |

Sources and listing links for every figure: `samples/test-shelf-replay/claim_packet.json`. The brief asks for 10
books; the test shelf has 6.

## How to produce the real sheet

1. Fill `eval/ground_truth/` from `eval/ground_truth_template/` (see [GROUND_TRUTH](../docs/GROUND_TRUTH.md)).
2. Sweep the room with the app.
3. `python eval/score.py --packet sweeps/<id>/claim_packet.json --gt eval/ground_truth`
