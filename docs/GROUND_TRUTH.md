# Ground truth: collect it before tuning anything

Copy `eval/ground_truth_template/` to `eval/ground_truth/` and fill it in **before** the first scored run.

1. **books.csv**: one row per physical book in the room, shelf by shelf, left to right. Write the title
   exactly as a person standing there can read it. Set `legible` to `no` and leave the title blank when the spine
   can't be read from where it stands. The row count is the true book count.
2. **20 hand-measured spines**: height and thickness in cm with a ruler. Include thin paperbacks, a hardcover, a
   flat stack and a book on the top shelf. Don't pick only the easy ones.
3. **15 hand-checked prices**: for 15 identified books, open the same source type the system uses (the eBay
   site for your country, new and used, fixed price, postage excluded). Note the median of the first page of
   matching listings and paste the search URL.
4. **items.csv**: every non-book item, with categories from: shelving, furniture, lighting, artwork, rug,
   electronics, appliance, decor, textile, plant, other.
5. **room.json**: tape-measure the length, width and ceiling height. If the room isn't a rectangle, note it and
   give floor area and wall area directly.

Then:

```bash
python eval/score.py --packet sweeps/<id>/claim_packet.json --gt eval/ground_truth
```

This writes `results.md` (one row per pass bar) and `results.json` (per-book errors, wrong titles, missed item
categories) next to the packet. Report every row, including the failures.
