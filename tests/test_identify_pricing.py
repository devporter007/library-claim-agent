import asyncio

import pytest

from app.identify.catalog import Candidate, parse_length_cm, parse_ol_dimensions
from app.identify.matcher import SpineText, resolve
from app.locales import LOCALES, resolve as resolve_locale
from app.metrics import Metrics
from app.pricing import appraisal
from app.pricing.engine import Pricer, book_listing_matches, summarize
from app.pricing.providers import FxRate, Listing, SearchResult


def cand(title, authors, **kw):
    return Candidate(source=kw.pop("source", "google_books"), source_id=kw.pop("sid", "x"), url="u", title=title,
                     authors=authors, **kw)


def test_exact_spine_identifies():
    c = [cand("The Remains of the Day", ["Kazuo Ishiguro"])]
    r = resolve(SpineText("THE REMAINS OF THE DAY", "ISHIGURO"), c)
    assert r.status == "identified" and r.confidence >= 0.9 and r.isbn == ""


def test_fragment_does_not_identify():
    c = [cand("The Great Gatsby", ["F. Scott Fitzgerald"])]
    assert resolve(SpineText("The"), c).status == "unidentified"
    assert resolve(SpineText("GREAT", "", legibility="partial"), c).status == "unidentified"


def test_author_contradiction_blocks_identification():
    c = [cand("Collected Poems", ["Philip Larkin"])]
    r = resolve(SpineText("Collected Poems", "Sylvia Plath"), c)
    assert r.status == "unidentified" and "Larkin" in r.possible_match


def test_illegible_never_identifies():
    c = [cand("Dune", ["Frank Herbert"])]
    assert resolve(SpineText("", "", legibility="illegible"), c).status == "unidentified"


def test_edition_only_when_publisher_visible():
    c = [cand("Dune", ["Frank Herbert"], publisher="Hodder", isbn13="9780340960196", height_cm=19.8, published_year=2006),
         cand("Dune", ["Frank Herbert"], publisher="Ace", isbn13="9780441013593", height_cm=17.5, sid="y")]
    work = resolve(SpineText("DUNE", "FRANK HERBERT"), c)
    assert work.status == "identified" and not work.edition_resolved and work.isbn == ""
    ed = resolve(SpineText("DUNE", "FRANK HERBERT", "Hodder"), c)
    assert ed.edition_resolved and ed.isbn == "9780340960196" and ed.catalog_height_cm == 19.8


def test_dimension_parsers():
    assert parse_length_cm("24.00 cm") == 24.0
    assert parse_length_cm("2.50 cm") == 2.5
    assert parse_ol_dimensions("9.2 x 6.1 x 1 inches")[0] == pytest.approx(23.37, abs=0.01)
    assert parse_ol_dimensions("24 x 16 x 3 centimeters") == (24.0, 3.0)
    assert parse_ol_dimensions("weird") == (None, None)


def test_listing_filter():
    assert book_listing_matches("Dune by Frank Herbert (Paperback, 2006)", "Dune", "Frank Herbert")
    assert not book_listing_matches("Dune Frank Herbert 6 book lot", "Dune", "Frank Herbert")
    assert not book_listing_matches("Dune Messiah Herbert signed 1st", "Dune", "Frank Herbert")
    assert not book_listing_matches("Children of Dune by Brian Herbert", "Dune", "Frank Herbert")
    assert not book_listing_matches("Dune Messiah by Frank Herbert", "Dune", "Frank Herbert")
    assert book_listing_matches("Dune by Frank Herbert Paperback Science Fiction Hodder", "Dune", "Frank Herbert")
    assert book_listing_matches("Frank Herbert - Dune (Hardback, 2015)", "Dune", "Frank Herbert")
    assert book_listing_matches("The Remains of the Day by Kazuo Ishiguro", "The Remains of the Day", "Kazuo Ishiguro")
    assert book_listing_matches("The Remains of The Day", "The Remains of the Day", "Kazuo Ishiguro")
    assert not book_listing_matches("The Remains of the Day : Broadside", "The Remains of the Day", "Kazuo Ishiguro")
    assert not book_listing_matches("Kazuo Ishiguro The Remains Of The Day Japanese Paperback Novel Used",
                                    "The Remains of the Day", "Kazuo Ishiguro")
    assert not book_listing_matches("'The Remains of the Day' by Kazuo Ishiguro Introduction + Analysis",
                                    "The Remains of the Day", "Kazuo Ishiguro")
    assert book_listing_matches("The French Lieutenant's Woman by John Fowles", "The French Lieutenant's Woman", "John Fowles")


def test_summarize_trims_outliers():
    ls = [Listing("t", p, "GBP", "", "", "ebay") for p in [8, 9, 9.5, 10, 11, 250]]
    med, p25, p75 = summarize(ls)
    assert med == pytest.approx(9.5)
    assert p75 < 50


def test_locale_resolution():
    assert resolve_locale("uk").currency == "GBP"
    assert resolve_locale("United States").country == "US"
    assert resolve_locale("India").ebay is None
    assert resolve_locale("Narnia") is None


def test_appraisal_rules():
    assert appraisal.book_appraisal_reasons(other_text="SIGNED", antiquarian_cues=False, edition_year=None, corrections=[])
    assert appraisal.book_appraisal_reasons(other_text="", antiquarian_cues=False, edition_year=1890, corrections=[])
    assert not appraisal.book_appraisal_reasons(other_text="Vintage Classics", antiquarian_cues=False, edition_year=2010, corrections=[])
    assert appraisal.item_needs_appraisal("artwork", True, "") is not None
    assert appraisal.item_needs_appraisal("artwork", True, "print: it's a poster") is None
    assert appraisal.item_needs_appraisal("artwork", True, "original: oil painting") is not None
    assert appraisal.item_needs_appraisal("lighting", False, "") is None
    assert appraisal.over_threshold([10, 300], 200) and not appraisal.over_threshold([None, 10], 200)


class FakePricer(Pricer):
    """Scripted search results per country, to test the local -> converted -> none chain."""

    def __init__(self, results):
        super().__init__(Metrics())
        self.results = results

    async def _search(self, provider, query, loc, condition, **kw):
        if provider != "ebay":
            return None
        ls = self.results.get((loc.country, condition), [])
        return SearchResult("ebay", loc.ebay or loc.country, query, f"https://search/{loc.country}", "2026-12-13T00:00:00+00:00", ls)


def test_local_price_converted_price_and_none(monkeypatch):
    monkeypatch.setattr("app.pricing.engine.settings", type("S", (), {
        "price_providers": ("ebay",), "fallback_country": "US"})())
    gb = [Listing("Dune Frank Herbert paperback", p, "GBP", f"u{p}", "New", "ebay") for p in (9.0, 10.0, 11.0)]
    us = [Listing("Dune by Frank Herbert", p, "USD", f"u{p}", "Used", "ebay") for p in (5.0, 6.0, 7.0)]
    p = FakePricer({("GB", "new"): gb, ("US", "used"): us})

    async def fx(base, target):
        return FxRate(base, target, 0.8, "2026-12-12", "https://fx")
    p.fx.rate = fx
    new, used = asyncio.run(p.price_book("Dune", "Frank Herbert", "", LOCALES["GB"]))
    assert new.amount == 10.0 and not new.converted and new.n_listings == 3 and new.url
    assert used.amount == pytest.approx(4.8) and used.converted and used.fx["rate"] == 0.8
    p2 = FakePricer({})
    p2.fx.rate = fx
    new2, used2 = asyncio.run(p2.price_book("Unknown Book", "Nobody", "", LOCALES["GB"]))
    assert new2.amount is None and used2.amount is None
