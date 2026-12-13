"""Turn listing searches into dated, sourced prices, in the policyholder's currency.

Rules:
- A price is the median of listings that match the book/item (filtered in code).
- No matching listing locally -> search the fallback market and convert with an
  ECB rate; the line is marked converted and cites both sources.
- Nothing anywhere -> no price. The line is excluded from totals and queued for review.
"""

from __future__ import annotations

import logging
import re
import statistics
from dataclasses import dataclass, field

import httpx
from rapidfuzz import fuzz

from ..config import settings
from ..identify.matcher import norm
from ..locales import LOCALES, Locale
from ..metrics import Metrics
from .providers import EbayProvider, Fx, Listing, SearchResult, SerpApiEbayProvider, SerpApiProvider

log = logging.getLogger(__name__)

EBAY_BOOKS_CATEGORY = "267"   # "Books" / "Books, Comics & Magazines" on eBay marketplaces
EXCLUDE_BOOK_WORDS = re.compile(
    r"\b(lot|lots|bundle|set of|box ?set|collection|volumes|vols|job lot|signed|1st|first edition|"
    r"audiobook|audio cd|cd|dvd|mp3|kindle|ebook|e-book|poster|bookmark|summary of|study guide|"
    r"workbook|cliffs ?notes|sparknotes)\b",
    re.I,
)
USED_CONDITION = "Used, good (eBay conditions Used/Very Good/Good/Acceptable); asking price, postage excluded"
NEW_CONDITION = "New; asking price, postage excluded"


@dataclass
class Quote:
    amount: float | None
    currency: str
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False
    condition_assumed: str = ""
    n_listings: int = 0
    low: float | None = None
    high: float | None = None
    listing_urls: list[str] = field(default_factory=list)
    fx: dict | None = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.amount is not None


NOISE = set("""by a an the of and paperback hardcover hardback softcover book books novel edition ed new used very good
like acceptable free shipping postage fast uk us usa classic classics vintage fiction english illustrated
reprint penguin copy""".split())


def _clean_tokens(text: str, drop: set[str]) -> list[str]:
    return [t for t in norm(text).split() if t not in NOISE and t not in drop and not t.isdigit()]


# Words that mark a different product (translation, collector copy, teaching aid, bulk pack).
# Ignored when the word is part of the book's own title ("The French Lieutenant's Woman").
OTHER_EDITION_WORDS = set("""japanese chinese korean russian french spanish german italian portuguese arabic hindi
bunko translation traduction edicion ausgabe commemorative limited rare leather slipcase deluxe analysis
introduction teachers lesson guide copies broadside large print braille""".split())


def book_listing_matches(listing_title: str, title: str, author: str) -> bool:
    """The listing must lead with this title once author and format words are removed.

    'Children of Dune by Brian Herbert' does not match 'Dune'; 'Frank Herbert - Dune (Paperback)' does.
    Retailer listings often omit the author: those match only when nothing but the title is left
    ('The Remains of The Day' yes, 'The Remains of the Day : Broadside' no).
    """
    if EXCLUDE_BOOK_WORDS.search(listing_title):
        return False
    lt = norm(listing_title).split()
    title_words = set(norm(title).split())
    if any(t in OTHER_EDITION_WORDS and t not in title_words for t in lt):
        return False
    author_toks = set(norm(author.replace(",", " ")).split()) if author else set()
    surname = norm(author.split(",")[0]).split(" ")[-1] if author else ""
    want = _clean_tokens(title, set())
    have = _clean_tokens(listing_title, author_toks)
    if not want or len(have) < len(want):
        return False
    if fuzz.ratio(" ".join(want), " ".join(have[:len(want)])) < 90:
        return False
    if surname and len(surname) > 2 and surname not in lt:
        # No author named: accept only a listing that is exactly the title.
        return len(have) == len(want)
    # Words between the title and the author's name are a longer title ('Dune Messiah by Frank Herbert').
    if surname in lt:
        try:
            start = lt.index(want[0])
        except ValueError:
            return True
        author_at = lt.index(surname, start) if surname in lt[start:] else -1
        if author_at > start:
            between = [t for t in lt[start:author_at] if t not in NOISE and t not in author_toks and not t.isdigit()]
            if len(between) > len(want):
                return False
    return True


def item_listing_matches(listing_title: str, query: str) -> bool:
    return fuzz.token_set_ratio(norm(query), norm(listing_title)) >= 55


def summarize(listings: list[Listing]) -> tuple[float, float, float] | None:
    """(median, p25, p75) after trimming extreme listings (outside 3x IQR)."""
    prices = sorted(l.price for l in listings if l.price > 0)
    if not prices:
        return None
    if len(prices) >= 4:
        q = statistics.quantiles(prices, n=4, method="inclusive")
        iqr = q[2] - q[0]
        prices = [p for p in prices if q[0] - 3 * iqr <= p <= q[2] + 3 * iqr] or prices
    med = statistics.median(prices)
    if len(prices) >= 4:
        q = statistics.quantiles(prices, n=4, method="inclusive")
        return med, q[0], q[2]
    return med, prices[0], prices[-1]


class Pricer:
    def __init__(self, metrics: Metrics, http: httpx.AsyncClient | None = None):
        self.metrics = metrics
        self.http = http or httpx.AsyncClient(timeout=20)
        self.ebay = EbayProvider(self.http, metrics)
        self.serp = SerpApiProvider(self.http, metrics)
        self.serp_ebay = SerpApiEbayProvider(self.http, metrics)
        self.fx = Fx(self.http, metrics)
        self._cache: dict[tuple, Quote] = {}

    def providers_available(self) -> list[str]:
        out = []
        if self.ebay.configured:
            out.append("ebay")
        elif self.serp_ebay.configured:
            out.append("ebay (via SerpAPI)")
        if self.serp.configured:
            out.append("serpapi")
        return out

    async def _search(self, provider: str, query: str, loc: Locale, condition: str, *,
                      gtin: str = "", category: str | None = None) -> SearchResult | None:
        try:
            if provider == "ebay":
                if not loc.ebay:
                    return None
                if self.ebay.configured:
                    return await self.ebay.search(query, loc.ebay, condition, gtin=gtin, category=category)
                if self.serp_ebay.configured and not gtin:
                    # No eBay developer keys: same eBay sites through SerpAPI (one search, no category:
                    # its category filter returns very few results).
                    if category:
                        return None
                    return await self.serp_ebay.search(query, loc.ebay, condition, loc.currency)
                return None
            if provider == "serpapi":
                if not self.serp.configured:
                    return None
                return await self.serp.search(query, loc.serp_gl, condition, loc.currency)
        except Exception as exc:
            log.warning("%s search failed for %r: %s", provider, query, exc)
        return None

    async def _quote_in(self, loc: Locale, query: str, condition: str, matcher, *,
                        gtin: str = "", category: str | None = None) -> tuple[Quote | None, SearchResult | None]:
        order = list(settings.price_providers)
        if condition == "new" and "serpapi" in order:
            # Retail offers are the better replacement-cost source when available.
            order = ["serpapi"] + [p for p in order if p != "serpapi"]
        for provider in order:
            attempts = []
            if gtin and provider == "ebay":
                attempts.append({"gtin": gtin, "category": None})
            attempts.append({"gtin": "", "category": category})
            if category:
                attempts.append({"gtin": "", "category": None})
            for kw in attempts:
                res = await self._search(provider, query, loc, condition, **kw)
                if not res:
                    continue
                good = [l for l in res.listings if l.currency == loc.currency and matcher(l.title)]
                stats = summarize(good)
                if not stats:
                    continue
                med, p25, p75 = stats
                n = len(good)
                kind = "new" if condition == "new" else "used"
                return Quote(
                    amount=round(med, 2), currency=loc.currency,
                    source=f"{res.provider} {res.market}: median of {n} matching {kind} fixed-price listing{'s' if n != 1 else ''} ({res.query})",
                    url=res.search_url, retrieved_at=res.retrieved_at,
                    condition_assumed=NEW_CONDITION if condition == "new" else USED_CONDITION,
                    n_listings=n, low=round(p25, 2), high=round(p75, 2),
                    listing_urls=[l.url for l in good[:5]],
                ), res
        return None, None

    async def _quote(self, loc: Locale, query: str, condition: str, matcher, **kw) -> Quote:
        q, _ = await self._quote_in(loc, query, condition, matcher, **kw)
        if q:
            return q
        fb = LOCALES.get(settings.fallback_country)
        if fb and fb.country != loc.country:
            q, _ = await self._quote_in(fb, query, condition, matcher, **kw)
            if q:
                fx = await self.fx.rate(fb.currency, loc.currency)
                if fx:
                    return Quote(
                        amount=round(q.amount * fx.rate, 2), currency=loc.currency,
                        source=f"{q.source}; converted {fb.currency}->{loc.currency} at {fx.rate:.4f} (ECB, {fx.date})",
                        url=q.url, retrieved_at=q.retrieved_at, converted=True,
                        condition_assumed=q.condition_assumed, n_listings=q.n_listings,
                        low=round(q.low * fx.rate, 2) if q.low is not None else None,
                        high=round(q.high * fx.rate, 2) if q.high is not None else None,
                        listing_urls=q.listing_urls,
                        fx={"from": fb.currency, "to": loc.currency, "rate": fx.rate, "date": fx.date, "url": fx.url},
                        note=f"no matching {loc.country} listing",
                    )
        return Quote(amount=None, currency=loc.currency, note="no matching listing found in any configured source")

    async def price_book(self, title: str, author: str, isbn: str, loc: Locale) -> tuple[Quote, Quote]:
        key = ("book", norm(title), norm(author), isbn, loc.country)
        if key in self._cache:
            return self._cache[key]
        surname = norm(author.split(",")[0]).split(" ")[-1] if author else ""
        query = f"{title} {surname}".strip()
        matcher = lambda t: book_listing_matches(t, title, author)  # noqa: E731
        with self.metrics.stage("pricing.book"):
            new = await self._quote(loc, query, "new", matcher, gtin=isbn, category=EBAY_BOOKS_CATEGORY)
            used = await self._quote(loc, query, "used", matcher, gtin=isbn, category=EBAY_BOOKS_CATEGORY)
        self._cache[key] = (new, used)
        return new, used

    async def price_item(self, query: str, loc: Locale) -> Quote:
        key = ("item", norm(query), loc.country)
        if key in self._cache:
            return self._cache[key]
        matcher = lambda t: item_listing_matches(t, query)  # noqa: E731
        with self.metrics.stage("pricing.item"):
            q = await self._quote(loc, query, "new", matcher)
        self._cache[key] = q
        return q

    async def threshold_local(self, loc: Locale) -> float | None:
        fx = await self.fx.rate("USD", loc.currency)
        return settings.appraisal_threshold_usd * fx.rate if fx else None
