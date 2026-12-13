"""Live price sources. Every price in the packet comes from one of these responses.

- eBay Browse API: fixed-price listings per national marketplace, new and used.
- SerpAPI Google Shopping: retailer offers per country (gl=...).
- Frankfurter (ECB reference rates): currency conversion, labelled as converted.

A language model never produces a number here.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlencode

import httpx

from ..config import settings
from ..metrics import Metrics

log = logging.getLogger(__name__)


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class Listing:
    title: str
    price: float
    currency: str
    url: str
    condition: str
    provider: str


@dataclass
class SearchResult:
    provider: str
    market: str          # marketplace or country searched
    query: str
    search_url: str      # a URL an adjuster can open to re-run the search
    retrieved_at: str
    listings: list[Listing]


class EbayProvider:
    name = "ebay"
    TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
    SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"
    NEW = "1000"
    USED = "3000|4000|5000|6000"   # Used, Very Good, Good, Acceptable
    WEB_DOMAINS = {
        "EBAY_US": "www.ebay.com", "EBAY_GB": "www.ebay.co.uk", "EBAY_DE": "www.ebay.de", "EBAY_FR": "www.ebay.fr",
        "EBAY_IT": "www.ebay.it", "EBAY_ES": "www.ebay.es", "EBAY_AU": "www.ebay.com.au", "EBAY_CA": "www.ebay.ca",
        "EBAY_IE": "www.ebay.ie", "EBAY_NL": "www.ebay.nl", "EBAY_AT": "www.ebay.at", "EBAY_BE": "www.befr.ebay.be",
        "EBAY_CH": "www.ebay.ch", "EBAY_PL": "www.ebay.pl", "EBAY_SG": "www.ebay.com.sg", "EBAY_HK": "www.ebay.com.hk",
    }

    def __init__(self, http: httpx.AsyncClient, metrics: Metrics):
        self.http = http
        self.metrics = metrics
        self._token: str | None = None
        self._token_exp = 0.0
        self._lock = asyncio.Lock()

    @property
    def configured(self) -> bool:
        return bool(settings.ebay_client_id and settings.ebay_client_secret)

    async def _auth(self) -> str:
        async with self._lock:
            if self._token and time.time() < self._token_exp - 60:
                return self._token
            basic = base64.b64encode(f"{settings.ebay_client_id}:{settings.ebay_client_secret}".encode()).decode()
            resp = await self.http.post(
                self.TOKEN_URL,
                headers={"Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"},
                data={"grant_type": "client_credentials", "scope": "https://api.ebay.com/oauth/api_scope"},
            )
            resp.raise_for_status()
            body = resp.json()
            self._token = body["access_token"]
            self._token_exp = time.time() + int(body.get("expires_in", 7200))
            return self._token

    def web_url(self, marketplace: str, query: str, condition: str, category: str | None) -> str:
        domain = self.WEB_DOMAINS.get(marketplace, "www.ebay.com")
        params = {"_nkw": query, "LH_BIN": 1, "LH_ItemCondition": self.NEW if condition == "new" else self.USED}
        if category:
            params["_sacat"] = category
        return f"https://{domain}/sch/i.html?{urlencode(params)}"

    async def search(self, query: str, marketplace: str, condition: str, *, gtin: str = "",
                     category: str | None = None, limit: int = 50) -> SearchResult:
        token = await self._auth()
        flt = [f"conditionIds:{{{self.NEW if condition == 'new' else self.USED}}}", "buyingOptions:{FIXED_PRICE}"]
        params = {"q": query, "limit": limit, "filter": ",".join(flt)}
        if gtin:
            params["gtin"] = gtin
            params.pop("q")
        if category:
            params["category_ids"] = category
        self.metrics.api("ebay")
        resp = await self.http.get(
            self.SEARCH_URL, params=params,
            headers={"Authorization": f"Bearer {token}", "X-EBAY-C-MARKETPLACE-ID": marketplace},
        )
        if resp.status_code == 429:
            await asyncio.sleep(2)
            resp = await self.http.get(self.SEARCH_URL, params=params,
                                       headers={"Authorization": f"Bearer {token}", "X-EBAY-C-MARKETPLACE-ID": marketplace})
        resp.raise_for_status()
        items = resp.json().get("itemSummaries", []) or []
        listings = []
        for it in items:
            price = it.get("price") or {}
            try:
                value = float(price.get("value"))
            except (TypeError, ValueError):
                continue
            listings.append(Listing(
                title=it.get("title", ""), price=value, currency=price.get("currency", ""),
                url=it.get("itemWebUrl", ""), condition=it.get("condition", ""), provider=self.name,
            ))
        return SearchResult(self.name, marketplace, query if not gtin else f"gtin:{gtin}",
                            self.web_url(marketplace, query, condition, category), now_iso(), listings)


class SerpApiProvider:
    name = "serpapi"
    URL = "https://serpapi.com/search.json"

    def __init__(self, http: httpx.AsyncClient, metrics: Metrics):
        self.http = http
        self.metrics = metrics

    @property
    def configured(self) -> bool:
        return bool(settings.serpapi_key)

    async def search(self, query: str, gl: str, condition: str, currency: str) -> SearchResult:
        params = {"engine": "google_shopping", "q": query, "gl": gl, "hl": "en", "num": 40}
        self.metrics.api("serpapi")
        resp = await self.http.get(self.URL, params={**params, "api_key": settings.serpapi_key})
        resp.raise_for_status()
        listings = []
        for r in resp.json().get("shopping_results", []) or []:
            value = r.get("extracted_price")
            if value is None:
                continue
            second_hand = bool(r.get("second_hand_condition"))
            if (condition == "used") != second_hand:
                continue
            listings.append(Listing(
                title=r.get("title", ""), price=float(value), currency=currency,
                url=r.get("product_link") or r.get("link") or "", condition=r.get("second_hand_condition") or "new",
                provider=f"{self.name}:{r.get('source', '')}",
            ))
        # The adjuster can open the same search on Google Shopping for that country.
        web = "https://www.google.com/search?" + urlencode({"tbm": "shop", "q": query, "gl": gl})
        return SearchResult(self.name, gl, query, web, now_iso(), listings)


class SerpApiEbayProvider:
    """eBay search results fetched through SerpAPI's eBay engine.

    Used when no eBay developer keys are configured. Same national eBay sites and the
    same condition codes as the Browse API, so listings are equivalent; only the
    transport differs (and each search counts against the SerpAPI quota).
    """

    name = "serpapi_ebay"
    URL = "https://serpapi.com/search.json"

    def __init__(self, http: httpx.AsyncClient, metrics: Metrics):
        self.http = http
        self.metrics = metrics

    @property
    def configured(self) -> bool:
        return bool(settings.serpapi_key)

    async def search(self, query: str, marketplace: str, condition: str, currency: str,
                     category: str | None = None) -> SearchResult:
        domain = EbayProvider.WEB_DOMAINS.get(marketplace, "www.ebay.com").removeprefix("www.")
        cond = EbayProvider.NEW if condition == "new" else EbayProvider.USED
        params = {"engine": "ebay", "ebay_domain": domain, "_nkw": query, "LH_BIN": "1",
                  "LH_ItemCondition": cond, "_ipg": "60"}
        if category:
            params["_sacat"] = category
        self.metrics.api("serpapi")
        resp = await self.http.get(self.URL, params={**params, "api_key": settings.serpapi_key}, timeout=60)
        resp.raise_for_status()
        listings = []
        for r in resp.json().get("organic_results", []) or []:
            price = r.get("price")
            # Ranged prices ("from ... to ...") are multi-variation listings: skip them.
            if not isinstance(price, dict) or price.get("extracted") is None:
                continue
            listings.append(Listing(
                title=r.get("title", ""), price=float(price["extracted"]), currency=currency,
                url=r.get("link", ""), condition=r.get("condition") or condition, provider=self.name,
            ))
        web = f"https://www.{domain}/sch/i.html?" + urlencode(
            {k: v for k, v in params.items() if k not in ("engine", "ebay_domain")})
        return SearchResult("ebay (via SerpAPI)", marketplace, query, web, now_iso(), listings)


@dataclass
class FxRate:
    base: str
    target: str
    rate: float
    date: str
    url: str


class Fx:
    URL = "https://api.frankfurter.dev/v1/latest"

    def __init__(self, http: httpx.AsyncClient, metrics: Metrics):
        self.http = http
        self.metrics = metrics
        self._cache: dict[tuple[str, str], FxRate] = {}

    async def rate(self, base: str, target: str) -> FxRate | None:
        if base == target:
            return FxRate(base, target, 1.0, "", "")
        key = (base, target)
        if key in self._cache:
            return self._cache[key]
        url = f"{self.URL}?from={base}&to={target}"
        try:
            self.metrics.api("frankfurter")
            resp = await self.http.get(url, follow_redirects=True)
            resp.raise_for_status()
            body = resp.json()
            fx = FxRate(base, target, float(body["rates"][target]), body.get("date", ""), url)
        except Exception as exc:
            log.warning("fx %s->%s failed: %s", base, target, exc)
            return None
        self._cache[key] = fx
        return fx
