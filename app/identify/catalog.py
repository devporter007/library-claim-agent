"""Book catalogue lookups: Google Books and Open Library. No local catalogue."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

import httpx

from ..config import settings
from ..metrics import Metrics

log = logging.getLogger(__name__)

GB_URL = "https://www.googleapis.com/books/v1/volumes"
OL_URL = "https://openlibrary.org/search.json"


@dataclass
class Candidate:
    source: str              # "google_books" | "open_library"
    source_id: str
    url: str
    title: str
    subtitle: str = ""
    authors: list[str] = field(default_factory=list)
    publisher: str = ""
    published_year: int | None = None
    isbn13: str = ""
    isbn10: str = ""
    page_count: int | None = None
    # Physical dimensions from the catalogue record, centimetres, when given.
    height_cm: float | None = None
    thickness_cm: float | None = None
    format: str = ""
    other_publishers: list[str] = field(default_factory=list)


_DIM = re.compile(r"([\d.]+)\s*(cm|centimeters|centimetres|in|inches|mm)?", re.I)


def parse_length_cm(raw: str | None) -> float | None:
    if not raw:
        return None
    m = _DIM.search(raw)
    if not m:
        return None
    value = float(m.group(1))
    unit = (m.group(2) or "cm").lower()
    if unit.startswith("in"):
        value *= 2.54
    elif unit == "mm":
        value /= 10
    return round(value, 2) if 0.2 <= value <= 60 else None


def parse_ol_dimensions(raw: str | None) -> tuple[float | None, float | None]:
    """Open Library physical_dimensions like '24 x 16 x 3 centimeters' or '9.2 x 6.1 x 1 inches'."""
    if not raw:
        return None, None
    nums = [float(x) for x in re.findall(r"[\d.]+", raw)]
    if len(nums) < 2:
        return None, None
    factor = 2.54 if "inch" in raw.lower() else (0.1 if "mm" in raw.lower() else 1.0)
    nums = [n * factor for n in nums]
    height = max(nums[:2])
    thick = nums[2] if len(nums) >= 3 else None
    if not 8 <= height <= 60:
        return None, None
    return round(height, 2), (round(thick, 2) if thick and 0.2 <= thick <= 15 else None)


class Catalog:
    def __init__(self, metrics: Metrics, client: httpx.AsyncClient | None = None):
        self.metrics = metrics
        self.http = client or httpx.AsyncClient(timeout=15, headers={"User-Agent": "library-claim-agent/1.0"})
        self._cache: dict[str, list[Candidate]] = {}
        self._detail_cache: dict[str, Candidate] = {}

    async def search(self, title: str, author: str = "") -> list[Candidate]:
        key = f"{title.lower().strip()}|{author.lower().strip()}"
        if key in self._cache:
            return self._cache[key]
        with self.metrics.stage("identify.catalog_search"):
            results = await asyncio.gather(
                self._google(title, author), self._openlibrary(title, author), return_exceptions=True
            )
        out: list[Candidate] = []
        for r in results:
            if isinstance(r, Exception):
                log.warning("catalogue search failed: %s", r)
                continue
            out.extend(r)
        self._cache[key] = out
        return out

    async def _get(self, url: str, params: dict, api: str) -> dict:
        self.metrics.api(api)
        for attempt in range(3):
            resp = await self.http.get(url, params=params)
            if resp.status_code in (429, 500, 502, 503):
                await asyncio.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()
        return {}

    async def _google(self, title: str, author: str) -> list[Candidate]:
        q = f'intitle:"{title}"' if title else ""
        if author:
            q += f' inauthor:"{author}"'
        params = {"q": q.strip(), "maxResults": 10, "printType": "books"}
        if settings.google_books_api_key:
            params["key"] = settings.google_books_api_key
        data = await self._get(GB_URL, params, "google_books")
        if not data.get("items") and title:
            # Phrase search is strict; fall back to loose terms.
            params["q"] = f"{title} {author}".strip()
            data = await self._get(GB_URL, params, "google_books")
        return [self._from_google(v) for v in data.get("items", [])]

    @staticmethod
    def _from_google(v: dict) -> Candidate:
        info = v.get("volumeInfo", {})
        ids = {i.get("type"): i.get("identifier") for i in info.get("industryIdentifiers", [])}
        year = None
        m = re.match(r"(\d{4})", info.get("publishedDate", "") or "")
        if m:
            year = int(m.group(1))
        dims = info.get("dimensions", {}) or {}
        return Candidate(
            source="google_books",
            source_id=v.get("id", ""),
            url=info.get("canonicalVolumeLink") or f"https://books.google.com/books?id={v.get('id', '')}",
            title=info.get("title", ""),
            subtitle=info.get("subtitle", ""),
            authors=info.get("authors", []) or [],
            publisher=info.get("publisher", "") or "",
            published_year=year,
            isbn13=ids.get("ISBN_13", "") or "",
            isbn10=ids.get("ISBN_10", "") or "",
            page_count=info.get("pageCount"),
            height_cm=parse_length_cm(dims.get("height")),
            thickness_cm=parse_length_cm(dims.get("thickness")),
            format=info.get("printType", ""),
        )

    async def google_detail(self, volume_id: str) -> Candidate | None:
        """Full volume record; search results usually omit physical dimensions."""
        if volume_id in self._detail_cache:
            return self._detail_cache[volume_id]
        params = {"key": settings.google_books_api_key} if settings.google_books_api_key else {}
        try:
            data = await self._get(f"{GB_URL}/{volume_id}", params, "google_books")
        except Exception as exc:
            log.warning("google books detail failed: %s", exc)
            return None
        cand = self._from_google(data)
        self._detail_cache[volume_id] = cand
        return cand

    async def _openlibrary(self, title: str, author: str) -> list[Candidate]:
        params = {
            "limit": 8,
            "fields": "key,title,subtitle,author_name,first_publish_year,isbn,publisher,number_of_pages_median",
        }
        if title:
            params["title"] = title
        if author:
            params["author"] = author
        data = await self._get(OL_URL, params, "open_library")
        out = []
        for d in data.get("docs", []):
            isbns = d.get("isbn", []) or []
            isbn13 = next((i for i in isbns if len(i) == 13), "")
            pubs = d.get("publisher", []) or []
            out.append(Candidate(
                source="open_library",
                source_id=d.get("key", ""),
                url=f"https://openlibrary.org{d.get('key', '')}",
                title=d.get("title", ""),
                subtitle=d.get("subtitle", "") or "",
                authors=d.get("author_name", []) or [],
                publisher=pubs[0] if pubs else "",
                other_publishers=pubs[:40],
                published_year=d.get("first_publish_year"),
                isbn13=isbn13,
                page_count=d.get("number_of_pages_median"),
            ))
        return out

    async def openlibrary_isbn(self, isbn: str) -> Candidate | None:
        """Edition record by ISBN, used for physical dimensions."""
        if not isbn:
            return None
        key = f"ol-isbn:{isbn}"
        if key in self._detail_cache:
            return self._detail_cache[key]
        try:
            self.metrics.api("open_library")
            resp = await self.http.get(f"https://openlibrary.org/isbn/{isbn}.json", follow_redirects=True)
            if resp.status_code != 200:
                return None
            d = resp.json()
        except Exception as exc:
            log.warning("open library isbn failed: %s", exc)
            return None
        h, t = parse_ol_dimensions(d.get("physical_dimensions"))
        cand = Candidate(
            source="open_library", source_id=d.get("key", ""), url=f"https://openlibrary.org{d.get('key', '')}",
            title=d.get("title", ""), publisher=(d.get("publishers") or [""])[0], isbn13=isbn,
            height_cm=h, thickness_cm=t, format=d.get("physical_format", "") or "",
            page_count=d.get("number_of_pages"),
        )
        self._detail_cache[key] = cand
        return cand
