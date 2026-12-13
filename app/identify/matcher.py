"""Resolve transcribed spine text to a catalogue work (and edition when the evidence allows).

The title in the packet always comes from a catalogue record that matches the
text read off the spine. If nothing matches well enough the book stays
unidentified: a blank is cheaper than a confidently wrong title.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .catalog import Candidate

IDENTIFIED_MIN = 0.80     # below this the title field stays empty
REVIEW_BELOW = 0.90       # identified, but routed to the review queue
MIN_TITLE_CHARS = 4

_STOP_LEAD = re.compile(r"^(the|a|an)\s+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return _STOP_LEAD.sub("", s)


@dataclass
class SpineText:
    title: str
    author: str = ""
    publisher: str = ""
    other: str = ""
    legibility: str = "clear"

    def query_ok(self) -> bool:
        return len(norm(self.title)) >= MIN_TITLE_CHARS and self.legibility != "illegible"


@dataclass
class Identification:
    status: str                      # identified | unidentified
    confidence: float
    title: str = ""
    author: str = ""
    edition: str = ""
    isbn: str = ""
    published_year: int | None = None   # first publication of the work
    edition_year: int | None = None     # year of the matched edition, only when resolved
    catalog_source: str = ""
    catalog_url: str = ""
    edition_resolved: bool = False
    catalog_height_cm: float | None = None
    catalog_thickness_cm: float | None = None
    possible_match: str = ""         # shown to adjusters only; never used as the title
    reasons: list[str] = field(default_factory=list)
    work_key: str = ""

    @property
    def needs_review(self) -> bool:
        return self.status == "identified" and self.confidence < REVIEW_BELOW


def title_score(spine_title: str, cand: Candidate) -> float:
    a = norm(spine_title)
    full = norm(f"{cand.title} {cand.subtitle}")
    short = norm(cand.title)
    # token_sort penalises missing words, so 'The' never matches 'The Great Gatsby'.
    return max(fuzz.token_sort_ratio(a, short), fuzz.token_sort_ratio(a, full)) / 100.0


def author_score(spine_author: str, cand: Candidate) -> float | None:
    if not norm(spine_author):
        return None
    if not cand.authors:
        return 0.0
    a = norm(spine_author)
    # Spines often show only the surname, so subset matches count fully.
    return max(fuzz.token_set_ratio(a, norm(x)) for x in cand.authors) / 100.0


def score(spine: SpineText, cand: Candidate) -> float:
    t = title_score(spine.title, cand)
    a = author_score(spine.author, cand)
    if a is None:
        conf = 0.85 * t   # a title alone is ambiguous ("Collected Poems")
    else:
        conf = 0.6 * t + 0.4 * a
        if a < 0.6:
            conf = min(conf, 0.7)   # named author contradicts the record
    if spine.legibility == "partial":
        conf *= 0.92
    return round(conf, 3)


def publisher_match(spine_pub: str, cand: Candidate) -> bool:
    p = norm(spine_pub)
    if len(p) < 3:
        return False
    pubs = [cand.publisher] + list(cand.other_publishers)
    return any(fuzz.partial_ratio(p, norm(x)) >= 85 for x in pubs if x)


def work_key(title: str, authors: list[str]) -> str:
    surname = norm(authors[0]).split(" ")[-1] if authors else ""
    return f"{norm(title)}|{surname}"


def resolve(spine: SpineText, candidates: list[Candidate]) -> Identification:
    if not spine.query_ok():
        return Identification(status="unidentified", confidence=0.0,
                              reasons=["spine title not legible enough to search"])
    if not candidates:
        return Identification(status="unidentified", confidence=0.0,
                              reasons=["no catalogue record matched the spine text"])
    scored = sorted(((score(spine, c), c) for c in candidates), key=lambda x: -x[0])
    best_conf, best = scored[0]
    if best_conf < IDENTIFIED_MIN:
        return Identification(
            status="unidentified", confidence=best_conf,
            possible_match=f"{best.title} / {', '.join(best.authors[:2])}",
            reasons=[f"best catalogue match scored {best_conf:.2f} (< {IDENTIFIED_MIN})"],
        )

    wkey = work_key(best.title, best.authors)
    same_work = [c for s, c in scored if s >= best_conf - 0.08 and work_key(c.title, c.authors) == wkey]

    # Edition: only when the spine shows a publisher that a specific catalogue
    # volume carries. Otherwise the line stays at work level (no ISBN).
    edition_cand = None
    if spine.publisher:
        edition_cand = next(
            (c for c in same_work if c.source == "google_books" and c.isbn13 and publisher_match(spine.publisher, c)),
            None,
        )
    reasons = []
    if best_conf < REVIEW_BELOW:
        reasons.append(f"title match confidence {best_conf:.2f}")
    ident = Identification(
        status="identified",
        confidence=best_conf,
        title=best.title + (f": {best.subtitle}" if best.subtitle and len(best.subtitle) < 60 else ""),
        author=", ".join(best.authors[:3]),
        published_year=min((c.published_year for c in same_work if c.published_year), default=None),
        catalog_source=best.source,
        catalog_url=best.url,
        reasons=reasons,
        work_key=wkey,
    )
    if edition_cand:
        ident.edition_resolved = True
        ident.isbn = edition_cand.isbn13
        ident.edition = ", ".join(x for x in [edition_cand.publisher, str(edition_cand.published_year or "")] if x)
        ident.catalog_source = edition_cand.source
        ident.catalog_url = edition_cand.url
        ident.edition_year = edition_cand.published_year
        ident.catalog_height_cm = edition_cand.height_cm
        ident.catalog_thickness_cm = edition_cand.thickness_cm
    return ident
