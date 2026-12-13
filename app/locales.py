"""Country settings. Locale is data, not code: add a row to support a country.

ebay: Browse API marketplace ID, or None when eBay has no local marketplace
(prices then come from another provider or are converted and labelled).
door_height_cm: the common interior door leaf height, used only as a weak
room-scale anchor when no printed marker is visible on a wall.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Locale:
    country: str
    currency: str
    ebay: str | None
    serp_gl: str
    door_height_cm: float
    name: str


_ROWS = [
    ("US", "USD", "EBAY_US", "us", 203.2, "United States"),
    ("GB", "GBP", "EBAY_GB", "uk", 198.1, "United Kingdom"),
    ("IE", "EUR", "EBAY_IE", "ie", 198.1, "Ireland"),
    ("DE", "EUR", "EBAY_DE", "de", 201.0, "Germany"),
    ("FR", "EUR", "EBAY_FR", "fr", 204.0, "France"),
    ("IT", "EUR", "EBAY_IT", "it", 210.0, "Italy"),
    ("ES", "EUR", "EBAY_ES", "es", 203.0, "Spain"),
    ("NL", "EUR", "EBAY_NL", "nl", 201.5, "Netherlands"),
    ("AT", "EUR", "EBAY_AT", "at", 200.0, "Austria"),
    ("BE", "EUR", "EBAY_BE", "be", 201.5, "Belgium"),
    ("CH", "CHF", "EBAY_CH", "ch", 200.0, "Switzerland"),
    ("PL", "PLN", "EBAY_PL", "pl", 200.0, "Poland"),
    ("CA", "CAD", "EBAY_CA", "ca", 203.2, "Canada"),
    ("AU", "AUD", "EBAY_AU", "au", 204.0, "Australia"),
    ("SG", "SGD", "EBAY_SG", "sg", 210.0, "Singapore"),
    ("HK", "HKD", "EBAY_HK", "hk", 210.0, "Hong Kong"),
    ("IN", "INR", None, "in", 210.0, "India"),
    ("AE", "AED", None, "ae", 210.0, "United Arab Emirates"),
    ("JP", "JPY", None, "jp", 200.0, "Japan"),
    ("NZ", "NZD", None, "nz", 198.0, "New Zealand"),
]

LOCALES: dict[str, Locale] = {r[0]: Locale(*r) for r in _ROWS}

_ALIASES = {"UK": "GB", "USA": "US", "UNITED STATES": "US", "UNITED KINGDOM": "GB", "ENGLAND": "GB",
            "BRITAIN": "GB", "GREAT BRITAIN": "GB", "AMERICA": "US"}


def resolve(country: str) -> Locale | None:
    key = (country or "").strip().upper()
    key = _ALIASES.get(key, key)
    if key in LOCALES:
        return LOCALES[key]
    for loc in LOCALES.values():
        if loc.name.upper() == key:
            return loc
    return None
