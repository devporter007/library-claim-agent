"""Which lines must not be auto-priced. Deterministic rules, each with a stated reason."""

from __future__ import annotations

import re

from ..config import settings

SPECIAL_TEXT = re.compile(r"\b(signed|first edition|1st edition|limited edition|numbered|inscribed|presentation copy)\b", re.I)


def book_appraisal_reasons(*, other_text: str, antiquarian_cues: bool, edition_year: int | None,
                           corrections: list[str]) -> list[str]:
    reasons = []
    if SPECIAL_TEXT.search(other_text or ""):
        reasons.append(f"spine text suggests a special copy: '{other_text.strip()[:60]}'")
    if antiquarian_cues:
        reasons.append("visual signs of an antiquarian binding (leather, gilt, raised bands or aged cloth)")
    if edition_year and edition_year < settings.antiquarian_before_year:
        reasons.append(f"matched edition published {edition_year} (before {settings.antiquarian_before_year})")
    for c in corrections:
        reasons.append(f"policyholder said: {c}")
    return reasons


def over_threshold(amounts: list[float | None], threshold_local: float | None) -> bool:
    if threshold_local is None:
        return False
    return any(a is not None and a > threshold_local for a in amounts)


def item_needs_appraisal(category: str, is_artwork: bool, user_answer: str) -> str | None:
    """Art defaults to appraisal unless the policyholder said it is a print or reproduction."""
    if category == "artwork" or is_artwork:
        answer = (user_answer or "").lower()
        if any(w in answer for w in ("print", "poster", "reproduction", "copy")) and "original" not in answer:
            return None
        if answer:
            return f"artwork; policyholder said: {user_answer}"
        return "artwork: original vs print not confirmed by the policyholder"
    return None
