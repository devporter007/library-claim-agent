"""Runtime settings, read once from the environment (and .env if present).

Nothing in here describes a specific room or book collection: thresholds and
model IDs only. Locale data (currency, marketplace) lives in locale.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _f(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _opt_f(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
    # Vertex AI (Google Cloud) instead of AI Studio: same models, key from a Cloud project.
    use_vertex: bool = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
    vertex_project: str = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    # Region for the live voice session (where gemini-3.8-live is served: us-central1, asia-south1, us, eu).
    vertex_location: str = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    live_model: str = os.getenv("LIVE_MODEL", "gemini-3.8-live")
    live_voice: str = os.getenv("LIVE_VOICE", "Kore")
    # Per-frame spine/item detection. Flash is fast enough for live updates.
    vision_model: str = os.getenv("VISION_MODEL", "gemini-3.8-flash")
    # Second-pass re-read of low-legibility spine crops, and room keypoints.
    reread_model: str = os.getenv("REREAD_MODEL", os.getenv("VISION_MODEL", "gemini-3.8-flash"))

    google_books_api_key: str = os.getenv("GOOGLE_BOOKS_API_KEY", "")
    ebay_client_id: str = os.getenv("EBAY_CLIENT_ID", "")
    ebay_client_secret: str = os.getenv("EBAY_CLIENT_SECRET", "")
    serpapi_key: str = os.getenv("SERPAPI_API_KEY", "")
    # Comma list, tried in order. Unconfigured providers are skipped.
    price_providers: tuple[str, ...] = tuple(
        p.strip() for p in os.getenv("PRICE_PROVIDERS", "ebay,serpapi").split(",") if p.strip()
    )
    # Market used when the policyholder's country has no local source.
    fallback_country: str = os.getenv("FALLBACK_COUNTRY", "US")
    # The brief's cross-market check: the same 10 books priced for a second country.
    # If the policyholder is in this country, SECOND_COUNTRY_ALT is used instead.
    second_country: str = os.getenv("SECOND_COUNTRY", "US")
    second_country_alt: str = os.getenv("SECOND_COUNTRY_ALT", "GB")
    second_country_books: int = int(os.getenv("SECOND_COUNTRY_BOOKS", "10"))
    default_country: str = os.getenv("DEFAULT_COUNTRY", "GB")

    # Anything above this (converted to local currency) goes to human appraisal.
    appraisal_threshold_usd: float = _f("APPRAISAL_THRESHOLD_USD", 150.0)
    # Books published before this year are treated as antiquarian.
    antiquarian_before_year: int = int(_f("ANTIQUARIAN_BEFORE_YEAR", 1930))
    min_listings_for_price: int = int(_f("MIN_LISTINGS_FOR_PRICE", 2))

    # Printed ArUco marker side length (DICT_4X4_50), see tools/make_marker.py.
    marker_size_cm: float = _f("MARKER_SIZE_CM", 15.0)
    # Fallback horizontal field of view when focal length cannot be recovered.
    camera_hfov_deg: float = _f("CAMERA_HFOV_DEG", 66.0)
    # Depth of book spines in front of the wall (shelf depth) for room anchors.
    shelf_depth_cm: float = _f("SHELF_DEPTH_CM", 28.0)

    # Frame quality gates (computed on a 640 px wide grayscale copy).
    blur_laplacian_min: float = _f("BLUR_LAPLACIAN_MIN", 60.0)
    glare_fraction_max: float = _f("GLARE_FRACTION_MAX", 0.06)
    dark_mean_min: float = _f("DARK_MEAN_MIN", 45.0)

    analyze_concurrency: int = int(_f("ANALYZE_CONCURRENCY", 6))
    data_dir: Path = Path(os.getenv("DATA_DIR", str(ROOT / "sweeps")))

    # USD per 1M tokens, for the cost report. Leave unset rather than guess:
    # the report then shows token counts and marks cost as unpriced.
    price_in_per_mtok: dict = field(default_factory=lambda: {
        "vision": _opt_f("COST_VISION_IN_PER_MTOK"),
        "live": _opt_f("COST_LIVE_IN_PER_MTOK"),
    })
    price_out_per_mtok: dict = field(default_factory=lambda: {
        "vision": _opt_f("COST_VISION_OUT_PER_MTOK"),
        "live": _opt_f("COST_LIVE_OUT_PER_MTOK"),
    })
    serpapi_cost_per_search_usd: float = _f("COST_SERPAPI_PER_SEARCH_USD", 0.0)


settings = Settings()
