"""Gemini clients for AI Studio keys or Vertex AI keys.

AI Studio: one client, plain model names.

Vertex AI with an API key ("express mode"): ordinary calls work through the global endpoint
with plain model names. Live sessions don't: the SDK opens the WebSocket on the global host,
which rejects them, so the live client points at the regional host and passes the full
projects/.../locations/.../publishers/google/models/... path. Checked against gemini-3.8-live
in us-central1, asia-south1 and the us multi-region.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from .config import settings


def _vertex_host(location: str) -> str:
    if location == "global":
        return "aiplatform.googleapis.com"
    if location in ("us", "eu"):
        return f"aiplatform.{location}.rep.googleapis.com"
    return f"{location}-aiplatform.googleapis.com"


def make_client() -> genai.Client | None:
    """Client for generate_content (vision, re-read, room, dedup)."""
    if not settings.google_api_key:
        return None
    if settings.use_vertex:
        return genai.Client(vertexai=True, api_key=settings.google_api_key)
    return genai.Client(api_key=settings.google_api_key)


def make_live_client() -> genai.Client | None:
    if not settings.google_api_key:
        return None
    if settings.use_vertex:
        host = _vertex_host(settings.vertex_location)
        return genai.Client(vertexai=True, api_key=settings.google_api_key,
                            http_options=types.HttpOptions(base_url=f"https://{host}/"))
    return genai.Client(api_key=settings.google_api_key)


def live_model_name() -> str:
    m = settings.live_model
    if settings.use_vertex and not m.startswith("projects/"):
        if not settings.vertex_project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set for live sessions on Vertex AI")
        return (f"projects/{settings.vertex_project}/locations/{settings.vertex_location}"
                f"/publishers/google/models/{m}")
    return m
