"""Per-sweep cost and latency accounting. Every model and API call goes through here."""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

from .config import settings


@dataclass
class Metrics:
    # stage -> list of durations in seconds
    stage_seconds: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    # bucket ("vision", "live") -> token counts
    tokens_in: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tokens_out: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    model_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    api_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    sweep_ended_at: float | None = None
    packet_ready_at: float | None = None

    @contextmanager
    def stage(self, name: str):
        start = time.monotonic()
        try:
            yield
        finally:
            self.stage_seconds[name].append(time.monotonic() - start)

    def add_tokens(self, bucket: str, model: str, usage) -> None:
        self.model_calls[model] += 1
        if usage is None:
            return
        self.tokens_in[bucket] += int(getattr(usage, "prompt_token_count", 0) or 0)
        out = int(getattr(usage, "candidates_token_count", 0) or 0)
        out += int(getattr(usage, "thoughts_token_count", 0) or 0)
        self.tokens_out[bucket] += out

    def add_live_usage(self, usage) -> None:
        if usage is None:
            return
        # Live reports cumulative-per-turn counts; sum them.
        self.tokens_in["live"] += int(getattr(usage, "prompt_token_count", 0) or 0)
        self.tokens_out["live"] += int(getattr(usage, "response_token_count", 0) or 0)

    def api(self, name: str) -> None:
        self.api_calls[name] += 1

    def report(self) -> dict:
        stages = {}
        for name, values in self.stage_seconds.items():
            vs = sorted(values)
            stages[name] = {
                "calls": len(vs),
                "total_s": round(sum(vs), 2),
                "p50_s": round(vs[len(vs) // 2], 2) if vs else 0,
                "max_s": round(vs[-1], 2) if vs else 0,
            }
        cost_usd = 0.0
        unpriced: list[str] = []
        for bucket in set(self.tokens_in) | set(self.tokens_out):
            pin = settings.price_in_per_mtok.get(bucket)
            pout = settings.price_out_per_mtok.get(bucket)
            if pin is None or pout is None:
                unpriced.append(bucket)
                continue
            cost_usd += self.tokens_in[bucket] / 1e6 * pin + self.tokens_out[bucket] / 1e6 * pout
        cost_usd += self.api_calls.get("serpapi", 0) * settings.serpapi_cost_per_search_usd
        time_to_packet = None
        if self.sweep_ended_at and self.packet_ready_at:
            time_to_packet = round(self.packet_ready_at - self.sweep_ended_at, 1)
        return {
            "latency_by_stage": stages,
            "time_to_packet_s": time_to_packet,
            "tokens_in": dict(self.tokens_in),
            "tokens_out": dict(self.tokens_out),
            "model_calls": dict(self.model_calls),
            "api_calls": dict(self.api_calls),
            "cost_usd": round(cost_usd, 4),
            "cost_unpriced_buckets": sorted(unpriced),
            "cost_note": (
                "Token prices come from COST_* settings. Buckets listed as unpriced had no "
                "configured rate, so their tokens are counted but not costed."
            ),
        }
