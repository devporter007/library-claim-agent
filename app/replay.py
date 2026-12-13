"""Re-run the pipeline offline.

  python -m app.replay sweeps/<id>                 # same frames + events, fresh pipeline
  python -m app.replay sweeps/<id> --cached-vision # reuse per-frame vision output (no vision cost)
  python -m app.replay walk.mp4 --country GB       # a recorded video (no live agent, no sections)

Used to measure a change against the same capture (failure log: "measured fix").
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from pathlib import Path

import cv2

from .finalize import finalize
from .sweep import Sweep

REPLAYED_EVENTS = ("section", "locale", "start")


async def replay_dir(src: Path, cached: bool, country: str | None) -> Sweep:
    sweep = Sweep(f"{src.name}-replay-{time.strftime('%H%M%S')}", cached_vision=cached)
    if cached and (src / "vision").exists():
        for f in (src / "vision").glob("*.json"):
            shutil.copy(f, sweep.dir / "vision" / f.name)
    events = [json.loads(l) for l in (src / "events.jsonl").read_text().splitlines()] if (src / "events.jsonl").exists() else []
    for ev in events:
        if ev["kind"] in REPLAYED_EVENTS:
            data = {k: v for k, v in ev.items() if k not in ("kind", "t")}
            if ev["kind"] == "locale":
                sweep.set_locale(ev["country"])
            else:
                sweep.log_event(ev["kind"], t=ev["t"], **data)
            if ev["kind"] == "start":
                sweep.device = ev.get("device", "")
    if country:
        sweep.set_locale(country)
    frames = sorted((src / "frames").glob("*.jpg"))
    for path in frames:
        t = float(path.stem.split("_")[1])
        await sweep.add_frame(path.read_bytes(), t)
    await sweep.drain()
    for ev in events:
        if ev["kind"] == "correction":
            sweep.correction(ev["correction"], ev.get("details", ""), ev["t"])
        elif ev["kind"] == "answer":
            # Re-target with the same rule as live: artwork on camera at that moment.
            kind = "is_print" if ev.get("answer", "").startswith("print") else "is_original"
            sweep.correction(kind, ev.get("answer", ""), ev["t"])
    if (src / "sweep.webm").exists():
        shutil.copy(src / "sweep.webm", sweep.dir / "sweep.webm")
    return sweep


async def replay_video(video: Path, fps: float, country: str | None) -> Sweep:
    sweep = Sweep(f"video-{video.stem}-{time.strftime('%H%M%S')}")
    sweep.device = f"video file {video.name}"
    if country:
        sweep.set_locale(country)
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(src_fps / fps))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            await sweep.add_frame(buf.tobytes(), i / src_fps)
        i += 1
    cap.release()
    return sweep


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="a sweeps/<id> directory or a video file")
    ap.add_argument("--cached-vision", action="store_true")
    ap.add_argument("--country")
    ap.add_argument("--fps", type=float, default=1.4)
    a = ap.parse_args()
    if a.source.is_dir():
        sweep = await replay_dir(a.source, a.cached_vision, a.country)
    else:
        sweep = await replay_video(a.source, a.fps, a.country)
    start = time.monotonic()
    packet = await finalize(sweep)
    t = packet["totals"]
    print(json.dumps({
        "sweep": sweep.id, "dir": str(sweep.dir), "post_sweep_s": round(time.monotonic() - start, 1),
        "books": t["book_count"], "identified": t["books_identified"], "items": t["items_count"],
        "floor_m2": packet["room"]["floor_area_m2"], "review": len(packet["review_queue"]),
        "time_to_packet_s": packet["metrics"]["time_to_packet_s"],
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
