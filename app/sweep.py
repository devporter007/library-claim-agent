"""One sweep: frames in, live inventory out, claim packet at the end.

Stages (each with its own output on disk under sweeps/<id>/):
  capture     frames/*.jpg, events.jsonl            (server.py / replay.py)
  quality     frame quality + markers, frames.jsonl (perception/quality.py)
  perception  vision/<frame>.json per frame         (perception/vision.py)
  tracking    links.jsonl                           (perception/tracker.py)
  identify    identify.jsonl                        (identify/)
  measure     scale + dimensions in packet          (measure/)
  pricing     prices.jsonl                          (pricing/)
  packet      claim_packet.json, report.html        (packet/)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import cv2
import numpy as np

from .config import settings
from .identify.catalog import Catalog
from .identify.matcher import Identification, SpineText, norm, resolve
from .locales import Locale, resolve as resolve_locale
from .measure.scale import refine_vertical_edges
from .metrics import Metrics
from .perception import tracker
from .perception.quality import assess, decode, detect_markers
from .perception.vision import FrameView, Vision
from .pricing.engine import Pricer

log = logging.getLogger(__name__)

LEGIBILITY_RANK = {"clear": 2, "partial": 1, "illegible": 0}
LINK_RECENT = 4
LINK_STRIDE = 4


@dataclass
class Frame:
    idx: int
    t: float
    file: str
    w: int
    h: int
    quality: dict
    markers: list
    status: str = "new"          # analyzed | redundant | rejected | failed | queued
    view_type: str = ""
    issues: list = field(default_factory=list)
    shelves: list = field(default_factory=list)   # [{box, unit_label, row}]


@dataclass
class Obs:
    key: str
    frame: int
    kind: str                    # book | item
    box: tuple                   # x0, y0, x1, y1 full-resolution pixels
    # book fields
    orientation: str = ""
    title: str = ""
    author: str = ""
    publisher: str = ""
    other: str = ""
    legibility: str = ""
    cut_off: bool = False
    format: str = ""
    antiquarian: bool = False
    row: int | None = None
    unit_label: str = ""
    edge_refined: bool = False
    reread: bool = False
    # item fields
    category: str = ""
    description: str = ""
    material: str = ""
    brand: str = ""
    is_artwork: bool = False

    def spine_text(self) -> SpineText:
        return SpineText(self.title, self.author, self.publisher, self.other, self.legibility)

    def text_key(self) -> str:
        return f"{norm(self.title)}|{norm(self.author)}|{norm(self.publisher)}"


def _px(box: list[int], w: int, h: int) -> tuple[float, float, float, float]:
    y0, x0, y1, x1 = box
    return (min(x0, x1) / 1000 * w, min(y0, y1) / 1000 * h, max(x0, x1) / 1000 * w, max(y0, y1) / 1000 * h)


class Sweep:
    def __init__(self, sweep_id: str | None = None, *, vision: Vision | None = None,
                 root: Path | None = None, cached_vision: bool = False):
        self.id = sweep_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.dir = (root or settings.data_dir) / self.id
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "vision").mkdir(exist_ok=True)
        self.metrics = Metrics()
        self.vision = vision or Vision(self.metrics)
        self.vision.metrics = self.metrics
        self.catalog = Catalog(self.metrics)
        self.pricer = Pricer(self.metrics)
        self.cached_vision = cached_vision
        self.started_at = datetime.now(timezone.utc)
        self.duration_s = 0.0
        self.device = ""
        self.locale: Locale | None = resolve_locale(settings.default_country)
        self.locale_confirmed = False
        self.frames: dict[int, Frame] = {}
        self.features: dict[int, tracker.Features] = {}
        self.obs: dict[str, Obs] = {}
        self.frame_obs: dict[int, list[str]] = {}
        self.uf = tracker.UnionFind()
        self.links: list[dict] = []
        self.events: list[dict] = []
        self.idents: dict[str, Identification] = {}
        self._ident_tasks: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()
        self._sem = asyncio.Semaphore(settings.analyze_concurrency)
        self._next_idx = 0
        self._last_queued: int | None = None
        self._notice_at: dict[str, float] = {}
        self._emit_at = 0.0
        self._emit_pending = False
        self.on_event: Callable[[dict], Awaitable[None]] | None = None
        self.on_notice: Callable[[str, bool], Awaitable[None]] | None = None
        self.resume_handle: str | None = None
        self.ended = False
        self.packet: dict | None = None

    # ------------------------------------------------------------------ events

    def log_event(self, kind: str, t: float | None = None, **data) -> dict:
        ev = {"kind": kind, "t": round(t if t is not None else self.now(), 2), **data}
        self.events.append(ev)
        with (self.dir / "events.jsonl").open("a") as f:
            f.write(json.dumps(ev) + "\n")
        return ev

    def now(self) -> float:
        return (datetime.now(timezone.utc) - self.started_at).total_seconds()

    def set_locale(self, country: str) -> Locale | None:
        loc = resolve_locale(country)
        if loc:
            self.locale = loc
            self.locale_confirmed = True
            self.log_event("locale", country=loc.country, currency=loc.currency)
        return loc

    def sections(self, kind: str | None = None) -> list[dict]:
        out = [e for e in self.events if e["kind"] == "section" and (kind is None or e.get("section_kind") == kind)]
        return sorted(out, key=lambda e: e["t"])

    def section_at(self, t: float) -> dict | None:
        current = None
        for s in self.sections():
            if s["t"] <= t:
                current = s
        return current

    async def _emit(self, payload: dict) -> None:
        if self.on_event:
            try:
                await self.on_event(payload)
            except Exception:
                log.debug("emit failed", exc_info=True)

    async def notice(self, key: str, text: str, every_s: float, urgent: bool = False) -> None:
        """Tell the live agent about something it should say, at most once per `every_s`."""
        now = time.monotonic()
        if now - self._notice_at.get(key, -1e9) < every_s or self.ended:
            return
        self._notice_at[key] = now
        self.log_event("notice", key=key, text=text)
        await self._emit({"type": "capture_alert", "key": key, "text": text})
        if self.on_notice:
            await self.on_notice(text, urgent)

    def _track(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ------------------------------------------------------------------ capture

    async def add_frame(self, jpeg: bytes, t: float) -> Frame:
        idx = self._next_idx
        self._next_idx += 1
        name = f"frames/{idx:05d}_{t:07.2f}.jpg"
        (self.dir / name).write_bytes(jpeg)
        with self.metrics.stage("quality"):
            img = await asyncio.to_thread(decode, jpeg)
            q = await asyncio.to_thread(assess, img)
            markers = await asyncio.to_thread(detect_markers, img)
        h, w = img.shape[:2]
        frame = Frame(idx, round(t, 2), name, w, h, q.as_dict(), markers)
        self.frames[idx] = frame
        self.duration_s = max(self.duration_s, t)
        if not q.usable:
            frame.status = "rejected"
            await self.notice("blur" if q.blurry else "dark",
                              "CAPTURE QC: the last frames are " + " and ".join(q.issues())
                              + ". Ask the policyholder to slow down and hold steady (or add light).", 7, urgent=True)
            self._write_frame(frame)
            return frame
        if q.glare:
            await self.notice("glare", "CAPTURE QC: glare is washing out part of the view. Ask them to tilt the phone "
                              "slightly or step to the side.", 10)
        with self.metrics.stage("features"):
            feats = await asyncio.to_thread(tracker.compute_features, img)
        self.features[idx] = feats
        # Keyframe thinning: skip frames that add almost nothing to the last queued one.
        if self._last_queued is not None:
            prev = self._last_queued
            H, _ = await asyncio.to_thread(tracker.homography, self.features[prev], feats)
            if H is not None and t - self.frames[prev].t < 2.0 and tracker.overlap_fraction(H, feats.size, feats.size) > 0.85:
                frame.status = "redundant"
                self._write_frame(frame)
                return frame
        self._last_queued = idx
        frame.status = "queued"
        self._track(self._analyze(idx, jpeg, img))
        self._write_frame(frame)
        return frame

    def _write_frame(self, frame: Frame) -> None:
        with (self.dir / "frames.jsonl").open("a") as f:
            f.write(json.dumps(asdict(frame)) + "\n")

    # --------------------------------------------------------------- perception

    async def _analyze(self, idx: int, jpeg: bytes, img: np.ndarray) -> None:
        frame = self.frames[idx]
        cache = self.dir / "vision" / f"{idx:05d}.json"
        async with self._sem:
            try:
                if self.cached_vision and cache.exists():
                    view = FrameView.model_validate_json(cache.read_text())
                else:
                    view = await self.vision.analyze_frame(jpeg)
                    cache.write_text(view.model_dump_json())
            except Exception as exc:
                log.error("frame %d analysis failed: %s", idx, exc)
                frame.status = "failed"
                return
        self._ingest_view(frame, view, img)
        with self.metrics.stage("tracking"):
            await self._link(idx)
        await self._capture_feedback(frame, view)
        for key in self.frame_obs.get(idx, []):
            o = self.obs[key]
            if o.kind == "book" and o.spine_text().query_ok():
                self.schedule_identify(o)
        await self.emit_inventory()

    def _ingest_view(self, frame: Frame, view: FrameView, img: np.ndarray) -> None:
        w, h = frame.w, frame.h
        frame.status = "analyzed"
        frame.view_type = view.view_type.value
        frame.issues = [i.value for i in view.issues]
        frame.shelves = [{"box": _px(s.box_2d, w, h), "unit_label": s.unit_label, "row": s.row_from_top}
                         for s in view.shelves if len(s.box_2d) == 4]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keys = []
        for i, s in enumerate(view.spines):
            if len(s.box_2d) != 4:
                continue
            box = _px(s.box_2d, w, h)
            refined = False
            if s.orientation.value == "upright":
                x0, x1, refined = refine_vertical_edges(gray, box)
                box = (x0, box[1], x1, box[3])
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            shelf = next((sh for sh in frame.shelves
                          if sh["box"][0] <= cx <= sh["box"][2] and sh["box"][1] <= cy <= sh["box"][3]), None)
            o = Obs(key=f"{frame.idx:05d}:b{i:03d}", frame=frame.idx, kind="book", box=box,
                    orientation=s.orientation.value, title=s.title_text.strip(), author=s.author_text.strip(),
                    publisher=s.publisher_text.strip(), other=s.other_text.strip(), legibility=s.legibility.value,
                    cut_off=s.cut_off, format=s.format_guess.value, antiquarian=s.antiquarian_cues,
                    row=shelf["row"] if shelf else None, unit_label=shelf["unit_label"] if shelf else "",
                    edge_refined=refined)
            self.obs[o.key] = o
            self.uf.add(o.key)
            keys.append(o.key)
        for i, it in enumerate(view.items):
            if len(it.box_2d) != 4:
                continue
            o = Obs(key=f"{frame.idx:05d}:i{i:03d}", frame=frame.idx, kind="item", box=_px(it.box_2d, w, h),
                    category=it.category.value, description=it.description, material=it.material,
                    brand=it.brand_model_text.strip(), is_artwork=it.is_artwork or it.category.value == "artwork")
            self.obs[o.key] = o
            self.uf.add(o.key)
            keys.append(o.key)
        self.frame_obs[frame.idx] = keys

    async def _link(self, idx: int) -> None:
        """Associate this frame's detections with recent and periodic older analysed frames.

        Homographies run in a worker thread; matching and union-find stay on the event loop,
        so concurrent frame ingests never see half-updated tracks.
        """
        analyzed = sorted(i for i, f in list(self.frames.items()) if f.status == "analyzed" and i != idx)
        before = [i for i in analyzed if i < idx]
        after = [i for i in analyzed if i > idx][:LINK_RECENT]   # frames that finished analysis earlier
        cands = sorted(set(before[-LINK_RECENT:]) | set(before[:-LINK_RECENT][::LINK_STRIDE]) | set(after))
        mine_f = self.features[idx]
        theirs_f = [(j, self.features[j]) for j in cands]
        homs = await asyncio.to_thread(lambda: [(j, *tracker.homography(f, mine_f)) for j, f in theirs_f])
        mine = self.frame_obs.get(idx, [])
        for j, H, inliers in homs:
            if H is None:
                continue
            theirs = self.frame_obs.get(j, [])
            merged = 0
            for kind in ("book", "item"):
                proj = []
                for k in theirs:
                    o = self.obs[k]
                    if o.kind != kind:
                        continue
                    pb = tracker.project_box(H, o.box)
                    if pb:
                        proj.append((k, pb))
                targets = [(k, self.obs[k].box) for k in mine if self.obs[k].kind == kind]
                for ka, kb, _ in tracker.match_boxes(proj, targets):
                    if kind == "book" and self.obs[ka].orientation != self.obs[kb].orientation \
                            and "leaning" not in (self.obs[ka].orientation, self.obs[kb].orientation):
                        continue
                    self.uf.union(ka, kb)
                    merged += 1
            self.links.append({"a": j, "b": idx, "inliers": inliers, "merged": merged})
            with (self.dir / "links.jsonl").open("a") as f:
                f.write(json.dumps(self.links[-1]) + "\n")

    async def _capture_feedback(self, frame: Frame, view: FrameView) -> None:
        books = [self.obs[k] for k in self.frame_obs.get(frame.idx, []) if self.obs[k].kind == "book"]
        unreadable = [b for b in books if b.legibility == "illegible" and not b.cut_off]
        issues = set(frame.issues)
        if len(books) >= 5 and len(unreadable) / len(books) >= 0.4:
            why = "too far away" if "too_far" in issues else ("blurred" if "blur" in issues else "hard to read")
            await self.notice("unreadable", f"CAPTURE QC: {len(unreadable)} of {len(books)} spines in view are {why}. "
                              "Ask them to step closer to this shelf and pan more slowly.", 10, urgent=True)
        if {"cut_off_top", "cut_off_bottom"} & issues and frame.view_type == "shelf_closeup":
            where = "top" if "cut_off_top" in issues else "bottom"
            await self.notice(f"cut_{where}", f"CAPTURE QC: the {where} shelf row is cut off at the frame edge. "
                              f"Ask them to tilt to include the {where} row before moving on.", 12)
        if "occlusion" in issues:
            await self.notice("occlusion", "CAPTURE QC: something is blocking part of the shelf. Ask them to "
                              "capture it from a slightly different angle.", 15)
        for k in self.frame_obs.get(frame.idx, []):
            o = self.obs[k]
            if o.kind == "item" and o.is_artwork:
                root = self.uf.find(k)
                if not any(e["kind"] == "answer" and e.get("track") == root for e in self.events):
                    await self.notice(f"art:{root}", f"ARTWORK SEEN: {o.description}. Ask whether it is an original "
                                      "or a print (it is held for appraisal unless they say it is a print).", 600)

    # ---------------------------------------------------------- identification

    def schedule_identify(self, o: Obs) -> None:
        key = o.text_key()
        if key in self.idents or key in self._ident_tasks:
            return
        self._ident_tasks[key] = self._track(self._identify(key, o.spine_text()))

    async def _identify(self, key: str, spine: SpineText) -> None:
        try:
            cands = await self.catalog.search(spine.title, spine.author)
            ident = resolve(spine, cands)
            if ident.edition_resolved and ident.catalog_height_cm is None:
                gb = next((c for c in cands if c.isbn13 == ident.isbn and c.source == "google_books"), None)
                detail = await self.catalog.google_detail(gb.source_id) if gb else None
                if detail and detail.height_cm:
                    ident.catalog_height_cm, ident.catalog_thickness_cm = detail.height_cm, detail.thickness_cm
                else:
                    ol = await self.catalog.openlibrary_isbn(ident.isbn)
                    if ol and ol.height_cm:
                        ident.catalog_height_cm, ident.catalog_thickness_cm = ol.height_cm, ol.thickness_cm
        except Exception as exc:
            log.warning("identify failed for %s: %s", key, exc)
            ident = Identification(status="unidentified", confidence=0.0, reasons=[f"catalogue lookup failed: {exc}"])
        self.idents[key] = ident
        with (self.dir / "identify.jsonl").open("a") as f:
            f.write(json.dumps({"key": key, **asdict(spine), **asdict(ident)}) + "\n")
        self._ident_tasks.pop(key, None)
        await self.emit_inventory()

    def identification_for(self, keys: list[str]) -> tuple[Identification | None, Obs | None, list[str]]:
        """Best identification across a track's readings; conflicts are reported, not resolved."""
        found: list[tuple[Identification, Obs]] = []
        for k in keys:
            o = self.obs[k]
            ident = self.idents.get(o.text_key())
            if ident and ident.status == "identified":
                found.append((ident, o))
        if not found:
            return None, None, []
        works = {i.work_key for i, _ in found}
        if len(works) > 1:
            names = sorted({i.title for i, _ in found})
            return None, None, [f"frames disagree on this spine: {' / '.join(names)[:120]}"]
        ident, o = max(found, key=lambda p: (p[0].edition_resolved, p[0].confidence))
        return ident, o, []

    # -------------------------------------------------------------- inventory

    def tracks(self, kind: str) -> dict[str, list[str]]:
        groups = self.uf.groups()
        return {root: sorted(keys) for root, keys in groups.items() if self.obs[root].kind == kind}

    def best_obs(self, keys: list[str]) -> Obs:
        def rank(k):
            o = self.obs[k]
            area = (o.box[2] - o.box[0]) * (o.box[3] - o.box[1])
            return (not o.cut_off, LEGIBILITY_RANK.get(o.legibility, 0), area)
        return self.obs[max(keys, key=rank)]

    async def emit_inventory(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._emit_at < 1.0:
            if not self._emit_pending:
                self._emit_pending = True

                async def later():
                    await asyncio.sleep(1.0)
                    self._emit_pending = False
                    await self.emit_inventory(force=True)
                self._track(later())
            return
        self._emit_at = now
        await self._emit({"type": "inventory", "inventory": self.inventory_snapshot()})

    def inventory_snapshot(self) -> dict:
        books = []
        for root, keys in self.tracks("book").items():
            ident, _, conflicts = self.identification_for(keys)
            best = self.best_obs(keys)
            pending = any(self.obs[k].text_key() in self._ident_tasks for k in keys)
            books.append({
                "id": root,
                "status": "identified" if ident else ("checking" if pending else "unidentified"),
                "title": ident.title if ident else "",
                "author": ident.author if ident else "",
                "spine_text": best.title,
                "seen": len(keys),
                "conflict": bool(conflicts),
            })
        items = []
        for root, keys in self.tracks("item").items():
            best = self.best_obs(keys)
            items.append({"id": root, "category": best.category, "description": best.description})
        analyzed = sum(1 for f in self.frames.values() if f.status == "analyzed")
        return {
            "books": books, "items": items,
            "frames": {"received": len(self.frames), "analyzed": analyzed,
                       "rejected": sum(1 for f in self.frames.values() if f.status == "rejected")},
            "locale": asdict(self.locale) if self.locale else None,
            "section": (self.section_at(self.now()) or {}).get("label", ""),
        }

    def progress_for_agent(self) -> dict:
        inv = self.inventory_snapshot()
        books = inv["books"]
        return {
            "books_seen": len(books),
            "books_identified": sum(1 for b in books if b["status"] == "identified"),
            "books_unreadable": sum(1 for b in books if b["status"] == "unidentified"),
            "items_seen": len(inv["items"]),
            "item_categories": sorted({i["category"] for i in inv["items"]}),
            "walls_captured": len(self.sections("wall")),
            "shelf_units_captured": [s["label"] for s in self.sections("shelf_unit")],
            "frames_rejected_for_quality": inv["frames"]["rejected"],
            "note": "Counts are provisional while frames are still being analysed.",
        }

    # ------------------------------------------------------------ corrections

    def apply_scope(self, t: float, scope: str) -> list[str]:
        """Which tracks a spoken correction refers to: what was on camera when it was said."""
        window = [f for f in self.frames.values() if f.status == "analyzed" and t - 6 <= f.t <= t + 1]
        if not window:
            window = sorted((f for f in self.frames.values() if f.status == "analyzed" and f.t <= t + 1),
                            key=lambda f: f.t)[-1:]
        if not window:
            return []
        if scope == "one_book":
            f = max(window, key=lambda f: f.t)
            cands = [self.obs[k] for k in self.frame_obs.get(f.idx, []) if self.obs[k].kind == "book"]
            if not cands:
                return []
            cx, cy = f.w / 2, f.h / 2
            o = min(cands, key=lambda o: ((o.box[0] + o.box[2]) / 2 - cx) ** 2 + ((o.box[1] + o.box[3]) / 2 - cy) ** 2)
            return [self.uf.find(o.key)]
        if scope == "artwork":
            arts = [(f.t, self.obs[k]) for f in sorted(self.frames.values(), key=lambda f: f.t)
                    if f.status == "analyzed" and f.t <= t + 2 for k in self.frame_obs.get(f.idx, [])
                    if self.obs[k].kind == "item" and self.obs[k].is_artwork]
            return [self.uf.find(arts[-1][1].key)] if arts else []
        # shelf: every book on the shelf row at the centre of the frames in the window
        roots = set()
        for f in window:
            cy = f.h / 2
            rows = [s for s in f.shelves if s["box"][1] <= cy <= s["box"][3]]
            for k in self.frame_obs.get(f.idx, []):
                o = self.obs[k]
                if o.kind != "book":
                    continue
                if rows and not any(s["box"][1] <= (o.box[1] + o.box[3]) / 2 <= s["box"][3] for s in rows):
                    continue
                roots.add(self.uf.find(k))
        return sorted(roots)

    def correction(self, kind: str, details: str, t: float | None = None) -> dict:
        t = self.now() if t is None else t
        scope = {"exclude_shelf": "shelf", "exclude_book": "one_book", "first_edition": "one_book",
                 "signed": "one_book", "rare": "one_book", "condition": "one_book",
                 "is_print": "artwork", "is_original": "artwork"}.get(kind, "one_book")
        targets = self.apply_scope(t, scope)
        if kind in ("is_print", "is_original"):
            for root in targets:
                self.log_event("answer", t=t, track=root, answer=("print" if kind == "is_print" else "original") +
                               (f": {details}" if details else ""))
            return {"applied_to": targets, "scope": scope}
        # Keys, not roots: roots can change as tracks merge; any key re-finds its track.
        ev = self.log_event("correction", t=t, correction=kind, details=details, targets=targets, scope=scope)
        return {"applied_to": ev["targets"], "scope": scope}

    # --------------------------------------------------------------- shutdown

    async def drain(self, timeout: float = 150) -> None:
        deadline = time.monotonic() + timeout
        while self._tasks and time.monotonic() < deadline:
            pending = [t for t in self._tasks if not t.done()]
            if not pending:
                break
            await asyncio.wait(pending, timeout=max(0.1, deadline - time.monotonic()))
