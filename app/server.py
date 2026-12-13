"""HTTP + WebSocket server.

Browser -> /api/sweeps/{id}/frames : full-resolution keyframes (pipeline input)
Browser <-> /ws/live               : mic audio, 1 fps preview frames, agent voice,
                                     transcripts, live inventory and capture alerts
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import time
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, settings
from .finalize import finalize
from .genai_client import live_model_name, make_live_client
from .live import build_config, summary_for_voice
from .locales import LOCALES
from .sweep import Sweep

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")

app = FastAPI(title="Library contents claim agent")
sweeps: dict[str, Sweep] = {}
finalizing: dict[str, asyncio.Task] = {}
settings.data_dir.mkdir(parents=True, exist_ok=True)


def get_sweep(sweep_id: str) -> Sweep:
    s = sweeps.get(sweep_id)
    if not s:
        raise HTTPException(404, "unknown sweep")
    return s


@app.get("/api/health")
def health():
    from .pricing.engine import Pricer
    from .metrics import Metrics
    return {
        "google_api_key": bool(settings.google_api_key),
        "live_model": settings.live_model, "gemini_backend": "vertex" if settings.use_vertex else "ai_studio", "vision_model": settings.vision_model,
        "price_providers": Pricer(Metrics()).providers_available(),
        "countries": sorted(LOCALES),
    }


@app.post("/api/sweeps")
async def create_sweep(payload: dict | None = None):
    payload = payload or {}
    s = Sweep()
    s.device = str(payload.get("device", ""))[:300]
    if payload.get("country"):
        s.set_locale(payload["country"])
        s.locale_confirmed = False   # a UI default is not the policyholder's confirmation
    sweeps[s.id] = s
    s.log_event("start", device=s.device)
    return {"sweep_id": s.id}


@app.post("/api/sweeps/{sweep_id}/frames")
async def upload_frame(sweep_id: str, t: float = Form(...), file: UploadFile = File(...)):
    s = get_sweep(sweep_id)
    if s.ended:
        return {"accepted": False, "reason": "sweep ended"}
    data = await file.read()
    if not data.startswith(b"\xff\xd8") or len(data) > 6_000_000:
        raise HTTPException(400, "expected a JPEG under 6 MB")
    frame = await s.add_frame(data, t)
    return {"accepted": True, "idx": frame.idx, "status": frame.status, "quality": frame.quality}


@app.post("/api/sweeps/{sweep_id}/video")
async def upload_video(sweep_id: str, file: UploadFile = File(...)):
    s = get_sweep(sweep_id)
    with (s.dir / "sweep.webm").open("wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    return {"saved": True}


@app.post("/api/sweeps/{sweep_id}/correction")
async def text_correction(sweep_id: str, payload: dict):
    s = get_sweep(sweep_id)
    return s.correction(payload.get("kind", "other"), payload.get("details", ""), payload.get("t"))


async def start_finalize(s: Sweep) -> asyncio.Task:
    if s.id not in finalizing:
        s.log_event("end")

        async def run():
            packet = await finalize(s)
            if s.on_event:
                await s.on_event({"type": "packet", "sweep_id": s.id, "summary": summary_for_voice(packet)})
            return packet
        finalizing[s.id] = asyncio.create_task(run())
    return finalizing[s.id]


@app.post("/api/sweeps/{sweep_id}/end")
async def end_sweep(sweep_id: str):
    s = get_sweep(sweep_id)
    packet = await asyncio.shield(await start_finalize(s))
    return {"summary": summary_for_voice(packet)}


@app.get("/api/sweeps/{sweep_id}/packet")
def packet_json(sweep_id: str):
    path = settings.data_dir / sweep_id / "claim_packet.json"
    if not path.exists():
        raise HTTPException(404, "packet not ready")
    return FileResponse(path, media_type="application/json")


@app.get("/api/sweeps/{sweep_id}/download")
def download(sweep_id: str):
    base = settings.data_dir / sweep_id
    if not (base / "claim_packet.json").exists():
        raise HTTPException(404, "packet not ready")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in base.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(base))
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="claim_{sweep_id}.zip"'})


# ----------------------------------------------------------------- live bridge

@app.websocket("/ws/live")
async def live(ws: WebSocket):
    sweep_id = ws.query_params.get("sweep_id", "")
    s = sweeps.get(sweep_id)
    await ws.accept()
    if not s:
        await ws.send_json({"type": "error", "message": "unknown sweep"})
        await ws.close()
        return
    from google import genai
    from google.genai import types

    send_lock = asyncio.Lock()

    async def send(payload: dict):
        async with send_lock:
            with contextlib.suppress(Exception):
                await ws.send_json(payload)

    s.on_event = send
    if not settings.google_api_key:
        await send({"type": "error", "message": "GOOGLE_API_KEY is not set on the server"})
        await ws.close()
        return
    client = make_live_client()
    handle = getattr(s, "resume_handle", None)
    tasks: set[asyncio.Task] = set()
    transcript = {"user": "", "agent": ""}

    def keep(t: asyncio.Task):
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    try:
        async with client.aio.live.connect(model=live_model_name(), config=build_config(handle)) as session:
            async def notice(text: str, urgent: bool):
                with contextlib.suppress(Exception):
                    await session.send_realtime_input(text=f"[{text}]")
            s.on_notice = notice
            await send({"type": "ready", "sweep_id": s.id, "resumed": bool(handle)})
            await send({"type": "inventory", "inventory": s.inventory_snapshot()})
            if not handle:
                await session.send_realtime_input(text="[The policyholder has opened the app. Greet them now.]")

            async def run_tool(fc):
                name, args = fc.name, dict(fc.args or {})
                started = time.monotonic()
                scheduling = None
                try:
                    if name == "set_locale":
                        loc = s.set_locale(str(args.get("country", "")))
                        result = ({"country": loc.country, "currency": loc.currency, "name": loc.name} if loc else
                                  {"error": "unsupported country", "supported": sorted(LOCALES)})
                        await send({"type": "inventory", "inventory": s.inventory_snapshot()})
                    elif name == "mark_section":
                        ev = s.log_event("section", section_kind=args.get("kind", "other"), label=args.get("label", ""))
                        result = {"ok": True, "section": ev["label"], "at_s": ev["t"]}
                        await send({"type": "section", "section": ev})
                    elif name == "record_correction":
                        result = s.correction(str(args.get("kind", "other")), str(args.get("details", "")))
                        result["ok"] = True
                        await send({"type": "correction", "kind": args.get("kind"), "details": args.get("details", ""),
                                    "applied_to": len(result["applied_to"])})
                    elif name == "get_progress":
                        result = s.progress_for_agent()
                    elif name == "end_sweep":
                        await send({"type": "finalizing"})
                        packet = await asyncio.shield(await start_finalize(s))
                        result = summary_for_voice(packet)
                        scheduling = types.FunctionResponseScheduling.INTERRUPT
                    else:
                        result = {"error": f"unknown tool {name}"}
                except Exception as exc:
                    log.exception("tool %s failed", name)
                    result = {"error": f"{name} failed: {exc}"}
                await send({"type": "tool", "name": name, "args": args, "result": result,
                            "ms": int((time.monotonic() - started) * 1000)})
                await session.send_tool_response(function_responses=[types.FunctionResponse(
                    id=fc.id, name=name, response=result, scheduling=scheduling)])

            async def from_browser():
                while True:
                    msg = json.loads(await ws.receive_text())
                    kind = msg.get("type")
                    if kind == "audio":
                        await session.send_realtime_input(audio=types.Blob(
                            data=base64.b64decode(msg["data"]), mime_type="audio/pcm;rate=16000"))
                    elif kind == "video":
                        data = base64.b64decode(msg["data"])
                        if data.startswith(b"\xff\xd8"):
                            await session.send_realtime_input(video=types.Blob(data=data, mime_type="image/jpeg"))
                    elif kind == "text":
                        await session.send_realtime_input(text=str(msg.get("text", ""))[:2000])
                    elif kind == "device":
                        s.device = str(msg.get("device", ""))[:300]
                    elif kind == "close":
                        return

            async def from_gemini():
                while True:
                    async for resp in session.receive():
                        if resp.usage_metadata:
                            s.metrics.add_live_usage(resp.usage_metadata)
                        if resp.session_resumption_update and resp.session_resumption_update.resumable:
                            s.resume_handle = resp.session_resumption_update.new_handle
                        if resp.go_away:
                            await send({"type": "reconnect"})
                        if resp.tool_call:
                            for fc in resp.tool_call.function_calls or []:
                                keep(asyncio.create_task(run_tool(fc)))
                        sc = resp.server_content
                        if not sc:
                            continue
                        if sc.interrupted:
                            await send({"type": "interrupted"})
                        if sc.input_transcription and sc.input_transcription.text:
                            transcript["user"] += sc.input_transcription.text
                            await send({"type": "transcript", "speaker": "you", "text": transcript["user"]})
                        if sc.output_transcription and sc.output_transcription.text:
                            if transcript["user"]:
                                s.log_event("utterance", speaker="user", text=transcript["user"])
                                transcript["user"] = ""
                            transcript["agent"] += sc.output_transcription.text
                            await send({"type": "transcript", "speaker": "agent", "text": transcript["agent"]})
                        if sc.model_turn:
                            for part in sc.model_turn.parts or []:
                                if part.inline_data and (part.inline_data.mime_type or "").startswith("audio/pcm"):
                                    await send({"type": "audio", "data": base64.b64encode(part.inline_data.data).decode()})
                        if sc.turn_complete:
                            if transcript["agent"]:
                                s.log_event("utterance", speaker="agent", text=transcript["agent"])
                            transcript["agent"] = ""
                            await send({"type": "turn_complete"})

            pair = [asyncio.create_task(from_browser()), asyncio.create_task(from_gemini())]
            done, pending = await asyncio.wait(pair, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                t.result()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.exception("live session failed")
        await send({"type": "error", "message": f"Live connection ended: {exc}. Reconnecting resumes the sweep."})
    finally:
        s.on_notice = None
        for t in list(tasks):
            if not t.done():
                # Finalisation keeps running server-side; only cancel chat-bound tools.
                t.cancel()
        with contextlib.suppress(Exception):
            await ws.close()


app.mount("/sweeps", StaticFiles(directory=settings.data_dir), name="sweeps")
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
