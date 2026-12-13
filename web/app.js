// Sweep client: camera + mic in, agent voice out, keyframes to the pipeline.
const $ = (id) => document.getElementById(id);
const KEYFRAME_MS = 700;      // full-resolution frames for the pipeline
const PREVIEW_MS = 1000;      // low-resolution frames the live agent watches
const MAX_UPLOADS_IN_FLIGHT = 3;

let sweepId = null, ws = null, stream = null, t0 = 0, ended = false;
let audioIn = null, audioOut = null, playHead = 0, playing = [];
let timers = [], inflight = 0, recorder = null, chunks = [];

async function init() {
  const h = await fetch("/api/health").then((r) => r.json()).catch(() => null);
  const sel = $("country");
  (h?.countries || ["GB", "US"]).forEach((c) => sel.add(new Option(c, c)));
  sel.value = "GB";
  $("status").textContent = h ? `vision ${h.vision_model} · prices: ${h.price_providers.join(", ") || "none configured"}` : "server unreachable";
}

function setStatus(s) { $("status").textContent = s; }

function alertToast(text) {
  const d = document.createElement("div");
  d.className = "alert";
  d.textContent = text.replace(/^CAPTURE QC:\s*/, "").replace(/^ARTWORK SEEN:\s*/, "Artwork: ");
  $("alerts").prepend(d);
  setTimeout(() => { d.style.opacity = 0; setTimeout(() => d.remove(), 600); }, 6000);
}

const turns = { you: null, agent: null };
function transcript(speaker, text) {
  if (!turns[speaker]) {
    turns[speaker] = document.createElement("p");
    turns[speaker].className = speaker;
    $("transcript").prepend(turns[speaker]);
  }
  turns[speaker].textContent = (speaker === "agent" ? "Agent: " : "You: ") + text;
}

function renderInventory(inv) {
  const books = inv.books || [];
  const ident = books.filter((b) => b.status === "identified").length;
  $("counts").innerHTML = `<div><b>${books.length}</b>spines</div><div><b>${ident}</b>identified</div><div><b>${(inv.items || []).length}</b>items</div>`;
  $("section").textContent = inv.section ? `· ${inv.section}` : "";
  $("books").innerHTML = books.slice().reverse().map((b) =>
    `<li><span class="st ${b.status}"></span>${esc(b.title ? `${b.title} — ${b.author}` : (b.spine_text ? `“${b.spine_text}” (checking)` : "unreadable spine"))}</li>`).join("");
  $("items").innerHTML = (inv.items || []).map((i) => `<li>${esc(i.category)}: ${esc(i.description)}</li>`).join("");
  if (inv.locale) setStatus(`sweep ${sweepId} · ${inv.locale.country} ${inv.locale.currency} · frames ${inv.frames.analyzed}/${inv.frames.received}`);
}
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------ audio

const WORKLET = `class Cap extends AudioWorkletProcessor{process(i){if(i[0][0])this.port.postMessage(i[0][0].slice());return true}}registerProcessor("cap",Cap)`;

async function startMic() {
  audioIn = new AudioContext();
  const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
  await audioIn.audioWorklet.addModule(url);
  const src = audioIn.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
  const node = new AudioWorkletNode(audioIn, "cap");
  let buf = [];
  node.port.onmessage = (e) => {
    buf.push(e.data);
    if (buf.length >= 32) { // ~85 ms at 48 kHz
      const pcm = toPcm16(concat(buf), audioIn.sampleRate, 16000);
      buf = [];
      send({ type: "audio", data: b64(pcm.buffer) });
    }
  };
  src.connect(node);
  audioOut = new AudioContext({ sampleRate: 24000 });
}

function concat(arrs) { const n = arrs.reduce((a, b) => a + b.length, 0); const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; }
function toPcm16(f32, from, to) {
  const ratio = from / to, n = Math.floor(f32.length / ratio), out = new Int16Array(n);
  for (let i = 0; i < n; i++) { const s = Math.max(-1, Math.min(1, f32[Math.floor(i * ratio)])); out[i] = s < 0 ? s * 0x8000 : s * 0x7fff; }
  return out;
}
function b64(buf) { let s = ""; const b = new Uint8Array(buf); for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000)); return btoa(s); }

function playPcm(base64) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const pcm = new Int16Array(bytes.buffer);
  const buf = audioOut.createBuffer(1, pcm.length, 24000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = audioOut.createBufferSource();
  src.buffer = buf; src.connect(audioOut.destination);
  playHead = Math.max(playHead, audioOut.currentTime + 0.02);
  src.start(playHead); playHead += buf.duration;
  playing.push(src); src.onended = () => { playing = playing.filter((p) => p !== src); };
}
function stopPlayback() { playing.forEach((p) => { try { p.stop(); } catch {} }); playing = []; playHead = 0; }

// ------------------------------------------------------------------ video

function grab(canvas, width, quality) {
  const v = $("video");
  if (!v.videoWidth) return null;
  const scale = width ? Math.min(1, width / v.videoWidth) : 1;
  canvas.width = Math.round(v.videoWidth * scale); canvas.height = Math.round(v.videoHeight * scale);
  canvas.getContext("2d").drawImage(v, 0, 0, canvas.width, canvas.height);
  return new Promise((res) => canvas.toBlob(res, "image/jpeg", quality));
}

async function sendPreview() {
  const blob = await grab($("preview"), 768, 0.6);
  if (blob) send({ type: "video", data: b64(await blob.arrayBuffer()) });
}

async function sendKeyframe() {
  if (ended || inflight >= MAX_UPLOADS_IN_FLIGHT) return;
  const t = (performance.now() - t0) / 1000;
  const blob = await grab($("full"), 0, 0.88);
  if (!blob) return;
  inflight++;
  const fd = new FormData();
  fd.append("t", t.toFixed(2)); fd.append("file", blob, "f.jpg");
  fetch(`/api/sweeps/${sweepId}/frames`, { method: "POST", body: fd }).catch(() => {}).finally(() => inflight--);
}

// ------------------------------------------------------------------ socket

function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/live?sweep_id=${sweepId}`);
  ws.onopen = () => send({ type: "device", device: deviceString() });
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "audio") playPcm(m.data);
    else if (m.type === "interrupted") stopPlayback();
    else if (m.type === "transcript") transcript(m.speaker, m.text);
    else if (m.type === "turn_complete") { turns.you = null; turns.agent = null; }
    else if (m.type === "inventory") renderInventory(m.inventory);
    else if (m.type === "capture_alert") alertToast(m.text);
    else if (m.type === "finalizing") { stopCapture(); setStatus("finishing: identifying, measuring, pricing…"); }
    else if (m.type === "packet") showPacket();
    else if (m.type === "error") alertToast(m.message);
    else if (m.type === "reconnect") { ws.close(); }
  };
  // Reconnect (the server resumes the Live session) until the packet has been read back.
  ws.onclose = () => { if (sweepId && $("packet").hidden) setTimeout(connect, 1000); };
}

function deviceString() {
  const s = stream?.getVideoTracks()[0]?.getSettings() || {};
  return `${navigator.userAgent} | camera ${s.width}x${s.height}@${s.frameRate || "?"}fps`;
}

async function start() {
  $("start").disabled = true;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true },
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
  });
  $("video").srcObject = stream;
  const r = await fetch("/api/sweeps", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ country: $("country").value, device: navigator.userAgent }) }).then((r) => r.json());
  sweepId = r.sweep_id;
  t0 = performance.now();
  await startMic();
  connect();
  timers.push(setInterval(sendKeyframe, KEYFRAME_MS), setInterval(sendPreview, PREVIEW_MS));
  try {
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.start(1000);
  } catch { recorder = null; }
  $("finish").disabled = false;
  setStatus(`sweep ${sweepId}`);
}

function stopCapture() {
  if (ended) return;
  ended = true;
  timers.forEach(clearInterval); timers = [];
  $("finish").disabled = true;
  if (recorder && recorder.state !== "inactive") {
    recorder.onstop = () => {
      const fd = new FormData();
      fd.append("file", new Blob(chunks, { type: recorder.mimeType || "video/webm" }), "sweep.webm");
      fetch(`/api/sweeps/${sweepId}/video`, { method: "POST", body: fd });
    };
    recorder.stop();
  }
}

async function finish() {
  if (ws && ws.readyState === 1) {
    send({ type: "text", text: "[The policyholder pressed Finish. Call end_sweep now.]" });
  } else {
    stopCapture();
    await fetch(`/api/sweeps/${sweepId}/end`, { method: "POST" });
    showPacket();
  }
}

function showPacket() {
  const p = $("packet");
  p.hidden = false;
  const base = `/sweeps/${sweepId}`;
  p.innerHTML = `<b>Claim packet ready.</b><br><a href="${base}/report.html" target="_blank">Report</a><a href="${base}/claim_packet.json" target="_blank">claim_packet.json</a><a href="/api/sweeps/${sweepId}/download">Download all</a>`;
  setStatus(`sweep ${sweepId} · packet ready`);
}

$("start").onclick = () => start().catch((e) => { alertToast(`Could not start: ${e.message}`); $("start").disabled = false; });
$("finish").onclick = finish;
$("textform").onsubmit = (e) => { e.preventDefault(); const v = $("text").value.trim(); if (v) { send({ type: "text", text: v }); transcript("you", v); turns.you = null; $("text").value = ""; } };
init();
