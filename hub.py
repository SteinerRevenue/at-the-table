"""At The Table: offline group captions for deaf and hard-of-hearing people.

Run this on a laptop. Everyone at the table opens the printed address on their
phone. Each phone is a microphone for the person holding it; the deaf or
hard-of-hearing person opens the captions view. Nothing leaves the local network.

    python hub.py            # https://<laptop-ip>:8443
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import ssl
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from aiohttp import web, WSMsgType, ClientSession, ClientTimeout

HERE = Path(__file__).parent
RATE = 16000
FRAME = 1600                 # 100 ms per frame
BIN = 0.1                    # seconds per arbitration bin
COLORS = ["#2563eb", "#c2410c", "#15803d", "#7c3aed", "#be185d", "#0f766e", "#a16207", "#475569"]


@dataclass
class Device:
    name: str
    color: str
    noise: float = 0.004               # running noise floor (RMS)
    in_speech: bool = False
    silence_frames: int = 0
    seg_frames: list = field(default_factory=list)   # (bin, pcm float32, rms)
    rms_by_bin: dict = field(default_factory=dict)   # bin -> rms (recent history)


class Hub:
    def __init__(self, model_size: str, min_speech: float, max_seg: float, silence: float, ollama: str):
        self.devices: dict[str, Device] = {}
        self.viewers: set[web.WebSocketResponse] = set()
        self.transcript: list[dict] = []
        self.min_speech = int(min_speech / BIN)
        self.max_seg = int(max_seg / BIN)
        self.silence = int(silence / BIN)
        self.ollama = ollama
        self.lock = asyncio.Lock()
        from faster_whisper import WhisperModel
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    # ---------- audio in ----------
    def add_device(self, name: str) -> Device:
        base, n = name.strip()[:24] or "Guest", 2
        while name in self.devices:
            name, n = f"{base} {n}", n + 1
        d = Device(name=name, color=COLORS[len(self.devices) % len(COLORS)])
        self.devices[name] = d
        return d

    async def on_frame(self, d: Device, pcm: np.ndarray, b: int):
        rms = float(np.sqrt(np.mean(pcm ** 2)) + 1e-9)
        d.rms_by_bin[b] = rms
        for old in [k for k in d.rms_by_bin if k < b - 600]:
            del d.rms_by_bin[old]
        speech = rms > max(d.noise * 3.0, 0.01)
        if not speech:
            d.noise = 0.95 * d.noise + 0.05 * rms
        if speech:
            d.in_speech, d.silence_frames = True, 0
            d.seg_frames.append((b, pcm, rms))
        elif d.in_speech:
            d.silence_frames += 1
            d.seg_frames.append((b, pcm, rms))
            if d.silence_frames >= self.silence:
                await self.close_segment(d)
        if d.in_speech and len(d.seg_frames) >= self.max_seg:
            await self.close_segment(d)

    async def close_segment(self, d: Device):
        frames, d.seg_frames, d.in_speech, d.silence_frames = d.seg_frames, [], False, 0
        voiced = [f for f in frames if f[2] > max(d.noise * 3.0, 0.01)]
        if len(voiced) < self.min_speech:
            return
        # Cross-talk arbitration: every phone hears everyone. Keep the segment only
        # where this phone is the loudest for most voiced frames, so the speaker is
        # the person holding it. Other phones' copies of the same voice are dropped.
        await asyncio.sleep(0.25)          # let other phones' frames for these bins arrive
        wins = 0
        for b, _, rms in voiced:
            others = [o.rms_by_bin.get(b, 0.0) for o in self.devices.values() if o is not d]
            if not others or rms >= max(others) * 0.9:
                wins += 1
        if os.environ.get("TABLE_NO_ARBITRATION") != "1" and wins / len(voiced) < 0.5:
            return
        audio = np.concatenate([f[1] for f in frames])
        t0 = frames[0][0] * BIN
        async with self.lock:
            text = await asyncio.to_thread(self.transcribe, audio)
        if not text:
            return
        line = {"speaker": d.name, "color": d.color, "text": text, "t": t0}
        self.transcript.append(line)
        await self.broadcast({"type": "caption", **line})

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio, language="en", beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        if text.lower().strip(" .!?") in {"", "you", "thank you", "thanks for watching"}:
            return ""
        return text

    async def broadcast(self, msg: dict):
        dead = []
        for ws in self.viewers:
            try:
                await ws.send_str(json.dumps(msg))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.viewers.discard(ws)

    # ---------- assistant ----------
    async def missed(self, seconds: float) -> str:
        if not self.transcript:
            return "Nothing has been said yet."
        cutoff = self.transcript[-1]["t"] - seconds
        lines = [l for l in self.transcript if l["t"] >= cutoff]
        convo = "\n".join(f'{l["speaker"]}: {l["text"]}' for l in lines)
        if self.ollama:
            try:
                prompt = ("You help a deaf person at a table catch up. In 2 or 3 short plain sentences, "
                          "say what was just discussed and who said what. Conversation:\n" + convo)
                async with ClientSession(timeout=ClientTimeout(total=60)) as s:
                    async with s.post(f"{self.ollama}/api/generate",
                                      json={"model": os.environ.get("TABLE_MODEL", "llama3.2:3b"),
                                            "prompt": prompt, "stream": False}) as r:
                        return (await r.json())["response"].strip()
            except Exception:
                pass
        # No local model: show the last lines, newest last.
        return convo


# ---------- web ----------
def make_app(hub: Hub) -> web.Application:
    app = web.Application()

    async def mic_ws(request):
        ws = web.WebSocketResponse(max_msg_size=1 << 20)
        await ws.prepare(request)
        d = hub.add_device(request.query.get("name", "Guest"))
        await ws.send_str(json.dumps({"type": "joined", "name": d.name, "color": d.color}))
        await hub.broadcast({"type": "people", "people": [[n, x.color] for n, x in hub.devices.items()]})
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    data = msg.data
                    if len(data) > 8 and data[:4] == b"TEST":      # test harness: explicit bin index
                        b = int.from_bytes(data[4:8], "little")
                        data = data[8:]
                    else:
                        b = int(time.monotonic() / BIN)
                    pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    for i in range(0, len(pcm), FRAME):
                        await hub.on_frame(d, pcm[i:i + FRAME], b + i // FRAME)
        finally:
            if d.seg_frames:
                await hub.close_segment(d)
            hub.devices.pop(d.name, None)
            await hub.broadcast({"type": "people", "people": [[n, x.color] for n, x in hub.devices.items()]})
        return ws

    async def view_ws(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        hub.viewers.add(ws)
        await ws.send_str(json.dumps({"type": "history", "lines": hub.transcript[-200:],
                                      "people": [[n, x.color] for n, x in hub.devices.items()]}))
        try:
            async for _ in ws:
                pass
        finally:
            hub.viewers.discard(ws)
        return ws

    async def missed(request):
        secs = float(request.query.get("seconds", "120"))
        return web.json_response({"answer": await hub.missed(secs)})

    async def transcript(_):
        return web.json_response(hub.transcript)

    app.router.add_get("/", await_page("index.html"))
    app.router.add_get("/speak", await_page("speak.html"))
    app.router.add_get("/captions", await_page("captions.html"))
    app.router.add_get("/ws/mic", mic_ws)
    app.router.add_get("/ws/view", view_ws)
    app.router.add_get("/api/missed", missed)
    app.router.add_get("/api/transcript", transcript)
    return app


def await_page(name):
    async def h(_):
        return web.FileResponse(HERE / "static" / name)
    return h


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def ssl_ctx(ip: str) -> ssl.SSLContext:
    # Phones only allow microphone access over HTTPS, so the hub makes its own
    # certificate. Each phone shows a one-time warning to accept it.
    cert, key = HERE / "cert.pem", HERE / "key.pem"
    if not cert.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-keyout", str(key), "-out", str(cert), "-subj", "/CN=at-the-table",
                        "-addext", f"subjectAltName=IP:{ip},DNS:localhost"], check=True,
                       capture_output=True)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--http", action="store_true", help="plain HTTP (testing only)")
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", ""),
                    help="local Ollama URL for the catch-up assistant, e.g. http://127.0.0.1:11434")
    a = ap.parse_args()
    hub = Hub(a.model, min_speech=0.4, max_seg=10.0, silence=0.7, ollama=a.ollama)
    ip = lan_ip()
    scheme = "http" if a.http else "https"
    print(f"\nAt The Table is running. On each phone open:  {scheme}://{ip}:{a.port}\n")
    web.run_app(make_app(hub), port=a.port, ssl_context=None if a.http else ssl_ctx(ip), print=None)


if __name__ == "__main__":
    main()
