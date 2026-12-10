"""Simulated dinner table: three people, three phones, every phone hears everyone.

Builds each phone's audio (its owner's voice loud, the others quieter and slightly
delayed, plus room noise), streams all three to the hub in lockstep, and checks
that each line is captioned once and credited to the right person.
"""
import asyncio, json, subprocess, sys, tempfile, difflib, wave
import numpy as np
import aiohttp

RATE, FRAME = 16000, 1600
SCRIPT = [
    ("Maria", "en-us+f3", "So are we still doing the Italy trip in March?"),
    ("Tom", "en-gb", "I think so, but flights from here are really expensive right now."),
    ("Ana", "en-us+f4", "What if we fly into Milan instead of Rome and take the train down?"),
    ("Maria", "en-us+f3", "That could work. The train is about three hours."),
    ("Tom", "en-gb", "Okay, I will check prices tonight and send them to the group."),
    ("Ana", "en-us+f4", "Great. Let's decide by Friday so we do not lose the hotel."),
]
PEOPLE = ["Maria", "Tom", "Ana"]


def say(text, voice):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["espeak-ng", "-v", voice, "-s", "155", "-w", f.name, text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "quiet", "-i", f.name, "-ar", str(RATE), "-ac", "1",
                        f.name + ".16k.wav"], check=True)
        with wave.open(f.name + ".16k.wav") as w:
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return a / (np.abs(a).max() + 1e-9) * 0.5


def build(crosstalk, overlap_last=False):
    rng = np.random.default_rng(0)
    clips, t, timeline = [], int(0.5 * RATE), []
    for i, (who, voice, text) in enumerate(SCRIPT):
        a = say(text, voice)
        start = t
        if overlap_last and i == len(SCRIPT) - 1:
            start = timeline[-1][1] + int(0.6 * RATE)      # Ana talks over Tom
        timeline.append((who, start, a, text))
        t = max(t, start + len(a)) + int(0.6 * RATE)
    n = t + RATE
    n = (n // FRAME + 1) * FRAME
    streams = {}
    for p in PEOPLE:
        s = rng.normal(0, 0.003, n).astype(np.float32)
        for who, start, a, _ in timeline:
            if who == p:
                s[start:start + len(a)] += a
            else:
                d = int(0.004 * RATE)                       # sound travels to the other phone
                s[start + d:start + d + len(a)] += a * crosstalk
        streams[p] = np.clip(s, -1, 1)
    return streams, timeline


async def run(url, crosstalk, overlap):
    streams, timeline = build(crosstalk, overlap)
    async with aiohttp.ClientSession() as s:
        await s.get(url + "/api/transcript")
        wss = {p: await s.ws_connect(url.replace("http", "ws") + f"/ws/mic?name={p}") for p in PEOPLE}
        for w in wss.values():
            await w.receive()
        n = len(next(iter(streams.values())))
        for i, k in enumerate(range(0, n, FRAME)):
            for p, w in wss.items():
                pcm = (streams[p][k:k + FRAME] * 32767).astype(np.int16).tobytes()
                await w.send_bytes(b"TEST" + (100000 + i).to_bytes(4, "little") + pcm)
            await asyncio.sleep(0.02)                         # about 5x real time
        await asyncio.sleep(3)
        for w in wss.values():
            await w.close()
        await asyncio.sleep(4)
        got = await (await s.get(url + "/api/transcript")).json()
    return got, timeline


def score(got, timeline):
    want = [(w, t) for w, _, _, t in timeline]
    used, right, dup = set(), 0, 0
    for g in got:
        best, bi = 0, None
        for i, (w, t) in enumerate(want):
            r = difflib.SequenceMatcher(None, g["text"].lower(), t.lower()).ratio()
            if r > best:
                best, bi = r, i
        if bi is None or best < 0.5:
            dup += 1; continue
        if bi in used:
            dup += 1; continue
        used.add(bi)
        right += want[bi][0] == g["speaker"]
    return len(want), len(used), right, dup


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
    ct = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
    ov = len(sys.argv) > 3 and sys.argv[3] == "overlap"
    got, tl = asyncio.run(run(url, ct, ov))
    for g in got:
        print(f'{g["speaker"]:6} | {g["text"]}')
    total, found, right, dup = score(got, tl)
    print(json.dumps({"lines": total, "captioned": found, "right_speaker": right, "duplicates_or_junk": dup}))
