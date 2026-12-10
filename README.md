# At The Table (prototype)

Offline live captions for group conversations, for deaf and hard-of-hearing people.

![Captions screen](docs/captions_demo.png)

Everyone at the table opens a web page on their own phone. Each phone becomes the microphone for the person holding it. The person who wants captions opens the captions view and sees who said what, live. Speech recognition runs on a laptop on the same Wi-Fi. Nothing is sent to the internet and nothing is saved after the hub stops.

## Run it

```
pip install aiohttp faster-whisper numpy
python hub.py
```

Open the printed address on each phone. Phones only allow the microphone over HTTPS, so the hub makes its own certificate; accept the one-time warning on each phone.

- "I'm talking": the phone listens for its owner.
- "I want to read the captions": live captions, larger or smaller text, "What did I miss?", and type-to-speak (the phone reads your typed reply aloud).
- Optional: run a local model with Ollama and start the hub with `--ollama http://127.0.0.1:11434` so "What did I miss?" gives a short summary instead of the recent lines.

## How it avoids double captions

Every phone hears everyone. For each stretch of speech the hub compares loudness across all phones, 100 ms at a time, and keeps the caption only from the phone that is loudest for most of it, which is the phone in front of the speaker. Copies picked up by the other phones are dropped.

## Simulated test

`test/sim_table.py` builds a three-person conversation with synthetic voices, gives each phone its owner's voice plus the others at lower volume, streams all three phones to the hub, and scores the result.

| Setup | Lines | Captioned | Right speaker | Duplicate captions |
|---|---|---|---|---|
| Cross-talk at 35% volume, no arbitration | 6 | 6 | 4 | 11 |
| Cross-talk at 35% volume | 6 | 6 | 6 | 0 |
| Cross-talk at 70% volume | 6 | 6 | 6 | 0 |
| Two people talking over each other | 6 | 5 | 4 | 0 |

Word errors in the test come mostly from the robotic synthetic voices.

Licence: MIT.
