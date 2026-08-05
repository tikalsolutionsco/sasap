# Traslate

**Real-time Spanish ↔ English speech translation that runs entirely on your CPU.**
No cloud, no API keys, no per-minute cost, no internet.

You speak Spanish into your microphone; English comes out of a virtual audio
cable (into Zoom/Meet/Teams) or your speakers. Optionally bidirectional: it
also captures what the other person says and translates it back to Spanish.

[Español](README.es.md) · [Roadmap](ROADMAP.md)

![Live view](docs/img/live.png)

---

## Why this exists

Most real-time translators send your audio to a cloud API. That means a
subscription, a network round-trip, and your conversations leaving your
machine. This one runs four small models locally and gets **~1 second of
perceived latency on a 15 W laptop CPU** — a 2018 i7-8550U with 4 physical
cores.

Every number in this README was measured on that machine. Nothing is
extrapolated.

## Measured latency

Model `base`, WASAPI output, 11 turns:

| Stage | mean | p90 |
|---|---|---|
| Queue jitter | 0 ms | 0 ms |
| STT (blocking wait) | 571 ms | 852 ms |
| STT (actual model time) | 825 ms | 1110 ms |
| Machine translation | 37 ms | 70 ms |
| Text-to-speech | 107 ms | 205 ms |
| Audio render | 25 ms | 25 ms |
| **Total** | **716 ms** | **939 ms** |

Perceived latency adds the 320 ms the VAD waits to confirm end-of-speech:
**≈ 1.0 s**. With `--model tiny` it drops to ~0.8 s, at a real cost in
transcription quality.

The gap between *blocking wait* and *actual model time* is what speculative
turn-taking saves — see below.

## How it works

```mermaid
flowchart LR
    MIC["🎙️ Microphone"] --> VAD["Silero VAD<br/>32 ms frames"]
    VAD --> EP["Endpointer<br/>3-phase state machine"]
    EP --> STT["faster-whisper<br/>int8 / CTranslate2"]
    STT --> GL["Glossary<br/>protect terms"]
    GL --> MT["Opus-MT<br/>int8 / CTranslate2"]
    MT --> TTS["Piper<br/>streaming chunks"]
    TTS --> OUT["🔊 Cable / speakers"]
    TTS -.reference.-> AEC["Echo canceller"]
    AEC -.-> VAD
```

| Stage | Model | Runtime |
|---|---|---|
| Voice activity | Silero VAD v5 | onnxruntime |
| Speech-to-text | faster-whisper (int8) | CTranslate2 |
| Translation | Helsinki Opus-MT (int8) | CTranslate2 |
| Speech synthesis | Piper | onnxruntime |

**No PyTorch at runtime.** It is needed once, to convert Opus-MT, and can be
uninstalled afterwards.

## Speculative turn-taking

A classic endpointer waits for the full end-of-speech silence before starting
transcription. That wait is pure latency. Here the turn closes in two stages:

```
speech ──┬── soft silence  ──> SPECULATIVE: start STT in the background,
         │                     the turn can still reopen
         ├── sustained speech ─> REOPEN: discard, keep accumulating
         └── hard silence  ──> COMMIT: harvest the STT already in flight
```

By commit time the transcription is already ~256 ms ahead. In our runs the
speculation was useful in **100% of turns**.

The saving is bounded by `hard_silence − soft_silence` and cannot exceed it.
That ceiling is reached; this avenue is exhausted.

## Features

- **Bidirectional** — WASAPI loopback captures the remote participant and
  translates back to Spanish, with subtitles and optional voice
- **Glossary** — product names and acronyms survive translation intact
  (`onedrive` → `OneDrive`, `spfx` → `SPFx`)
- **Acoustic echo cancellation** — talk while the translation plays
- **Partial subtitles** — provisional text while you are still speaking
- **GUI** — live view with VU meters, latencies and settings
- **Persistent config** — `python main.py` with no flags
- **Session export** — JSONL with every turn's text and per-stage timings
- **11 languages** — `--source` / `--target` pick the Opus-MT pair and Piper
  voice: `en es fr de it pt nl pl ru tr zh`

![Settings](docs/img/settings.png)

## Quick start

Python 3.10–3.12, Windows.

```powershell
git clone https://github.com/tikalsolutionsco/sasap.git
cd sasap
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python setup_models.py
```

Downloads ~750 MB of models. Then:

```powershell
python main.py --list-devices
python main.py --save-config --mode inperson --input "Microphone" --output "Speakers" ^
    --model base --threads 3 --soft-silence 64 --silence 320 --vad-threshold 0.65
```

From then on, just double-click **`traslate-gui.bat`**, or:

```powershell
python main.py --gui
```

For video calls, install [VB-CABLE](https://vb-audio.com/Cable/), send output
to `CABLE Input`, and select `CABLE Output` as your microphone in Zoom/Meet.

### Other language pairs

Spanish → English is the default. Any pair with an Opus-MT model and a Piper
voice works:

```powershell
python setup_models.py --source fr --target de
python main.py --source fr --target de
```

Available voices: `en es fr de it pt nl pl ru tr zh`. Both directions are
downloaded, so `--loopback` works without re-running setup. To add a language,
find its voice in [piper-voices](https://huggingface.co/rhasspy/piper-voices)
and add the path to `PIPER_VOICES` in `config.py`.

Not every pair exists in Opus-MT. Missing ones are usually covered by going
through English, but Traslate does not chain two translations.

## Things worth knowing

**Thread count matters more than you'd think.** On 4 physical cores, Whisper
competes with the translator, the VAD and the synthesizer. Going from
`--threads 6` to `--threads 3` cut STT from 1226 ms to 493 ms. More threads
made it slower.

**Whisper's cost is fixed, not proportional to audio length.** Its encoder
always processes a 30-second window: 1 second of audio costs the same as 8.
Measured, flat. This sets the floor for the whole pipeline and is why partial
results every 500 ms are not feasible on this hardware.

**Audio API choice is worth 158 ms.** The same speaker appears once per
Windows audio API. MME gives 183 ms of output latency; WASAPI gives 25 ms.
Traslate picks WASAPI automatically.

## What it does *not* do

Being honest about this is more useful than a feature list:

- **No real streaming.** Partials re-transcribe the whole turn each time. True
  incremental decoding needs a LocalAgreement-2 policy and a model built for it.
- **Partials are subtitles only, never speech.** A partial gets corrected by
  the next one; hearing the voice contradict itself mid-sentence is worse than
  waiting.
- **The echo canceller is modest.** 22 dB ERLE against synthetic echo. A real
  room with a saturating speaker is harder. It is off by default.
- **In-person bidirectional isn't supported.** `--loopback` requires a separate
  remote audio stream, which doesn't exist when everyone shares one microphone.
- **Windows only in practice.** The loopback capture uses WASAPI.

## Tests

```powershell
python test_endpointer.py     # state machine: reopen, noise, cuts, partials
python test_speculation.py    # future reuse, no two concurrent STT calls
python test_bidirectional.py  # per-direction dispatch, shared executor
python test_settings.py       # config round-trip, corrupt files, precedence
python test_aec.py            # echo cancellation: ERLE, double-talk, cost
python test_glossary.py       # markers, casing, integration with real MT
```

All but `test_glossary.py` run without a microphone or models.

Note: the suites stub out `sounddevice`, so **audio device code is not
covered**. Changes there must be verified by actually running the app.

## License

MIT — see [LICENSE](LICENSE).

Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[CTranslate2](https://github.com/OpenNMT/CTranslate2),
[Piper](https://github.com/rhasspy/piper),
[Silero VAD](https://github.com/snakers4/silero-vad) and
[Helsinki-NLP Opus-MT](https://huggingface.co/Helsinki-NLP).
