# Twitch-AI-Translator

English · [Русский](README.ru.md)

Watch a live Twitch channel with translated speech and draggable subtitles. The Chrome extension buffers video while a local FastAPI service processes the audio. Chat stays live, so it can run ahead of the translation.

## Before you start

- Windows, Chrome, an NVIDIA GPU with CUDA, Git and FFmpeg on PATH. Use [uv](https://github.com/astral-sh/uv) or Python 3.11 with pip. Install Node.js for player tests.
- An OpenAI-compatible translation endpoint and your own API key. The backend sends recognized text and translation context to the configured provider.
- A separately operated HTTP service compatible with [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice). Download the TTS weights and run the service yourself. The weights alone do not provide the API. The client uses `GET /health`, `POST /v1/synthesize` and, for voice registration, `POST /v1/voices`. See [the adapter](backend/tts_worker.py) for payloads. The service receives translated text and, when cloning, voice samples.

## Quick start

Open PowerShell in the repository root. Choose one installation method. Both include the model export dependencies (`denoise-build`). Model weights are downloaded separately.

### uv (recommended)

```powershell
uv sync --locked --extra denoise-build
```

### pip

Use the pinned dependencies in [requirements.txt](requirements.txt). Git is required to install fast-dpdfnet.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Configure and run with either method

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` for your provider. Set `OMNIVOICE_API_URL` to the external service (default `http://127.0.0.1:8080`). Keep the backend on `127.0.0.1:8765` for the extension. Keep your key in the local `.env` only.

```powershell
.\.venv\Scripts\python.exe -m backend.main
```

With uv, the activated environment also provides `twitch-ai-translator` and `twitch-live-dub`. The first launch needs network access for [Silero VAD](https://github.com/snakers4/silero-vad) and [Faster-Whisper large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo). Check [backend health](http://127.0.0.1:8765/health). Expect `ok`, `whisper`, `vad` and `omnivoice` to be true. If only `omnivoice` is false, check the TTS URL and service. This check does not validate the LLM key.

## Load Chrome extension

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. **Load unpacked** → select `extension/`
4. Open a Twitch live channel, click **Включить озвучку** in the player controls.
   The extension overlays a local player, mutes the original video and leaves
   chat live. No tab recording is required. Wait for the preparation indicator.
   Click the start button if the browser blocks automatic playback.
   Turn dubbing off to return to Twitch and restore the original mute state.
   Reload the extension and Twitch page and restart the backend after updating.
   Both components must use the new binary video protocol.

### Panel controls

Choose **Настройки → Язык перевода** to set the LLM translation, subtitle
and OmniVoice output language. Russian is the default. Whisper detects the
source automatically. Changes apply to new requests. The player drops old-language dubs and plays the original stream until the first new translation is due. Failed translations are skipped. WebSocket clients can set `target=en` on
connection or send `{"type":"update","target":"en"}` during playback.

Use **Настройки** for speaker mode, captions, startup buffer (20–60 seconds)
and sync offset (±2 seconds). Drag captions anywhere on the page. CC toggles
them from the player. Settings apply to all Twitch tabs.

Use **Голоса** for the single narrator or numbered speakers. Select a
library voice or enable cloning. Only enabled slots within the selected maximum are
eligible for voice assignment, reference collection and playback. Switching
off a slot discards its pending fragments and session assignment. Previously
saved files and library choices are retained. The Twitch mix stays intact.
Auto-cloning collects clean, timestamped fragments per speaker from the original
audio and corresponding Whisper text while translation runs. It joins short
turns until at least 3.5 seconds of speech are available (7 seconds maximum
including the pauses). A complete take takes precedence over a splice.
Fast-DPDFNet cleans each candidate in an isolated stream before quality
scoring, voice verification and registration. The original STT and diarization
audio is untouched. Strong candidates can register immediately. Borderline
ones need an independent match. The local analysis checks for
clipping, speech, music, noise and sound effects. Voice verification also
checks agreement between halves and between clips. The score is a heuristic,
not a probability. «Слушать» plays the registered sample after cleanup. «Закрепить» saves
a library selection for the slot across tabs and sessions, not a person's identity. Numbered clones
are scoped to one capture because speaker order can change. Saved samples
remain in the library under `temp/` until deleted. Use «Переклонировать» in the active Twitch tab to request a fresh sample.
Previous numbered samples remain in the library. Resetting the single narrator clears the channel sample. Uploads accept up to 20 MB and use the first 30 seconds. Only use
voices you have permission to use.

## Pipeline timing

Streamlink selects `best`. FFmpeg remuxes H.264/AAC into fragmented MP4
and decodes the same audio into mono PCM for Silero. The browser receives
the initialization segment and numbered fragments on the existing WebSocket.
Each binary message starts with a four-byte big-endian capture epoch. The
extension acknowledges each MSE append. Reconnection starts a new epoch
and discards stale media and speech from the old timeline.

Keep FFmpeg on PATH. Streamlink can also run from the project environment.
The selected stream must use browser-compatible H.264/AAC. The native
player may keep downloading in the background. Unsent media accumulates
in a session directory under the OS temporary directory, especially on a long
manual pause. The backend removes sent files and cleans up after disconnect.
It stops with an error if disk space falls below 512 MiB.

Whisper feeds independent per-speaker translation requests with separate
history. Synthesis consumes the results in timestamp order. Every 0.5 s
of captured audio the server reports the earliest unfinished speech timestamp
or the end of processed audio during silence. The player waits for the chosen
amount of contiguous video and 10 s of processed audio. Dubs use the media
clock plus the manual offset and play in order at 1x. Errors on startup are
shown in the preparation panel. The speech queues hold up to 64 items each.
Overload stops the session with a visible error instead of dropping old jobs.

With less than 10, 5 or 2 seconds of reserve the player slows to 0.98x,
0.95x or 0.90x respectively. In multi-speaker mode an empty dub queue with work pending more than two seconds behind video triggers a pause until four seconds of translation are ready.
If throughput remains below 0.90 seconds of content per second, lag can grow.
Network stalls can still cause buffering. Inspect the console for
`[TLD] waiting` with the current playback time, buffered duration and AI progress.

Run `node --test tests/sync.test.cjs` and `.\.venv\Scripts\python.exe -m unittest discover -s tests`
for offline checks. The media test uses FFmpeg with libx264. On a live channel,
check first-phrase timing, long speech, silence, switching channels, manual
pause/resume, real-time chat, and returning to the native player.

## Experimental speaker labels

Install or verify the local model files with `.\.venv\Scripts\python.exe -m backend.download_diarization`.
They are stored under `temp/nemotron` (or the configured temporary directory).
The default multi-speaker engine uses the [community INT8 ONNX export](https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX)
of NVIDIA Nemotron 3, [WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)
and [YAMNet](https://huggingface.co/mydubber-org/yamnet-onnx) on CPU.
The installer also builds the [fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet)
FP32 Seq-BT denoiser from a checksum-pinned [Ceva checkpoint](https://huggingface.co/Ceva-IP/DPDFNet/tree/3b0a4ee55df845f6afd6be7e3253cdf5dbcfe634/onnx).
Only the first export needs the denoise-build extra. No reference audio
is sent to Hugging Face.

Choose «Несколько» to enable diarization. Auto allows up to eight speakers with Nemotron. A manual maximum restricts assigned IDs and
does not force the model to invent extra speakers. Excess or ambiguous voices
may use default narration. Nemotron recomputes a sliding 10/20/30 second window
of cached embeddings as each VAD turn arrives. This is a custom rolling-window
integration, not NVIDIA's benchmark streaming configuration.

Look for the active model name in the backend log or `speaker_turns` in dub messages.
Start and end are seconds from the phrase start. Speaker IDs range from 0 to 7.
An empty list indicates uncertainty and multiple IDs indicate possible overlap.
The experimental cache operates on VAD phrases and resets on reconnect.
IDs can drift or merge. Each turn is translated and voiced separately. Brief uncertain spans can join adjacent speech but cannot supply a clone sample. Unresolved turns use the default voice.

WebSocket example: `ws://127.0.0.1:8765/ws?channel=CHANNEL&delay=20&clone=false&offset=0`

## Project layout

- [backend](backend/) — FastAPI, WebSocket and speech pipeline
- [extension](extension/) — Chrome Manifest V3 player and controls
- [tests](tests/) — offline timing, speaker and player tests
- [.env.example](.env.example) — configuration template
- `temp/` — local models and voice samples, excluded from Git
