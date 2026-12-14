"""FastAPI + WebSocket server for Twitch-AI-Translator."""

from __future__ import annotations

import logging
import re
import asyncio
import tempfile
import uuid
import wave
import json
import numpy as np
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse

from backend.config import Settings, get_settings
from backend.pipeline import DubPipeline, SessionParams
from backend.translator import ContextualTranslator, target_code
from backend.tts_worker import OmniVoiceAdapter
from backend.vad_stt import SileroVADSegmenter, WhisperSTT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.main")

CHANNEL_RE = re.compile(r"^[A-Za-z0-9_]{1,25}$")



class AppState:
    settings: Settings
    vad: SileroVADSegmenter | None = None
    stt: WhisperSTT | None = None
    translator: ContextualTranslator | None = None
    tts: OmniVoiceAdapter | None = None
    ready: bool = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    state.settings = settings
    settings.temp_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Silero VAD…")
    state.vad = SileroVADSegmenter(
        min_silence_ms=settings.vad_min_silence_ms,
        max_segment_s=settings.vad_max_speech_s,
        min_speech_ms=settings.vad_min_speech_ms,
        threshold=settings.vad_threshold,
    )

    logger.info("Loading Faster-Whisper (%s)…", settings.whisper_model)
    state.stt = WhisperSTT(
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        beam_size=settings.whisper_beam_size,
    )

    state.translator = ContextualTranslator(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout_s=settings.llm_timeout_s,
    )

    state.tts = OmniVoiceAdapter(
        api_url=settings.omnivoice_api_url,
        num_step=settings.omnivoice_num_step,
        timeout_s=settings.omnivoice_timeout_s,
        temp_dir=settings.temp_dir,
    )
    ov_ok = await state.tts.health()
    logger.info(
        "OmniVoice at %s: %s",
        settings.omnivoice_api_url,
        "up" if ov_ok else "DOWN (start it before dubbing)",
    )

    state.ready = True
    logger.info(
        "Backend ready — ws://%s:%s/ws",
        settings.ws_host,
        settings.ws_port,
    )
    yield

    state.ready = False
    if state.stt:
        state.stt.shutdown()
    if state.translator:
        await state.translator.close()
    if state.tts:
        await state.tts.close()


app = FastAPI(title="Twitch-AI-Translator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> JSONResponse:
    ov = False
    if state.tts:
        ov = await state.tts.health()
    return JSONResponse(
        {
            "ok": state.ready,
            "omnivoice": ov,
            "whisper": state.stt is not None,
            "vad": state.vad is not None,
        }
    )


@app.get("/voices")
async def list_voices() -> dict:
    directory = state.settings.temp_dir
    voices = []
    for path in sorted(directory.glob("*_ref.wav")):
        key = path.name[:-8]
        text = path.with_suffix(".txt")
        if text.is_file():
            name_file = directory / f"{key}_name.json"
            name = json.loads(name_file.read_text(encoding="utf-8")) if name_file.exists() else key
            voices.append({"id": key, "name": name, "text": text.read_text(encoding="utf-8")})
    return {"voices": voices}


@app.post("/voices")
async def upload_voice(request: Request, name: str = Query(..., min_length=1, max_length=60)) -> dict:
    if not state.ready or not state.stt:
        raise HTTPException(503, "STT is not ready")
    data = await request.body()
    if not data or len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "Audio must be between 1 byte and 20 MB")
    # Decode in a temporary directory; never use a user-supplied path.
    with tempfile.TemporaryDirectory(dir=state.settings.temp_dir) as tmp:
        from pathlib import Path
        source, wav = Path(tmp) / "input", Path(tmp) / "output.wav"
        source.write_bytes(data)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-v", "error", "-i", str(source), "-t", "30", "-ac", "1", "-ar", "16000", str(wav),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        _, error = await proc.communicate()
        if proc.returncode:
            raise HTTPException(400, "Could not decode audio: " + error.decode(errors="replace")[-300:])
        with wave.open(str(wav), "rb") as f:
            audio = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
        if len(audio) < 16000:
            raise HTTPException(400, "Audio must contain at least one second")
        from backend.vad_stt import SpeechSegment
        transcript = await state.stt.transcribe(SpeechSegment(audio, 0, len(audio), 0))
        if not transcript:
            raise HTTPException(400, "Could not recognize speech in the audio")
        key = "upload_" + uuid.uuid4().hex
        (state.settings.temp_dir / f"{key}_ref.wav").write_bytes(wav.read_bytes())
        (state.settings.temp_dir / f"{key}_ref.txt").write_text(transcript.text, encoding="utf-8")
        (state.settings.temp_dir / f"{key}_name.json").write_text(json.dumps(name, ensure_ascii=False), encoding="utf-8")
    return {"id": key, "name": name, "text": transcript.text}


@app.get("/voices/{voice_id}/sample")
async def sample(voice_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", voice_id):
        raise HTTPException(400, "Invalid voice id")
    path = state.settings.temp_dir / f"{voice_id}_ref.wav"
    if not path.is_file() or not path.with_suffix(".txt").is_file():
        raise HTTPException(404, "Sample not found")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", voice_id):
        raise HTTPException(400, "Invalid voice id")
    if not state.tts:
        raise HTTPException(503, "TTS is not ready")
    deleted = state.tts.delete_voice(voice_id)
    if not deleted:
        raise HTTPException(404, "Voice not found")
    return {"ok": True, "id": voice_id}


@app.post("/voices/{voice_id}/reset")
async def reset_voice(voice_id: str) -> dict:
    """Delete saved reference so Clone Voice can capture a fresh sample."""
    if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", voice_id):
        raise HTTPException(400, "Invalid voice id")
    if not state.tts:
        raise HTTPException(503, "TTS is not ready")
    state.tts.clear_channel(voice_id, delete_files=True)
    return {"ok": True, "id": voice_id, "message": "Reference cleared; next clean phrase will re-clone"}


def _parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    channel: str = Query(...),
    delay: float = Query(20.0),
    clone: str = Query("false"),
    offset: float = Query(0.0),
    voice: str = Query("", max_length=64),
    multi: bool = Query(False),
    target: str = Query("ru", max_length=12),
) -> None:
    await websocket.accept()

    if not state.ready or not all([state.vad, state.stt, state.translator, state.tts]):
        await websocket.send_json({"type": "error", "message": "Backend not ready"})
        await websocket.close()
        return

    channel = channel.strip().lstrip("@").lower()
    if not CHANNEL_RE.match(channel):
        await websocket.send_json({"type": "error", "message": "Invalid channel name"})
        await websocket.close()
        return

    delay = max(20.0, float(delay))
    offset = float(offset)
    clone_voice = _parse_bool(clone, False)
    settings = state.settings

    write_lock = asyncio.Lock()

    async def send(msg: dict[str, Any] | bytes) -> None:
        async with write_lock:
            if isinstance(msg, bytes):
                await websocket.send_bytes(msg)
            else:
                await websocket.send_json(msg)

    # Fresh VAD buffer per session; reuse Silero weights loaded at startup
    assert state.vad is not None
    vad = SileroVADSegmenter.from_model(
        state.vad._model,
        min_silence_ms=settings.vad_min_silence_ms,
        max_segment_s=settings.vad_max_speech_s,
        min_speech_ms=settings.vad_min_speech_ms,
        threshold=settings.vad_threshold,
    )
    # Reuse loaded Whisper / TTS; per-session translator context
    translator = ContextualTranslator(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout_s=settings.llm_timeout_s,
    )

    params = SessionParams(
        channel=channel,
        target_delay_s=delay,
        offset_calibration_s=offset,
        clone_voice=clone_voice,
        selected_voice=voice,
        target=target_code(target),
        multi=multi,
    )
    pipeline = DubPipeline(
        settings=settings,
        params=params,
        send=send,
        vad=vad,
        stt=state.stt,  # type: ignore[arg-type]
        translator=translator,
        tts=state.tts,  # type: ignore[arg-type]
    )

    await send(
        {
            "type": "status",
            "message": "connected",
            "target": params.target,
            "channel": channel,
            "delay": delay,
            "clone": clone_voice,
            "offset": offset,
            "voice": voice,
        }
    )
    await pipeline.start()

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "media_ack":
                pipeline.acknowledge(data.get("epoch"))
            elif msg_type == "ping":
                await send({"type": "pong"})
            elif msg_type == "update":
                pipeline.update_params(
                    target_delay_s=data.get("delay"),
                    offset_calibration_s=data.get("offset"),
                    clone_voice=data.get("clone"),
                    selected_voice=data.get("voice"),
                    target=data.get("target"),
                    multi=data.get("multi"),
                    speaker_profiles=data.get("profiles"),
                    diarization=data.get("diarization"),
                )
                await send(
                    {
                        "type": "status",
                        "message": "updated",
                        "target": pipeline.params.target,
                        "delay": pipeline.params.target_delay_s,
                        "offset": pipeline.params.offset_calibration_s,
                        "clone": pipeline.params.clone_voice,
                        "voice": pipeline.params.selected_voice,
                    }
                )
            elif msg_type == "reclone":
                index = data.get("speaker")
                ok = pipeline.reclone(index)
                await send({"type": "reclone_result", "ok": ok, "speaker": index})
            elif msg_type == "stop":
                logger.info("Client requested stop channel=%s", channel)
                break
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected channel=%s", channel)
    except Exception as exc:
        if "disconnect" in str(exc).lower():
            logger.info("WebSocket disconnected channel=%s", channel)
        else:
            logger.exception("WebSocket error channel=%s", channel)
    finally:
        await pipeline.stop()
        await translator.close()
        try:
            await websocket.close()
        except Exception:
            pass


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=settings.ws_host,
        port=settings.ws_port,
        reload=False,
        ws_per_message_deflate=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
