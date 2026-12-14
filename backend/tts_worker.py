"""OmniVoice HTTP adapter: voice cloning and native-speed synthesis."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import wave
from pathlib import Path

import httpx
import numpy as np

logger = logging.getLogger(__name__)


def write_wav_16k_mono(path: Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    """Write float32 mono audio as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def wav_duration_s(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 1
        return frames / float(rate)


class OmniVoiceAdapter:
    """Thin HTTP client for a local OmniVoice API instance."""

    def __init__(
        self,
        api_url: str = "http://127.0.0.1:8080",
        *,
        num_step: int = 16,
        timeout_s: float = 120.0,
        temp_dir: Path | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.num_step = num_step
        self._timeout = timeout_s
        self.temp_dir = temp_dir or Path("temp")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._client = httpx.AsyncClient(
            base_url=self.api_url,
            timeout=httpx.Timeout(timeout_s, connect=30.0),
            trust_env=False,
        )
        self._voice_ids: dict[str, str] = {}  # channel -> voice_id
        self._ref_ready: dict[str, bool] = {}
        self._sem = asyncio.Semaphore(1)

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> bool:
        try:
            r = await self._client.get("/health")
            return r.status_code == 200
        except Exception:
            return False

    def has_voice(self, channel: str) -> bool:
        return bool(self._voice_ids.get(channel))

    def ref_path(self, channel: str) -> Path:
        return self.temp_dir / f"{channel}_ref.wav"

    async def load_saved_voice(self, key: str) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", key):
            return False
        if self.has_voice(key):
            return True
        path = self.ref_path(key)
        text = path.with_suffix(".txt")
        if not path.is_file() or not text.is_file():
            return False
        self._voice_ids[key] = await self.register_voice(path, text.read_text(encoding="utf-8"))
        logger.info("Loaded saved voice %s", key)
        return True

    async def maybe_collect_reference(
        self,
        channel: str,
        audio: np.ndarray,
        ref_text: str,
        *,
        duration_s: float,
        no_speech_prob: float,
        enabled: bool,
    ) -> bool:
        """Save first clean 3.5–7.0s speech segment as voice clone reference."""
        if not enabled or self.has_voice(channel) or self._ref_ready.get(channel):
            return False
        if duration_s < 3.5 or duration_s > 7.0:
            return False
        if no_speech_prob > 0.35:
            return False
        if not ref_text or len(ref_text) < 8:
            return False

        path = self.ref_path(channel)
        await asyncio.to_thread(write_wav_16k_mono, path, audio)
        try:
            voice_id = await self.register_voice(path, ref_text)
            self._voice_ids[channel] = voice_id
            self._ref_ready[channel] = True
            # Persist ref text next to wav
            path.with_suffix(".txt").write_text(ref_text, encoding="utf-8")
            logger.info("Cloned voice for %s -> %s (%.1fs)", channel, voice_id, duration_s)
            return True
        except Exception:
            logger.exception("Failed to register voice clone for %s", channel)
            path.unlink(missing_ok=True)
            return False

    async def register_voice(self, ref_audio_path: Path, ref_text: str) -> str:
        mime = "audio/wav"
        async with self._sem:
            with ref_audio_path.open("rb") as f:
                r = await self._client.post(
                    "/v1/voices",
                    files={"ref_audio": (ref_audio_path.name, f, mime)},
                    data={"ref_text": ref_text},
                )
        r.raise_for_status()
        return str(r.json()["voice_id"])

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "Russian",
        channel: str | None = None,
        clone_voice: bool = True,
        ref_audio_path: Path | None = None,
        ref_text: str | None = None,
    ) -> tuple[bytes, float]:
        """Return unmodified audio and its duration."""
        payload: dict = {
            "text": text,
            "language": language,
            "num_step": self.num_step,
            "postprocess_output": True,
        }

        voice_id = self._voice_ids.get(channel or "") if clone_voice else None
        if voice_id:
            payload["voice_id"] = voice_id
        elif clone_voice and ref_audio_path and ref_audio_path.exists():
            # One-shot clone via JSON base64
            import base64

            payload["ref_audio_base64"] = base64.b64encode(ref_audio_path.read_bytes()).decode("ascii")
            if ref_text:
                payload["ref_text"] = ref_text
        # else: OmniVoice default / instruct-less voice

        async with self._sem:
            r = await self._client.post(
                "/v1/synthesize",
                data={"payload": json.dumps(payload, ensure_ascii=False)},
            )
        if r.status_code == 404 and voice_id and channel:
            # Voice forgotten after API restart — re-register from saved ref
            path = self.ref_path(channel)
            txt = path.with_suffix(".txt")
            if path.exists():
                ref = txt.read_text(encoding="utf-8") if txt.exists() else (ref_text or "")
                new_id = await self.register_voice(path, ref)
                self._voice_ids[channel] = new_id
                payload["voice_id"] = new_id
                async with self._sem:
                    r = await self._client.post(
                        "/v1/synthesize",
                        data={"payload": json.dumps(payload, ensure_ascii=False)},
                    )
        r.raise_for_status()
        wav_bytes = r.content
        if not wav_bytes.startswith(b"RIFF"):
            raise RuntimeError("OmniVoice did not return WAV audio")

        return wav_bytes, wav_duration_s(wav_bytes)

    def clear_channel(self, channel: str, *, delete_files: bool = False) -> None:
        """Drop in-memory voice id; optionally remove saved reference files."""
        self._voice_ids.pop(channel, None)
        self._ref_ready.pop(channel, None)
        if not delete_files:
            return
        path = self.ref_path(channel)
        path.unlink(missing_ok=True)
        path.with_suffix(".txt").unlink(missing_ok=True)
        (self.temp_dir / f"{channel}_name.json").unlink(missing_ok=True)

    def delete_voice(self, key: str) -> bool:
        """Remove a saved voice reference. Returns True if files existed."""
        if not re.fullmatch(r"[A-Za-z0-9_]{1,64}", key):
            return False
        path = self.ref_path(key)
        existed = path.is_file() or path.with_suffix(".txt").is_file()
        self.clear_channel(key, delete_files=True)
        return existed
