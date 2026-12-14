"""Silero VAD segmentation + Faster-Whisper transcription."""

from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

HALLUCINATION_PHRASES = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching",
    "subtitles by the amara.org community",
    "subtitles by",
    "subscribe",
    "please subscribe",
    "mbc",
    ".",
    "",
}


@dataclass
class SpeechSegment:
    audio: np.ndarray  # float32 mono 16 kHz
    start_sample: int
    end_sample: int
    t_phrase_start: float  # time.monotonic() when speech started
    pts_start: float = 0.0  # PTS in seconds from stream start

    @property
    def duration_s(self) -> float:
        return len(self.audio) / 16000.0


@dataclass
class TranscriptResult:
    text: str
    no_speech_prob: float
    duration_s: float
    t_phrase_start: float
    audio: np.ndarray
    stt_ms: float
    words: tuple = ()
    speakers: tuple = ()
    multi: bool = False
    clean_reference: bool = True


class SileroVADSegmenter:
    """Accumulates PCM chunks and emits speech segments with wall-clock start times."""

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 512

    def __init__(
        self,
        min_silence_ms: int = 400,
        max_segment_s: float = 6.0,
        min_speech_ms: int = 500,
        threshold: float = 0.5,
    ) -> None:
        self.min_silence_samples = int(min_silence_ms * self.SAMPLE_RATE / 1000)
        self.max_segment_samples = int(max_segment_s * self.SAMPLE_RATE)
        self.min_speech_samples = int(min_speech_ms * self.SAMPLE_RATE / 1000)
        self.threshold = threshold

        self._model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        self._model.eval()
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()
        self.reset()

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        min_silence_ms: int = 400,
        max_segment_s: float = 6.0,
        min_speech_ms: int = 500,
        threshold: float = 0.5,
    ) -> SileroVADSegmenter:
        """Create a segmenter that reuses an already-loaded Silero model."""
        obj = cls.__new__(cls)
        obj.min_silence_samples = int(min_silence_ms * cls.SAMPLE_RATE / 1000)
        obj.max_segment_samples = int(max_segment_s * cls.SAMPLE_RATE)
        obj.min_speech_samples = int(min_speech_ms * cls.SAMPLE_RATE / 1000)
        obj.threshold = threshold
        obj._model = model
        if hasattr(model, "reset_states"):
            model.reset_states()
        obj.reset()
        return obj

    def reset(self) -> None:
        self._buffer = np.array([], dtype=np.float32)
        self._total_samples = 0
        self._in_speech = False
        self._speech_start = 0
        self._silence_samples = 0
        self._t_phrase_start: float | None = None
        self._phrase_pts_start: float = 0.0
        self._chunks_seen = 0
        self._max_prob = 0.0
        self._sum_rms = 0.0
        self._pending = np.array([], dtype=np.float32)
        self._speech_audio = np.array([], dtype=np.float32)
        self._speech_samples = 0

    @property
    def pending_pts(self) -> float | None:
        """Start of speech still being assembled by VAD."""
        return self._phrase_pts_start if self._in_speech else None

    def _pcm_to_float(self, pcm: bytes) -> np.ndarray:
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

    def _speech_prob(self, chunk: np.ndarray) -> float:
        tensor = torch.from_numpy(np.ascontiguousarray(chunk))
        with torch.no_grad():
            prob = float(self._model(tensor, self.SAMPLE_RATE).item())
        self._chunks_seen += 1
        self._max_prob = max(self._max_prob, prob)
        self._sum_rms += float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        # ~2s of audio
        if self._chunks_seen % 62 == 0:
            avg_rms = self._sum_rms / 62.0
            logger.info(
                "VAD heartbeat: max_prob=%.3f avg_rms=%.4f in_speech=%s (threshold=%.2f)",
                self._max_prob,
                avg_rms,
                self._in_speech,
                self.threshold,
            )
            self._max_prob = 0.0
            self._sum_rms = 0.0
        return prob

    def _is_speech_chunk(self, chunk: np.ndarray) -> bool:
        return self._speech_prob(chunk) >= self.threshold

    def _emit(self, now: float) -> SpeechSegment | None:
        audio = self._speech_audio
        speech_samples = self._speech_samples
        t_start = self._t_phrase_start or now
        pts_start = self._phrase_pts_start
        self._speech_audio = np.array([], dtype=np.float32)
        self._speech_samples = 0
        self._silence_samples = 0
        self._t_phrase_start = None
        if speech_samples < self.min_speech_samples or len(audio) == 0:
            return None
        return SpeechSegment(
            audio=audio.copy(),
            start_sample=self._total_samples,
            end_sample=self._total_samples + len(audio),
            t_phrase_start=t_start,
            pts_start=pts_start,
        )

    def feed(self, pcm: bytes, arrival_mono: float | None = None, pts: float = 0.0) -> list[SpeechSegment]:
        """Feed PCM; return completed speech segments."""
        now = arrival_mono if arrival_mono is not None else time.monotonic()
        self._pending = np.concatenate([self._pending, self._pcm_to_float(pcm)])
        segments: list[SpeechSegment] = []

        offset = 0
        while offset + self.CHUNK_SAMPLES <= len(self._pending):
            chunk = self._pending[offset : offset + self.CHUNK_SAMPLES]
            speech = self._is_speech_chunk(chunk)

            if speech:
                if not self._in_speech:
                    self._in_speech = True
                    self._speech_audio = np.array([], dtype=np.float32)
                    self._speech_samples = 0
                    self._silence_samples = 0
                    buffered_after = len(self._pending) - offset
                    self._t_phrase_start = now - (buffered_after / self.SAMPLE_RATE)
                    self._phrase_pts_start = pts - (buffered_after / self.SAMPLE_RATE)
                self._speech_audio = np.concatenate([self._speech_audio, chunk])
                self._speech_samples += self.CHUNK_SAMPLES
                self._silence_samples = 0
                if len(self._speech_audio) >= self.max_segment_samples:
                    emitted = self._emit(now)
                    if emitted is not None:
                        segments.append(emitted)
                    # Keep the phrase open so the next words start a new chunk immediately.
                    self._in_speech = True
                    self._t_phrase_start = now
                    self._phrase_pts_start = pts
            elif self._in_speech:
                self._silence_samples += self.CHUNK_SAMPLES
                self._speech_audio = np.concatenate([self._speech_audio, chunk])
                if self._silence_samples >= self.min_silence_samples:
                    emitted = self._emit(now)
                    if emitted is not None:
                        segments.append(emitted)
                    self._in_speech = False

            offset += self.CHUNK_SAMPLES
            self._total_samples += self.CHUNK_SAMPLES

        if offset > 0:
            self._pending = self._pending[offset:]

        return segments


def _register_cuda_dlls() -> None:
    """Make cuBLAS visible to CTranslate2 on Windows (cublas64_12.dll)."""
    if sys.platform != "win32":
        return
    dirs: list[Path] = []
    try:
        import nvidia.cublas

        bin_dir = Path(nvidia.cublas.__file__).resolve().parent / "bin"
        if bin_dir.is_dir():
            dirs.append(bin_dir)
    except Exception:
        logger.warning("nvidia-cublas-cu12 is not installed; CUDA Whisper may fail")
    for path in dirs:
        try:
            os.add_dll_directory(str(path))
        except (OSError, AttributeError):
            pass
        os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


class WhisperSTT:
    """Faster-Whisper wrapper running transcription off the asyncio event loop."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
        word_timestamps: bool = False,
        max_workers: int = 1,
    ) -> None:
        _register_cuda_dlls()
        from faster_whisper import WhisperModel

        logger.info(
            "Loading Whisper model=%s device=%s compute=%s",
            model_size,
            device,
            compute_type,
        )
        self._model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )
        self._beam_size = beam_size
        self._word_timestamps = word_timestamps
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="whisper")

    def _transcribe_sync(self, audio: np.ndarray, t_phrase_start: float, timestamps: bool) -> TranscriptResult | None:
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            audio,
            beam_size=self._beam_size,
            vad_filter=False,
            language=None,
            without_timestamps=not timestamps,
            word_timestamps=timestamps,
        )
        words = []
        parts: list[str] = []
        no_speech = float(getattr(info, "no_speech_prob", 0.0) or 0.0)
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                parts.append(text)
                words.extend((w.start, w.end, w.word) for w in getattr(seg, "words", None) or ())
            if hasattr(seg, "no_speech_prob") and seg.no_speech_prob is not None:
                no_speech = max(no_speech, float(seg.no_speech_prob))

        text = " ".join(parts).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0

        if no_speech > 0.6:
            logger.debug("Dropping STT (no_speech_prob=%.2f): %r", no_speech, text)
            return None
        if not text or text.lower() in HALLUCINATION_PHRASES:
            logger.debug("Dropping STT hallucination: %r", text)
            return None
        # Common Whisper garbage patterns
        low = text.lower()
        if low.startswith("subtitles by") or "amara.org" in low:
            return None

        return TranscriptResult(
            text=text,
            no_speech_prob=no_speech,
            duration_s=len(audio) / 16000.0,
            t_phrase_start=t_phrase_start,
            audio=audio,
            stt_ms=stt_ms,
            words=tuple(words),
        )

    async def transcribe(self, segment: SpeechSegment, *, timestamps: bool | None = None) -> TranscriptResult | None:
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            self._transcribe_sync,
            segment.audio,
            segment.t_phrase_start,
            self._word_timestamps if timestamps is None else timestamps,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
