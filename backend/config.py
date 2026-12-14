"""Application settings loaded from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    ws_host: str = "127.0.0.1"
    ws_port: int = 8765

    omnivoice_api_url: str = "http://127.0.0.1:8080"
    omnivoice_num_step: int = 16
    omnivoice_timeout_s: float = 120.0

    llm_base_url: str = "https://api.hydraai.ru/v1/"
    llm_api_key: str = ""
    llm_model: str = "deepseek-v4-pro"
    llm_timeout_s: float = 30.0

    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"
    whisper_beam_size: int = 1

    vad_min_silence_ms: int = 400
    vad_min_speech_ms: int = 500
    vad_max_speech_s: float = 6.0
    vad_threshold: float = 0.5

    default_target_delay_s: float = 20.0
    offset_calibration_sec: float = 0.0

    sample_rate: int = 16000
    pcm_chunk_samples: int = 512
    temp_dir: Path = ROOT / "temp"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    temp = Path(_env("TEMP_DIR", "temp"))
    if not temp.is_absolute():
        temp = ROOT / temp
    return Settings(
        ws_host=_env("WS_HOST", "127.0.0.1"),
        ws_port=_env_int("WS_PORT", 8765),
        omnivoice_api_url=_env("OMNIVOICE_API_URL", "http://127.0.0.1:8080").rstrip("/"),
        omnivoice_num_step=_env_int("OMNIVOICE_NUM_STEP", 16),
        omnivoice_timeout_s=_env_float("OMNIVOICE_TIMEOUT_S", 120.0),
        llm_base_url=_env("LLM_BASE_URL", "https://api.hydraai.ru/v1/"),
        llm_api_key=_env("LLM_API_KEY", ""),
        llm_model=_env("LLM_MODEL", "deepseek-v4-pro"),
        llm_timeout_s=_env_float("LLM_TIMEOUT_S", 30.0),
        whisper_model=_env("WHISPER_MODEL", "large-v3-turbo"),
        whisper_device=_env("WHISPER_DEVICE", "cuda"),
        whisper_compute_type=_env("WHISPER_COMPUTE_TYPE", "float16"),
        whisper_beam_size=_env_int("WHISPER_BEAM_SIZE", 1),
        vad_min_silence_ms=_env_int("VAD_MIN_SILENCE_MS", 400),
        vad_min_speech_ms=_env_int("VAD_MIN_SPEECH_MS", 500),
        vad_max_speech_s=_env_float("VAD_MAX_SPEECH_S", 6.0),
        vad_threshold=_env_float("VAD_THRESHOLD", 0.5),
        default_target_delay_s=_env_float("DEFAULT_TARGET_DELAY_S", 20.0),
        offset_calibration_sec=_env_float("OFFSET_CALIBRATION_SEC", 0.0),
        temp_dir=temp,
    )
