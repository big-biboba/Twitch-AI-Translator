"""Demux one Twitch stream into fragmented MP4 and aligned 16 kHz PCM."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import sys
import threading
import tempfile
from pathlib import Path
from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

CHUNK_SAMPLES = 512  # Silero VAD expects 512 samples at 16 kHz
CHUNK_BYTES = CHUNK_SAMPLES * 2  # int16 mono
RECONNECT_DELAY_S = 3.0
FIRST_CHUNK_TIMEOUT_S = 45.0


def _require_bin(name: str) -> str:
    path = shutil.which(name) or shutil.which(name, path=str(Path(sys.executable).parent))
    if not path:
        raise RuntimeError(f"Required executable not found on PATH: {name}")
    return path


def _popen_kwargs() -> dict:
    kw: dict = {}
    if sys.platform == "win32":
        # Avoid flashing consoles; keep pipes working.
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    return kw


class StreamIngest:
    """Async PCM stream from a Twitch channel with auto-reconnect."""

    def __init__(self, channel: str, sample_rate: int = 16000) -> None:
        self.channel = channel.strip().lstrip("@").lower()
        self.sample_rate = sample_rate
        self._streamlink = _require_bin("streamlink")
        self._ffmpeg = _require_bin("ffmpeg")
        self._ff_proc: subprocess.Popen[bytes] | None = None
        self._sl_proc: subprocess.Popen[bytes] | None = None
        self._stopped = False
        self._bytes_total = 0
        self._lock = threading.Lock()
        self._temp = tempfile.TemporaryDirectory(prefix="tld-", ignore_cleanup_errors=True)
        self.media_dir = Path(self._temp.name)
        self.epoch = 0

    @property
    def url(self) -> str:
        return f"https://www.twitch.tv/{self.channel}"

    def ffmpeg_command(self) -> list[str]:
        # A single demuxer keeps the AAC track and the recognition clock together.
        # HLS temp_file publishes only complete fragmented MP4 segments.
        return [
            self._ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-fflags", "+genpts+discardcorrupt", "-i", "pipe:0",
            "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
            "-bsf:a", "aac_adtstoasc", "-f", "hls", "-hls_segment_type", "fmp4",
            "-hls_time", "2", "-hls_list_size", "8", "-hls_flags", "temp_file",
            "-hls_fmp4_init_filename", "init.mp4",
            "-hls_segment_filename", "part%d.m4s", "live.m3u8",
            "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
            "-f", "s16le", "-ac", "1", "-ar", str(self.sample_rate), "pipe:1",
        ]

    def _start_pipeline(self) -> tuple[subprocess.Popen[bytes], subprocess.Popen[bytes]]:
        self.check_space()
        self.epoch += 1
        self.media_dir = Path(self._temp.name) / str(self.epoch)
        self.media_dir.mkdir()
        sl = subprocess.Popen(
            [self._streamlink, "--stdout", self.url, "best", "--twitch-low-latency",
             "--loglevel", "warning", "--retry-streams", "3", "--retry-max", "5"],
            stdout=subprocess.PIPE, **_popen_kwargs(),
        )
        try:
            ff = subprocess.Popen(self.ffmpeg_command(), cwd=self.media_dir,
                                  stdin=sl.stdout, stdout=subprocess.PIPE, **_popen_kwargs())
        except BaseException:
            sl.kill()
            sl.wait()
            raise
        finally:
            if sl.stdout:
                sl.stdout.close()
        with self._lock:
            self._sl_proc, self._ff_proc = sl, ff
            stopped = self._stopped
        if stopped:
            self._terminate()
        logger.info("Started shared video/audio capture for %s (best)", self.url)
        return sl, ff

    def check_space(self) -> None:
        if shutil.disk_usage(self.media_dir).free < 512 * 1024**2:
            raise RuntimeError("Low disk space for video buffer")

    def discard_epoch(self, folder: Path) -> None:
        root = Path(self._temp.name).resolve()
        if folder.resolve().parent == root and folder.name.isdecimal():
            shutil.rmtree(folder, ignore_errors=True)

    def cleanup(self) -> None:
        self.stop()
        self._temp.cleanup()

    def _terminate(self) -> None:
        with self._lock:
            named = (("ffmpeg", self._ff_proc), ("streamlink", self._sl_proc))
            self._ff_proc = None
            self._sl_proc = None
        procs = [(name, p) for name, p in named if p is not None]
        for _, proc in procs:
            try:
                proc.kill()
            except OSError:
                pass
        for _, proc in procs:
            try:
                proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                pass

    def stop(self) -> None:
        self._stopped = True
        self._terminate()

    async def iter_pcm(self) -> AsyncIterator[tuple[bytes, float]]:
        """Yield fixed-size PCM chunks and their PTS (seconds from start)."""
        failures = 0
        while not self._stopped:
            loop = asyncio.get_running_loop()
            try:
                sl, ff = await loop.run_in_executor(None, self._start_pipeline)
            except Exception:
                logger.exception("Failed to start capture for %s", self.channel)
                raise

            assert ff.stdout is not None
            got_first = False
            self._bytes_total = 0

            try:
                while not self._stopped:
                    if not got_first:
                        try:
                            chunk = await asyncio.wait_for(
                                loop.run_in_executor(None, ff.stdout.read, CHUNK_BYTES),
                                timeout=FIRST_CHUNK_TIMEOUT_S,
                            )
                        except asyncio.TimeoutError:
                            logger.error(
                                "No PCM from ffmpeg within %.0fs for %s — "
                                "check streamlink/ffmpeg (ads, offline, auth)",
                                FIRST_CHUNK_TIMEOUT_S,
                                self.channel,
                            )
                            break
                    else:
                        try:
                            chunk = await asyncio.wait_for(
                                loop.run_in_executor(None, ff.stdout.read, CHUNK_BYTES), timeout=20)
                        except asyncio.TimeoutError:
                            logger.error("No PCM for 20s, restarting %s", self.channel)
                            break

                    if not chunk or len(chunk) < CHUNK_BYTES:
                        logger.warning(
                            "Capture stream ended for %s (bytes=%d)",
                            self.channel,
                            self._bytes_total,
                        )
                        break

                    if not got_first:
                        got_first = True
                        logger.info("First PCM chunk received for %s", self.channel)

                    pts = self._bytes_total / (self.sample_rate * 2)
                    self._bytes_total += len(chunk)
                    
                    if self._bytes_total % (CHUNK_BYTES * 500) < CHUNK_BYTES:
                        # ~every ~16s of audio
                        logger.info(
                            "Ingest %s: %.1fs audio",
                            self.channel,
                            pts,
                        )
                    yield chunk, pts
            finally:
                await loop.run_in_executor(None, self._terminate)

            if not self._stopped:
                failures = 0 if got_first else failures + 1
                if failures >= 3:
                    raise RuntimeError("No media after three attempts. Check channel and Streamlink.")
                await asyncio.sleep(RECONNECT_DELAY_S)
