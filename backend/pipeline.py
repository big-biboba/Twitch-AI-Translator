"""Pipeline orchestrator: ingest → VAD → STT → LLM → TTS → WebSocket schedule."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import secrets
import time
from pathlib import Path
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from backend.config import Settings
from backend.diarization import Diarizer, Options, Samples, prepare_reference
from backend.stream_ingest import StreamIngest
from backend.translator import ContextualTranslator, TARGETS, TranslationError, target_code
from backend.tts_worker import OmniVoiceAdapter
from backend.vad_stt import SileroVADSegmenter, WhisperSTT

logger = logging.getLogger(__name__)

SendFn = Callable[[dict[str, Any] | bytes], Awaitable[None]]


@dataclass
class SessionParams:
    channel: str
    target_delay_s: float
    offset_calibration_s: float
    clone_voice: bool
    selected_voice: str = ""
    multi: bool = False
    profiles: tuple = ()
    options: Options = Options()
    muted: tuple = ()
    target: str = "ru"


def split_turns(transcript):
    """Keep ambiguous words, but never use them to train a speaker voice."""
    turns = transcript.speakers
    if not turns:
        return [(0, transcript)]
    # Ignore brief changes without sustained evidence. Never register the
    # resulting mixed waveform as a reference, even if it has a clear majority.
    durations = {}
    for turn in turns:
        if len(turn["speakers"]) == 1:
            speaker = turn["speakers"][0]
            durations[speaker] = durations.get(speaker, 0) + turn["end"] - turn["start"]
    if durations:
        winner = max(durations, key=durations.get)
        stable = {key for key, seconds in durations.items() if seconds >= .65}
        stable.add(winner)
        merged = []
        for i, t in enumerate(turns):
            ids = t["speakers"]
            span = t["end"] - t["start"]
            if (len(ids) != 1 and span <= 1.25) or (len(ids) == 1 and (ids[0] not in stable or span < .4)):
                left = merged[-1]["speakers"] if merged and len(merged[-1]["speakers"]) == 1 else []
                right = next((v["speakers"] for v in turns[i+1:]
                              if len(v["speakers"]) == 1 and v["speakers"][0] in stable), [])
                target = left or right
                if left and right and left != right:
                    target = right if merged[-1]["text"].rstrip().endswith((".", "!", "?")) else left
                if target and (not ids or len(ids) == 1 or target[0] in ids):
                    t = dict(t, speakers=target, uncertain=True)
            merged.append(t)
        turns = merged
    groups = []
    for turn in turns:
        ids = turn["speakers"]
        speaker = ids[0] if len(ids) == 1 else None
        if groups and groups[-1][0] == speaker:
            groups[-1][1].append(turn)
        else:
            groups.append((speaker, [turn]))
    parts = []
    for _, group in groups:
        start, end = group[0]["start"], group[-1]["end"]
        audio = transcript.audio[round(start * 16000):round(end * 16000)]
        local = tuple(dict(t, start=t["start"] - start, end=t["end"] - start) for t in group)
        parts.append((start, replace(transcript, speakers=local, words=(),
                                     clean_reference=not any(t.get("uncertain") for t in group),
                                     text=" ".join(t["text"] for t in group),
                                     duration_s=len(audio) / 16000, audio=audio)))
    return parts


class DubPipeline:
    """One active dubbing session tied to a WebSocket client."""

    def __init__(
        self,
        settings: Settings,
        params: SessionParams,
        send: SendFn,
        *,
        vad: SileroVADSegmenter,
        stt: WhisperSTT,
        translator: ContextualTranslator,
        tts: OmniVoiceAdapter,
    ) -> None:
        self.settings = settings
        self._session = secrets.token_hex(5)
        self._voice_versions = [0] * 8
        self._samples = {}
        self._sample_locks = {}
        self._statuses = {}
        self._generation = 0
        self._translations = set()
        self.params = params
        self.send = send
        self.vad = vad
        self.stt = stt
        self.translator = translator
        self.tts = tts
        self._ingest: StreamIngest | None = None
        self._task: asyncio.Task | None = None
        self._stopped = False
        self.epoch = 0
        self._pending: dict[int, tuple[float, str]] = {}
        self._queues = [asyncio.Queue(maxsize=64) for _ in range(3)]
        self._credits = asyncio.Semaphore(24)
        self._stage_error = ""

    def update_params(
        self,
        *,
        target_delay_s: float | None = None,
        offset_calibration_s: float | None = None,
        clone_voice: bool | None = None,
        selected_voice: str | None = None,
        multi=None, speaker_profiles=None, diarization=None, target=None,
    ) -> None:
        if target is not None:
            if self.params.target != target_code(target):
                logger.info("Translation target changed: %s -> %s", self.params.target, target_code(target))
            self.params.target = target_code(target)
        if target_delay_s is not None:
            self.params.target_delay_s = float(target_delay_s)
        if offset_calibration_s is not None:
            self.params.offset_calibration_s = float(offset_calibration_s)
        if clone_voice is not None:
            self.params.clone_voice = bool(clone_voice)
        if selected_voice is not None:
            self.params.selected_voice = selected_voice
        if isinstance(multi, bool):
            self.params.multi = multi
        if diarization is not None:
            options = Options.parse(diarization)
            if options != self.params.options:
                self.params.options = options
                self._generation += 1
                self._voice_versions = [v+1 for v in self._voice_versions]
                self._samples.clear()
                self._statuses.clear()
        if isinstance(speaker_profiles, list):
            previous = self.params.muted
            self.params.muted = tuple(i for i, p in enumerate(speaker_profiles[:8])
                                      if isinstance(p, dict) and p.get("enabled") is False)
            for i in set(self.params.muted) - set(previous):
                self._samples.pop(self.speaker_key(i), None)
                self._statuses.pop(str(i), None)
                self._voice_versions[i] += 1
            profiles = []
            for item in speaker_profiles[:8]:
                item = item if isinstance(item, dict) else {}
                key = str(item.get("voice", ""))
                profiles.append((key if re.fullmatch(r"[a-zA-Z0-9_]{1,64}", key) else "",
                                 item.get("clone") is True))
            self.params.profiles = tuple(profiles)

    def speaker_key(self, index):
        suffix = self._voice_versions[index]
        return f"{self.params.channel}_{self._session}_{self.epoch}_spk{index+1}_{suffix}"

    def reclone(self, index):
        if index is None and not self.params.multi:
            self._samples.pop(self.params.channel, None)
            self._statuses["single"] = {"state":"reset", "seconds":0}
            self.tts.clear_channel(self.params.channel, delete_files=True)
            self.params.selected_voice = ""
            self.params.clone_voice = True
        elif self.params.multi and type(index) is int and 0 <= index < self.params.options.limit and index not in self.params.muted:
            # Rotate key so an in-flight registration cannot undo the reset.
            self._statuses[str(index)] = {"state":"reset", "seconds":0}
            self._samples.pop(self.speaker_key(index), None)
            self._voice_versions[index] += 1
            profiles = list(self.params.profiles) + [("", False)] * 8
            profiles[index] = ("", True)
            self.params.profiles = tuple(profiles[:8])
        else:
            return False
        return True

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stopped = False
        self.translator.clear()
        self._task = asyncio.create_task(self._run(), name=f"pipeline:{self.params.channel}")

    async def stop(self) -> None:
        self._stopped = True
        ingest = self._ingest
        if ingest:
            await asyncio.to_thread(ingest.stop)
        task = self._task
        self._task = None
        if task:
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=3)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

    def acknowledge(self, epoch: int) -> None:
        if epoch == self.epoch:
            self._credits.release()

    async def _media(self, folder: Path, epoch: int) -> None:
        # Credit-based delivery keeps long pauses on disk instead of filling MSE.
        index = -1
        while epoch == self.epoch:
            await self._credits.acquire()
            path = folder / ("init.mp4" if index < 0 else f"part{index}.m4s")
            deadline = time.monotonic() + 25
            while not path.exists() or (index < 0 and not (folder / "part0.m4s").exists()):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Waiting for {path.name}")
                await asyncio.sleep(0.1)
            data = await asyncio.to_thread(path.read_bytes)
            await self.send(epoch.to_bytes(4, "big") + data)
            path.unlink(missing_ok=True)
            index += 1

    def _progress(self, end: float) -> dict:
        # Silence is ready immediately. Never advance past an unfinished phrase.
        ready, stage = next(iter(self._pending.values()), (end, "live"))
        speech = self.vad.pending_pts
        if speech is not None and speech < ready:
            ready, stage = speech, "vad"
        return dict(type="progress", epoch=self.epoch, captured=end, ready=ready,
                    voices=self._statuses.copy(), stage=stage, pending=len(self._pending), error=self._stage_error)

    async def _run(self) -> None:
        workers = []
        previous_folder = None
        rate = self.settings.sample_rate
        try:
            self._ingest = StreamIngest(self.params.channel, sample_rate=rate)
            async for pcm, pts in self._ingest.iter_pcm():
                if self._stopped:
                    break
                if pts == 0:
                    await self._cancel(workers)
                    if previous_folder and previous_folder != self._ingest.media_dir:
                        await asyncio.to_thread(self._ingest.discard_epoch, previous_folder)
                    previous_folder = self._ingest.media_dir
                    self.epoch += 1
                    self._samples.clear()
                    self._statuses.clear()
                    self._credits = asyncio.Semaphore(24)
                    self._pending.clear()
                    self._stage_error = ""
                    self._queues = [asyncio.Queue(maxsize=64) for _ in range(3)]
                    self.vad.reset()
                    self.translator.clear()
                    await self.send({"type": "capture", "epoch": self.epoch})
                    workers = [asyncio.create_task(self._media(self._ingest.media_dir, self.epoch))]
                    workers.extend(asyncio.create_task(self._worker(i)) for i in range(3))
                    next_disk_check = next_report = 0
                    seq = 0
                for worker in workers:
                    if worker.done():
                        worker.result()
                end = pts + len(pcm) / (2 * rate)
                for seg in self.vad.feed(pcm, arrival_mono=time.monotonic(), pts=end):
                    seq += 1
                    self._pending[seq] = (seg.pts_start, "stt")
                    if self._queues[0].full():
                        raise RuntimeError("Translation queue overloaded (64 pending speech segments)")
                    self._queues[0].put_nowait((seq, seg.pts_start, seg))
                if end >= next_report:
                    if end >= next_disk_check:
                        await asyncio.to_thread(self._ingest.check_space)
                        next_disk_check = end + 10
                    await self.send(self._progress(end))
                    next_report = end + 0.5
                await asyncio.sleep(0)
        except Exception as exc:
            logger.exception("Pipeline failed for %s", self.params.channel)
            await self.send({"type": "error", "message": f"Pipeline: {exc}"})
        finally:
            await self._cancel(workers)
            if self._ingest:
                await asyncio.to_thread(self._ingest.cleanup)

    async def _cancel(self, tasks: list) -> None:
        tasks = [*tasks, *self._translations]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _translate_turn(self, transcript, target):
        started = time.perf_counter()
        if getattr(transcript, "multi", False):
            ids = transcript.speakers[0]["speakers"] if transcript.speakers else []
            speaker = ids[0] if len(ids) == 1 else "unknown"
            text = await self.translator.translate(transcript.text, speaker=speaker, target=target)
        else:
            text = await self.translator.translate(transcript.text, target=target)
        return text, time.perf_counter() - started, target

    async def _worker(self, i: int) -> None:
        # One FIFO consumer per stage: preserve translation context and dub order
        # while inference for different phrases overlaps.
        queue = self._queues[i]
        stages = ("stt", "llm", "tts")
        generation = -1
        diarizer = None
        failed = False
        while True:
            seq, pts, payload = await queue.get()
            try:
                start = time.perf_counter()
                if i == 0:
                    if generation != self._generation:
                        generation = self._generation
                        diarizer = None
                        failed = False
                    multi = self.params.multi
                    if multi:
                        transcript = await self.stt.transcribe(payload, timestamps=True)
                    else:
                        transcript = await self.stt.transcribe(payload)
                    if transcript is None:
                        self._pending.pop(seq, None)
                        continue
                    if multi:
                        transcript.multi = True
                    if multi and not failed:
                        try:
                            if diarizer is None:
                                diarizer = await asyncio.to_thread(Diarizer, self.settings, self.params.options)
                            muted = self.params.muted
                            transcript.speakers = await asyncio.to_thread(diarizer.turns, transcript, pts, muted)
                            if self.params.muted != muted:
                                self._pending.pop(seq, None)
                                continue
                            logger.info("Nemotron %.2fs %s", pts, transcript.speakers)
                        except Exception:
                            logger.exception("Diarization unavailable")
                            failed = True
                            await self.send({"type": "error", "recoverable": True,
                                             "message": "Diarization unavailable"})
                    if generation != self._generation:
                        self._pending.pop(seq, None)
                        continue
                    parts = split_turns(transcript) if multi else [(0, transcript)]
                    for _, part in parts:
                        part.generation = generation
                    result = (parts, time.perf_counter() - start)
                elif i == 1:
                    parts, stt_s = payload
                    result = []
                    for offset, transcript in parts:
                        if self._muted(transcript):
                            continue
                        task = asyncio.create_task(self._translate_turn(transcript, self.params.target))
                        self._translations.add(task)
                        task.add_done_callback(self._translations.discard)
                        sample = None
                        slot, key, selected, clone = self._voice(transcript)
                        if clone and not selected:
                            sample = asyncio.create_task(self._prepare_sample(slot, key, transcript))
                            self._translations.add(sample)
                            sample.add_done_callback(self._translations.discard)
                        result.append((offset, transcript, stt_s, task, sample))
                else:
                    # Tasks run concurrently across segments. Consume in PTS order.
                    for offset, transcript, stt_s, task, sample in payload:
                        if sample is not None:
                            await sample
                        try:
                            text, llm_s, target = await task
                        except TranslationError as exc:
                            logger.warning("Translation skipped at %.2fs: %s", pts+offset, exc)
                            await self.send({"type": "error", "message": str(exc),
                                             "stage": "llm", "recoverable": True})
                            continue
                        self._pending[seq] = (pts + offset, "tts")
                        await self._synthesize(pts + offset, self.epoch, transcript, stt_s, text, llm_s, target)
                    self._stage_error = ""
                    self._pending.pop(seq, None)
                    continue
                self._pending[seq] = (pts, "llm")
                await self._queues[i + 1].put((seq, pts, result))
            except Exception:
                logger.exception("Failed %s at %.2fs", stages[i], pts)
                self._stage_error = f"{stages[i]} failed at {pts:.1f}s"
                self._pending.pop(seq, None)
                await self.send({"type": "error", "message": self._stage_error, "recoverable": True})
            finally:
                queue.task_done()

    def _muted(self, transcript):
        turns = getattr(transcript, "speakers", ())
        limit = self.params.options.limit
        return (getattr(transcript, "generation", self._generation) != self._generation or
                (getattr(transcript, "multi", False) and
                 all(i in self.params.muted for i in range(limit))) or
                any(i in self.params.muted or i >= limit for t in turns for i in t["speakers"]))

    async def _prepare_sample(self, slot, key, transcript):
        async with self._sample_locks.setdefault(slot, asyncio.Lock()):
            if self._muted(transcript) or self._voice(transcript) != (slot, key, "", True):
                return
            try:
                await self._collect(slot, key, transcript)
            except Exception:
                logger.exception("Could not prepare reference for %s", key)
                if self._voice(transcript) == (slot, key, "", True):
                    self._statuses[slot] = {"state": "error"}

    async def _collect(self, slot, key, transcript):
        if self.tts.has_voice(key) or await self.tts.load_saved_voice(key):
            if self._muted(transcript) or self._voice(transcript) != (slot, key, "", True):
                return
            if self._statuses.get(slot, {}).get("id") != key:
                self._statuses[slot] = {"id": key, "state": "ready"}
            return
        pool = self._samples.setdefault(key, Samples())
        before = pool.seconds
        pool.append(transcript)
        candidate = pool.candidate()
        status = self._statuses[slot] = {
            "state": "collecting" if pool.seconds > before else "waiting",
            "seconds": round(pool.seconds, 1), "count": len(pool.fragments),
        }
        logger.info("Reference %s: %.2fs from %d cuts", key, pool.seconds, len(pool.fragments))
        if candidate is None:
            return
        audio, text = candidate
        status["state"] = "checking"
        audio, result = await asyncio.to_thread(prepare_reference, self.settings.temp_dir / "nemotron",
                                                audio, self.params.options.verify)
        if (self._samples.get(key) is not pool or self._muted(transcript)
                or self._voice(transcript) != (slot, key, "", True)):
            return
        best = pool.consider(audio, text, result)
        if best is None:
            if result is None:
                # A bad fragment must not poison all future candidates.
                pool.fragments.pop(0)
                status["state"] = "rejected"
            else:
                pool.fragments.clear()
                status["state"] = "matching"
            status["seconds"] = round(pool.seconds, 1)
            logger.info("Reference %s: %s", key, status["state"])
            return
        score, _, audio, text = best
        status["state"] = "registering"
        duration = len(audio) / 16000
        ok = await self.tts.maybe_collect_reference(
            key, audio, text, duration_s=duration, no_speech_prob=0, enabled=True)
        if ok:
            status.update(state="ready", id=key, quality=score, cleaned=True, duration=round(duration, 1))
            self._samples.pop(key, None)
        else:
            status["state"] = "error"

    def _voice(self, transcript):
        slot = "single"
        selected = (self.params.selected_voice or "").strip()
        clone = self.params.clone_voice
        key = self.params.channel
        if getattr(transcript, "multi", False):
            ids = transcript.speakers[0]["speakers"] if transcript.speakers else []
            selected, clone = "", False
            if len(ids) == 1 and not self._muted(transcript) and ids[0] < len(self.params.profiles):
                index = ids[0]
                selected, clone = self.params.profiles[index]
                key = self.speaker_key(index)
                slot = str(index)
        return slot, key, selected, clone

    async def _synthesize(self, pts_start, epoch, transcript, stt_s, translated, llm_s, target=None):
        if self._muted(transcript):
            return
        _, key, selected, clone = self._voice(transcript)
        t_tts0 = time.perf_counter()
        voice_key = selected or (key if clone else "")
        if voice_key:
            try:
                await self.tts.load_saved_voice(voice_key)
            except Exception:
                logger.exception("Could not load saved voice %s; using default", voice_key)
        logger.info("TTS voice_key=%s clone=%s", voice_key or "default", clone)
        target = target_code(target or self.params.target)
        wav_bytes, audio_dur = await self.tts.synthesize(
            translated,
            language=TARGETS[target],
            channel=voice_key or None,
            clone_voice=bool(voice_key),
        )
        tts_s = time.perf_counter() - t_tts0

        if epoch != self.epoch or self._muted(transcript):
            return
        await self.send(
            {
                "type": "dub",
                "pts_start": pts_start,
                "original_text": transcript.text,
                **({"speaker_turns": transcript.speakers} if getattr(transcript, "speakers", ()) else {}),
                "translated_text": translated,
                "target": target,
                "duration_s": audio_dur,
                "source_duration_s": transcript.duration_s,
                "tts_speed": 1.0,
                "epoch": epoch,
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "audio_format": "wav",
                "timings": {
                    "stt_s": round(stt_s, 3),
                    "llm_s": round(llm_s, 3),
                    "tts_s": round(tts_s, 3),
                },
            }
        )
