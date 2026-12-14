import asyncio
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from backend.pipeline import DubPipeline, SessionParams
from backend.stream_ingest import StreamIngest


class TimingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.send = AsyncMock()
        self.pipe = DubPipeline(
            SimpleNamespace(sample_rate=16000), SessionParams("test", 20, 0, False),
            self.send, vad=Mock(pending_pts=None), stt=AsyncMock(), translator=Mock(), tts=AsyncMock()
        )
        self.pipe.translator.translate = AsyncMock()
        self.pipe.epoch = 1

    async def test_capture_clock(self):
        async def blocks():
            for _ in range(2):
                for i in range(125):
                    yield bytes(1024), i * 512 / 16000
        self.pipe.vad.feed.return_value = []
        with patch("backend.pipeline.StreamIngest") as ingest:
            ingest.return_value.iter_pcm.return_value = blocks()
            ingest.return_value.media_dir = Path("tests")
            await self.pipe._run()
        messages = [call.args[0] for call in self.send.await_args_list]
        self.assertEqual([m["epoch"] for m in messages if m["type"] == "capture"], [2, 3])
        self.assertEqual(self.pipe.vad.reset.call_count, 2)
        self.assertEqual(self.pipe.vad.feed.call_args_list[0].kwargs["pts"], 0.032)
        self.assertGreater(messages[-1]["ready"], 3.5)

    def test_silence_and_pending_speech(self):
        self.assertEqual(self.pipe._progress(26)["ready"], 26)
        self.pipe.vad.pending_pts = 15
        self.assertEqual(self.pipe._progress(26)["ready"], 15)
        self.pipe._pending[1] = (4, "tts")
        self.pipe._pending[2] = (8, "llm")
        self.assertEqual(self.pipe._progress(26)["ready"], 4)
        self.assertEqual(self.pipe._progress(26)["stage"], "tts")

    async def test_per_speaker_audio_and_overlap(self):
        import numpy as np
        from backend.vad_stt import TranscriptResult
        from backend.pipeline import split_turns

        p = self.pipe
        p.update_params(multi=True, speaker_profiles=[
            {"clone": True}, {"voice": "library"}, {"clone": True}
        ])
        p.tts.has_voice = Mock(return_value=False)
        p.tts.load_saved_voice.return_value = False
        p.settings.temp_dir = Path("temp")
        p.tts.synthesize.return_value = (b"audio", 1)
        audio = np.arange(16 * 16000)
        turns = tuple(dict(start=i*4, end=i*4+4, speakers=ids, text=f"speaker {i}")
                      for i, ids in enumerate(([0], [1], [0, 1], [2])))
        transcript = TranscriptResult("all", .1, 16, 0, audio, 0, speakers=turns, multi=True)
        with patch("backend.pipeline.prepare_reference", side_effect=lambda _, x, v: (x, (90, np.array([1., 0.])))):
            for offset, part in split_turns(transcript):
                slot, key, _, clone = p._voice(part)
                if clone:
                    await p._prepare_sample(slot, key, part)
                await p._synthesize(10+offset, 1, part, 0, part.text, 0)
        calls = p.tts.maybe_collect_reference.await_args_list
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0].args[0], calls[1].args[0])
        np.testing.assert_array_equal(calls[1].args[1], audio[12*16000:])
        keys = [c.kwargs["channel"] for c in p.tts.synthesize.await_args_list]
        self.assertEqual(keys, [calls[0].args[0], "library", None, calls[1].args[0]])
        self.assertEqual([c.args[0]["pts_start"] for c in self.send.await_args_list], [10,14,18,22])

    async def test_short_turns_collect_before_llm_and_reset(self):
        import numpy as np
        from backend.vad_stt import TranscriptResult
        p = self.pipe
        p.update_params(multi=True, speaker_profiles=[{"clone":True}]*2)
        p.tts.has_voice = Mock(return_value=False)
        p.tts.load_saved_voice.return_value = False
        p.tts.maybe_collect_reference.return_value = True
        p.settings.temp_dir = Path("temp")
        release = asyncio.Event()
        async def stalled(*args, **kwargs):
            await release.wait()
            return "translation"
        p.translator.translate.side_effect = stalled
        worker = asyncio.create_task(p._worker(1))
        async def feed(i, speaker, text):
            tr = TranscriptResult(text, .05, 2, 0, np.full(32000, .1, np.float32), 0,
                                  speakers=({"speakers":[speaker]},), multi=True)
            await p._queues[1].put((i, i*2, ([(0,tr)], 0)))
            await p._queues[1].join()
            await p._queues[2].get_nowait()[2][0][-1]
        try:
            with patch("backend.pipeline.prepare_reference", side_effect=lambda _, x, v: (x, (90, None))):
                await feed(1,0,"old sample")
                p.reclone(0)
                await feed(2,0,"first")
                await feed(3,1,"other")
                p.tts.maybe_collect_reference.assert_not_called()
                await feed(4,0,"second")
                call=p.tts.maybe_collect_reference.await_args
                self.assertEqual(call.args[2],"first second")
                self.assertEqual(len(call.args[1]),65280)
                self.assertEqual(p._statuses["0"]["state"],"ready")
                self.assertEqual(p._statuses["1"]["seconds"],2)
        finally:
            release.set()
            await p._cancel([worker])

    async def test_independent_speaker_requests_and_ordered_audio(self):
        from backend.translator import ContextualTranslator
        from backend.vad_stt import TranscriptResult
        p = self.pipe
        p.translator = ContextualTranslator(base_url="http://localhost", api_key="", model="test")
        release, second = asyncio.Event(), asyncio.Event()
        prompts = []

        async def completion(**kwargs):
            prompt = kwargs["messages"][1]["content"]
            prompts.append(prompt)
            if prompt.endswith("first"):
                await release.wait()
            if prompt.endswith("second"):
                second.set()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        p.tts.synthesize.return_value = (b"audio", 1)
        p.translator._client.chat.completions.create = completion
        workers = [asyncio.create_task(p._worker(i)) for i in [1,2]]
        try:
            for i, word in enumerate(["first", "second", "third"]):
                t = TranscriptResult(word, 0, 1, 0, None, 0, speakers=({"speakers":[i%2]},), multi=True)
                p._queues[1].put_nowait((i, i, ([(0,t)], 0)))
            await asyncio.wait_for(second.wait(), 2)
            self.assertEqual(len(prompts), 2)
            self.assertFalse(self.send.called)
            release.set()
            await asyncio.wait_for(p._queues[2].join(), 2)
            self.assertIn("first", prompts[2])
            self.assertNotIn("second", prompts[2])
            self.assertEqual([c.args[0]["pts_start"] for c in self.send.await_args_list], [0,1,2])
        finally:
            await p._cancel(workers)
            await p.translator.close()

    async def test_reclone_only_one_speaker(self):
        p = self.pipe
        p.update_params(multi=True, speaker_profiles=[{"clone":True},{"voice":"library"}])
        before = [p.speaker_key(i) for i in range(2)]
        self.assertTrue(p.reclone(0))
        self.assertNotEqual(before[0], p.speaker_key(0))
        self.assertEqual(before[1], p.speaker_key(1))
        self.assertEqual(p.params.profiles[1], ("library", False))
        self.assertFalse(p.reclone(-1))

    async def test_all_eight_profiles_and_disabled_speaker(self):
        p = self.pipe
        profiles = [{"voice": f"test{i}"} for i in range(8)]
        profiles[6]["enabled"] = False
        p.update_params(multi=True, speaker_profiles=profiles, diarization={"count":0})
        self.assertEqual(p.params.options.limit, 8)
        self.assertTrue(p._muted(SimpleNamespace(speakers=({"speakers":[6]},))))
        self.assertFalse(p._muted(SimpleNamespace(speakers=({"speakers":[7]},))))
        self.assertTrue(p.reclone(7))
        self.assertEqual(p.params.profiles[7], ("", True))
        p.update_params(diarization={"count":4})
        self.assertEqual(p.params.options.limit, 4)
        self.assertFalse(p.reclone(7))

    async def test_disabling_slot_during_cleaning_cancels_registration(self):
        import numpy as np
        import threading
        from backend.vad_stt import TranscriptResult
        p = self.pipe
        p.settings.temp_dir = Path("temp")
        p.tts.has_voice = Mock(return_value=False)
        p.tts.load_saved_voice.return_value = False
        p.update_params(multi=True, speaker_profiles=[{"clone":True}]*8)
        old = p.speaker_key(4)
        part = TranscriptResult("original speech", .1, 4, 0, np.zeros(64000), 0,
                                speakers=({"speakers":[4]},), multi=True)
        started, release = threading.Event(), threading.Event()
        def process(folder,audio,verify):
            started.set()
            release.wait(5)
            return audio, (95,None)
        with patch("backend.pipeline.prepare_reference", side_effect=process):
            task = asyncio.create_task(p._prepare_sample("4",old,part))
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            p.update_params(speaker_profiles=[{"clone":True,"enabled":i<3} for i in range(8)])
            release.set()
            await task
        self.assertFalse(p.reclone(4))
        self.assertNotIn("4",p._progress(5)["voices"])
        self.assertNotIn(old,p._samples)
        self.assertNotEqual(p.speaker_key(4),old)
        self.assertFalse(p._voice(part)[3])
        p.tts.maybe_collect_reference.assert_not_called()

    async def test_queued_language_switch(self):
        p = self.pipe
        p.tts.synthesize.return_value = (b"wav", 1)
        p.translator.translate.side_effect = lambda text, target: target + " " + text
        p.update_params(target="ja")
        phrase = SimpleNamespace(text="hello", duration_s=1)
        worker = asyncio.create_task(p._worker(1))
        try:
            await p._queues[1].put((1, 0, ([(0, phrase)], 0)))
            await p._queues[1].join()
            p.update_params(target="es")
            await p._queues[1].put((2, 1, ([(0, phrase)], 0)))
            await p._queues[1].join()
            tts = asyncio.create_task(p._worker(2))
            try:
                await asyncio.wait_for(p._queues[2].join(), 2)
            finally:
                await p._cancel([tts])
            self.assertEqual([c.kwargs["language"] for c in p.tts.synthesize.await_args_list],
                             ["Japanese", "Spanish"])
            self.assertEqual([c.args[0]["translated_text"] for c in self.send.await_args_list],
                             ["ja hello", "es hello"])
        finally:
            await p._cancel([worker])

    async def test_japanese_retry_and_no_original_fallback(self):
        from backend.translator import ContextualTranslator, TranslationError
        translator = ContextualTranslator(base_url="http://localhost", api_key="", model="test")
        def result(text):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        create = AsyncMock(side_effect=[result("Привет"), result("こんにちは"), result(""), result("Привет")])
        translator._client.chat.completions.create = create
        try:
            self.assertEqual(await translator.translate("Привет", target="ja"), "こんにちは")
            for m in create.await_args.kwargs["messages"]:
                self.assertIn("Japanese", m["content"])
            with self.assertRaises(TranslationError):
                await translator.translate("Привет", target="ja")
            create.side_effect = TimeoutError()
            with self.assertRaises(TranslationError):
                await translator.translate("Привет", target="ja")
        finally:
            await translator.close()

    async def test_language_prompts_and_history(self):
        from backend.translator import ContextualTranslator, TARGETS
        translator = ContextualTranslator(base_url="http://localhost", api_key="", model="test")
        create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="English: Hi"))]))
        translator._client.chat.completions.create = create
        try:
            self.assertEqual(await translator.translate("первый", target="en", speaker=1), "Hi")
            await translator.translate("second", target="fr", speaker=1)
            messages = create.await_args.kwargs["messages"]
            for message in messages:
                self.assertIn("French", message["content"])
                self.assertNotIn("Russian", message["content"])
                self.assertNotIn("первый", message["content"])
            await translator.translate("третий", target="en", speaker=1)
            self.assertIn("первый", create.await_args.kwargs["messages"][1]["content"])
            await translator.translate("test")
            self.assertIn("Russian", create.await_args.kwargs["messages"][0]["content"])
            popup = (Path(__file__).parents[1] / "extension/popup.js").read_text(encoding="utf-8")
            self.assertIn('const targets = "' + " ".join(TARGETS) + '"', popup)
        finally:
            await translator.close()

    async def test_parallel_stages_order_and_native_speed(self):
        p = self.pipe
        tts_started = asyncio.Event()
        release = asyncio.Event()

        async def synthesize(text, **kwargs):
            self.assertNotIn("target_duration_s", kwargs)
            tts_started.set()
            await release.wait()
            return b"wav", 6

        p.tts.synthesize.side_effect = synthesize
        p.stt.transcribe.side_effect = lambda seg: SimpleNamespace(text=str(seg), duration_s=2)
        p.translator.translate.side_effect = lambda text, **kwargs: "translated " + text
        workers = [asyncio.create_task(p._worker(i)) for i in range(3)]
        try:
            for i in range(3):
                p._pending[i] = (i * 2, "stt")
                p._queues[0].put_nowait((i, i * 2, i))
            await asyncio.wait_for(tts_started.wait(), 2)
            await asyncio.wait_for(p._queues[1].join(), 2)
            self.assertEqual(p.translator.translate.await_count, 3)
            self.assertEqual(p._progress(20)["ready"], 0)
            release.set()
            await asyncio.wait_for(p._queues[2].join(), 2)
            messages = [call.args[0] for call in self.send.await_args_list]
            self.assertEqual([m["pts_start"] for m in messages], [0, 2, 4])
            self.assertTrue(all(m["duration_s"] == 6 and m["tts_speed"] == 1 for m in messages))
            self.assertEqual(p._progress(20)["ready"], 20)
        finally:
            await p._cancel(workers)


@unittest.skipUnless(shutil.which("ffmpeg"), "requires ffmpeg")
class MediaTest(unittest.TestCase):
    def test_shared_source(self):
        source = StreamIngest("test")
        self.addCleanup(source.cleanup)
        stream = subprocess.check_output([
            "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25",
            "-f", "lavfi", "-i", "sine=f=440:r=48000", "-t", "6", "-c:v", "libx264",
            "-g", "50", "-c:a", "aac", "-f", "mpegts", "pipe:1",
        ])
        pcm = subprocess.check_output(source.ffmpeg_command(), cwd=source.media_dir, input=stream)
        self.assertAlmostEqual(len(pcm) / 32000, 6, delta=0.25)
        init = (source.media_dir / "init.mp4").read_bytes()
        self.assertIn(b"avcC", init)
        self.assertIn(b"mp4a", init)
        fragments = [(source.media_dir / f"part{i}.m4s").read_bytes() for i in range(3)]
        self.assertTrue(all(b"moof" in f and b"mdat" in f for f in fragments))
        decoded = subprocess.check_output([
            "ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-map", "0:a", "-ar", "16000",
            "-ac", "1", "-f", "s16le", "pipe:1",
        ], input=init + b"".join(fragments))
        self.assertAlmostEqual(len(decoded) / 32000, len(pcm) / 32000, delta=0.25)
