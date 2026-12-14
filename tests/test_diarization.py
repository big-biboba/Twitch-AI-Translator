import unittest

import numpy as np

from backend.diarization import align


class SpeakerTests(unittest.TestCase):
    def test_turns_overlap_and_unknown(self):
        scores = np.array([[1, 0], [1, 0], [0, 1], [1, 1], [0, 0]])
        words = [(i * .08, i * .08 + .06, w)
                 for i, w in enumerate([" My", " name", " is", " Bob", "."])]
        turns = align(scores, words)
        self.assertEqual([t["speakers"] for t in turns], [[0], [1], [0, 1], []])
        self.assertEqual(turns[0]["text"], "My name")
        self.assertAlmostEqual(turns[0]["end"], .14)
        self.assertEqual(align(scores, ()), ())

    def test_stale_model_preference_does_not_limit_speakers(self):
        from backend.diarization import Options
        opts = Options.parse({"model": "legacy", "count": 0, "window": 10})
        self.assertEqual(opts, Options(window=10))
        self.assertEqual(opts.limit, 8)
        self.assertEqual(Options.parse({"count": 4}).limit, 4)

    def test_recorded_brief_overlap_does_not_split_sentence(self):
        from backend.pipeline import split_turns
        from backend.vad_stt import TranscriptResult
        turns = (dict(start=0, end=1.06, speakers=[0,1], text="And I think I'd be a"),
                 dict(start=1.06, end=2.98, speakers=[0], text="pretty good parent too, just saying."))
        t = TranscriptResult("", 0, 3, 0, np.zeros(48000), 0, speakers=turns, multi=True)
        [(offset, part)] = split_turns(t)
        self.assertEqual(part.text, "And I think I'd be a pretty good parent too, just saying.")
        self.assertEqual(part.speakers[0]["speakers"], [0])
        self.assertFalse(part.clean_reference)

    def test_speaker_limits_and_matching(self):
        from backend.diarization import Diarizer, Options
        d = Diarizer.__new__(Diarizer)
        d.options = Options.parse({"count":3})
        d.centers, d.used = {}, set()
        for i in range(3):
            self.assertEqual(d.match(np.zeros(3), np.eye(4)[i], set(), 200), i)
        self.assertIsNone(d.match(np.zeros(3), np.eye(4)[3], set(), 200))
        self.assertEqual(d.match(np.array([1,0,0]), np.eye(4)[2], set(), 200), 2)

    def test_reference_choice_needs_matching_pair(self):
        from backend.diarization import Samples
        pool = Samples()
        self.assertIsNone(pool.consider(None, "other", (74, np.array([0.,1.]))))
        self.assertIsNone(pool.consider(None, "first", (70, np.array([1.,0.]))))
        best = pool.consider(None, "best", (73, np.array([1.,0.])))
        self.assertEqual(best[3], "best")

    def test_sparse_roster_remaps_model_columns_and_forgets_disabled_history(self):
        from types import SimpleNamespace
        from backend.diarization import Diarizer, Options
        d = Diarizer.__new__(Diarizer)
        d.options = Options(verify=False)
        d.used, d.centers = {4}, {4: np.ones(2)}
        d.previous = np.eye(8, dtype=np.float32)[[4]*100]
        # Three successive raw model columns 5, 2 and 8. The first has a
        # strong historical vote for slot 5, disabled by the user.
        current = np.repeat(np.eye(8, dtype=np.float32)[[4,1,7]], 100, axis=0)
        model = SimpleNamespace(predict=lambda *_: (np.eye(8)[[4]*100], current, 100))
        d.model = model
        t = SimpleNamespace(audio=np.zeros(48000), words=[(i,i+1," word") for i in range(3)])
        turns = d.turns(t, 0, (1,3,4,5,7))
        self.assertEqual([x["speakers"] for x in turns], [[0],[2],[6]])
        self.assertNotIn(4, d.centers)
        self.assertEqual(d.used, {0,2,6})
        self.assertEqual(d.turns(t, 3, tuple(range(8))), ())
        self.assertFalse(d.used)

    def test_separate_clean_take_beats_spliced_candidate(self):
        from backend.diarization import Samples
        pool = Samples()
        pool.fragments = [(np.zeros(16000),"stale fragment"),(np.ones(64000),"continuous phrase")]
        audio, text = pool.candidate()
        self.assertEqual(text,"continuous phrase")
        self.assertEqual(len(audio),64000)

    def test_reference_cleaner_compensates_delay(self):
        from unittest.mock import patch
        from backend.diarization import enhance_reference
        audio = np.linspace(-.4,.4,61311,dtype=np.float32)
        with patch("backend.diarization.denoiser") as denoise:
            denoise.return_value.enhance.side_effect = lambda x, **kw: np.pad(x,(480,0))[:-480]
            np.testing.assert_array_equal(enhance_reference(None,audio),audio)

