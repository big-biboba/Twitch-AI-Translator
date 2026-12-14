"""Rolling Nemotron inference and session-local speaker matching at 16 kHz."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def align(scores, words, step=.08, ambiguous=None):
    """Group adjacent words by speaker, with seconds relative to the VAD start."""
    turns = []
    for start, end, word in words:
        first = max(0, int(start / step))
        frames = scores[first:max(first + 1, int(np.ceil(end / step)))]
        active = np.flatnonzero(frames.mean(0) >= .5).tolist() if len(frames) else []
        uncertain = ambiguous is not None and (len(active) != 1 or
            ambiguous[first:first+len(frames)].sum() >= 5)
        if turns and turns[-1]["speakers"] == active and bool(turns[-1].get("uncertain")) == uncertain:
            turns[-1]["end"] = end
            turns[-1]["text"] += word
        else:
            turns.append(dict(start=start, end=end, speakers=active, text=word.lstrip()))
            if uncertain:
                turns[-1]["uncertain"] = True
    return tuple(turns)


@dataclass(frozen=True)
class Options:
    count: int = 0
    window: int = 30
    verify: bool = True
    filter_overlap: bool = True

    @property
    def limit(self):
        return min(8, self.count or 8)

    @classmethod
    def parse(cls, data):
        data = data if isinstance(data, dict) else {}
        count = data.get("count")
        window = data.get("window")
        return cls(
            count=count if type(count) is int and 0 <= count <= 8 else 0,
            window=window if type(window) is int and window in (10, 20, 30) else 30,
            verify=data.get("verify") is not False,
            filter_overlap=data.get("filterOverlap") is not False,
        )


@lru_cache(maxsize=6)
def session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def infer(model, data):
    return model.run(None, {model.get_inputs()[0].name: data})[0]


class Nemotron:
    def __init__(self, folder, window):
        self.embed = session(folder / "embed.onnx")
        self.step = session(folder / "step_int8.onnx")
        self.filters = np.fromfile(folder / "mel_filters.bin", np.float32).reshape(128, 257)
        self.window = window * 100
        self.taper = np.pad(np.hanning(400).astype(np.float32), 56)
        self.history = np.empty((0, 512), np.float32)
        self.last_end = None

    def predict(self, audio, pts):
        gap = max(0, pts - self.last_end) if self.last_end is not None else 0
        self.last_end = pts + len(audio) / 16000
        # Keep pauses on the same 80 ms grid as cached embeddings.
        pad = min(self.window // 8, round(gap / .08)) * 1280
        x = np.pad(audio.astype(np.float32), (pad, 0))
        x[1:] -= .97 * x[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 256), 512)[::160][:-1]
        power = np.abs(np.fft.rfft(frames * self.taper)) ** 2
        features = np.log(power.astype(np.float32) @ self.filters.T + 2**-24)
        new = infer(self.embed, features[None])[0]
        # A custom VAD may emit a phrase longer than the selected history.
        size = max(self.window // 8, len(new) - pad // 1280)
        self.history = np.concatenate((self.history, new))[-size:].copy()
        logits = infer(self.step, self.history[None])[0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        start = len(scores) - (len(new) - pad // 1280) * 8
        return scores[:max(0, start - pad // 160)], scores[start:], start


def embedding(folder, audio):
    import torch
    from torchaudio.compliance.kaldi import fbank
    feats = fbank(torch.from_numpy(audio * 32768.0)[None], num_mel_bins=80,
                  sample_frequency=16000, dither=0, use_energy=False).numpy()
    vector = infer(session(folder / "voice.onnx"), (feats - feats.mean(0))[None])[0]
    return vector / max(np.linalg.norm(vector), 1e-8)


class Diarizer:
    def __init__(self, settings, options):
        self.options = options
        self.folder = settings.temp_dir / "nemotron"
        self.model = Nemotron(self.folder, options.window)
        self.previous = np.empty((0, options.limit), np.float32)
        self.centers = {}
        self.used = set()

    def turns(self, transcript, pts, muted=()):
        # Model columns and user-visible slots have different lifetimes.
        # Keep the history of unchanged slots when the roster changes.
        active = tuple(i for i in range(self.options.limit) if i not in muted)
        for i in self.used.difference(active):
            self.centers.pop(i, None)
            self.previous[:, i] = 0
            self.used.discard(i)
        if not active:
            return ()
        audio = transcript.audio
        if len(audio) < 160:
            return ()
        history, current, start = self.model.predict(audio, pts)
        n = min(len(history), len(self.previous))
        prior = self.previous[-n:] if n else self.previous[:0]
        votes = history[-n:].T @ prior if n else np.zeros((8, self.options.limit))
        if n:
            votes /= np.maximum(20, history[-n:].sum(0)[:, None])

        mapped = np.zeros((len(current), self.options.limit), np.float32)
        unassigned = np.zeros(len(current), bool)
        taken = set()
        # Prefer long, unambiguous spans for voice matching. Never force excess
        # voices into a known identity just to satisfy the configured limit.
        isolated = (current > .38).sum(1) == 1
        # Resolve well-supported voices before allocating slots to weak activity.
        strengths = ((current > .6) & isolated[:, None]).sum(0)
        # Break ties by onset, not by the model's arbitrary output column.
        onset = (current > .5).argmax(0)
        for col in np.lexsort((onset, -strengths)):
            activity = current[:, col]
            if activity.max() < .5 or len(taken) == len(active):
                unassigned |= activity >= .5
                continue
            clean = (activity > .6) & isolated
            vector = None
            if self.options.verify and clean.sum() >= 100:
                mask = np.repeat(clean, 160)[:len(audio)]
                samples = audio[:len(mask)][mask]
                vector = embedding(self.folder, samples)
            match = self.match(votes[col], vector, taken, strengths[col], active)
            if match is None:
                unassigned |= activity >= .5
                continue
            taken.add(match)
            mapped[:, match] = activity
        if start:
            self.previous = np.concatenate((self.previous[-len(history):] if len(history) else self.previous[:0],
                                            np.zeros((start-len(history), self.options.limit), np.float32), mapped))
        else:
            self.previous = mapped
        ambiguous = unassigned | ((current > .5).sum(1) > 1)
        if self.options.filter_overlap:
            mapped = mapped.copy()
            mapped[ambiguous] = 0
        # Mark overlap before grouping words. One noisy word must not veto an
        # entire six-second phrase. Keep translation grouping independent.
        turns = align(mapped, transcript.words, step=.01, ambiguous=ambiguous)
        return turns

    def match(self, votes, vector, taken, frames, active=None):
        if active is None:
            active = range(self.options.limit)
        if not active:
            return None
        scores = {i: float(v @ vector) for i, v in self.centers.items()
                  if i in active} if vector is not None else {}
        best = max(scores, key=scores.get, default=None)
        hint = max(active, key=lambda i: votes[i])
        if best is not None and scores[best] >= .48:
            index = best
        elif votes[hint] >= .55 and scores.get(hint, 1) >= .25:
            index = hint
        elif frames >= 35:
            index = next((i for i in active if i not in self.used), None)
        else:
            return None
        if index is None or index in taken:
            return None
        self.used.add(index)
        if vector is not None and index not in self.centers:
            self.centers[index] = vector
        elif vector is not None and scores.get(index, 0) >= .6 and frames >= 150:
            # Slowly adapt to microphone changes, never update from weak matches.
            center = .9 * self.centers[index] + .1 * vector
            self.centers[index] = center / np.linalg.norm(center)
        return index


@lru_cache(maxsize=2)
def denoiser(folder):
    from fast_dpdfnet import FastDPDFNet
    return FastDPDFNet(folder / "dpdfnet_baseline_bt_fp32.onnx", intra_op_threads=1)


def enhance_reference(folder, audio):
    # The pinned Seq-BT export retains 3 hops of latency after enhance().
    # Flush the tail, then compensate without wrapping samples across cuts.
    delay = 480
    padded = np.pad(np.asarray(audio, dtype=np.float32), (0, delay))
    cleaned = denoiser(folder).enhance(padded, sample_rate=16000)[delay:]
    if cleaned.shape != audio.shape or not np.isfinite(cleaned).all():
        raise ValueError("Invalid fast-dpdfnet output")
    return cleaned


def prepare_reference(folder, audio, verify):
    """Only candidate references pass through DPDFNet, never the live STT feed."""
    if not np.isfinite(audio).all() or np.mean(np.abs(audio) >= .998) > .01:
        return audio, None
    clean = enhance_reference(folder, audio)
    rms = float(np.sqrt(np.mean(clean**2)))
    if rms < .003:
        return clean, None
    # Retain low-level voice detail and reject severe processing artifacts.
    similarity = float(clean @ audio) / max(float(np.linalg.norm(clean)*np.linalg.norm(audio)), 1e-8)
    if similarity < .35:
        return clean, None
    peak = float(np.max(np.abs(clean)))
    clean = clean * min(3., .94 / peak, .1 / rms)
    rating = evaluate(folder, clean, verify)
    if rating and verify:
        # A denoiser cannot separate two simultaneous talkers. Reject a change
        # of timbre and verify the result against the unprocessed reference.
        if float(embedding(folder, audio) @ rating[1]) < .40:
            return clean, None
    return clean, rating


def evaluate(folder, audio, verify):
    """Rank source samples, not synthesized audio. Score is a heuristic."""
    if not np.isfinite(audio).all() or np.mean(np.abs(audio) >= .998) > .01:
        return None
    rms = np.sqrt(np.mean(audio**2))
    if rms < .008:
        return None
    # AudioSet class indices from yamnet_class_map.csv.
    events = infer(session(folder / "yamnet.onnx"), audio.astype(np.float32))
    speech = events[:, 0].mean()
    noise = events[:, [132, 420, 498, 507]].max(axis=1)
    if speech < .53 or noise.mean() > .2 or noise.max() > .7:
        return None
    vector = None
    consistency = 1.
    if verify:
        left, right = np.array_split(audio, 2)
        v1, v2 = embedding(folder, left), embedding(folder, right)
        consistency = float(v1 @ v2)
        if consistency < .3:
            return None
        vector = (v1 + v2) / np.linalg.norm(v1 + v2)
    quality = .55 * speech + .25 * (1-noise.mean()) + .2 * consistency
    return round(float(quality)*100), vector


class Samples:
    def __init__(self):
        self.items = []
        self.fragments = []

    @property
    def seconds(self):
        return sum(len(x) for x, _ in self.fragments) / 16000

    def append(self, transcript):
        if transcript.no_speech_prob > .35:
            return
        if transcript.clean_reference:
            spans = [(transcript.audio, transcript.text)]
        else:
            spans = [(transcript.audio[round(t["start"]*16000):round(t["end"]*16000)], t["text"])
                     for t in transcript.speakers if not t.get("uncertain") and len(t["speakers"]) == 1]
        for audio, text in spans:
            if len(audio) >= 4800 and text.strip() and np.isfinite(audio).all():
                self.fragments.append((audio.copy(), text.strip()))

    def candidate(self):
        if self.seconds < 3.5:
            return None
        # Keep whole transcribed chunks, adding short pauses between cuts.
        chosen = []
        size = 0
        for audio, text in reversed(self.fragments):
            size += len(audio) + (1280 if chosen else 0)
            if size > 7 * 16000:
                break
            chosen.append((audio, text))
        # Prefer an uninterrupted take to splicing it with older short phrases.
        if chosen and len(chosen[0][0]) >= 56000 and len(chosen[0][1]) >= 8:
            chosen = chosen[:1]
        self.fragments = chosen[::-1]
        if self.seconds < 3.5:
            return None
        pieces = []
        for audio, _ in self.fragments:
            if pieces:
                pieces.append(np.zeros(1280, dtype=np.float32))
            # Smooth discontinuities at joins without changing word boundaries.
            chunk = audio.copy()
            if len(self.fragments) > 1:
                ramp = np.linspace(0, 1, 80, dtype=np.float32)
                chunk[:80] *= ramp
                chunk[-80:] *= ramp[::-1]
            pieces.append(chunk)
        text = " ".join(text for _, text in self.fragments)
        return (np.concatenate(pieces), text) if len(text) >= 8 else None

    def consider(self, audio, text, evaluation):
        if evaluation is None:
            return None
        score, vector = evaluation
        self.items.append((score, vector, audio, text))
        self.items = self.items[-5:]
        # A strong sample already passed the within-clip speaker check.
        if score >= 85:
            return self.items[-1]
        # Borderline samples need a second independent match.
        eligible = [a for a in self.items if any(
            a is not b and (a[1] is None or (b[1] is not None and a[1] @ b[1] >= .45))
            for b in self.items)]
        return max(eligible, key=lambda a: a[0], default=None)
