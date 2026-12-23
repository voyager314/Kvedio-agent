"""Check pause timing across sequential Silero frames and the final partial frame."""

import pytest

from kvedio_agent1.core.asr import vad
from kvedio_agent1.core.tasks import Cancelled


def test_silero_preserves_actual_duration_of_silent_audio(make_wav):
    audio = make_wav([(1_013, 0)])
    assert list(vad.pauses(audio, None)) == [(0, 1_013)]


def test_short_breaks_are_ignored_and_uncertain_frames_keep_state(make_wav, monkeypatch):
    scores = [0.9] + [0.1] * 15 + [0.9, 0.4, 0.1] + [0.4] * 15 + [0.9]
    stream = iter(scores)
    monkeypatch.setattr(vad.SileroVAD, "process", lambda self, frame: next(stream))
    audio = make_wav([(len(scores) * 32, 0)])
    assert list(vad.pauses(audio, None)) == [(18 * 32, 34 * 32)]


def test_scan_can_be_cancelled_before_transcription(make_wav):
    audio = make_wav([(5_000, 0)])
    with pytest.raises(Cancelled):
        list(vad.pauses(audio, lambda: True))
