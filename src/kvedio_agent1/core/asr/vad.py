"""Locate sustained pauses in prepared audio without removing any samples."""

import wave
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from silero_vad_lite import SileroVAD

from ..media.audio import SAMPLE_RATE
from ..tasks import stop_if

MIN_PAUSE_MS = 500


def pauses(path: Path, cancelled: Callable[[], bool] | None) -> Iterator[tuple[int, int]]:
    """Yield half-open non-speech intervals in milliseconds, including file edges.

    Read path as mono 16 kHz signed PCM16 without modifying it. Poll the optional
    cancellation predicate between blocks. Continuous speech yields no intervals.
    """
    with wave.open(str(path), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, SAMPLE_RATE):
            raise ValueError("人声检测需要 16 kHz 单声道 PCM16 音轨")
        model = SileroVAD(SAMPLE_RATE)
        size = model.window_size_samples
        start: int | None = 0
        while raw := audio.readframes(size):
            offset = audio.tell() - len(raw) // 2
            if offset % (size * 128) == 0:
                stop_if(cancelled)
            frame = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            frame /= 32768
            if len(frame) < size:
                frame = np.pad(frame, (0, size - len(frame)))
            score = model.process(memoryview(frame))
            at = offset * 1000 // SAMPLE_RATE
            # Hysteresis keeps uncertain frames from splitting a sustained pause.
            if score >= 0.5:
                if start is not None and at - start >= MIN_PAUSE_MS:
                    yield start, at
                start = None
            elif score < 0.35 and start is None:
                start = at
        end = round(audio.tell() * 1000 / SAMPLE_RATE)
        if start is not None and end - start >= MIN_PAUSE_MS:
            yield start, end
