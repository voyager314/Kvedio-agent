"""Plan contiguous ASR requests without removing pauses from the video timeline."""

from __future__ import annotations

import wave
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from ..domain import Chunk
from .vad import MIN_PAUSE_MS, pauses

MIN_TAIL_MS = 1_000
CHUNK_PROFILE = f"nearest-v1-silero-{version('silero-vad-lite')}-{MIN_PAUSE_MS}"


def plan_chunks(
    path: Path,
    chunk_ms: int,
    search_ms: int | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> list[Chunk]:
    """Cover the prepared WAV with adjacent slices near sustained pauses.

    Read path without modification. chunk_ms is the positive target duration.
    search_ms is a nonnegative radius, defaulting to 10% capped at 30 seconds.
    Poll cancelled during inference if supplied. Return one slice for short audio
    and retain the target when continuous speech leaves no suitable pause.
    """
    if search_ms is None:
        search_ms = min(30_000, chunk_ms // 10)
    with wave.open(str(path), "rb") as audio:
        total_ms = round(audio.getnframes() * 1000 / audio.getframerate())
    if total_ms <= chunk_ms + MIN_TAIL_MS:
        return [Chunk(index=0, start_ms=0, end_ms=total_ms)]

    gaps = list(pauses(path, cancelled))
    edges = [0]
    first = 0
    while (target := edges[-1] + chunk_ms) + MIN_TAIL_MS < total_ms:
        low = max(edges[-1] + MIN_TAIL_MS, target - search_ms)
        high = min(total_ms - MIN_TAIL_MS, target + search_ms)
        while first < len(gaps) and gaps[first][1] < low:
            first += 1
        candidates = []
        for index in range(first, len(gaps)):
            start, end = gaps[index]
            if start > high:
                break
            # Keep the cadence inside long pauses, away from both speech edges.
            margin = MIN_PAUSE_MS // 2
            point = target if start + margin <= target <= end - margin else (start + end) // 2
            if low <= point <= high:
                candidates.append(point)
        edges.append(min(candidates, key=lambda point: abs(point - target), default=target))

    edges.append(total_ms)
    return [
        Chunk(index=index, start_ms=edges[index], end_ms=edges[index + 1])
        for index in range(len(edges) - 1)
    ]


def slice_audio(source: Path, chunk: Chunk, target: Path) -> None:
    """Copy one slice's frames into its own WAV, without re-encoding."""
    with wave.open(str(source), "rb") as audio, wave.open(str(target), "wb") as out:
        rate = audio.getframerate()
        out.setnchannels(audio.getnchannels())
        out.setsampwidth(audio.getsampwidth())
        out.setframerate(rate)
        first = min(chunk.start_ms * rate // 1000, audio.getnframes())
        count = max(0, (chunk.end_ms - chunk.start_ms) * rate // 1000)
        audio.setpos(first)
        out.writeframes(audio.readframes(count))
