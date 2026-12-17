"""Detect scene boundaries and select distinct visual states on the playback timeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil, floor
from pathlib import Path

import av
import numpy as np

from .probe import playback_origin

SIGNATURE_SIZE = 32
SAMPLE_MS = 1_000
MIN_SCENE_MS = 2_000
MAX_SCENE_MS = 90_000  # a fixed camera still needs frames along its length
THRESHOLD = 0.12  # mean absolute difference on a 0..1 grey signature
FRAME_WIDTH = 512
MAX_KEYFRAMES = 6
STATE_CHANGE = 0.035
LOCAL_CHANGE = 0.15


@dataclass(frozen=True)
class DetectedScene:
    """One stretch of the recording that looks like a single shot."""

    # Inclusive playback start in milliseconds, nonnegative.
    start_ms: int
    # Exclusive playback end in milliseconds, greater than start_ms.
    end_ms: int
    # Ordered sample times in milliseconds inside the scene, empty before selection.
    keyframes_ms: tuple[int, ...] = ()


def detect_scenes(
    path: Path,
    *,
    sample_ms: int = SAMPLE_MS,
    min_ms: int = MIN_SCENE_MS,
    max_ms: int = MAX_SCENE_MS,
    threshold: float = THRESHOLD,
    progress: Callable[[float], None] | None = None,
    check: Callable[[], None] | None = None,
) -> list[DetectedScene]:
    """Split a video into scenes between ``min_ms`` and ``max_ms`` long.

    A cut closer than ``min_ms`` to the previous one is ignored: flicker and
    quick camera moves would otherwise produce a scene per half second, and every
    scene costs one model call later.

    A scene longer than ``max_ms`` is divided into equal parts. A fixed camera
    never cuts, yet what it points at changes — a lecture's slides, a dashboard's
    numbers — and one frame for ten minutes describes none of it.

    ``progress`` receives a fraction of the sampling pass about a hundred times.
    ``check`` is called once per sampled moment; it may raise to stop the pass,
    which is how cancellation and a stage budget reach a long seek loop.
    """
    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError(f"没有视频轨：{path.name}")
        start = 0
        if stream.start_time is not None and stream.time_base:
            offset = stream.start_time * Fraction(stream.time_base) - playback_origin(container)
            start = max(0, ceil(offset * 1000))
        duration_ms = container.duration // 1000 if container.duration else 0
        if stream.duration and stream.time_base:
            end = start + ceil(stream.duration * Fraction(stream.time_base) * 1000)
            duration_ms = min(duration_ms, end) if duration_ms else end
        if start >= duration_ms:
            return []
        samples = max(1, duration_ms // sample_ms)
        stride = max(1, samples // 100)
        scenes: list[DetectedScene] = []
        signatures: list[tuple[int, np.ndarray]] = []
        moment = start
        index = 0
        while moment < duration_ms:
            if check is not None:
                check()
            frame = _frame_at(container, stream, moment)
            if frame is not None:
                # Sparse tracks can return the same future picture for several seeks.
                time = frame.pts * Fraction(stream.time_base) - playback_origin(container)
                stamp = floor(time * 1000)
                if stamp < duration_ms and (not signatures or stamp > signatures[-1][0]):
                    signature = _signature(frame)
                    if signatures:
                        difference = float(np.mean(np.abs(signature - signatures[-1][1])))
                        if difference >= threshold and stamp - start >= min_ms:
                            scenes.append(DetectedScene(start, stamp))
                            start = stamp
                    signatures.append((stamp, signature))
            moment += sample_ms
            index += 1
            if progress is not None and index % stride == 0:
                progress(min(1.0, moment / max(1, duration_ms)))
        if progress is not None:
            progress(1.0)
    if scenes and duration_ms - start < min_ms:
        start = scenes.pop().start_ms
    scenes.append(DetectedScene(start, duration_ms))
    selected: list[DetectedScene] = []
    index = 0
    for scene in scenes:
        for piece in _split(scene.start_ms, scene.end_ms, max_ms):
            if check is not None:
                check()
            first = index
            while index < len(signatures) and signatures[index][0] < piece.end_ms:
                index += 1
            times = _keyframes(signatures[first:index])
            selected.append(DetectedScene(piece.start_ms, piece.end_ms, times))
    return selected


def _keyframes(samples: list[tuple[int, np.ndarray]]) -> tuple[int, ...]:
    """Represent successive states, including a return to an earlier state.

    samples holds ordered playback milliseconds and normalized grey grids for
    one scene and is read only. Return at most MAX_KEYFRAMES timestamps in
    order, or none when the sampling pass missed this interval.
    """
    if not samples:
        return ()
    starts = [0]
    for index, (_, grid) in enumerate(samples):
        # Comparing to the state anchor captures gradual edits. A local tile
        # can change substantially while the rest of a screen stays fixed.
        delta = np.abs(grid - samples[starts[-1]][1])
        tiles = delta.reshape(8, SIGNATURE_SIZE // 8, 8, SIGNATURE_SIZE // 8)
        if delta.mean() >= STATE_CHANGE or tiles.mean(axis=(1, 3)).max() >= LOCAL_CHANGE:
            starts.append(index)
    starts.append(len(samples))
    times = [samples[(a + b) // 2][0] for a, b in pairwise(starts)]
    if len(times) <= MAX_KEYFRAMES:
        return tuple(times)
    # Keep both endpoints even when sustained motion fills the frame budget.
    return tuple(
        times[round(i * (len(times) - 1) / (MAX_KEYFRAMES - 1))] for i in range(MAX_KEYFRAMES)
    )


def _split(start_ms: int, end_ms: int, max_ms: int) -> list[DetectedScene]:
    """Divide a stretch into equal parts no longer than ``max_ms``."""
    if max_ms <= 0 or end_ms - start_ms <= max_ms:
        return [DetectedScene(start_ms, end_ms)]
    parts = (end_ms - start_ms + max_ms - 1) // max_ms
    step = (end_ms - start_ms) / parts
    return [
        DetectedScene(round(start_ms + index * step), round(start_ms + (index + 1) * step))
        for index in range(parts)
    ]


def grab_frame(
    path: Path, moment_ms: int, target: Path, *, width: int = FRAME_WIDTH, end_ms: int | None = None
) -> bool:
    """Save the first picture at or after the requested playback time.

    Read path at nonnegative moment_ms, before exclusive end_ms if supplied
    (both in milliseconds). Write target at most width pixels wide. Return
    false without writing if no picture falls within the interval.
    """
    return save_sample(path, moment_ms, target, width=width, end_ms=end_ms) is not None


def save_sample(
    path: Path, moment_ms: int, target: Path, *, width: int, end_ms: int | None
) -> int | None:
    """Save one frame and return its actual playback time.

    Read path from nonnegative moment_ms up to optional exclusive end_ms in milliseconds.
    Write only target, capped at width positive pixels. None means no frame in range.
    """
    with av.open(str(path)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            return None
        frame = _frame_at(container, stream, moment_ms)
        if frame is None:
            return None
        stamp = floor((frame.pts * Fraction(stream.time_base) - playback_origin(container)) * 1000)
        if end_ms is not None and stamp >= end_ms:
            return None
        image = frame.to_image()
        if image.width > width:
            image = image.resize((width, max(1, round(image.height * width / image.width))))
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "JPEG", quality=80)
    return stamp


def _frame_at(
    container: av.container.InputContainer, stream: av.video.stream.VideoStream, moment_ms: int
) -> av.VideoFrame | None:
    """Return the first picture at or after a playback time within the video track.

    Seeking moves the open container on the selected video stream. moment_ms
    counts milliseconds from the shared origin. An unavailable frame yields None.
    """
    if stream.time_base is None:
        return None
    target = playback_origin(container) + Fraction(moment_ms, 1000)
    ticks = target / Fraction(stream.time_base)
    if stream.start_time is not None and ticks < stream.start_time:
        return None
    try:
        container.seek(floor(ticks), stream=stream, backward=True)
    except (av.error.FFmpegError, ValueError):
        return None
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        if frame.pts >= ticks:
            return frame
    return None


def _signature(frame: av.VideoFrame) -> np.ndarray:
    small = frame.reformat(width=SIGNATURE_SIZE, height=SIGNATURE_SIZE, format="gray")
    return small.to_ndarray().astype(np.float32) / 255.0
