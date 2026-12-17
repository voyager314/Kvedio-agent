"""What one shot in the recording looks like, in words."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    """Visual observations for one interval of the recording."""

    # Inclusive playback start in milliseconds, nonnegative.
    start_ms: int
    # Exclusive playback end in milliseconds, greater than start_ms.
    end_ms: int
    # Model observations across one or more sampled pictures.
    description: str
    # Local JPEG path of the first picture supplied to the model.
    frame_path: str
