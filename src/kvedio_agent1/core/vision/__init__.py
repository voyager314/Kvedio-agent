"""Vision: cutting the recording into scenes, describing them, and naming events."""

from .builder import VisionBuilder, VisionStats
from .events import MAX_EVENTS, EventBuilder, EventStats

__all__ = [
    "MAX_EVENTS",
    "EventBuilder",
    "EventStats",
    "VisionBuilder",
    "VisionStats",
]
