"""Associate localized detections across short gaps without inferring continuous presence."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Detection(BaseModel):
    """One object in normalized image coordinates with a positive area."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    category: str = Field(min_length=1, max_length=64)  # common noun, stable across frames
    box: list[int] = Field(min_length=4, max_length=4)  # left, top, right, bottom in 0..1000

    @model_validator(mode="after")
    def ordered(self) -> "Detection":
        """Reject inverted, empty and out-of-image rectangles."""
        x, y, right, bottom = self.box
        if not (0 <= x < right <= 1000 and 0 <= y < bottom <= 1000):
            raise ValueError("目标框越界")
        return self

    def overlap(self, other: "Detection") -> float:
        """Return intersection over union in [0,1] without changing either box."""
        x, y, r, b = self.box
        u, v, s, t = other.box
        area = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
        return area / ((r - x) * (b - y) + (s - u) * (t - v) - area)


def associate(samples: Sequence[tuple[int, Detection]]) -> list[int]:
    """Assign one local track per object per frame.

    Read unordered playback milliseconds and detections without mutation.
    Return positive IDs in input order. Gaps over a second start a new track.
    """
    labels = [0] * len(samples)
    active: dict[int, tuple[int, Detection]] = {}
    groups: dict[int, list[int]] = {}
    for i, (stamp, _) in enumerate(samples):
        groups.setdefault(stamp, []).append(i)
    next_id = 1
    for stamp, indices in sorted(groups.items()):
        pairs = sorted(
            (
                (obj.overlap(samples[i][1]), i, key)
                for i in indices
                for key, (last, obj) in active.items()
                if stamp - last <= 1000
                and obj.category.casefold() == samples[i][1].category.casefold()
            ),
            reverse=True,
        )
        used = set()
        for score, i, key in pairs:
            if score >= 0.35 and not labels[i] and key not in used:
                labels[i] = key
                used.add(key)
        for i in indices:
            if not labels[i]:
                labels[i] = next_id
                next_id += 1
            active[labels[i]] = samples[i]
    return labels
