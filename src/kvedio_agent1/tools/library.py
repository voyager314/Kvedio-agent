"""Registered collection lookups and local-only face retrieval."""

from collections.abc import Callable

import av
import cv2

from ..core.memory.library import LibraryHit
from ..core.tasks import Cancellation
from ..core.vision.face_index import FaceIndex
from ..core.vision.faces import FaceMatcher
from .transcript import Tool

LIBRARY_TOOLS = (
    Tool("scene", "Visible objects and actions.", {"query": "visual search terms"}),
    Tool("segment", "Speech and mentions, including names.", {"query": "spoken terms"}),
    Tool("all", "Search indexed descriptions and speech.", {"query": "search terms"}),
    Tool(
        "face",
        "Find every recording with a face matching one named person.",
        {"query": "one exact name copied from the question, no extra terms"},
    ),
)


def search_faces(
    index: FaceIndex, person: str, report: Callable[[str], None], signal: Cancellation
) -> dict[int, list[LibraryHit]]:
    """Group verified matches by video and adjacent sample times without ranking limits.

    Read index and exact configured person. Report receives coverage and progress.
    Signal stops retrieval. Empty results can include missing coverage, disclosed separately.
    """
    signal.raise_if_cancelled()
    if not person or person not in index.config.references:
        report("UNKNOWN · 未配置该姓名的单人参考照，请检查 faces.references。")
        return {}
    try:
        signature = index.signature()
        matcher = FaceMatcher(index.config, person)
    except (OSError, ValueError, cv2.error):
        report("UNKNOWN · 请检查本地人脸模型及单人参考照。")
        return {}
    videos = index.store.videos(limit=-1)
    groups: dict[int, list[LibraryHit]] = {}
    ready = 0
    for i, video in enumerate(videos, 1):
        signal.raise_if_cancelled()
        if i == 1 or i % 10 == 0:
            report(f"人脸检索与原片复核 {i}/{len(videos)}")
        try:
            matches, complete = index.matches(video, signature, matcher, signal.raise_if_cancelled)
        except (OSError, ValueError, av.error.FFmpegError, cv2.error):
            report(f"#{video.id} 源文件或索引不可用，已跳过。")
            continue
        ready += int(complete)
        spans: list[list[tuple[int, float]]] = []
        for stamp, score in matches:
            if not spans or stamp - spans[-1][-1][0] > index.config.sample_ms * 1.5:
                spans.append([])
            spans[-1].append((stamp, score))
        for span in spans:
            status = "CONFIRMED" if len(span) > 1 else "POSSIBLE"
            peak = max(score for _, score in span)
            groups.setdefault(video.id, []).append(
                LibraryHit(
                    video_id=video.id,
                    source_id=span[0][0] + 1,
                    kind="face",
                    start_ms=span[0][0],
                    end_ms=span[-1][0] + 1,
                    quote=f"{status} · {person}参考照匹配 {len(span)} 帧，余弦峰值 {peak:.3f}",
                )
            )
    signal.raise_if_cancelled()
    report(
        f"全库 {len(videos)} 个视频，完整索引 {ready} 个，匹配 {len(groups)} 个。"
        f"阈值 {index.config.threshold}。仅代表采样人脸相似，可能含照片或屏幕影像。"
    )
    if ready < len(videos):
        report(f"{len(videos) - ready} 个视频覆盖不完整或无法复核，可用 /index-faces 补建。")
    if not groups:
        report(
            "NOT_FOUND · 已索引样本未命中，仍可能遗漏。"
            if ready
            else "UNKNOWN · 没有可完整检索的视频。"
        )
    return groups
