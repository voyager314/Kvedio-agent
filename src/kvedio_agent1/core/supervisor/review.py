"""Reopen candidate moments and release only claims supported by named observations."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field

from ...tools import Evidence
from ..config.schema import FaceConfig
from ..domain import Citation, VideoRecord, format_moment
from ..llm import Chat, Message, ModelError, Vision
from ..media import identify
from ..media.scenes import save_sample
from ..prompts import render
from ..tasks import stop_if
from ..vision.faces import FaceMatcher
from ..vision.tracking import Detection, associate
from ..workspace import Workspace
from .planner import Plan, json_object
from .synthesis import Conclusion


class Observation(BaseModel):
    """One directly visible detail at a supplied frame index."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    frame: int = Field(ge=0)  # zero-based index within this batch
    text: str = Field(min_length=1, max_length=500)  # one visible fact
    detection: Detection | None = None  # localized target, absent for context only
    uncertain: bool  # true for ambiguous visual evidence


class Batch(BaseModel):
    """An empty list is a reviewed miss only when the images were readable."""

    model_config = ConfigDict(strict=True, extra="forbid")
    readable: bool  # all supplied images usable
    observations: list[Observation] = Field(max_length=24)  # matches in this batch


class Claim(BaseModel):
    """One proposed assertion whose source must survive a second review."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    text: str = Field(
        min_length=1, max_length=600, pattern=r"^[^\[\]\r\n]+$"
    )  # no invented citations
    source: int = Field(ge=0)  # zero-based index in the supplied evidence


UNKNOWN = Conclusion("UNKNOWN · 证据不足或复核失败，无法确认。", ())


class Review:
    """Bound the cost of original-frame inspection and validate claims before publication."""

    def __init__(
        self,
        chat: Chat,
        vision: Vision | None,
        workspace: Workspace,
        faces: FaceConfig | None = None,
    ):
        self.faces = faces
        self.chat = chat
        self.vision = vision
        self.workspace = workspace

    def answer(
        self,
        video: VideoRecord,
        question: str,
        plan: Plan,
        evidence: Sequence[Evidence],
        report: Callable[[str], None],
        cancelled: Callable[[], bool] | None = None,
    ) -> Conclusion:
        """Return a verified conclusion or a scoped uncertainty notice.

        Read video and candidate evidence without mutation. Plan selects the source
        for question. Report receives progress and cancelled stops further work.
        """
        stop_if(cancelled)
        if plan.mode == "unknown" or not video.media:
            return UNKNOWN
        try:
            if identify(video.path).fingerprint != video.fingerprint:
                return Conclusion("UNKNOWN · 视频已变更，请重新引用。", ())
            sources = [e for e in evidence if not e.label and plan.mode != "visual"]
            if plan.mode == "summary":
                sources.extend(e for e in evidence if e.label == "scene")
            note = ""
            if plan.mode in ("visual", "mixed", "identity"):
                matcher = None
                if plan.mode == "identity":
                    if (
                        not plan.person
                        or not self.faces
                        or plan.person not in self.faces.references
                    ):
                        return Conclusion("UNKNOWN · 请指定已配置单人参考照的姓名。", ())
                    matcher = FaceMatcher(self.faces, plan.person)
                if not (self.vision or matcher) or not video.media.video_codec:
                    return Conclusion("UNKNOWN · 缺少可用画面或视觉模型。", ())
                with TemporaryDirectory(dir=self.workspace.scratch_dir(video.id)) as folder:
                    frames, count, clear = self._inspect(
                        video, question, plan, evidence, Path(folder), report, cancelled, matcher
                    )
                note = f"\n已抽查 {count} 帧，可能遗漏短暂出现的目标。"
                if identify(video.path).fingerprint != video.fingerprint:
                    return UNKNOWN
                if matcher:
                    frames.sort(key=lambda item: item.start_ms)
                    if not frames:
                        if clear and count:
                            return Conclusion("NOT_FOUND · 抽查中未发现达到阈值的人脸。" + note, ())
                        return Conclusion("UNKNOWN · 没有可比对的清晰人脸。" + note, ())
                    status = "CONFIRMED" if len(frames) >= 2 else "POSSIBLE"
                    citations = tuple(
                        Citation(e.start_ms, e.end_ms, e.text, "scene") for e in frames
                    )
                    moments = "、".join(
                        f"[{format_moment(e.start_ms)}.{e.start_ms % 1000:03d}]" for e in frames
                    )
                    return Conclusion(
                        f"{status} · {len(frames)} 帧与{plan.person}的参考照相似度达到阈值。"
                        f"{moments} 仅表示人脸匹配，无法区分本人、照片或屏幕影像。" + note,
                        citations,
                    )
                if not frames and plan.mode == "visual":
                    if not clear or not count:
                        return UNKNOWN
                    return Conclusion("NOT_FOUND · 在抽查画面中未发现匹配目标。" + note, ())
                sources.extend(frames)
            if not sources:
                return UNKNOWN
            stop_if(cancelled)
            report("逐条核对结论与证据")
            records = [
                dict(id=i, kind=e.label or "speech", text=e.text[:1200], ms=e.start_ms)
                for i, e in enumerate(sources)
            ]
            draft = render("claims", question=question, records=records, mode=plan.mode)
            raw = json_object(self.chat.complete([Message("system", draft)], json_mode=True).text)
            items = raw.get("claims")
            if not isinstance(items, list) or not 1 <= len(items) <= 24:
                return UNKNOWN
            claims = [Claim.model_validate(item) for item in items]
            if any(c.source >= len(sources) for c in claims):
                return UNKNOWN
            stop_if(cancelled)
            checks = [
                dict(id=i, claim=c.text, evidence=records[c.source]) for i, c in enumerate(claims)
            ]
            judge = render("verify", question=question, checks=checks)
            verdict = json_object(
                self.chat.complete([Message("system", judge)], json_mode=True).text
            )
            labels = verdict.get("verdicts")
            if not isinstance(labels, list) or len(labels) != len(claims):
                return UNKNOWN
            lines, citations = [], []
            for claim, label in zip(claims, labels, strict=True):
                if label not in ("CONFIRMED", "POSSIBLE"):
                    continue
                source = sources[claim.source]
                if source.label == "uncertain":
                    label = "POSSIBLE"
                stamp = source.start_ms
                kind = "scene" if source.label else "transcript"
                citations.append(Citation(stamp, source.end_ms, source.text, kind))
                lines.append(f"{label} [{format_moment(stamp)}.{stamp % 1000:03d}] {claim.text}")
            if not lines or identify(video.path).fingerprint != video.fingerprint:
                return UNKNOWN
            return Conclusion("\n".join(lines) + note, tuple(citations))
        except (OSError, ModelError, ValueError):
            return UNKNOWN

    def _inspect(
        self,
        video: VideoRecord,
        question: str,
        plan: Plan,
        evidence: Sequence[Evidence],
        folder: Path,
        report: Callable[[str], None],
        cancelled: Callable[[], bool] | None,
        matcher: FaceMatcher | None,
    ) -> tuple[list[Evidence], int, bool]:
        """Inspect coarse candidates then sample around matches or widen a miss.

        Read video, question, plan and evidence. Write temporary images to folder.
        Report receives progress and cancelled interrupts decoding. Return observations,
        unique frame count and whether every batch was readable.
        """
        assert video.media
        duration = video.media.duration_ms
        focus = plan.focus_ms
        if duration <= 0 or (focus is not None and focus >= duration):
            return [], 0, False
        candidates = [(e.start_ms + e.end_ms) // 2 for e in evidence if e.label == "scene"]
        if focus is not None:
            initial = [focus]
        else:
            initial = candidates[:4] + [duration * (2 * i + 1) // 8 for i in range(4)]
        seen: set[int] = set()
        found: list[Evidence] = []
        boxes: dict[int, Detection] = {}
        clear = True
        comparable = False
        for stage in range(2):
            report("回看候选画面" if not stage else "加密抽帧或扩大搜索范围")
            points = initial
            if stage:
                anchors = [focus] if focus is not None else [e.start_ms for e in found][:2]
                points = (
                    [
                        a + d
                        for d in (-250, 250, -500, 500, -750, 750, -1000, 1000)
                        for a in anchors
                    ][:8]
                    if anchors
                    else [duration * i // 8 for i in range(8)]
                )
            frames = []
            for point in sorted(set(points)):
                stop_if(cancelled)
                if not 0 <= point < duration or point in seen:
                    continue
                path = folder / f"{point}.jpg"
                stamp = save_sample(video.path, point, path, width=1280, end_ms=duration)
                if stamp is None:
                    clear = False
                elif stamp not in seen:
                    frames.append((stamp, path))
                    seen.add(stamp)
            if not frames:
                continue
            stop_if(cancelled)
            if matcher:
                assert self.faces
                for stamp, path in frames:
                    stop_if(cancelled)
                    score = matcher.score(path)
                    if score is None:
                        continue
                    comparable = True
                    if score >= self.faces.threshold:
                        detail = (
                            f"{plan.person}参考照余弦相似度 {score:.3f}，"
                            f"阈值 {self.faces.threshold}"
                        )
                        found.append(Evidence(stamp, stamp + 1, detail, "frame"))
                continue
            assert self.vision
            prompt = render("inspect", question=question)
            digest = hashlib.sha256(
                str((video.fingerprint, self.vision.model, prompt, [s for s, _ in frames])).encode()
            ).hexdigest()
            cache = self.workspace.video_dir(video.id) / f"review-{digest}.json"
            raw = (
                cache.read_text(encoding="utf-8")
                if cache.exists()
                else self.vision.describe(frames, prompt)
            )
            batch = Batch.model_validate(json_object(raw))
            clear &= batch.readable
            for obs in batch.observations:
                if obs.frame >= len(frames):
                    return [], 0, False
                stamp = frames[obs.frame][0]
                if obs.detection:
                    boxes[len(found)] = obs.detection
                found.append(
                    Evidence(
                        stamp,
                        stamp + 1,
                        obs.text,
                        "uncertain" if obs.uncertain or not batch.readable else "frame",
                    )
                )
            if not cache.exists() and batch.readable:
                tmp = folder / "batch.json"
                tmp.write_text(batch.model_dump_json(), encoding="utf-8")
                tmp.replace(cache)
        tracks = associate([(found[i].start_ms, box) for i, box in boxes.items()])
        for i, track in zip(boxes, tracks, strict=True):
            item, box = found[i], boxes[i]
            detail = f"{item.text} · {box.category} · 候选轨迹 #{track} · 框 {box.box}"
            found[i] = Evidence(item.start_ms, item.end_ms, detail, item.label)
        return found, len(seen), clear and (matcher is None or comparable)
