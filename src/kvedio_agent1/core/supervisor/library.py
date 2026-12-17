"""Plan one library search and restrict the verdict to supplied evidence IDs."""

from collections.abc import Callable

from ..llm import Chat, Message, ModelError
from ..memory import MemoryBuilder
from ..memory.library import LibraryHit, LibraryMemory
from ..prompts import render
from ..tasks import Cancellation
from .planner import json_object


class LibrarySearch:
    """Keep collection queries read-only and expose paid backfill separately."""

    def __init__(
        self, memory: LibraryMemory, chat: Chat | None, builder: MemoryBuilder | None = None
    ):
        self.memory = memory
        self.chat = chat
        self.builder = builder

    def index(self, report: Callable[[str], None], signal: Cancellation) -> None:
        """Report incremental backfill progress until the read-only signal is raised."""
        if not self.builder or not self.builder.embedding_enabled:
            report("请先配置 embedding 模型。")
            return
        videos = self.memory.store.videos(limit=-1)
        added = 0
        for i, video in enumerate(videos, 1):
            signal.raise_if_cancelled()
            if self.memory.scene_key(video):
                added += self.builder.index_scenes(
                    video,
                    lambda _, label, n=i: report(f"视频 {n}/{len(videos)} · {label}"),
                    cancelled=lambda: signal.cancelled,
                )
        report(f"已检查 {len(videos)} 个视频，新增 {added} 条场景向量。")

    def search_library(
        self, question: str, source: str | None, report: Callable[[str], None], signal: Cancellation
    ) -> dict[int, list[LibraryHit]]:
        """Group selected citations by video in retrieval order.

        question is the original text. source pins scene, segment or all, or None
        requests planning. report receives trace and quality notices, signal stops
        further calls. Empty means no evidence survived retrieval or review.
        """
        query = question
        signal.raise_if_cancelled()
        if source is None and self.chat:
            prompt = render("library_plan", question=question)
            try:
                plan = json_object(
                    self.chat.complete(
                        [Message(role="system", content=prompt)], json_mode=True
                    ).text
                )
                terms = plan.get("query")
                if plan.get("source") in ("scene", "segment", "all") and isinstance(terms, str):
                    source = plan["source"]
                    query = terms.strip()[:256] or question
            except ModelError:
                report("规划失败，按原问题检索")
        source = source or "all"
        report(f"素材库检索 · {source} · {query}")
        signal.raise_if_cancelled()
        hits = self.memory.recall(query, source, report, signal)
        signal.raise_if_cancelled()
        if not hits:
            report("未召回候选，请检查分析覆盖范围或更换关键词。")
            return {}
        reviewed = False
        if self.chat:
            report(f"正在核对前 {len(hits)} 段候选证据")
            candidates = [
                {"id": i, "kind": hit.kind, "quote": hit.quote[:600]}
                for i, hit in enumerate(hits, 1)
            ]
            prompt = render("library_review", question=question, candidates=candidates)
            try:
                result = json_object(
                    self.chat.complete(
                        [Message(role="system", content=prompt)], json_mode=True
                    ).text
                )
                ids = result.get("matches")
                if isinstance(ids, list) and all(
                    type(i) is int and 1 <= i <= len(hits) for i in ids
                ):
                    hits = [h for i, h in enumerate(hits, 1) if i in ids]
                    reviewed = True
            except ModelError:
                pass
        signal.raise_if_cancelled()
        groups: dict[int, list[LibraryHit]] = {}
        for hit in hits:
            groups.setdefault(hit.video_id, []).append(hit)
        label = "已有证据支持" if reviewed else "仅相关候选，未经确认"
        if reviewed and not hits:
            label = "候选证据不足"
        report(
            f"{label} · {len(groups)} 个视频，{len(hits)} 段 · 最多核对 20 段，"
            "抽样画面可能遗漏，未命中不代表不存在。"
        )
        return groups
