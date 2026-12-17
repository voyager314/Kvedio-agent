"""Rank completed visual and speech evidence across the registered recordings."""

from collections.abc import Callable
from dataclasses import dataclass
from heapq import nlargest
from operator import itemgetter

import numpy as np

from ..asr import AsrStage, citable_transcript
from ..domain import Citation, VideoRecord
from ..llm import Embedder, ModelError
from ..storage import Storage
from ..tasks import Cancellation
from ..vision import VisionBuilder
from .builder import vector_key
from .retrieval import bigrams, cosine_scores, fuse


@dataclass(frozen=True, kw_only=True)
class LibraryHit(Citation):
    """A citation qualified by its recording and original row."""

    video_id: int  # Positive registered recording ID.
    source_id: int  # Positive row ID within kind.


class LibraryMemory:
    """Search compatible runs with a single query vector and bounded rankings."""

    def __init__(
        self,
        store: Storage,
        embedder: Embedder | None,
        vision: VisionBuilder | None = None,
        asr: AsrStage | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.vision = vision
        self.asr = asr

    def scene_key(self, video: VideoRecord) -> str | None:
        """Return the completed run key for this recording or None when stale or absent."""
        run = self.store.scene_run(video.id)
        if run and (not self.vision or self.vision.key(video) == run[0]):
            return run[0]
        return None

    def recall(
        self,
        question: str,
        source: str,
        report: Callable[[str], None],
        signal: Cancellation,
        *,
        limit: int = 20,
    ) -> list[LibraryHit]:
        """Rank the best evidence, limiting each recording's share of the shortlist.

        question is nonempty text, source is scene, segment or all. report receives
        coverage and degradation notices. signal is polled between batches.
        limit caps returned rows. Empty means no candidate in the searched runs.
        """
        if source not in ("scene", "segment", "all") or not question.strip() or limit < 1:
            return []
        terms = set(question.casefold().split())
        terms.update(pair for pair in bigrams(question.casefold()) if not pair.isascii())
        videos = self.store.videos(limit=-1)
        keywords: list[tuple[float, LibraryHit]] = []
        semantic: list[tuple[float, LibraryHit]] = []
        query = None
        embedder = self.embedder
        counts = {"scene": 0, "transcript": 0}
        indexed = total = 0
        for number, video in enumerate(videos, 1):
            signal.raise_if_cancelled()
            if number % 100 == 0:
                report(f"检索进度 {number}/{len(videos)}")
            runs = {}
            if source != "segment":
                runs["scene"] = self.scene_key(video)
            if source != "scene":
                transcript = citable_transcript(self.store, self.asr, video)
                if transcript and transcript.ready:
                    runs["transcript"] = transcript.cache_key
            local_words = []
            local_vectors = []
            for kind, run in runs.items():
                if not run:
                    continue
                key = vector_key(run, embedder) if embedder else None
                found = False
                for batch in self.store.library_batches(video.id, kind, run, key):
                    signal.raise_if_cancelled()
                    found = True
                    total += len(batch)
                    vectors = []
                    hits = []
                    for row, cite, blob in batch:
                        hit = LibraryHit(
                            cite.start_ms,
                            cite.end_ms,
                            cite.quote,
                            kind,
                            video_id=video.id,
                            source_id=row,
                        )
                        text = cite.quote.casefold()
                        score = sum(len(term) for term in terms if term in text)
                        if score:
                            local_words.append((score, hit))
                        if not blob or not embedder:
                            continue
                        if query is None:
                            try:
                                query = np.asarray(embedder.embed([question])[0], dtype=np.float32)
                            except ModelError:
                                report("查询向量生成失败，改用关键词检索")
                                embedder = None
                                continue
                        if len(blob) == query.nbytes:
                            vectors.append(np.frombuffer(blob, dtype=np.float32))
                            hits.append(hit)
                    if vectors:
                        scores = cosine_scores(np.vstack(vectors), query)
                        indexed += len(hits)
                        local_vectors.extend(
                            (float(s), h) for s, h in zip(scores, hits, strict=True) if s > 0
                        )
                    local_words = nlargest(3, local_words, key=itemgetter(0))
                    local_vectors = nlargest(3, local_vectors, key=itemgetter(0))
                counts[kind] += int(found)
            keywords = nlargest(limit * 2, keywords + local_words, key=itemgetter(0))
            semantic = nlargest(limit * 2, semantic + local_vectors, key=itemgetter(0))
        report(
            f"全库 {len(videos)} 个视频 · 本次检索画面 {counts['scene']} 个视频、"
            f"台词 {counts['transcript']} 个视频 · 向量覆盖 {indexed}/{total} 段"
            + (" · 其余仅关键词" if indexed < total else "")
        )
        return fuse(
            [h for _, h in keywords],
            [h for _, h in semantic],
            identity=lambda h: (h.video_id, h.kind, h.source_id),
        )[:limit]
