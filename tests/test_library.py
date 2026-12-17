"""Collection retrieval with real SQLite storage and deterministic model replies."""

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from textual.widgets import Input, RichLog

from kvedio_agent1.core.config import load_or_create
from kvedio_agent1.core.domain import Chunk, Scene, Segment
from kvedio_agent1.core.llm import ModelError, Reply
from kvedio_agent1.core.memory import MemoryBuilder
from kvedio_agent1.core.memory.library import LibraryMemory
from kvedio_agent1.core.storage import Storage
from kvedio_agent1.core.supervisor.library import LibrarySearch
from kvedio_agent1.core.supervisor.routing import Request, Router
from kvedio_agent1.core.tasks import Cancellation, Cancelled, EventBus
from kvedio_agent1.interface.tui import Workbench


@pytest.fixture
def store(tmp_path):
    database = Storage(tmp_path / "library.db")
    yield database
    database.close()


def recording(store, name, *descriptions):
    video = store.register_video(Path(name), size_bytes=1, mtime_ns=1, fingerprint=name)
    for i, text in enumerate(descriptions):
        store.save_scene(video.id, "run", i, Scene(i * 2000, (i + 1) * 2000, text, "frame.jpg"))
    if descriptions:
        store.save_scene_run(video.id, "run", len(descriptions))
    return video


def reply(text):
    return Reply(text=text, model="stub", prompt_tokens=0, completion_tokens=0)


def test_scene_backfill_resumes_and_embeds_one_query_across_recordings(store):
    a = recording(store, "a.mp4", "双方交火", "平静的街道")
    b = recording(store, "b.mp4", "相互射击")
    embedder = Mock(model="a")
    embedder.embed.side_effect = lambda texts: [[0, 1] if "街道" in t else [1, 0] for t in texts]
    builder = MemoryBuilder(store, None, embedder, batch=1)
    memory = LibraryMemory(store, embedder)
    search = LibrarySearch(memory, None, builder)
    signal = Cancellation()
    with pytest.raises(Cancelled):
        search.index(lambda _: signal.cancel(), signal)
    logs = []
    search.index(logs.append, Cancellation())
    search.index(logs.append, Cancellation())
    assert embedder.embed.call_count == 3
    assert not builder.pending_index(a)
    hits = memory.recall("枪战", "scene", logs.append, Cancellation())
    assert embedder.embed.call_count == 4
    assert {h.video_id for h in hits} == {a.id, b.id}
    assert all(h.start_ms == 0 for h in hits)
    embedder.model = "other"
    assert builder.pending_index(a)
    assert not memory.recall("枪战", "scene", logs.append, Cancellation())
    embedder.model = "a"
    store.save_scene(a.id, "run", 0, Scene(0, 2000, "换景", "a.jpg"))
    assert builder.pending_index(a)
    embedder.embed.side_effect = ModelError("offline")
    assert memory.recall("换景", "scene", logs.append, Cancellation())[0].video_id == a.id
    assert any("改用关键词" in line for line in logs)


def test_scope_and_same_time_sources_beyond_first_page(store):
    video = recording(store, "old.mp4", "枪战")
    transcript = store.open_transcript(video.id, "text", "asr", "transcribe")
    store.save_chunk(
        transcript.id,
        video.id,
        "transcribe",
        "text",
        Chunk(0, 0, 2000),
        [Segment(0, 2000, "讨论枪战")],
    )
    store.finish_transcript(transcript.id)
    for i in range(51):
        recording(store, f"{i}.mp4")
    memory = LibraryMemory(store, None)
    logs = []
    hits = memory.recall("枪战", "all", logs.append, Cancellation())
    assert {h.kind for h in hits} == {"scene", "transcript"}
    assert len(memory.recall("枪战", "segment", logs.append, Cancellation())) == 1
    assert "52 个视频" in logs[0]
    stale = LibraryMemory(store, None, vision=Mock())
    assert not stale.recall("枪战", "scene", logs.append, Cancellation())


def test_plan_review_and_invalid_ids(store):
    video = recording(store, "one.mp4", "双方交火", "交火演习的字幕")
    chat = Mock()
    chat.complete.side_effect = [
        reply('{"source":"scene","query":"交火"}'),
        reply('{"matches":[1]}'),
        reply('{"matches":[999]}'),
        reply('{"matches":[]}'),
    ]
    service = LibrarySearch(LibraryMemory(store, None), chat)
    logs = []
    groups = service.search_library("枪战", None, logs.append, Cancellation())
    assert [h.quote for h in groups[video.id]] == ["双方交火"]
    assert "已有证据支持" in logs[-1]
    groups = service.search_library("交火", "scene", logs.append, Cancellation())
    assert len(groups[video.id]) == 2 and "未经确认" in logs[-1]
    assert not service.search_library("交火", "scene", logs.append, Cancellation())


def test_library_route_without_focused_video():
    chat = Mock()
    chat.complete.return_value = reply('{"route":"search_library"}')
    assert (
        Router(chat).route(Request("哪些视频有枪战", library_available=True)).kind
        == "search_library"
    )


def test_search_in_workbench(home, store):
    recording(store, "one.mp4", "枪战片段")

    async def scenario():
        app = Workbench(load_or_create(), store, Mock(), EventBus())
        async with app.run_test() as pilot:
            app.query_one("#prompt", Input).value = "/search scene 枪战"
            await pilot.press("enter")
            for _ in range(30):
                await pilot.pause(0.05)
                text = "".join(line.text for line in app.query_one("#chat", RichLog).lines)
                if "枪战片段" in text:
                    break
            assert "one.mp4" in text and "枪战片段" in text and "未经确认" in text
            assert not store.jobs()

    asyncio.run(scenario())
