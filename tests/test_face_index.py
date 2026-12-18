"""Cross-session collection searches with real media, SQLite and Windows encryption."""

import asyncio
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from textual.widgets import Input, RichLog

from kvedio_agent1.core.config import load_or_create
from kvedio_agent1.core.config.schema import FaceConfig, RuntimeLimits
from kvedio_agent1.core.memory.library import LibraryMemory
from kvedio_agent1.core.pipeline import Pipeline, Stages
from kvedio_agent1.core.storage import Storage
from kvedio_agent1.core.supervisor.library import LibrarySearch
from kvedio_agent1.core.supervisor.routing import Route
from kvedio_agent1.core.tasks import Cancellation, Cancelled, EventBus
from kvedio_agent1.core.vision.face_index import FaceIndex
from kvedio_agent1.core.vision.faces import FaceEncoder
from kvedio_agent1.core.workspace import Workspace
from kvedio_agent1.interface.tui import Workbench

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows user encryption")


@pytest.fixture
def config(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.write_bytes(b"weights")
    vector = np.eye(1, 128, dtype=np.float32)
    encoder = Mock()
    encoder.features.return_value = list(vector)
    encoder.references = vector
    monkeypatch.setattr("kvedio_agent1.core.vision.face_index.FaceEncoder", lambda _: encoder)
    monkeypatch.setattr("kvedio_agent1.tools.library.FaceMatcher", lambda *_: encoder)
    monkeypatch.setattr("kvedio_agent1.core.vision.face_index.BLOCK_MS", 1000)
    return FaceConfig(detector=weights, recognizer=weights, persist_index=True, threshold=0.6)


def test_anonymous_ingestion_and_restart(tmp_path, config, two_shot_video, home):
    db = tmp_path / "index.db"
    store = Storage(db)
    index = FaceIndex(store, config)
    pipeline = Pipeline(
        store, EventBus(), Stages(RuntimeLimits(), Workspace(tmp_path), faces=index)
    )
    job = pipeline.submit(two_shot_video, "", Route("analyze_video", ("video",)), analyze_only=True)
    pipeline.run(job)
    video = store.video(job.video_id)
    key = index.signature() + video.fingerprint
    assert store.face_offsets(video.id, key) == {0, 1000}
    assert np.eye(1, 128, dtype="<f4").tobytes() not in store.face_block(video.id, key, 0)
    store.close()
    store = Storage(db)
    config = config.model_copy(update={"references": {"甲": tmp_path / "portrait"}})
    service = LibrarySearch(LibraryMemory(store, None), None, faces=FaceIndex(store, config))

    async def scenario():
        app = Workbench(load_or_create(), store, Mock(), EventBus(), library=service)
        async with app.run_test() as pilot:
            for question in ("哪些视频有甲出镜", "/search face 甲"):
                app.query_one("#prompt", Input).value = question
                await pilot.press("enter")
                for _ in range(30):
                    await pilot.pause(0.05)
                    text = "".join(line.text for line in app.query_one("#chat", RichLog).lines)
                    if text.count("甲参考照匹配") >= (2 if question.startswith("/") else 1):
                        break
            assert text.count("甲参考照匹配") == 2 and two_shot_video.name in text

    asyncio.run(scenario())
    assert store.clear_faces() == 2
    assert not service.search_library("甲", "face", print, Cancellation())
    store.close()


def test_resume_replacement_and_model_invalidation(tmp_path, config, two_shot_video):
    path = tmp_path / "local.mp4"
    path.write_bytes(two_shot_video.read_bytes())
    store = Storage(tmp_path / "db")
    pipeline = Pipeline(store, EventBus(), Stages(RuntimeLimits(), Workspace(tmp_path)))
    job = pipeline.submit(path, "", Route("analyze_video", ("video",)), analyze_only=True)
    pipeline.run(job)
    video = store.video(job.video_id)
    index = FaceIndex(store, config)
    signal = Cancellation()
    with pytest.raises(Cancelled):
        index.build(
            video, lambda p, _: signal.cancel() if p >= 0.5 else None, signal.raise_if_cancelled
        )
    assert index.build(video, lambda *_: None, lambda: None) == 1
    assert index.build(video, lambda *_: None, lambda: None) == 0
    config.detector.write_bytes(b"replacement")
    assert index.build(video, lambda *_: None, lambda: None) == 2
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="变更"):
        index.build(video, lambda *_: None, lambda: None)
    store.close()


def test_backfill_groups_all_recordings_and_rejects_bad_blocks(tmp_path, config, two_shot_video):
    config = config.model_copy(update={"references": {"甲": tmp_path / "portrait"}})
    store = Storage(tmp_path / "index.db")
    pipeline = Pipeline(store, EventBus(), Stages(RuntimeLimits(), Workspace(tmp_path)))
    index = FaceIndex(store, config)
    service = LibrarySearch(LibraryMemory(store, None), None, faces=index)
    videos = []
    for i in range(3):
        path = tmp_path / f"{i}.mp4"
        path.write_bytes(two_shot_video.read_bytes() + bytes([i]))
        job = pipeline.submit(path, "", Route("analyze_video", ("video",)), analyze_only=True)
        pipeline.run(job)
        videos.append(store.video(job.video_id))
    logs = []
    service.index_faces(logs.append, Cancellation())
    assert len(service.search_library("甲", "face", logs.append, Cancellation())) == 3
    broken = videos[-1]
    store.save_face_block(broken.id, index.signature() + broken.fingerprint, 0, b"bad")
    assert set(service.search_library("甲", "face", logs.append, Cancellation())) == {
        videos[0].id,
        videos[1].id,
    }
    assert "覆盖不完整" in logs[-1]
    service.index_faces(logs.append, Cancellation())
    assert len(service.search_library("甲", "face", logs.append, Cancellation())) == 3
    assert not service.search_library("乙", "face", logs.append, Cancellation())
    assert "UNKNOWN" in logs[-1]
    assert store.clear_faces(before=1) == 0
    store.close()


def test_encoder_filters_ambiguous_portraits_and_normalizes():
    encoder = FaceEncoder.__new__(FaceEncoder)
    encoder.detector = Mock()
    encoder.recognizer = Mock()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    encoder.detector.detect.return_value = (0, None)
    assert not encoder.features(image)
    face = np.array([0, 0, 60, 60])
    encoder.detector.detect.return_value = (1, [face, face])
    assert not encoder.features(image, portrait=True)
    encoder.recognizer.feature.return_value = np.ones((1, 128), dtype=np.float32)
    vectors = encoder.features(image)
    assert len(vectors) == 2
    assert np.linalg.norm(vectors[0]) == pytest.approx(1)
