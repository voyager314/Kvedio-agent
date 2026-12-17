import json
from dataclasses import replace

import pytest

from kvedio_agent1.core.llm import Reply
from kvedio_agent1.core.media import identify, probe
from kvedio_agent1.core.storage import Storage
from kvedio_agent1.core.supervisor.answering import Answering
from kvedio_agent1.core.supervisor.chatting import Chatting
from kvedio_agent1.core.supervisor.planner import Plan
from kvedio_agent1.core.supervisor.review import Review
from kvedio_agent1.core.tasks import EventBus
from kvedio_agent1.core.workspace import Workspace


@pytest.fixture
def recording(tmp_path, two_shot_video):
    store = Storage(tmp_path / "video.db")
    identity = identify(two_shot_video)
    video = store.register_video(
        two_shot_video,
        size_bytes=identity.size_bytes,
        mtime_ns=identity.mtime_ns,
        fingerprint=identity.fingerprint,
    )
    yield store, store.record_media(video.id, probe(two_shot_video))
    store.close()


class Reader:
    model = "test"

    def __init__(self):
        self.batches = []
        self.result = {
            "readable": True,
            "observations": [{"frame": 0, "text": "红色", "uncertain": False}],
        }

    def describe(self, frames, prompt):
        assert all(path.exists() for _, path in frames)
        self.batches.append([stamp for stamp, _ in frames])
        return json.dumps(self.result)


class Judge:
    def complete(self, messages, *, json_mode):
        prompt = messages[0].content
        if "planner" in prompt:
            result = {"mode": "visual", "focus_ms": 501, "steps": []}
        elif "atomic" in prompt:
            result = {"claims": [{"text": "红色", "source": 0}, {"text": "明星", "source": 0}]}
        else:
            assert "audit" in prompt
            result = {"verdicts": ["CONFIRMED", "REJECT"]}
        return Reply(json.dumps(result), "test", 0, 0)


def test_job_and_followup_use_actual_pts_and_share_batches(recording, tmp_path):
    store, video = recording
    chat, vision = Judge(), Reader()
    review = Review(chat, vision, Workspace(tmp_path))
    vision.result["observations"][0]["detection"] = {"category": "car", "box": [0, 0, 200, 200]}
    job = store.create_job(video.id, "颜色", [])
    answer = Answering(store, EventBus(), chat, "test", review=review).answer(job, lambda *_: None)
    assert answer.text.startswith("CONFIRMED")
    assert "明星" not in answer.text
    assert len(answer.citations) == 1
    assert answer.citations[0].start_ms == vision.batches[0][0] > 501
    assert "候选轨迹 #1" in answer.citations[0].quote
    assert answer.citations[0].kind == "scene"
    assert Chatting(store, chat, review=review).answer("颜色", video=video).text == answer.text
    assert len(vision.batches) == 2 and len(vision.batches[1]) > 1


@pytest.mark.parametrize(
    ("response", "status"),
    [
        ({"readable": True, "observations": []}, "NOT_FOUND"),
        ({"readable": False, "observations": []}, "UNKNOWN"),
        (
            {"readable": True, "observations": [{"frame": 99, "text": "红色", "uncertain": False}]},
            "UNKNOWN",
        ),
        (
            {"readable": True, "observations": [{"frame": 0, "text": "红色", "uncertain": True}]},
            "POSSIBLE",
        ),
        ({}, "UNKNOWN"),
    ],
)
def test_visual_failure_and_uncertainty(recording, tmp_path, response, status):
    _, video = recording
    vision = Reader()
    vision.result = response
    review = Review(Judge(), vision, Workspace(tmp_path))
    plan = Plan((), "", "visual")
    result = review.answer(video, "颜色", plan, [], print)
    assert result.text.startswith(status)
    assert review.answer(
        replace(video, fingerprint="changed"), "颜色", plan, [], print
    ).text.startswith("UNKNOWN")
