import pytest
from pydantic import ValidationError

from kvedio_agent1.core.vision.tracking import Detection, associate


def test_tracks_are_chronological_exclusive_and_local():
    car = Detection(category="car", box=[0, 0, 200, 200])
    moved = Detection(category="car", box=[20, 20, 220, 220])
    bus = Detection(category="bus", box=car.box)
    ids = associate([(200, moved), (0, car), (200, car), (300, bus), (2000, car)])
    assert ids[1] == ids[2]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("box", [[0, 0, 0, 0], [1, 1, 1001, 3], [-1, 0, 1, 1], [0, True, 5, 7]])
def test_invalid_boxes_never_enter_tracks(box):
    with pytest.raises(ValidationError):
        Detection(category="car", box=box)
