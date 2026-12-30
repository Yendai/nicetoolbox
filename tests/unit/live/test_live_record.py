import csv
import os

import numpy as np
import pytest

from nicetoolbox.live.backends import RAW_FIELDS, MediapipeBackend, Observation
from nicetoolbox.live.record import Session, Take, load_take, parse_args, safe_name
from nicetoolbox.live.sources import Frame


def _frame(i, fps=10.0):
    return Frame(index=i, image=np.zeros((48, 64, 3), np.uint8), timestamp=i / fps, captured_at=0.0, capture_ms=0.0)


def _observation(i, hand_seen=True):
    raw = MediapipeBackend._empty_raw()
    raw["pose"][:] = i
    if hand_seen:
        raw["left_hand"][:] = i
        raw["hand_score"][0] = 0.9
    return Observation(raw=raw)


def test_take_round_trip(tmp_path):
    take = Take("arms crossed", "p01", ("bodies", "hands"), {"source": "0"})
    for i in range(5):
        take.add(_frame(i + 3), _observation(i, hand_seen=i < 4))
    path = take.save(str(tmp_path), notes="long sleeves")

    assert os.path.dirname(path) == str(tmp_path / "arms_crossed")
    data = load_take(path)
    assert data["meta"]["label"] == "arms_crossed" and data["meta"]["person"] == "p01"
    assert data["meta"]["frames"] == 5 and data["meta"]["fps"] == 10.0 and data["meta"]["image_size"] == [64, 48]
    assert data["meta"]["notes"] == "long sleeves" and data["meta"]["source"] == "0"
    np.testing.assert_allclose(data["timestamps"], [0, 0.1, 0.2, 0.3, 0.4])
    assert list(data["frame_index"]) == [3, 4, 5, 6, 7]
    assert data["pose"].shape == (5, *RAW_FIELDS["pose"]) and data["pose"][2, 0, 0] == 2
    assert np.isnan(data["right_hand"]).all() and np.isnan(data["left_hand"][4]).all()
    assert "face" not in data  # the face model did not run

    with open(tmp_path / "takes.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["file"] == "arms_crossed/" + os.path.basename(path)
    assert rows[0]["pose_seen"] == "1.00" and rows[0]["hands_seen"] == "0.80"


def test_two_takes_in_the_same_second_get_their_own_files(tmp_path):
    paths = []
    for _ in range(2):
        take = Take("none", "p01", ("bodies",))
        take.add(_frame(0), _observation(0))
        take.started = take.started.replace(microsecond=0)
        paths.append(take.save(str(tmp_path)))
    assert paths[0] != paths[1] and all(os.path.exists(p) for p in paths)


def test_take_needs_raw_keypoints():
    with pytest.raises(ValueError, match="keep_raw"):
        Take("none", "p01", ("bodies",)).add(_frame(0), Observation())


def _run(session, keys, fps=10.0, n=60):
    """Feed n frames; keys maps frame number -> key."""
    events = []
    for i in range(n):
        event = session.update(i / fps, _frame(i), _observation(i), keys.get(i))
        if event:
            events.append((i, event))
        if session.done:
            break
    return events


def test_space_counts_down_then_records_until_space(tmp_path):
    session = Session(lambda: Take("arms_crossed", "p01", ("bodies",)), str(tmp_path), countdown=1.0)
    events = _run(session, {2: " ", 30: " "})
    # SPACE at 0.2 s, recording from 1.2 s (frame 12) to the SPACE at frame 30
    assert events == [(12, "started"), (30, "saved")]
    take = load_take(session.saved[0])
    assert list(take["frame_index"]) == list(range(12, 30))


def test_delete_removes_the_last_take(tmp_path):
    session = Session(lambda: Take("none", "p01", ("bodies",)), str(tmp_path), countdown=0.0)
    events = _run(session, {1: " ", 5: " ", 6: "d"}, n=8)
    assert [e for _, e in events] == ["started", "saved", "deleted"]
    assert session.saved == [] and os.listdir(tmp_path / "none") == []
    with open(tmp_path / "takes.csv") as f:
        assert len(list(csv.reader(f))) == 1  # only the header


def test_automatic_takes(tmp_path):
    session = Session(
        lambda: Take("none", "p01", ("bodies",)), str(tmp_path), countdown=0.5, take_seconds=1.0, takes=2,
        rest_seconds=0.5,
    )  # fmt: skip
    events = _run(session, {}, n=100)
    assert [e for _, e in events] == ["started", "saved", "started", "saved"]
    assert session.done and all(load_take(p)["meta"]["frames"] == 10 for p in session.saved)


def test_quit_keeps_a_take_in_progress(tmp_path):
    session = Session(lambda: Take("none", "p01", ("bodies",)), str(tmp_path), countdown=0.0)
    events = _run(session, {0: " ", 5: "q"})
    assert [e for _, e in events] == ["started", "saved"] and session.done


def test_arguments():
    args = parse_args(["--label", "arms_crossed", "--person", "p01", "--parts", "bodies,faces"])
    assert args.parts == ("bodies", "faces")
    with pytest.raises(SystemExit):
        parse_args(["--label", "x", "--person", "p01", "--no-preview"])
    with pytest.raises(SystemExit):
        parse_args(["--label", "x", "--person", "p01", "--takes", "3"])
    assert safe_name(" arms crossed/2 ") == "arms_crossed_2"
