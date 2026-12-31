import csv

import numpy as np

from nicetoolbox.live.backends import MEDIAPIPE_POSE_INDEX, MediapipeBackend, Observation
from nicetoolbox.live.record import Take
from nicetoolbox.live.score_takes import main
from nicetoolbox.live.sources import Frame

# A seated person facing the camera, in pixels (their left is on the image right).
SEATED = {
    "left_shoulder": (300, 100), "right_shoulder": (200, 100), "left_wrist": (300, 350), "right_wrist": (200, 350),
    "left_hip": (280, 350), "right_hip": (220, 350), "left_knee": (290, 400), "right_knee": (210, 400),
    "left_ankle": (290, 550), "right_ankle": (210, 550),
}  # fmt: skip
FOLDED = {"left_wrist": (210, 240), "right_wrist": (290, 250)}


def _save(tmp_path, label, moved=None, frames=40, unseen_every=0):
    take = Take(label, "p01", ("bodies",))
    for i in range(frames):
        raw = MediapipeBackend._empty_raw()
        raw["pose"][:, 3] = 0.0
        for name, index in MEDIAPIPE_POSE_INDEX.items():
            hidden = unseen_every and i % unseen_every == 0 and name.endswith("wrist")
            raw["pose"][index] = (*(moved or {}).get(name, SEATED[name]), 0.0, 0.0 if hidden else 1.0)
        image = np.zeros((10, 10, 3), np.uint8)
        take.add(Frame(i, image, i / 10.0, 0.0, 0.0), Observation(raw=raw))
    take.started = take.started.replace(second=len(list(tmp_path.rglob("*.npz"))) % 60)
    take.save(str(tmp_path))


def test_crossed_takes_cue_and_none_takes_do_not(tmp_path, capsys):
    _save(tmp_path, "arms_crossed", FOLDED)
    _save(tmp_path, "arms_crossed", FOLDED, unseen_every=5)  # wrists hidden now and then
    _save(tmp_path, "none")
    _save(tmp_path, "session", FOLDED)  # skipped: needs ELAN times

    rows = main(["--dir", str(tmp_path), "--plot"])

    assert [r["label"] for r in rows].count("session") == 0 and len(rows) == 3
    crossed = [r for r in rows if r["label"] == "arms_crossed"]
    assert all(r["cue"] for r in crossed)
    assert crossed[0]["cue_after_s"] == 2.0  # the 2 s hold, from the first frame
    assert crossed[1]["seen"] == 0.8
    none = [r for r in rows if r["label"] == "none"][0]
    assert not none["cue"] and none["crossed"] == 0.0

    out = capsys.readouterr().out
    assert "arms_crossed: caught 2 of 2 takes" in out
    assert "none: false cue in 0 of 1 takes" in out
    assert "Scores separate cleanly" in out
    assert (tmp_path / "score_plot.png").exists()
    with open(tmp_path / "score_report.csv") as f:
        assert len(list(csv.DictReader(f))) == 3


def test_overlap_is_reported(tmp_path, capsys):
    _save(tmp_path, "arms_crossed")  # "crossed" but the arms never moved
    _save(tmp_path, "none", FOLDED)
    main(["--dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "caught 0 of 1" in out and "false cue in 1 of 1" in out and "Scores overlap" in out
