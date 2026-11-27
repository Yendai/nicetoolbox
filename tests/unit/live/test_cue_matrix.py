import pytest

from nicetoolbox.live.cue_matrix import DEFAULT_CONFIG, CueMatrix, load_cue_config, pattern_packet
from nicetoolbox.live.cues import CueEvent


def _event(behaviour, part, state, t=1.0, person=0):
    return CueEvent(behaviour, person, part, state, t, int(t * 30), t - 1.0)


def _write(tmp_path, body):
    path = tmp_path / "cues.toml"
    path.write_text(body)
    return str(path)


def test_default_config_has_the_six_cells_in_row_column_order():
    config = load_cue_config()
    assert [(c.cell, c.label, c.index) for c in config.cells] == [
        (11, "Eyes closed", 0),
        (12, "Arms crossed", 1),
        (13, "Hand closed", 2),
        (21, "Gaze broken", 3),
        (22, "Legs crossed", 4),
        (23, "Fidgeting", 5),
    ]
    assert pattern_packet(config.cells[1].pattern) == "P010000:200,150;010000:200,0"


def test_cell_turning_on_sends_its_pattern_then_the_state():
    matrix = CueMatrix(load_cue_config())
    assert matrix.update(_event("body_crossing", "arms", "start")) == ["P010000:200,150;010000:200,0", "M010000"]
    assert matrix.mask == "010000"
    assert matrix.update(_event("body_crossing", "arms", "end")) == ["M000000"]  # change-only: no buzz


def test_part_and_wildcard_matching():
    matrix = CueMatrix(load_cue_config())
    matrix.update(_event("body_crossing", "legs", "start"))
    matrix.update(_event("hand_closure", "right_hand", "start"))
    assert matrix.active_cells() == [13, 22]
    assert matrix.mask == "001010"


def test_cell_stays_on_while_any_of_its_cues_is_on():
    matrix = CueMatrix(load_cue_config())
    assert matrix.update(_event("hand_closure", "left_hand", "start"))[0].startswith("P")
    assert matrix.update(_event("hand_closure", "right_hand", "start")) == []  # already on: no second buzz
    assert matrix.update(_event("hand_closure", "left_hand", "end")) == []  # right fist still held
    assert matrix.update(_event("hand_closure", "right_hand", "end")) == ["M000000"]


def test_two_people_are_tracked_apart():
    matrix = CueMatrix(load_cue_config())
    matrix.update(_event("body_crossing", "arms", "start", person=0))
    matrix.update(_event("body_crossing", "arms", "start", person=1))
    assert matrix.update(_event("body_crossing", "arms", "end", person=1)) == []
    assert matrix.mask == "010000"


def test_cues_with_no_cell_change_nothing():
    matrix = CueMatrix(load_cue_config())
    assert matrix.update(_event("something_new", "x", "start")) == []
    assert matrix.mask == "000000"


def test_custom_patterns_and_reminders(tmp_path):
    path = _write(
        tmp_path,
        """
[device]
rows = 2
cols = 3
repeat_every = 60
[[cells]]
cell = 12
label = "Arms"
cues = [{ behaviour = "body_crossing", part = "arms" }]
pattern = [
  { dots = "100100", on = 100, off = 50 },
  { dots = "010010", on = 100, off = 50 },
  { dots = "cell", on = 300 },
]
""",
    )
    matrix = CueMatrix(load_cue_config(path))
    packet = "P100100:100,50;010010:100,50;010000:300,0"
    assert matrix.update(_event("body_crossing", "arms", "start", t=10.0))[0] == packet
    assert matrix.tick(69.0) == []
    assert matrix.tick(70.0) == [packet]  # still crossed a minute later
    assert matrix.tick(100.0) == []
    matrix.update(_event("body_crossing", "arms", "end", t=101.0))
    assert matrix.tick(200.0) == []


def test_config_problems_are_all_reported(tmp_path):
    path = _write(
        tmp_path,
        """
[[cells]]
cell = 31
cues = []
pattern = [{ dots = "cell", on = 100 }]
[[cells]]
cell = 12
cues = [{ part = "arms" }]
pattern = [{ dots = "0101", on = 0 }]
[[cells]]
cell = 12
cues = []
pattern = []
""",
    )
    with pytest.raises(ValueError) as error:
        load_cue_config(path)
    message = str(error.value)
    for expected in ("cell 31", "needs a behaviour", "'0101'", "on 0", "listed twice", "1 to 16 steps"):
        assert expected in message


def test_describe_gives_the_page_its_grid():
    matrix = CueMatrix(load_cue_config(DEFAULT_CONFIG))
    matrix.update(_event("eye_closure", "both_eyes", "start"))
    grid = matrix.describe()
    assert (grid["rows"], grid["cols"], grid["mask"]) == (2, 3, "100000")
    assert grid["cells"][0] == {
        "cell": 11,
        "label": "Eyes closed",
        "index": 0,
        "packet": "P100000:200,150;100000:200,0",
        "cues": ["eye_closure:*"],
    }
