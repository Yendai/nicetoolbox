"""
Organise live cues into the wristband's 2 x 3 grid and turn them into packets for the band.

The layout lives in a config file (cue_matrix.toml by default): which detector cues light which
cell, and which vibration pattern a cell plays when it turns on. CueMatrix keeps one on/off state
per cell and returns the text commands to send to the band whenever a cell changes:

    P<dots>:<on>,<off>;<dots>:<on>,<off>;...   play a pattern (one step per ;)
    M<dots>                                     the current on/off state of every cell

<dots> is one character per cell, row 1 then row 2, "1" = that cell's motor. For example cell 12
turning on with the default two-buzz pattern sends "P010000:200,150;010000:200,0" then "M010000".
Commands carry no line ending; whatever sends them ends each one with a newline.

Nothing here knows about Bluetooth or the page, so the same matrix can feed any transport.
"""

import os
from dataclasses import dataclass, field

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "cue_matrix.toml")
MAX_STEPS = 16  # the band's pattern buffer
MAX_DOTS = 6  # motors the band drives
MAX_STEP_MS = 5000


@dataclass
class CueRule:
    """Which cues light a cell: a detector behaviour, and a part name or "*" for any part."""

    behaviour: str
    part: str = "*"

    def matches(self, event) -> bool:
        return event.behaviour == self.behaviour and self.part in ("*", event.part)


@dataclass
class Step:
    """Motors `dots` on for `on` ms, then all off for `off` ms."""

    dots: str
    on: int
    off: int = 0


@dataclass
class Cell:
    cell: int  # row * 10 + column, e.g. 12
    label: str
    index: int  # position in a dots string, from 0
    cues: list[CueRule]
    pattern: list[Step]


@dataclass
class CueMatrixConfig:
    rows: int
    cols: int
    cells: list[Cell]
    repeat_every: float = 0.0


def load_cue_config(path: str = None) -> CueMatrixConfig:
    """
    Read and check a cue matrix config.

    Raises:
        ValueError: With every problem found, so a typo in the file is easy to fix.
    """
    with open(path or DEFAULT_CONFIG, "rb") as f:
        raw = tomllib.load(f)

    device = raw.get("device", {})
    rows, cols = int(device.get("rows", 2)), int(device.get("cols", 3))
    n = rows * cols
    problems = []
    if not 0 < n <= MAX_DOTS:
        problems.append(f"device has {rows} x {cols} = {n} dots; the band drives 1 to {MAX_DOTS}")

    cells, seen = [], set()
    for i, entry in enumerate(raw.get("cells", [])):
        where = f"cells[{i}]"
        number = entry.get("cell")
        if not isinstance(number, int) or not (1 <= number // 10 <= rows and 1 <= number % 10 <= cols):
            problems.append(f"{where}: cell {number!r} is not row then column within {rows} x {cols}, e.g. 12")
            continue
        if number in seen:
            problems.append(f"{where}: cell {number} is listed twice")
        seen.add(number)
        index = (number // 10 - 1) * cols + (number % 10 - 1)
        where = f"cell {number}"

        cues = []
        for rule in entry.get("cues", []):
            if "behaviour" not in rule:
                problems.append(f"{where}: a cue needs a behaviour, got {rule}")
                continue
            cues.append(CueRule(rule["behaviour"], rule.get("part", "*")))

        own = "".join("1" if d == index else "0" for d in range(n))
        steps = []
        for step in entry.get("pattern", []):
            dots = own if step.get("dots", "cell") == "cell" else str(step["dots"])
            on, off = step.get("on"), step.get("off", 0)
            if len(dots) != n or set(dots) - {"0", "1"}:
                problems.append(f'{where}: dots {dots!r} must be {n} characters of 0 and 1, or "cell"')
            if not isinstance(on, int) or not 0 < on <= MAX_STEP_MS:
                problems.append(f"{where}: on {on!r} must be 1 to {MAX_STEP_MS} ms")
            if not isinstance(off, int) or not 0 <= off <= MAX_STEP_MS:
                problems.append(f"{where}: off {off!r} must be 0 to {MAX_STEP_MS} ms")
            steps.append(Step(dots, on, off))
        if not 0 < len(steps) <= MAX_STEPS:
            problems.append(f"{where}: pattern needs 1 to {MAX_STEPS} steps, has {len(steps)}")

        cells.append(Cell(number, entry.get("label", str(number)), index, cues, steps))

    repeat_every = float(device.get("repeat_every", raw.get("repeat_every", 0)))
    if repeat_every < 0:
        problems.append("repeat_every must be 0 (off) or more seconds")
    if problems:
        raise ValueError(f"Problems in cue config {path or DEFAULT_CONFIG}:\n  " + "\n  ".join(problems))
    return CueMatrixConfig(rows, cols, sorted(cells, key=lambda c: c.cell), repeat_every)


def pattern_packet(steps: list[Step]) -> str:
    """The P command for a pattern, e.g. "P010000:200,150;010000:200,0"."""
    return "P" + ";".join(f"{s.dots}:{s.on},{s.off}" for s in steps)


@dataclass
class _CellState:
    active: set = field(default_factory=set)  # (person, part) keys whose cue is on
    last_sent: float = None  # stream time the pattern was last sent


class CueMatrix:
    """
    Cell states and band commands from a stream of CueEvents.

    Args:
        config (CueMatrixConfig): From load_cue_config.
    """

    def __init__(self, config: CueMatrixConfig):
        self.config = config
        self._state = {cell.cell: _CellState() for cell in config.cells}

    @property
    def mask(self) -> str:
        """Every cell's on/off state as a dots string, e.g. "010000" while only cell 12 is on."""
        on = {cell.index for cell in self.config.cells if self._state[cell.cell].active}
        return "".join("1" if i in on else "0" for i in range(self.config.rows * self.config.cols))

    def active_cells(self) -> list[int]:
        return [cell.cell for cell in self.config.cells if self._state[cell.cell].active]

    def update(self, event) -> list[str]:
        """
        Feed one CueEvent.

        Returns:
            list: Commands for the band, in order: a P packet for each cell that just turned on,
            then an M packet if any cell changed. Empty if nothing changed.
        """
        before = self.mask
        commands = []
        key = (event.person, event.part)
        for cell in self.config.cells:
            if not any(rule.matches(event) for rule in cell.cues):
                continue
            state = self._state[cell.cell]
            was_on = bool(state.active)
            if event.state == "start":
                state.active.add(key)
            else:
                state.active.discard(key)
            if state.active and not was_on:
                commands.append(pattern_packet(cell.pattern))
                state.last_sent = event.timestamp
        after = self.mask
        if after != before:
            commands.append("M" + after)
        return commands

    def tick(self, timestamp: float) -> list[str]:
        """Call once per frame: replays the pattern of cells that stayed on for repeat_every seconds."""
        every = self.config.repeat_every
        commands = []
        if every <= 0:
            return commands
        for cell in self.config.cells:
            state = self._state[cell.cell]
            if state.active and timestamp - state.last_sent >= every - 1e-6:
                commands.append(pattern_packet(cell.pattern))
                state.last_sent = timestamp
        return commands

    def describe(self) -> dict:
        """The grid for the page: layout, labels, each cell's test packet, and the current state."""
        return {
            "rows": self.config.rows,
            "cols": self.config.cols,
            "mask": self.mask,
            "cells": [
                {
                    "cell": cell.cell,
                    "label": cell.label,
                    "index": cell.index,
                    "packet": pattern_packet(cell.pattern),
                    "cues": [f"{rule.behaviour}:{rule.part}" for rule in cell.cues],
                }
                for cell in self.config.cells
            ],
        }
