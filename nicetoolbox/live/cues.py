"""
Cue events and the causal duration filter shared by the live feature detectors.

The batch detectors keep runs that last at least `min_duration`, judged after the fact. A live
cue can only fire once a behaviour has already lasted `min_duration`, so a cue starts that long
after the behaviour starts, and ends on the first frame the behaviour stops or is not seen.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CueEvent:
    """A behaviour starting or stopping, as it would be relayed to the therapist.

    Attributes:
        behaviour (str): Name of the behaviour, e.g. "hand_closure" or "eye_closure".
        person (int): Person position in the backend's output.
        part (str): Body part, e.g. "left_hand" or "both_eyes".
        state (str): "start" or "end".
        timestamp (float): Stream time of the frame that triggered the event, in seconds.
        frame (int): Index of that frame.
        onset (float): Stream time the behaviour itself began (its first frame).
    """

    behaviour: str
    person: int
    part: str
    state: str
    timestamp: float
    frame: int
    onset: float


class _Run:
    def __init__(self):
        self.start = None  # stream time of the first frame in the current run
        self.active = False  # True once the run has lasted min_duration and a cue started
        self.last_seen = None  # stream time of the last frame the behaviour was seen
        self.absent_since = None  # stream time the behaviour was first clearly absent, while the run holds


class SustainedCue:
    """
    Turns a per-frame yes/no/unknown signal into start and end cues, per (person, part).

    Args:
        behaviour (str): Name put on the events.
        min_duration (float): Seconds the signal must hold before a cue starts (0 = immediately).
        max_gap_duration (float): Seconds the signal may be unknown in the middle of a run without
            ending it (0 = any unknown frame ends the run). The live counterpart of the batch
            detectors' gap filling: a brief tracking dropout does not restart the count or end
            the cue.
        end_duration (float): Seconds the behaviour must stay clearly absent before the run ends
            (0 = the first absent frame ends it). Hysteresis: a frame or two that jitter below the
            threshold do not end a cue that is still going on. The end is then reported on the
            frame that completes end_duration, so it arrives that much later. Absent frames never
            start a cue.
    """

    def __init__(self, behaviour: str, min_duration: float, max_gap_duration: float = 0.0, end_duration: float = 0.0):
        self.behaviour = behaviour
        self.min_duration = min_duration
        self.max_gap_duration = max_gap_duration
        self.end_duration = end_duration
        self._runs: dict[tuple[int, str], _Run] = {}
        self._seen: set = set()

    def step(self, person: int, part: str, present: float, timestamp: float, frame: int, events: list) -> float:
        """
        Feed one frame's signal for one (person, part).

        Args:
            present (float): 1 if the behaviour is seen this frame, 0 if not, NaN if unknown
                (e.g. the hand or face was not detected). Unknown ends a run once it has lasted
                longer than max_gap_duration.
            events (list): Start/end CueEvents are appended here.

        Returns:
            float: 1 while a cue is active, 0 otherwise, NaN where the signal was unknown.
        """
        key = (person, part)
        self._seen.add(key)
        run = self._runs.setdefault(key, _Run())
        if np.isnan(present) and run.start is not None and timestamp - run.last_seen <= self.max_gap_duration + 1e-6:
            # A short dropout inside a run: hold the run and the cue, but report the frame as unknown.
            return np.nan
        if present == 0 and run.start is not None and self.end_duration > 0:
            # Clearly absent inside a run: hold it until the absence has lasted end_duration.
            if run.absent_since is None:
                run.absent_since = timestamp
            if timestamp - run.absent_since < self.end_duration - 1e-6:
                return 1.0 if run.active else 0.0
        if np.isnan(present) or present == 0:
            if run.active:
                events.append(CueEvent(self.behaviour, person, part, "end", timestamp, frame, run.start))
            run.start, run.active, run.absent_since = None, False, None
            return np.nan if np.isnan(present) else 0.0

        if run.start is None:
            run.start = timestamp
        run.last_seen = timestamp
        run.absent_since = None
        # The tolerance keeps float timestamps (e.g. 0.7 - 0.2) from missing the boundary.
        if not run.active and timestamp - run.start >= self.min_duration - 1e-6:
            run.active = True
            events.append(CueEvent(self.behaviour, person, part, "start", timestamp, frame, run.start))
        return 1.0 if run.active else 0.0

    def end_frame(self, timestamp: float, frame: int, events: list) -> None:
        """Call after every frame: ends the cues of any (person, part) not fed this frame."""
        for key in [k for k in self._runs if k not in self._seen]:
            run = self._runs.pop(key)
            if run.active:
                events.append(CueEvent(self.behaviour, *key, "end", timestamp, frame, run.start))
        self._seen = set()
