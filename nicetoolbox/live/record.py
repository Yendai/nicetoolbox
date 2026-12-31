"""
Record stand-in training data: webcam frames in, keypoints out, one file per labelled take.

You choose the label before recording (for example arms_crossed), then record takes of yourself
or a volunteer doing it. Each take is saved as

    <out-dir>/<label>/<person>_<date>-<time>.npz    the keypoints of every frame (see load_take)
    <out-dir>/takes.csv                              one line per take, to see what you have

and with --save-video, the take's video next to the .npz, so a label can be checked or redone in
ELAN later. Only keypoints are saved by default.

    python -m nicetoolbox.live.record --label arms_crossed --person p01
    python -m nicetoolbox.live.record --label none --person p01 --takes 5 --take-seconds 10

In the window: SPACE starts a take (after a short countdown) and stops it, D deletes the last take,
Q quits. With --takes N the takes run by themselves: countdown, record for --take-seconds, rest,
repeat, so you can stay in position. Also record "none" takes (sitting naturally, talking, moving
the hands about): a model learns a behaviour from the contrast with everything else.

The whole take carries the one label, so start doing the behaviour during the countdown and keep
it up until the take stops. Frames are never mirrored in the file, so left and right are the
person's own; --mirror-preview only flips what you see.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np

from .backends import RAW_FIELDS, create_backend
from .sources import open_source

FORMAT_VERSION = 1
PARTS = ("bodies", "hands", "faces")
# Which RAW_FIELDS each model fills; fields of models that did not run are left out of the file.
PART_FIELDS = {
    "bodies": ("pose", "pose_world"),
    "hands": ("left_hand", "right_hand", "left_hand_world", "right_hand_world", "hand_score"),
    "faces": ("face", "face_blendshapes"),
}
CSV_COLUMNS = ["file", "label", "person", "frames", "seconds", "fps", "pose_seen", "hands_seen", "recorded", "notes"]


def safe_name(text: str) -> str:
    """A label or person id as it can appear in a file name."""
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip())
    if not cleaned:
        raise ValueError(f"{text!r} has no letters or digits to use in a file name")
    return cleaned


class Take:
    """The frames of one take, collected in memory until save()."""

    def __init__(self, label: str, person: str, parts, meta: dict = None):
        self.label, self.person = safe_name(label), safe_name(person)
        self.fields = [name for part in parts for name in PART_FIELDS[part]]
        self.meta = dict(meta or {})
        self.started = datetime.now()
        self.timestamps, self.frame_index = [], []
        self.data = {name: [] for name in self.fields}
        self.image_size = None

    def __len__(self) -> int:
        return len(self.timestamps)

    def add(self, frame, observation) -> None:
        if observation.raw is None:
            raise ValueError("the backend must be created with keep_raw=True to record keypoints")
        self.timestamps.append(frame.timestamp)
        self.frame_index.append(frame.index)
        self.image_size = (frame.image.shape[1], frame.image.shape[0])
        for name in self.fields:
            self.data[name].append(observation.raw[name])

    def save(self, out_dir: str, notes: str = "") -> str:
        """Write the take's .npz and add its line to takes.csv. Returns the .npz path."""
        if not self.timestamps:
            raise ValueError("an empty take has nothing to save")
        folder = os.path.join(out_dir, self.label)
        os.makedirs(folder, exist_ok=True)
        stem = f"{self.person}_{self.started:%Y%m%d-%H%M%S}"
        path = os.path.join(folder, stem + ".npz")
        n = 1
        while os.path.exists(path):  # two takes in the same second
            n += 1
            path = os.path.join(folder, f"{stem}-{n}.npz")

        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        timestamps -= timestamps[0]
        seconds = float(timestamps[-1]) if len(timestamps) > 1 else 0.0
        fps = (len(timestamps) - 1) / seconds if seconds > 0 else 0.0
        meta = {
            "format_version": FORMAT_VERSION,
            "label": self.label,
            "person": self.person,
            "recorded": self.started.isoformat(timespec="seconds"),
            "frames": len(timestamps),
            "seconds": round(seconds, 3),
            "fps": round(fps, 2),
            "image_size": list(self.image_size),
            "fields": {name: list(RAW_FIELDS[name]) for name in self.fields},
            "notes": notes,
            **self.meta,
        }
        arrays = {name: np.asarray(values, dtype=np.float32) for name, values in self.data.items()}
        np.savez_compressed(
            path,
            timestamps=timestamps,
            frame_index=np.asarray(self.frame_index, dtype=np.int64),
            meta=np.array(json.dumps(meta)),
            **arrays,
        )

        seen = {key: self._seen(key, arrays) for key in ("pose", "hands")}
        index = os.path.join(out_dir, "takes.csv")
        new = not os.path.exists(index)
        with open(index, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(CSV_COLUMNS)
            writer.writerow(
                [os.path.relpath(path, out_dir).replace(os.sep, "/"), self.label, self.person, len(timestamps),
                 meta["seconds"], meta["fps"], seen["pose"], seen["hands"], meta["recorded"], notes]
            )  # fmt: skip
        return path

    @staticmethod
    def _seen(key: str, arrays: dict) -> str:
        """Share of frames where the pose (or at least one hand) was found, e.g. "0.97"; "" if not recorded."""
        if key == "pose" and "pose" in arrays:
            return f"{np.mean(~np.isnan(arrays['pose'][:, :, 0]).any(axis=1)):.2f}"
        if key == "hands" and "hand_score" in arrays:
            return f"{np.mean(arrays['hand_score'].max(axis=1) > 0):.2f}"
        return ""


def load_take(path: str) -> dict:
    """
    Read a take back.

    Returns:
        dict: "meta" (label, person, fps, image_size, ...), "timestamps" (frames,) seconds from the
        take's first frame, "frame_index", and one array per recorded field with frames first, e.g.
        "pose" (frames, 33, 4) and "left_hand" (frames, 21, 3). Points not seen in a frame are NaN.
    """
    with np.load(path) as data:
        take = {name: data[name] for name in data.files if name != "meta"}
        take["meta"] = json.loads(str(data["meta"]))
    return take


def remove_take(path: str, out_dir: str) -> None:
    """Delete a take's files and its line in takes.csv."""
    for file in (path, os.path.splitext(path)[0] + ".mp4"):
        if os.path.exists(file):
            os.remove(file)
    index = os.path.join(out_dir, "takes.csv")
    if os.path.exists(index):
        name = os.path.relpath(path, out_dir).replace(os.sep, "/")
        with open(index, newline="") as f:
            rows = [row for row in csv.reader(f) if not row or row[0] != name]
        with open(index, "w", newline="") as f:
            csv.writer(f).writerows(rows)


class Session:
    """
    The recording state machine, without any window: idle -> countdown -> recording -> idle.

    Call update() once per frame with the time and the keys pressed; it returns what happened.
    Auto mode (takes > 0) starts each take by itself and stops it after take_seconds.
    """

    def __init__(self, make_take, out_dir, countdown=3.0, take_seconds=0.0, takes=0, rest_seconds=3.0, notes=""):
        if takes and take_seconds <= 0:
            raise ValueError("--takes needs --take-seconds, so each take knows when to stop")
        self.make_take, self.out_dir, self.notes = make_take, out_dir, notes
        self.countdown, self.take_seconds = countdown, take_seconds
        self.takes, self.rest_seconds = takes, rest_seconds
        self.state, self.since = "idle", None
        self.take = None
        self.saved = []
        self.done = False

    def status(self, now: float) -> str:
        if self.state == "countdown":
            return f"Starting in {max(self.countdown - (now - self.since), 0):.0f}"
        if self.state == "recording":
            limit = f" / {self.take_seconds:.0f}" if self.take_seconds else ""
            return f"REC {now - self.since:.1f}{limit} s   take {len(self.saved) + 1}"
        if self.takes:
            return f"Rest   next take {len(self.saved) + 1} of {self.takes}"
        return f"Ready: SPACE to record   {len(self.saved)} saved"

    def update(self, now: float, frame=None, observation=None, key: str = None) -> str:
        """Advance by one frame. Returns "started", "saved", "deleted", "quit" or "" (nothing happened)."""
        if key == "q":
            saved = self._stop(now)
            self.done = True
            return saved or "quit"
        if key == "d" and self.state == "idle" and self.saved:
            remove_take(self.saved.pop(), self.out_dir)
            return "deleted"

        if self.state == "idle":
            auto_due = self.takes and (self.since is None or now - self.since >= self.rest_seconds)
            if key == " " or auto_due:
                self.state, self.since = "countdown", now
        elif self.state == "countdown" and now - self.since >= self.countdown:
            self.state, self.since = "recording", now
            self.take = self.make_take()
            if frame is not None:
                self.take.add(frame, observation)
            return "started"
        elif self.state == "recording":
            if key == " " or (self.take_seconds and now - self.since >= self.take_seconds):
                return self._stop(now)
            if frame is not None:
                self.take.add(frame, observation)
        return ""

    def _stop(self, now: float) -> str:
        was_recording = self.state == "recording"
        self.state, self.since = "idle", now
        take, self.take = self.take, None
        if not was_recording or not take or not len(take):
            return ""
        self.saved.append(take.save(self.out_dir, self.notes))
        if self.takes and len(self.saved) >= self.takes:
            self.done = True
        return "saved"


def draw_preview(image, observation, status: str, recording: bool, mirror: bool = False):
    """The frame with every recorded point as a dot, and the status line on top."""
    import cv2

    raw = observation.raw or {}
    out = image.copy()
    for name, color in (("pose", (255, 200, 0)), ("left_hand", (0, 200, 0)), ("right_hand", (0, 140, 255))):
        points = raw.get(name)
        if points is None:
            continue
        for x, y in points[:, :2]:
            if not np.isnan(x):
                cv2.circle(out, (int(x), int(y)), 3, color, -1)
    if mirror:
        out = cv2.flip(out, 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (0, 0, 200) if recording else (40, 40, 40), -1)
    cv2.putText(out, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Record labelled keypoint takes for training data.")
    parser.add_argument("--label", required=True, help="What every take shows, e.g. arms_crossed or none.")
    parser.add_argument("--person", required=True, help="Who is recorded, as an id (e.g. p01), used to split data.")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or a video file path.")
    parser.add_argument("--out-dir", default="recordings", help="Where takes are saved (default: recordings).")
    parser.add_argument(
        "--parts", default="bodies,hands", help=f"Models to record, comma-separated from {', '.join(PARTS)}."
    )
    parser.add_argument("--pose-model", default="lite", choices=["lite", "full", "heavy"], help="MediaPipe pose size.")
    parser.add_argument("--countdown", type=float, default=3.0, help="Seconds between SPACE and recording.")
    parser.add_argument("--take-seconds", type=float, default=0.0, help="Stop each take after this long (0 = SPACE).")
    parser.add_argument(
        "--takes", type=int, default=0, help="Record this many takes by themselves (needs --take-seconds)."
    )
    parser.add_argument("--rest-seconds", type=float, default=3.0, help="Pause between automatic takes.")
    parser.add_argument("--save-video", action="store_true", help="Also save each take's video (.mp4).")
    parser.add_argument(
        "--mirror-preview", action="store_true", help="Flip the window like a mirror (files unchanged)."
    )
    parser.add_argument("--no-preview", action="store_true", help="No window; needs --takes.")
    parser.add_argument("--notes", default="", help="Free text saved with every take, e.g. 'long sleeves, low light'.")
    args = parser.parse_args(argv)

    args.parts = tuple(p.strip() for p in args.parts.split(",") if p.strip())
    if not args.parts or set(args.parts) - set(PARTS):
        parser.error(f"--parts takes a comma-separated list of {', '.join(PARTS)}")
    if args.no_preview and not args.takes:
        parser.error("--no-preview needs --takes N and --take-seconds S, since there are no keys to press")
    if args.takes and args.take_seconds <= 0:
        parser.error("--takes needs --take-seconds")
    try:
        safe_name(args.label), safe_name(args.person)
    except ValueError as e:
        parser.error(str(e))
    return args


def main(argv=None) -> list[str]:
    import cv2

    args = parse_args(argv)
    backend = create_backend("mediapipe", parts=args.parts, pose_variant=args.pose_model, keep_raw=True)
    meta = {"source": args.source, "backend": "mediapipe", "parts": list(args.parts), "pose_model": args.pose_model}
    session = Session(
        lambda: Take(args.label, args.person, args.parts, meta),
        args.out_dir,
        countdown=args.countdown,
        take_seconds=args.take_seconds,
        takes=args.takes,
        rest_seconds=args.rest_seconds,
        notes=args.notes,
    )
    print(f"Recording '{safe_name(args.label)}' takes of '{safe_name(args.person)}' into {args.out_dir}")
    print("SPACE start/stop, D delete last take, Q quit" if not args.no_preview else "Running automatic takes")

    video = None  # (cv2.VideoWriter, temporary path) while a take is recorded with --save-video
    is_camera = args.source.isdigit()
    clock = time.perf_counter
    t0 = clock()

    def handle(event, frame=None):
        nonlocal video
        if event == "started":
            print(f"Take {len(session.saved) + 1}: recording")
        if session.state == "recording" and args.save_video and frame is not None:
            if video is None:
                path = os.path.join(args.out_dir, session.take.label, f".recording-{os.getpid()}.mp4")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                h, w = frame.image.shape[:2]
                # Row n of the .npz is frame n of the video, whatever speed the player shows it at.
                video = (cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)), path)
            video[0].write(frame.image)
        if event in ("saved", "quit") and video:
            video[0].release()
            if event == "saved":
                os.replace(video[1], os.path.splitext(session.saved[-1])[0] + ".mp4")
            elif os.path.exists(video[1]):
                os.remove(video[1])
            video = None
        if event == "saved":
            meta = load_take(session.saved[-1])["meta"]
            print(f"  saved {session.saved[-1]}  ({meta['frames']} frames, {meta['seconds']} s, {meta['fps']} fps)")
        elif event == "deleted":
            print("  deleted the last take")

    try:
        for frame in open_source(args.source, realtime=True):
            observation = backend(frame.image, frame.timestamp)
            # A video file plays on its own clock, so its takes follow the file's timing.
            now = (clock() - t0) if is_camera else frame.timestamp
            key = None
            if not args.no_preview:
                window = draw_preview(
                    frame.image, observation, session.status(now), session.state == "recording", args.mirror_preview
                )
                cv2.imshow("nicetoolbox record", window)
                code = cv2.waitKey(1) & 0xFF
                key = chr(code).lower() if code != 255 else None
            handle(session.update(now, frame, observation, key), frame)
            if session.done:
                break
        else:  # the source ended: keep a take that was still recording
            handle(session.update(float("inf"), key="q"))
    finally:
        if video:
            video[0].release()
        backend.close()
        if not args.no_preview:
            cv2.destroyAllWindows()
    print(f"{len(session.saved)} takes saved. Index: {os.path.join(args.out_dir, 'takes.csv')}")
    return session.saved


if __name__ == "__main__":
    main()
