"""
Score recorded takes (see record.py) with the live arms-crossed detector, to see how it does.

    python -m nicetoolbox.live.score_takes --dir recordings
    python -m nicetoolbox.live.score_takes --dir recordings --plot

Every take is played through LiveBodyCrossing frame by frame, exactly as the live loop would see
it, with the same settings as `python -m nicetoolbox.live`. For each take it reports:

    seen       share of frames where shoulders and a wrist were found (low = redo the take)
    crossed    share of seen frames whose score was above the margin
    cue        whether a cue fired, and after how many seconds
    score      the crossing score's 10th percentile, median and 90th percentile

then, per label, how many takes cued: for arms_crossed takes that is the catch rate, for every
other label (none, lookalike, ...) it is false alarms. Takes labelled "session" are skipped: they
need start and end times from ELAN first. The table is also written to score_report.csv in --dir,
and --plot draws every take's score over time to score_plot.png.
"""

import argparse
import csv
import glob
import os

import numpy as np

from .backends import MEDIAPIPE_POSE_INDEX, Observation, PersonBody
from .body_crossing import LiveBodyCrossing
from .record import load_take

SKIP_LABELS = ("session",)
REPORT_COLUMNS = ["file", "label", "frames", "seconds", "seen", "crossed", "cue", "cue_after_s", "p10", "median", "p90"]


def pose_observation(pose_row: np.ndarray) -> Observation:
    """One recorded frame's (33, 4) pose as the live loop's Observation; no body if it was not seen."""
    if np.isnan(pose_row[:, 0]).all():
        return Observation(bodies=[])
    coords = {name: pose_row[i, :2].astype(float) for name, i in MEDIAPIPE_POSE_INDEX.items()}
    confidence = {name: float(pose_row[i, 3]) for name, i in MEDIAPIPE_POSE_INDEX.items()}
    return Observation(bodies=[PersonBody(coords, confidence)])


def score_take(take: dict, detector: LiveBodyCrossing) -> dict:
    """Run the detector over one take. Returns per-frame scores and the take's summary numbers."""
    timestamps, pose = take["timestamps"], take["pose"]
    scores = np.full(len(timestamps), np.nan)
    cue_starts, active = [], np.zeros(len(timestamps), bool)
    for i, t in enumerate(timestamps):
        result, events = detector.update(pose_observation(pose[i]), float(t), i)
        if result["crossing_score"].size:
            scores[i] = result["crossing_score"][0, 0]
            active[i] = result["crossing_state"][0, 0] == 1.0
        cue_starts += [float(e.timestamp) for e in events if e.state == "start"]

    seen = ~np.isnan(scores)
    valid = scores[seen]
    p10, median, p90 = np.percentile(valid, [10, 50, 90]) if valid.size else (np.nan,) * 3
    return {
        "scores": scores,
        "active": active,
        "seen": float(seen.mean()) if len(seen) else 0.0,
        "crossed": float(np.mean(valid > detector.margin)) if valid.size else np.nan,
        "cue": bool(cue_starts),
        "cue_after_s": cue_starts[0] if cue_starts else np.nan,
        "p10": p10,
        "median": median,
        "p90": p90,
    }


def find_takes(folder: str) -> list[str]:
    return sorted(glob.glob(os.path.join(folder, "**", "*.npz"), recursive=True))


def is_positive(label: str, positive: str) -> bool:
    return label == positive or label.startswith(positive + "_")


def summarise(rows: list[dict], positive: str, margin: float) -> list[str]:
    """Plain-language lines per label, plus whether any margin would separate the two groups."""
    lines = []
    for label in sorted({r["label"] for r in rows}):
        group = [r for r in rows if r["label"] == label]
        cued = sum(r["cue"] for r in group)
        if is_positive(label, positive):
            delays = [r["cue_after_s"] for r in group if r["cue"]]
            delay = f", median {np.median(delays):.1f} s to the cue" if delays else ""
            lines.append(f"{label}: caught {cued} of {len(group)} takes{delay}")
        else:
            lines.append(f"{label}: false cue in {cued} of {len(group)} takes")

    pos = [r["median"] for r in rows if is_positive(r["label"], positive) and not np.isnan(r["median"])]
    neg = [r["p90"] for r in rows if not is_positive(r["label"], positive) and not np.isnan(r["p90"])]
    if pos and neg:
        low, high = min(pos), max(neg)
        if low > high:
            lines.append(
                f"Scores separate cleanly: lowest crossed-take median {low:+.2f}, highest other-take p90 "
                f"{high:+.2f}. Any margin between them works (now {margin:+.2f})."
            )
        else:
            lines.append(
                f"Scores overlap: lowest crossed-take median {low:+.2f} is below the highest other-take p90 "
                f"{high:+.2f}. Look at those takes in the table (and the plot) first."
            )
    low_seen = [r for r in rows if r["seen"] < 0.8]
    if low_seen:
        lines.append(f"{len(low_seen)} take(s) had shoulders and a wrist in under 80% of frames: check the framing.")
    return lines


def plot(results: list[tuple[dict, dict]], positive: str, margin: float, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for row, scored in results:
        color = "tab:red" if is_positive(row["label"], positive) else "tab:blue"
        ax.plot(scored["t"], scored["scores"], color=color, alpha=0.6, linewidth=1)
    ax.axhline(margin, color="black", linestyle="--", linewidth=1, label=f"margin {margin:+.2f}")
    ax.plot([], [], color="tab:red", label=positive)
    ax.plot([], [], color="tab:blue", label="other labels")
    ax.set_xlabel("seconds into the take")
    ax.set_ylabel("crossing score (above margin = crossed)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score recorded takes with the live arms-crossed detector.")
    parser.add_argument("--dir", default="recordings", help="Folder the recorder saved takes in.")
    parser.add_argument("--positive", default="arms_crossed", help="Label of takes that should cue.")
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--min-duration", type=float, default=2.0)
    parser.add_argument("--max-gap", type=float, default=0.5)
    parser.add_argument("--end-hold", type=float, default=0.5)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--plot", action="store_true", help="Also save score_plot.png in --dir.")
    return parser.parse_args(argv)


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    rows, results = [], []
    for path in find_takes(args.dir):
        take = load_take(path)
        label = take["meta"]["label"]
        if label in SKIP_LABELS or "pose" not in take:
            continue
        detector = LiveBodyCrossing(
            margin=args.margin,
            min_confidence=args.min_confidence,
            min_duration=args.min_duration,
            max_gap_duration=args.max_gap,
            end_duration=args.end_hold,
        )
        scored = score_take(take, detector)
        scored["t"] = take["timestamps"]
        row = {
            "file": os.path.relpath(path, args.dir).replace(os.sep, "/"),
            "label": label,
            "frames": take["meta"]["frames"],
            "seconds": take["meta"]["seconds"],
            **{k: scored[k] for k in ("seen", "crossed", "cue", "cue_after_s", "p10", "median", "p90")},
        }
        rows.append(row)
        results.append((row, scored))

    if not rows:
        print(f"No takes with pose keypoints found in {args.dir}")
        return rows

    def fmt(value):
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.2f}"
        return str(value)

    widths = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in REPORT_COLUMNS}
    print("  ".join(c.ljust(widths[c]) for c in REPORT_COLUMNS))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(widths[c]) for c in REPORT_COLUMNS))
    print()
    for line in summarise(rows, args.positive, args.margin):
        print(line)

    report = os.path.join(args.dir, "score_report.csv")
    with open(report, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REPORT_COLUMNS)
        writer.writerows([[fmt(r[c]) for c in REPORT_COLUMNS] for r in rows])
    print(f"\nTable saved to {report}")
    if args.plot:
        path = os.path.join(args.dir, "score_plot.png")
        plot(results, args.positive, args.margin, path)
        print(f"Plot saved to {path}")
    return rows


if __name__ == "__main__":
    main()
