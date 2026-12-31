"""
Utility functions for calculating and visualizing arm and leg crossing.
"""

import os

import numpy as np

# Body keypoints the detector reads, by their label in the body_joints axis (COCO-WholeBody names).
SHOULDERS = ("left_shoulder", "right_shoulder")
HIPS = ("left_hip", "right_hip")
# Left/right keypoint pairs whose left-right order flips when a limb crosses the body.
ARM_PAIRS = (("left_wrist", "right_wrist"),)
LEG_PAIRS = (("left_knee", "right_knee"), ("left_ankle", "right_ankle"))
LIMBS = ("arms", "legs")
REQUIRED_POINTS = SHOULDERS + HIPS + tuple(name for pair in ARM_PAIRS + LEG_PAIRS for name in pair)


def resolve_body_indices(labels: list[str]) -> dict[str, int]:
    """
    Find the position of every keypoint the detector reads in a body_joints label axis.

    Returns:
        dict: keypoint name -> position into the label axis.

    Raises:
        ValueError: If any of the required keypoints is missing.
    """
    position = {name: i for i, name in enumerate(labels)}
    missing = [name for name in REQUIRED_POINTS if name not in position]
    if missing:
        raise ValueError(
            f"body_joints input is missing {missing}. Expected COCO-style body keypoint names, "
            "such as rtmpose_l_wholebody produces."
        )
    return {name: position[name] for name in REQUIRED_POINTS}


def calculate_side_distances(points: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    How close each wrist, knee and ankle has come to the opposite shoulder, one limb at a time.

    The body's left-right axis is the line from the right shoulder to the left shoulder. For each
    point the distance is measured along that axis to the shoulder on the other side of the body,
    as an absolute value, in shoulder widths:

        distance = |dot(point - opposite_shoulder, unit(left_shoulder - right_shoulder))| / shoulder_width

    A wrist resting on its own thigh is about 1 shoulder width from the opposite shoulder. A wrist
    folded under the opposite elbow is close to 0. The body's midline is at 0.5. Measuring along the
    shoulder axis keeps a tilted or leaning body measured across itself, and dividing by the
    shoulder width makes the distance independent of camera distance.

    Each point is judged on its own, so one wrist that is hidden, or guessed back on its own side,
    cannot undo a crossing the other wrist still shows.

    Args:
        points (dict): keypoint name -> (..., 2) coordinates, NaN where the point was not seen.

    Returns:
        tuple: (arm_distances, leg_distances). arm_distances is (..., 2) for the right and the left
        wrist; leg_distances is (..., 4) for the right knee, left knee, right ankle, left ankle.
        NaN where the point or the shoulders were not seen.
    """
    across = points["left_shoulder"] - points["right_shoulder"]
    width = np.linalg.norm(across, axis=-1)
    width = np.where(width == 0, np.nan, width)
    unit = across / width[..., np.newaxis]

    def distance(name, opposite_shoulder):
        offset = points[name] - points[opposite_shoulder]
        return np.abs(np.sum(offset * unit, axis=-1)) / width

    def sides(left_name, right_name):
        return [distance(right_name, "left_shoulder"), distance(left_name, "right_shoulder")]

    arm = np.stack([d for pair in ARM_PAIRS for d in sides(*pair)], axis=-1)
    leg = np.stack([d for pair in LEG_PAIRS for d in sides(*pair)], axis=-1)
    return arm, leg


def calculate_crossing_scores(
    points: dict[str, np.ndarray], min_width_ratio: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate how far the arms and the legs are crossed over the body.

    Takes the closest any single point has come to the opposite shoulder (see
    calculate_side_distances) and turns it into a score that rises with crossing:

        score = 0.5 - min(distances)

    so one arm across the body counts as arms crossed, and one knee or ankle across counts as
    legs crossed. A limb pair counts as crossed when its score is above `margin`, which is the same
    as its closest point being nearer than 0.5 - margin shoulder widths to the opposite shoulder.
    Uncrossed arms score about -0.5, arms folded under the elbows about +0.45.

    Args:
        points (dict): keypoint name -> (..., 2) coordinates, NaN where the point was not seen.
        min_width_ratio (float): Shoulder width divided by torso length (shoulder midpoint to
            hip midpoint) below which the frame gives NaN. A person turned sideways has almost
            no shoulder width, which would blow up the score. Frames without hips are not checked.

    Returns:
        tuple: (arm_score, leg_score), each of shape points[...].shape[:-1]; NaN only when none of
        that limb pair's points were seen.
    """
    arm_distances, leg_distances = calculate_side_distances(points)

    def closest(distances):
        seen = ~np.isnan(distances)
        return np.where(seen.any(axis=-1), np.min(np.where(seen, distances, np.inf), axis=-1), np.nan)

    arm_score = 0.5 - closest(arm_distances)
    leg_score = 0.5 - closest(leg_distances)

    if min_width_ratio > 0.0:
        width = np.linalg.norm(points["left_shoulder"] - points["right_shoulder"], axis=-1)
        shoulder_mid = (points["left_shoulder"] + points["right_shoulder"]) / 2
        hip_mid = (points["left_hip"] + points["right_hip"]) / 2
        torso = np.linalg.norm(shoulder_mid - hip_mid, axis=-1)
        sideways = width / torso < min_width_ratio  # False where the hips are missing (NaN)
        arm_score = np.where(sideways, np.nan, arm_score)
        leg_score = np.where(sideways, np.nan, leg_score)

    return arm_score, leg_score


def plot_body_crossing(viz_folder, crossing_score, crossing_state, subjects_descr, camera_names, margin) -> None:
    """Plot the per-frame arm and leg crossing scores with crossed intervals shaded, per camera."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_subj = len(subjects_descr)
    frames = np.arange(crossing_score.shape[2])
    for cam_idx, camera_name in enumerate(camera_names):
        fig, axes = plt.subplots(n_subj, 1, figsize=(12, 3.5 * n_subj), sharex=True, squeeze=False)
        for subject_idx, subject_name in enumerate(subjects_descr):
            ax = axes[subject_idx, 0]
            for limb_idx, (limb, color) in enumerate(zip(LIMBS, ("purple", "orange"))):
                ax.plot(frames, crossing_score[subject_idx, cam_idx, :, limb_idx], color=color, label=limb)
                crossed = crossing_state[subject_idx, cam_idx, :, limb_idx] == 1.0
                ax.fill_between(
                    frames, 0, 1, where=crossed, color=color, alpha=0.15, transform=ax.get_xaxis_transform()
                )
            ax.axhline(margin, color="red", linestyle="--", label=f"margin {margin}")
            ax.set_ylabel("Crossing score (0.5 - closest distance)")
            ax.set_title(f"Arm and leg crossing - {subject_name} ({camera_name}), shaded = crossed")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right")
        axes[-1, 0].set_xlabel("Frame")
        fig.tight_layout()
        fig.savefig(os.path.join(viz_folder, f"body_crossing_{camera_name}.png"))
        plt.close(fig)
