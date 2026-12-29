"""A basic movement timeline from the batter's keypoints.

These are descriptions of movement, not shot recognition, and the thresholds are
hand-chosen and have not been validated against labelled video.
"""

from __future__ import annotations

import numpy as np

MIN_SCORE = 0.3
FAST_HANDS = 4.0  # torso lengths per second, relative to the hips
STILL = 0.6
LABELS = {
    "lost": "Tracking lost: not followed",
    "gap": "Gap: player not detected",
    "no_pose": "Visible, pose unclear",
    "still": "Still",
    "moving": "Moving",
    "fast_hands": "Fast hand movement",
}
_SHOULDERS, _WRISTS, _HIPS = (5, 6), (9, 10), (11, 12)


def hand_speeds(poses: dict[int, np.ndarray], total: int, fps: float) -> np.ndarray:
    """Per frame: fastest wrist speed relative to the hips, in torso lengths per second.

    NaN where either this or the previous frame lacks confident shoulders, hips and wrists.
    Measuring relative to the hips removes most running and camera movement.
    """
    hands = np.full((total, 2, 2), np.nan)
    torso = np.full(total, np.nan)
    for index, points in poses.items():
        if index >= total or (points[list(_SHOULDERS + _HIPS), 2] < MIN_SCORE).any():
            continue
        hips = points[list(_HIPS), :2].mean(axis=0)
        torso[index] = np.linalg.norm(points[list(_SHOULDERS), :2].mean(axis=0) - hips)
        for hand, wrist in enumerate(_WRISTS):
            if points[wrist, 2] >= MIN_SCORE:
                hands[index, hand] = points[wrist, :2] - hips
    speeds = np.full(total, np.nan)
    for index in range(1, total):
        step = np.linalg.norm(hands[index] - hands[index - 1], axis=1)
        if np.isfinite(step).any():
            scale = np.nanmedian(torso[max(0, index - int(fps)) : index + 1])
            if scale > 1:
                speeds[index] = np.nanmax(step) / scale * fps
    return speeds


def build(
    present: set[int], poses: dict[int, np.ndarray], total: int, fps: float,
    *, lost_until: int = 0, lost_from: int | None = None,
) -> list[dict]:
    """Consecutive segments covering the whole video.

    Frames before ``lost_until`` and from ``lost_from`` on are those given up on.
    """
    lost_from = total if lost_from is None else lost_from
    speeds = hand_speeds(poses, total, fps)
    half = max(1, round(0.1 * fps))
    states = []
    for index in range(total):
        if index not in present:
            lost = index < lost_until or index >= lost_from
            states.append("lost" if lost else "gap")
            continue
        window = speeds[max(0, index - half) : index + half + 1]
        if not np.isfinite(window).any():
            states.append("no_pose")
            continue
        speed = float(np.nanmedian(window))
        states.append("fast_hands" if speed >= FAST_HANDS else "still" if speed < STILL
                      else "moving")

    runs: list[list] = []  # [state, first frame, last frame + 1]
    for index, state in enumerate(states):
        if runs and runs[-1][0] == state:
            runs[-1][2] = index + 1
        else:
            runs.append([state, index, index + 1])
    # Absorb movement flickers shorter than 0.2 s into the segment before them. Gaps and
    # losses are never hidden or extended.
    shortest = max(2, round(0.2 * fps))
    merged: list[list] = []
    for run in runs:
        flicker = run[2] - run[1] < shortest and run[0] not in ("fast_hands", "gap", "lost")
        if merged and flicker and merged[-1][0] not in ("gap", "lost"):
            merged[-1][2] = run[2]
        elif merged and merged[-1][0] == run[0]:
            merged[-1][2] = run[2]
        else:
            merged.append(run)
    return [
        {"type": s, "label": LABELS[s], "start": round(a / fps, 2), "end": round(b / fps, 2)}
        for s, a, b in merged
    ]
