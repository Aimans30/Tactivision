"""Follow the one person the user clicked, and stop when it can no longer be trusted.

There is no appearance model: people in similar clothing cannot be told apart. So the
follower is deliberately cautious. It moves outwards from the clicked frame, forwards and
backwards, and gives up for good in that direction when

- another person of similar size overlaps the one being followed,
- two detections could both be them,
- their box changes size abruptly, or
- they are not detected for more than half a second.

A short miss with nobody else around is bridged and reported as a gap. These rules catch
many mistakes, not all: a followed stretch is still unverified.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tactivision.video_analysis.models import iou_matrix
from tactivision.video_analysis.validate import InvalidVideo

Track = dict[int, np.ndarray]  # frame index -> (x1, y1, x2, y2)

CLICK_WINDOW_SECONDS = 0.2
MAX_MISS_SECONDS = 0.5
MIN_IOU = 0.3
SIMILAR_HEIGHT = (0.6, 1.6)  # someone much smaller is far away and not a likely confusion
MAX_OVERLAP = 0.45  # of the smaller box
SIZE_CHANGE = (0.7, 1.4)  # against the recent median height

REASONS = {
    "overlap": "another person overlapped the selected player",
    "ambiguous": "two detected people could both have been the selected player",
    "size": "the player's outline changed size abruptly",
    "missing": "the selected player was not detected",
}


class InvalidSelection(InvalidVideo):
    """The click does not pick out exactly one person. The message is shown to the user."""


def _boxes(found: np.ndarray) -> np.ndarray:
    return np.asarray(found, float).reshape(-1, 5)[:, :4] if len(found) else np.empty((0, 4))


def _height(box: np.ndarray) -> float:
    return float(max(box[3] - box[1], 1e-6))


def crowded(box: np.ndarray, others: np.ndarray) -> bool:
    """Whether someone of similar size overlaps ``box`` enough to be confused with them."""
    for other in others:
        if not SIMILAR_HEIGHT[0] <= _height(other) / _height(box) <= SIMILAR_HEIGHT[1]:
            continue
        overlap = np.prod(np.clip(
            np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2]), 0, None
        ))
        smaller = min(np.prod(box[2:] - box[:2]), np.prod(other[2:] - other[:2]))
        if overlap > MAX_OVERLAP * smaller:
            return True
    return False


def anchor(
    detections: Sequence[np.ndarray], selection: dict, size: tuple[int, int], fps: float
) -> tuple[int, np.ndarray]:
    """The frame and box of the clicked person.

    ``selection`` is ``{"x": 0..1, "y": 0..1, "t": seconds}``. ``detections`` need only
    reach the end of the click window.
    """
    point = np.array([selection["x"] * size[0], selection["y"] * size[1]])
    clicked = round(selection["t"] * fps)
    window = round(CLICK_WINDOW_SECONDS * fps)
    nearby = range(max(0, clicked - window), min(len(detections), clicked + window + 1))
    for index in sorted(nearby, key=lambda i: (abs(i - clicked), i)):
        boxes = _boxes(detections[index])
        hits = [
            i for i, box in enumerate(boxes)
            if np.all(point >= box[:2]) and np.all(point <= box[2:])
        ]
        if not hits:
            continue
        if len(hits) > 1:
            raise InvalidSelection(
                "More than one person is at the clicked point. Upload again and click where "
                "the batter is not overlapped by anyone."
            )
        box = boxes[hits[0]]
        if crowded(box, np.delete(boxes, hits[0], axis=0)):
            raise InvalidSelection(
                "Another person overlaps the batter at that moment. Upload again and choose "
                "a frame where the batter stands clear."
            )
        return index, box
    raise InvalidSelection(
        "No person was detected where you clicked. Upload again and click on the batter's "
        "body in a clear frame."
    )


def _walk(
    detections: Sequence[np.ndarray], start: int, box: np.ndarray, step: int, fps: float
) -> tuple[Track, dict | None]:
    """Follow from ``start`` in one direction until the end of the video or a loss."""
    allowed_misses = round(MAX_MISS_SECONDS * fps)
    track: Track = {}
    last, heights, missed = box, [_height(box)], 0
    index = start + step
    while 0 <= index < len(detections):
        boxes = _boxes(detections[index])
        overlap = iou_matrix(last, boxes)[0] if len(boxes) else np.empty(0)
        candidates = list(np.flatnonzero(overlap >= MIN_IOU))
        if not candidates and missed:
            # After a miss the player may have moved on: also accept a box close by.
            centre = (last[:2] + last[2:]) / 2
            candidates = [
                i for i, other in enumerate(boxes)
                if np.linalg.norm((other[:2] + other[2:]) / 2 - centre) <= 0.6 * _height(last)
            ]
        reason = None
        if len(candidates) > 1:
            reason = "ambiguous"
        elif candidates:
            found = boxes[candidates[0]]
            ratio = _height(found) / float(np.median(heights[-5:]))
            if crowded(found, np.delete(boxes, candidates[0], axis=0)):
                reason = "overlap"
            elif not SIZE_CHANGE[0] <= ratio <= SIZE_CHANGE[1]:
                reason = "size"
            else:
                track[index] = last = found
                heights.append(_height(found))
                missed = 0
        else:
            missed += 1
            if missed > allowed_misses:
                reason = "missing"
        if reason:
            # For a miss, the loss began at the first frame without the player.
            at = index - step * (missed - 1) if reason == "missing" else index
            return track, {"frame": at, "reason": reason}
        index += step
    return track, None


def follow(
    detections: Sequence[np.ndarray], start: int, box: np.ndarray, fps: float
) -> tuple[Track, dict | None, dict | None]:
    """The followed boxes, the loss before the click (if any) and the loss after it."""
    after, lost_after = _walk(detections, start, box, 1, fps)
    before, lost_before = _walk(detections, start, box, -1, fps)
    track = dict(sorted({**before, start: box, **after}.items()))
    return track, lost_before, lost_after


def report(
    track: Track, lost_before: dict | None, lost_after: dict | None, total: int, fps: float
) -> dict:
    """What was and was not followed. Nothing here shows the identity is right."""
    first, last = min(track), max(track)
    present = np.zeros(total, bool)
    present[list(track)] = True
    gaps, run = [], 0
    for value in present[first : last + 1]:
        if not value:
            run += 1
        elif run:
            gaps.append(run)
            run = 0

    def described(loss: dict | None) -> dict | None:
        if loss is None:
            return None
        return {"time": round(loss["frame"] / fps, 2), "reason": REASONS[loss["reason"]]}

    return {
        "status": "lost" if lost_before or lost_after else "followed_whole_video",
        "lost_before": described(lost_before),
        "lost_after": described(lost_after),
        "followed_from": round(first / fps, 2),
        "followed_until": round((last + 1) / fps, 2),
        "frames_followed": len(track),
        "followed_fraction": round(len(track) / total, 4),
        "gaps": len(gaps),
        "longest_gap_seconds": round(max(gaps, default=0) / fps, 2),
    }
