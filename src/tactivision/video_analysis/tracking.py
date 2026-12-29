"""Link person boxes across frames and choose which track is the batter.

A plain overlap tracker: it has no appearance model, so identities can swap when people
cross. Choosing the batter is either the person the user clicked or a labelled guess.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from tactivision.video_analysis.models import iou_matrix

Track = dict[int, np.ndarray]  # frame index -> (x1, y1, x2, y2)


def link(detections: list[np.ndarray], fps: float, *, min_iou: float = 0.3) -> list[Track]:
    """Tracks from per-frame detections. A track ends after half a second unmatched."""
    max_gap = max(1, round(0.5 * fps))
    finished: list[Track] = []
    active: list[Track] = []
    for index, found in enumerate(detections):
        boxes = np.asarray(found, float).reshape(-1, 5)[:, :4] if len(found) else np.empty((0, 4))
        still = []
        for track in active:
            (still if index - next(reversed(track)) <= max_gap else finished).append(track)
        active = still
        unmatched = set(range(len(boxes)))
        if active and len(boxes):
            last = np.array([track[next(reversed(track))] for track in active])
            overlap = iou_matrix(last, boxes)
            for row, column in zip(*linear_sum_assignment(-overlap)):
                if overlap[row, column] >= min_iou:
                    active[row][index] = boxes[column]
                    unmatched.discard(int(column))
        active.extend({index: boxes[i]} for i in sorted(unmatched))
    return finished + active


def _centre(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2


def _clicked(tracks: list[Track], point: np.ndarray, frame: int, window: int) -> int | None:
    """The track whose box holds ``point`` nearest to ``frame``; smallest box on a tie."""
    best = None
    for number, track in enumerate(tracks):
        for index, box in track.items():
            gap = abs(index - frame)
            if gap > window:
                continue
            pad = 0.05 * (box[2:] - box[:2])
            if np.all(point >= box[:2] - pad) and np.all(point <= box[2:] + pad):
                key = (gap, float(np.prod(box[2:] - box[:2])), number)
                best = key if best is None else min(best, key)
    return None if best is None else best[2]


def _guess(tracks: list[Track], total: int, size: tuple[int, int]) -> int:
    """Favour someone who is on screen a lot, large, and near the middle."""
    width, height = size

    def score(track: Track) -> float:
        boxes = np.array(list(track.values()))
        tall = np.median(boxes[:, 3] - boxes[:, 1]) / height
        centre = np.median((boxes[:, :2] + boxes[:, 2:]) / 2, axis=0)
        off = np.linalg.norm(centre / (width, height) - 0.5)
        return len(track) / total * tall * max(0.0, 1.0 - off)

    return max(range(len(tracks)), key=lambda i: score(tracks[i]))


def _stitch(tracks: list[Track], chosen: int, fps: float) -> tuple[Track, int]:
    """Join short fragments that continue the chosen track where it stopped or started."""
    merged = dict(tracks[chosen])
    used, joins = {chosen}, 0
    while True:
        first, last = min(merged), max(merged)
        candidates = []
        for number, track in enumerate(tracks):
            if number in used:
                continue
            if min(track) > last:
                gap, mine, theirs = min(track) - last, merged[last], track[min(track)]
            elif max(track) < first:
                gap, mine, theirs = first - max(track), merged[first], track[max(track)]
            else:
                continue
            height = mine[3] - mine[1]
            distance = np.linalg.norm(_centre(mine) - _centre(theirs))
            similar = 0.7 <= (theirs[3] - theirs[1]) / max(height, 1e-6) <= 1.4
            if gap <= fps and distance <= 0.6 * height and similar:
                candidates.append((gap, distance, number))
        if not candidates:
            return dict(sorted(merged.items())), joins
        number = min(candidates)[2]
        merged.update(tracks[number])
        used.add(number)
        joins += 1


def select_batter(
    tracks: list[Track], *, total: int, size: tuple[int, int], fps: float,
    selection: dict | None = None,
) -> tuple[Track, dict]:
    """The batter's boxes and how they were chosen.

    ``selection`` is ``{"x": 0..1, "y": 0..1, "t": seconds}`` from the user's click.
    """
    if not tracks:
        return {}, {"method": "none", "note": "No person was detected.", "stitched": 0}
    chosen, method, note = None, "guess", (
        "Automatic guess, often a fielder or umpire when several people are in view. "
        "Check it, and upload again with a click on the batter if it is wrong."
    )
    if selection:
        point = np.array([selection["x"] * size[0], selection["y"] * size[1]])
        chosen = _clicked(tracks, point, round(selection["t"] * fps), round(0.5 * fps))
        if chosen is not None:
            method, note = "click", "The person you clicked."
        else:
            note = ("No detected person was at the clicked point, so this is an automatic "
                    "guess: check that it is the batter.")
    if chosen is None:
        chosen = _guess(tracks, total, size)
    track, stitched = _stitch(tracks, chosen, fps)
    return track, {"method": method, "note": note, "stitched": stitched}


def continuity(track: Track, total: int, fps: float) -> dict:
    """Coverage and gaps of the chosen track. Says nothing about identity being right."""
    present = np.zeros(total, bool)
    present[[i for i in track if i < total]] = True
    gaps, run = [], 0
    if present.any():
        first, last = np.flatnonzero(present)[[0, -1]]
        for value in present[first : last + 1]:
            if not value:
                run += 1
            elif run:
                gaps.append(run)
                run = 0
    return {
        "frames_with_batter": int(present.sum()),
        "tracked_fraction": round(float(present.mean()), 4) if total else 0.0,
        "gaps": len(gaps),
        "longest_gap_seconds": round(max(gaps, default=0) / fps, 2),
    }
