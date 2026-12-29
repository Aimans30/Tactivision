"""Turn one video into an annotated copy, batter poses, a timeline and a summary.

Two passes over the video: detect people and follow the one the user clicked, then estimate
their pose and draw it. A click that picks out nobody, or more than one person, fails the job
as soon as the clicked frame has been read. No pose is produced once the player is lost.

Times are frame number divided by the reported frame rate, which matches the annotated copy
(a variable-frame-rate source may drift from it).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from tactivision.video_analysis import config, models, timeline, tracking
from tactivision.video_analysis.validate import InvalidVideo

OUTPUT_WIDTH = 1280
USABLE_KEYPOINTS = 12  # of 17, above timeline.MIN_SCORE


def _frames(path: Path, fps: float) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    limit = int((config.MAX_SECONDS + 1) * fps)
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if index >= limit:
                raise InvalidVideo(f"The video is longer than {config.MAX_SECONDS} seconds.")
            yield frame
            index += 1
    finally:
        capture.release()


def _webm_writer(path: Path, size: tuple[int, int], fps: float):
    """A VP8 encoder that browsers can play. Frames are sent to ffmpeg as raw BGR.

    OpenCV's own VP8 writer was about 12 times slower with files 8 times larger.
    """
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, codec="libvpx", pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
        macro_block_size=2, quality=None, bitrate="3M",
        output_params=["-deadline", "realtime", "-cpu-used", "4"], ffmpeg_log_level="error",
    )
    writer.send(None)
    return writer


def _draw(frame: np.ndarray, box: np.ndarray, points: np.ndarray, scale: float):
    colour = (0, 215, 255)
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, "selected", (x1, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA)
    xy = (points[:, :2] * scale).round().astype(int)
    seen = points[:, 2] >= timeline.MIN_SCORE
    for a, b in models.SKELETON:
        if seen[a] and seen[b]:
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (255, 140, 0), 2, cv2.LINE_AA)
    for point, visible in zip(xy, seen):
        if visible:
            cv2.circle(frame, tuple(point), 3, (60, 60, 255), -1, cv2.LINE_AA)


def analyze(
    source: Path,
    out_dir: Path,
    *,
    detector: Callable[[np.ndarray], np.ndarray],
    pose: Callable[[np.ndarray, np.ndarray], np.ndarray],
    selection: dict | None = None,
    progress: Callable[[float, str], None] = lambda fraction, stage: None,
) -> dict:
    started = time.perf_counter()
    if not selection:
        raise InvalidVideo("No batter was selected. Upload again and click on the batter.")
    out_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    expected = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if not 1 <= fps <= config.MAX_FPS:
        raise InvalidVideo("The video has no usable frame rate.")
    expected = expected if expected > 0 else config.MAX_SECONDS * fps

    detections, size, detect_seconds = [], None, 0.0
    # The click is checked as soon as the frames around it have been seen.
    check_at = round((selection["t"] + tracking.CLICK_WINDOW_SECONDS) * fps)
    start = None
    for index, frame in enumerate(_frames(source, fps)):
        size = (frame.shape[1], frame.shape[0])
        clock = time.perf_counter()
        detections.append(detector(frame))
        detect_seconds += time.perf_counter() - clock
        if start is None and index >= check_at:
            start = tracking.anchor(detections, selection, size, fps)
        progress(min(0.6, 0.6 * (index + 1) / expected), "detecting people")
    total = len(detections)
    if not total:
        raise InvalidVideo("The video has no decodable frames.")
    if start is None:  # clicked near the end
        start = tracking.anchor(detections, selection, size, fps)

    progress(0.6, "following the selected player")
    anchor_frame, anchor_box = start
    track, lost_before, lost_after = tracking.follow(detections, anchor_frame, anchor_box, fps)
    status = tracking.report(track, lost_before, lost_after, total, fps)

    scale = min(1.0, OUTPUT_WIDTH / size[0])
    out_size = (int(size[0] * scale) // 2 * 2, int(size[1] * scale) // 2 * 2)
    video_path = out_dir / "annotated.webm"
    writer = _webm_writer(video_path, out_size, fps)

    poses: dict[int, np.ndarray] = {}
    pose_seconds = 0.0
    try:
        with (out_dir / "poses.jsonl").open("w", encoding="utf-8") as lines:
            for index, frame in enumerate(_frames(source, fps)):
                box = track.get(index)
                points = None
                if box is not None:
                    clock = time.perf_counter()
                    points = poses[index] = pose(frame, box)
                    pose_seconds += time.perf_counter() - clock
                    lines.write(json.dumps({
                        "frame": index, "time": round(index / fps, 3),
                        "box": [round(float(v), 1) for v in box],
                        "keypoints": [[round(float(v), 3) for v in p] for p in points],
                    }) + "\n")
                small = cv2.resize(frame, out_size) if scale < 1 else frame[: out_size[1],
                                                                            : out_size[0]]
                if points is not None:
                    _draw(small, box, points, scale)
                writer.send(np.ascontiguousarray(small))
                progress(min(0.99, 0.6 + 0.39 * (index + 1) / total), "estimating pose")
    finally:
        writer.close()

    usable = sum(
        int((p[:, 2] >= timeline.MIN_SCORE).sum() >= USABLE_KEYPOINTS) for p in poses.values()
    )
    events = timeline.build(
        set(track), poses, total, fps,
        lost_until=lost_before["frame"] + 1 if lost_before else 0,
        lost_from=lost_after["frame"] if lost_after else total,
    )
    summary = {
        "video": {"fps": round(fps, 3), "width": size[0], "height": size[1], "frames": total,
                  "duration_seconds": round(total / fps, 2)},
        "selection": {
            **selection,
            "frame": anchor_frame,
            "box": [round(float(v), 1) for v in anchor_box],
        },
        "tracking": status,
        "pose": {
            "frames_estimated": len(poses),
            "frames_usable": usable,
            "usable_fraction_of_followed": round(usable / len(poses), 4) if poses else 0.0,
            "usable_means": f"at least {USABLE_KEYPOINTS} of 17 keypoints scored "
                            f"{timeline.MIN_SCORE} or more",
        },
        "seconds": {
            "detection": round(detect_seconds, 2),
            "pose": round(pose_seconds, 2),
            "total": round(time.perf_counter() - started, 2),
        },
        "models": {kind: spec["file"] for kind, spec in models.WEIGHTS.items()},
        "caveat": "Identity is not verified: players in similar clothing cannot be told apart. "
                  "Tracking and pose have not been evaluated against labelled video.",
    }
    (out_dir / "timeline.json").write_text(json.dumps(events) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary
