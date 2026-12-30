"""YOLOX person detector and RTMPose keypoints through ONNX Runtime.

The pre- and post-processing follows rtmlib (Apache-2.0, https://github.com/Tau-J/rtmlib),
reimplemented here because rtmlib installs a second OpenCV package. The weights are
downloaded by ``scripts/video_setup.py``; see docs/VIDEO.md for their licence status.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from tactivision.video_analysis import config

_BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
WEIGHTS = {
    "detector": {
        "file": "yolox_tiny_8xb8-300e_humanart.onnx",
        "url": _BASE + "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        "sha256": "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
        "input": (416, 416),
    },
    "pose": {
        "file": "rtmpose-s_body7_256x192.onnx",
        "url": _BASE + "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "sha256": "9aeb635b83f86aea45cf45d85798f7eba1a162de8e0d721c44e54fe5eebaf47d",
        "input": (192, 256),  # width, height
    },
}

# COCO keypoint order, which RTMPose body models output.
KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
SKELETON = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
)
_MEAN = np.array((123.675, 116.28, 103.53), dtype=np.float32)
_STD = np.array((58.395, 57.12, 57.375), dtype=np.float32)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weight_path(kind: str) -> Path:
    return config.models_dir() / WEIGHTS[kind]["file"]


def missing_weights() -> list[str]:
    return [w["file"] for k, w in WEIGHTS.items() if not weight_path(k).is_file()]


def _session(kind: str):
    import onnxruntime

    path = weight_path(kind)
    if not path.is_file():
        raise RuntimeError("Model weights are missing. Run scripts/video_setup.py.")
    if sha256(path) != WEIGHTS[kind]["sha256"]:
        raise RuntimeError(f"{path.name} does not match its expected checksum.")
    options = onnxruntime.SessionOptions()
    # By default idle threads busy-wait for each other. When fewer cores are free than there
    # are threads, that made inference many times slower: see docs/VIDEO.md.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnxruntime.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )


def _run(session, image: np.ndarray) -> list[np.ndarray]:
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)[None]
    return session.run(None, {session.get_inputs()[0].name: tensor})


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    order, keep = np.argsort(scores)[::-1], []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        order = rest[iou_matrix(boxes[best : best + 1], boxes[rest])[0] <= threshold]
    return keep


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in ``a`` with every box in ``b`` (x1 y1 x2 y2)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    top = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(bottom - top, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return overlap / np.maximum(area_a[:, None] + area_b[None, :] - overlap, 1e-9)


class Detector:
    def __init__(self, score_threshold: float = 0.3, nms_threshold: float = 0.45) -> None:
        self.session = _session("detector")
        self.size = WEIGHTS["detector"]["input"]
        self.score_threshold, self.nms_threshold = score_threshold, nms_threshold

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """People in the frame as an array of (x1, y1, x2, y2, score)."""
        height, width = self.size
        ratio = min(height / frame.shape[0], width / frame.shape[1])
        padded = np.full((height, width, 3), 114, dtype=np.uint8)
        resized = cv2.resize(
            frame, (int(frame.shape[1] * ratio), int(frame.shape[0] * ratio)),
            interpolation=cv2.INTER_LINEAR,
        )
        padded[: resized.shape[0], : resized.shape[1]] = resized
        output = _run(self.session, padded)[0]

        if output.shape[-1] == 5:  # the export already includes NMS
            boxes, scores = output[0, :, :4] / ratio, output[0, :, 4]
            keep = scores > self.score_threshold
            return np.column_stack([boxes[keep], scores[keep]])

        grids, strides = [], []
        for stride in (8, 16, 32):
            xs, ys = np.meshgrid(np.arange(width // stride), np.arange(height // stride))
            grids.append(np.stack((xs, ys), 2).reshape(-1, 2))
            strides.append(np.full((grids[-1].shape[0], 1), stride))
        grid, stride = np.concatenate(grids), np.concatenate(strides)
        raw = output[0]
        centre = (raw[:, :2] + grid) * stride
        size = np.exp(raw[:, 2:4]) * stride
        boxes = np.hstack([centre - size / 2, centre + size / 2]) / ratio
        scores = raw[:, 4] * raw[:, 5]  # class 0 is "person"
        keep = scores > self.score_threshold
        boxes, scores = boxes[keep], scores[keep]
        chosen = _nms(boxes, scores, self.nms_threshold)
        return np.column_stack([boxes[chosen], scores[chosen]])


class PoseModel:
    def __init__(self) -> None:
        self.session = _session("pose")
        self.size = WEIGHTS["pose"]["input"]

    def __call__(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        """17 keypoints as (x, y, score) for the person in ``box``."""
        width, height = self.size
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        box_w, box_h = (x2 - x1) * 1.25, (y2 - y1) * 1.25
        aspect = width / height
        if box_w > box_h * aspect:
            box_h = box_w / aspect
        else:
            box_w = box_h * aspect
        scale = np.array([box_w, box_h])
        source = np.float32([centre, centre + [0, -box_w / 2], centre + [-box_w / 2, -box_w / 2]])
        target = np.float32([
            [width / 2, height / 2],
            [width / 2, height / 2 - width / 2],
            [width / 2 - width / 2, height / 2 - width / 2],
        ])
        crop = cv2.warpAffine(
            frame, cv2.getAffineTransform(source, target), (width, height),
            flags=cv2.INTER_LINEAR,
        )
        simcc_x, simcc_y = _run(self.session, (crop - _MEAN) / _STD)
        points = np.stack([simcc_x[0].argmax(1), simcc_y[0].argmax(1)], axis=1) / 2.0
        scores = (simcc_x[0].max(1) + simcc_y[0].max(1)) / 2
        points = points / np.array(self.size) * scale + centre - scale / 2
        return np.column_stack([points, scores])
