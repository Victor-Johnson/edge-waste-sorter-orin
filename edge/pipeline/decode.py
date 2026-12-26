"""Reference pre/post-processing for the raw 1x32x8400 detector output.

web/src/detector/decode.ts mirrors this file so that the risk study and the
in-browser demo apply the same steps.
"""

from __future__ import annotations

import numpy as np

SIZE = 640
PAD_VALUE = 114


def letterbox(image: np.ndarray, size: int = SIZE):
    """Resize an HxWx3 RGB image into a padded square; return NCHW and geometry."""
    import cv2

    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(
        image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255
    return tensor, scale, left, top


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def decode(output: np.ndarray, scale: float, left: int, top: int,
           width: int, height: int, *, floor: float, nms_iou: float):
    """Return xyxy boxes in image pixels and the full class-score rows kept by NMS."""
    rows = output.reshape(output.shape[-2], output.shape[-1]).T
    scores = rows[:, 4:]
    best = scores.max(1)
    keep = np.flatnonzero(best >= floor)
    keep = keep[np.argsort(-best[keep], kind="stable")]
    centre, half = rows[keep, :2], rows[keep, 2:4] / 2
    boxes = np.concatenate([centre - half, centre + half], 1).astype(np.float64)
    boxes = (boxes - [left, top, left, top]) / scale
    boxes = np.clip(boxes, 0, [width, height, width, height])
    chosen: list[int] = []
    for index in range(len(boxes)):
        if not chosen or iou_matrix(boxes[index:index + 1], boxes[chosen]).max() <= nms_iou:
            chosen.append(index)
    return boxes[chosen], scores[keep][chosen].astype(np.float64)
