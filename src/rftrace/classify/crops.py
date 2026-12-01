"""Cut one detection's box out of its frame and bring it to the CNN's input size.

Pure: takes the frame as an array (`frames/<record_id>/<frame_idx:06d>.png`, uint8 H×W, read by
the CLI) and a `Detection`, returns a uint8 `size`×`size` crop. No torch here, so the CI (no
torch installed) can test it.
"""

import math

import numpy as np
from PIL import Image

from rftrace.contracts import Detection


def box_pixels(det: Detection, height: int, width: int) -> tuple[int, int, int, int]:
    """Integer `(top, bottom, left, right)` rows/columns of the box, clipped to the frame.

    `x, y` is the top-left corner (docs/contracts.md seam 3 -> 4); fractional edges are widened
    outwards, so a sub-pixel box still covers the pixels it touches. A box that ends up outside
    the frame is an error: the detection does not belong to this frame.
    """
    left = max(0, math.floor(det.x))
    top = max(0, math.floor(det.y))
    right = min(width, math.ceil(det.x + det.w))
    bottom = min(height, math.ceil(det.y + det.h))
    if right <= left or bottom <= top:
        raise ValueError(
            f"{det.record_id} frame {det.frame_idx}: box x={det.x} y={det.y} w={det.w} h={det.h}"
            f" lies outside the {width}x{height} frame"
        )
    return top, bottom, left, right


def cut_crop(frame: np.ndarray, det: Detection, size: int) -> np.ndarray:
    """The box `x, y, w, h` of `frame` resized (bilinear) to `size`×`size`, uint8."""
    if frame.ndim != 2 or frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8 H×W, got {frame.dtype} {frame.shape}")
    if size <= 0:
        raise ValueError(f"crop size must be positive, got {size}")
    top, bottom, left, right = box_pixels(det, *frame.shape)
    piece = Image.fromarray(np.ascontiguousarray(frame[top:bottom, left:right]))
    return np.asarray(piece.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
