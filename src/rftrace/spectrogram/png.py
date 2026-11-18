"""A minimal PNG writer for the frames: 8-bit grayscale, no dependencies (zlib is in the stdlib)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def write_png(path: Path, image: np.ndarray) -> None:
    """Write a uint8 (H, W) array as a grayscale PNG."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"PNG image must be 2-D uint8, got {image.dtype} {image.shape}")
    height, width = image.shape
    scanlines = np.zeros((height, width + 1), dtype=np.uint8)  # each row starts with filter 0
    scanlines[:, 1:] = image
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(scanlines.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )
    Path(path).write_bytes(data)
