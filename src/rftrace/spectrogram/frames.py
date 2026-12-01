"""Stage 2: IQ -> spectrogram frames (docs/contracts.md, seam 2 -> 3). Pure functions, no disk.

A frame is `frame_duration` long and a new one starts every `frame_duration - frame_overlap`
(10 ms and 8 ms by the contract). Its picture is `n_fft` rows by `length // hop_length` columns:

- Rows are frequency, row 0 on top. The rows span `freq_min = center_freq - sample_rate / 2` (the
  bottom edge) to `freq_max = center_freq + sample_rate / 2` (the top edge) in absolute Hz, so
  `row = (freq_max - f) / (freq_max - freq_min) * n_fft`.
- Columns are time: column j covers `[t0 + j * hop / fs, t0 + (j + 1) * hop / fs)` where `t0` is the
  frame start. Each STFT window is centred on its column; samples outside the recording are zero.
- Pixel value: dB of `|FFT(x * window)|^2 / sum(window)^2` (a tone of amplitude A gives
  20 log10 A), mapped linearly from `[vmin, vmax]` to `[0, 255]` and clipped. `vmin`/`vmax` are
  global: no frame is normalised on its own.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window

_EPS = 1e-20  # keeps log10 finite on silence


def frame_samples(
    sample_rate: float, frame_duration: float, frame_overlap: float
) -> tuple[int, int]:
    """(samples per frame, samples between frame starts)."""
    return round(frame_duration * sample_rate), round(
        (frame_duration - frame_overlap) * sample_rate
    )


def frame_count(n_samples: int, length: int, step: int) -> int:
    """Frames that lie whole inside the recording; 0 if it is shorter than one frame."""
    return (n_samples - length) // step + 1 if n_samples >= length else 0


def frame_db(
    iq: np.ndarray, start: int, length: int, n_fft: int, hop: int, window: str
) -> np.ndarray:
    """dB spectrogram of `iq[start : start + length]`, float32, shape (n_fft, length // hop)."""
    cols = length // hop
    first = start - (n_fft - hop) // 2  # centre each window on its column
    total = (cols - 1) * hop + n_fft
    seg = np.zeros(total, dtype=np.complex64)
    lo, hi = max(first, 0), min(first + total, len(iq))
    if hi > lo:
        seg[lo - first : hi - first] = np.asarray(iq[lo:hi])
    win = get_window(window, n_fft).astype(np.float32)
    rows = np.lib.stride_tricks.sliding_window_view(seg, n_fft)[::hop] * win  # (cols, n_fft)
    spec = np.fft.fftshift(np.fft.fft(rows, axis=1), axes=1)
    power = (spec.real**2 + spec.imag**2) / float(win.sum()) ** 2
    db = 10 * np.log10(power + _EPS)
    return db.T[::-1].astype(np.float32)  # rows: frequency, highest on top


def to_uint8(db: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map dB linearly from [vmin, vmax] to [0, 255]; values outside are clipped."""
    scaled = np.clip((db - vmin) / (vmax - vmin), 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8)
