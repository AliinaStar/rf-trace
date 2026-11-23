"""Stage 1: draw `labels.boxes` for an RFUAV recording by a threshold.

RFUAV ships no boxes for its raw recordings, so stage 1 draws them (docs/contracts.md, "Boxes for
RFUAV"): cells of `nfft * pool_rows` samples that stand `margin_db` above the per-bin noise floor,
joined into connected areas, specks dropped, `edge_mhz` at each band edge skipped. The rule and its
settings come from notebooks/00_preconditions/05_as_threshold_boxes.py, with one change: boxes are
drawn over the whole recording, not per 10 ms frame, so a burst crossing a frame edge stays one
box. Stage 3 (`oracle`) cuts them to frames.

Pure functions: IQ in, boxes out, no disk access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from rftrace.contracts import Box

if TYPE_CHECKING:
    from rftrace.config import ThresholdSettings

# The noise floor is taken from every 4th row: nearly the same value, a quarter of the memory.
_FLOOR_STRIDE = 4


def pooled_power(iq: np.ndarray, nfft: int, pool: int) -> np.ndarray:
    """Hann |FFT|^2 rows of `nfft` samples, `pool` rows averaged; shape (cells, bins).

    Bins run from -fs/2 to +fs/2 (fftshift). Works on a memory-mapped `iq` in chunks.
    """
    n = len(iq) // nfft
    n -= n % pool
    win = np.hanning(nfft).astype(np.float32)
    out = np.empty((n // pool, nfft), dtype=np.float32)
    step = 4096 - 4096 % pool
    for s in range(0, n, step):
        e = min(s + step, n)
        seg = np.asarray(iq[s * nfft : e * nfft]).reshape(-1, nfft) * win
        p = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2
        out[s // pool : e // pool] = p.reshape(-1, pool, nfft).mean(axis=1)
    return out


def threshold_boxes(
    iq: np.ndarray,
    sample_rate: float,
    center_freq: float,
    settings: ThresholdSettings,
    *,
    model: str,
    source_record: str,
) -> list[Box]:
    """Boxes of one recording, in seconds from its start and absolute Hz, sorted by time.

    Known faults (docs/contracts.md): two adjacent bursts can merge into one box, and a weak
    burst can be covered only in part.
    """
    s = settings
    power = pooled_power(iq, s.nfft, s.pool_rows)
    if len(power) == 0:
        return []
    cell_s = s.nfft * s.pool_rows / sample_rate
    bin_hz = sample_rate / s.nfft
    f_bottom = center_freq - sample_rate / 2
    duration = len(iq) / sample_rate

    db = 10 * np.log10(power + 1e-20)
    floor_db = np.percentile(db[::_FLOOR_STRIDE], s.noise_percentile, axis=0)
    mask = db > floor_db + s.margin_db
    edge = int(np.ceil(s.edge_mhz * 1e6 / bin_hz))
    mask[:, :edge] = False
    mask[:, s.nfft - edge :] = False

    # Pad by repeating the edges first: plain closing erodes away the first and last rows, so a
    # burst at the start or end of the recording would lose its edge cells.
    c = s.closing
    padded = np.pad(mask, c, mode="edge")
    mask = ndimage.binary_closing(padded, structure=np.ones((c, c)))[c:-c, c:-c]

    labels, n = ndimage.label(mask)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if areas[i] < s.min_area_cells:
            continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append(
            Box(
                t_start=r0 * cell_s,
                t_end=min(r1 * cell_s, duration),
                f_low=f_bottom + c0 * bin_hz,
                f_high=min(f_bottom + c1 * bin_hz, center_freq + sample_rate / 2),
                model=model,
                source_record=source_record,
                gt_track_id=0,
            )
        )
    return sorted(boxes, key=lambda b: (b.t_start, b.f_low))
