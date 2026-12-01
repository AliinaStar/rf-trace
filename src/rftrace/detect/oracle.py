"""Stage 3, backend `oracle`: the labelled boxes as detections (docs/contracts.md, seam 3 -> 4).

Pure: raw meta and frames meta in, detections out. Stage 1 draws the boxes over the whole
recording; here each box is cut to the frames it appears in, as a detector would see it:

- Frame k starts at `t0 = k * (frame_duration - frame_overlap)` and shows
  `[t0, t0 + width * hop / fs]` (`width` columns). A box that crosses a frame edge is two
  detections, each with only the part visible in its frame; the tracker joins them again. A box
  inside the 2 ms overlap is in two frames.
- A piece narrower than one pixel column is not a box on the picture and is dropped.
- Pixels follow the seam 2 -> 3 axes: row 0 is the top (`freq_max`), column 0 starts at `t0`;
  `x, y` is the top-left corner. `confidence` is 1.0 and `class_id` 0 (docs/contracts.md).
"""

from __future__ import annotations

import math

from rftrace.contracts import Detection, FramesMeta, RawMeta
from rftrace.spectrogram.frames import frame_samples

MIN_PIXELS = 1.0  # a piece of a box narrower than this many columns is dropped


def oracle_detections(raw: RawMeta, frames: FramesMeta) -> list[Detection]:
    """One detection per box and frame it is visible in, sorted by frame, time and frequency."""
    fs = raw.sample_rate
    length, step = frame_samples(fs, frames.frame_duration, frames.frame_overlap)
    width, height = length // frames.hop_length, frames.n_fft  # pixels of one frame
    col_s = frames.hop_length / fs
    span = width * col_s  # seconds shown by one frame
    step_s = step / fs
    band = frames.freq_max - frames.freq_min

    out: list[Detection] = []
    for box in raw.labels.boxes:
        f_low, f_high = max(box.f_low, frames.freq_min), min(box.f_high, frames.freq_max)
        if f_high <= f_low:
            continue
        first = max(0, math.floor((box.t_start - span) / step_s))
        last = min(frames.n_frames - 1, math.floor(box.t_end / step_s))
        for k in range(first, last + 1):
            t0 = k * step_s
            t_start, t_end = max(box.t_start, t0), min(box.t_end, t0 + span)
            if (t_end - t_start) / col_s < MIN_PIXELS:
                continue
            out.append(
                Detection(
                    record_id=raw.record_id,
                    frame_idx=k,
                    t_start=t_start,
                    t_end=t_end,
                    f_low=f_low,
                    f_high=f_high,
                    x=(t_start - t0) / col_s,
                    y=(frames.freq_max - f_high) / band * height,
                    w=(t_end - t_start) / col_s,
                    h=(f_high - f_low) / band * height,
                    confidence=1.0,
                    class_id=0,
                )
            )
    out.sort(key=lambda d: (d.frame_idx, d.t_start, d.f_low))
    return out
