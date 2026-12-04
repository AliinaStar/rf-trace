"""The steps the `lstm` backend reads: a track's detections in time order. Pure; no torch.

Each step is the frame CNN's feature of the detection's crop (computed in the CLI) next to
`step_geometry`, four numbers from the `Detection` itself. They are relative only, never the
absolute frequency, so the position of a recording's band does not name the model (the same rule
as stage 6): how far the centre moved since the previous detection, how wide and how long the
burst is, and how long after the previous one it started. Steps follow `track.detections`,
which the contract keeps sorted by `t_start`, so step i is the detection of vote `det_idx` i.

A track is read as consecutive `windows` of at most `max_len` steps; the LSTM's answer for the
track is the mean of its answers over the windows.
"""

import numpy as np

from rftrace.contracts import Track

N_GEOMETRY = 4
MS = 1e-3
TIME_SCALE = 10 * MS  # 10 ms (one frame) -> 1.0
MAX_TIME = 10.0  # durations and gaps are clipped at 100 ms


def step_geometry(track: Track, sample_rate: float) -> np.ndarray:
    """float32 (n, 4), one row per detection: Δ centre / fs, bandwidth / fs, duration, Δ start.

    Δ centre and Δ start are 0 for the first step. Times are in units of 10 ms, clipped at
    `MAX_TIME`; Δ centre is clipped to [-1, 1].
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    dets = track.detections
    centre = np.array([(d.f_low + d.f_high) / 2 for d in dets], dtype=np.float64)
    start = np.array([d.t_start for d in dets], dtype=np.float64)
    out = np.zeros((len(dets), N_GEOMETRY), dtype=np.float64)
    out[1:, 0] = np.diff(centre) / sample_rate
    out[:, 1] = [(d.f_high - d.f_low) / sample_rate for d in dets]
    out[:, 2] = [(d.t_end - d.t_start) / TIME_SCALE for d in dets]
    out[1:, 3] = np.diff(start) / TIME_SCALE
    out[:, 0] = np.clip(out[:, 0], -1.0, 1.0)
    out[:, 2:] = np.clip(out[:, 2:], 0.0, MAX_TIME)
    return out.astype(np.float32)


def windows(n: int, max_len: int) -> list[tuple[int, int]]:
    """`[start, end)` of consecutive windows covering `n` steps; the last may be shorter."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")
    if n < 0:
        raise ValueError(f"n must not be negative, got {n}")
    return [(s, min(s + max_len, n)) for s in range(0, n, max_len)]
