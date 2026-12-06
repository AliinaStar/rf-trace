"""The steps the `lstm` backend reads: a track's detections in time order. Pure; no torch.

Each step is the frame CNN's feature of the detection's crop (computed in the CLI) next to
`step_geometry`, four numbers from the `Detection` itself. They are relative only, never the
absolute frequency, so the position of a recording's band does not name the model (the same rule
as stage 6): how far the centre moved since the previous detection, how wide and how long the
burst is, and how long after the previous one it started. Steps follow `track.detections`,
which the contract keeps sorted by `t_start`, so step i is the detection of vote `det_idx` i.

A track is read as consecutive `windows` of at most `max_len` steps; the LSTM's answer for the
track is the mean of its answers over the windows, weighted by their lengths.
"""

from collections.abc import Sequence

import numpy as np

from rftrace.contracts import Track

N_GEOMETRY = 4
BANDWIDTH_COLUMN = 1
MS = 1e-3
TIME_SCALE = 10 * MS  # 10 ms (one frame) -> 1.0
MAX_TIME = 10.0  # durations and gaps are clipped at 100 ms


def n_geometry(use_bandwidth: bool = True) -> int:
    """Geometry values per step: 4, or 3 without the bandwidth."""
    return N_GEOMETRY if use_bandwidth else N_GEOMETRY - 1


def step_geometry(track: Track, sample_rate: float, use_bandwidth: bool = True) -> np.ndarray:
    """float32 (n, 4), one row per detection: Δ centre / fs, bandwidth / fs, duration, Δ start.

    Δ centre and Δ start are 0 for the first step. Times are in units of 10 ms, clipped at
    `MAX_TIME`; Δ centre is clipped to [-1, 1]. `use_bandwidth=False` drops the bandwidth
    column, (n, 3): in the RFUAV subset each DJI model is tested at a video bandwidth (VTSBW)
    that its train and val records never have, so a model that reads the bandwidth learns a
    shortcut that is wrong on test.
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
    if not use_bandwidth:
        out = np.delete(out, BANDWIDTH_COLUMN, axis=1)
    return out.astype(np.float32)


def split_val_tracks(starts: Sequence[float], share: float) -> tuple[list[int], list[int]]:
    """One val record's tracks (by their start times) -> (fit, select) indices, each in input
    order: the latest-starting `round(n * share)` tracks select the LSTM's epoch, the rest fit
    it. A record of two or more tracks gives each side at least one; a lone track fits.

    By track, not by record: 7 of the 9 RFUAV models have one val record, so holding out whole
    records would take a model out of fitting or out of selecting."""
    if not 0 < share < 1:
        raise ValueError(f"share must be in (0, 1), got {share}")
    n = len(starts)
    n_select = 0 if n < 2 else min(max(round(n * share), 1), n - 1)
    order = sorted(range(n), key=lambda i: (starts[i], i))
    select = set(order[n - n_select :])
    return [i for i in range(n) if i not in select], sorted(select)


def windows(n: int, max_len: int) -> list[tuple[int, int]]:
    """`[start, end)` of consecutive windows covering `n` steps; the last may be shorter."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")
    if n < 0:
        raise ValueError(f"n must not be negative, got {n}")
    return [(s, min(s + max_len, n)) for s in range(0, n, max_len)]
