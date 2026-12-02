"""Stage 6 `cnn1d`: cut one IQ piece per detection of a track. Pure numpy; no torch, no disk.

docs/contracts.md, seam 5 -> 6 and 1 -> 6: stage 6 cuts each detection's own time and frequency
window out of the raw IQ (never the whole track: a hopping track covers the whole band), and every
piece is shifted to the centre of its signal, so the absolute frequency cannot leak into the
answer. A piece, step by step:

1. take the IQ from the box's `t_start`, at most `ceil(piece_len * fs / fs_out)` samples, clipped
   to the box's `t_end` and the recording. The box start keeps the burst's turn-on transient;
2. FFT, keep only the bins inside `[f_low, f_high]` (the box band filter; a brick-wall mask on
   a short segment, so a strong neighbour a few bins away leaks in a little);
3. roll the spectrum so the box centre sits at 0 Hz (the centring);
4. keep the `fs_out` wide band around 0 Hz and inverse FFT: the piece is now sampled at `fs_out`,
   the same rate for every piece, so the CNN sees one physical time scale. A box wider than
   `fs_out` is cut to the central `fs_out`;
5. zero-pad or cut to `piece_len`, scale to unit RMS (the receive level says nothing about the
   model). A piece with no energy stays zero.
"""

import math

import numpy as np

from rftrace.config import Cnn1dSettings
from rftrace.contracts import Detection, RawMeta, Track


def cut_piece(iq: np.ndarray, meta: RawMeta, det: Detection, settings: Cnn1dSettings) -> np.ndarray:
    """complex64 (piece_len,) for one detection; see the module docstring for the steps."""
    fs = meta.sample_rate
    if settings.fs_out > fs:
        raise ValueError(f"fs_out {settings.fs_out} Hz is above the recording's {fs} Hz")
    start = max(0, round(det.t_start * fs))
    stop = min(
        len(iq), round(det.t_end * fs), start + math.ceil(settings.piece_len * fs / settings.fs_out)
    )
    out = np.zeros(settings.piece_len, dtype=np.complex64)
    if stop - start < 2:  # nothing to resample (a one-instant box, or one past the recording)
        return out
    seg = np.asarray(iq[start:stop], dtype=np.complex128)
    n = len(seg)
    spec = np.fft.fft(seg)
    freqs = np.fft.fftfreq(n, d=1.0 / fs)  # Hz relative to center_freq
    low, high = det.f_low - meta.center_freq, det.f_high - meta.center_freq
    spec[(freqs < low) | (freqs > high)] = 0.0
    shift = round((low + high) / 2 * n / fs)  # bins from 0 Hz to the box centre
    spec = np.roll(spec, -shift)
    m = max(1, round(n * settings.fs_out / fs))  # samples of the segment at fs_out
    if m >= n:
        kept = spec
    else:  # the m bins nearest 0 Hz, in fft order: [0 .. ceil(m/2)) and the negative tail
        pos = (m + 1) // 2
        kept = np.concatenate([spec[:pos], spec[n - (m - pos) :]])
    piece = np.fft.ifft(kept) * (len(kept) / n)  # same amplitude scale as the input
    take = min(len(piece), settings.piece_len)
    out[:take] = piece[:take]
    rms = float(np.sqrt(np.mean(np.abs(out[:take]) ** 2)))
    if rms > 0:
        out /= rms
    return out.astype(np.complex64)


def track_pieces(
    iq: np.ndarray, meta: RawMeta, track: Track, settings: Cnn1dSettings
) -> np.ndarray:
    """complex64 (n_detections, piece_len): row i is the piece of `track.detections[i]`."""
    return np.stack([cut_piece(iq, meta, det, settings) for det in track.detections])


def record_pieces(
    iq: np.ndarray, meta: RawMeta, tracks: list[Track], settings: Cnn1dSettings
) -> list[np.ndarray]:
    """`track_pieces` of every track of one record, in track order."""
    for track in tracks:
        if track.record_id != meta.record_id:
            raise ValueError(
                f"track {track.track_id} is of {track.record_id}, not {meta.record_id}"
            )
    return [track_pieces(iq, meta, track, settings) for track in tracks]
