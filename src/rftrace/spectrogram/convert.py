"""Stage 2 on disk: `data/raw/` -> `data/frames/<record_id>/` (PNG per frame + meta.json).

A record whose `meta.json` equals the one the current settings would write is skipped, so a second
run writes nothing and a run with other settings redoes the record; `meta.json` is written last,
so an interrupted record is redone from its first frame. A skipped record needs no raw `.npy`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from rftrace.contracts import (
    FramesMeta,
    frame_path,
    raw_iq_path,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    write_frames_meta,
)
from rftrace.runtime import smoke_records
from rftrace.spectrogram.frames import frame_count, frame_db, frame_samples, to_uint8

if TYPE_CHECKING:
    from rftrace.config import StftSettings


def _plan(record_id: str, data_dir: Path, stft: StftSettings):
    """The frame geometry and the `FramesMeta` this record would get, from `RawMeta` alone.

    The raw `.npy` is not opened here: a record that is done needs no raw file (raw is a cache).
    """
    raw = read_raw_meta(data_dir / "raw" / f"{record_id}.json")
    n_samples = round(raw.duration * raw.sample_rate)
    length, step = frame_samples(raw.sample_rate, stft.frame_duration, stft.frame_overlap)
    n_frames = frame_count(n_samples, length, step)
    if n_frames == 0:
        raise ValueError(f"{record_id}: shorter than one frame of {stft.frame_duration} s")
    meta = FramesMeta(
        n_fft=stft.n_fft,
        hop_length=stft.hop_length,
        window=stft.window,
        scale=stft.scale,
        vmin=stft.vmin,
        vmax=stft.vmax,
        freq_min=raw.center_freq - raw.sample_rate / 2,
        freq_max=raw.center_freq + raw.sample_rate / 2,
        frame_duration=stft.frame_duration,
        frame_overlap=stft.frame_overlap,
        n_frames=n_frames,
    )
    return n_samples, length, step, meta


def _is_done(meta_path: Path, meta: FramesMeta) -> bool:
    """True if the record was written with exactly these settings (a stale one is redone)."""
    try:
        return read_frames_meta(meta_path) == meta
    except (OSError, ValueError):  # missing, or unreadable after a crash
        return False


def convert_frames(data_dir: Path, stft: StftSettings, *, smoke: bool) -> dict[str, int]:
    """Write `data_dir/frames/` for every record of `data_dir/raw/`; returns the counts.

    A record is skipped only if its `meta.json` equals the one these settings would write, so a
    changed `vmin`, `n_fft`, ... redoes it instead of leaving frames of the old settings.
    """
    data_dir = Path(data_dir)
    frames_dir = data_dir / "frames"
    ids = [p.stem for p in sorted((data_dir / "raw").glob("*.json"))]
    chosen = smoke_records(ids, smoke)
    written = 0
    for record_id in chosen:
        n_samples, length, step, meta = _plan(record_id, data_dir, stft)
        out = frames_dir / record_id
        if _is_done(out / "meta.json", meta):
            continue
        iq = read_raw_iq(raw_iq_path(data_dir, record_id), mmap=True)  # only for work to do
        if len(iq) != n_samples:
            raise ValueError(f"{record_id}: raw has {len(iq)} samples, its meta says {n_samples}")
        shutil.rmtree(out, ignore_errors=True)  # frames of old settings must not stay
        for k in range(meta.n_frames):
            db = frame_db(iq, k * step, length, stft.n_fft, stft.hop_length, stft.window)
            path = frame_path(frames_dir, record_id, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(to_uint8(db, stft.vmin, stft.vmax)).save(path)  # 2-D uint8: mode L
        write_frames_meta(out / "meta.json", meta)  # last: marks the record done
        written += 1
    return {"records": len(chosen), "written": written, "skipped": len(chosen) - written}
