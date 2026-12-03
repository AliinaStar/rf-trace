"""Stage 2 on disk: `data/raw/` -> `data/frames/<record_id>/` (PNG per frame + meta.json).

A record whose `meta.json` equals the one the current settings would write is skipped, so a second
run writes nothing and a run with other settings redoes the record; `meta.json` is written last,
so an interrupted record is redone from its first frame. A skipped record needs no raw `.npy`.

With `stft.noise` (P2-4) the records themselves get no frames: each record of `noise.splits`
gets one noisy copy per level instead (`rftrace.spectrogram.noise`), written as
`raw/<copy id>.json` (no `.npy`: the IQ exists only while its frames are made) and
`frames/<copy id>/`. Later stages read the records that have frames, so they see only the copies.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from rftrace.contracts import (
    FramesMeta,
    RawMeta,
    frame_path,
    raw_iq_path,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    write_frames_meta,
    write_raw_meta,
)
from rftrace.runtime import smoke_records
from rftrace.scenes.core import mean_power
from rftrace.spectrogram.frames import frame_count, frame_db, frame_samples, to_uint8
from rftrace.spectrogram.noise import copy_id, is_copy, noisy_copy

if TYPE_CHECKING:
    from rftrace.config import StftSettings


def _plan(raw: RawMeta, stft: StftSettings):
    """The frame geometry and the `FramesMeta` this record would get, from `RawMeta` alone.

    The raw `.npy` is not opened here: a record that is done needs no raw file (raw is a cache).
    """
    record_id = raw.record_id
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


def _write_frames(frames_dir: Path, record_id: str, iq, stft: StftSettings, plan) -> None:
    _, length, step, meta = plan
    out = frames_dir / record_id
    shutil.rmtree(out, ignore_errors=True)  # frames of old settings must not stay
    for k in range(meta.n_frames):
        db = frame_db(iq, k * step, length, stft.n_fft, stft.hop_length, stft.window)
        path = frame_path(frames_dir, record_id, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(to_uint8(db, stft.vmin, stft.vmax)).save(path)  # 2-D uint8: mode L
    write_frames_meta(out / "meta.json", meta)  # last: marks the record done


def _read_iq(data_dir: Path, raw: RawMeta, n_samples: int):
    iq = read_raw_iq(raw_iq_path(data_dir, raw.record_id), mmap=True)
    if len(iq) != n_samples:
        raise ValueError(f"{raw.record_id}: raw has {len(iq)} samples, its meta says {n_samples}")
    return iq


def convert_frames(
    data_dir: Path, stft: StftSettings, *, smoke: bool, seed: int = 0
) -> dict[str, int]:
    """Write `data_dir/frames/` for every record of `data_dir/raw/`; returns the counts.

    A record is skipped only if its `meta.json` equals the one these settings would write, so a
    changed `vmin`, `n_fft`, ... redoes it instead of leaving frames of the old settings.
    With `stft.noise`, the noisy copies instead (see the module docstring); `seed` seeds them.
    """
    data_dir = Path(data_dir)
    frames_dir = data_dir / "frames"
    metas = [read_raw_meta(p) for p in sorted((data_dir / "raw").glob("*.json"))]
    if stft.noise is not None:
        return _convert_noisy(data_dir, stft, metas, smoke=smoke, seed=seed)
    chosen = smoke_records([m.record_id for m in metas], smoke)
    by_id = {m.record_id: m for m in metas}
    written = 0
    for record_id in chosen:
        plan = _plan(by_id[record_id], stft)
        if _is_done(frames_dir / record_id / "meta.json", plan[3]):
            continue
        iq = _read_iq(data_dir, by_id[record_id], plan[0])  # only for work to do
        _write_frames(frames_dir, record_id, iq, stft, plan)
        written += 1
    return {"records": len(chosen), "written": written, "skipped": len(chosen) - written}


def _convert_noisy(
    data_dir: Path, stft: StftSettings, metas: list[RawMeta], *, smoke: bool, seed: int
) -> dict[str, int]:
    """Frames of the noisy copies of the records of `stft.noise.splits`; counts per copy.

    A copy is done when its frames' `meta.json` matches and its `raw/<copy id>.json` exists;
    the `.json` is written before the frames, so a done copy always has it.
    """
    noise = stft.noise
    assert noise is not None
    frames_dir = data_dir / "frames"
    sources = [m for m in metas if m.split in noise.splits and not is_copy(m)]
    by_id = {m.record_id: m for m in sources}
    chosen = smoke_records(list(by_id), smoke)
    written = copies = 0
    for record_id in chosen:
        raw = by_id[record_id]
        plan = _plan(raw, stft)
        todo = [
            level
            for level in noise.snr_db
            if not (
                _is_done(frames_dir / copy_id(record_id, level) / "meta.json", plan[3])
                and (data_dir / "raw" / f"{copy_id(record_id, level)}.json").exists()
            )
        ]
        copies += len(noise.snr_db)
        if not todo:
            continue
        iq = _read_iq(data_dir, raw, plan[0])
        power = mean_power(iq)
        for level in todo:
            meta, noisy = noisy_copy(raw, iq, level, seed, power)
            write_raw_meta(data_dir / "raw" / f"{meta.record_id}.json", meta)
            _write_frames(frames_dir, meta.record_id, noisy, stft, _plan(meta, stft))
            written += 1
    return {"records": copies, "written": written, "skipped": copies - written}
