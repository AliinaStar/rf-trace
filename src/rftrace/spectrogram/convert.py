"""Stage 2 on disk: `data/raw/` -> `data/frames/<record_id>/` (PNG per frame + meta.json).

A record whose `meta.json` exists is skipped, so a second run writes nothing; `meta.json` is
written last, so an interrupted record is redone from its first frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rftrace.contracts import (
    FramesMeta,
    frame_path,
    raw_iq_path,
    read_raw_iq,
    read_raw_meta,
    write_frames_meta,
)
from rftrace.runtime import smoke_records
from rftrace.spectrogram.frames import frame_count, frame_db, frame_samples, to_uint8
from rftrace.spectrogram.png import write_png

if TYPE_CHECKING:
    from rftrace.config import StftSettings


def _convert_record(record_id: str, data_dir: Path, stft: StftSettings) -> None:
    raw = read_raw_meta(data_dir / "raw" / f"{record_id}.json")
    iq = read_raw_iq(raw_iq_path(data_dir, record_id), mmap=True)
    length, step = frame_samples(raw.sample_rate, stft.frame_duration, stft.frame_overlap)
    n_frames = frame_count(len(iq), length, step)
    if n_frames == 0:
        raise ValueError(f"{record_id}: shorter than one frame of {stft.frame_duration} s")
    frames_dir = data_dir / "frames"
    for k in range(n_frames):
        db = frame_db(iq, k * step, length, stft.n_fft, stft.hop_length, stft.window)
        path = frame_path(frames_dir, record_id, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_png(path, to_uint8(db, stft.vmin, stft.vmax))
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
    write_frames_meta(frames_dir / record_id / "meta.json", meta)  # last: marks the record done


def convert_frames(data_dir: Path, stft: StftSettings, *, smoke: bool) -> dict[str, int]:
    """Write `data_dir/frames/` for every record of `data_dir/raw/`; returns the counts."""
    data_dir = Path(data_dir)
    ids = [p.stem for p in sorted((data_dir / "raw").glob("*.json"))]
    chosen = smoke_records(ids, smoke)
    written = 0
    for record_id in chosen:
        if (data_dir / "frames" / record_id / "meta.json").exists():
            continue
        _convert_record(record_id, data_dir, stft)
        written += 1
    return {"records": len(chosen), "written": written, "skipped": len(chosen) - written}
