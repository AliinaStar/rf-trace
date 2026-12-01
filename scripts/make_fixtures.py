"""Cut one RFUAV recording into a tiny example of every seam (tests/fixtures/).

Reads data/raw/<SOURCE_ID>.{npy,json} (stage 1 output), cuts the first few ms, and writes
raw, frames, detections, tracks and results in the contract layout.

Frames and detections are computed here with simple local code, NOT with stage 2 / the oracle,
so that "oracle on the fixture == fixture's detections.csv" (#9) checks something. The rules are
the seam 3 -> 4 ones (docs/contracts.md): a box is cut to the time the frame's picture shows
(`length // hop_length` columns), pixels are fractional, and a piece narrower than one column is
not on the picture.
Deterministic: no random numbers, fixed PNG and JSON settings.

The default preset `small` is ONE frame of 0.8 ms with 0.16 ms overlap, not the contract's
10 / 2 ms: that keeps all fixtures under 1 MB. So the overlap between frames is not exercised
here, and code that hard-codes 10 ms is not caught by these fixtures.

    uv run python scripts/make_fixtures.py --data-dir D:\\rf-data
    uv run python scripts/make_fixtures.py --data-dir D:\\rf-data --preset chain --allow-large
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rftrace.contracts import (
    Box,
    Detection,
    FramesMeta,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    frame_path,
    read_raw_iq,
    read_raw_meta,
    write_detections,
    write_frames_meta,
    write_raw_iq,
    write_raw_meta,
    write_results,
    write_tracks,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ID = "rfuav-yunzhuo-h16-s00047-pack1-00"
FIXTURE_ID = "fixture-h16"
MAX_BYTES = 1_000_000
N_FFT = 512  # = hop_length: the real frames are 1953x512 px at 100 MS/s

PRESETS = {
    "small": {"cut_ms": 0.8, "frame_ms": 0.8, "overlap_ms": 0.16},
    "chain": {"cut_ms": 18.0, "frame_ms": 10.0, "overlap_ms": 2.0},
}


def cut_boxes(boxes: list[Box], duration: float) -> list[Box]:
    """Boxes of the source recording clipped to [0, duration]; those outside are dropped."""
    out = []
    for b in boxes:
        if b.t_start >= duration:
            continue
        out.append(b.model_copy(update={"t_end": min(b.t_end, duration)}))
    return out


def stft_db(iq: np.ndarray, n_fft: int) -> np.ndarray:
    """dB picture, uint8-ready: row 0 = highest frequency, columns = time (hop = n_fft)."""
    cols = len(iq) // n_fft
    x = iq[: cols * n_fft].reshape(cols, n_fft) * np.hanning(n_fft).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)  # ascending frequency
    db = 20 * np.log10(np.abs(spec) + 1e-12)
    return np.ascontiguousarray(db.T[::-1]).astype(np.float32)


def frame_windows(n_samples: int, fs: float, frame_s: float, overlap_s: float, n_fft: int):
    """(frame_idx, first_sample, n_columns) of every frame that lies whole inside the cut."""
    cols = int(round(frame_s * fs)) // n_fft
    step_s = frame_s - overlap_s
    out, idx = [], 0
    while True:
        s0 = int(round(idx * step_s * fs))
        if s0 + cols * n_fft > n_samples:
            return out
        out.append((idx, s0, cols))
        idx += 1


def boxes_to_detections(
    boxes: list[Box],
    record_id: str,
    frame_idx: int,
    t0: float,
    meta: FramesMeta,
    fs: float,
    cols: int,
) -> list[Detection]:
    """Boxes clipped to one frame -> Detection rows (pixels and Hz). Own simple arithmetic.

    The frame shows `cols` columns of `hop_length` samples, so it ends at
    `t0 + cols * hop_length / fs`, which can be a little before `t0 + frame_duration`.
    """
    col_s = meta.hop_length / fs
    shown_end = t0 + cols * col_s
    row_hz = (meta.freq_max - meta.freq_min) / meta.n_fft
    out = []
    for b in boxes:
        ts, te = max(b.t_start, t0), min(b.t_end, shown_end)
        f_low, f_high = max(b.f_low, meta.freq_min), min(b.f_high, meta.freq_max)
        if (te - ts) / col_s < 1 or f_high <= f_low:
            continue  # narrower than one column (or outside the band): not on the picture
        out.append(
            Detection(
                record_id=record_id,
                frame_idx=frame_idx,
                t_start=ts,
                t_end=te,
                f_low=f_low,
                f_high=f_high,
                x=(ts - t0) / col_s,
                y=(meta.freq_max - f_high) / row_hz,
                w=(te - ts) / col_s,
                h=(f_high - f_low) / row_hz,
                confidence=1.0,
                class_id=0,
            )
        )
    return out


def _end_with_newline(path: Path) -> None:
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        path.write_bytes(data + b"\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True, help="has raw/<SOURCE_ID>.{npy,json}")
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "fixtures")
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--allow-large", action="store_true", help="skip the 1 MB check")
    args = ap.parse_args()
    p = PRESETS[args.preset]

    src_meta = read_raw_meta(args.data_dir / "raw" / f"{SOURCE_ID}.json")
    src_iq = read_raw_iq(args.data_dir / "raw" / f"{SOURCE_ID}.npy", mmap=True)
    fs = src_meta.sample_rate
    n = int(round(p["cut_ms"] * 1e-3 * fs))
    iq = np.array(src_iq[:n], dtype=np.complex64)  # a copy, not a memmap
    duration = n / fs

    # seam 1 -> 2
    boxes = cut_boxes(src_meta.labels.boxes, duration)
    rid = FIXTURE_ID
    boxes = [b.model_copy(update={"source_record": rid}) for b in boxes]
    meta = RawMeta(
        record_id=rid,
        source="rfuav",
        receiver=src_meta.receiver,
        sample_rate=fs,
        center_freq=src_meta.center_freq,
        duration=duration,
        snr_db=src_meta.snr_db,
        session_id=src_meta.session_id,
        split=src_meta.split,
        labels=Labels(model=src_meta.labels.model, device=None, boxes=boxes),
    )
    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    write_raw_meta(out / "raw" / f"{rid}.json", meta)
    write_raw_iq(out / "raw" / f"{rid}.npy", iq)

    # seam 2 -> 3
    frame_s, overlap_s = p["frame_ms"] * 1e-3, p["overlap_ms"] * 1e-3
    windows = frame_windows(n, fs, frame_s, overlap_s, N_FFT)
    if not windows:
        raise SystemExit("the cut is shorter than one frame")
    pictures = [stft_db(iq[s0 : s0 + cols * N_FFT], N_FFT) for _, s0, cols in windows]
    allv = np.concatenate([d.ravel() for d in pictures])
    vmin, vmax = (
        float(math.floor(np.percentile(allv, 0.5))),
        float(math.ceil(np.percentile(allv, 99.9))),
    )
    fmeta = FramesMeta(
        n_fft=N_FFT,
        hop_length=N_FFT,
        window="hann",
        scale="dB",
        vmin=vmin,
        vmax=vmax,
        freq_min=meta.center_freq - fs / 2,
        freq_max=meta.center_freq + fs / 2,
        frame_duration=frame_s,
        frame_overlap=overlap_s,
        n_frames=len(windows),
    )
    (out / "frames" / rid).mkdir(parents=True, exist_ok=True)
    write_frames_meta(out / "frames" / rid / "meta.json", fmeta)

    detections: list[Detection] = []
    for (idx, _, cols), db in zip(windows, pictures, strict=True):
        png = np.clip((db - vmin) / (vmax - vmin), 0, 1) * 255
        Image.fromarray(np.rint(png).astype(np.uint8)).save(
            frame_path(out / "frames", rid, idx), optimize=True, compress_level=9
        )
        t0 = idx * (frame_s - overlap_s)
        detections += boxes_to_detections(boxes, rid, idx, t0, fmeta, fs, cols)

    # seam 3 -> 4
    (out / "detections").mkdir(exist_ok=True)
    detections.sort(key=lambda d: (d.frame_idx, d.t_start, d.f_low))
    write_detections(out / "detections" / f"{rid}.csv", detections)

    # seam 4 -> 5: all boxes in one track
    in_track = sorted(detections, key=lambda d: (d.t_start, d.f_low, d.frame_idx))
    frames_used = sorted({d.frame_idx for d in in_track})
    track = Track(
        track_id=0,
        record_id=rid,
        t_start=in_track[0].t_start,
        t_end=max(d.t_end for d in in_track),
        n_frames=len(frames_used),
        gaps=(frames_used[-1] - frames_used[0] + 1) - len(frames_used),
        detections=in_track,
    )
    (out / "tracks").mkdir(exist_ok=True)
    write_tracks(out / "tracks" / f"{rid}.json", [track])

    # seams 5 -> 6 and 1 -> 6: hand-written, the true model with full confidence
    model = meta.labels.model
    assert model is not None
    votes = [
        Vote(det_idx=i, frame_idx=d.frame_idx, type_pred=model, type_conf=1.0)
        for i, d in enumerate(in_track)
    ]
    result = TrackResult(
        track_id=0,
        type_pred=model,
        type_conf=1.0,
        votes=votes,
        fingerprint_level="model",
        device_pred=model,
        device_conf=1.0,
    )
    (out / "results").mkdir(exist_ok=True)
    write_results(out / "results" / f"{rid}.json", [result])
    for path in sorted(out.rglob("*")):
        if path.suffix in {".json", ".csv"}:
            _end_with_newline(path)
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{rid}: {len(windows)} frames, {len(detections)} detections, {total / 1e6:.2f} MB")
    if total > MAX_BYTES and not args.allow_large:
        sys.exit(f"fixtures are {total} B > {MAX_BYTES} B; use --preset small or --allow-large")


if __name__ == "__main__":
    main()
