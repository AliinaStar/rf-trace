"""Export one record of a data folder for the UI pages (ui/index.html, ui/play.html).

    python scripts/ui_demo.py --data-dir data/demo --record <record_id> --out ui/data/demo.js

Reads what stages 1-4 wrote (raw/, frames/, tracks/), stage 5's per-track verdicts (results/,
when the folder has them) and the stage 5 journal entries, and writes
`window.RFTRACE_DEMO = {...}`, a classic script the pages load before ui/chain.js. The output is
derived from RFUAV, so it stays out of git (ui/data/ is ignored); rerun this script to rebuild it.

`build_demo` is the pure core: contract objects and arrays in, a JSON-ready dict out.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from rftrace.contracts import (
    FramesMeta,
    RawMeta,
    Track,
    TrackResult,
    frame_path,
    raw_iq_path,
    read_detections,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    read_results,
    read_tracks,
)

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ROOT / "docs" / "experiments"
SUBSET = ROOT / "configs" / "data_rfuav_subset.yaml"

# The stage 5 runs whose numbers the pages quote, by role.
RUNS = {
    "oracle": "2026-12-01-mh-5-frame-cnn-vote",
    "yolo": "2026-12-02-mh-5-frame-cnn-vote-yolo",
    "noise": "2026-12-04-mh-5-frame-cnn-vote-noise",
}
# Not a journal metric: written in the conclusion of 2026-12-02-mh-4-greedy-yolo (test recall of
# the YOLOv8n baseline at conf 0.25).
YOLO_RECALL = {"value": 0.49, "run_id": "2026-12-02-mh-4-greedy-yolo"}

ATLAS_COLS = 12
ENV_BINS = 520
IQ_SAMPLES = 400
PIN_SAMPLES = 120
PINS = 8


def pool_max(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Shrink a 2-D uint8 image to `height` x `width` by the max of each block.

    The max keeps a burst a few columns wide visible after a 12x shrink, where a mean would
    fade it into the noise.
    """
    rows = np.linspace(0, img.shape[0], height + 1).astype(int)[:-1]
    cols = np.linspace(0, img.shape[1], width + 1).astype(int)[:-1]
    return np.maximum.reduceat(np.maximum.reduceat(img, rows, axis=0), cols, axis=1)


def atlas_png(frames: Sequence[np.ndarray], height: int, width: int) -> tuple[str, int]:
    """All frames pooled to `height` x `width`, tiled `ATLAS_COLS` wide: base64 PNG, columns."""
    cols = min(ATLAS_COLS, len(frames))
    rows = -(-len(frames) // cols)
    sheet = np.zeros((rows * height, cols * width), dtype=np.uint8)
    for i, img in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * height : (r + 1) * height, c * width : (c + 1) * width] = pool_max(
            img, height, width
        )
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), cols


def _bin_peaks(iq: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Bin edges over the samples and the peak |IQ| of each bin."""
    edges = np.linspace(0, len(iq), bins + 1).astype(int)
    pairs = zip(edges[:-1], edges[1:], strict=True)
    return edges, np.array([np.abs(iq[a:b]).max() if b > a else 0.0 for a, b in pairs])


def envelope(iq: np.ndarray, bins: int = ENV_BINS) -> list[float]:
    """Peak |IQ| per time bin, scaled so the loudest bin is 1."""
    _, peaks = _bin_peaks(iq, bins)
    top = peaks.max() or 1.0
    return [round(float(v / top), 3) for v in peaks]


def _iq_pair(piece: np.ndarray) -> list[list[float]]:
    scale = float(np.abs(piece).max()) or 1.0
    return [
        [round(float(v / scale), 3) for v in piece.real],
        [round(float(v / scale), 3) for v in piece.imag],
    ]


def iq_window(iq: np.ndarray, center: int, n: int) -> list[list[float]]:
    """`n` samples around `center` as [I, Q], scaled to the window's peak."""
    start = int(np.clip(center - n // 2, 0, max(0, len(iq) - n)))
    return _iq_pair(np.asarray(iq[start : start + n]))


def loudest_sample(iq: np.ndarray, bins: int = ENV_BINS) -> int:
    """Index of the peak sample inside the loudest envelope bin."""
    edges, peaks = _bin_peaks(iq, bins)
    k = int(np.argmax(peaks))
    a, b = edges[k], edges[k + 1]
    return int(a + np.argmax(np.abs(iq[a:b])))


def pack_numbers(
    entries: Mapping[str, Mapping], subset: Mapping, raw: RawMeta
) -> dict[str, object]:
    """The journal numbers the pages quote.

    `pack` holds the `*_by_snr` values at the record's SNR, and only when that SNR names exactly
    one test session of the subset and it is the record's own: then those numbers are this pack's.
    """
    out: dict[str, object] = {"yolo_recall": YOLO_RECALL}
    for role, run_id in RUNS.items():
        if run_id in entries:
            m = entries[run_id]["metrics"]
            out[role] = {"run_id": run_id, "acc_frame": m["acc_frame"], "acc_vote": m["acc_vote"]}
    if raw.snr_db is None:
        return out
    snr = int(raw.snr_db)
    sessions = {
        s["session_id"]
        for model in subset["models"]
        for s in model["sessions"]
        if s["meta"].get("snr_db") == snr and any(sl["split"] == "test" for sl in s["slices"])
    }
    if sessions != {raw.session_id}:
        return out
    pack: dict[str, object] = {"snr_db": snr}
    for role in ("oracle", "yolo"):
        run_id = RUNS[role]
        if run_id not in entries:
            continue
        m = entries[run_id]["metrics"]
        frame, vote = m["acc_frame_by_snr"].get(snr), m["acc_vote_by_snr"].get(snr)
        if frame is not None and vote is not None:
            pack[role] = {"run_id": run_id, "acc_frame": frame, "acc_vote": vote}
    out["pack"] = pack
    return out


def results_note(tracks: Sequence[Track], results: Sequence[TrackResult]) -> str | None:
    """What does not line up between the tracks and stage 5's verdicts, or None."""
    by_id = {r.track_id: r for r in results}
    ids = {t.track_id for t in tracks}
    problems = []
    if missing := sorted(ids - by_id.keys()):
        problems.append(f"no verdict for tracks {missing}")
    if extra := sorted(by_id.keys() - ids):
        problems.append(f"verdicts for unknown tracks {extra}")
    uneven = [
        t.track_id
        for t in tracks
        if t.track_id in by_id and len(by_id[t.track_id].votes) != len(t.detections)
    ]
    if uneven:
        problems.append(f"votes != detections on tracks {uneven}")
    return "; ".join(problems) or None


def boxes_from(tracks: Sequence[Track]) -> str:
    """Who drew the boxes: "yolo" when any has a confidence below 1, else "threshold".

    The oracle detector (stage 1's threshold boxes) writes confidence 1.0 for every box
    (src/rftrace/detect/oracle.py); YOLO keeps its own score, at least its `conf` cut-off.
    """
    return "yolo" if any(d.confidence < 1 for t in tracks for d in t.detections) else "threshold"


def build_demo(
    raw: RawMeta,
    frames_meta: FramesMeta,
    frames: Sequence[np.ndarray],
    iq: np.ndarray,
    tracks: Sequence[Track],
    journal: Mapping[str, object],
    *,
    results: Sequence[TrackResult] | None = None,
    width: int = 240,
    height: int = 180,
) -> dict[str, object]:
    """The payload of ui/data/demo.js for one record.

    With `results`, each track row also carries stage 5's verdict (`type_pred`, `type_conf`) and
    its votes as `[frame_idx, type_pred, type_conf]`, in the order of the track's detections.
    """
    if len(frames) != frames_meta.n_frames:
        raise ValueError(f"{len(frames)} frames, meta says {frames_meta.n_frames}")
    fh, fw = frames[0].shape
    sx, sy = width / fw, height / fh
    atlas, cols = atlas_png(frames, height, width)

    ordered = sorted(tracks, key=lambda t: (-t.n_frames, t.t_start, t.track_id))
    verdicts = {r.track_id: r for r in results or ()}
    track_rows, dets = [], []
    for t in ordered:
        row: dict[str, object] = {
            "track_id": t.track_id,
            "n_frames": t.n_frames,
            "gaps": t.gaps,
            "t_start": round(t.t_start * 1000, 2),
            "t_end": round(t.t_end * 1000, 2),
            "frames": sorted({d.frame_idx for d in t.detections}),
            "f_low": float(np.median([d.f_low for d in t.detections])),
            "f_high": float(np.median([d.f_high for d in t.detections])),
        }
        if (v := verdicts.get(t.track_id)) is not None:
            row["type_pred"] = v.type_pred
            row["type_conf"] = round(v.type_conf, 3)
            row["votes"] = [
                [b.frame_idx, b.type_pred, round(b.type_conf, 3)]
                for b in sorted(v.votes, key=lambda b: b.det_idx)
            ]
        track_rows.append(row)
        for d in t.detections:
            dets.append(
                [
                    d.frame_idx,
                    round(d.x * sx, 2),
                    round(d.y * sy, 2),
                    round(d.w * sx, 2),
                    round(d.h * sy, 2),
                    t.track_id,
                    round(d.f_low),
                    round(d.f_high),
                ]
            )
    dets.sort(key=lambda r: (r[0], r[2], r[1]))

    pins = []
    if ordered:
        longest = ordered[0].detections
        picks = np.linspace(0, len(longest) - 1, min(PINS, len(longest))).round().astype(int)
        for k in picks:
            d = longest[int(k)]
            mid = int((d.t_start + d.t_end) / 2 * raw.sample_rate)
            pins.append(
                {
                    "frame_idx": d.frame_idx,
                    "f_mid": (d.f_low + d.f_high) / 2,
                    "iq": iq_window(iq, mid, PIN_SAMPLES),
                }
            )

    return {
        "meta": {
            "record_id": raw.record_id,
            "label": raw.labels.model,
            "split": raw.split,
            "session_id": raw.session_id,
            "sample_rate": raw.sample_rate,
            "center_freq": raw.center_freq,
            "duration": raw.duration,
            "snr_db": raw.snr_db,
            "n_samples": int(len(iq)),
            "freq_min": frames_meta.freq_min,
            "freq_max": frames_meta.freq_max,
            "frame_ms": round(frames_meta.frame_duration * 1000, 4),
            "step_ms": round((frames_meta.frame_duration - frames_meta.frame_overlap) * 1000, 4),
            "n_frames": frames_meta.n_frames,
            "frame_px": [fw, fh],
            "boxes_from": boxes_from(tracks),
        },
        "atlas": {"png": atlas, "cols": cols, "width": width, "height": height},
        "env": envelope(iq),
        "iq": iq_window(iq, loudest_sample(iq), IQ_SAMPLES),
        "iq_us": round(IQ_SAMPLES / raw.sample_rate * 1e6, 2),
        "dets": dets,
        "tracks": track_rows,
        "pins": pins,
        "journal": dict(journal),
    }


def read_entries(folder: Path = ENTRIES) -> dict[str, dict]:
    out = {}
    for run_id in RUNS.values():
        path = folder / f"{run_id}.yaml"
        if path.exists():
            out[run_id] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/ui_demo.py", description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="data folder of stages 1-4")
    parser.add_argument("--record", required=True, help="record_id to export")
    parser.add_argument("--out", type=Path, default=ROOT / "ui" / "data" / "demo.js")
    parser.add_argument("--width", type=int, default=240, help="frame width on the pages, px")
    parser.add_argument("--height", type=int, default=180, help="frame height on the pages, px")
    args = parser.parse_args(argv)

    data, rid = args.data_dir, args.record
    raw = read_raw_meta(data / "raw" / f"{rid}.json")
    frames_dir = data / "frames"
    frames_meta = read_frames_meta(frames_dir / rid / "meta.json")
    frames = [
        np.asarray(Image.open(frame_path(frames_dir, rid, i))) for i in range(frames_meta.n_frames)
    ]
    iq = read_raw_iq(raw_iq_path(data, rid), mmap=True)
    tracks = read_tracks(data / "tracks" / f"{rid}.json")
    n_det = len(read_detections(data / "detections" / f"{rid}.csv"))
    in_tracks = sum(len(t.detections) for t in tracks)
    if in_tracks != n_det:
        print(f"note: {n_det} detections, {in_tracks} of them in tracks")
    results_file = data / "results" / f"{rid}.json"
    results = read_results(results_file) if results_file.exists() else None
    if results is not None and (note := results_note(tracks, results)):
        print(f"note: {note}")
    subset = yaml.safe_load(SUBSET.read_text(encoding="utf-8"))
    journal = pack_numbers(read_entries(), subset, raw)

    demo = build_demo(
        raw,
        frames_meta,
        frames,
        iq,
        tracks,
        journal,
        results=results,
        width=args.width,
        height=args.height,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(demo, ensure_ascii=False, separators=(",", ":"))
    args.out.write_text(
        f"/* {rid}: written by scripts/ui_demo.py, derived from RFUAV. */\n"
        f"window.RFTRACE_DEMO = {body};\n",
        encoding="utf-8",
    )
    print(
        f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, {frames_meta.n_frames} frames, "
        f"{len(demo['dets'])} boxes, {len(demo['tracks'])} tracks, "
        f"pack numbers: {'yes' if 'pack' in journal else 'no'}, "
        f"verdicts: {len(results) if results is not None else 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
