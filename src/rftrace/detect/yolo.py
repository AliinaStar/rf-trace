"""Stage 3, backend `yolo` (P1-4b, #30): YOLO trained on the oracle boxes. The CLI part.

This module touches disk and runs ultralytics; the box maths is in `yolo_data` (pure).
ultralytics (and torch) are imported inside the functions that need them, so the stage 3 CLI
and the oracle backend work without them (CI has no torch).

Inputs: `<data-dir>/frames/<record_id>/` (stage 2) and `<data-dir>/raw/<record_id>.json`
(split, oracle boxes, snr_db; the `.json` only). Output: `<data-dir>/detections/<record_id>.csv`
for every record with frames, all splits (stage 4 tracks them all).

- `train`: frames and oracle boxes as a YOLO dataset in a temporary folder (split by
  recording, as raw/ says), YOLO fine-tuned from `yolo.weights`. The best weights go to
  `<run dir>/weights/yolo.pt` (Kaggle: `RFTRACE_RUN_DIR`, kept in the kernel output) or
  `runs/<run_id>/weights/yolo.pt`. Refuses to train without CUDA (training runs on Kaggle).
  ultralytics writes its epochs (last.pt, best.pt, results.csv) to `<run dir>/yolo_train/`, so
  a run stopped early keeps them; `yolo.max_hours` stops training before another epoch would
  pass it (`TimeCap`).
  The frequency shift of docs/contracts.md (at least +-20 MHz, train only) is YOLO's
  `translate`, sized from the band and the frame's shape (`yolo_data.shift_fraction`).
- `yolo.trained`: weights of an earlier run; `run` then skips training (predict -> evaluate),
  e.g. the detector of the clean frames on noisy copies (P2-4).
- `predict`: one `Detection` per kept box (`yolo.conf`, NMS at `yolo.iou`).
- `yolo.tiles` (P2-3): frames are cut along time into tiles about as wide as they are tall, so
  YOLO's square canvas does not squeeze them; the dataset holds the tiles with the boxes each
  shows, and the boxes predicted on the tiles of a frame are joined back across tiles
  (`yolo_data.merge_tile_boxes`). `map50` is then scored on whole frames by rftrace
  (`frame_map50`), since ultralytics val would score tiles.
- `evaluate`: `map50` (ultralytics val on one split, test by default) via `write_metrics`;
  diagnostics `diagnostics/detect_<split>.json`: precision, recall, mAP@0.5:0.95, mAP per
  class, and the missed and false boxes of the written detections against the oracle boxes,
  overall and per SNR. Tiled, also `frame_ap50_join_above_conf`: the frame AP50 when only boxes
  at or above `yolo.conf` join across tiles, next to `frame_ap50` (every box joins).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from rftrace.config import RunConfig, TileSettings, YoloSettings
from rftrace.contracts import (
    Detection,
    FramesMeta,
    RawMeta,
    frame_path,
    read_detections,
    read_frames_meta,
    read_raw_meta,
    write_detections,
)
from rftrace.detect.oracle import oracle_detections
from rftrace.detect.yolo_data import (
    CLASS_NAMES,
    BoxCounts,
    average_precision,
    geometry,
    label_lines,
    match_record,
    merge_tile_boxes,
    shift_fraction,
    tile_label_lines,
    tile_spans,
    to_detections,
)
from rftrace.evaluate.truth import match, true_pieces
from rftrace.runtime import (
    SPLITS,
    diagnostics_dir,
    run_dir,
    smoke_per_split,
    train_on_cuda,
    write_metrics,
)

WEIGHTS_FILE = "yolo.pt"
PREDICT_BATCH = 32  # frames per ultralytics predict call
AP_CONF = 0.001  # keep almost every box when scoring AP, as ultralytics val does


class StageError(Exception):
    """A stage 3 yolo run that cannot go on; the message is for the person running it."""


Inputs = tuple[dict[str, RawMeta], dict[str, FramesMeta]]


def yolo_settings(cfg: RunConfig) -> YoloSettings:
    assert cfg.detect is not None and cfg.detect.yolo is not None  # the config schema
    return cfg.detect.yolo


def default_weights(cfg: RunConfig, data_dir: Path) -> Path:
    """`yolo.trained` under the data dir if set, else where `train` saves them."""
    if yolo_settings(cfg).trained is not None:
        return Path(data_dir) / yolo_settings(cfg).trained
    root = run_dir() or Path("runs") / cfg.run_id
    return root / "weights" / WEIGHTS_FILE


def load_inputs(data_dir: Path) -> Inputs:
    """Raw meta and frames meta of every record that has frames; raw/<id>.json must exist."""
    frames_dir = data_dir / "frames"
    ids = [p.parent.name for p in sorted(frames_dir.glob("*/meta.json"))]
    if not ids:
        raise StageError(f"no frames in {frames_dir}: run stage 2 first")
    metas, frames = {}, {}
    for rid in ids:
        raw_path = data_dir / "raw" / f"{rid}.json"
        if not raw_path.exists():
            raise StageError(f"{raw_path} not found: stage 3 reads split and boxes from raw/")
        metas[rid] = read_raw_meta(raw_path)
        frames[rid] = read_frames_meta(frames_dir / rid / "meta.json")
    return metas, frames


def chosen(metas: dict[str, RawMeta], smoke: bool, split: str | None = None) -> list[str]:
    ids = smoke_per_split({rid: m.split for rid, m in metas.items()}, smoke)
    return [rid for rid in ids if split is None or metas[rid].split == split]


def frame_files(data_dir: Path, record_id: str, frames: FramesMeta) -> list[Path]:
    files = [frame_path(data_dir / "frames", record_id, k) for k in range(frames.n_frames)]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise StageError(f"{len(missing)} frames of {record_id} missing, e.g. {missing[0]}")
    return files


def link_or_copy(src: Path, dst: Path) -> None:
    """A symlink to the frame (no second copy of ~9 GB of frames), a copy where symlinks are not
    allowed (Windows without developer mode). ultralytics finds the label next to the link."""
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_dataset(
    root: Path,
    data_dir: Path,
    inputs: Inputs,
    ids: Sequence[str],
    tiles: TileSettings | None = None,
) -> Path:
    """Frames of `ids` with their oracle boxes as a YOLO dataset under `root`; its data.yaml.

    `images/<split>/<record_id>__<frame>.png` and `labels/<split>/<same>.txt`, the split of the
    recording. A frame without boxes gets an empty label file (a background image). A split with
    no records points at another one, so ultralytics finds every key; only the splits the caller
    uses matter. With `tiles`, each frame is cut into its tiles (`<name>__t<i>.png`, written:
    a crop cannot be a link), each with the boxes it shows.
    """
    metas, frames = inputs
    used = set()
    for rid in ids:
        raw, fm = metas[rid], frames[rid]
        geo = geometry(raw, fm)
        by_frame: dict[int, list[Detection]] = defaultdict(list)
        for d in oracle_detections(raw, fm):
            by_frame[d.frame_idx].append(d)
        images, labels = root / "images" / raw.split, root / "labels" / raw.split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        spans = tile_spans(geo.width, tiles.width, tiles.overlap) if tiles else None
        for k, src in enumerate(frame_files(data_dir, rid, fm)):
            name = f"{rid}__{k:06d}"
            dets = by_frame.get(k, [])
            if spans is None:
                link_or_copy(src, images / f"{name}.png")
                lines = label_lines(dets, geo.width, geo.height)
                (labels / f"{name}.txt").write_text("".join(f"{x}\n" for x in lines), "utf-8")
                continue
            pixels = read_frame(src)
            for i, span in enumerate(spans):
                Image.fromarray(np.ascontiguousarray(pixels[:, span[0] : span[1]])).save(
                    images / f"{name}__t{i}.png", compress_level=1
                )
                lines = tile_label_lines(dets, span, geo.height)
                (labels / f"{name}__t{i}.txt").write_text("".join(f"{x}\n" for x in lines), "utf-8")
        used.add(raw.split)
    if not used:
        raise StageError("no records to build a YOLO dataset from")
    fallback = next(s for s in SPLITS if s in used)
    spec = {
        "path": str(root.resolve()),
        **{s: f"images/{s if s in used else fallback}" for s in SPLITS},
        "names": CLASS_NAMES,
    }
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return data_yaml


def read_frame(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def training_device() -> str:
    """CUDA device 0, or CPU only when the tests allow it (`runtime.train_on_cuda`)."""
    import torch

    return "0" if train_on_cuda(torch.cuda.is_available()) else "cpu"


def inference_device() -> str:
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def train_kwargs(
    s: YoloSettings,
    *,
    data_yaml: Path,
    smoke: bool,
    seed: int,
    device: str,
    translate: float,
    project: Path,
) -> dict:
    """The arguments of ultralytics `model.train`. Pure, so the tests see them without torch.
    A setting left null is not passed, so ultralytics keeps its default."""
    optional = {"scale": s.scale, "mosaic": s.mosaic}
    return {
        "data": str(data_yaml),
        "epochs": 1 if smoke else s.epochs,
        "imgsz": s.imgsz,
        "batch": s.batch_size,
        "seed": seed,
        "deterministic": True,
        "device": device,
        "translate": translate,
        "project": str(project),
        "name": "run",
        "exist_ok": True,
        "plots": False,
        **{k: v for k, v in optional.items() if v is not None},
    }


class TimeCap:
    """An ultralytics `on_fit_epoch_end` callback: stops training once another epoch, as long as
    the slowest so far, would end more than `hours` after the cap was made (just before
    training). Stopping there keeps last.pt and best.pt; ultralytics `time` would instead stretch
    the run to fill the hours."""

    def __init__(self, hours: float, clock=None):
        import time

        self.clock = clock or time.monotonic
        self.limit = hours * 3600
        self.start = self.last = self.clock()
        self.slowest = 0.0

    def __call__(self, trainer) -> None:
        now = self.clock()
        self.slowest = max(self.slowest, now - self.last)
        self.last = now
        if now - self.start + self.slowest > self.limit:
            print(f"stop: another epoch (~{self.slowest / 60:.0f} min) would pass the time cap")
            trainer.stop = True


def start_weights(s: YoloSettings, data_dir: Path) -> str:
    """What YOLO starts from: an ultralytics name as is, a path under the data dir (not the
    working dir, which on Kaggle is not where the inputs are)."""
    if Path(s.weights).parent == Path("."):
        return s.weights
    path = Path(data_dir) / s.weights
    if not path.exists():
        raise StageError(f"starting weights {path} not found; is their kernel output in inputs?")
    return str(path)


def train_dir(cfg: RunConfig) -> Path:
    """Where ultralytics writes its epochs: in the run dir (Kaggle: the kernel output), so a run
    stopped early still leaves last.pt and results.csv behind."""
    return (run_dir() or Path("runs") / cfg.run_id) / "yolo_train"


# --- commands ------------------------------------------------------------------------------


def train(cfg: RunConfig, data_dir: Path, weights: Path) -> Path:
    from ultralytics import YOLO

    s = yolo_settings(cfg)
    device = training_device()  # refuse before reading any data
    start = start_weights(s, data_dir)  # and before building the dataset
    inputs = load_inputs(data_dir)
    metas, frames = inputs
    ids = chosen(metas, cfg.smoke)
    splits = {metas[rid].split for rid in ids}
    if not {"train", "val"} <= splits:
        raise StageError(f"training needs train and val records, the inputs have {sorted(splits)}")
    geos = [geometry(metas[rid], frames[rid]) for rid in ids]
    # what YOLO's canvas holds: a tile when tiling, else the whole frame
    translate = max(
        shift_fraction(g.band, g.height, min(g.width, s.tiles.width) if s.tiles else g.width)
        for g in geos
    )
    with tempfile.TemporaryDirectory(prefix="rftrace-yolo-") as tmp:
        data_yaml = build_dataset(Path(tmp) / "dataset", data_dir, inputs, ids, s.tiles)
        model = YOLO(start)
        if s.max_hours is not None and not cfg.smoke:
            model.add_callback("on_fit_epoch_end", TimeCap(s.max_hours))
        model.train(
            **train_kwargs(
                s,
                data_yaml=data_yaml,
                smoke=cfg.smoke,
                seed=cfg.seed,
                device=device,
                translate=translate,
                project=train_dir(cfg),
            )
        )
        save_dir = Path(model.trainer.save_dir)
        best = save_dir / "weights" / "best.pt"
        if not best.exists():
            best = save_dir / "weights" / "last.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, weights)
        diag = diagnostics_dir()
        history = save_dir / "results.csv"
        if diag is not None and history.exists():
            shutil.copyfile(history, diag / "detect_train_history.csv")
    print(f"weights -> {weights} (translate {translate:.3f})")
    return weights


def predict_frames(
    model,
    files: Sequence[Path],
    s: YoloSettings,
    device: str,
    width: int,
    conf: float | None = None,
) -> list[tuple]:
    """(xyxy boxes, confidences) per frame, in order, as plain lists, in frame pixels.

    With `s.tiles`, each frame (`width` columns) is cut into its tiles, YOLO sees the tiles, and
    their boxes are joined back (`merge_tile_boxes`). `conf` overrides `s.conf` (AP scoring).
    """
    kw = {"imgsz": s.imgsz, "conf": s.conf if conf is None else conf, "iou": s.iou}
    out = []
    if s.tiles is None:
        for start in range(0, len(files), PREDICT_BATCH):
            batch = [str(p) for p in files[start : start + PREDICT_BATCH]]
            for r in model.predict(batch, device=device, verbose=False, **kw):
                out.append((r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()))
        return out
    parts = predict_tile_parts(model, files, s, device, width, kw["conf"])
    return [merge_tile_boxes(p, s.tiles.merge_y_iou) for p in parts]


def predict_tile_parts(
    model, files: Sequence[Path], s: YoloSettings, device: str, width: int, conf: float
) -> list[list[tuple]]:
    """Per frame, the boxes YOLO finds on each of its tiles, `(x0, xyxy, confidences)`, not
    joined yet (`merge_tile_boxes` joins them)."""
    assert s.tiles is not None
    kw = {"imgsz": s.imgsz, "conf": conf, "iou": s.iou}
    out = []
    spans = tile_spans(width, s.tiles.width, s.tiles.overlap)
    per_batch = max(1, PREDICT_BATCH // len(spans))
    for start in range(0, len(files), per_batch):
        crops = []
        for path in files[start : start + per_batch]:
            pixels = read_frame(path)
            for x0, x1 in spans:  # grey to the 3 channels ultralytics expects
                crops.append(np.repeat(pixels[:, x0:x1, None], 3, axis=2))
        results = model.predict(crops, device=device, verbose=False, **kw)
        for f in range(len(results) // len(spans)):
            parts = []
            for i, (x0, _) in enumerate(spans):
                r = results[f * len(spans) + i]
                parts.append((x0, r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()))
            out.append(parts)
    return out


def predict(cfg: RunConfig, data_dir: Path, weights: Path) -> dict[str, int]:
    from ultralytics import YOLO

    s = yolo_settings(cfg)
    if not weights.exists():
        raise StageError(f"{weights} not found; run `train` first or pass --weights")
    metas, frames = load_inputs(data_dir)
    model, device = YOLO(str(weights)), inference_device()
    out_dir = data_dir / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = chosen(metas, cfg.smoke)
    total = 0
    for rid in ids:
        geo = geometry(metas[rid], frames[rid])
        files = frame_files(data_dir, rid, frames[rid])
        per_frame = predict_frames(model, files, s, device, geo.width)
        detections = [
            d
            for k, (boxes, confs) in enumerate(per_frame)
            for d in to_detections(rid, k, boxes, confs, geo)
        ]
        path = out_dir / f"{rid}.csv"
        tmp = path.with_suffix(".csv.tmp")  # never leave a half-written file behind
        try:
            write_detections(tmp, detections)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        total += len(detections)
    print(f"stage 3 (yolo): {len(ids)} records, {total} detections -> {out_dir}")
    return {"records": len(ids), "detections": total}


def snr_key(snr_db: float) -> int | float:
    return int(snr_db) if float(snr_db).is_integer() else float(snr_db)


def counts_json(c: BoxCounts) -> dict:
    """Found, missed and false boxes, with precision and recall at the kept boxes."""
    return {
        "found": c.found,
        "missed": c.missed,
        "false": c.false,
        "precision": c.found / (c.found + c.false) if c.found + c.false else None,
        "recall": c.found / (c.found + c.missed) if c.found + c.missed else None,
    }


def box_counts(data_dir: Path, inputs: Inputs, ids: Sequence[str]) -> dict:
    """Written detections against the oracle boxes, overall and per SNR."""
    metas, frames = inputs
    total = BoxCounts(0, 0, 0)
    by_snr: dict[int | float, BoxCounts] = defaultdict(lambda: BoxCounts(0, 0, 0))
    for rid in ids:
        path = data_dir / "detections" / f"{rid}.csv"
        if not path.exists():
            raise StageError(f"{path} not found; run `predict` first")
        c = match_record(read_detections(path), oracle_detections(metas[rid], frames[rid]))
        total += c
        if metas[rid].snr_db is not None:
            by_snr[snr_key(metas[rid].snr_db)] += c
    return {
        **counts_json(total),
        "by_snr": {str(k): counts_json(v) for k, v in sorted(by_snr.items())},
    }


def frame_map50(
    model, data_dir: Path, inputs: Inputs, ids: Sequence[str], s: YoloSettings
) -> dict[str, float | int]:
    """AP50 over whole frames: every box above AP_CONF (joined across tiles when tiling) matched
    to the oracle boxes of its frame at IoU >= 0.5 (`rftrace.evaluate.truth.match`).

    Returns `frame_ap50` and `matched` (true pieces some box matched). Tiled, the same boxes are
    also joined with only the boxes at or above `yolo.conf` taking part (`*_join_above_conf`): a
    weak box of a neighbouring tile can widen a true box past IoU 0.5 when it joins it, and the
    difference says how much AP that costs (review of #67)."""
    metas, frames = inputs
    variants = {"": 0.0} if s.tiles is None else {"": 0.0, "_join_above_conf": s.conf}
    scored: dict[str, list[tuple[float, bool]]] = {v: [] for v in variants}
    matched = dict.fromkeys(variants, 0)
    n_true = 0
    device = inference_device()
    for rid in ids:
        geo = geometry(metas[rid], frames[rid])
        files = frame_files(data_dir, rid, frames[rid])
        pieces = true_pieces(metas[rid], frames[rid])
        n_true += len(pieces)
        if s.tiles is None:
            frames_by = {"": predict_frames(model, files, s, device, geo.width, conf=AP_CONF)}
        else:
            parts = predict_tile_parts(model, files, s, device, geo.width, AP_CONF)
            frames_by = {
                v: [merge_tile_boxes(p, s.tiles.merge_y_iou, min_conf) for p in parts]
                for v, min_conf in variants.items()
            }
        for v, per_frame in frames_by.items():
            dets = [
                d
                for k, (boxes, confs) in enumerate(per_frame)
                for d in to_detections(rid, k, boxes, confs, geo)
            ]
            hits = match(dets, pieces)
            scored[v] += [(d.confidence, p is not None) for d, p in zip(dets, hits, strict=True)]
            matched[v] += sum(p is not None for p in hits)  # one detection per piece at most
    out: dict[str, float | int] = {}
    for v in variants:
        out[f"frame_ap50{v}"] = average_precision(scored[v], n_true)
        out[f"matched{v}"] = matched[v]
    return out


def evaluate(cfg: RunConfig, data_dir: Path, weights: Path, split: str) -> dict:
    """`map50` (also via write_metrics) and the stage 3 diagnostics of one split."""
    from ultralytics import YOLO

    s = yolo_settings(cfg)
    if not weights.exists():
        raise StageError(f"{weights} not found; run `train` first or pass --weights")
    inputs = load_inputs(data_dir)
    ids = chosen(inputs[0], cfg.smoke, split)
    if not ids:
        raise StageError(f"no records in split {split!r}")
    counts = box_counts(data_dir, inputs, ids)
    frame = frame_map50(YOLO(str(weights)), data_dir, inputs, ids, s)
    with tempfile.TemporaryDirectory(prefix="rftrace-yolo-") as tmp:
        data_yaml = build_dataset(Path(tmp) / "dataset", data_dir, inputs, ids, s.tiles)
        result = YOLO(str(weights)).val(
            data=str(data_yaml),
            split=split,
            imgsz=s.imgsz,
            batch=s.batch_size,
            iou=s.iou,
            device=inference_device(),
            project=str(Path(tmp) / "val"),
            name="run",
            plots=False,
        )
        box = result.box
        val = {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map_per_class": {
                CLASS_NAMES[i]: float(v) for i, v in enumerate(box.maps) if i in CLASS_NAMES
            },
        }
    # Tiled, ultralytics val scores tiles, not frames: map50 is then the frame-level AP50.
    metrics = {"map50": frame["frame_ap50"] if s.tiles else val["map50"]}
    write_metrics(metrics)
    report = {
        "split": split,
        "n_records": len(ids),
        "map50_source": "frames, rftrace" if s.tiles else "frames, ultralytics val",
        # whole frames, boxes joined across tiles, our matching; tiled, also with only the
        # boxes at or above yolo.conf joining (`*_join_above_conf`, review of #67)
        **frame,
        # ultralytics val: all boxes above its own low confidence; on tiles when tiling
        "val_tiles" if s.tiles else "val": val,
        "kept_boxes": {"conf": s.conf, "iou": s.iou, **counts},  # the written detections
    }
    print(json.dumps(report, indent=2))
    diag = diagnostics_dir()
    if diag is not None:
        (diag / f"detect_{split}.json").write_text(json.dumps(report, indent=2), "utf-8")
    return metrics
