"""Stage 5 CLI: the only part of stage 5 that touches disk.

    python -m rftrace.classify [run|train|predict|evaluate] --config <cfg> --data-dir <dir>

`run` (the default, what the Kaggle stage kernel calls) = train -> predict -> evaluate; with
`classify.weights` in the config it skips training and predicts with those weights (e.g. a frame
CNN trained by an earlier run, on data it has never seen: noisy copies, scenes).

Reads `<dir>/tracks/<record_id>.json`, `<dir>/frames/<record_id>/<frame_idx:06d>.png` (and
`meta.json`) and `<dir>/raw/<record_id>.json` (split, labels, `snr_db`); writes
`<dir>/results/<record_id>.json`. Weights go to `<run dir>/weights/frame_cnn.pt` (Kaggle:
`RFTRACE_RUN_DIR`, kept in the kernel output) or `runs/<run_id>/weights/` off Kaggle; `--weights`
overrides both that and `classify.weights`.

Truth: training learns each record's `labels.model` (one drone per training record). `evaluate`
scores each track against its own matched boxes (D10, docs/contracts.md seam 4 -> 5), with
`rftrace.evaluate.scores.scored_tracks`: so a scene with several drones (`labels.model` null)
counts, and a track with no matched box is a false track, counted and not scored.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from rftrace.classify.crops import cut_crop
from rftrace.classify.data import model_classes, records_of, select_records
from rftrace.classify.metrics import ScoredTrack, diagnostics, main_metrics
from rftrace.classify.vote import vote_track, votes_from_probs
from rftrace.config import ConfigError, RunConfig, load_config
from rftrace.contracts import (
    RawMeta,
    Track,
    TrackResult,
    frame_path,
    read_frames_meta,
    read_raw_meta,
    read_results,
    read_tracks,
    write_results,
)
from rftrace.evaluate.scores import scored_tracks
from rftrace.evaluate.truth import TruePiece, true_pieces
from rftrace.runtime import SPLITS, diagnostics_dir, run_dir, write_metrics

COMMANDS = ("run", "train", "predict", "evaluate")
DEFAULT_SUBSET = "configs/data_rfuav_subset.yaml"
WEIGHTS_FILE = "frame_cnn.pt"


class StageError(Exception):
    """A stage 5 run that cannot go on; the message is for the person running it."""


# --- config and inputs ---------------------------------------------------------------------


def load_stage_config(path: Path) -> RunConfig:
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        raise StageError(str(exc)) from exc
    if cfg.stage != "5" or cfg.classify is None:
        raise StageError(f"{path}: stage {cfg.stage}, rftrace.classify runs stage 5 only")
    if cfg.classify.backend == "lstm":
        raise StageError(
            f"{path}: classify.backend lstm is not implemented in P1 (it is Phase 2);"
            " use backend: vote"
        )
    return cfg


def load_classes(subset: Path) -> list[str]:
    try:
        return model_classes(yaml.safe_load(subset.read_text(encoding="utf-8")) or {})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StageError(f"{subset}: cannot read the model list: {exc}") from exc


def default_weights(cfg: RunConfig, data_dir: Path) -> Path:
    """`classify.weights` under the data dir if set, else where `train` saves them."""
    assert cfg.classify is not None
    if cfg.classify.weights is not None:
        return data_dir / cfg.classify.weights
    root = run_dir() or Path("runs") / cfg.run_id
    return root / "weights" / WEIGHTS_FILE


def record_metas(data_dir: Path) -> dict[str, RawMeta]:
    """Metadata of every record that has tracks; the raw `.json` must exist for each."""
    tracks_dir = data_dir / "tracks"
    if not tracks_dir.is_dir():
        raise StageError(f"{tracks_dir} not found (input rftrace-tracks@vN)")
    metas = {}
    for path in sorted(tracks_dir.glob("*.json")):
        meta_path = data_dir / "raw" / f"{path.stem}.json"
        if not meta_path.exists():
            raise StageError(f"{meta_path} not found: stage 5 reads split and labels from raw/")
        metas[path.stem] = read_raw_meta(meta_path)
    if not metas:
        raise StageError(f"no tracks in {tracks_dir}")
    return metas


def read_frame(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        if img.mode != "L":
            raise StageError(f"{path}: frame mode {img.mode}, expected 8-bit grey (L)")
        return np.asarray(img, dtype=np.uint8)


def track_crops(data_dir: Path, record_id: str, tracks: list[Track], size: int) -> list[np.ndarray]:
    """uint8 (n_detections, size, size) per track; each frame file is opened once."""
    frames: dict[int, np.ndarray] = {}
    out = []
    for track in tracks:
        crops = []
        for det in track.detections:
            if det.frame_idx not in frames:
                frames[det.frame_idx] = read_frame(
                    frame_path(data_dir / "frames", record_id, det.frame_idx)
                )
            crops.append(cut_crop(frames[det.frame_idx], det, size))
        out.append(np.stack(crops))
    return out


def split_crops(
    data_dir: Path,
    metas: dict[str, RawMeta],
    ids: list[str],
    classes: list[str],
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """All crops of the records `ids`, labelled by their recording's `labels.model`."""
    index = {name: i for i, name in enumerate(classes)}
    xs, ys = [], []
    for rid in ids:
        model = metas[rid].labels.model
        if model is None:
            print(f"skip {rid}: labels.model is null (no single drone to learn)")
            continue
        if model not in index:
            raise StageError(f"{rid}: labels.model {model!r} is not in the subset's models")
        tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
        for crops in track_crops(data_dir, rid, tracks, size):
            xs.append(crops)
            ys.append(np.full(len(crops), index[model], dtype=np.int64))
    if not xs:
        return np.zeros((0, size, size), dtype=np.uint8), np.zeros(0, dtype=np.int64)
    return np.concatenate(xs), np.concatenate(ys)


# --- commands ------------------------------------------------------------------------------


def train(cfg: RunConfig, data_dir: Path, weights: Path, subset: Path) -> Path:
    from rftrace.classify import cnn  # torch only here

    assert cfg.classify is not None
    device = cnn.training_device()  # refuse before reading any data
    classes = load_classes(subset)
    metas = record_metas(data_dir)
    ids = select_records(metas, cfg.smoke)
    size = cfg.classify.crop_size
    x_tr, y_tr = split_crops(data_dir, metas, records_of(metas, ids, "train"), classes, size)
    x_va, y_va = split_crops(data_dir, metas, records_of(metas, ids, "val"), classes, size)
    print(f"train crops {len(x_tr)}, val crops {len(x_va)}, classes {len(classes)}, {device}")
    if len(x_tr) < 2:
        raise StageError("fewer than 2 training crops; is the train split in the inputs?")
    settings = cfg.classify.cnn
    cnn.torch.manual_seed(cfg.seed)  # the initial weights (fc, or all without pretrained) too
    result = cnn.train_cnn(
        cnn.build_model(len(classes), settings.pretrained),
        x_tr,
        y_tr,
        x_va,
        y_va,
        epochs=1 if cfg.smoke else settings.epochs,
        batch_size=settings.batch_size,
        lr=settings.lr,
        seed=cfg.seed,
        device=device,
    )
    weights.parent.mkdir(parents=True, exist_ok=True)
    cnn.torch.save(
        {
            "state_dict": result.state_dict,
            "classes": classes,
            "crop_size": size,
            "arch": settings.arch,
            "best_epoch": result.best_epoch,
            "run_id": cfg.run_id,
        },
        weights,
    )
    print(f"best epoch {result.best_epoch}: {result.history[result.best_epoch - 1]}")
    print(f"weights -> {weights}")
    diag = diagnostics_dir()
    if diag is not None:
        (diag / "train_history.json").write_text(
            json.dumps({"best_epoch": result.best_epoch, "history": result.history}, indent=2),
            encoding="utf-8",
        )
    return weights


def predict_record(
    model, classes: list[str], tracks: list[Track], crops: list[np.ndarray], batch_size: int, device
) -> list[TrackResult]:
    from rftrace.classify import cnn

    if not tracks:
        return []
    probs = cnn.predict_probs(model, np.concatenate(crops), batch_size, device)
    results, start = [], 0
    for track, c in zip(tracks, crops, strict=True):
        part = probs[start : start + len(c)]
        start += len(c)
        results.append(vote_track(track, votes_from_probs(track, part, classes)))
    return results


def predict(cfg: RunConfig, data_dir: Path, weights: Path) -> list[Path]:
    from rftrace.classify import cnn

    assert cfg.classify is not None
    if not weights.exists():
        raise StageError(f"{weights} not found; run `train` first or pass --weights")
    ckpt = cnn.torch.load(weights, map_location="cpu", weights_only=True)
    if ckpt["crop_size"] != cfg.classify.crop_size:
        raise StageError(
            f"{weights} was trained on {ckpt['crop_size']} px crops,"
            f" the config says {cfg.classify.crop_size}"
        )
    classes = list(ckpt["classes"])
    print(f"weights {weights}: run {ckpt.get('run_id')}, best epoch {ckpt.get('best_epoch')}")
    diag = diagnostics_dir()
    if diag is not None:  # which trained CNN made these results, for a run that did not train it
        info = {k: ckpt.get(k) for k in ("run_id", "best_epoch", "arch", "crop_size", "classes")}
        (diag / "weights.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    model = cnn.build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    device = cnn.inference_device()
    metas = record_metas(data_dir)
    out_dir = data_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rid in select_records(metas, cfg.smoke):
        tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
        crops = track_crops(data_dir, rid, tracks, cfg.classify.crop_size)
        results = predict_record(model, classes, tracks, crops, cfg.classify.cnn.batch_size, device)
        path = out_dir / f"{rid}.json"
        tmp = path.with_suffix(".json.tmp")  # never leave a half-written result behind
        try:
            write_results(tmp, results)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        written.append(path)
    print(f"results for {len(written)} records -> {out_dir}")
    return written


def record_truth(data_dir: Path, meta: RawMeta) -> list[TruePiece]:
    """The labelled boxes of a record cut to its frames, as the oracle cuts them (D10)."""
    path = data_dir / "frames" / meta.record_id / "meta.json"
    if not path.exists():
        raise StageError(f"{path} not found: the true boxes are cut to the frames it describes")
    return true_pieces(meta, read_frames_meta(path))


def evaluate(cfg: RunConfig, data_dir: Path, subset: Path, split: str) -> dict:
    """Main metrics (also via write_metrics) and the diagnostics of one split; each track is
    scored against its matched boxes (D10)."""
    classes = load_classes(subset)
    metas = record_metas(data_dir)
    scored: list[ScoredTrack] = []
    false_tracks = 0
    for rid in records_of(metas, select_records(metas, cfg.smoke), split):
        path = data_dir / "results" / f"{rid}.json"
        if not path.exists():
            raise StageError(f"{path} not found; run `predict` first")
        tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
        pieces = record_truth(data_dir, metas[rid])
        try:
            s, f = scored_tracks(rid, tracks, read_results(path), pieces, metas[rid].snr_db)
        except ValueError as exc:
            raise StageError(str(exc)) from exc
        scored += s
        false_tracks += f
    if not scored:
        raise StageError(f"no scored tracks in split {split!r} ({false_tracks} false tracks)")
    metrics = main_metrics(scored)
    print(json.dumps({"split": split, **metrics}, indent=2, default=str))
    write_metrics(metrics)
    diag = diagnostics_dir()
    if diag is not None:
        (diag / f"classify_{split}.json").write_text(
            json.dumps(
                {"split": split, **diagnostics(scored, classes), "false_tracks": false_tracks},
                indent=2,
            ),
            encoding="utf-8",
        )
    return metrics


# --- entry point ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m rftrace.classify",
        description="Stage 5: frame CNN + vote. Without a command: train, predict, evaluate.",
    )
    p.add_argument("command", nargs="?", choices=COMMANDS, default="run")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument(
        "--weights",
        type=Path,
        help=f"default: classify.weights under --data-dir, else <run dir>/weights/{WEIGHTS_FILE}",
    )
    p.add_argument("--subset", type=Path, default=Path(DEFAULT_SUBSET), help="model list")
    p.add_argument("--split", choices=SPLITS, default="test", help="split to evaluate")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_stage_config(args.config)
        assert cfg.classify is not None
        given = cfg.classify.weights is not None
        if args.command == "train" and given:
            raise StageError(
                f"{args.config}: classify.weights is set, the config predicts with trained"
                " weights; drop it to train"
            )
        weights = args.weights or default_weights(cfg, args.data_dir)
        if args.command == "train" or (args.command == "run" and not given):
            train(cfg, args.data_dir, weights, args.subset)
        if args.command in ("run", "predict"):
            predict(cfg, args.data_dir, weights)
        if args.command in ("run", "evaluate"):
            evaluate(cfg, args.data_dir, args.subset, args.split)
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
