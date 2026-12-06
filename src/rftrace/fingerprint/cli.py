"""Stage 6 CLI: the only part of stage 6 that touches disk.

    python -m rftrace.fingerprint [run|cut|train|predict|evaluate] --config <cfg> --data-dir <dir>

`fingerprint.backend` picks what runs:

- `stub` (`run` only): fills `device_*` from stage 5's `type_*` in `<dir>/results/`. No IQ.
- `cnn1d`: `run` (the default, what the Kaggle kernel calls) = cut -> train -> predict ->
  evaluate. Reads `<dir>/results/` (stage 5), `<dir>/tracks/` (the detections), `<dir>/raw/*.json`
  (split, `labels.model`, `snr_db`) and `<dir>/raw/*.npy` (the IQ); writes `<dir>/results/` back
  with `device_*` filled. Stages 5 and 6 share `results/`, so each file is written to a temporary
  name and renamed: a crash never leaves a half-written result.

**The IQ arrives one archive at a time (D11).** The kernel rebuilds `raw/*.npy` per archive and
runs this CLI after each one. So `cut` turns every record whose `.npy` is there into pieces,
cached in `<dir>/fp_pieces/<record_id>.npz` (with the piece settings and a hash of the record's
tracks). A record whose cache is up to date is skipped **without opening its `.npy`**. Training
needs every record, so while `RFTRACE_IQ_PENDING` (`rftrace.runtime.iq_pending`) says more
archives are coming, `run` stops after `cut`; the call after the last archive trains, predicts
and scores **all** records. Off Kaggle the variable is unset and one call does everything.
`fp_pieces/` is stage 6's scratch, not a stage folder: the kernel does not keep it.

Records: those with results, tracks and `raw/<record_id>.json`; a smoke run takes
`SMOKE_RECORDS` of each split (`rftrace.classify.data.select_records`). Weights go to
`<run dir>/weights/fp_cnn1d.pt` (Kaggle: `RFTRACE_RUN_DIR`) or `runs/<run_id>/weights/`.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from rftrace.classify.data import SPLITS, model_classes, records_of, select_records
from rftrace.config import ConfigError, RunConfig, load_config
from rftrace.contracts import (
    RawMeta,
    Track,
    raw_iq_path,
    read_raw_iq,
    read_raw_meta,
    read_results,
    read_tracks,
    write_results,
)
from rftrace.fingerprint.metrics import LABEL, ScoredTrack, diagnostics, main_metrics
from rftrace.fingerprint.pieces import record_pieces
from rftrace.fingerprint.stub import fingerprint as stub_fingerprint
from rftrace.fingerprint.vote import fill_record
from rftrace.runtime import diagnostics_dir, iq_pending, run_dir, smoke_records, write_metrics

COMMANDS = ("run", "cut", "train", "predict", "evaluate")
DEFAULT_SUBSET = "configs/data_rfuav_subset.yaml"
WEIGHTS_FILE = "fp_cnn1d.pt"
PIECES_DIR = "fp_pieces"


class StageError(Exception):
    """A stage 6 run that cannot go on; the message is for the person running it."""


# --- config and inputs ---------------------------------------------------------------------


def load_stage_config(path: Path) -> RunConfig:
    try:
        cfg = load_config(path)
    except ConfigError as exc:
        raise StageError(str(exc)) from exc
    if cfg.stage != "6" or cfg.fingerprint is None:
        raise StageError(f"{path}: stage is {cfg.stage}, this CLI runs stage 6")
    return cfg


def load_classes(subset: Path) -> list[str]:
    try:
        return model_classes(yaml.safe_load(subset.read_text(encoding="utf-8")) or {})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StageError(f"{subset}: cannot read the model list: {exc}") from exc


def default_weights(cfg: RunConfig) -> Path:
    root = run_dir() or Path("runs") / cfg.run_id
    return root / "weights" / WEIGHTS_FILE


def record_metas(data_dir: Path) -> dict[str, RawMeta]:
    """Metadata of every record with stage 5 results, tracks and a raw `.json`."""
    res_dir, tracks_dir = data_dir / "results", data_dir / "tracks"
    if not res_dir.is_dir():
        raise StageError(f"{res_dir}: no such folder; run stage 5 first")
    if not tracks_dir.is_dir():
        raise StageError(f"{tracks_dir} not found (input rftrace-tracks@vN)")
    metas, no_tracks, no_meta = {}, [], []
    for path in sorted(res_dir.glob("*.json")):
        rid = path.stem
        meta_path = data_dir / "raw" / f"{rid}.json"
        if not (tracks_dir / f"{rid}.json").exists():
            no_tracks.append(rid)
        elif not meta_path.exists():
            no_meta.append(rid)
        else:
            metas[rid] = read_raw_meta(meta_path)
    if no_tracks:
        raise StageError(f"{len(no_tracks)} records have results but no tracks: {no_tracks[:5]}")
    if no_meta:  # e.g. a smoke kernel rebuilds the raw/ of a few records only
        print(f"skip {len(no_meta)} records with results but no raw/<record_id>.json")
    if not metas:
        raise StageError(f"no record in {res_dir} has tracks and a raw/<record_id>.json")
    return metas


# --- the piece cache -----------------------------------------------------------------------


def cache_path(data_dir: Path, record_id: str) -> Path:
    return data_dir / PIECES_DIR / f"{record_id}.npz"


def cache_key(cfg: RunConfig, tracks_file: Path) -> str:
    """What a cache was made from: the piece settings and the exact tracks file."""
    assert cfg.fingerprint is not None and cfg.fingerprint.cnn1d is not None
    s = cfg.fingerprint.cnn1d
    digest = hashlib.sha256(tracks_file.read_bytes()).hexdigest()
    return json.dumps({"piece_len": s.piece_len, "fs_out": s.fs_out, "tracks": digest})


def cache_is_current(path: Path, key: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as npz:
            return str(npz["key"]) == key
    except (OSError, ValueError, KeyError):  # a broken cache is recut
        return False


def write_cache(path: Path, key: str, tracks: list[Track], blocks: list[np.ndarray]) -> None:
    piece_len = blocks[0].shape[1] if blocks else 0
    pieces = np.concatenate(blocks) if blocks else np.zeros((0, piece_len), np.complex64)
    track_ids = np.concatenate(
        [np.full(len(b), t.track_id, dtype=np.int64) for t, b in zip(tracks, blocks, strict=True)]
        or [np.zeros(0, dtype=np.int64)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.savez(f, key=np.array(key), pieces=pieces, track_ids=track_ids)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_cache(path: Path, tracks: list[Track]) -> list[np.ndarray]:
    """The pieces of each track of `tracks`, in order (rows = detections)."""
    with np.load(path, allow_pickle=False) as npz:
        pieces, track_ids = npz["pieces"], npz["track_ids"]
    blocks = []
    for t in tracks:
        block = pieces[track_ids == t.track_id]
        if len(block) != len(t.detections):
            raise StageError(f"{path}: {len(block)} pieces for track {t.track_id}")
        blocks.append(block)
    return blocks


def cut(cfg: RunConfig, data_dir: Path, metas: dict[str, RawMeta]) -> list[str]:
    """Cache the pieces of every record whose IQ is here; return the records still without
    pieces (their IQ is not here). A record with a current cache never has its `.npy` opened."""
    assert cfg.fingerprint is not None and cfg.fingerprint.cnn1d is not None
    done = made = 0
    waiting = []
    for rid, meta in metas.items():
        tracks_file = data_dir / "tracks" / f"{rid}.json"
        key, cache = cache_key(cfg, tracks_file), cache_path(data_dir, rid)
        if cache_is_current(cache, key):
            done += 1
            continue
        npy = raw_iq_path(data_dir, rid)
        if not npy.exists():
            waiting.append(rid)
            continue
        tracks = read_tracks(tracks_file)
        iq = read_raw_iq(npy, mmap=True)
        try:
            blocks = record_pieces(iq, meta, tracks, cfg.fingerprint.cnn1d)
        except ValueError as exc:
            raise StageError(f"{rid}: {exc}") from exc
        write_cache(cache, key, tracks, blocks)
        made += 1
    print(f"pieces: {made} cut, {done} cached, {len(waiting)} without IQ yet")
    return waiting


def split_pieces(
    data_dir: Path, metas: dict[str, RawMeta], ids: list[str], classes: list[str], piece_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """All pieces of the records `ids`, labelled by their recording's `labels.model`."""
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
        for block in read_cache(cache_path(data_dir, rid), tracks):
            xs.append(block)
            ys.append(np.full(len(block), index[model], dtype=np.int64))
    if not xs:
        return np.zeros((0, piece_len), np.complex64), np.zeros(0, np.int64)
    return np.concatenate(xs), np.concatenate(ys)


# --- commands ------------------------------------------------------------------------------


def train(cfg: RunConfig, data_dir: Path, metas, ids: list[str], weights: Path, subset: Path):
    from rftrace.fingerprint import cnn1d  # torch only here

    assert cfg.fingerprint is not None and cfg.fingerprint.cnn1d is not None
    settings = cfg.fingerprint.cnn1d
    device = cnn1d.training_device()  # refuse before reading any data
    classes = load_classes(subset)
    x_tr, y_tr = split_pieces(
        data_dir, metas, records_of(metas, ids, "train"), classes, settings.piece_len
    )
    x_va, y_va = split_pieces(
        data_dir, metas, records_of(metas, ids, "val"), classes, settings.piece_len
    )
    print(f"train pieces {len(x_tr)}, val pieces {len(x_va)}, classes {len(classes)}, {device}")
    pieces_per_class = {
        split: dict(zip(classes, np.bincount(y, minlength=len(classes)).tolist(), strict=True))
        for split, y in (("train", y_tr), ("val", y_va))
    }
    print(f"train pieces per class: {pieces_per_class['train']}")
    if len(x_tr) < 2:
        raise StageError("fewer than 2 training pieces; is the train split in the inputs?")
    cnn1d.torch.manual_seed(cfg.seed)
    result = cnn1d.train_cnn1d(
        cnn1d.build_model(len(classes), settings.width),
        x_tr,
        y_tr,
        x_va,
        y_va,
        epochs=1 if cfg.smoke else settings.epochs,
        batch_size=settings.batch_size,
        lr=settings.lr,
        seed=cfg.seed,
        device=device,
        class_weights=settings.class_weights,
    )
    weights.parent.mkdir(parents=True, exist_ok=True)
    cnn1d.torch.save(
        {
            "state_dict": result.state_dict,
            "classes": classes,
            "piece_len": settings.piece_len,
            "fs_out": settings.fs_out,
            "width": settings.width,
            "best_epoch": result.best_epoch,
            "run_id": cfg.run_id,
        },
        weights,
    )
    print(f"best epoch {result.best_epoch}: {result.history[result.best_epoch - 1]}")
    print(f"weights -> {weights}")
    diag = diagnostics_dir()
    if diag is not None:
        (diag / "fingerprint_train_history.json").write_text(
            json.dumps(
                {
                    "best_epoch": result.best_epoch,
                    "class_weights": settings.class_weights,
                    "pieces_per_class": pieces_per_class,
                    "history": result.history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


PiecePreds = dict[str, dict[int, tuple[str, ...]]]  # record_id -> track_id -> piece answers


def predict(cfg: RunConfig, data_dir: Path, ids: list[str], weights: Path) -> PiecePreds:
    from rftrace.fingerprint import cnn1d

    assert cfg.fingerprint is not None and cfg.fingerprint.cnn1d is not None
    settings = cfg.fingerprint.cnn1d
    if not weights.exists():
        raise StageError(f"{weights} not found; run `train` first or pass --weights")
    ckpt = cnn1d.torch.load(weights, map_location="cpu", weights_only=True)
    if (ckpt["piece_len"], ckpt["fs_out"]) != (settings.piece_len, settings.fs_out):
        raise StageError(
            f"{weights} was trained on pieces of {ckpt['piece_len']} samples at"
            f" {ckpt['fs_out']} Hz, the config says {settings.piece_len} at {settings.fs_out}"
        )
    classes = list(ckpt["classes"])
    model = cnn1d.build_model(len(classes), ckpt["width"])
    model.load_state_dict(ckpt["state_dict"])
    device = cnn1d.inference_device()
    preds: PiecePreds = {}
    for rid in ids:
        tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
        path = data_dir / "results" / f"{rid}.json"
        blocks = read_cache(cache_path(data_dir, rid), tracks)
        probs = [cnn1d.predict_probs(model, b, settings.batch_size, device) for b in blocks]
        try:
            filled = fill_record(read_results(path), tracks, probs, classes)
        except ValueError as exc:
            raise StageError(f"{rid}: {exc}") from exc
        tmp = path.with_suffix(".json.tmp")
        try:
            write_results(tmp, filled)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        preds[rid] = {
            t.track_id: tuple(classes[k] for k in p.argmax(axis=1))
            for t, p in zip(tracks, probs, strict=True)
        }
    print(f"results for {len(preds)} records -> {data_dir / 'results'}")
    return preds


def evaluate(
    cfg: RunConfig,
    data_dir: Path,
    metas: dict[str, RawMeta],
    ids: list[str],
    subset: Path,
    split: str,
    piece_preds: PiecePreds | None = None,
) -> dict:
    """`acc_fp` (also via write_metrics) and the diagnostics of one split, over all `ids`."""
    classes = load_classes(subset)
    piece_preds = piece_preds or {}
    scored = []
    for rid in records_of(metas, ids, split):
        truth = metas[rid].labels.model
        if truth is None:
            print(f"skip {rid}: labels.model is null, no single truth to score against")
            continue
        for r in read_results(data_dir / "results" / f"{rid}.json"):
            if r.device_pred is None:
                raise StageError(f"{rid} track {r.track_id}: no device_pred; run `predict` first")
            pieces = piece_preds.get(rid, {}).get(r.track_id, ())
            scored.append(ScoredTrack(rid, r, truth, metas[rid].snr_db, pieces))
    if not scored:
        raise StageError(f"no scored tracks in split {split!r}")
    metrics = main_metrics(scored)
    print(f"{LABEL}: " + json.dumps({"split": split, **metrics}, default=str))
    write_metrics(metrics)
    diag = diagnostics_dir()
    if diag is not None:
        (diag / f"fingerprint_{split}.json").write_text(
            json.dumps({"split": split, **diagnostics(scored, classes)}, indent=2),
            encoding="utf-8",
        )
    return metrics


def run_cnn1d(args: argparse.Namespace, cfg: RunConfig) -> None:
    data_dir = args.data_dir
    metas = record_metas(data_dir)
    weights = args.weights or default_weights(cfg)
    if args.command in ("run", "cut"):
        waiting = cut(cfg, data_dir, metas)
        pending = iq_pending()
        if args.command == "cut":
            return
        if pending:
            print(f"{pending} archives of IQ still to come: train, predict and score after them")
            return
    else:
        waiting = [rid for rid in metas if not cache_path(data_dir, rid).exists()]
    ids = select_records(metas, cfg.smoke)
    if args.command != "evaluate":
        missing = sorted(set(ids) & set(waiting))
        if missing:
            raise StageError(
                f"{len(missing)} records have neither cached pieces nor raw IQ: {missing[:5]}"
            )
    if args.command in ("run", "train"):
        train(cfg, data_dir, metas, ids, weights, args.subset)
    preds = None
    if args.command in ("run", "predict"):
        preds = predict(cfg, data_dir, ids, weights)
    if args.command in ("run", "evaluate"):
        evaluate(cfg, data_dir, metas, ids, args.subset, args.split, preds)


def run_stub(args: argparse.Namespace, cfg: RunConfig) -> None:
    """Fill `device_*` from `type_*`; a record the stub would not change is skipped."""
    assert cfg.fingerprint is not None
    if args.command != "run":
        raise StageError(f"backend stub has only `run`, not `{args.command}`")
    res_dir = args.data_dir / "results"
    if not res_dir.is_dir():
        raise StageError(f"{res_dir}: no such folder; run stage 5 first")
    paths = {p.stem: p for p in res_dir.glob("*.json")}
    written = skipped = 0
    for rid in smoke_records(paths, cfg.smoke):
        path = paths[rid]
        results = read_results(path)
        filled = stub_fingerprint(results, cfg.fingerprint)
        if filled == results:
            skipped += 1
            continue
        tmp = path.with_name(path.name + ".tmp")
        try:
            write_results(tmp, filled)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        written += 1
    print(f"fingerprint: {written} written, {skipped} skipped (done) -> {res_dir}")


# --- entry point ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m rftrace.fingerprint",
        description="Stage 6: fill device_* in data/results/. Without a command: run.",
    )
    p.add_argument("command", nargs="?", choices=COMMANDS, default="run")
    p.add_argument("--config", type=Path, required=True, help="run config, stage 6")
    p.add_argument("--data-dir", type=Path, required=True, help="data/ folder with results/")
    p.add_argument("--weights", type=Path, help="cnn1d; default: <run dir>/weights/" + WEIGHTS_FILE)
    p.add_argument("--subset", type=Path, default=Path(DEFAULT_SUBSET), help="model list")
    p.add_argument("--split", choices=SPLITS, default="test", help="split to evaluate")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_stage_config(args.config)
    except StageError as exc:
        print(exc, file=sys.stderr)
        return 2
    assert cfg.fingerprint is not None
    if cfg.fingerprint.level != "model":
        msg = f"{args.config}: fingerprint.level {cfg.fingerprint.level!r}"
        print(f"{msg}; RFUAV has no device id, use level: model", file=sys.stderr)
        return 2
    try:
        if cfg.fingerprint.backend == "stub":
            run_stub(args, cfg)
        else:
            run_cnn1d(args, cfg)
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
