"""Stage 5 CLI: the only part of stage 5 that touches disk.

    python -m rftrace.classify [run|train|predict|evaluate] --config <cfg> --data-dir <dir>

`run` (the default, what the Kaggle stage kernel calls) = train -> predict -> evaluate; with
`classify.weights` in the config it skips training and predicts with those weights (e.g. a frame
CNN trained by an earlier run, on data it has never seen: noisy copies, scenes).

Backend `lstm` (#18): the frame CNN still votes on every detection; an LSTM reads each track's
steps (CNN feature + `steps.step_geometry`) and gives `type_pred`. `train` trains the CNN unless
`classify.weights` is set, then the LSTM unless `classify.lstm.weights` is set. The LSTM is saved
as `track_lstm.pt` next to a copy of the CNN it read, so that weights/ alone predicts on other
tracks (tracker output).

The LSTM learns on the CNN's features of the **val** tracks, never the train tracks: the CNN was
fitted on the train crops, so their features are cleaner than any it gives at test, and an LSTM
learning on them would trust them too much (stacking). Each val record's latest-starting tracks
(`lstm.select_share`) are held out to pick the LSTM's epoch (`steps.split_val_tracks`). Limits:
those tracks share recordings with the fitting ones, so the epoch choice is optimistic; and a CNN
trained in the same run chose its own epoch on val.

Reads `<dir>/tracks/<record_id>.json`, `<dir>/frames/<record_id>/<frame_idx:06d>.png` (and
`meta.json`) and `<dir>/raw/<record_id>.json` (split, labels, `snr_db`); writes
`<dir>/results/<record_id>.json`. Weights go to `<run dir>/weights/frame_cnn.pt` (Kaggle:
`RFTRACE_RUN_DIR`, kept in the kernel output) or `runs/<run_id>/weights/` off Kaggle; `--weights`
overrides both that and `classify.weights` (`--lstm-weights` likewise for the LSTM).

Truth: training learns each record's `labels.model` (one drone per training record). `evaluate`
scores each track against its own matched boxes (D10, docs/contracts.md seam 4 -> 5), with
`rftrace.evaluate.scores.scored_tracks`: so a scene with several drones (`labels.model` null)
counts, and a track with no matched box is a false track, counted and not scored.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from rftrace.classify.crops import cut_crop
from rftrace.classify.data import model_classes, records_of, select_records
from rftrace.classify.metrics import ScoredTrack, diagnostics, main_metrics
from rftrace.classify.steps import split_val_tracks, step_geometry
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
LSTM_WEIGHTS_FILE = "track_lstm.pt"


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


def default_lstm_weights(cfg: RunConfig, data_dir: Path) -> Path:
    """`classify.lstm.weights` under the data dir if set, else where `train` saves the LSTM."""
    assert cfg.classify is not None and cfg.classify.lstm is not None
    if cfg.classify.lstm.weights is not None:
        return data_dir / cfg.classify.lstm.weights
    root = run_dir() or Path("runs") / cfg.run_id
    return root / "weights" / LSTM_WEIGHTS_FILE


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


def frames_db_range(data_dir: Path, ids: list[str]) -> tuple[float, float]:
    """The (vmin, vmax) dB scale of the frames of `ids`: one scale, or StageError."""
    scales = set()
    for rid in ids:
        path = data_dir / "frames" / rid / "meta.json"
        if not path.exists():
            raise StageError(f"{path} not found: noise augmentation needs the frames' dB scale")
        meta = read_frames_meta(path)
        scales.add((meta.vmin, meta.vmax))
    if len(scales) != 1:
        raise StageError(f"the train frames have {len(scales)} dB scales {sorted(scales)}, need 1")
    return scales.pop()


# --- commands ------------------------------------------------------------------------------


def train(cfg: RunConfig, data_dir: Path, weights: Path, subset: Path) -> Path:
    from rftrace.classify import cnn  # torch only here

    assert cfg.classify is not None
    device = cnn.training_device()  # refuse before reading any data
    classes = load_classes(subset)
    metas = record_metas(data_dir)
    ids = select_records(metas, cfg.smoke)
    size = cfg.classify.crop_size
    train_ids = records_of(metas, ids, "train")
    x_tr, y_tr = split_crops(data_dir, metas, train_ids, classes, size)
    x_va, y_va = split_crops(data_dir, metas, records_of(metas, ids, "val"), classes, size)
    print(f"train crops {len(x_tr)}, val crops {len(x_va)}, classes {len(classes)}, {device}")
    if len(x_tr) < 2:
        raise StageError("fewer than 2 training crops; is the train split in the inputs?")
    settings = cfg.classify.cnn
    noise_aug = None
    if settings.noise_aug is not None:
        aug = settings.noise_aug
        noise_aug = cnn.NoiseAug(
            aug.low_db, aug.high_db, aug.p, frames_db_range(data_dir, train_ids)
        )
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
        schedule=settings.schedule,
        class_weights=settings.class_weights,
        per_crop_norm=settings.per_crop_norm,
        noise_aug=noise_aug,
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
            **training_switches(settings),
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


def training_switches(settings) -> dict:
    """The v2 switches (#120) a CNN was trained with, kept in its checkpoint: `per_crop_norm`
    decides how predicting feeds it; the rest is for the record."""
    aug = settings.noise_aug
    return {
        "lr": settings.lr,
        "schedule": settings.schedule,
        "class_weights": settings.class_weights,
        "per_crop_norm": settings.per_crop_norm,
        "noise_aug": None if aug is None else aug.model_dump(),
    }


def per_crop_norm_of(ckpt: dict) -> bool:
    """How the CNN wants its crops: the checkpoint says, not the predicting config, so a run
    reusing the weights feeds them as trained. Checkpoints older than the key had no norm."""
    return bool(ckpt.get("per_crop_norm", False))


def predict_record(
    model,
    classes: list[str],
    tracks: list[Track],
    crops: list[np.ndarray],
    batch_size: int,
    device,
    per_crop_norm: bool = False,
) -> list[TrackResult]:
    from rftrace.classify import cnn

    if not tracks:
        return []
    probs = cnn.predict_probs(model, np.concatenate(crops), batch_size, device, per_crop_norm)
    results, start = [], 0
    for track, c in zip(tracks, crops, strict=True):
        part = probs[start : start + len(c)]
        start += len(c)
        results.append(vote_track(track, votes_from_probs(track, part, classes)))
    return results


def load_cnn(cfg: RunConfig, weights: Path, diag_name: str = "weights.json"):
    """The trained frame CNN of `weights` (CPU), its classes and whether it reads crops over
    their own median and std (`per_crop_norm_of`); StageError if it does not fit."""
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
        info["per_crop_norm"] = per_crop_norm_of(ckpt)
        (diag / diag_name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    model = cnn.build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model, classes, per_crop_norm_of(ckpt)


def write_record_results(out_dir: Path, rid: str, results: list[TrackResult]) -> Path:
    path = out_dir / f"{rid}.json"
    tmp = path.with_suffix(".json.tmp")  # never leave a half-written result behind
    try:
        write_results(tmp, results)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def predict(cfg: RunConfig, data_dir: Path, weights: Path) -> list[Path]:
    from rftrace.classify import cnn

    assert cfg.classify is not None
    model, classes, per_crop_norm = load_cnn(cfg, weights)
    device = cnn.inference_device()
    metas = record_metas(data_dir)
    out_dir = data_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rid in select_records(metas, cfg.smoke):
        tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
        crops = track_crops(data_dir, rid, tracks, cfg.classify.crop_size)
        results = predict_record(
            model, classes, tracks, crops, cfg.classify.cnn.batch_size, device, per_crop_norm
        )
        written.append(write_record_results(out_dir, rid, results))
    print(f"results for {len(written)} records -> {out_dir}")
    return written


# --- backend lstm --------------------------------------------------------------------------


def record_steps(
    cnn_model,
    data_dir: Path,
    rid: str,
    meta: RawMeta,
    size: int,
    batch_size: int,
    device,
    use_bandwidth: bool = True,
    per_crop_norm: bool = False,
) -> list[tuple[Track, np.ndarray, np.ndarray]]:
    """Per track of the record: the track, its steps (CNN feature + geometry, (n, 516), or
    (n, 515) without the bandwidth) and the CNN's class probabilities per detection
    (n, n_classes). One CNN pass per record."""
    from rftrace.classify import cnn

    tracks = read_tracks(data_dir / "tracks" / f"{rid}.json")
    if not tracks:
        return []
    crops = track_crops(data_dir, rid, tracks, size)
    feats, probs = cnn.features_and_probs(
        cnn_model, np.concatenate(crops), batch_size, device, per_crop_norm
    )
    out, start = [], 0
    for track, c in zip(tracks, crops, strict=True):
        end = start + len(c)
        geometry = step_geometry(track, meta.sample_rate, use_bandwidth)
        steps = np.concatenate([feats[start:end], geometry], axis=1)
        out.append((track, steps, probs[start:end]))
        start = end
    return out


def labelled_steps(
    cnn_model,
    data_dir: Path,
    metas: dict[str, RawMeta],
    ids: list[str],
    classes: list[str],
    size: int,
    batch_size: int,
    device,
    share: float,
    use_bandwidth: bool = True,
    per_crop_norm: bool = False,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray], np.ndarray]:
    """The steps of every track of the (val) records `ids`, labelled by the recording's model
    and split per record by `steps.split_val_tracks`: (fit, y_fit, select, y_select)."""
    index = {name: i for i, name in enumerate(classes)}
    fit, y_fit, select, y_select = [], [], [], []
    for rid in ids:
        model = metas[rid].labels.model
        if model is None:
            print(f"skip {rid}: labels.model is null (no single drone to learn)")
            continue
        if model not in index:
            raise StageError(f"{rid}: labels.model {model!r} is not in the CNN's classes")
        per_track = record_steps(
            cnn_model,
            data_dir,
            rid,
            metas[rid],
            size,
            batch_size,
            device,
            use_bandwidth,
            per_crop_norm,
        )
        starts = [track.detections[0].t_start for track, _, _ in per_track]
        fit_idx, select_idx = split_val_tracks(starts, share)
        fit += [per_track[i][1] for i in fit_idx]
        y_fit += [index[model]] * len(fit_idx)
        select += [per_track[i][1] for i in select_idx]
        y_select += [index[model]] * len(select_idx)
    as_labels = lambda ys: np.asarray(ys, dtype=np.int64)  # noqa: E731
    return fit, as_labels(y_fit), select, as_labels(y_select)


def train_lstm(cfg: RunConfig, data_dir: Path, weights: Path, lstm_weights: Path) -> Path:
    from rftrace.classify import cnn, lstm

    assert cfg.classify is not None and cfg.classify.lstm is not None
    settings = cfg.classify.lstm
    device = cnn.training_device()  # refuse before reading any data
    cnn_model, classes, per_crop_norm = load_cnn(cfg, weights, diag_name="cnn_weights.json")
    metas = record_metas(data_dir)
    ids = select_records(metas, cfg.smoke)
    size, cnn_batch = cfg.classify.crop_size, cfg.classify.cnn.batch_size
    # Val only: the CNN never trained on these crops, so their features are as clean as on test.
    tr, y_tr, va, y_va = labelled_steps(
        cnn_model,
        data_dir,
        metas,
        records_of(metas, ids, "val"),
        classes,
        size,
        cnn_batch,
        device,
        settings.select_share,
        settings.use_bandwidth,
        per_crop_norm,
    )
    print(
        f"lstm on val tracks: fit {len(tr)}, select {len(va)}, cell {cfg.classify.cell}, {device}"
    )
    if not tr:
        raise StageError("no val tracks for the LSTM to learn on; is the val split in the inputs?")
    fit_counts = np.bincount(y_tr, minlength=len(classes))
    per_class = zip(classes, fit_counts, strict=True)
    print("fit tracks per class: " + ", ".join(f"{c} {n}" for c, n in per_class))
    n_in = tr[0].shape[1]
    lstm.torch.manual_seed(cfg.seed)
    model = lstm.TrackLstm(
        cfg.classify.cell or "lstm",
        n_in,
        settings.hidden,
        settings.layers,
        len(classes),
        dropout=settings.dropout,
    )
    result = lstm.train_lstm(
        model,
        tr,
        y_tr,
        va,
        y_va,
        max_len=settings.max_len,
        epochs=1 if cfg.smoke else settings.epochs,
        batch_size=settings.batch_size,
        lr=settings.lr,
        seed=cfg.seed,
        device=device,
        weight_decay=settings.weight_decay,
        class_weights=settings.class_weights,
        select_by=settings.select_by,
    )
    lstm_weights.parent.mkdir(parents=True, exist_ok=True)
    data = {  # how the LSTM's training features were made, for the journal entry
        "features_from": "val",
        "fit_tracks": len(tr),
        "select_tracks": len(va),
        "select_share": settings.select_share,
        "fit_tracks_per_class": dict(zip(classes, fit_counts.tolist(), strict=True)),
        "use_bandwidth": settings.use_bandwidth,
        "dropout": settings.dropout,
        "weight_decay": settings.weight_decay,
        "class_weights": settings.class_weights,
        "select_by": settings.select_by,
    }
    lstm.torch.save(
        {
            "state_dict": result.state_dict,
            "classes": classes,
            "cell": cfg.classify.cell or "lstm",
            "n_in": n_in,
            "hidden": settings.hidden,
            "layers": settings.layers,
            "max_len": settings.max_len,
            "best_epoch": result.best_epoch,
            "run_id": cfg.run_id,
            **data,
        },
        lstm_weights,
    )
    copy = lstm_weights.parent / WEIGHTS_FILE  # the CNN this LSTM read, next to it
    if weights.resolve() != copy.resolve():
        shutil.copy2(weights, copy)
    print(f"best epoch {result.best_epoch}: {result.history[result.best_epoch - 1]}")
    print(f"lstm weights -> {lstm_weights} (frame CNN copied next to it)")
    diag = diagnostics_dir()
    if diag is not None:
        (diag / "lstm_history.json").write_text(
            json.dumps(
                {**data, "best_epoch": result.best_epoch, "history": result.history}, indent=2
            ),
            encoding="utf-8",
        )
    return lstm_weights


def load_lstm(lstm_weights: Path, classes: list[str]):
    from rftrace.classify import lstm

    if not lstm_weights.exists():
        raise StageError(f"{lstm_weights} not found; run `train` first or pass --lstm-weights")
    ckpt = lstm.torch.load(lstm_weights, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != classes:
        raise StageError(
            f"{lstm_weights} names {list(ckpt['classes'])}, the frame CNN names {classes}"
        )
    print(
        f"lstm weights {lstm_weights}: run {ckpt.get('run_id')},"
        f" best epoch {ckpt.get('best_epoch')}"
    )
    diag = diagnostics_dir()
    if diag is not None:
        keys = ("run_id", "best_epoch", "cell", "hidden", "layers", "max_len", "classes")
        info = {k: ckpt.get(k) for k in keys}
        info["use_bandwidth"] = use_bandwidth_of(ckpt)
        (diag / "lstm_weights.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    model = lstm.TrackLstm(ckpt["cell"], ckpt["n_in"], ckpt["hidden"], ckpt["layers"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    return model, int(ckpt["max_len"]), use_bandwidth_of(ckpt)


def use_bandwidth_of(ckpt: dict) -> bool:
    """Whether the LSTM read the bandwidth: the checkpoint says, not the predicting config, so
    a run reusing the weights steps the same way. Checkpoints older than the key had it."""
    return bool(ckpt.get("use_bandwidth", True))


def predict_lstm(cfg: RunConfig, data_dir: Path, weights: Path, lstm_weights: Path) -> list[Path]:
    """Results whose `votes` come from the frame CNN and `type_pred` from the LSTM."""
    from rftrace.classify import cnn, lstm

    assert cfg.classify is not None and cfg.classify.lstm is not None
    cnn_model, classes, per_crop_norm = load_cnn(cfg, weights)
    model, max_len, use_bandwidth = load_lstm(lstm_weights, classes)
    device = cnn.inference_device()
    metas = record_metas(data_dir)
    out_dir = data_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    size, cnn_batch = cfg.classify.crop_size, cfg.classify.cnn.batch_size
    written = []
    for rid in select_records(metas, cfg.smoke):
        per_track = record_steps(
            cnn_model,
            data_dir,
            rid,
            metas[rid],
            size,
            cnn_batch,
            device,
            use_bandwidth,
            per_crop_norm,
        )
        results = []
        if per_track:
            seqs = [steps for _, steps, _ in per_track]
            track_probs = lstm.predict_tracks(
                model, seqs, max_len, cfg.classify.lstm.batch_size, device
            )
            for (track, _, probs), row in zip(per_track, track_probs, strict=True):
                votes = votes_from_probs(track, probs, classes)
                k = int(np.argmax(row))
                results.append(
                    TrackResult(
                        track_id=track.track_id,
                        type_pred=classes[k],
                        type_conf=float(np.clip(row[k], 0.0, 1.0)),
                        votes=votes,
                        fingerprint_level="model",
                    )
                )
        written.append(write_record_results(out_dir, rid, results))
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
    backend = cfg.classify.backend if cfg.classify else "vote"
    metrics = main_metrics(scored, backend)
    print(json.dumps({"split": split, **metrics}, indent=2, default=str))
    write_metrics(metrics)
    diag = diagnostics_dir()
    if diag is not None:
        (diag / f"classify_{split}.json").write_text(
            json.dumps(
                {
                    "split": split,
                    **diagnostics(scored, classes, backend),
                    "false_tracks": false_tracks,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return metrics


# --- entry point ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m rftrace.classify",
        description="Stage 5: frame CNN + vote or LSTM. Without a command: train, predict,"
        " evaluate.",
    )
    p.add_argument("command", nargs="?", choices=COMMANDS, default="run")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument(
        "--weights",
        type=Path,
        help=f"default: classify.weights under --data-dir, else <run dir>/weights/{WEIGHTS_FILE}",
    )
    p.add_argument(
        "--lstm-weights",
        type=Path,
        help=(
            "backend lstm; default: classify.lstm.weights under --data-dir, else"
            f" <run dir>/weights/{LSTM_WEIGHTS_FILE}"
        ),
    )
    p.add_argument("--subset", type=Path, default=Path(DEFAULT_SUBSET), help="model list")
    p.add_argument("--split", choices=SPLITS, default="test", help="split to evaluate")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_stage_config(args.config)
        assert cfg.classify is not None
        is_lstm = cfg.classify.backend == "lstm"
        given = cfg.classify.weights is not None
        given_lstm = (
            is_lstm and cfg.classify.lstm is not None and cfg.classify.lstm.weights is not None
        )
        if args.command == "train" and given and (given_lstm or not is_lstm):
            also = " (and so is classify.lstm.weights)" if is_lstm else ""
            raise StageError(
                f"{args.config}: classify.weights is set{also}, the config predicts with trained"
                " weights; drop it to train"
            )
        weights = args.weights or default_weights(cfg, args.data_dir)
        lstm_weights = (
            (args.lstm_weights or default_lstm_weights(cfg, args.data_dir)) if is_lstm else None
        )
        if args.command in ("train", "run"):
            if not given:
                train(cfg, args.data_dir, weights, args.subset)
            if lstm_weights is not None and not given_lstm:
                train_lstm(cfg, args.data_dir, weights, lstm_weights)
        if args.command in ("run", "predict"):
            if lstm_weights is not None:
                predict_lstm(cfg, args.data_dir, weights, lstm_weights)
            else:
                predict(cfg, args.data_dir, weights)
        if args.command in ("run", "evaluate"):
            evaluate(cfg, args.data_dir, args.subset, args.split)
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
