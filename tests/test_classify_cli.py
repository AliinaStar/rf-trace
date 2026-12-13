"""Stage 5 CLI on synthetic frames + tracks built in code (the shared fixtures, #7, are not in yet).

Evaluation needs no torch; train/predict tests skip cleanly when torch is missing (CI).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rftrace.classify import cli
from rftrace.contracts import (
    Box,
    FramesMeta,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    frame_path,
    read_results,
    read_tracks,
    write_frames_meta,
    write_raw_meta,
    write_results,
    write_tracks,
)
from rftrace.detect.oracle import oracle_detections
from rftrace.manifest import metric_problems

H, W = 24, 32
# record_id -> (split, model, snr_db)
RECORDS = {
    "a-train": ("train", "A", 10.0),
    "b-train": ("train", "B", 10.0),
    "a-val": ("val", "A", 5.0),
    "b-val": ("val", "B", 5.0),
    "a-test": ("test", "A", 1.0),
    "b-test": ("test", "B", None),
}

CONFIG = """run_id: 2026-11-15-as-5-cls-test
stage: 5
inputs:
  - rftrace-tracks@v1
  - rftrace-frames@v1
  - rftrace-raw@v1
seed: 0
smoke: {smoke}
classify:
  backend: {backend}
  crop_size: 16
  cnn:
    arch: resnet18
    pretrained: false
    epochs: 2
    batch_size: 4
    lr: 0.001
"""


LSTM_BLOCK = """  lstm:
    hidden: 8
    layers: 1
    max_len: 2
    epochs: 2
    batch_size: 4
    lr: 0.01
"""


def make_config(
    tmp_path: Path,
    backend="vote",
    smoke=False,
    weights=None,
    lstm_weights=None,
    lstm_extra="",
    cnn_extra="",
) -> Path:
    path = tmp_path / "cls.yaml"
    text = CONFIG.format(backend=backend, smoke=str(smoke).lower()) + cnn_extra
    if weights is not None:
        text += f"  weights: {weights}\n"
    if backend == "lstm":
        text += LSTM_BLOCK + lstm_extra
        if lstm_weights is not None:
            text += f"    weights: {lstm_weights}\n"
    path.write_text(text, encoding="utf-8")
    return path


def make_subset(tmp_path: Path) -> Path:
    path = tmp_path / "subset.yaml"
    path.write_text("models:\n  - model: B\n  - model: A\n", encoding="utf-8")
    return path


# Frame geometry: n_fft rows x (frame_duration * FS / hop) columns = H x W pixels.
FS, FC = 1e8, 2.45e9
HOP = 31250
COL = HOP / FS  # s per pixel column
STEP = 0.008  # s between frame starts (10 ms frames, 2 ms overlap)
TRACK_X = (2.0, 18.0)  # left pixel of each track's box in every frame; y 4, 8 x 12 px


def frames_meta(n_frames: int) -> FramesMeta:
    return FramesMeta(
        n_fft=H, hop_length=HOP, window="hann", scale="dB", vmin=-100.0, vmax=-40.0,
        freq_min=FC - FS / 2, freq_max=FC + FS / 2, frame_duration=0.010, frame_overlap=0.002,
        n_frames=n_frames,
    )  # fmt: skip


def true_box(frame_idx: int, x: float, model: str, track: int) -> Box:
    """The labelled box the oracle cuts to pixels x..x+8, rows 4..16 of frame `frame_idx`."""
    t = frame_idx * STEP + x * COL
    f_high = FC + FS / 2 - 4 / H * FS
    return Box(
        t_start=t, t_end=t + 8 * COL, f_low=f_high - 12 / H * FS, f_high=f_high, model=model,
        source_record=f"src-{track}", gt_track_id=0,
    )  # fmt: skip


def make_data(
    root: Path, n_frames: int = 3, models: dict[str, tuple[str, str]] | None = None
) -> Path:
    """raw/*.json (labels + boxes), frames/<rid>/*.png + meta.json and tracks/*.json: two
    tracks of n_frames boxes each, cut from the boxes by the oracle (so they match them).

    Model A draws bright boxes, model B striped ones, so a CNN could tell them apart. `models`
    gives a record one model per track (a 2-drone scene: `labels.model` null).
    """
    rng = np.random.default_rng(0)
    for rid, (split, model, snr) in RECORDS.items():
        per_track = (models or {}).get(rid, (model, model))
        boxes = [
            true_box(i, x, per_track[k], k) for k, x in enumerate(TRACK_X) for i in range(n_frames)
        ]
        raw = RawMeta(
            record_id=rid,
            source="rfuav",
            receiver="usrp",
            sample_rate=FS,
            center_freq=FC,
            duration=1.0,
            snr_db=snr,
            session_id=rid,
            split=split,
            labels=Labels(model=model if len(set(per_track)) == 1 else None, boxes=boxes),
        )
        (root / "raw").mkdir(parents=True, exist_ok=True)
        write_raw_meta(root / "raw" / f"{rid}.json", raw)
        meta = frames_meta(n_frames)
        dets = oracle_detections(raw, meta)
        tracks = []
        for track_id, x in enumerate(TRACK_X):
            own = [d for d in dets if abs(d.x - x) < 0.5 and abs(d.w - 8) < 0.5]
            assert len(own) == n_frames
            tracks.append(
                Track(
                    track_id=track_id,
                    record_id=rid,
                    t_start=own[0].t_start,
                    t_end=own[-1].t_end,
                    n_frames=n_frames,
                    gaps=0,
                    detections=own,
                )
            )
        for i in range(n_frames):
            frame = rng.integers(0, 40, size=(H, W), dtype=np.uint8)
            for x in (2, 18):
                box = frame[4:16, x : x + 8]
                box[:] = 220 if model == "A" else np.where(np.arange(8) % 2, 220, 0)
            path = frame_path(root / "frames", rid, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame, mode="L").save(path)
        write_frames_meta(root / "frames" / rid / "meta.json", meta)
        (root / "tracks").mkdir(parents=True, exist_ok=True)
        write_tracks(root / "tracks" / f"{rid}.json", tracks)
    return root


def args(tmp_path: Path, data: Path, *extra: str) -> list[str]:
    return [
        *extra,
        "--config",
        str(make_config(tmp_path)),
        "--data-dir",
        str(data),
        "--subset",
        str(make_subset(tmp_path)),
        "--weights",
        str(tmp_path / "w" / "cnn.pt"),
    ]


def hand_results(data: Path, preds: dict[str, list[list[str]]]) -> None:
    """results/<rid>.json with these per-detection predictions, one list per track."""
    (data / "results").mkdir(exist_ok=True)
    for rid, per_track in preds.items():
        results = []
        for track_id, p in enumerate(per_track):
            votes = [
                Vote(det_idx=i, frame_idx=i, type_pred=m, type_conf=0.9) for i, m in enumerate(p)
            ]
            top = max(set(p), key=p.count)
            results.append(
                TrackResult(track_id=track_id, type_pred=top, type_conf=0.5, votes=votes)
            )
        write_results(data / "results" / f"{rid}.json", results)


def test_evaluate_without_torch(tmp_path, monkeypatch):
    """Hand-written results: metrics, metric names and diagnostics files."""
    data = make_data(tmp_path / "data")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    preds = {}
    for rid, (_, model, _) in RECORDS.items():
        wrong = "B" if model == "A" else "A"
        # track 0: 2 of 3 votes right (track right); track 1: all wrong
        preds[rid] = [[model, model, wrong], [wrong, wrong, wrong]]
    hand_results(data, preds)

    assert cli.main(args(tmp_path, data, "evaluate")) == 0
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["acc_frame"] == pytest.approx(2 / 6)
    assert metrics["acc_vote"] == pytest.approx(0.5)
    assert metrics["gain_pp"] == pytest.approx((0.5 - 2 / 6) * 100)
    assert metrics["acc_vote_by_snr"] == {"1": 0.5}  # b-test has no SNR
    assert metric_problems("5", {k: v for k, v in metrics.items() if "_by_snr" not in k}) == []
    diag = json.loads((run / "diagnostics" / "classify_test.json").read_text(encoding="utf-8"))
    assert diag["vote"]["labels"] == ["A", "B"] and diag["n_records"] == 2
    assert {"confusion", "accuracy_per_class", "macro_f1"} <= set(diag["frame"])


def test_a_record_with_two_drones_scores_each_track_by_its_own_boxes(tmp_path, monkeypatch):
    """D10: a 2-drone scene has `labels.model` null; each track takes its matched boxes' model."""
    data = make_data(tmp_path / "data", models={"a-test": ("A", "B")})
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    hand_results(data, {"a-test": [["A"] * 3, ["B"] * 3], "b-test": [["B"] * 3, ["A"] * 3]})
    assert cli.main(args(tmp_path, data, "evaluate")) == 0
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["acc_vote_by_snr"] == {"1": 1.0}  # both a-test tracks right, by their own box
    assert metrics["acc_vote"] == pytest.approx(3 / 4)  # b-test track 1 is wrong
    diag = json.loads((run / "diagnostics" / "classify_test.json").read_text(encoding="utf-8"))
    assert diag["n_records"] == 2 and diag["false_tracks"] == 0


def test_a_track_with_no_true_box_is_a_false_track(tmp_path, monkeypatch):
    data = make_data(tmp_path / "data")
    path = data / "tracks" / "b-test.json"
    tracks = read_tracks(path)
    ghost = [d.model_copy(update={"x": 10.0}) for d in tracks[0].detections]  # between the boxes
    write_tracks(path, [*tracks, tracks[0].model_copy(update={"track_id": 2, "detections": ghost})])
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    hand_results(data, {"a-test": [["A"] * 3] * 2, "b-test": [["B"] * 3] * 2 + [["A"] * 3]})
    assert cli.main(args(tmp_path, data, "evaluate")) == 0
    assert json.loads((run / "metrics.json").read_text(encoding="utf-8"))["acc_vote"] == 1.0
    diag = json.loads((run / "diagnostics" / "classify_test.json").read_text(encoding="utf-8"))
    assert diag["false_tracks"] == 1


def test_stage_5_scores_as_the_evaluation_script(tmp_path, monkeypatch):
    """The kernel's numbers and `python -m rftrace.evaluate --stage 5` agree (P2-4)."""
    from rftrace.evaluate.__main__ import main as evaluate_main

    data = make_data(tmp_path / "data", models={"a-test": ("A", "B")})
    hand_results(data, {"a-test": [["A", "B", "A"], ["B"] * 3], "b-test": [["B"] * 3, ["A"] * 3]})
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    assert cli.main(args(tmp_path, data, "evaluate")) == 0
    ours = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    monkeypatch.delenv("RFTRACE_RUN_DIR")
    out = tmp_path / "eval"
    argv = ["--stage", "5", "--data-dir", str(data), "--subset", str(make_subset(tmp_path))]
    assert evaluate_main([*argv, "--out", str(out)]) == 0
    theirs = json.loads((out / "metrics_stage5_test.json").read_text(encoding="utf-8"))
    assert ours == theirs


def test_evaluate_needs_results(tmp_path, capsys):
    data = make_data(tmp_path / "data")
    assert cli.main(args(tmp_path, data, "evaluate")) == 1
    assert "run `predict` first" in capsys.readouterr().err


# --- with torch ----------------------------------------------------------------------------


def test_refuses_to_train_on_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("RFTRACE_ALLOW_CPU_TRAINING", raising=False)
    data = make_data(tmp_path / "data")
    with pytest.raises(SystemExit, match="refusing to train on CPU"):
        cli.main(args(tmp_path, data, "train"))
    assert not (tmp_path / "w").exists()


def test_run_trains_predicts_and_evaluates(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    data = make_data(tmp_path / "data")

    assert cli.main(args(tmp_path, data)) == 0  # no command = run

    assert (tmp_path / "w" / "cnn.pt").exists()
    for rid in RECORDS:
        results = read_results(data / "results" / f"{rid}.json")
        assert [r.track_id for r in results] == [0, 1]
        for r in results:
            assert [v.det_idx for v in r.votes] == [0, 1, 2]
            assert r.type_pred in {"A", "B"} and r.device_pred is None
    assert set(json.loads((run / "metrics.json").read_text(encoding="utf-8"))) >= {
        "acc_frame",
        "acc_vote",
        "gain_pp",
    }
    history = json.loads((run / "diagnostics" / "train_history.json").read_text("utf-8"))
    assert len(history["history"]) == 2 and "val_acc" in history["history"][0]

    # predict is idempotent per record: a second run writes the same bytes
    before = {p.name: p.read_bytes() for p in (data / "results").iterdir()}
    assert cli.main(args(tmp_path, data, "predict")) == 0
    after = {p.name: p.read_bytes() for p in (data / "results").iterdir()}
    assert after == before


# The v2 switches (#120), each under classify.cnn.
V2_CNN = """    schedule: cosine
    class_weights: true
    per_crop_norm: true
    noise_aug:
      low_db: -10
      high_db: 10
      p: 1.0
"""


def test_v2_switches_train_and_the_checkpoint_keeps_them(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    data = make_data(tmp_path / "data")
    argv = args(tmp_path, data)
    argv[argv.index("--config") + 1] = str(make_config(tmp_path, cnn_extra=V2_CNN))
    assert cli.main(argv) == 0

    ckpt = torch.load(tmp_path / "w" / "cnn.pt", weights_only=True)
    assert ckpt["per_crop_norm"] is True and ckpt["schedule"] == "cosine"
    assert ckpt["class_weights"] is True
    assert ckpt["noise_aug"] == {"low_db": -10.0, "high_db": 10.0, "p": 1.0}
    history = json.loads((run / "diagnostics" / "train_history.json").read_text("utf-8"))
    lrs = [row["lr"] for row in history["history"]]
    assert lrs == pytest.approx([1e-3, 5e-4])  # cosine over 2 epochs, stepped per epoch
    info = json.loads((run / "diagnostics" / "weights.json").read_text("utf-8"))
    assert info["per_crop_norm"] is True
    assert set(json.loads((run / "metrics.json").read_text("utf-8"))) >= {"acc_frame", "acc_vote"}


def test_predicting_follows_the_checkpoints_normalisation(tmp_path, monkeypatch):
    """The predicting config has no per_crop_norm; the trained CNN's checkpoint decides."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from rftrace.classify import cnn

    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    data = make_data(tmp_path / "data", n_frames=2)
    argv = args(tmp_path, data, "train")
    argv[argv.index("--config") + 1] = str(make_config(tmp_path, cnn_extra=V2_CNN))
    assert cli.main(argv) == 0

    seen = []
    real = cnn.predict_probs

    def spy(model, crops, batch_size, device, per_crop_norm=False):
        seen.append(per_crop_norm)
        return real(model, crops, batch_size, device, per_crop_norm)

    monkeypatch.setattr(cnn, "predict_probs", spy)
    assert cli.main(args(tmp_path, data, "predict")) == 0  # plain config, v2 weights
    assert seen and all(seen)


def test_a_checkpoint_older_than_per_crop_norm_used_the_global_scale():
    assert cli.per_crop_norm_of({}) is False
    assert cli.per_crop_norm_of({"per_crop_norm": True}) is True


def test_noise_augmentation_reads_one_db_scale(tmp_path):
    data = make_data(tmp_path / "data", n_frames=1)
    assert cli.frames_db_range(data, ["a-train", "b-train"]) == (-100.0, -40.0)
    meta = data / "frames" / "b-train" / "meta.json"
    meta.write_text(meta.read_text("utf-8").replace("-40.0", "-30.0"), encoding="utf-8")
    with pytest.raises(cli.StageError, match="2 dB scales"):
        cli.frames_db_range(data, ["a-train", "b-train"])


def test_predict_refuses_another_crop_size(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    data = make_data(tmp_path / "data")
    weights = tmp_path / "w" / "cnn.pt"
    weights.parent.mkdir()
    torch.save({"state_dict": {}, "classes": ["A", "B"], "crop_size": 32}, weights)
    assert cli.main(args(tmp_path, data, "predict")) == 1
    assert "32 px crops" in capsys.readouterr().err


def test_cli_imports_no_torch():
    """CI installs no torch: the CLI module and the pure parts must import without it."""
    import subprocess
    import sys

    code = (
        "import sys, rftrace.classify.cli, rftrace.classify.metrics;"
        "assert 'torch' not in sys.modules, 'torch imported at module level'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_training_is_seeded(tmp_path, monkeypatch):
    """Same config and seed -> the same weights, initial fc layer included."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    data = make_data(tmp_path / "data", n_frames=2)
    states = []
    for name in ("one", "two"):
        argv = args(tmp_path, data, "train")
        argv[argv.index("--weights") + 1] = str(tmp_path / name / "cnn.pt")
        assert cli.main(argv) == 0
        states.append(torch.load(tmp_path / name / "cnn.pt", weights_only=True)["state_dict"])
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_run_with_weights_in_the_config_predicts_without_training(tmp_path, monkeypatch, capsys):
    """`classify.weights`: an earlier run's CNN, under the data dir, scores new data untrained."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    data = make_data(tmp_path / "data")
    trained = tmp_path / "w" / "cnn.pt"
    assert cli.main(args(tmp_path, data, "train")) == 0
    (data / "weights").mkdir()
    (data / "weights" / "frame_cnn.pt").write_bytes(trained.read_bytes())
    trained.unlink()

    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    monkeypatch.setattr(cli, "train", lambda *a: pytest.fail("trained despite classify.weights"))
    cfg = make_config(tmp_path, weights="weights/frame_cnn.pt")
    argv = ["--config", str(cfg), "--data-dir", str(data), "--subset", str(make_subset(tmp_path))]
    assert cli.main(argv) == 0
    assert all((data / "results" / f"{rid}.json").exists() for rid in RECORDS)
    assert "acc_vote" in json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    info = json.loads((run / "diagnostics" / "weights.json").read_text(encoding="utf-8"))
    assert info["run_id"] == "2026-11-15-as-5-cls-test" and info["classes"] == ["A", "B"]
    assert not (run / "weights").exists() and torch is not None

    assert cli.main(["train", *argv]) == 1  # a predict-only config is never trained
    assert "classify.weights is set" in capsys.readouterr().err


def test_missing_config_weights_are_an_error(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    data = make_data(tmp_path / "data")
    cfg = make_config(tmp_path, weights="weights/frame_cnn.pt")
    argv = ["--config", str(cfg), "--data-dir", str(data), "--subset", str(make_subset(tmp_path))]
    assert cli.main(argv) == 1
    assert "frame_cnn.pt not found" in capsys.readouterr().err


# --- backend lstm (torch) --------------------------------------------------------------------


def lstm_argv(tmp_path: Path, data: Path, *extra: str, **config) -> list[str]:
    return [
        *extra,
        "--config",
        str(make_config(tmp_path, backend="lstm", **config)),
        "--data-dir",
        str(data),
        "--subset",
        str(make_subset(tmp_path)),
    ]


def test_lstm_run_trains_both_and_reports_three_accuracies(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    data = make_data(tmp_path / "data")

    assert cli.main(lstm_argv(tmp_path, data)) == 0

    weights = run / "weights"
    assert sorted(p.name for p in weights.iterdir()) == ["frame_cnn.pt", "track_lstm.pt"]
    for rid in RECORDS:
        for r in read_results(data / "results" / f"{rid}.json"):
            assert [v.det_idx for v in r.votes] == [0, 1, 2]  # the frame CNN still votes
            assert r.type_pred in {"A", "B"} and 0 <= r.type_conf <= 1
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) >= {"acc_frame", "acc_vote", "acc_lstm", "gain_pp"}
    assert metric_problems("5", metrics) == []
    diag = run / "diagnostics"
    assert "lstm" in json.loads((diag / "classify_test.json").read_text(encoding="utf-8"))
    history = json.loads((diag / "lstm_history.json").read_text(encoding="utf-8"))
    assert len(history["history"]) == 2 and "val_track_acc" in history["history"][0]


def test_lstm_learns_on_val_tracks_only(tmp_path, monkeypatch):
    """Review of #73: the CNN fitted the train crops, so the LSTM must not learn on their
    features. It reads the val records, fits on part of each and picks its epoch on the rest."""
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    data = make_data(tmp_path / "data")
    read, real = [], cli.record_steps

    def spy(cnn_model, data_dir, rid, *rest):
        read.append(rid)
        return real(cnn_model, data_dir, rid, *rest)

    monkeypatch.setattr(cli, "record_steps", spy)
    assert cli.main(lstm_argv(tmp_path, data, "train")) == 0  # train: no predict pass
    assert sorted(read) == ["a-val", "b-val"]
    history = json.loads((run / "diagnostics" / "lstm_history.json").read_text(encoding="utf-8"))
    assert history["features_from"] == "val" and history["select_share"] == 0.25
    assert (history["fit_tracks"], history["select_tracks"]) == (2, 2)  # 2 tracks per record


def test_lstm_reads_a_given_cnn_and_keeps_a_copy_next_to_the_lstm(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    data = make_data(tmp_path / "data")
    assert cli.main(args(tmp_path, data, "train")) == 0  # a vote run's CNN
    (data / "weights").mkdir()
    (data / "weights" / "frame_cnn.pt").write_bytes((tmp_path / "w" / "cnn.pt").read_bytes())

    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    monkeypatch.setattr(cli, "train", lambda *a: pytest.fail("trained the CNN despite weights"))
    assert cli.main(lstm_argv(tmp_path, data, weights="weights/frame_cnn.pt")) == 0
    kept = run / "weights"
    assert (kept / "track_lstm.pt").exists()
    assert (kept / "frame_cnn.pt").read_bytes() == (data / "weights" / "frame_cnn.pt").read_bytes()


def test_lstm_with_both_weights_trains_nothing(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    first = tmp_path / "first"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(first))
    data = make_data(tmp_path / "data")
    assert cli.main(lstm_argv(tmp_path, data, "train")) == 0
    (data / "weights").mkdir()
    for name in ("frame_cnn.pt", "track_lstm.pt"):
        (data / "weights" / name).write_bytes((first / "weights" / name).read_bytes())

    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    monkeypatch.setattr(cli, "train", lambda *a: pytest.fail("trained the CNN"))
    monkeypatch.setattr(cli, "train_lstm", lambda *a: pytest.fail("trained the LSTM"))
    given = {"weights": "weights/frame_cnn.pt", "lstm_weights": "weights/track_lstm.pt"}
    assert cli.main(lstm_argv(tmp_path, data, **given)) == 0
    assert "acc_lstm" in json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    info = json.loads((run / "diagnostics" / "lstm_weights.json").read_text(encoding="utf-8"))
    assert info["cell"] == "lstm" and info["max_len"] == 2
    assert cli.main(lstm_argv(tmp_path, data, "train", **given)) == 1
    assert "classify.lstm.weights" in capsys.readouterr().err


REGULARISED = """    use_bandwidth: false
    dropout: 0.3
    weight_decay: 0.0001
    class_weights: true
    select_by: loss
"""


def test_lstm_without_bandwidth_keeps_that_in_its_checkpoint(tmp_path, monkeypatch):
    """#18: the LSTM may be trained without the bandwidth; whoever reuses its weights steps the
    same way, whatever the predicting config says."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    first = tmp_path / "first"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(first))
    data = make_data(tmp_path / "data")
    assert cli.main(lstm_argv(tmp_path, data, "train", lstm_extra=REGULARISED)) == 0
    ckpt = torch.load(first / "weights" / "track_lstm.pt", weights_only=True)
    assert ckpt["use_bandwidth"] is False and ckpt["n_in"] == 512 + 3
    history = json.loads((first / "diagnostics" / "lstm_history.json").read_text("utf-8"))
    assert history["select_by"] == "loss" and "val_track_loss" in history["history"][0]
    assert sum(history["fit_tracks_per_class"].values()) == history["fit_tracks"]

    (data / "weights").mkdir()
    for name in ("frame_cnn.pt", "track_lstm.pt"):
        (data / "weights" / name).write_bytes((first / "weights" / name).read_bytes())
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    given = {"weights": "weights/frame_cnn.pt", "lstm_weights": "weights/track_lstm.pt"}
    assert cli.main(lstm_argv(tmp_path, data, **given)) == 0  # config keeps the default: true
    info = json.loads((run / "diagnostics" / "lstm_weights.json").read_text(encoding="utf-8"))
    assert info["use_bandwidth"] is False


def test_a_checkpoint_older_than_use_bandwidth_read_the_bandwidth():
    assert cli.use_bandwidth_of({}) is True
    assert cli.use_bandwidth_of({"use_bandwidth": False}) is False


def test_lstm_training_is_seeded(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")
    data = make_data(tmp_path / "data")
    states = []
    for name in ("a", "b"):
        monkeypatch.setenv("RFTRACE_RUN_DIR", str(tmp_path / name))
        assert cli.main(lstm_argv(tmp_path, data, "train")) == 0
        ckpt = torch.load(tmp_path / name / "weights" / "track_lstm.pt", weights_only=True)
        states.append(ckpt["state_dict"])
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
