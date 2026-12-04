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
    Detection,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    frame_path,
    read_results,
    write_raw_meta,
    write_results,
    write_tracks,
)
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
    tmp_path: Path, backend="vote", smoke=False, weights=None, lstm_weights=None
) -> Path:
    path = tmp_path / "cls.yaml"
    text = CONFIG.format(backend=backend, smoke=str(smoke).lower())
    if weights is not None:
        text += f"  weights: {weights}\n"
    if backend == "lstm":
        text += LSTM_BLOCK
        if lstm_weights is not None:
            text += f"    weights: {lstm_weights}\n"
    path.write_text(text, encoding="utf-8")
    return path


def make_subset(tmp_path: Path) -> Path:
    path = tmp_path / "subset.yaml"
    path.write_text("models:\n  - model: B\n  - model: A\n", encoding="utf-8")
    return path


def detection(rid: str, frame_idx: int, x: float) -> Detection:
    t = frame_idx * 0.008
    return Detection(
        record_id=rid,
        frame_idx=frame_idx,
        t_start=t,
        t_end=t + 0.002,
        f_low=2.40e9 + x * 1e5,
        f_high=2.41e9 + x * 1e5,
        x=x,
        y=4.0,
        w=8.0,
        h=12.0,
        confidence=1.0,
    )


def make_data(root: Path, n_frames: int = 3) -> Path:
    """raw/*.json, frames/<rid>/*.png and tracks/*.json: two tracks of n_frames boxes each.

    Model A draws bright boxes, model B striped ones, so a CNN could tell them apart.
    """
    rng = np.random.default_rng(0)
    for rid, (split, model, snr) in RECORDS.items():
        (root / "raw").mkdir(parents=True, exist_ok=True)
        write_raw_meta(
            root / "raw" / f"{rid}.json",
            RawMeta(
                record_id=rid,
                source="rfuav",
                receiver="usrp",
                sample_rate=1e8,
                center_freq=2.45e9,
                duration=1.0,
                snr_db=snr,
                session_id=rid,
                split=split,
                labels=Labels(model=model),
            ),
        )
        tracks = []
        for track_id, x in enumerate((2.0, 18.0)):
            dets = [detection(rid, i, x) for i in range(n_frames)]
            tracks.append(
                Track(
                    track_id=track_id,
                    record_id=rid,
                    t_start=dets[0].t_start,
                    t_end=dets[-1].t_end,
                    n_frames=n_frames,
                    gaps=0,
                    detections=dets,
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


def test_evaluate_without_torch(tmp_path, monkeypatch):
    """Hand-written results: metrics, metric names and diagnostics files."""
    data = make_data(tmp_path / "data")
    run = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(run))
    (data / "results").mkdir()
    for rid, (_, model, _) in RECORDS.items():
        wrong = "B" if model == "A" else "A"
        # track 0: 2 of 3 votes right (track right); track 1: all wrong
        preds = [[model, model, wrong], [wrong, wrong, wrong]]
        results = []
        for track_id, p in enumerate(preds):
            votes = [
                Vote(det_idx=i, frame_idx=i, type_pred=m, type_conf=0.9) for i, m in enumerate(p)
            ]
            top = max(set(p), key=p.count)
            results.append(
                TrackResult(track_id=track_id, type_pred=top, type_conf=0.5, votes=votes)
            )
        write_results(data / "results" / f"{rid}.json", results)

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
