"""Stage 6 `cnn1d` CLI on synthetic IQ built in code: two models, two records per split.

Class A is a steady tone, class B a chirp, both inside their boxes. The fixture record has one
detection, too few to train on; it is used for the piece tests (test_fingerprint_pieces.py).
Cutting needs no torch; training and prediction skip cleanly without it (CI's fast job).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rftrace.contracts import (
    Detection,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    read_results,
    write_raw_iq,
    write_raw_meta,
    write_results,
    write_tracks,
)
from rftrace.fingerprint import cli
from rftrace.fingerprint.metrics import LABEL
from rftrace.manifest import metric_problems
from rftrace.runtime import IQ_PENDING_ENV

FS, FC = 100e6, 2.44e9
N = 40_000  # 0.4 ms per record
# record_id -> (split, model, snr_db)
RECORDS = {
    "a-train": ("train", "A", 10.0),
    "b-train": ("train", "B", 10.0),
    "a-val": ("val", "A", 5.0),
    "b-val": ("val", "B", 5.0),
    "a-test": ("test", "A", 1.0),
    "b-test": ("test", "B", None),
}

CONFIG = {
    "run_id": "2026-12-02-as-6-fp-test",
    "stage": 6,
    "inputs": ["rftrace-results@v1", "rftrace-tracks@v1"],
    "seed": 0,
    "smoke": False,
    "fingerprint": {
        "backend": "cnn1d",
        "level": "model",
        "cnn1d": {
            "piece_len": 64,
            "fs_out": 25e6,
            "width": 4,
            "epochs": 2,
            "batch_size": 8,
            "lr": 0.01,
        },
    },
}


def make_config(tmp_path: Path, **over) -> Path:
    path = tmp_path / "fp.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, **over}), encoding="utf-8")
    return path


def signal(model: str, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(N) / FS
    if model == "A":
        x = np.exp(2j * np.pi * 1e6 * t)
    else:  # a chirp sweeping 0..4 MHz every 20 us
        x = np.exp(2j * np.pi * 0.5 * 4e6 / 20e-6 * (t % 20e-6) ** 2)
    noise = rng.normal(size=N) + 1j * rng.normal(size=N)
    return (x + 0.05 * noise).astype(np.complex64)


def detection(rid: str, i: int, centre: float) -> Detection:
    t = i * 2e-5
    return Detection(
        record_id=rid, frame_idx=i, t_start=t, t_end=t + 1.5e-5,
        f_low=FC + centre - 3e6, f_high=FC + centre + 3e6, x=0, y=0, w=1, h=1, confidence=1.0,
    )  # fmt: skip


def make_data(tmp_path: Path) -> Path:
    """raw/ (json + npy), tracks/ and stage 5 results/ of RECORDS; two tracks per record."""
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    for k, (rid, (split, model, snr)) in enumerate(RECORDS.items()):
        meta = RawMeta(
            record_id=rid, source="synthetic", receiver="usrp", sample_rate=FS, center_freq=FC,
            duration=N / FS, snr_db=snr, session_id=rid, split=split, labels=Labels(model=model),
        )  # fmt: skip
        (data / "raw").mkdir(parents=True, exist_ok=True)
        write_raw_meta(data / "raw" / f"{rid}.json", meta)
        # The signal sits at another absolute frequency per record: centring must remove it.
        centre = (k - 3) * 5e6
        t = np.arange(N) / FS
        write_raw_iq(
            data / "raw" / f"{rid}.npy",
            (signal(model, rng) * np.exp(2j * np.pi * centre * t)).astype(np.complex64),
        )
        dets = [detection(rid, i, centre) for i in range(12)]
        tracks = [
            Track(track_id=j, record_id=rid, t_start=part[0].t_start, t_end=part[-1].t_end,
                  n_frames=6, gaps=0, detections=part)
            for j, part in enumerate((dets[:6], dets[6:]))
        ]  # fmt: skip
        (data / "tracks").mkdir(exist_ok=True)
        write_tracks(data / "tracks" / f"{rid}.json", tracks)
        results = [
            TrackResult(
                track_id=tr.track_id, type_pred="A", type_conf=0.5,
                votes=[Vote(det_idx=i, frame_idx=d.frame_idx, type_pred="A", type_conf=0.5)
                       for i, d in enumerate(tr.detections)],
            )
            for tr in tracks
        ]  # fmt: skip
        (data / "results").mkdir(exist_ok=True)
        write_results(data / "results" / f"{rid}.json", results)
    return data


def make_subset(tmp_path: Path) -> Path:
    path = tmp_path / "subset.yaml"
    path.write_text("models:\n  - model: B\n  - model: A\n", encoding="utf-8")
    return path


def args(tmp_path: Path, data: Path, *extra: str, config: Path | None = None) -> list[str]:
    return [
        *extra,
        "--config", str(config or make_config(tmp_path)), "--data-dir", str(data),
        "--subset", str(make_subset(tmp_path)), "--weights", str(tmp_path / "w" / "fp.pt"),
    ]  # fmt: skip


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    out = tmp_path / "run"
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(out))
    monkeypatch.delenv(IQ_PENDING_ENV, raising=False)
    return out


@pytest.fixture
def cpu_training(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("RFTRACE_ALLOW_CPU_TRAINING", "1")


# --- cutting (no torch) ------------------------------------------------------------------------


def test_cut_caches_pieces_per_record(tmp_path, run_dir):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data, "cut")) == 0
    for rid in RECORDS:
        with np.load(data / "fp_pieces" / f"{rid}.npz") as npz:
            assert npz["pieces"].shape == (12, 64) and npz["pieces"].dtype == np.complex64
            assert list(npz["track_ids"]) == [0] * 6 + [1] * 6
    assert not list((data / "fp_pieces").glob("*.tmp"))


def test_pending_iq_caches_and_leaves_results_alone(tmp_path, run_dir, monkeypatch, capsys):
    data = make_data(tmp_path)
    before = {p.name: p.read_bytes() for p in (data / "results").iterdir()}
    monkeypatch.setenv(IQ_PENDING_ENV, "2")
    assert cli.main(args(tmp_path, data)) == 0
    assert "2 archives of IQ still to come" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in (data / "results").iterdir()} == before
    assert len(list((data / "fp_pieces").glob("*.npz"))) == len(RECORDS)
    assert not (run_dir / "metrics.json").exists()


def test_a_cached_record_is_skipped_without_opening_its_npy(tmp_path, run_dir, monkeypatch, capsys):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data, "cut")) == 0
    for npy in (data / "raw").glob("*.npy"):  # the kernel deletes the IQ after each archive
        npy.unlink()

    def no_iq(*a, **k):
        raise AssertionError("read_raw_iq called for a record with cached pieces")

    monkeypatch.setattr(cli, "read_raw_iq", no_iq)
    assert cli.main(args(tmp_path, data, "cut")) == 0
    assert f"0 cut, {len(RECORDS)} cached, 0 without IQ" in capsys.readouterr().out


def test_other_tracks_recut_the_pieces(tmp_path, run_dir, capsys):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data, "cut")) == 0
    path = data / "tracks" / "a-train.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert cli.main(args(tmp_path, data, "cut")) == 0
    assert "1 cut, 5 cached" in capsys.readouterr().out


def test_final_call_without_pieces_or_iq_fails(tmp_path, run_dir, capsys):
    data = make_data(tmp_path)
    (data / "raw" / "a-test.npy").unlink()
    assert cli.main(args(tmp_path, data)) == 1
    assert "neither cached pieces nor raw IQ" in capsys.readouterr().err


def test_records_without_raw_json_are_skipped(tmp_path, run_dir, capsys):
    data = make_data(tmp_path)
    (data / "raw" / "b-test.json").unlink()
    assert cli.main(args(tmp_path, data, "cut")) == 0
    out = capsys.readouterr().out
    assert "skip 1 records with results but no raw" in out
    assert not (data / "fp_pieces" / "b-test.npz").exists()


def test_cli_needs_tracks(tmp_path, run_dir, capsys):
    data = make_data(tmp_path)
    (data / "tracks" / "a-val.json").unlink()
    assert cli.main(args(tmp_path, data, "cut")) == 1
    assert "no tracks" in capsys.readouterr().err


def test_cli_refuses_to_train_on_cpu(tmp_path, run_dir, monkeypatch):
    pytest.importorskip("torch")
    import torch

    monkeypatch.delenv("RFTRACE_ALLOW_CPU_TRAINING", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="refusing to train on CPU"):
        cli.main(args(tmp_path, make_data(tmp_path)))


# --- the whole run (tiny CPU model) ------------------------------------------------------------


def test_run_fills_results_and_scores_every_record(tmp_path, run_dir, cpu_training):
    data = make_data(tmp_path)
    stage5 = {rid: read_results(data / "results" / f"{rid}.json") for rid in RECORDS}
    assert cli.main(args(tmp_path, data)) == 0

    for rid in RECORDS:
        after = read_results(data / "results" / f"{rid}.json")
        assert [r.fingerprint_level for r in after] == ["model", "model"]
        assert all(r.device_pred in {"A", "B"} and 0 < r.device_conf <= 1 for r in after)
        keep = {"device_pred", "device_conf"}
        assert [r.model_dump(exclude=keep) for r in after] == [
            r.model_dump(exclude=keep) for r in stage5[rid]
        ]
    assert not list((data / "results").glob("*.tmp"))

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"acc_fp", "acc_fp_by_snr"} and 0 <= metrics["acc_fp"] <= 1
    assert metric_problems("6", metrics) == []
    diag = json.loads((run_dir / "diagnostics" / "fingerprint_test.json").read_text("utf-8"))
    assert diag["label"] == LABEL and diag["split"] == "test"
    assert diag["n_tracks"] == 4 and diag["n_pieces"] == 24
    assert diag["track"]["labels"] == ["A", "B"] and len(diag["piece"]["confusion"]) == 2
    assert set(diag["by_snr"]) == {"1"}  # b-test has no SNR
    assert (run_dir / "diagnostics" / "fingerprint_train_history.json").exists()
    assert (tmp_path / "w" / "fp.pt").exists()


def test_per_archive_calls_end_like_one_call(tmp_path, run_dir, monkeypatch, cpu_training):
    """Kernel order: IQ of the first records, pending; the rest, final. The IQ of the first
    archive is gone by the final call."""
    data = make_data(tmp_path)
    late = ["a-test", "b-test"]
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    for rid in late:
        (data / "raw" / f"{rid}.npy").rename(hidden / f"{rid}.npy")
    monkeypatch.setenv(IQ_PENDING_ENV, "1")
    assert cli.main(args(tmp_path, data)) == 0
    assert not (run_dir / "metrics.json").exists()

    for npy in (data / "raw").glob("*.npy"):
        npy.unlink()
    for rid in late:
        (hidden / f"{rid}.npy").rename(data / "raw" / f"{rid}.npy")
    monkeypatch.setenv(IQ_PENDING_ENV, "0")
    assert cli.main(args(tmp_path, data)) == 0
    assert "acc_fp" in json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert all(
        r.device_pred is not None
        for rid in RECORDS
        for r in read_results(data / "results" / f"{rid}.json")
    )


def test_evaluate_alone_reads_results_only(tmp_path, run_dir, cpu_training):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data)) == 0
    assert cli.main(args(tmp_path, data, "evaluate", "--split", "val")) == 0
    diag = json.loads((run_dir / "diagnostics" / "fingerprint_val.json").read_text("utf-8"))
    assert diag["piece"] is None and diag["n_tracks"] == 4


def test_evaluate_before_predict_says_so(tmp_path, run_dir, capsys):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data, "evaluate")) == 1
    assert "run `predict` first" in capsys.readouterr().err


def test_smoke_trains_one_epoch_on_a_handful_per_split(tmp_path, run_dir, cpu_training):
    data = make_data(tmp_path)
    assert cli.main(args(tmp_path, data, config=make_config(tmp_path, smoke=True))) == 0
    history = json.loads(
        (run_dir / "diagnostics" / "fingerprint_train_history.json").read_text("utf-8")
    )
    assert len(history["history"]) == 1


def test_class_weights_are_inverse_piece_frequency():
    pytest.importorskip("torch")
    from rftrace.fingerprint.cnn1d import inverse_frequency

    w = inverse_frequency(np.array([0, 0, 0, 1]), n_classes=3)
    np.testing.assert_allclose(w, [4 / (2 * 3), 4 / (2 * 1), 0.0])
    np.testing.assert_allclose([3 * w[0], 1 * w[1]], [2.0, 2.0])  # n / k each
    with pytest.raises(ValueError, match="outside"):
        inverse_frequency(np.array([0, 3]), n_classes=3)


def test_class_weighted_training_records_pieces_per_class(tmp_path, run_dir, cpu_training):
    """#19: per-class piece counts go into the history, weighted or not."""
    data = make_data(tmp_path)
    cnn = {**CONFIG["fingerprint"]["cnn1d"], "class_weights": True}
    config = make_config(tmp_path, fingerprint={**CONFIG["fingerprint"], "cnn1d": cnn})
    assert cli.main(args(tmp_path, data, config=config)) == 0
    history = json.loads(
        (run_dir / "diagnostics" / "fingerprint_train_history.json").read_text("utf-8")
    )
    assert history["class_weights"] is True
    assert set(history["pieces_per_class"]) == {"train", "val"}
    assert set(history["pieces_per_class"]["train"]) == {"A", "B"}
    assert all(n > 0 for n in history["pieces_per_class"]["train"].values())
