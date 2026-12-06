"""Stage 3 yolo backend, CLI part: dataset, train/predict/evaluate wiring.

ultralytics is replaced by a fake module, so these tests need neither torch nor a GPU and train
nothing (training runs on Kaggle).
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from rftrace import runtime
from rftrace.config import load_config
from rftrace.contracts import (
    Box,
    FramesMeta,
    Labels,
    RawMeta,
    frame_path,
    read_detections,
    read_raw_meta,
    write_frames_meta,
    write_raw_meta,
)
from rftrace.detect import yolo
from rftrace.detect.__main__ import main
from rftrace.detect.oracle import oracle_detections

FS = 20e6
FC = 2.4e9
N_FFT = HOP = 512
N_FRAMES = 3
WIDTH = round(0.010 * FS) // HOP


def _box(t0: float, t1: float) -> Box:
    return Box(
        t_start=t0,
        t_end=t1,
        f_low=FC + 3e6,
        f_high=FC + 5e6,
        model="m",
        source_record="r",
        gt_track_id=0,
    )


def _frames_meta() -> FramesMeta:
    return FramesMeta(
        n_fft=N_FFT,
        hop_length=HOP,
        window="hann",
        scale="dB",
        vmin=-100.0,
        vmax=-40.0,
        freq_min=FC - FS / 2,
        freq_max=FC + FS / 2,
        frame_duration=0.010,
        frame_overlap=0.002,
        n_frames=N_FRAMES,
    )


def write_record(data_dir: Path, rid: str, split: str, snr_db: float | None = 10.0) -> None:
    raw = RawMeta(
        record_id=rid,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=0.03,
        session_id=f"s-{rid}",
        split=split,
        snr_db=snr_db,
        labels=Labels(model="m", boxes=[_box(0.002, 0.004)]),
    )
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    write_raw_meta(data_dir / "raw" / f"{rid}.json", raw)
    (data_dir / "frames" / rid).mkdir(parents=True)
    write_frames_meta(data_dir / "frames" / rid / "meta.json", _frames_meta())
    for k in range(N_FRAMES):
        path = frame_path(data_dir / "frames", rid, k)
        Image.fromarray(np.zeros((N_FFT, WIDTH), dtype=np.uint8)).save(path)


def write_data(data_dir: Path) -> None:
    for rid, split in [("rec-a", "train"), ("rec-b", "val"), ("rec-c", "test")]:
        write_record(data_dir, rid, split)


def write_config(tmp_path: Path, smoke: bool = False) -> Path:
    cfg = {
        "run_id": "2026-11-30-mh-3-yolo-test",
        "stage": 3,
        "inputs": ["rftrace-frames@v1", "rftrace-raw@v1"],
        "seed": 7,
        "smoke": smoke,
        "detect": {
            "backend": "yolo",
            "yolo": {
                "weights": "yolov8n.pt",
                "epochs": 5,
                "imgsz": 640,
                "batch_size": 4,
                "conf": 0.25,
                "iou": 0.7,
            },
        },
    }
    path = tmp_path / "det.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


# --- a fake ultralytics ------------------------------------------------------------------------


class _List(list):
    def cpu(self):
        return self

    def tolist(self):
        return list(self)


class FakeYOLO:
    """Records calls; predicts each frame's oracle box (so evaluation finds every box)."""

    calls: list = []
    truth: dict = {}  # frame file stem -> list of (x1, y1, x2, y2)

    def __init__(self, weights: str):
        self.weights = weights
        FakeYOLO.calls.append(("init", weights))

    def add_callback(self, event, fn):
        FakeYOLO.calls.append(("callback", event, fn))

    def train(self, **kw):
        FakeYOLO.calls.append(("train", kw))
        save_dir = Path(kw["project"]) / kw["name"]
        (save_dir / "weights").mkdir(parents=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"best")
        (save_dir / "results.csv").write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
        # the dataset is there while training runs
        data = yaml.safe_load(Path(kw["data"]).read_text(encoding="utf-8"))
        FakeYOLO.calls.append(("dataset", data))
        self.trainer = types.SimpleNamespace(save_dir=str(save_dir))

    def predict(self, files, **kw):
        FakeYOLO.calls.append(("predict", len(files), kw))
        out = []
        for f in files:
            boxes = FakeYOLO.truth.get(f"{Path(f).parent.name}__{Path(f).stem}", [])
            out.append(
                types.SimpleNamespace(
                    boxes=types.SimpleNamespace(xyxy=_List(boxes), conf=_List([0.9] * len(boxes)))
                )
            )
        return out

    def val(self, **kw):
        FakeYOLO.calls.append(("val", kw))
        box = types.SimpleNamespace(map50=0.8, map=0.5, mp=0.7, mr=0.6, maps=[0.5])
        return types.SimpleNamespace(box=box)


@pytest.fixture
def fake_yolo(monkeypatch, tmp_path):
    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    monkeypatch.setattr(yolo, "training_device", lambda: "cpu")
    monkeypatch.setattr(yolo, "inference_device", lambda: "cpu")
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(tmp_path / "run"))
    FakeYOLO.calls = []
    FakeYOLO.truth = {}
    return FakeYOLO


def oracle_truth(data_dir: Path) -> dict:
    truth = {}
    for rid in ("rec-a", "rec-b", "rec-c"):
        raw = read_raw_meta(data_dir / "raw" / f"{rid}.json")
        for d in oracle_detections(raw, _frames_meta()):
            truth.setdefault(f"{rid}__{d.frame_idx:06d}", []).append(
                [d.x, d.y, d.x + d.w, d.y + d.h]
            )
    return truth


# --- dataset -----------------------------------------------------------------------------------


def test_dataset_splits_by_recording_and_labels_the_oracle_boxes(tmp_path):
    data = tmp_path / "data"
    write_data(data)
    inputs = yolo.load_inputs(data)
    data_yaml = yolo.build_dataset(tmp_path / "ds", data, inputs, ["rec-a", "rec-b", "rec-c"])
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert [spec[s] for s in ("train", "val", "test")] == [f"images/{s}" for s in runtime.SPLITS]
    assert spec["names"] == {0: "signal"}
    images = sorted(p.name for p in (tmp_path / "ds" / "images" / "train").iterdir())
    assert images == [f"rec-a__{k:06d}.png" for k in range(N_FRAMES)]
    labels = tmp_path / "ds" / "labels" / "train"
    (line,) = (labels / "rec-a__000000.txt").read_text(encoding="utf-8").splitlines()
    assert line.startswith("0 ")
    assert (labels / "rec-a__000002.txt").read_text(encoding="utf-8") == ""  # background frame


def test_dataset_without_a_split_points_at_another(tmp_path):
    data = tmp_path / "data"
    write_data(data)
    data_yaml = yolo.build_dataset(tmp_path / "ds", data, yolo.load_inputs(data), ["rec-c"])
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert spec["train"] == spec["val"] == spec["test"] == "images/test"


def test_inputs_need_frames_and_raw_meta(tmp_path):
    with pytest.raises(yolo.StageError, match="run stage 2 first"):
        yolo.load_inputs(tmp_path)
    write_record(tmp_path, "rec-a", "train")
    (tmp_path / "raw" / "rec-a.json").unlink()
    with pytest.raises(yolo.StageError, match="raw/"):
        yolo.load_inputs(tmp_path)


def test_a_missing_frame_file_is_an_error(tmp_path):
    write_record(tmp_path, "rec-a", "train")
    frame_path(tmp_path / "frames", "rec-a", 1).unlink()
    with pytest.raises(yolo.StageError, match="frames of rec-a missing"):
        yolo.build_dataset(tmp_path / "ds", tmp_path, yolo.load_inputs(tmp_path), ["rec-a"])


# --- commands ----------------------------------------------------------------------------------


def test_train_fine_tunes_with_the_config_and_keeps_the_best_weights(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    cfg = load_config(write_config(tmp_path))
    weights = tmp_path / "w" / "yolo.pt"
    assert yolo.train(cfg, data, weights) == weights
    assert weights.read_bytes() == b"best"
    (kw,) = [c[1] for c in fake_yolo.calls if c[0] == "train"]
    assert (kw["epochs"], kw["imgsz"], kw["batch"], kw["seed"]) == (5, 640, 4, 7)
    assert kw["translate"] == pytest.approx(1.0 / 2)  # 20 MHz of a 20 MHz band, capped at 0.5
    assert ("init", "yolov8n.pt") in fake_yolo.calls
    history = tmp_path / "run" / "diagnostics" / "detect_train_history.csv"
    assert history.read_text(encoding="utf-8").startswith("epoch")


def test_train_kwargs_pass_the_config_to_ultralytics(tmp_path):
    s = load_config(write_config(tmp_path)).detect.yolo
    kw = yolo.train_kwargs(
        s, data_yaml=Path("d.yaml"), smoke=False, seed=7, device="0", translate=0.3,
        project=Path("p"),
    )  # fmt: skip
    assert kw == {
        "data": "d.yaml", "epochs": 5, "imgsz": 640, "batch": 4, "seed": 7,
        "deterministic": True, "device": "0", "translate": 0.3, "project": "p", "name": "run",
        "exist_ok": True, "plots": False,
    }  # fmt: skip


def test_new_train_settings_are_passed_only_when_set(tmp_path):
    s = load_config(write_config(tmp_path)).detect.yolo
    args = {"data_yaml": Path("d.yaml"), "smoke": False, "seed": 0, "device": "0",
            "translate": 0.1, "project": Path("p")}  # fmt: skip
    assert {"scale", "mosaic", "time"}.isdisjoint(yolo.train_kwargs(s, **args))
    kw = yolo.train_kwargs(s.model_copy(update={"scale": 0.2, "mosaic": 0.5}), **args)
    assert (kw["scale"], kw["mosaic"]) == (0.2, 0.5) and "time" not in kw


def test_time_cap_stops_before_an_epoch_that_would_not_fit():
    now = [0.0]
    cap = yolo.TimeCap(1.0, clock=lambda: now[0])  # 1 h
    trainer = types.SimpleNamespace(stop=False)
    for t in (1200, 2400):  # two 20 min epochs: a third ends at 60 min, still inside
        now[0] = t
        cap(trainer)
    assert trainer.stop is False
    now[0] = 2700  # a 5 min epoch; the slowest (20 min) would end at 65 min
    cap(trainer)
    assert trainer.stop is True


def test_train_writes_epochs_to_the_run_dir_and_caps_the_time(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    path = write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["detect"]["yolo"]["max_hours"] = 6
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    yolo.train(load_config(path), data, tmp_path / "w.pt")
    (kw,) = [c[1] for c in fake_yolo.calls if c[0] == "train"]
    assert Path(kw["project"]) == tmp_path / "run" / "yolo_train"
    assert (tmp_path / "run" / "yolo_train" / "run" / "weights" / "best.pt").exists()
    (cb,) = [c for c in fake_yolo.calls if c[0] == "callback"]
    assert cb[1] == "on_fit_epoch_end" and cb[2].limit == 6 * 3600


def test_starting_weights_are_a_name_or_a_path_under_the_data_dir(tmp_path):
    s = load_config(write_config(tmp_path)).detect.yolo
    assert yolo.start_weights(s, tmp_path) == "yolov8n.pt"
    given = s.model_copy(update={"weights": "weights/yolo.pt"})
    with pytest.raises(yolo.StageError, match="kernel output in inputs"):
        yolo.start_weights(given, tmp_path)
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "yolo.pt").write_bytes(b"512")
    assert yolo.start_weights(given, tmp_path) == str(tmp_path / "weights" / "yolo.pt")


def test_smoke_trains_one_epoch(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    yolo.train(load_config(write_config(tmp_path, smoke=True)), data, tmp_path / "w.pt")
    (kw,) = [c[1] for c in fake_yolo.calls if c[0] == "train"]
    assert kw["epochs"] == 1


def test_train_needs_train_and_val_records(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_record(data, "rec-a", "train")
    with pytest.raises(yolo.StageError, match="train and val"):
        yolo.train(load_config(write_config(tmp_path)), data, tmp_path / "w.pt")


def test_predict_writes_valid_detections_for_every_split(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    fake_yolo.truth = oracle_truth(data)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    counts = yolo.predict(load_config(write_config(tmp_path)), data, weights)
    assert counts == {"records": 3, "detections": 3}
    for rid in ("rec-a", "rec-b", "rec-c"):
        (d,) = read_detections(data / "detections" / f"{rid}.csv")
        (truth,) = oracle_detections(read_raw_meta(data / "raw" / f"{rid}.json"), _frames_meta())
        assert (d.frame_idx, d.confidence) == (truth.frame_idx, 0.9)
        assert (d.t_start, d.f_low, d.f_high) == pytest.approx(
            (truth.t_start, truth.f_low, truth.f_high)
        )
    assert not list((data / "detections").glob("*.tmp"))
    (_, n, kw) = next(c for c in fake_yolo.calls if c[0] == "predict")
    assert (n, kw["conf"], kw["iou"]) == (N_FRAMES, 0.25, 0.7)


def test_predict_needs_weights(tmp_path, fake_yolo):
    write_data(tmp_path / "data")
    with pytest.raises(yolo.StageError, match="run `train` first"):
        yolo.predict(load_config(write_config(tmp_path)), tmp_path / "data", tmp_path / "no.pt")


def test_evaluate_writes_map50_and_the_diagnostics(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    fake_yolo.truth = oracle_truth(data)
    cfg = load_config(write_config(tmp_path))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    yolo.predict(cfg, data, weights)
    assert yolo.evaluate(cfg, data, weights, "test") == {"map50": 0.8}
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics == {"map50": 0.8}
    diag = json.loads(
        (tmp_path / "run" / "diagnostics" / "detect_test.json").read_text(encoding="utf-8")
    )
    assert diag["n_records"] == 1
    assert diag["val"]["map50_95"] == 0.5 and diag["val"]["map_per_class"] == {"signal": 0.5}
    kept = diag["kept_boxes"]
    assert (kept["found"], kept["missed"], kept["false"]) == (1, 0, 0)
    assert kept["by_snr"]["10"]["recall"] == 1.0
    (kw,) = [c[1] for c in fake_yolo.calls if c[0] == "val"]
    assert kw["split"] == "test"


def test_evaluate_needs_predictions(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    with pytest.raises(yolo.StageError, match="run `predict` first"):
        yolo.evaluate(load_config(write_config(tmp_path)), data, weights, "test")


def test_cli_run_trains_predicts_and_evaluates(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    fake_yolo.truth = oracle_truth(data)
    assert main(["--config", str(write_config(tmp_path)), "--data-dir", str(data)]) == 0
    kinds = [c[0] for c in fake_yolo.calls]
    assert kinds.index("train") < kinds.index("predict") < kinds.index("val")
    assert (tmp_path / "run" / "weights" / "yolo.pt").exists()


def test_cli_reports_a_stage_error(tmp_path, fake_yolo):
    write_data(tmp_path / "data")
    args = ["--config", str(write_config(tmp_path)), "--data-dir", str(tmp_path / "data")]
    with pytest.raises(SystemExit, match="error: .*run `train` first"):
        main(["predict", *args, "--weights", str(tmp_path / "none.pt")])


def write_trained_config(tmp_path: Path) -> Path:
    path = write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["detect"]["yolo"]["trained"] = "weights/yolo.pt"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_cli_run_with_trained_weights_predicts_without_training(tmp_path, fake_yolo):
    data = tmp_path / "data"
    write_data(data)
    (data / "weights").mkdir()
    (data / "weights" / "yolo.pt").write_bytes(b"trained")  # an earlier run's, in the inputs
    fake_yolo.truth = oracle_truth(data)
    assert main(["--config", str(write_trained_config(tmp_path)), "--data-dir", str(data)]) == 0
    kinds = [c[0] for c in fake_yolo.calls]
    assert "train" not in kinds
    assert kinds.index("predict") < kinds.index("val")
    assert ("init", str(data / "weights" / "yolo.pt")) in fake_yolo.calls
    assert sorted(p.name for p in (data / "detections").glob("*.csv"))


def test_cli_train_refuses_a_config_with_trained_weights(tmp_path, fake_yolo):
    write_data(tmp_path / "data")
    args = ["--config", str(write_trained_config(tmp_path)), "--data-dir", str(tmp_path / "data")]
    with pytest.raises(SystemExit, match="trained is set"):
        main(["train", *args])
    assert not fake_yolo.calls


def test_training_refuses_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv(runtime.ALLOW_CPU_TRAINING_ENV, raising=False)
    with pytest.raises(SystemExit, match="refusing to train on CPU"):
        yolo.training_device()
