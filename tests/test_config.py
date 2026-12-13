from pathlib import Path

import pytest
import yaml

from rftrace.config import BLOCKS, ConfigError, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
EXAMPLES = sorted(CONFIGS.glob("example_*.yaml"))


def base(**over):
    cfg = {
        "run_id": "2026-10-12-as-4-greedy",
        "stage": 4,
        "inputs": ["rftrace-detections@v1"],
        "seed": 0,
        "track": {"method": "greedy", "max_df": 2e6, "max_gap": 2},
    }
    return cfg | over


def write(tmp_path, data, name="cfg.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def errors_of(tmp_path, data) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_config(write(tmp_path, data))
    return str(exc.value).splitlines()


def test_there_is_an_example_per_stage():
    stages = {load_config(p).stage for p in EXAMPLES}
    assert stages == {"1", "2", "3", "4", "5", "6", "scenes", "e2e"}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_config_loads(path):
    cfg = load_config(path)
    blocks = {b for b in BLOCKS if getattr(cfg, b) is not None}
    assert path.stem.removeprefix("example_") in {cfg.stage, *blocks}


def test_defaults_and_int_stage(tmp_path):
    cfg = load_config(write(tmp_path, base()))
    assert cfg.stage == "4"
    assert cfg.smoke is False
    assert cfg.question is None


def test_seed_is_required(tmp_path):
    data = base()
    del data["seed"]
    (line,) = errors_of(tmp_path, data)
    assert ": seed: Field required" in line


def test_error_names_file_and_field(tmp_path):
    lines = errors_of(tmp_path, base(track={"method": "greedy", "max_df": 2e6, "max_gap": -1}))
    assert len(lines) == 1
    assert lines[0].startswith(f"{tmp_path / 'cfg.yaml'}: track.max_gap: ")
    assert "greater than or equal to 0" in lines[0]


def test_one_line_per_problem(tmp_path):
    lines = errors_of(tmp_path, base(run_id="bad", inputs=[], seed="x"))
    assert len(lines) == 3
    assert {line.split(": ")[1] for line in lines} == {"run_id", "inputs", "seed"}


def test_missing_stage_block(tmp_path):
    data = base()
    del data["track"]
    (line,) = errors_of(tmp_path, data)
    assert "stage 4 needs a 'track' block" in line
    assert "Value error" not in line


def test_stray_block_is_an_error(tmp_path):
    (line,) = errors_of(tmp_path, base(fingerprint={"backend": "stub", "level": "model"}))
    assert "block 'fingerprint' is not read by stage 4" in line


def test_unknown_key_is_an_error(tmp_path):
    (line,) = errors_of(tmp_path, base(epochs=3))
    assert ": epochs: " in line


def test_unknown_stage(tmp_path):
    (line,) = errors_of(tmp_path, base(stage=0))
    assert ": stage: " in line


def test_e2e_needs_every_block(tmp_path):
    lines = errors_of(tmp_path, base(stage="e2e"))
    assert len(lines) == 1
    for block in ("read", "stft", "detect", "classify", "fingerprint"):
        assert f"needs a {block!r} block" in lines[0]


def test_input_must_be_versioned(tmp_path):
    (line,) = errors_of(tmp_path, base(inputs=["rftrace-detections"]))
    assert ": inputs.0: " in line


LSTM = {"hidden": 16, "layers": 1, "max_len": 8, "epochs": 1, "batch_size": 4, "lr": 1e-3}


def classify(**over):
    block = {
        "backend": "lstm",
        "crop_size": 64,
        "cnn": {"arch": "resnet18", "pretrained": True, "epochs": 1, "batch_size": 8, "lr": 1e-3},
    }
    block |= over
    if block["backend"] == "lstm" and "lstm" not in over:
        block["lstm"] = LSTM
    block = {k: v for k, v in block.items() if v is not None}  # lstm=None: no lstm block
    data = base(stage=5, inputs=["rftrace-tracks@v1"], classify=block)
    del data["track"]
    return data


def test_cnn_v2_switches_default_to_the_first_cnn(tmp_path):
    cnn = load_config(write(tmp_path, classify())).classify.cnn
    assert cnn.schedule == "constant" and cnn.class_weights is False
    assert cnn.per_crop_norm is False and cnn.noise_aug is None


def test_cnn_noise_aug_range_is_ordered(tmp_path):
    cnn = {"arch": "resnet18", "pretrained": True, "epochs": 1, "batch_size": 8, "lr": 1e-4}
    ok = classify(cnn={**cnn, "noise_aug": {"low_db": -10, "high_db": 10}})
    assert load_config(write(tmp_path, ok)).classify.cnn.noise_aug.p == 0.5
    (line,) = errors_of(tmp_path, classify(cnn={**cnn, "noise_aug": {"low_db": 5, "high_db": 0}}))
    assert "low_db 5.0 is above high_db 0.0" in line


def test_lstm_cell_defaults_to_lstm(tmp_path):
    assert load_config(write(tmp_path, classify())).classify.cell == "lstm"
    assert load_config(write(tmp_path, classify(cell="gru"))).classify.cell == "gru"


def test_vote_has_no_cell(tmp_path):
    assert load_config(write(tmp_path, classify(backend="vote"))).classify.cell is None
    (line,) = errors_of(tmp_path, classify(backend="vote", cell="gru"))
    assert "cell is set but backend is vote" in line


def detect(block):
    data = base(stage=3, inputs=["rftrace-frames@v1"], detect=block)
    del data["track"]
    return data


def test_yolo_block_matches_backend(tmp_path):
    assert load_config(write(tmp_path, detect({"backend": "oracle"}))).detect.yolo is None
    yolo = {
        "weights": "yolov8n.pt",
        "epochs": 1,
        "imgsz": 640,
        "batch_size": 16,
        "conf": 0.25,
        "iou": 0.7,
    }
    assert load_config(write(tmp_path, detect({"backend": "yolo", "yolo": yolo}))).detect.yolo
    assert errors_of(tmp_path, detect({"backend": "oracle", "yolo": yolo}))
    assert errors_of(tmp_path, detect({"backend": "yolo"}))


@pytest.mark.parametrize(
    ("over", "field"),
    [({"conf": 1.5}, "conf"), ({"iou": -0.1}, "iou"), ({"conf": None}, "conf")],
)
def test_yolo_thresholds_are_required_and_in_0_1(tmp_path, over, field):
    yolo = {"weights": "yolov8n.pt", "epochs": 1, "imgsz": 640, "batch_size": 16}
    yolo |= {"conf": 0.25, "iou": 0.7} | over
    yolo = {k: v for k, v in yolo.items() if v is not None}
    (line,) = errors_of(tmp_path, detect({"backend": "yolo", "yolo": yolo}))
    assert f": detect.yolo.{field}: " in line


def test_stft_overlap_shorter_than_frame(tmp_path):
    stft = {
        "n_fft": 1024,
        "hop_length": 256,
        "window": "hann",
        "frame_overlap": 0.01,
        "vmin": -90.0,
        "vmax": -10.0,
    }
    data = base(stage=2, inputs=["rftrace-raw@v1"], stft=stft)
    del data["track"]
    (line,) = errors_of(tmp_path, data)
    assert ": stft: frame_overlap must be shorter than frame_duration" in line


def test_missing_file():
    with pytest.raises(ConfigError, match="cannot read"):
        load_config("configs/does-not-exist.yaml")


def test_broken_yaml(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("run_id: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"not valid YAML \(line \d+\)"):
        load_config(path)


@pytest.mark.parametrize("text", ["- a\n- b\n", "", "just a string\n"])
def test_top_level_must_be_a_mapping(tmp_path, text):
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        load_config(path)


def scenes_cfg(**over):
    block = {
        "n_scenes": {"train": 2, "val": 1, "test": 1},
        "duration_s": 0.2,
        "n_sources": {1: 0.5, 2: 0.25, 3: 0.25},
        "empty_share": 0.1,
        "time_shift_s": [-0.8, 0.05],
        "freq_shift_hz": [-2e7, 2e7],
        "edge_margin_hz": 3e6,
        "power_ratio_db": [0, 10],
        "snr_db": [0, 10],
    }
    return base(stage="scenes", track=None, inputs=["rftrace-raw@v1"], scenes=block | over)


def test_scenes_config_loads(tmp_path):
    data = scenes_cfg()
    del data["track"]
    cfg = load_config(write(tmp_path, data))
    assert cfg.stage == "scenes"
    assert cfg.scenes.n_sources == {1: 0.5, 2: 0.25, 3: 0.25}
    assert cfg.scenes.time_shift_s == (-0.8, 0.05)


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"n_sources": {1: 0.5, 2: 0.4}}, "sum to"),
        ({"n_sources": {4: 1.0}}, "less than or equal to 3"),
        ({"time_shift_s": [0.1, -0.1]}, "min 0.1 > max -0.1"),
        ({"power_ratio_db": [-3, 10]}, "min >= 0"),
        ({"snr_db": []}, "at least 1 item"),
        ({"n_scenes": {"train": 2, "test": 1}}, "n_scenes.val"),
    ],
)
def test_scenes_block_is_checked(tmp_path, over, message):
    data = scenes_cfg(**over)
    del data["track"]
    lines = errors_of(tmp_path, data)
    assert any(message in line for line in lines), lines


def test_scenes_block_is_not_read_by_a_pipeline_stage(tmp_path):
    (line,) = errors_of(tmp_path, base(scenes=scenes_cfg()["scenes"]))
    assert "block 'scenes' is not read by stage 4" in line


def test_unknown_window_fails(tmp_path):
    stft = {"n_fft": 1024, "hop_length": 256, "window": "hnn", "vmin": -90.0, "vmax": -10.0}
    data = base(stage=2, inputs=["rftrace-raw@v1"], stft=stft)
    del data["track"]
    (line,) = errors_of(tmp_path, data)
    assert ": stft.window: " in line


# --- stage 6 backends --------------------------------------------------------------------------

CNN1D = {"piece_len": 64, "fs_out": 25e6, "width": 4, "epochs": 1, "batch_size": 4, "lr": 1e-3}


def stage6(**fingerprint):
    return base(stage=6, inputs=["rftrace-results@v1"], track=None, fingerprint=fingerprint)


def test_stage6_backend_is_required(tmp_path):
    (line,) = errors_of(tmp_path, stage6(level="model"))
    assert ": fingerprint.backend: Field required" in line


def test_stage6_cnn1d_needs_its_block_and_stub_refuses_it(tmp_path):
    (line,) = errors_of(tmp_path, stage6(backend="cnn1d"))
    assert "backend cnn1d needs a cnn1d block" in line
    (line,) = errors_of(tmp_path, stage6(backend="stub", cnn1d=CNN1D))
    assert "backend is stub" in line


def test_stage6_cnn1d_names_models_only(tmp_path):
    (line,) = errors_of(tmp_path, stage6(backend="cnn1d", level="device", cnn1d=CNN1D))
    assert "level must be model" in line


def test_stage6_cnn1d_loads(tmp_path):
    cfg = load_config(write(tmp_path, stage6(backend="cnn1d", cnn1d=CNN1D)))
    assert cfg.fingerprint is not None and cfg.fingerprint.level == "model"
    assert cfg.fingerprint.cnn1d is not None and cfg.fingerprint.cnn1d.piece_len == 64


FEATURES = {"w_freq": 1, "w_bw": 1, "w_dur": 0.5, "w_period": 0.5, "max_cost": 1.5, "history": 8}


def track_cfg(**over):
    block = {"method": "greedy", "max_df": 1e6, "max_gap": 2} | over
    return base(stage=4, inputs=["rftrace-detections@v1"], track=block)


def test_features_block_goes_with_the_features_method(tmp_path):
    cfg = load_config(write(tmp_path, track_cfg(method="features", features=FEATURES)))
    assert cfg.track.features.history == 8 and cfg.track.max_gap_share is None
    (line,) = errors_of(tmp_path, track_cfg(method="features"))
    assert "method features needs a features block" in line
    (line,) = errors_of(tmp_path, track_cfg(features=FEATURES))
    assert "a features block is set but method is greedy" in line
    (line,) = errors_of(tmp_path, track_cfg(max_gap_share=0))
    assert "max_gap_share" in line


def test_old_greedy_settings_files_still_match():
    """stage 4 skips a record whose settings file equals the run's settings: files written
    before #17 have no features / max_gap_share and must still compare equal."""
    from rftrace.config import TrackSettings

    old = TrackSettings.model_validate_json('{"method": "greedy", "max_df": 1.0, "max_gap": 2}')
    assert old == TrackSettings(method="greedy", max_df=1.0, max_gap=2)


def test_lstm_block_goes_with_the_lstm_backend(tmp_path):
    cfg = load_config(write(tmp_path, classify()))
    assert cfg.classify.lstm.max_len == 8 and cfg.classify.lstm.weights is None
    (line,) = errors_of(tmp_path, classify(lstm=None))
    assert "backend lstm needs an lstm block" in line
    (line,) = errors_of(tmp_path, classify(backend="vote", lstm=LSTM))
    assert "an lstm block is set but backend is vote" in line
    assert load_config(write(tmp_path, classify(backend="vote"))).classify.lstm is None


def test_lstm_select_share_defaults_to_a_quarter_and_stays_inside_0_1(tmp_path):
    assert load_config(write(tmp_path, classify())).classify.lstm.select_share == 0.25
    for bad in (0, 1, 1.5):
        (line,) = errors_of(tmp_path, classify(lstm={**LSTM, "select_share": bad}))
        assert "select_share" in line


def test_lstm_regularisation_defaults_keep_the_first_runs_meaning(tmp_path):
    """#18: settings added later default to what the configs written before them did."""
    s = load_config(write(tmp_path, classify())).classify.lstm
    assert (s.use_bandwidth, s.dropout, s.weight_decay, s.class_weights, s.select_by) == (
        True, 0.0, 0.0, False, "acc",
    )  # fmt: skip
    for key, bad in (("dropout", 1.0), ("weight_decay", -1), ("select_by", "f1")):
        (line,) = errors_of(tmp_path, classify(lstm={**LSTM, key: bad}))
        assert key in line
