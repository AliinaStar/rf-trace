"""`python -m rftrace.scenes` on a tiny synthetic raw/ folder, and through the stage kernel."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import kaggle_run
from rftrace.contracts import RawMeta, read_raw_iq, read_raw_meta, write_raw_iq, write_raw_meta
from rftrace.manifest import read_manifest
from rftrace.scenes.__main__ import OUT_FOLDER, main
from test_scenes import source, tone

RECORDS = [  # record_id, offset Hz, split, session
    ("rec-a1", -200e3, "train", "s-a"),
    ("rec-a2", -200e3, "train", "s-a"),
    ("rec-b1", 100e3, "train", "s-b"),
    ("rec-c1", 0.0, "train", "s-c"),
    ("rec-d1", 0.0, "test", "s-d"),
]


def config(**scenes_over) -> dict:
    return {
        "run_id": "2026-11-15-as-scenes-test",
        "stage": "scenes",
        "inputs": ["rftrace-raw@v1"],
        "seed": 3,
        "smoke": False,
        "scenes": {
            "n_scenes": {"train": 6, "val": 0, "test": 2},
            "duration_s": 0.015,
            "n_sources": {1: 0.3, 2: 0.3, 3: 0.4},
            "empty_share": 0.2,
            "time_shift_s": [-0.005, 0.002],
            "freq_shift_hz": [-100e3, 100e3],
            "edge_margin_hz": 50e3,
            "power_ratio_db": [0, 10],
            "snr_db": [0, 10],
        }
        | scenes_over,
    }


def write_config(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def make_raw(data_dir: Path) -> Path:
    raw = data_dir / "raw"
    raw.mkdir(parents=True)
    for rid, offset, split, session in RECORDS:
        write_raw_meta(raw / f"{rid}.json", source(rid, offset, split=split, session=session))
        write_raw_iq(raw / f"{rid}.npy", tone(offset))
    return data_dir


def scene_files(data_dir: Path) -> dict[str, bytes]:
    out = data_dir / OUT_FOLDER
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


@pytest.fixture
def data(tmp_path):
    return make_raw(tmp_path / "data")


def test_writes_valid_scenes_of_one_split_each(tmp_path, data):
    cfg = write_config(tmp_path / "cfg.yaml", config())
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 0

    out = data / OUT_FOLDER
    metas = [read_raw_meta(p) for p in sorted(out.glob("*.json"))]
    assert len(metas) == 8 and len(list(out.glob("*.npy"))) == 8
    splits = {r[0]: r[2] for r in RECORDS}
    for meta in metas:
        RawMeta.model_validate(meta.model_dump())
        assert meta.record_id.startswith(f"scene-s3-{meta.split}-")
        assert {splits[s] for s in meta.labels.sources} <= {meta.split}
        assert {b.source_record for b in meta.labels.boxes} <= set(meta.labels.sources)
        iq = read_raw_iq(out / f"{meta.record_id}.npy")
        assert iq.shape == (round(meta.duration * meta.sample_rate),)
    assert any(not m.labels.sources and not m.labels.boxes for m in metas)  # an empty scene


def test_rerun_is_idempotent_and_output_is_deterministic(tmp_path, data):
    cfg = write_config(tmp_path / "cfg.yaml", config())
    args = ["--config", str(cfg), "--data-dir", str(data)]
    assert main(args) == 0
    first = scene_files(data)

    victim = data / OUT_FOLDER / "scene-s3-train-000001.npy"
    victim.unlink()  # a run that died before this scene finished
    assert main(args) == 0
    assert scene_files(data) == first
    assert not list((data / OUT_FOLDER).glob("*.tmp"))

    other = make_raw(tmp_path / "other")
    assert main(["--config", str(cfg), "--data-dir", str(other)]) == 0
    assert scene_files(other) == first


def test_existing_scene_from_another_config_is_an_error(tmp_path, data, capsys):
    args = ["--data-dir", str(data), "--config"]
    assert main([*args, str(write_config(tmp_path / "a.yaml", config()))]) == 0
    changed = write_config(tmp_path / "b.yaml", config(snr_db=[20]))
    assert main([*args, str(changed)]) == 1
    assert "exists with other sources or mixing parameters" in capsys.readouterr().err


def test_smoke_uses_the_first_records_only(tmp_path, data):
    cfg = write_config(tmp_path / "cfg.yaml", config() | {"smoke": True})
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    metas = [read_raw_meta(p) for p in (data / OUT_FOLDER).glob("*.json")]
    assert len(metas) == 3  # smoke records rec-a1, rec-a2, rec-b1: train only, 3 scenes
    used = {s for m in metas for s in m.labels.sources}
    assert used <= {"rec-a1", "rec-a2", "rec-b1"}


def test_missing_split_and_wrong_stage_fail(tmp_path, data, capsys):
    cfg = write_config(tmp_path / "cfg.yaml", config(n_scenes={"train": 1, "val": 1, "test": 0}))
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 1
    assert "no usable val recording" in capsys.readouterr().err

    wrong = config() | {"stage": 4, "track": {"method": "greedy", "max_df": 1, "max_gap": 1}}
    del wrong["scenes"]
    cfg = write_config(tmp_path / "wrong.yaml", wrong)
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 2


def test_stage_kernel_runs_the_generator(tmp_path):
    """kaggle_run's `scenes` row: the rendered kernel runs rftrace.scenes and keeps its output."""
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    write_config(repo / "configs" / "scenes_test.yaml", config() | {"smoke": True})
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    cfg = kaggle_run.load_config(repo / "configs" / "scenes_test.yaml")
    kernel_dir = kaggle_run.build(
        repo, "configs/scenes_test.yaml", cfg, "scenes", "me", "abc1234", tmp_path / "build"
    )
    make_raw(tmp_path / "inputs" / "rftrace-raw-src")
    (tmp_path / "inputs" / "rftrace-raw-src" / "raw").rename(tmp_path / "inputs" / "rftrace-raw")
    out = tmp_path / "working"
    env = {
        **os.environ,
        "RFTRACE_RUNNER_DRY": "1",
        "RFTRACE_RUNNER_REPO": str(tmp_path / "krepo"),
        "RFTRACE_RUNNER_DATA": str(tmp_path / "kdata"),
        "RFTRACE_RUNNER_OUT": str(out),
        "RFTRACE_RUNNER_INPUTS": str(tmp_path / "inputs"),
    }
    proc = subprocess.run(
        [sys.executable, str(kernel_dir / "runner.py")], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest = read_manifest(out / "manifest.json")
    assert manifest.stage == "scenes"
    assert manifest.metrics["scenes_train"] == 3
    kept = sorted(p.name for p in (out / "data" / "scenes" / "raw").glob("*.json"))
    assert len(kept) == 3
    iq = np.load(out / "data" / "scenes" / "raw" / kept[0].replace(".json", ".npy"))
    assert iq.shape == (15_000,)  # duration_s 0.015 at 1 MS/s
