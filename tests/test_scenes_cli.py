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
from rftrace.runtime import IQ_MORE_ENV
from rftrace.scenes.__main__ import CACHE_FOLDER, OUT_FOLDER, main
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


def make_raw(data_dir: Path, iq: set[str] | None = None) -> Path:
    """raw/ with the .json of every record and the .npy of those in `iq` (default: all)."""
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for rid, offset, split, session in RECORDS:
        write_raw_meta(raw / f"{rid}.json", source(rid, offset, split=split, session=session))
        if iq is None or rid in iq:
            write_raw_iq(raw / f"{rid}.npy", tone(offset))
    return data_dir


# Two "archives", as the Kaggle kernel rebuilds them one after the other (D11).
ARCHIVE_A = {"rec-a1", "rec-a2", "rec-d1"}
ARCHIVE_B = {"rec-b1", "rec-c1"}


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


def test_smoke_records_pick_the_sources(tmp_path, data, capsys):
    listed = ["rec-b1", "rec-c1", "rec-d1"]
    cfg = write_config(tmp_path / "cfg.yaml", config(smoke_records=listed) | {"smoke": True})
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    metas = [read_raw_meta(p) for p in (data / OUT_FOLDER).glob("*.json")]
    assert {m.split for m in metas} == {"train", "test"}
    assert {s for m in metas for s in [*m.labels.sources]} <= set(listed)

    cfg = write_config(tmp_path / "bad.yaml", config(smoke_records=["rec-x"]) | {"smoke": True})
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "data")]) == 1
    assert "smoke_records not in raw/: ['rec-x']" in capsys.readouterr().err


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_iq_in_parts_gives_the_same_scenes_as_whole_raw(tmp_path, monkeypatch, order):
    """The kernel's loop: IQ of one archive per call, deleted before the next (D11)."""
    cfg = write_config(tmp_path / "cfg.yaml", config())
    whole = make_raw(tmp_path / "whole")
    assert main(["--config", str(cfg), "--data-dir", str(whole)]) == 0
    expected = scene_files(whole)

    first, second = (ARCHIVE_A, ARCHIVE_B) if order == "ab" else (ARCHIVE_B, ARCHIVE_A)
    data = make_raw(tmp_path / "parts", iq=first)
    args = ["--config", str(cfg), "--data-dir", str(data)]
    monkeypatch.setenv(IQ_MORE_ENV, "1")
    assert main(args) == 0
    cache = data / CACHE_FOLDER
    assert len(scene_files(data)) < len(expected)  # cross-archive scenes wait
    cached = {p.stem: np.load(p) for p in cache.glob("*.npy")}
    assert cached and set(cached) <= first
    # only the windows the waiting scenes read are written; the rest stays zero
    assert any(np.count_nonzero(iq) < len(iq) for iq in cached.values())
    del cached

    for rid in first:
        (data / "raw" / f"{rid}.npy").unlink()
    make_raw(data, iq=second)
    monkeypatch.delenv(IQ_MORE_ENV)
    assert main(args) == 0
    assert scene_files(data) == expected  # bit-identical, whatever the order
    assert not cache.exists()


def test_iq_that_never_comes_is_an_error(tmp_path, monkeypatch, capsys):
    cfg = write_config(tmp_path / "cfg.yaml", config())
    data = make_raw(tmp_path / "data", iq=ARCHIVE_A)
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 1
    err = capsys.readouterr().err
    assert "still wait for the raw IQ of" in err and "rec-b1" in err and "rec-a1" not in err


def test_metadata_that_changes_between_calls_is_an_error(tmp_path, monkeypatch, capsys):
    cfg = write_config(tmp_path / "cfg.yaml", config())
    data = make_raw(tmp_path / "data", iq=ARCHIVE_A)
    args = ["--config", str(cfg), "--data-dir", str(data)]
    monkeypatch.setenv(IQ_MORE_ENV, "1")
    assert main(args) == 0
    (data / "raw" / "rec-c1.json").unlink()  # e.g. rftrace-raw of another subset
    assert main(args) == 1
    assert "differ from those of an earlier call" in capsys.readouterr().err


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
