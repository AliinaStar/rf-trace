from datetime import UTC, datetime

import pytest
import yaml

import journal
import kaggle_pull
from rftrace.manifest import Manifest

RUN_ID = "2026-11-15-mh-4-trk-greedy"
RUN = {
    "run_id": RUN_ID,
    "stage": "4",
    "config": "configs/trk_greedy.yaml",
    "commit": "abc1234",
    "inputs": ["rftrace-detections@v2"],
    "kernel": "marta/rftrace-2026-11-15-mh-4-trk-greedy",
}


def manifest(**over) -> Manifest:
    fields = {
        "run_id": RUN_ID,
        "stage": "4",
        "commit": "def5678",
        "config": "configs/trk_greedy.yaml",
        "inputs": ["rftrace-detections@v2"],
        "seed": 0,
        "smoke": False,
        "metrics": {"idf1": 0.81, "idf1_by_snr": {0: 0.6, 10: 0.9}},
        "diagnostics": ["diagnostics/mota.json"],
        "seconds": {"4": 12.5},
        "started_at": datetime(2026, 11, 16, 0, 10, tzinfo=UTC),
        "ended_at": datetime(2026, 11, 16, 0, 11, tzinfo=UTC),
    }
    return Manifest(**{**fields, **over})


def valid(entry: dict) -> list[str]:
    return journal.validate({**entry, "_file": entry["run_id"]})


def test_finished_run_is_a_done_entry_that_passes_the_journal():
    entry = kaggle_pull.journal_entry(RUN, manifest(), True, "one id per transmitter?")
    assert valid(entry) == []
    assert list(entry) == [
        "run_id", "date", "who", "stage", "question", "commit", "config", "inputs",
        "metrics", "baseline", "artifacts", "status", "conclusion",
    ]  # fmt: skip
    assert entry["status"] == "done" and entry["who"] == "mh" and entry["stage"] == 4
    assert entry["commit"] == "def5678"  # the manifest wins over run.json
    assert entry["metrics"] == {"idf1": 0.81, "idf1_by_snr": {0: 0.6, 10: 0.9}}
    assert entry["question"] == "one id per transmitter?"
    assert entry["date"].isoformat() == "2026-11-16"
    assert entry["artifacts"] == f"kaggle:{RUN['kernel']}"


def test_done_without_metrics_lists_the_stage_metric_names_to_fill():
    entry = kaggle_pull.journal_entry(RUN, manifest(metrics={}), True, None)
    assert entry["metrics"] == {"idf1": None}
    assert valid(entry) == []


def test_errored_kernel_is_failed_even_with_a_manifest():
    entry = kaggle_pull.journal_entry(RUN, manifest(metrics={}), False, None)
    assert entry["status"] == "failed" and entry["metrics"] is None
    assert valid(entry) == []


def test_no_manifest_is_failed_and_filled_from_run_json():
    entry = kaggle_pull.journal_entry(RUN, None, True, "q")
    assert entry["status"] == "failed"
    assert entry["commit"] == "abc1234" and entry["inputs"] == ["rftrace-detections@v2"]
    assert entry["date"].isoformat() == "2026-11-15"
    assert valid(entry) == []


def test_a_run_that_rebuilt_iq_names_its_stage_1_config_after_config():
    raw = "configs/example_read.yaml"
    entry = kaggle_pull.journal_entry(RUN, manifest(raw_config=raw), True, None)
    keys = list(entry)
    assert entry["raw_config"] == raw and keys[keys.index("config") + 1] == "raw_config"
    assert valid(entry) == []
    without_manifest = kaggle_pull.journal_entry({**RUN, "raw_config": raw}, None, True, None)
    assert without_manifest["raw_config"] == raw


def test_written_entry_reads_back_and_is_never_overwritten(tmp_path):
    entry = kaggle_pull.journal_entry(RUN, manifest(), True, "q")
    path = kaggle_pull.write_entry(entry, tmp_path)
    assert path.name == f"{RUN_ID}.yaml"
    back = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert valid(back) == [] and back["metrics"]["idf1"] == 0.81
    with pytest.raises(SystemExit, match="append-only"):
        kaggle_pull.write_entry(entry, tmp_path)


def test_download_never_returns_a_stale_manifest(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text(manifest().model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(kaggle_pull.subprocess, "run", lambda *a, **k: None)  # output has none
    assert kaggle_pull.download_manifest("k", tmp_path) is None


def test_wait_returns_on_complete_and_error(monkeypatch):
    statuses = iter(["queued", "running", "kernelworkerstatus.complete"])
    monkeypatch.setattr(kaggle_pull, "kernel_status", lambda kernel: next(statuses))
    monkeypatch.setattr(kaggle_pull.time, "sleep", lambda s: None)
    assert kaggle_pull.wait("k", poll=0, timeout=60) is True
    monkeypatch.setattr(kaggle_pull, "kernel_status", lambda kernel: "error")
    assert kaggle_pull.wait("k", poll=0, timeout=60) is False
