import json

import pytest
from pydantic import ValidationError

from rftrace.manifest import Manifest, read_manifest, write_manifest


def make(**over):
    base = {
        "run_id": "2026-10-20-as-5-lstm",
        "stage": 5,
        "commit": "abc1234",
        "config": "configs/cls_lstm.yaml",
        "inputs": ["rftrace-tracks@v1", "rftrace-frames@v1"],
        "seed": 0,
        "smoke": False,
        "outputs": ["rftrace-cls-weights@v1"],
        "metrics": {"acc_frame": 0.78, "acc_lstm": 0.9, "acc_lstm_by_snr": {0: 0.7, 10: 0.95}},
        "diagnostics": ["diagnostics/confusion.png", "diagnostics/per_class.csv"],
        "seconds": {"5": 812.5},
        "started_at": "2026-10-20T10:00:00Z",
        "ended_at": "2026-10-20T10:13:33Z",
    }
    data = {k: v for k, v in (base | over).items() if v is not None}  # None drops a key
    return Manifest.model_validate(data)


def test_round_trip(tmp_path):
    m = make()
    path = tmp_path / "manifest.json"
    write_manifest(path, m)
    assert read_manifest(path) == m
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["stage"] == "5"
    assert raw["metrics"]["acc_lstm_by_snr"] == {"0": 0.7, "10": 0.95}


def test_write_creates_the_folder(tmp_path):
    path = tmp_path / "runs" / "2026-10-20-as-5-lstm" / "manifest.json"
    write_manifest(path, make())
    assert read_manifest(path) == make()


@pytest.mark.parametrize("field", ["seed", "smoke"])
def test_seed_and_smoke_are_required(field):
    with pytest.raises(ValidationError, match=rf"{field}\s+Field required"):
        make(**{field: None})


def test_metric_from_another_stage_fails():
    with pytest.raises(ValidationError, match="'map50' not allowed for stage 5"):
        make(metrics={"map50": 0.5})


def test_unknown_snr_curve_fails():
    with pytest.raises(ValidationError, match="not allowed"):
        make(metrics={"recall_by_snr": {0: 0.5}})


def test_snr_curve_must_be_a_map():
    with pytest.raises(ValidationError, match="must be a map"):
        make(metrics={"acc_vote_by_snr": 0.9})


def test_plain_metric_must_be_a_number():
    with pytest.raises(ValidationError, match="must be a number"):
        make(metrics={"acc_vote": {0: 0.9}})


def test_free_form_stage_takes_any_metric_name():
    m = make(stage=0, metrics={"frames_with_signal": 79.0}, seconds={})
    assert m.stage == "0"


def test_e2e_manifest_times_every_stage():
    seconds = {str(i): 10.0 for i in range(1, 7)}
    m = make(stage="e2e", metrics={"acc_e2e": 0.6}, seconds=seconds)
    assert set(m.seconds) == set(seconds)


@pytest.mark.parametrize(
    "over",
    [
        {"run_id": "run-1"},
        {"stage": 7},
        {"commit": "HEAD"},
        {"inputs": []},
        {"inputs": ["rftrace-tracks"]},
        {"seconds": {"5": -1}},
        {"seconds": {"9": 1.0}},
        {"started_at": "2026-10-20T10:00:00"},  # no timezone
        {"ended_at": "2026-10-20T09:00:00Z"},  # before the start
        {"metrics": {"acc_vote": float("nan")}},
        {"metrics": {"acc_vote": True}},
        {"extra": 1},
    ],
    ids=lambda o: next(iter(o)),
)
def test_bad_manifest_fails(over):
    with pytest.raises(ValidationError):
        make(**over)
