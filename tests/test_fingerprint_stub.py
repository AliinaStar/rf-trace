"""Stage 6 stub. Results are built in code until tests/fixtures/ lands (#7)."""

from pathlib import Path

import pytest
import yaml

from rftrace.config import FingerprintSettings
from rftrace.contracts import TrackResult, Vote, read_results, write_results
from rftrace.fingerprint.__main__ import main
from rftrace.fingerprint.stub import fingerprint

MODEL = FingerprintSettings(backend="stub", level="model")


def result(track_id: int, pred: str = "DJI MINI3", conf: float = 0.8) -> TrackResult:
    votes = [Vote(det_idx=i, frame_idx=i, type_pred=pred, type_conf=conf) for i in range(3)]
    return TrackResult(track_id=track_id, type_pred=pred, type_conf=conf, votes=votes)


def stage6_config(
    tmp_path: Path, *, level: str = "model", smoke: bool = False, backend: str = "stub"
) -> Path:
    cfg = {
        "run_id": "2026-11-22-as-6-test",
        "stage": 6,
        "inputs": ["rftrace-results@v1"],
        "seed": 0,
        "smoke": smoke,
        "fingerprint": {"backend": backend, "level": level},
    }
    path = tmp_path / "fp.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_stub_copies_the_type_answer():
    out = fingerprint([result(0, "DJI MINI3", 0.9), result(1, "DJI AVATA2", 0.4)], MODEL)
    assert [(r.fingerprint_level, r.device_pred, r.device_conf) for r in out] == [
        ("model", "DJI MINI3", 0.9),
        ("model", "DJI AVATA2", 0.4),
    ]


def test_stub_keeps_the_stage5_fields():
    before = result(3)
    (after,) = fingerprint([before], MODEL)
    assert after.model_dump(exclude={"device_pred", "device_conf"}) == before.model_dump(
        exclude={"device_pred", "device_conf"}
    )


def test_stub_on_no_tracks_gives_no_results():
    assert fingerprint([], MODEL) == []


def test_stub_refuses_device_level():
    with pytest.raises(ValueError, match="'model'"):
        fingerprint([result(0)], FingerprintSettings(backend="stub", level="device"))


def test_stub_is_idempotent():
    once = fingerprint([result(0)], MODEL)
    assert fingerprint(once, MODEL) == once


# --- CLI ---------------------------------------------------------------------------------------


def write_stage5(data_dir: Path, records: dict[str, list[TrackResult]]) -> Path:
    res = data_dir / "results"
    res.mkdir(parents=True)
    for rid, results in records.items():
        write_results(res / f"{rid}.json", results)
    return res


def test_cli_fills_every_record(tmp_path, capsys):
    res = write_stage5(tmp_path / "data", {"rec-a": [result(0), result(1)], "rec-b": []})
    assert (
        main(["--config", str(stage6_config(tmp_path)), "--data-dir", str(tmp_path / "data")]) == 0
    )
    a = read_results(res / "rec-a.json")
    assert [r.device_pred for r in a] == [r.type_pred for r in a]
    assert read_results(res / "rec-b.json") == []
    assert not list(res.glob("*.tmp"))
    assert "1 written" in capsys.readouterr().out  # rec-b has nothing to fill


def test_cli_rerun_skips_done_records(tmp_path, capsys):
    res = write_stage5(tmp_path / "data", {"rec-a": [result(0)]})
    args = ["--config", str(stage6_config(tmp_path)), "--data-dir", str(tmp_path / "data")]
    assert main(args) == 0
    stamp = (res / "rec-a.json").stat().st_mtime_ns
    assert main(args) == 0
    assert (res / "rec-a.json").stat().st_mtime_ns == stamp
    assert "0 written, 1 skipped" in capsys.readouterr().out


def test_cli_smoke_takes_a_handful(tmp_path):
    res = write_stage5(tmp_path / "data", {f"rec-{i}": [result(0)] for i in range(5)})
    cfg = stage6_config(tmp_path, smoke=True)
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "data")]) == 0
    filled = [p.stem for p in sorted(res.glob("*.json")) if read_results(p)[0].device_pred]
    assert filled == ["rec-0", "rec-1", "rec-2"]


def test_cli_refuses_device_level(tmp_path, capsys):
    write_stage5(tmp_path / "data", {"rec-a": [result(0)]})
    cfg = stage6_config(tmp_path, level="device")
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "data")]) == 2
    assert "level: model" in capsys.readouterr().err


def test_cli_refuses_another_stage(tmp_path, capsys):
    cfg = tmp_path / "trk.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "run_id": "2026-11-22-as-4-test",
                "stage": 4,
                "inputs": ["rftrace-detections@v1"],
                "seed": 0,
                "track": {"method": "greedy", "max_df": 2e6, "max_gap": 2},
            }
        ),
        encoding="utf-8",
    )
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path)]) == 2
    assert "runs stage 6" in capsys.readouterr().err


def test_cli_needs_results(tmp_path, capsys):
    assert main(["--config", str(stage6_config(tmp_path)), "--data-dir", str(tmp_path)]) == 1
    assert "run stage 5 first" in capsys.readouterr().err
