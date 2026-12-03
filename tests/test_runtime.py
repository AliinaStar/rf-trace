import json

import pytest

from rftrace import runtime


def test_smoke_takes_the_first_records_sorted():
    ids = ["r5", "r1", "r4", "r2", "r3", "r1"]
    assert runtime.smoke_records(ids, smoke=True) == ["r1", "r2", "r3"][: runtime.SMOKE_RECORDS]


def test_without_smoke_all_records_sorted_once():
    assert runtime.smoke_records(["b", "a", "b"], smoke=False) == ["a", "b"]


def test_smoke_with_fewer_records_than_the_limit():
    assert runtime.smoke_records(["only"], smoke=True) == ["only"]


def test_off_kaggle_metrics_and_diagnostics_are_skipped(monkeypatch):
    monkeypatch.delenv(runtime.RUN_DIR_ENV, raising=False)
    assert runtime.write_metrics({"idf1": 0.9}) is None
    assert runtime.diagnostics_dir() is None


def test_in_a_kernel_metrics_and_diagnostics_go_to_the_run_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(runtime.RUN_DIR_ENV, str(tmp_path / "run"))
    path = runtime.write_metrics({"idf1": 0.9})
    assert json.loads(path.read_text(encoding="utf-8")) == {"idf1": 0.9}
    assert runtime.diagnostics_dir() == tmp_path / "run" / "diagnostics"
    assert (tmp_path / "run" / "diagnostics").is_dir()


def test_iq_pending_is_zero_off_kaggle(monkeypatch):
    monkeypatch.delenv(runtime.IQ_PENDING_ENV, raising=False)
    assert runtime.iq_pending() == 0


def test_iq_pending_reads_the_kernel_count(monkeypatch):
    monkeypatch.setenv(runtime.IQ_PENDING_ENV, "3")
    assert runtime.iq_pending() == 3


@pytest.mark.parametrize("value", ["x", "-1"])
def test_iq_pending_refuses_a_bad_count(monkeypatch, value):
    monkeypatch.setenv(runtime.IQ_PENDING_ENV, value)
    with pytest.raises(ValueError, match=runtime.IQ_PENDING_ENV):
        runtime.iq_pending()


def test_smoke_per_split_takes_a_handful_of_every_split():
    splits = {f"{s}-{i}": s for s in ("train", "val", "test") for i in range(5)}
    picked = runtime.smoke_per_split(splits, smoke=True)
    assert sorted(picked) == picked and len(picked) == 3 * runtime.SMOKE_RECORDS
    assert {splits[r] for r in picked} == {"train", "val", "test"}
    assert runtime.smoke_per_split(splits, smoke=False) == sorted(splits)


def test_training_refuses_cpu_unless_the_tests_allow_it(monkeypatch):
    assert runtime.train_on_cuda(True) is True
    monkeypatch.delenv(runtime.ALLOW_CPU_TRAINING_ENV, raising=False)
    with pytest.raises(SystemExit, match="refusing to train on CPU"):
        runtime.train_on_cuda(False)
    monkeypatch.setenv(runtime.ALLOW_CPU_TRAINING_ENV, "1")
    assert runtime.train_on_cuda(False) is False
