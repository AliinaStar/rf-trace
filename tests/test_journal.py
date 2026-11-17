import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "journal", Path(__file__).resolve().parents[1] / "scripts" / "journal.py"
)
journal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(journal)


def entry(**over):
    base = {
        "_file": "2026-10-10-as-cls-vote",
        "run_id": "2026-10-10-as-cls-vote",
        "who": "as",
        "stage": 5,
        "status": "done",
        "commit": "abc1234",
        "config": "configs/cls_vote.yaml",
        "inputs": ["rftrace-tracks@v1"],
        "metrics": {"acc_frame": 0.78, "acc_vote": 0.86, "gain_pp": 8.0},
    }
    return base | over


def test_valid_entry_passes():
    assert journal.validate(entry()) == []


def test_unknown_initials_fail():
    assert any("who" in e for e in journal.validate(entry(who="xx")))


def test_unknown_status_fails():
    assert any("status" in e for e in journal.validate(entry(status="precondition")))


def test_metric_from_another_stage_fails():
    assert any("map50" in e for e in journal.validate(entry(metrics={"map50": 0.5})))


def test_snr_curve_of_allowed_metric_passes():
    assert journal.validate(entry(metrics={"acc_vote_by_snr": {0: 0.7, 10: 0.9}})) == []


def test_done_without_commit_fails():
    assert any("commit" in e for e in journal.validate(entry(commit=None)))


def test_planned_without_commit_passes():
    assert journal.validate(entry(status="planned", commit=None)) == []


def test_current_state_picks_latest_done():
    older = entry()
    newer = entry(_file="2026-10-12-as-cls-vote", metrics={"acc_vote": 0.9})
    failed = entry(_file="2026-10-13-as-cls-vote", status="failed")
    rows = journal.current_state([older, newer, failed])
    assert any("2026-10-12-as-cls-vote" in r for r in rows)
    assert not any("2026-10-13" in r for r in rows)


def test_snr_curve_given_as_a_number_fails():
    assert any(
        "must be a map" in e for e in journal.validate(entry(metrics={"acc_vote_by_snr": 0.9}))
    )


def test_planned_entry_with_null_metrics_passes():
    assert journal.validate(entry(status="planned", metrics={"acc_vote": None})) == []
