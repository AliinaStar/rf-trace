"""scripts/kaggle_common.py `kernel_output`: a 429 is waited out, anything else is not."""

import subprocess

import pytest

import kaggle_common


def fake_cli(monkeypatch, answers):
    """`subprocess.run` failing with the given stderr texts in turn (None: success)."""
    calls, waits = [], []

    def run(cmd, **kw):
        calls.append(cmd)
        err = answers[len(calls) - 1]
        if err is not None:
            raise subprocess.CalledProcessError(1, cmd, output="", stderr=err)

    monkeypatch.setattr(kaggle_common.subprocess, "run", run)
    monkeypatch.setattr(kaggle_common.time, "sleep", waits.append)
    return calls, waits


TOO_MANY = "429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/..."


def test_a_429_is_tried_again_after_a_growing_wait(tmp_path, monkeypatch):
    calls, waits = fake_cli(monkeypatch, [TOO_MANY, TOO_MANY, None])
    kaggle_common.kernel_output("u/k", tmp_path, r"^manifest\.json$", wait_s=10)
    assert len(calls) == 3
    assert waits == [10, 20]
    assert calls[0][-2:] == ["--file-pattern", r"^manifest\.json$"]
    assert calls[0][calls[0].index("--page-size") + 1] == "200"


def test_other_errors_are_not_tried_again(tmp_path, monkeypatch):
    calls, waits = fake_cli(monkeypatch, ["403 Forbidden"])
    with pytest.raises(subprocess.CalledProcessError):
        kaggle_common.kernel_output("u/k", tmp_path, "x")
    assert len(calls) == 1 and waits == []


def test_it_gives_up_after_the_last_try(tmp_path, monkeypatch):
    calls, waits = fake_cli(monkeypatch, [TOO_MANY] * 3)
    with pytest.raises(subprocess.CalledProcessError):
        kaggle_common.kernel_output("u/k", tmp_path, "x", tries=3, wait_s=1)
    assert len(calls) == 3 and waits == [1, 2]
