"""Pipeline: planning and running stage CLIs in order, plus the whole chain on the fixtures."""

import shutil
from pathlib import Path

import pytest
import yaml

from rftrace import pipeline
from rftrace.config import RunConfig
from rftrace.contracts import (
    TrackResult,
    Vote,
    read_detections,
    read_frames_meta,
    read_results,
    read_tracks,
    write_results,
)
from rftrace.pipeline import (
    STAGES,
    PipelineError,
    StageCli,
    Step,
    main,
    missing_modules,
    plan,
    run,
    stage_cli,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
EXAMPLE_E2E = ROOT / "configs" / "example_e2e.yaml"
BLOCKS = {
    "1": "read",
    "2": "stft",
    "3": "detect",
    "4": "track",
    "5": "classify",
    "6": "fingerprint",
}


def stage_config(stage: str, *, smoke: bool = False, **overrides) -> dict:
    """Stage config with that stage's block taken from configs/example_e2e.yaml."""
    e2e = yaml.safe_load(EXAMPLE_E2E.read_text(encoding="utf-8"))
    block = BLOCKS[stage]
    return {
        "run_id": f"2026-11-22-as-{stage}-pipeline-test",
        "stage": int(stage),
        "inputs": e2e["inputs"] if stage == "1" else [f"rftrace-test-{block}@v1"],
        "seed": 0,
        "smoke": smoke,
        block: {**e2e[block], **overrides},
    }


def as_pair(stage: str, **kw) -> tuple[Path, RunConfig]:
    return Path(f"{BLOCKS[stage]}.yaml"), RunConfig.model_validate(stage_config(stage, **kw))


def write_config(tmp_path: Path, stage: str, **kw) -> Path:
    path = tmp_path / "configs" / f"{BLOCKS[stage]}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(stage_config(stage, **kw)), encoding="utf-8")
    return path


# --- plan --------------------------------------------------------------------------------------


def test_plan_sorts_by_stage_not_by_argument_order():
    steps = plan([as_pair("6"), as_pair("4"), as_pair("5")])
    assert [s.stage for s in steps] == ["4", "5", "6"]
    assert [s.cli.module for s in steps] == [
        "rftrace.track",
        "rftrace.classify",
        "rftrace.fingerprint",
    ]


def test_plan_covers_the_whole_chain():
    steps = plan([as_pair(s) for s in BLOCKS])
    assert [s.cli.out_folder for s in steps] == [
        "raw",
        "frames",
        "detections",
        "tracks",
        "results",
        "results",
    ]


def test_plan_refuses_a_gap():
    with pytest.raises(PipelineError, match="no config for stage 3, 4"):
        plan([as_pair("2"), as_pair("5")])


def test_plan_refuses_two_configs_for_one_stage():
    with pytest.raises(PipelineError, match="second config for stage 6"):
        plan([as_pair("6"), as_pair("6")])


def test_plan_refuses_an_e2e_config():
    e2e = yaml.safe_load(EXAMPLE_E2E.read_text(encoding="utf-8"))
    with pytest.raises(PipelineError, match="one config per stage"):
        plan([(EXAMPLE_E2E, RunConfig.model_validate(e2e))])


def test_plan_refuses_the_generator_it_is_not_a_chain_stage():
    path = ROOT / "configs" / "example_scenes.yaml"
    cfg = RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert cfg.stage == "scenes" and "scenes" in STAGES  # the kernel runs it, the chain does not
    with pytest.raises(PipelineError, match="one config per stage 1-6"):
        plan([(path, cfg), as_pair("2")])


def test_plan_refuses_mixed_smoke():
    with pytest.raises(PipelineError, match="smoke"):
        plan([as_pair("5", smoke=True), as_pair("6", smoke=False)])


def test_plan_refuses_nothing():
    with pytest.raises(PipelineError, match="no configs"):
        plan([])


def test_missing_modules_names_stages_without_a_cli(monkeypatch):
    monkeypatch.setitem(STAGES, "3", StageCli("rftrace.no_such_stage", "detections", gpu=True))
    steps = plan([as_pair("3"), as_pair("4")])
    assert "rftrace.no_such_stage" in missing_modules(steps)
    assert missing_modules(plan([as_pair("6")])) == []


def test_missing_dependency_of_a_stage_is_not_a_missing_cli(tmp_path, monkeypatch):
    pkg = tmp_path / "stage_with_bad_dep"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import no_such_dependency_xyz\n", encoding="utf-8")
    (pkg / "__main__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(STAGES, "3", StageCli("stage_with_bad_dep", "detections", gpu=False))
    with pytest.raises(PipelineError, match="no_such_dependency_xyz"):
        missing_modules(plan([as_pair("3")]))


def test_stage6_kernel_shape_follows_the_backend():
    _, stub = as_pair("6")  # the example_e2e block: backend stub
    assert stub.fingerprint is not None and stub.fingerprint.backend == "stub"
    assert (stage_cli("6", stub).gpu, stage_cli("6", stub).needs_iq) == (False, False)
    assert (STAGES["6"].gpu, STAGES["6"].needs_iq) == (True, True)  # cnn1d trains on raw IQ
    assert stage_cli("6", stub).module == STAGES["6"].module == "rftrace.fingerprint"
    assert stage_cli("4", None) is STAGES["4"]


# --- run ---------------------------------------------------------------------------------------


def test_run_calls_every_stage_like_the_kernel(tmp_path):
    calls = []
    steps = plan([as_pair("4"), as_pair("5"), as_pair("6")])
    assert run(steps, tmp_path, runner=lambda argv: calls.append(argv) or 0) == 0
    assert [argv[2] for argv in calls] == [
        "rftrace.track",
        "rftrace.classify",
        "rftrace.fingerprint",
    ]
    assert calls[0][1] == "-m"
    assert calls[0][3:] == ["--config", "track.yaml", "--data-dir", str(tmp_path)]


def test_run_stops_at_the_first_failure(tmp_path, capsys):
    calls = []

    def runner(argv: list[str]) -> int:
        calls.append(argv[2])
        return 3 if argv[2] == "rftrace.classify" else 0

    steps = plan([as_pair("4"), as_pair("5"), as_pair("6")])
    assert run(steps, tmp_path, runner=runner) == 3
    assert calls == ["rftrace.track", "rftrace.classify"]
    assert "stage 5 exited 3" in capsys.readouterr().err


def test_step_argv_uses_this_interpreter():
    step = Step("6", Path("fp.yaml"), STAGES["6"])
    assert step.argv(Path("data"))[0] == pipeline.sys.executable


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_refuses_a_missing_stage_cli_before_running_anything(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(STAGES, "5", StageCli("rftrace.no_such_stage", "results", gpu=True))
    ran = []
    monkeypatch.setattr(pipeline, "_subprocess", lambda argv: ran.append(argv) or 0)
    args = ["--data-dir", str(tmp_path)]
    for stage in ("5", "6"):
        args += ["--config", str(write_config(tmp_path, stage))]
    assert main(args) == 2
    assert ran == []
    assert "rftrace.no_such_stage" in capsys.readouterr().err


def test_cli_refuses_to_run_outside_the_repo_root(tmp_path, monkeypatch, capsys):
    configs = [str(write_config(tmp_path, "6"))]  # a stage whose CLI is on main
    ran = []
    monkeypatch.setattr(pipeline, "_subprocess", lambda argv: ran.append(argv) or 0)
    monkeypatch.chdir(tmp_path)  # no configs/data_rfuav_subset.yaml here
    args = ["--data-dir", str(tmp_path)] + [a for c in configs for a in ("--config", c)]
    assert main(args) == 2
    assert ran == []
    assert "repo root" in capsys.readouterr().err


def test_cli_reports_a_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("stage: 6\n", encoding="utf-8")
    assert main(["--config", str(bad), "--data-dir", str(tmp_path)]) == 2
    assert "run_id" in capsys.readouterr().err


def test_cli_runs_stage6_for_real(tmp_path, monkeypatch):
    """A real subprocess: `python -m rftrace.fingerprint` through the pipeline."""
    monkeypatch.chdir(ROOT)
    res = tmp_path / "data" / "results"
    res.mkdir(parents=True)
    vote = Vote(det_idx=0, frame_idx=4, type_pred="DJI MINI3", type_conf=0.7)
    stage5 = TrackResult(track_id=0, type_pred="DJI MINI3", type_conf=0.7, votes=[vote])
    write_results(res / "rec-a.json", [stage5])

    cfg = write_config(tmp_path, "6")
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "data")]) == 0
    (out,) = read_results(res / "rec-a.json")
    assert (out.device_pred, out.device_conf) == ("DJI MINI3", 0.7)


# --- the chain on the fixtures (issue #32 acceptance, stages 2-4) ------------------------------

# Per D11 the raw IQ is a cache that stage 1 rebuilds from Hugging Face, so the offline chain
# starts from the fixture's raw/. It stops at stage 4: the fixture is one 0.8 ms recording with
# one signal, all in the train split, so stage 5 has one crop to train on and no test split to
# score (it needs >= 2 training crops and scores the test split). Stages 5-6 on real records are
# checked by the Kaggle smoke run (#12); their own CLI tests cover them on data built in code.
CHAIN = ("2", "3", "4")


def fixture_frames() -> dict:
    """Stage 2 settings of the fixture. Its frames are 0.8 / 0.16 ms, not the contract's 10 / 2 ms
    (scripts/make_fixtures.py keeps all fixtures under 1 MB), so stage 2 cuts it the same way."""
    meta = read_frames_meta(next((FIXTURES / "frames").glob("*/meta.json")))
    keys = ("n_fft", "hop_length", "window", "frame_duration", "frame_overlap")
    return {k: getattr(meta, k) for k in keys}


def chain_not_ready() -> str | None:
    if not (FIXTURES / "raw").is_dir():
        return "tests/fixtures/raw/ is not there yet (P1-2, #7)"
    try:
        missing = missing_modules(plan([as_pair(s) for s in CHAIN]))
    except PipelineError as exc:  # a stage is there but its dependency is not
        return str(exc)
    if missing:
        return f"stage CLIs not merged yet: {', '.join(missing)}"
    return None


@pytest.mark.skipif(chain_not_ready() is not None, reason=str(chain_not_ready()))
def test_chain_on_fixtures_turns_raw_into_tracks(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # stages read repo paths, as in the kernel
    data = tmp_path / "data"
    shutil.copytree(FIXTURES / "raw", data / "raw")

    args = ["--data-dir", str(data)]
    for stage in CHAIN:
        overrides = fixture_frames() if stage == "2" else {}
        args += ["--config", str(write_config(tmp_path, stage, **overrides))]
    assert main(args) == 0

    ids = sorted(p.stem for p in (FIXTURES / "raw").glob("*.json"))
    assert sorted(p.stem for p in (data / "tracks").glob("*.json")) == ids
    for rid in ids:
        made = read_frames_meta(data / "frames" / rid / "meta.json")
        assert made.n_frames == read_frames_meta(FIXTURES / "frames" / rid / "meta.json").n_frames
        detections = read_detections(data / "detections" / f"{rid}.csv")
        assert len(detections) == len(read_detections(FIXTURES / "detections" / f"{rid}.csv"))
        tracks = read_tracks(data / "tracks" / f"{rid}.json")
        assert sum(len(t.detections) for t in tracks) == len(detections)
