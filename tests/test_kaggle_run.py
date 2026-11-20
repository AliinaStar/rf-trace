import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import kaggle_run
from rftrace.manifest import read_manifest

RUN_ID = "2026-11-15-as-4-loop-test"
CONFIG = f"""run_id: {RUN_ID}
stage: 4
question: does the loop work?
inputs:
  - rftrace-detections@v2
  - marta/rftrace-frames@v1
  - kitofrank/RFUAV@d91868143eb148bb5d87aa078e15ed3f8e1e7ed3
seed: 7
smoke: true
track:
  method: greedy
  max_df: 1000
  max_gap: 1
"""

# Stands in for `python -m rftrace.track`: copies detections to tracks, writes metrics and a
# diagnostic. FAKE_MODE=fail exits 3; FAKE_MODE=badmetric writes a metric stage 4 does not allow.
FAKE_STAGE = """import argparse, os, sys
from pathlib import Path
from rftrace.runtime import diagnostics_dir, smoke_records, write_metrics

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--data-dir", type=Path, required=True)
a = p.parse_args()
assert a.config.exists(), a.config
out = a.data_dir / "tracks"
out.mkdir(parents=True, exist_ok=True)
ids = smoke_records([f.stem for f in (a.data_dir / "detections").glob("*.csv")], smoke=True)
for rid in ids:
    (out / f"{rid}.json").write_text("[]")
mode = os.environ.get("FAKE_MODE")
if mode == "fail":
    sys.exit(3)
if mode == "garbled":
    (Path(os.environ["RFTRACE_RUN_DIR"]) / "metrics.json").write_text("{not json")
    sys.exit(0)
write_metrics({"map50": 0.5} if mode == "badmetric" else {"idf1": 0.75})
(diagnostics_dir() / "id_switches.csv").write_text("record_id,n\\n")
"""


def make_repo(root: Path) -> Path:
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "trk_test.yaml").write_text(CONFIG, encoding="utf-8")
    (root / "configs" / "data_subset.yaml").write_text("a: 1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    return root


@pytest.fixture
def fake_stage(tmp_path, monkeypatch):
    pkg = tmp_path / "pkgs" / "fakestage"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(FAKE_STAGE, encoding="utf-8")
    monkeypatch.setitem(kaggle_run.STAGES, "4", kaggle_run.StageCli("fakestage", "tracks", False))
    return tmp_path / "pkgs"


def build(tmp_path: Path) -> Path:
    repo = make_repo(tmp_path / "repo")
    cfg = kaggle_run.load_config(repo / "configs" / "trk_test.yaml")
    return kaggle_run.build(
        repo, "configs/trk_test.yaml", cfg, "4", "someone", "abc1234", tmp_path / "build"
    )


def runner_constants(kernel_dir: Path) -> dict:
    tree = ast.parse((kernel_dir / "runner.py").read_text(encoding="utf-8"))
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.isupper()
        and isinstance(node.value, ast.Constant | ast.Dict | ast.List)
    }


def run_kernel(tmp_path: Path, kernel_dir: Path, pkgs: Path, mode: str = "") -> tuple[int, Path]:
    inputs = tmp_path / "inputs" / "rftrace-detections"
    inputs.mkdir(parents=True)
    for rid in ["r4", "r1", "r3", "r2"]:
        (inputs / f"{rid}.csv").write_text("x\n", encoding="utf-8")
    (tmp_path / "inputs" / "marta" / "rftrace-frames").mkdir(parents=True)
    out = tmp_path / "working"
    env = {
        **os.environ,
        "RFTRACE_RUNNER_DRY": "1",
        "RFTRACE_RUNNER_REPO": str(tmp_path / "krepo"),
        "RFTRACE_RUNNER_DATA": str(tmp_path / "kdata"),
        "RFTRACE_RUNNER_OUT": str(out),
        "RFTRACE_RUNNER_INPUTS": str(tmp_path / "inputs"),
        "PYTHONPATH": os.pathsep.join([str(pkgs), os.environ.get("PYTHONPATH", "")]),
        "FAKE_MODE": mode,
    }
    proc = subprocess.run(
        [sys.executable, str(kernel_dir / "runner.py")], env=env, capture_output=True, text=True
    )
    return proc.returncode, out


def test_slug_is_the_run_id_and_too_long_is_refused():
    assert kaggle_run.kernel_slug(RUN_ID) == f"rftrace-{RUN_ID}"
    with pytest.raises(ValueError, match="over 50"):
        kaggle_run.kernel_slug("2026-11-15-as-4-" + "x" * 40)


def test_only_kaggle_versions_are_mounted_owner_defaults_to_user():
    inputs = ["rftrace-detections@v2", "marta/rftrace-frames@v1", "kitofrank/RFUAV@d9186"]
    assert kaggle_run.mounts(inputs, "me") == [
        {
            "handle": "me/rftrace-detections/versions/2",
            "name": "rftrace-detections",
            "folder": "detections",
        },
        {
            "handle": "marta/rftrace-frames/versions/1",
            "name": "marta/rftrace-frames",
            "folder": "frames",
        },
    ]


def test_dry_run_renders_metadata_runner_and_run_record(tmp_path):
    kernel_dir = build(tmp_path)
    assert kernel_dir == tmp_path / "build" / RUN_ID
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == f"someone/rftrace-{RUN_ID}"
    assert meta["is_private"] and meta["enable_internet"] and not meta["enable_gpu"]
    const = runner_constants(kernel_dir)
    assert const["MODULE"] == "rftrace.track"
    assert const["STAGE"] == "4" and const["COMMIT"] == "abc1234"
    assert const["CONFIG"] == "configs/trk_test.yaml" and const["OUT_FOLDER"] == "tracks"
    assert set(const["FILES"]) == {
        "configs/trk_test.yaml",
        "configs/data_subset.yaml",
        "pyproject.toml",
    }
    assert len(const["INPUTS"]) == 3 and len(const["MOUNTS"]) == 2
    run = json.loads((kernel_dir / "run.json").read_text(encoding="utf-8"))
    assert run["kernel"] == f"someone/rftrace-{RUN_ID}" and run["config"] == "configs/trk_test.yaml"


def test_kernel_puts_7zz_on_path_on_kaggle_only(tmp_path):
    kernel_dir = build(tmp_path)
    tree = ast.parse((kernel_dir / "runner.py").read_text(encoding="utf-8"))
    assert "ensure_7zz" in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert runner_constants(kernel_dir)["SEVENZIP_URL"].startswith("https://www.7-zip.org/")
    (not_dry,) = [
        n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not DRY"
    ]
    calls = {ast.unparse(s.value) for s in not_dry.body if isinstance(s, ast.Expr)}
    assert calls == {"install()", "ensure_7zz()"}


def test_kernel_writes_outputs_and_a_valid_manifest(tmp_path, fake_stage):
    code, out = run_kernel(tmp_path, build(tmp_path), fake_stage)
    assert code == 0
    m = read_manifest(out / "manifest.json")
    assert (m.run_id, m.stage, m.commit) == (RUN_ID, "4", "abc1234")
    assert (m.seed, m.smoke) == (7, True)
    assert m.metrics == {"idf1": 0.75}
    assert m.diagnostics == ["diagnostics/id_switches.csv"]
    assert set(m.seconds) == {"4"} and m.ended_at >= m.started_at
    assert m.inputs[2].startswith("kitofrank/RFUAV@")
    kept = sorted(p.name for p in (out / "data" / "tracks").iterdir())
    assert kept == ["r1.json", "r2.json", "r3.json"]  # smoke: first 3 sorted


def test_failed_stage_fails_the_kernel_but_writes_the_manifest(tmp_path, fake_stage):
    code, out = run_kernel(tmp_path, build(tmp_path), fake_stage, mode="fail")
    assert code != 0
    assert read_manifest(out / "manifest.json").metrics == {}


def test_metric_the_stage_does_not_allow_fails_the_kernel(tmp_path, fake_stage):
    code, out = run_kernel(tmp_path, build(tmp_path), fake_stage, mode="badmetric")
    assert code != 0
    assert read_manifest(out / "manifest.json").metrics == {}


def test_unreadable_metrics_fail_the_kernel_but_write_the_manifest(tmp_path, fake_stage):
    code, out = run_kernel(tmp_path, build(tmp_path), fake_stage, mode="garbled")
    assert code != 0
    assert read_manifest(out / "manifest.json").metrics == {}


def test_two_inputs_for_one_data_folder_are_refused():
    with pytest.raises(ValueError, match="two inputs for data/detections"):
        kaggle_run.mounts(["rftrace-detections@v1", "marta/rftrace-detections@v2"], "me")


def test_only_origin_counts_as_pushed(monkeypatch):
    import kaggle_common

    branches = {"x": "  pr/38-head  upstream/main", "y": "  pr/38-head  origin/main"}
    monkeypatch.setattr(kaggle_common, "git", lambda *args, root: branches[args[-1]])
    assert not kaggle_common.is_pushed("x")
    assert kaggle_common.is_pushed("y")


@pytest.fixture
def repo_state(tmp_path, monkeypatch):
    """A clean, pushed repo unless a test changes it; git itself is never called."""
    repo = make_repo(tmp_path / "repo")
    state = {"dirty": "", "pushed": True}
    monkeypatch.setattr(kaggle_run, "dirty", lambda paths, root: state["dirty"])
    monkeypatch.setattr(kaggle_run, "is_pushed", lambda commit, root: state["pushed"])
    monkeypatch.setattr(kaggle_run, "git", lambda *args, root: "abc1234def")
    return repo, state


def test_check_passes_on_a_clean_pushed_head(repo_state):
    repo, _ = repo_state
    cfg, commit = kaggle_run.check("4", "configs/trk_test.yaml", root=repo)
    assert cfg.run_id == RUN_ID and commit == "abc1234def"


def test_refuses_an_unpushed_commit(repo_state):
    repo, state = repo_state
    state["pushed"] = False
    with pytest.raises(SystemExit, match="push HEAD"):
        kaggle_run.check("4", "configs/trk_test.yaml", root=repo)


def test_refuses_uncommitted_files(repo_state):
    repo, state = repo_state
    state["dirty"] = " M src/rftrace/track/greedy.py"
    with pytest.raises(SystemExit, match="commit these first"):
        kaggle_run.check("4", "configs/trk_test.yaml", root=repo)


def test_refuses_a_stage_that_does_not_match_the_config(repo_state):
    repo, _ = repo_state
    with pytest.raises(SystemExit, match="but --stage 3"):
        kaggle_run.check("3", "configs/trk_test.yaml", root=repo)


def test_refuses_an_invalid_config(repo_state):
    repo, _ = repo_state
    (repo / "configs" / "bad.yaml").write_text("run_id: nope\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="run_id"):
        kaggle_run.check("4", "configs/bad.yaml", root=repo)


def test_main_dry_run_does_not_push(repo_state, monkeypatch, tmp_path):
    repo, _ = repo_state
    monkeypatch.setattr(kaggle_run, "ROOT", repo)
    monkeypatch.setattr(kaggle_run, "BUILD", tmp_path / "build")
    calls = []
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **k: calls.append(a))
    args = ["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me", "--dry-run"]
    kaggle_run.main(args)
    assert calls == []
    assert (tmp_path / "build" / RUN_ID / "runner.py").exists()


@pytest.fixture
def no_kaggle_user(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "no-kaggle"))


def test_dry_run_needs_no_kaggle_user(repo_state, monkeypatch, tmp_path, no_kaggle_user):
    repo, _ = repo_state
    monkeypatch.setattr(kaggle_run, "ROOT", repo)
    monkeypatch.setattr(kaggle_run, "BUILD", tmp_path / "build")
    kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml", "--dry-run"])
    meta = json.loads((tmp_path / "build" / RUN_ID / "kernel-metadata.json").read_text("utf-8"))
    assert meta["id"] == f"{kaggle_run.DRY_RUN_USER}/rftrace-{RUN_ID}"


def test_push_still_needs_a_kaggle_user(repo_state, monkeypatch, no_kaggle_user):
    repo, _ = repo_state
    monkeypatch.setattr(kaggle_run, "ROOT", repo)
    with pytest.raises(SystemExit, match="no Kaggle user"):
        kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml"])
