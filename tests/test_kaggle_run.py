import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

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


def run_kernel(
    tmp_path: Path, kernel_dir: Path, pkgs: Path, mode: str = "", nested: bool = False
) -> tuple[int, Path]:
    inputs = tmp_path / "inputs" / "rftrace-detections"
    if nested:  # a dataset made from a whole kernel output in the Kaggle UI
        (inputs / "diagnostics").mkdir(parents=True)
        inputs = inputs / "data" / "detections"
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
            "kind": "dataset",
            "handle": "me/rftrace-detections/versions/2",
            "name": "rftrace-detections",
            "folder": "detections",
            "src_folder": "detections",
            "sub": "",
        },
        {
            "kind": "dataset",
            "handle": "marta/rftrace-frames/versions/1",
            "name": "marta/rftrace-frames",
            "folder": "frames",
            "src_folder": "frames",
            "sub": "",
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


# --- Stages that read raw IQ (D11): stage 1 per archive, then the stage, then delete the IQ ---

REVISION = "abc123"
STFT_ID = "2026-11-29-as-2-iq-test"
STFT_CONFIG = f"""run_id: {STFT_ID}
stage: 2
inputs:
  - kitofrank/RFUAV@{REVISION}
seed: 0
smoke: SMOKE
stft: {{n_fft: 64, hop_length: 64, window: hann, vmin: -100.0, vmax: -40.0}}
"""
READ_CONFIG = f"""run_id: 2026-11-29-as-1-iq-read
stage: 1
inputs:
  - kitofrank/RFUAV@{REVISION}
seed: 0
smoke: false
read:
  subset: configs/subset_test.yaml
  threshold: {{nfft: 64, pool_rows: 4, noise_percentile: 20, margin_db: 8.0,
              min_area_cells: 2, closing: 1, edge_mhz: 0.0}}
"""
SUBSET = {
    "source": "kitofrank/RFUAV",
    "revision": REVISION,
    "slice_s": 1.0,
    "smoke_records": ["rfuav-b-s2-pack1-01", "rfuav-b-s2-pack1-02"],
    "models": [
        {
            "model": "A",
            "archive": "A.rar",
            "sessions": [
                {
                    "session_id": "rfuav-a-s1",
                    "pack": "A/pack1",
                    "xml": "A/pack1.xml",
                    "slices": [{"start": 0, "split": "train"}, {"start": 1, "split": "test"}],
                }
            ],
        },
        {
            "model": "B",
            "archive": "B.rar",
            "sessions": [
                {
                    "session_id": "rfuav-b-s2",
                    "pack": "B/pack1",
                    "xml": "B/pack1.xml",
                    "slices": [{"start": s, "split": "train"} for s in (0, 1, 2)],
                }
            ],
        },
    ],
}
IDS = {
    "A.rar": ["rfuav-a-s1-pack1-00", "rfuav-a-s1-pack1-01"],
    "B.rar": ["rfuav-b-s2-pack1-00", "rfuav-b-s2-pack1-01", "rfuav-b-s2-pack1-02"],
}

# Stands in for `python -m rftrace.io`: the real stage 1 CLI with a fake download (small noise
# slices), so the per-archive configs the runner writes are read by stage 1's own code.
# FAKE_MODE=fail1 fails the download of B.rar.
FAKE_READ = """import json, os
import numpy as np
from rftrace.io.__main__ import main

XML = "<S><SampleRate>2000</SampleRate><CenterFrequency>1e9</CenterFrequency></S>"


def fetch(source, revision, archive, members, dest):
    with open(os.environ["FAKE_LOG"], "a") as log:
        log.write(json.dumps(["fetch", archive]) + "\\n")
    if os.environ.get("FAKE_MODE") == "fail1" and archive == "B.rar":
        raise SystemExit(4)
    rng = np.random.default_rng(0)
    for m in members:
        path = dest / m
        path.parent.mkdir(parents=True, exist_ok=True)
        if m.endswith(".xml"):
            path.write_text(XML)
        else:
            iq = rng.standard_normal(2000) + 1j * rng.standard_normal(2000)
            iq.astype(np.complex64).tofile(path)


raise SystemExit(main(fetch=fetch))
"""

# Stands in for `python -m rftrace.spectrogram`: logs which IQ is on disk, writes frames/<id>/
# for every raw .json without them and skips done records without opening their .npy.
# FAKE_MODE=fail2 exits 5 after the first archive.
FAKE_STFT = """import argparse, json, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--data-dir", type=Path, required=True)
a = p.parse_args()
raw = a.data_dir / "raw"
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["stage", sorted(f.stem for f in raw.glob("*.npy"))]) + "\\n")
with open(os.environ["FAKE_LOG"] + ".pending", "a") as log:
    log.write(os.environ.get("RFTRACE_IQ_PENDING", "unset") + "\\n")
for meta in sorted(raw.glob("*.json")):
    done = a.data_dir / "frames" / meta.stem / "meta.json"
    if done.exists():
        continue
    assert (raw / f"{meta.stem}.npy").exists(), meta.stem
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text("{}")
if os.environ.get("FAKE_MODE") == "fail2":
    sys.exit(5)
"""


def make_iq_repo(root: Path, smoke: bool = False) -> Path:
    (root / "configs").mkdir(parents=True)
    stft = STFT_CONFIG.replace("SMOKE", str(smoke).lower())
    (root / "configs" / "stft_test.yaml").write_text(stft, encoding="utf-8")
    (root / "configs" / "read_test.yaml").write_text(READ_CONFIG, encoding="utf-8")
    (root / "configs" / "subset_test.yaml").write_text(yaml.safe_dump(SUBSET), encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    return root


@pytest.fixture
def fake_iq_stages(tmp_path, monkeypatch):
    pkgs = tmp_path / "pkgs"
    for name, main in [("fakeread", FAKE_READ), ("fakestft", FAKE_STFT)]:
        (pkgs / name).mkdir(parents=True)
        (pkgs / name / "__init__.py").write_text("", encoding="utf-8")
        (pkgs / name / "__main__.py").write_text(main, encoding="utf-8")
    monkeypatch.setitem(kaggle_run.STAGES, "1", kaggle_run.StageCli("fakeread", "raw", False))
    fake = kaggle_run.StageCli("fakestft", "frames", False, needs_iq=True)
    monkeypatch.setitem(kaggle_run.STAGES, "2", fake)
    return pkgs


def build_iq(tmp_path: Path, smoke: bool = False) -> Path:
    repo = make_iq_repo(tmp_path / "repo", smoke)
    cfg = kaggle_run.load_config(repo / "configs" / "stft_test.yaml")
    return kaggle_run.build(
        repo, "configs/stft_test.yaml", cfg, "2", "me", "abc1234", tmp_path / "build",
        raw_config="configs/read_test.yaml",
    )  # fmt: skip


def run_iq_kernel(tmp_path: Path, kernel_dir: Path, pkgs: Path, mode: str = ""):
    (tmp_path / "inputs").mkdir(exist_ok=True)
    log = tmp_path / "fake.log"
    env = {
        **os.environ,
        "RFTRACE_RUNNER_DRY": "1",
        "RFTRACE_RUNNER_REPO": str(tmp_path / "krepo"),
        "RFTRACE_RUNNER_DATA": str(tmp_path / "kdata"),
        "RFTRACE_RUNNER_OUT": str(tmp_path / "working"),
        "RFTRACE_RUNNER_INPUTS": str(tmp_path / "inputs"),
        "PYTHONPATH": os.pathsep.join([str(pkgs), os.environ.get("PYTHONPATH", "")]),
        "FAKE_MODE": mode,
        "FAKE_LOG": str(log),
    }
    proc = subprocess.run(
        [sys.executable, str(kernel_dir / "runner.py")], env=env, capture_output=True, text=True
    )
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return proc, tmp_path / "working", [json.loads(line) for line in lines]


def step_files(step: dict) -> tuple[dict, dict]:
    """The stage 1 config of a step and the subset it points at, parsed."""
    files = {rel: yaml.safe_load(text) for rel, text in step["files"].items()}
    config = files[step["config"]]
    return config, files[config["read"]["subset"]]


def test_iq_steps_split_the_subset_by_archive_into_stage_1_configs(tmp_path, fake_iq_stages):
    const = runner_constants(build_iq(tmp_path))
    steps = const["IQ_STEPS"]
    assert [(s["archive"], s["records"]) for s in steps] == list(IDS.items())
    assert const["RAW_CONFIG"] == "configs/read_test.yaml" and const["IQ_MODULE"] == "fakeread"
    for step, archive in zip(steps, IDS, strict=True):
        config, subset = step_files(step)
        assert config["smoke"] is False and config["read"]["threshold"]["nfft"] == 64
        assert [m["archive"] for m in subset["models"]] == [archive]
        assert "smoke_records" not in subset and subset["revision"] == REVISION
    run = json.loads((tmp_path / "build" / STFT_ID / "run.json").read_text(encoding="utf-8"))
    assert run["raw_config"] == "configs/read_test.yaml"


def test_smoke_rebuilds_only_the_archives_of_the_smoke_records(tmp_path, fake_iq_stages):
    (step,) = runner_constants(build_iq(tmp_path, smoke=True))["IQ_STEPS"]
    assert step["archive"] == "B.rar" and step["records"] == SUBSET["smoke_records"]
    config, subset = step_files(step)
    assert config["smoke"] is True and subset["smoke_records"] == SUBSET["smoke_records"]


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("smoke", [True, False])
def test_records_are_picked_as_stage_1_picks_them(tmp_path, monkeypatch, smoke, listed):
    from rftrace.io import rfuav

    subset = SUBSET if listed else {k: v for k, v in SUBSET.items() if k != "smoke_records"}
    converted: dict[str, list[str]] = {}
    monkeypatch.setattr(
        rfuav,
        "_convert_one",
        lambda job, src, threshold, data_dir: converted.setdefault(job.archive, []).append(
            job.record_id
        ),
    )
    rfuav.convert(subset, None, tmp_path, smoke=smoke, fetch=lambda *args: None)
    assert kaggle_run.chosen_by_archive(subset, smoke) == converted
    if smoke and not listed:  # the first sorted ids of the whole subset
        assert converted == {"A.rar": IDS["A.rar"], "B.rar": IDS["B.rar"][:1]}


def test_a_subset_outside_configs_or_with_no_records_is_refused(tmp_path, fake_iq_stages):
    repo = make_iq_repo(tmp_path / "repo")
    cfg = kaggle_run.load_config(repo / "configs" / "stft_test.yaml")
    read = repo / "configs" / "read_test.yaml"
    args = (repo, "configs/stft_test.yaml", cfg, "2", "me", "c0ffee1", tmp_path / "b")
    read.write_text(READ_CONFIG.replace("configs/subset_test.yaml", "elsewhere/subset.yaml"))
    with pytest.raises(ValueError, match="keep read.subset under configs/"):
        kaggle_run.build(*args, "configs/read_test.yaml")
    read.write_text(READ_CONFIG)
    (repo / "configs" / "subset_test.yaml").write_text(yaml.safe_dump({**SUBSET, "models": []}))
    with pytest.raises(ValueError, match="selects no records"):
        kaggle_run.build(*args, "configs/read_test.yaml")


def test_real_subset_and_read_config_plan_every_slice_once():
    root = kaggle_run.ROOT
    steps = kaggle_run.iq_steps(root, "configs/example_read.yaml", smoke=False)
    subset = yaml.safe_load((root / "configs" / "data_rfuav_subset.yaml").read_text("utf-8"))
    records = [r for s in steps for r in s["records"]]
    assert len(records) == len(set(records)) == subset["slices_total"]
    assert len(steps) == len(subset["models"])
    (smoke,) = kaggle_run.iq_steps(root, "configs/example_read.yaml", smoke=True)
    assert smoke["archive"] == "YUNZHUO H16.rar" and smoke["records"] == subset["smoke_records"]


def test_kernel_interleaves_stage_1_and_the_stage_and_keeps_no_iq(tmp_path, fake_iq_stages):
    proc, out, events = run_iq_kernel(tmp_path, build_iq(tmp_path), fake_iq_stages)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # One archive at a time: while the stage runs, only that archive's IQ is on disk.
    assert events == [
        ["fetch", "A.rar"],
        ["stage", IDS["A.rar"]],
        ["fetch", "B.rar"],
        ["stage", IDS["B.rar"]],
    ]
    every = sorted(IDS["A.rar"] + IDS["B.rar"])
    assert not list((tmp_path / "kdata" / "raw").glob("*.npy"))
    assert sorted(p.name for p in (out / "data" / "raw").iterdir()) == [f"{r}.json" for r in every]
    assert sorted(p.name for p in (out / "data" / "frames").iterdir()) == every
    m = read_manifest(out / "manifest.json")
    assert m.raw_config == "configs/read_test.yaml" and set(m.seconds) == {"1", "2"}
    assert m.diagnostics == ["diagnostics/iq_cache.csv"]
    rows = (out / "diagnostics" / "iq_cache.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("archive,records,")
    assert [r.split(",")[:2] for r in rows[1:]] == [['"A.rar"', "2"], ['"B.rar"', "3"]]


def test_kernel_tells_the_stage_how_many_archives_are_still_to_come(tmp_path, fake_iq_stages):
    proc, _, _ = run_iq_kernel(tmp_path, build_iq(tmp_path), fake_iq_stages)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pending = (tmp_path / "fake.log.pending").read_text(encoding="utf-8").split()
    assert pending == ["1", "0"]  # after A.rar one archive is left, after B.rar none


def test_smoke_kernel_converts_and_keeps_only_the_smoke_records(tmp_path, fake_iq_stages):
    proc, out, events = run_iq_kernel(tmp_path, build_iq(tmp_path, smoke=True), fake_iq_stages)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert events == [["fetch", "B.rar"], ["stage", SUBSET["smoke_records"]]]
    kept = sorted(p.stem for p in (out / "data" / "raw").iterdir())
    assert kept == SUBSET["smoke_records"]
    assert read_manifest(out / "manifest.json").smoke


def test_failed_stage_1_stops_the_kernel_before_the_stage(tmp_path, fake_iq_stages):
    proc, out, events = run_iq_kernel(tmp_path, build_iq(tmp_path), fake_iq_stages, "fail1")
    assert proc.returncode != 0 and "stage 1 for 'B.rar' failed" in proc.stderr
    assert events[-1] == ["fetch", "B.rar"]  # the stage did not run on B
    m = read_manifest(out / "manifest.json")
    assert m.raw_config == "configs/read_test.yaml" and set(m.seconds) == {"1", "2"}
    assert not (out / "data" / "raw").exists()  # no rftrace-raw from a failed run


def test_failed_stage_stops_after_its_archive_and_deletes_the_iq(tmp_path, fake_iq_stages):
    proc, out, events = run_iq_kernel(tmp_path, build_iq(tmp_path), fake_iq_stages, "fail2")
    assert proc.returncode != 0 and "stage 2 after 'A.rar' failed" in proc.stderr
    assert events == [["fetch", "A.rar"], ["stage", IDS["A.rar"]]]
    assert not list((tmp_path / "kdata" / "raw").glob("*.npy"))
    assert (out / "manifest.json").exists()


@pytest.mark.parametrize(
    ("raw_config", "edit", "message"),
    [
        (None, None, "pass --raw-config"),
        ("configs/stft_test.yaml", None, "stage 2, not 1"),
        ("configs/read_test.yaml", ("read_test", "  - other/HF@x\n"), "must list"),
        ("configs/read_test.yaml", ("stft_test", "  - rftrace-raw@v1\n"), "drop the rftrace-raw"),
    ],
)
def test_a_stage_that_reads_iq_refuses_what_cannot_rebuild_it(
    tmp_path, fake_iq_stages, raw_config, edit, message
):
    repo = make_iq_repo(tmp_path / "repo")
    if edit:  # add an input to one of the two configs
        path = repo / "configs" / f"{edit[0]}.yaml"
        path.write_text(path.read_text().replace("inputs:\n", "inputs:\n" + edit[1]))
    cfg = kaggle_run.load_config(repo / "configs" / "stft_test.yaml")
    with pytest.raises(ValueError, match=message):
        kaggle_run.build(
            repo, "configs/stft_test.yaml", cfg, "2", "me", "c0ffee1", tmp_path / "b", raw_config
        )


def test_a_stage_that_reads_no_iq_refuses_a_raw_config(tmp_path):
    repo = make_repo(tmp_path / "repo")
    cfg = kaggle_run.load_config(repo / "configs" / "trk_test.yaml")
    with pytest.raises(ValueError, match="reads no raw IQ"):
        kaggle_run.build(
            repo, "configs/trk_test.yaml", cfg, "4", "me", "c0ffee1", tmp_path / "b", "configs/x"
        )


def test_check_also_needs_the_raw_config_committed(repo_state, monkeypatch):
    repo, _ = repo_state
    seen = []
    monkeypatch.setattr(kaggle_run, "dirty", lambda paths, root: seen.extend(paths) or "")
    kaggle_run.check("4", "configs/trk_test.yaml", root=repo, raw_config="elsewhere/read.yaml")
    assert "elsewhere/read.yaml" in seen


def _detect_config(backend: str) -> kaggle_run.RunConfig:
    yolo = {"weights": "yolov8n.pt", "epochs": 1, "imgsz": 640, "batch_size": 16, "conf": 0.25,
            "iou": 0.7}  # fmt: skip
    detect = {"backend": backend, **({"yolo": yolo} if backend == "yolo" else {})}
    return kaggle_run.RunConfig.model_validate(
        {
            "run_id": "2026-12-01-mh-3-gpu-test",
            "stage": 3,
            "inputs": ["rftrace-frames@v1"],
            "seed": 0,
            "detect": detect,
        }  # fmt: skip
    )


def test_stage_3_asks_for_a_gpu_only_for_yolo():
    assert kaggle_run.stage_cli("3", _detect_config("oracle")).gpu is False
    assert kaggle_run.stage_cli("3", _detect_config("yolo")).gpu is True
    assert kaggle_run.stage_cli("5", _detect_config("oracle")).gpu is kaggle_run.STAGES["5"].gpu


# --- rftrace without a GitHub token: the wheel dataset and the attached inputs -----------------


def test_kernel_attaches_the_wheel_dataset_and_every_input(tmp_path):
    kernel_dir = build(tmp_path)
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    # A batch kernel cannot attach datasets itself, so they are in the metadata: the wheel of
    # the commit first, then the Kaggle inputs (owner defaults to the user), no Hugging Face.
    assert meta["dataset_sources"] == [
        "someone/rftrace-src",
        "someone/rftrace-detections",
        "marta/rftrace-frames",
    ]
    assert runner_constants(kernel_dir)["SRC_DATASET"] == "someone/rftrace-src"


def test_kernel_installs_from_the_wheel_not_with_a_token(tmp_path):
    script = (build(tmp_path) / "runner.py").read_text(encoding="utf-8")
    assert "kaggle_secrets" not in script and "GITHUB_TOKEN" not in script
    assert "kagglehub.dataset_download(SRC_DATASET)" in script
    assert 'f"{wheel}[kaggle]"' in script


class FakeKaggle:
    """Stands in for `kaggle_run.kaggle`: records the calls, says whether the dataset exists, and
    serves a `COMMIT` that stays the old one for `stale` downloads after the upload."""

    def __init__(self, exists: bool, commit: str = "", stale: int = 0):
        self.exists, self.calls, self.commit, self.stale = exists, [], commit, stale

    def uploaded(self) -> bool:
        return any(c[1] in ("create", "version") for c in self.calls)

    def __call__(self, *args, cwd):
        self.calls.append(args)
        if args[:2] == ("datasets", "status"):
            ok = self.exists or self.uploaded()
            return subprocess.CompletedProcess(args, 0 if ok else 1, "ready\n" if ok else "", "")
        if args[:2] == ("datasets", "download"):
            downloads = sum(c[:2] == ("datasets", "download") for c in self.calls)
            text = "an-older-commit" if downloads <= self.stale else self.commit
            (Path(cwd) / "COMMIT").write_text(text + "\n", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")


def _fake_wheel(root, commit, out):
    (out / "rftrace-0.1.0-py3-none-any.whl").write_bytes(b"wheel")
    (out / "COMMIT").write_text(commit, encoding="utf-8")
    return out / "rftrace-0.1.0-py3-none-any.whl"


@pytest.mark.parametrize(("exists", "command"), [(False, "create"), (True, "version")])
def test_publish_src_uploads_the_wheel_of_the_commit(tmp_path, monkeypatch, exists, command):
    fake = FakeKaggle(exists, commit="abc1234def5678")
    monkeypatch.setattr(kaggle_run, "kaggle", fake)
    monkeypatch.setattr(kaggle_run, "build_wheel", _fake_wheel)
    kaggle_run.publish_src(tmp_path, "abc1234def5678", "me")
    uploads = [c for c in fake.calls if c[:2] in (("datasets", "create"), ("datasets", "version"))]
    assert [c[1] for c in uploads] == [command]
    assert uploads[0][2:4] == ("-p", ".")  # relative: the CLI mangles absolute paths on Windows
    if command == "version":
        assert uploads[0][-1] == "abc1234def56"
    assert fake.calls[-1][:2] == ("datasets", "download")  # checked the COMMIT a kernel gets


def test_publish_src_waits_until_the_new_version_is_served(tmp_path, monkeypatch, capsys):
    # `ready` right after the upload may still be the old version: wait for its COMMIT
    fake = FakeKaggle(True, commit="abc1234def5678", stale=2)
    monkeypatch.setattr(kaggle_run, "kaggle", fake)
    monkeypatch.setattr(kaggle_run, "build_wheel", _fake_wheel)
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    kaggle_run.publish_src(tmp_path, "abc1234def5678", "me")
    assert sum(c[:2] == ("datasets", "download") for c in fake.calls) == 3
    assert "wheel of abc1234 is ready" in capsys.readouterr().out


def test_publish_src_gives_up_when_the_old_version_stays(tmp_path, monkeypatch):
    fake = FakeKaggle(True, commit="abc1234def5678", stale=10**6)
    monkeypatch.setattr(kaggle_run, "kaggle", fake)
    monkeypatch.setattr(kaggle_run, "build_wheel", _fake_wheel)
    clock = iter(range(0, 10**6, 100))
    monkeypatch.setattr(kaggle_run.time, "time", lambda: next(clock))
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="an-older-commit"):
        kaggle_run.publish_src(tmp_path, "abc1234def5678", "me")


def test_publish_src_stops_on_a_failed_upload(tmp_path, monkeypatch):
    def failing(*args, cwd):
        code = 1 if args[1] in ("status", "create") else 0
        return subprocess.CompletedProcess(args, code, "", "quota exceeded")

    monkeypatch.setattr(kaggle_run, "kaggle", failing)
    monkeypatch.setattr(kaggle_run, "build_wheel", lambda root, commit, out: out / "x.whl")
    with pytest.raises(SystemExit, match="quota exceeded"):
        kaggle_run.publish_src(tmp_path, "abc1234", "me")


def test_push_publishes_the_wheel_before_the_kernel(repo_state, monkeypatch, tmp_path):
    repo, _ = repo_state
    monkeypatch.setattr(kaggle_run, "ROOT", repo)
    monkeypatch.setattr(kaggle_run, "BUILD", tmp_path / "build")
    order = []
    monkeypatch.setattr(kaggle_run, "publish_src", lambda root, commit, user: order.append("src"))
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **k: order.append(a[0][:3]))
    kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me"])
    assert order == ["src", ["kaggle", "kernels", "push"]]


def test_a_dataset_named_after_its_folder_with_a_suffix_fills_that_folder():
    assert kaggle_run.data_folder("rftrace-frames") == "frames"
    assert kaggle_run.data_folder("rftrace-frames-full") == "frames"
    assert kaggle_run.data_folder("rftrace-src") == "src"  # not a stage folder: unchanged
    (m,) = kaggle_run.mounts(["rftrace-frames-full@v1"], "me")
    assert (m["folder"], m["handle"]) == ("frames", "me/rftrace-frames-full/versions/1")


def test_kernel_finds_the_folder_inside_a_whole_kernel_output_dataset(tmp_path, fake_stage):
    code, out = run_kernel(tmp_path, build(tmp_path), fake_stage, nested=True)
    assert code == 0
    kept = sorted(p.name for p in (out / "data" / "tracks").iterdir())
    assert kept == ["r1.json", "r2.json", "r3.json"]


def test_a_kernel_output_input_is_attached_as_a_kernel_source(tmp_path):
    inputs = ["me/rftrace-2026-12-01-mh-2-stft@k1", "rftrace-raw@v2"]
    assert [(m["kind"], m["handle"]) for m in kaggle_run.mounts(inputs, "me")] == [
        ("dataset", "me/rftrace-raw/versions/2"),  # datasets first
        ("kernel", "me/rftrace-2026-12-01-mh-2-stft/versions/1"),
    ]
    repo = make_repo(tmp_path / "repo")
    cfg_path = repo / "configs" / "trk_test.yaml"
    text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(
        text.replace("  - marta/rftrace-frames@v1\n", "  - me/rftrace-2026-12-01-mh-2-stft@k1\n"),
        encoding="utf-8",
    )
    cfg = kaggle_run.load_config(cfg_path)
    kernel_dir = kaggle_run.build(
        repo, "configs/trk_test.yaml", cfg, "4", "me", "abc1234", tmp_path / "build"
    )
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["kernel_sources"] == ["me/rftrace-2026-12-01-mh-2-stft"]
    assert "me/rftrace-2026-12-01-mh-2-stft" not in meta["dataset_sources"]


def test_kernel_links_every_folder_of_a_kernel_output_no_dataset_gave(tmp_path, fake_stage):
    repo = make_repo(tmp_path / "repo")
    cfg_path = repo / "configs" / "trk_test.yaml"
    text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(text.replace("  - rftrace-detections@v2\n", "  - me/stage3-out@k2\n"))
    cfg = kaggle_run.load_config(cfg_path)
    kernel_dir = kaggle_run.build(
        repo, "configs/trk_test.yaml", cfg, "4", "me", "abc1234", tmp_path / "build"
    )
    out_dir = tmp_path / "inputs" / "me" / "stage3-out" / "data"
    for rid in ["r2", "r1"]:
        (out_dir / "detections").mkdir(parents=True, exist_ok=True)
        (out_dir / "detections" / f"{rid}.csv").write_text("x\n", encoding="utf-8")
    (out_dir / "frames").mkdir()  # marta/rftrace-frames@v1 gives data/frames: this one is skipped
    (tmp_path / "inputs" / "marta" / "rftrace-frames").mkdir(parents=True)
    (tmp_path / "inputs" / "marta" / "rftrace-frames" / "from-dataset").write_text("")
    env = {
        **os.environ,
        "RFTRACE_RUNNER_DRY": "1",
        "RFTRACE_RUNNER_REPO": str(tmp_path / "krepo"),
        "RFTRACE_RUNNER_DATA": str(tmp_path / "kdata"),
        "RFTRACE_RUNNER_OUT": str(tmp_path / "working"),
        "RFTRACE_RUNNER_INPUTS": str(tmp_path / "inputs"),
        "PYTHONPATH": os.pathsep.join([str(fake_stage), os.environ.get("PYTHONPATH", "")]),
    }
    proc = subprocess.run(
        [sys.executable, str(kernel_dir / "runner.py")], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    kept = sorted(p.name for p in (tmp_path / "working" / "data" / "tracks").iterdir())
    assert kept == ["r1.json", "r2.json"]
    assert (tmp_path / "kdata" / "frames" / "from-dataset").exists()


def test_kernel_output_gives_its_weights_but_never_the_stage_output_folder(tmp_path, fake_stage):
    """A stage 5 output read for its weights: weights/ is linked, its data/<out folder> is not."""
    repo = make_repo(tmp_path / "repo")
    cfg_path = repo / "configs" / "trk_test.yaml"
    text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(text.replace("  - marta/rftrace-frames@v1\n", "  - me/cls-out@k3\n"))
    cfg = kaggle_run.load_config(cfg_path)
    kernel_dir = kaggle_run.build(
        repo, "configs/trk_test.yaml", cfg, "4", "me", "abc1234", tmp_path / "build"
    )
    kernel_out = tmp_path / "inputs" / "me" / "cls-out"
    (kernel_out / "weights").mkdir(parents=True)
    (kernel_out / "weights" / "frame_cnn.pt").write_text("w")
    (kernel_out / "data" / "tracks").mkdir(parents=True)  # the stage's own output folder
    (kernel_out / "data" / "tracks" / "old-run.json").write_text("[]")
    code, out = run_kernel(tmp_path, kernel_dir, fake_stage)
    assert code == 0
    assert (tmp_path / "kdata" / "weights" / "frame_cnn.pt").read_text() == "w"
    kept = {p.name for p in (out / "data" / "tracks").iterdir()}
    assert kept and "old-run.json" not in kept  # only what this run wrote


STAGE6 = """run_id: 2026-12-02-as-6-fp-test
stage: 6
inputs:
  - rftrace-results@v1
seed: 0
fingerprint:
  backend: BACKEND
"""
CNN1D_BLOCK = """  cnn1d:
    piece_len: 64
    fs_out: 25000000
    width: 4
    epochs: 1
    batch_size: 4
    lr: 0.001
"""


def stage6_config(tmp_path: Path, backend: str):
    path = tmp_path / f"fp_{backend}.yaml"
    text = STAGE6.replace("BACKEND", backend) + (CNN1D_BLOCK if backend == "cnn1d" else "")
    path.write_text(text, encoding="utf-8")
    return kaggle_run.load_config(path)


def test_stage_6_stub_kernel_needs_no_iq_and_no_gpu(tmp_path):
    cfg = stage6_config(tmp_path, "stub")
    assert kaggle_run.raw_plan(tmp_path, "6", cfg, None, "me") == []
    kernel_dir = kaggle_run.build(
        make_repo(tmp_path / "repo"), "configs/fp.yaml", cfg, "6", "me", "c0ffee1", tmp_path / "b"
    )
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is False
    assert runner_constants(kernel_dir)["IQ_STEPS"] == []


def test_stage_6_cnn1d_kernel_rebuilds_the_iq(tmp_path):
    with pytest.raises(ValueError, match="pass --raw-config"):
        kaggle_run.raw_plan(tmp_path, "6", stage6_config(tmp_path, "cnn1d"), None, "me")


# --- The scene generator: plans from rftrace-raw's .json, IQ rebuilt per archive (D11) ---------

SCENES_ID = "2026-12-02-as-scenes-iq-test"
SCENES_CONFIG = f"""run_id: {SCENES_ID}
stage: scenes
inputs:
  - rftrace-raw@v1
  - kitofrank/RFUAV@{REVISION}
seed: 3
smoke: SMOKE
scenes:
  n_scenes: {{train: 4, val: 0, test: 1}}
  duration_s: 0.015
  n_sources: {{1: 0.2, 2: 0.8}}
  empty_share: 0.2
  time_shift_s: [-0.005, 0.002]
  freq_shift_hz: [-100000, 100000]
  edge_margin_hz: 50000
  power_ratio_db: [0, 10]
  snr_db: [0, 10]
"""
SCENE_SOURCES = {  # record_id -> (tone offset Hz, split, session), the records of SUBSET
    "rfuav-a-s1-pack1-00": (-200e3, "train", "rfuav-a-s1"),
    "rfuav-a-s1-pack1-01": (-200e3, "test", "rfuav-a-s1"),
    "rfuav-b-s2-pack1-00": (100e3, "train", "rfuav-b-s2"),
    "rfuav-b-s2-pack1-01": (100e3, "train", "rfuav-b-s2"),
    "rfuav-b-s2-pack1-02": (100e3, "train", "rfuav-b-s2"),
}

# Stands in for `python -m rftrace.io` in the scenes kernel: for the records of its config's
# subset (stage 1's own pick) it writes the tone the rftrace-raw .json describes, and logs which
# archive it rebuilt and which windows the generator holds in its cache then.
FAKE_SCENES_READ = """import argparse, json, os
from pathlib import Path
import numpy as np, yaml
from rftrace.contracts import read_raw_meta, write_raw_iq, write_raw_meta
from rftrace.io.rfuav import _chosen, list_jobs

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--data-dir", type=Path, required=True)
a = p.parse_args()
cfg = yaml.safe_load(a.config.read_text())
subset = yaml.safe_load(Path(cfg["read"]["subset"]).read_text())
jobs = list_jobs(subset)
raw = a.data_dir / "raw"
cache = a.data_dir / "_scenes_cache"
held = sorted(f.name for f in cache.glob("*.npy")) if cache.is_dir() else []
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["fetch", sorted({j.archive for j in jobs}), held]) + "\\n")
for rid in sorted(_chosen(subset, [j.record_id for j in jobs], cfg["smoke"])):
    meta = read_raw_meta(raw / f"{rid}.json")
    box = meta.labels.boxes[0]
    offset = (box.f_low + box.f_high) / 2 - meta.center_freq
    t = np.arange(round(meta.duration * meta.sample_rate)) / meta.sample_rate
    write_raw_iq(raw / f"{rid}.npy", np.exp(2j * np.pi * offset * t).astype(np.complex64))
    write_raw_meta(raw / f"{rid}.json", meta)
"""


def scene_metas() -> dict:
    from test_scenes import source

    return {
        rid: source(rid, offset, split=split, session=session)
        for rid, (offset, split, session) in SCENE_SOURCES.items()
    }


def scene_inputs(tmp_path: Path) -> Path:
    """inputs/rftrace-raw: the .json of every SUBSET record, as the rftrace-raw dataset."""
    from rftrace.contracts import write_raw_meta

    raw = tmp_path / "inputs" / "rftrace-raw"
    raw.mkdir(parents=True)
    for rid, meta in scene_metas().items():
        write_raw_meta(raw / f"{rid}.json", meta)
    return raw


@pytest.fixture
def fake_scene_read(tmp_path, monkeypatch):
    pkgs = tmp_path / "pkgs"
    (pkgs / "fakesceneread").mkdir(parents=True)
    (pkgs / "fakesceneread" / "__init__.py").write_text("", encoding="utf-8")
    (pkgs / "fakesceneread" / "__main__.py").write_text(FAKE_SCENES_READ, encoding="utf-8")
    monkeypatch.setitem(kaggle_run.STAGES, "1", kaggle_run.StageCli("fakesceneread", "raw", False))
    return pkgs


def write_scenes_config(repo: Path, smoke: bool = False, extra: str = "", drop: str = "") -> None:
    config = SCENES_CONFIG.replace("SMOKE", str(smoke).lower()).replace(drop, "") + extra
    (repo / "configs" / "scenes_test.yaml").write_text(config, encoding="utf-8")


def build_scenes(tmp_path: Path, smoke: bool = False, extra: str = "") -> Path:
    repo = make_iq_repo(tmp_path / "repo")
    write_scenes_config(repo, smoke, extra)
    cfg = kaggle_run.load_config(repo / "configs" / "scenes_test.yaml")
    return kaggle_run.build(
        repo, "configs/scenes_test.yaml", cfg, "scenes", "me", "abc1234", tmp_path / "build",
        raw_config="configs/read_test.yaml",
    )  # fmt: skip


def test_scenes_stage_reads_iq_and_plans_from_the_raw_input():
    cli = kaggle_run.STAGES["scenes"]
    assert cli.needs_iq and cli.plans_from_meta and not cli.gpu
    assert not kaggle_run.STAGES["2"].plans_from_meta


def test_scenes_kernel_rebuilds_each_archive_once_and_writes_every_scene(tmp_path, fake_scene_read):
    scene_inputs(tmp_path)
    kernel_dir = build_scenes(tmp_path)
    const = runner_constants(kernel_dir)
    assert [s["archive"] for s in const["IQ_STEPS"]] == ["A.rar", "B.rar"]
    assert const["KEEP_RAW_META"] is False and const["IQ_PENDING_ENV"] == "RFTRACE_IQ_PENDING"

    proc, out, events = run_iq_kernel(tmp_path, kernel_dir, fake_scene_read)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # one archive at a time; while B is rebuilt only the windows of A's train record are kept
    assert [e[1] for e in events] == [["A.rar"], ["B.rar"]]
    assert events[0][2] == [] and events[1][2] == ["rfuav-a-s1-pack1-00.npy"]
    kdata = tmp_path / "kdata"
    assert not list((kdata / "raw").glob("*.npy")) and not (kdata / "_scenes_cache").exists()
    assert not (out / "data" / "raw").exists()  # the .json came from rftrace-raw

    scenes = out / "data" / "scenes" / "raw"
    m = read_manifest(out / "manifest.json")
    assert m.metrics["scenes_train"] == 4 and m.metrics["scenes_test"] == 1
    assert len(list(scenes.glob("*.json"))) == len(list(scenes.glob("*.npy"))) == 5
    assert m.raw_config == "configs/read_test.yaml" and set(m.seconds) == {"1", "scenes"}
    rows = (out / "diagnostics" / "iq_cache.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == (
        "archive,records,stage1_s,stage_s,iq_gb,stage1_peak_gb,stage_peak_gb,used_gb,free_gb"
    )
    assert len(rows) == 3

    # the same scenes, bit for bit, as one local call on the whole raw/
    from rftrace.contracts import write_raw_iq, write_raw_meta
    from rftrace.scenes.__main__ import main as scenes_main
    from test_scenes import tone

    whole = tmp_path / "whole"
    (whole / "raw").mkdir(parents=True)
    for rid, meta in scene_metas().items():
        write_raw_meta(whole / "raw" / f"{rid}.json", meta)
        write_raw_iq(whole / "raw" / f"{rid}.npy", tone(SCENE_SOURCES[rid][0]))
    config = tmp_path / "repo" / "configs" / "scenes_test.yaml"
    assert scenes_main(["--config", str(config), "--data-dir", str(whole)]) == 0
    local = whole / "scenes" / "raw"
    assert sorted(p.name for p in local.iterdir()) == sorted(p.name for p in scenes.iterdir())
    for p in local.iterdir():
        assert p.read_bytes() == (scenes / p.name).read_bytes(), p.name


def test_scenes_smoke_rebuilds_only_the_archives_of_its_smoke_records(tmp_path, fake_scene_read):
    extra = "  smoke_records: [rfuav-b-s2-pack1-00, rfuav-b-s2-pack1-02]\n"
    (step,) = runner_constants(build_scenes(tmp_path, smoke=True, extra=extra))["IQ_STEPS"]
    assert step["archive"] == "B.rar"
    assert step["records"] == ["rfuav-b-s2-pack1-00", "rfuav-b-s2-pack1-02"]
    config, subset = step_files(step)
    assert config["smoke"] is True and subset["smoke_records"] == step["records"]


def test_scenes_kernel_needs_the_raw_input(tmp_path, fake_scene_read):
    repo = make_iq_repo(tmp_path / "repo")
    write_scenes_config(repo, drop="  - rftrace-raw@v1\n")
    cfg = kaggle_run.load_config(repo / "configs" / "scenes_test.yaml")
    with pytest.raises(ValueError, match="add the rftrace-raw input"):
        kaggle_run.build(
            repo, "configs/scenes_test.yaml", cfg, "scenes", "me", "c0ffee1", tmp_path / "b",
            "configs/read_test.yaml",
        )  # fmt: skip


@pytest.mark.parametrize(
    ("config", "archives"),
    [
        ("configs/scenes_v0.yaml", None),
        ("configs/scenes_v0_smoke.yaml", ["Herelink Hx4.rar", "YUNZHUO H16.rar"]),
    ],
)
def test_real_scenes_configs_render(tmp_path, config, archives):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    kernel_dir = kaggle_run.build(
        root, config, cfg, "scenes", "me", "c0ffee1", tmp_path, "configs/read_rfuav_subset.yaml"
    )
    steps = runner_constants(kernel_dir)["IQ_STEPS"]
    subset = yaml.safe_load((root / "configs" / "data_rfuav_subset.yaml").read_text("utf-8"))
    if archives is None:
        assert len(steps) == len(subset["models"])
    else:
        assert sorted(s["archive"] for s in steps) == archives
        assert sorted(r for s in steps for r in s["records"]) == sorted(cfg.scenes.smoke_records)


def test_a_kernel_output_read_without_its_version_is_flagged_in_the_diagnostics(tmp_path):
    script = (build(tmp_path) / "runner.py").read_text(encoding="utf-8")
    assert "(kagglehub, that exact version)" in script
    assert 'diag / "input_warnings.txt"' in script and "whose version is not" in script


@pytest.mark.parametrize("config", ["configs/trk_features_smoke.yaml", "configs/trk_features.yaml"])
def test_real_features_tracker_configs_render_on_cpu(tmp_path, config):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    assert cfg.track.method == "features"
    kernel_dir = kaggle_run.build(root, config, cfg, "4", "martahr", "c0ffee1", tmp_path)
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is False
    assert "martahr/rftrace-detections" in meta["dataset_sources"]


@pytest.mark.parametrize(
    ("config", "weights_from"),
    [
        ("configs/cls_frame_cnn_lstm_smoke.yaml", "martahr/rftrace-2026-12-01-mh-5-frame-cnn-vote"),
        ("configs/cls_frame_cnn_lstm.yaml", "martahr/rftrace-2026-12-01-mh-5-frame-cnn-vote"),
        (
            "configs/cls_frame_cnn_lstm_yolo.yaml",
            "alinastarchenko/rftrace-2026-12-06-as-5-frame-cnn-lstm",
        ),
    ],
)
def test_real_lstm_configs_render_on_a_gpu_with_one_weights_source(tmp_path, config, weights_from):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    kernel_dir = kaggle_run.build(root, config, cfg, "5", "alinastarchenko", "c0ffee1", tmp_path)
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert weights_from in meta["kernel_sources"]
    assert runner_constants(kernel_dir)["IQ_STEPS"] == []


# --- Stages on scenes: a scenes dataset is read as data/raw, its IQ included ------------------

SCENES_STFT_ID = "2026-12-04-as-2-scenes-stft-test"
SCENES_STFT = f"""run_id: {SCENES_STFT_ID}
stage: 2
inputs:
  - marta/rftrace-scenes-v0@v1
seed: 0
smoke: false
stft:   # frames short enough for the 0.8 ms fixture recording
  n_fft: 64
  hop_length: 64
  window: hann
  vmin: -100.0
  vmax: -40.0
  frame_duration: 0.0002
  frame_overlap: 0.00005
"""


def scenes_stft_config(tmp_path: Path, extra: str = "", inputs: str = "") -> kaggle_run.RunConfig:
    path = tmp_path / "stft_scenes.yaml"
    text = SCENES_STFT.replace("inputs:\n", "inputs:\n" + inputs) + extra
    path.write_text(text, encoding="utf-8")
    return kaggle_run.load_config(path)


@pytest.mark.parametrize("slug", ["rftrace-scenes", "rftrace-scenes-v0"])
def test_a_scenes_dataset_is_read_as_data_raw_by_every_stage_but_the_generator(slug):
    for stage in ["2", "3", "5", "6", "evaluate"]:
        (m,) = kaggle_run.mounts([f"{slug}@v1"], "me", stage)
        assert (m["folder"], m["src_folder"], m["sub"]) == ("raw", "scenes", "raw")
    (m,) = kaggle_run.mounts([f"{slug}@v1"], "me", "scenes")
    assert (m["folder"], m["src_folder"], m["sub"]) == ("scenes", "scenes", "")
    (m,) = kaggle_run.mounts(["rftrace-frames@v1"], "me", "3")
    assert (m["folder"], m["src_folder"], m["sub"]) == ("frames", "frames", "")


def test_scenes_and_rftrace_raw_together_are_refused():
    with pytest.raises(ValueError, match="two inputs for data/raw"):
        kaggle_run.mounts(["rftrace-raw@v2", "rftrace-scenes@v1"], "me", "3")


def test_a_stage_that_reads_iq_reads_it_from_a_scenes_input(tmp_path):
    cfg = scenes_stft_config(tmp_path)
    assert kaggle_run.raw_plan(tmp_path, "2", cfg, None, "me") == []
    with pytest.raises(ValueError, match="already holds the IQ"):
        kaggle_run.raw_plan(tmp_path, "2", cfg, "configs/read.yaml", "me")
    noisy = scenes_stft_config(tmp_path, "  noise: {snr_db: [0], splits: [test]}\n")
    with pytest.raises(ValueError, match="stft.noise on scenes"):
        kaggle_run.raw_plan(tmp_path, "2", noisy, None, "me")


def test_without_iq_or_scenes_the_message_names_both_ways(tmp_path):
    cfg = scenes_stft_config(tmp_path)
    cfg = cfg.model_copy(update={"inputs": ["kitofrank/RFUAV@abc"]})
    with pytest.raises(ValueError, match="pass --raw-config.*rftrace-scenes dataset"):
        kaggle_run.raw_plan(tmp_path, "2", cfg, None, "me")


def test_real_stage_2_kernel_makes_frames_of_the_scenes_in_a_scenes_dataset(tmp_path):
    """End to end with `rftrace.spectrogram` itself: the fixture recording stands in for a
    scene, inside a dataset made from the generator's whole kernel output (data/scenes/raw)."""
    import shutil

    repo = make_repo(tmp_path / "repo")
    (repo / "configs" / "stft_scenes.yaml").write_text(SCENES_STFT, encoding="utf-8")
    cfg = kaggle_run.load_config(repo / "configs" / "stft_scenes.yaml")
    kernel_dir = kaggle_run.build(
        repo, "configs/stft_scenes.yaml", cfg, "2", "me", "abc1234", tmp_path / "build"
    )
    const = runner_constants(kernel_dir)
    assert (const["IQ_STEPS"], const["RAW_CONFIG"]) == ([], None)
    scenes = tmp_path / "inputs" / "marta" / "rftrace-scenes-v0"
    (scenes / "diagnostics").mkdir(parents=True)
    shutil.copytree(Path(__file__).parent / "fixtures" / "raw", scenes / "data" / "scenes" / "raw")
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
    assert (out / "data" / "frames" / "fixture-h16" / "meta.json").exists()
    assert not (out / "data" / "raw").exists()  # the scenes stay in their dataset
    m = read_manifest(out / "manifest.json")
    assert (m.stage, m.raw_config, set(m.seconds)) == ("2", None, {"2"})


def test_a_scenes_dataset_without_raw_fails_the_kernel(tmp_path):
    repo = make_repo(tmp_path / "repo")
    (repo / "configs" / "stft_scenes.yaml").write_text(SCENES_STFT, encoding="utf-8")
    cfg = kaggle_run.load_config(repo / "configs" / "stft_scenes.yaml")
    kernel_dir = kaggle_run.build(
        repo, "configs/stft_scenes.yaml", cfg, "2", "me", "abc1234", tmp_path / "build"
    )
    (tmp_path / "inputs" / "marta" / "rftrace-scenes-v0").mkdir(parents=True)
    env = {
        **os.environ,
        "RFTRACE_RUNNER_DRY": "1",
        "RFTRACE_RUNNER_REPO": str(tmp_path / "krepo"),
        "RFTRACE_RUNNER_DATA": str(tmp_path / "kdata"),
        "RFTRACE_RUNNER_OUT": str(tmp_path / "working"),
        "RFTRACE_RUNNER_INPUTS": str(tmp_path / "inputs"),
    }
    proc = subprocess.run(
        [sys.executable, str(kernel_dir / "runner.py")], env=env, capture_output=True, text=True
    )
    assert proc.returncode != 0
    assert "no raw/ folder in it" in proc.stderr


@pytest.mark.parametrize(
    "config", ["configs/stft_512_scenes.yaml", "configs/stft_512_scenes_smoke.yaml"]
)
def test_real_scenes_stft_configs_render_without_iq_steps(tmp_path, config):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    const = runner_constants(kaggle_run.build(root, config, cfg, "2", "me", "c0ffee1", tmp_path))
    assert (const["IQ_STEPS"], const["RAW_CONFIG"]) == ([], None)
    (m,) = const["MOUNTS"]
    assert (m["folder"], m["src_folder"], m["sub"]) == ("raw", "scenes", "raw")


SCENES_CHAIN = [
    ("3", "configs/det_oracle_scenes.yaml"),
    ("3", "configs/det_oracle_scenes_smoke.yaml"),
    ("4", "configs/trk_greedy_scenes.yaml"),
    ("4", "configs/trk_greedy_scenes_smoke.yaml"),
    ("4", "configs/trk_features_scenes.yaml"),  # #17: the tracker comparison on scenes
    ("4", "configs/trk_features_scenes_smoke.yaml"),
    ("5", "configs/cls_frame_cnn_vote_scenes.yaml"),
    ("5", "configs/cls_frame_cnn_vote_scenes_smoke.yaml"),
    ("5", "configs/cls_frame_cnn_lstm_scenes.yaml"),  # #18: acc_lstm on the same tracks
    ("5", "configs/cls_frame_cnn_lstm_scenes_smoke.yaml"),
    ("5", "configs/cls_frame_cnn_lstm_yolo_scenes.yaml"),  # #18 x #20: LSTM on YOLO tracks
]


@pytest.mark.parametrize(("stage", "config"), SCENES_CHAIN)
def test_real_oracle_chain_configs_on_scenes_render(tmp_path, stage, config):
    """P2-2 (#14): stages 3-5 on scenes; where the scenes dataset is an input, its raw/ is
    data/raw, and no stage takes a --raw-config. A smoke config reads only smoke outputs."""
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    assert cfg.run_id.split("-")[3] in ("mh", "as") and cfg.smoke == config.endswith("_smoke.yaml")
    if cfg.smoke:
        kernels = [i for i in cfg.inputs if "-mh-5-frame-cnn-vote@" not in i and "@k" in i]
        assert kernels and all("-smoke@k" in i for i in kernels)
    kernel_dir = kaggle_run.build(root, config, cfg, stage, "martahr", "c0ffee1", tmp_path)
    const = runner_constants(kernel_dir)
    assert (const["IQ_STEPS"], const["RAW_CONFIG"]) == ([], None)
    scenes = [m for m in const["MOUNTS"] if m.get("src_folder") == "scenes"]
    if stage == "4":
        assert scenes == []
    else:
        (m,) = scenes
        assert (m["folder"], m["sub"]) == ("raw", "raw")


# --- run/<run_id> tags: the commit a journal entry names stays reachable without its branch ---

TAG_RUN_ID = "2026-12-06-as-4-tag-test"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def pushed_repo(tmp_path, monkeypatch):
    """A clone of a bare `origin` with two pushed commits; returns (clone, origin, [c1, c2]).

    The git identity comes from the environment, so every clone a test makes (and the git calls
    of ensure_run_tag in it) can commit and tag where git has no global identity, as in CI.
    """
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@example.com")
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "--quiet", str(origin))
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "--quiet", str(origin), str(clone))
    commits = []
    for n in range(2):
        _git(clone, "commit", "--quiet", "--allow-empty", "-m", f"c{n}")
        commits.append(_git(clone, "rev-parse", "HEAD"))
    _git(clone, "push", "--quiet", "origin", "HEAD:refs/heads/run-branch")
    return clone, origin, commits


def _remote_tag(origin: Path, tag: str) -> str:
    return _git(origin, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")


def test_run_tag_is_created_annotated_and_pushed(pushed_repo):
    import kaggle_common

    clone, origin, (c1, _) = pushed_repo
    tag = kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    assert tag == f"run/{TAG_RUN_ID}"
    assert _remote_tag(origin, tag) == c1
    assert _git(origin, "cat-file", "-t", f"refs/tags/{tag}") == "tag"  # annotated
    message = _git(origin, "tag", "-l", "--format=%(contents:subject)", tag)
    assert message == f"Commit of run {TAG_RUN_ID} (docs/experiments/{TAG_RUN_ID}.yaml)"


def test_run_tag_at_the_same_commit_is_left_alone(pushed_repo):
    import kaggle_common

    clone, origin, (c1, _) = pushed_repo
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    before = _git(origin, "rev-parse", f"refs/tags/run/{TAG_RUN_ID}")
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    assert _git(origin, "rev-parse", f"refs/tags/run/{TAG_RUN_ID}") == before


def test_run_tag_only_local_is_pushed_and_only_remote_is_not_pushed_again(pushed_repo, tmp_path):
    import kaggle_common

    clone, origin, (c1, _) = pushed_repo
    tag = f"run/{TAG_RUN_ID}"
    _git(clone, "tag", "-a", "-m", "local", tag, c1)  # tagged, never pushed
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    assert _remote_tag(origin, tag) == c1
    before = _git(origin, "rev-parse", f"refs/tags/{tag}")
    other = tmp_path / "other"  # the other person's clone: the tag is on origin only
    _git(tmp_path, "clone", "--quiet", "--no-tags", str(origin), str(other))
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=other)
    assert _git(origin, "rev-parse", f"refs/tags/{tag}") == before  # origin's tag untouched
    assert _git(other, "rev-parse", f"refs/tags/{tag}^{{commit}}") == c1


@pytest.mark.parametrize("where", ["local", "remote"])
def test_run_tag_at_another_commit_stops_without_retag(pushed_repo, tmp_path, where):
    import kaggle_common

    clone, origin, (c1, c2) = pushed_repo
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    root = clone
    if where == "remote":
        root = tmp_path / "other"
        _git(tmp_path, "clone", "--quiet", "--no-tags", str(origin), str(root))
    with pytest.raises(SystemExit, match=rf"points at {c1[:7]}, not HEAD \({c2[:7]}\).*--retag"):
        kaggle_common.ensure_run_tag(TAG_RUN_ID, c2, root=root)
    assert _remote_tag(origin, f"run/{TAG_RUN_ID}") == c1


@pytest.mark.parametrize("where", ["local", "remote"])
def test_retag_moves_the_tag_to_head_locally_and_on_origin(pushed_repo, tmp_path, where, capsys):
    import kaggle_common

    clone, origin, (c1, c2) = pushed_repo
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)
    root = clone
    if where == "remote":
        root = tmp_path / "other"
        _git(tmp_path, "clone", "--quiet", "--no-tags", str(origin), str(root))
    capsys.readouterr()
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c2, root=root, retag=True)
    tag = f"run/{TAG_RUN_ID}"
    assert _remote_tag(origin, tag) == c2
    assert _git(root, "rev-parse", f"refs/tags/{tag}^{{commit}}") == c2
    assert _git(origin, "cat-file", "-t", f"refs/tags/{tag}") == "tag"  # still annotated
    assert f"{c1[:7]} -> {c2[:7]}" in capsys.readouterr().out


def test_a_local_tag_at_head_does_not_hide_a_remote_tag_elsewhere(pushed_repo, tmp_path):
    import kaggle_common

    clone, origin, (c1, c2) = pushed_repo
    kaggle_common.ensure_run_tag(TAG_RUN_ID, c1, root=clone)  # origin: c1
    other = tmp_path / "other"
    _git(tmp_path, "clone", "--quiet", "--no-tags", str(origin), str(other))
    _git(other, "tag", "-a", "-m", "local", f"run/{TAG_RUN_ID}", c2)  # local: c2 = HEAD
    with pytest.raises(SystemExit, match=rf"points at {c1[:7]}, not HEAD"):
        kaggle_common.ensure_run_tag(TAG_RUN_ID, c2, root=other)
    assert _remote_tag(origin, f"run/{TAG_RUN_ID}") == c1


@pytest.fixture
def full_run(repo_state, monkeypatch, tmp_path):
    """repo_state with the config turned into a full (non-smoke) run; records the push order."""
    repo, _ = repo_state
    config = repo / "configs" / "trk_test.yaml"
    config.write_text(CONFIG.replace("smoke: true", "smoke: false"), encoding="utf-8")
    monkeypatch.setattr(kaggle_run, "ROOT", repo)
    monkeypatch.setattr(kaggle_run, "BUILD", tmp_path / "build")
    order = []

    def tag(run_id, commit, root, retag):
        order.append(("tag", run_id, retag))

    monkeypatch.setattr(kaggle_run, "ensure_run_tag", tag)
    monkeypatch.setattr(kaggle_run, "publish_src", lambda root, commit, user: order.append("src"))
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **k: order.append(a[0][:3]))
    return order


def test_a_full_run_is_tagged_before_anything_is_uploaded(full_run):
    kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me"])
    assert full_run == [("tag", RUN_ID, False), "src", ["kaggle", "kernels", "push"]]


def test_a_dry_run_is_not_tagged(full_run):
    args = ["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me", "--dry-run"]
    kaggle_run.main(args)
    assert full_run == []


def test_a_smoke_run_is_not_tagged(full_run, repo_state):
    repo, _ = repo_state
    (repo / "configs" / "trk_test.yaml").write_text(CONFIG, encoding="utf-8")  # smoke: true
    kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me"])
    assert full_run == ["src", ["kaggle", "kernels", "push"]]


def test_a_refused_tag_stops_the_run_before_the_upload(full_run, monkeypatch):
    def refuse(run_id, commit, root, retag):
        raise SystemExit("tag run/x already points at 1234567")

    monkeypatch.setattr(kaggle_run, "ensure_run_tag", refuse)
    with pytest.raises(SystemExit, match="already points at"):
        kaggle_run.main(["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me"])
    assert full_run == []


def test_retag_flag_reaches_the_tag(full_run):
    args = ["--stage", "4", "--config", "configs/trk_test.yaml", "--user", "me", "--retag"]
    kaggle_run.main(args)
    assert full_run[0] == ("tag", RUN_ID, True)


# --- Accelerator: a GPU kernel can ask for a machine shape (P100 when the T4 queue is stuck) ---


def test_a_gpu_kernel_gets_the_machine_shape_asked_for(tmp_path):
    root = kaggle_run.ROOT
    config = "configs/cls_frame_cnn_lstm_smoke.yaml"
    cfg = kaggle_run.load_config(root / config)
    kernel_dir = kaggle_run.build(
        root, config, cfg, "5", "alinastarchenko", "c0ffee1", tmp_path, None, "NvidiaTeslaP100"
    )
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaP100"


def test_without_an_accelerator_the_metadata_has_no_machine_shape(tmp_path):
    root = kaggle_run.ROOT
    config = "configs/cls_frame_cnn_lstm_smoke.yaml"
    cfg = kaggle_run.load_config(root / config)
    kernel_dir = kaggle_run.build(root, config, cfg, "5", "alinastarchenko", "c0ffee1", tmp_path)
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "machine_shape" not in meta


def test_an_accelerator_on_a_cpu_stage_is_refused(tmp_path):
    root = kaggle_run.ROOT
    config = "configs/trk_greedy_scenes.yaml"
    cfg = kaggle_run.load_config(root / config)
    with pytest.raises(ValueError, match="runs on CPU"):
        kaggle_run.build(
            root, config, cfg, "4", "alinastarchenko", "c0ffee1", tmp_path, None, "NvidiaTeslaP100"
        )


def test_the_accelerator_flag_accepts_only_known_machine_shapes():
    with pytest.raises(SystemExit):
        kaggle_run.main(["--stage", "5", "--config", "x.yaml", "--accelerator", "P100"])


# --- --cpu: a stage 5 run that only predicts skips the GPU queue ---


@pytest.mark.parametrize(
    "config",
    [
        "configs/cls_frame_cnn_lstm_scenes.yaml",
        "configs/cls_frame_cnn_lstm_yolo_scenes.yaml",
        "configs/cls_frame_cnn_vote_scenes.yaml",
    ],
)
def test_cpu_drops_the_gpu_of_a_predict_only_stage_5(tmp_path, config):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    kernel_dir = kaggle_run.build(
        root, config, cfg, "5", "martahr", "c0ffee1", tmp_path, None, None, True
    )
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is False and "machine_shape" not in meta


@pytest.mark.parametrize(
    "config",
    ["configs/cls_frame_cnn_lstm.yaml", "configs/cls_frame_cnn_lstm_smoke.yaml"],
)
def test_cpu_is_refused_for_a_stage_5_that_trains(tmp_path, config):
    root = kaggle_run.ROOT
    cfg = kaggle_run.load_config(root / config)
    with pytest.raises(ValueError, match="only a stage 5 run"):
        kaggle_run.build(root, config, cfg, "5", "martahr", "c0ffee1", tmp_path, None, None, True)


def test_cpu_is_refused_outside_stage_5(tmp_path):
    root = kaggle_run.ROOT
    config = "configs/det_yolov8n_tiles_scenes.yaml"
    cfg = kaggle_run.load_config(root / config)
    with pytest.raises(ValueError, match="only a stage 5 run"):
        kaggle_run.build(root, config, cfg, "3", "martahr", "c0ffee1", tmp_path, None, None, True)


def test_cpu_and_accelerator_exclude_each_other(tmp_path):
    root = kaggle_run.ROOT
    config = "configs/cls_frame_cnn_lstm_scenes.yaml"
    cfg = kaggle_run.load_config(root / config)
    with pytest.raises(ValueError, match="exclude each other"):
        kaggle_run.build(
            root, config, cfg, "5", "martahr", "c0ffee1", tmp_path, None, "NvidiaTeslaP100", True
        )
