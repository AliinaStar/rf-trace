"""Run one pipeline stage with one config on Kaggle.

    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml
    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml --dry-run
    uv run python scripts/kaggle_run.py --stage scenes --config configs/scenes_v0.yaml
    uv run python scripts/kaggle_run.py --stage 2 --config configs/example_stft.yaml \
        --raw-config configs/example_read.yaml

Validates the config, refuses unless HEAD is pushed and configs/, src/ and pyproject.toml are
committed (the kernel installs rftrace from HEAD), renders kaggle/stage.py.j2 into
kaggle/_build/<run_id>/ and pushes it as the private kernel <user>/rftrace-<run_id>. --dry-run
stops after rendering and needs no Kaggle credentials. Bring the result back with
scripts/kaggle_pull.py <run_id>.

A stage that reads raw IQ (`needs_iq`, D11) needs --raw-config: the stage 1 config whose subset
and threshold rebuild the IQ. The kernel runs stage 1 into /tmp one archive at a time, runs its
own stage after each archive and deletes the IQ before the next one.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from kaggle_common import BUILD, ROOT, dirty, git, is_pushed, kaggle_user, render, write_kernel
from rftrace.config import ConfigError, RunConfig, load_config
from rftrace.io.rfuav import list_jobs
from rftrace.runtime import smoke_records

REPO_URL = "github.com/AliinaStar/rf-trace"
DRY_RUN_USER = "kaggle-user"  # kernel owner in a --dry-run without --user or Kaggle credentials
NEEDS_COMMITTED = ["configs", "src", "pyproject.toml"]
MAX_SLUG = 50  # Kaggle kernel titles are 5-50 characters
KAGGLE_VERSION = re.compile(r"^v(\d+)$")
IQ_DIR = "_iq"  # repo-relative folder of the per-archive stage 1 configs inside the kernel


@dataclass(frozen=True)
class StageCli:
    module: str  # python -m <module> --config <file> --data-dir <dir>
    out_folder: str  # data/<out_folder> it writes (docs/contracts.md)
    gpu: bool
    # Reads data/raw/*.npy. The IQ is a cache (D11): the kernel rebuilds it with stage 1, one
    # archive at a time, and runs the stage after each archive (iq_steps). The stage must skip a
    # done record without its .npy, and its metrics.json is overwritten per call: an evaluating
    # stage must score all records (done ones included) on every call, so the last one counts.
    needs_iq: bool = False


# Stage code -> its CLI. Stage 1 (Marta, #8) reads Hugging Face itself; stage 6 updates results.
# The real stage 6 (P2-7) and the generator read IQ too (D11); they get needs_iq once their CLI
# fits it: the stage 6 stub reads no IQ, the generator mixes archives (kaggle/README.md).
STAGES: dict[str, StageCli] = {
    "1": StageCli("rftrace.io", "raw", gpu=False),
    "2": StageCli("rftrace.spectrogram", "frames", gpu=False, needs_iq=True),
    "3": StageCli("rftrace.detect", "detections", gpu=True),
    "4": StageCli("rftrace.track", "tracks", gpu=False),
    "5": StageCli("rftrace.classify", "results", gpu=True),
    "6": StageCli("rftrace.fingerprint", "results", gpu=True),
    # The generator reads data/raw and writes a raw-format folder data/scenes/raw.
    "scenes": StageCli("rftrace.scenes", "scenes", gpu=False),
}


def kernel_slug(run_id: str) -> str:
    slug = f"rftrace-{run_id}"
    if len(slug) > MAX_SLUG:
        raise ValueError(f"kernel slug {slug!r} is over {MAX_SLUG} characters; shorten the run_id")
    return slug


def mounts(inputs: list[str], user: str) -> list[dict]:
    """Kaggle datasets among the inputs: `[owner/]name@v<N>`, owner defaulting to the user.

    Dataset `rftrace-<folder>` holds the files of data/<folder>/ and is linked there. Inputs with
    another version (e.g. `kitofrank/RFUAV@<revision>`, Hugging Face) are read by the stage itself.
    """
    out = []
    for spec in inputs:
        name, version = spec.rsplit("@", 1)
        match = KAGGLE_VERSION.match(version)
        if not match:
            continue
        owner, _, slug = name.rpartition("/")
        handle = f"{owner or user}/{slug}/versions/{match[1]}"
        folder = slug.removeprefix("rftrace-")
        if any(m["folder"] == folder for m in out):
            raise ValueError(f"two inputs for data/{folder}: {spec} and an earlier one")
        out.append({"handle": handle, "name": name, "folder": folder})
    return out


def chosen_by_archive(subset: dict, smoke: bool) -> dict[str, list[str]]:
    """Archive -> the record_ids stage 1 converts from it, archives and records in subset order.

    Picks records as stage 1 does (`_chosen` in rftrace.io.rfuav): with smoke the subset's
    `smoke_records`, else the first `runtime.smoke_records`; without smoke all of them.
    """
    jobs = list_jobs(subset)
    ids = [j.record_id for j in jobs]
    listed = subset.get("smoke_records")
    if smoke and listed:
        unknown = sorted(set(listed) - set(ids))
        if unknown:
            raise ValueError(f"smoke_records not in the subset: {unknown}")
        chosen = set(listed)
    else:
        chosen = set(smoke_records(ids, smoke))
    out: dict[str, list[str]] = {}
    for job in jobs:
        if job.record_id in chosen:
            out.setdefault(job.archive, []).append(job.record_id)
    return out


def iq_steps(root: Path, raw_config: str, smoke: bool) -> list[dict]:
    """One step per archive: the stage 1 config and subset that rebuild only that archive's IQ.

    Stage 1 is driven from the outside: each step's subset keeps only the models of its archive
    (and, with smoke, its smoke records), and its config is the raw config pointing at that
    subset, with the run's `smoke`. Files are repo-relative under IQ_DIR, written by the kernel.
    """
    data = yaml.safe_load((root / raw_config).read_text(encoding="utf-8"))
    subset_path = data["read"]["subset"]
    if not subset_path.startswith("configs/"):  # what check() makes sure is committed
        raise ValueError(f"{raw_config}: keep read.subset under configs/, got {subset_path}")
    subset = yaml.safe_load((root / subset_path).read_text(encoding="utf-8"))
    dump = {"sort_keys": False, "allow_unicode": True}
    steps = []
    for n, (archive, records) in enumerate(chosen_by_archive(subset, smoke).items(), start=1):
        part = {k: v for k, v in subset.items() if k not in ("models", "smoke_records")}
        part["models"] = [m for m in subset["models"] if m["archive"] == archive]
        if smoke:
            part["smoke_records"] = records
        subset_rel = f"{IQ_DIR}/{n:02d}-subset.yaml"
        config_rel = f"{IQ_DIR}/{n:02d}-read.yaml"
        config = {**data, "smoke": smoke, "read": {**data["read"], "subset": subset_rel}}
        RunConfig.model_validate(config)  # what stage 1 will load
        files = {
            subset_rel: f"# Generated by scripts/kaggle_run.py from {subset_path}: {archive}\n"
            + yaml.safe_dump(part, **dump),
            config_rel: f"# Generated by scripts/kaggle_run.py from {raw_config}: {archive}\n"
            + yaml.safe_dump(config, **dump),
        }
        steps.append({"archive": archive, "records": records, "config": config_rel, "files": files})
    return steps


def raw_plan(
    root: Path, stage: str, cfg: RunConfig, raw_config: str | None, user: str
) -> list[dict]:
    """The IQ steps of a stage that reads IQ (empty for the others); ValueError if not runnable."""
    if not STAGES[stage].needs_iq:
        if raw_config:
            raise ValueError(f"stage {stage} reads no raw IQ; drop --raw-config")
        return []
    if not raw_config:
        raise ValueError(
            f"stage {stage} reads raw IQ, which no dataset keeps (D11): pass --raw-config "
            "configs/<read>.yaml, the stage 1 config that rebuilds it"
        )
    raw_cfg = load_config(root / raw_config)
    if raw_cfg.stage != "1":
        raise ValueError(f"--raw-config {raw_config}: stage {raw_cfg.stage}, not 1")
    missing = [spec for spec in raw_cfg.inputs if spec not in cfg.inputs]
    if missing:
        raise ValueError(f"inputs must list {missing}: the kernel rebuilds the IQ from them")
    if any(m["folder"] == "raw" for m in mounts(cfg.inputs, user)):
        raise ValueError(
            "drop the rftrace-raw input: the kernel rebuilds data/raw/ with stage 1 and keeps "
            "its .json in the output"
        )
    steps = iq_steps(root, raw_config, cfg.smoke)
    if not steps:
        raise ValueError(f"{raw_config}: its subset selects no records, so there is no IQ to read")
    return steps


def build(
    root: Path,
    config_path: str,
    cfg: RunConfig,
    stage: str,
    user: str,
    commit: str,
    out: Path,
    raw_config: str | None = None,
) -> Path:
    """Render the kernel folder `out/<run_id>/` (plus run.json for kaggle_pull) and return it."""
    cli = STAGES[stage]
    steps = raw_plan(root, stage, cfg, raw_config, user)
    files = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted((root / "configs").rglob("*"))
        if p.is_file()
    }
    files["pyproject.toml"] = (root / "pyproject.toml").read_text(encoding="utf-8")
    slug = kernel_slug(cfg.run_id)
    script = render(
        "stage.py.j2",
        run_id=cfg.run_id,
        stage=stage,
        module=cli.module,
        commit=commit,
        config=config_path,
        seed=cfg.seed,
        smoke=cfg.smoke,
        repo_url=REPO_URL,
        out_folder=cli.out_folder,
        inputs=list(cfg.inputs),
        mounts=mounts(cfg.inputs, user),
        files=files,
        raw_config=raw_config,
        iq_module=STAGES["1"].module,
        iq_steps=steps,
    )
    kernel = f"{user}/{slug}"
    kernel_dir = write_kernel(out / cfg.run_id, script, kernel, gpu=cli.gpu)
    run = {
        "run_id": cfg.run_id,
        "stage": stage,
        "config": config_path,
        "raw_config": raw_config,
        "commit": commit,
        "inputs": list(cfg.inputs),
        "kernel": kernel,
    }
    (kernel_dir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    return kernel_dir


def check(
    stage: str, config_path: str, root: Path | None = None, raw_config: str | None = None
) -> tuple[RunConfig, str]:
    """The config and HEAD, or SystemExit with the reason the run would not be reproducible."""
    root = root or ROOT
    try:
        cfg = load_config(root / config_path)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if cfg.stage != stage:
        raise SystemExit(f"{config_path}: stage {cfg.stage}, but --stage {stage}")
    if stage not in STAGES:
        raise SystemExit(f"stage {stage} has no single-stage CLI; run stages one by one")
    extra = [raw_config] if raw_config else []
    changed = dirty([config_path, *extra, *NEEDS_COMMITTED], root=root)
    if changed:
        raise SystemExit(f"commit these first, the kernel installs HEAD:\n{changed}")
    commit = git("rev-parse", "HEAD", root=root)
    if not is_pushed(commit, root=root):
        raise SystemExit(f"push HEAD ({commit[:7]}) first: the kernel installs it from GitHub")
    return cfg, commit


def repo_path(arg: str) -> str:
    """A repo-relative POSIX path; an absolute path inside the repo is made relative."""
    path = Path(arg)
    if path.is_absolute():
        path = path.resolve().relative_to(ROOT)
    return path.as_posix()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stage", required=True, help="stage code: 1-6 or scenes")
    p.add_argument("--config", required=True, help="repo-relative path of the run config")
    p.add_argument(
        "--raw-config",
        help="stage 1 config that rebuilds the raw IQ, for a stage that reads it (stage 2)",
    )
    p.add_argument("--user", help="Kaggle user that owns the kernel; default: your Kaggle API user")
    p.add_argument("--dry-run", action="store_true", help="render only, do not push")
    args = p.parse_args(argv)

    config_path = repo_path(args.config)
    raw_config = repo_path(args.raw_config) if args.raw_config else None
    cfg, commit = check(args.stage, config_path, raw_config=raw_config)
    # A dry run pushes nothing, so it renders without Kaggle credentials (placeholder owner).
    user = args.user or kaggle_user(default=DRY_RUN_USER if args.dry_run else None)
    try:
        kernel_dir = build(ROOT, config_path, cfg, args.stage, user, commit, BUILD, raw_config)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"built {kernel_dir} for {user}/{kernel_slug(cfg.run_id)}")
    if args.dry_run:
        return
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    print(f"then: uv run python scripts/kaggle_pull.py {cfg.run_id}")


if __name__ == "__main__":
    sys.exit(main())
