"""Run one pipeline stage with one config on Kaggle.

    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml
    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml --dry-run
    uv run python scripts/kaggle_run.py --stage scenes --config configs/scenes_v0.yaml

Validates the config, refuses unless HEAD is pushed and configs/, src/ and pyproject.toml are
committed (the kernel installs rftrace from HEAD), renders kaggle/stage.py.j2 into
kaggle/_build/<run_id>/ and pushes it as the private kernel <user>/rftrace-<run_id>. --dry-run
stops after rendering and needs no Kaggle credentials. Bring the result back with
scripts/kaggle_pull.py <run_id>.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from kaggle_common import BUILD, ROOT, dirty, git, is_pushed, kaggle_user, render, write_kernel
from rftrace.config import ConfigError, RunConfig, load_config

REPO_URL = "github.com/AliinaStar/rf-trace"
DRY_RUN_USER = "kaggle-user"  # kernel owner in a --dry-run without --user or Kaggle credentials
NEEDS_COMMITTED = ["configs", "src", "pyproject.toml"]
MAX_SLUG = 50  # Kaggle kernel titles are 5-50 characters
KAGGLE_VERSION = re.compile(r"^v(\d+)$")


@dataclass(frozen=True)
class StageCli:
    module: str  # python -m <module> --config <file> --data-dir <dir>
    out_folder: str  # data/<out_folder> it writes (docs/contracts.md)
    gpu: bool


# Stage code -> its CLI. Stage 1 (Marta, #8) reads Hugging Face itself; stage 6 updates results.
STAGES: dict[str, StageCli] = {
    "1": StageCli("rftrace.io", "raw", gpu=False),
    "2": StageCli("rftrace.spectrogram", "frames", gpu=False),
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


def build(
    root: Path, config_path: str, cfg: RunConfig, stage: str, user: str, commit: str, out: Path
) -> Path:
    """Render the kernel folder `out/<run_id>/` (plus run.json for kaggle_pull) and return it."""
    cli = STAGES[stage]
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
    )
    kernel = f"{user}/{slug}"
    kernel_dir = write_kernel(out / cfg.run_id, script, kernel, gpu=cli.gpu)
    run = {
        "run_id": cfg.run_id,
        "stage": stage,
        "config": config_path,
        "commit": commit,
        "inputs": list(cfg.inputs),
        "kernel": kernel,
    }
    (kernel_dir / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    return kernel_dir


def check(stage: str, config_path: str, root: Path | None = None) -> tuple[RunConfig, str]:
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
    changed = dirty([config_path, *NEEDS_COMMITTED], root=root)
    if changed:
        raise SystemExit(f"commit these first, the kernel installs HEAD:\n{changed}")
    commit = git("rev-parse", "HEAD", root=root)
    if not is_pushed(commit, root=root):
        raise SystemExit(f"push HEAD ({commit[:7]}) first: the kernel installs it from GitHub")
    return cfg, commit


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--stage", required=True, help="stage code: 1-6 or scenes")
    p.add_argument("--config", required=True, help="repo-relative path of the run config")
    p.add_argument("--user", help="Kaggle user that owns the kernel; default: your Kaggle API user")
    p.add_argument("--dry-run", action="store_true", help="render only, do not push")
    args = p.parse_args(argv)

    config = Path(args.config)
    if config.is_absolute():
        config = config.resolve().relative_to(ROOT)
    config_path = config.as_posix()
    cfg, commit = check(args.stage, config_path)
    # A dry run pushes nothing, so it renders without Kaggle credentials (placeholder owner).
    user = args.user or kaggle_user(default=DRY_RUN_USER if args.dry_run else None)
    try:
        kernel_dir = build(ROOT, config_path, cfg, args.stage, user, commit, BUILD)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"built {kernel_dir} for {user}/{kernel_slug(cfg.run_id)}")
    if args.dry_run:
        return
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    print(f"then: uv run python scripts/kaggle_pull.py {cfg.run_id}")


if __name__ == "__main__":
    sys.exit(main())
