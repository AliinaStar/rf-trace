"""Run one pipeline stage with one config on Kaggle.

    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml
    uv run python scripts/kaggle_run.py --stage 4 --config configs/trk_greedy.yaml --dry-run
    uv run python scripts/kaggle_run.py --stage scenes --config configs/scenes_v0.yaml \
        --raw-config configs/read_rfuav_subset.yaml
    uv run python scripts/kaggle_run.py --stage 2 --config configs/example_stft.yaml \
        --raw-config configs/example_read.yaml

Validates the config, refuses unless HEAD is pushed and configs/, src/ and pyproject.toml are
committed (the kernel installs rftrace from HEAD), renders kaggle/stage.py.j2 into
kaggle/_build/<run_id>/ and pushes it as the private kernel <user>/rftrace-<run_id>. --dry-run
stops after rendering and needs no Kaggle credentials. Bring the result back with
scripts/kaggle_pull.py <run_id>.

A stage that reads raw IQ (`needs_iq`, D11: stage 2, stage 6 cnn1d, the scene generator) needs
--raw-config: the stage 1 config whose subset and threshold rebuild the IQ. The kernel runs stage
1 into /tmp one archive at a time, runs its own stage after each archive (telling it how many
archives are still to come, RFTRACE_IQ_PENDING) and deletes the IQ before the next one. The scene
generator (`plans_from_meta`) also needs the rftrace-raw input: it plans every scene from
raw/*.json first.

A stage other than the generator that gets a scenes dataset (`rftrace-scenes[-<suffix>]@v<N>`)
reads its raw/ as data/raw: the scenes are recordings in the raw format, IQ included, so a
`needs_iq` stage then takes no --raw-config.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import yaml

from kaggle_common import (
    BUILD,
    ROOT,
    dirty,
    ensure_run_tag,
    git,
    is_pushed,
    kaggle_user,
    render,
    write_kernel,
)
from rftrace.config import ConfigError, RunConfig, load_config
from rftrace.io.rfuav import list_jobs
from rftrace.pipeline import STAGES, StageCli, stage_cli  # noqa: F401 (StageCli: test fakes)
from rftrace.runtime import IQ_PENDING_ENV, smoke_records

REPO_URL = "github.com/AliinaStar/rf-trace"
DRY_RUN_USER = "kaggle-user"  # kernel owner in a --dry-run without --user or Kaggle credentials
NEEDS_COMMITTED = ["configs", "src", "pyproject.toml"]
MAX_SLUG = 50  # Kaggle kernel titles are 5-50 characters
KAGGLE_VERSION = re.compile(r"^v(\d+)$")  # a dataset version
KERNEL_VERSION = re.compile(r"^k(\d+)$")  # a kernel output version: `owner/slug@k<N>`
# data/<folder> names the stages write (plus raw, which stage 1 and the IQ kernels write).
STAGE_FOLDERS = frozenset({"raw", "frames", "detections", "tracks", "results", "scenes"})
SRC_DATASET = "rftrace-src"  # <user>/rftrace-src: the rftrace wheel of the commit a kernel runs
SRC_WAIT_S = 600  # how long to wait for a new rftrace-src version to be ready
SRC_POLL_S = 10  # seconds between two checks of it
IQ_DIR = "_iq"  # repo-relative folder of the per-archive stage 1 configs inside the kernel
SCENES = "scenes"  # the generator's stage code and data folder; its raw/ is read as data/raw


def kernel_slug(run_id: str) -> str:
    slug = f"rftrace-{run_id}"
    if len(slug) > MAX_SLUG:
        raise ValueError(f"kernel slug {slug!r} is over {MAX_SLUG} characters; shorten the run_id")
    return slug


def data_folder(slug: str) -> str:
    """data/<folder> a dataset `rftrace-<folder>` fills. `rftrace-<folder>-<suffix>` (e.g.
    `rftrace-frames-full`, made from a kernel's output in the Kaggle UI) fills the same folder,
    when <folder> is one a stage writes."""
    name = slug.removeprefix("rftrace-")
    head = name.split("-", 1)[0]
    if name not in STAGE_FOLDERS and head in STAGE_FOLDERS:
        return head
    return name


def mounts(inputs: list[str], user: str, stage: str | None = None) -> list[dict]:
    """Kaggle inputs, datasets first: `[owner/]name@v<N>` and kernel outputs `[owner/]slug@k<N>`,
    owner defaulting to the user.

    Dataset `rftrace-<folder>` holds the files of data/<folder>/ and is linked there
    (`src_folder` is the folder it holds, `sub` a folder inside it to link instead of all of
    it). For any `stage` but the generator a scenes dataset is linked as data/raw: its `raw/`
    holds the scenes in the raw format (see `SCENES`). A kernel
    output (too big to pass through a laptop, e.g. the frames of the whole subset) gives every
    `data/<folder>/` it has that no dataset gave, except the stage's own output folder, and its
    `weights/` as `data/weights/` (trained weights, e.g. stage 5 `classify.weights`). Inputs with
    another version (e.g. `kitofrank/RFUAV@<revision>`, Hugging Face) are read by the stage itself.
    """
    datasets, kernels = [], []
    for spec in inputs:
        name, version = spec.rsplit("@", 1)
        owner, _, slug = name.rpartition("/")
        if match := KERNEL_VERSION.match(version):
            handle = f"{owner or user}/{slug}/versions/{match[1]}"
            kernels.append({"kind": "kernel", "handle": handle, "name": name, "folder": None})
            continue
        match = KAGGLE_VERSION.match(version)
        if not match:
            continue
        handle = f"{owner or user}/{slug}/versions/{match[1]}"
        src_folder = data_folder(slug)
        folder, sub = src_folder, ""
        if src_folder == SCENES and stage is not None and stage != SCENES:
            folder, sub = "raw", "raw"
        if any(m["folder"] == folder for m in datasets):
            raise ValueError(f"two inputs for data/{folder}: {spec} and an earlier one")
        datasets.append(
            {"kind": "dataset", "handle": handle, "name": name, "folder": folder,
             "src_folder": src_folder, "sub": sub}
        )  # fmt: skip
    return datasets + kernels


def dataset_sources(user: str, mount_list: list[dict]) -> list[str]:
    """Datasets to attach to the kernel (`owner/slug`): rftrace-src and every input.

    A batch kernel cannot attach a dataset itself ("New Datasets cannot be attached in
    non-interactive sessions"), so they go into kernel-metadata.json. Kaggle attaches the latest
    version; `fetch` in the kernel then asks for the exact version of the config.
    """
    inputs = [m["handle"].split("/versions/")[0] for m in mount_list if m["kind"] == "dataset"]
    return [f"{user}/{SRC_DATASET}", *inputs]


def kernel_sources(mount_list: list[dict]) -> list[str]:
    """Kernel outputs to attach (`owner/slug`), for the same reason as `dataset_sources`."""
    return [m["handle"].split("/versions/")[0] for m in mount_list if m["kind"] == "kernel"]


def chosen_by_archive(
    subset: dict, smoke: bool, records: list[str] | None = None
) -> dict[str, list[str]]:
    """Archive -> the record_ids stage 1 converts from it, archives and records in subset order.

    Picks records as stage 1 does (`_chosen` in rftrace.io.rfuav): with smoke the subset's
    `smoke_records`, else the first `runtime.smoke_records`; without smoke all of them. With
    smoke, `records` (the run's own smoke list, e.g. `scenes.smoke_records`) replaces the
    subset's list.
    """
    jobs = list_jobs(subset)
    ids = [j.record_id for j in jobs]
    listed = records or subset.get("smoke_records")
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


def iq_steps(
    root: Path, raw_config: str, smoke: bool, smoke_list: list[str] | None = None
) -> list[dict]:
    """One step per archive: the stage 1 config and subset that rebuild only that archive's IQ.

    Stage 1 is driven from the outside: each step's subset keeps only the models of its archive
    (and, with smoke, its smoke records: `smoke_list` if given, see `chosen_by_archive`), and its
    config is the raw config pointing at that subset, with the run's `smoke`. Files are
    repo-relative under IQ_DIR, written by the kernel.
    """
    data = yaml.safe_load((root / raw_config).read_text(encoding="utf-8"))
    subset_path = data["read"]["subset"]
    if not subset_path.startswith("configs/"):  # what check() makes sure is committed
        raise ValueError(f"{raw_config}: keep read.subset under configs/, got {subset_path}")
    subset = yaml.safe_load((root / subset_path).read_text(encoding="utf-8"))
    dump = {"sort_keys": False, "allow_unicode": True}
    steps = []
    chosen = chosen_by_archive(subset, smoke, smoke_list)
    for n, (archive, records) in enumerate(chosen.items(), start=1):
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
    """The IQ steps of a stage that reads IQ (empty for the others); ValueError if not runnable.

    A scenes dataset input (`mounts`) holds its IQ, so such a stage reads it and rebuilds none.
    """
    if not stage_cli(stage, cfg).needs_iq:
        if raw_config:
            raise ValueError(f"stage {stage} reads no raw IQ; drop --raw-config")
        return []
    scenes = [m["name"] for m in mounts(cfg.inputs, user, stage) if m.get("src_folder") == SCENES]
    if scenes and stage != SCENES:
        if raw_config:
            raise ValueError(f"{scenes[0]} already holds the IQ of the scenes; drop --raw-config")
        if cfg.stft and cfg.stft.noise:
            raise ValueError(
                "stft.noise on scenes: they carry their own noise level (nominal, D12), and "
                "the noisy copies would write into the read-only scenes input"
            )
        return []
    if not raw_config:
        raise ValueError(
            f"stage {stage} reads raw IQ, which no dataset keeps (D11): pass --raw-config "
            "configs/<read>.yaml, the stage 1 config that rebuilds it, or read scenes from an "
            "rftrace-scenes dataset input"
        )
    raw_cfg = load_config(root / raw_config)
    if raw_cfg.stage != "1":
        raise ValueError(f"--raw-config {raw_config}: stage {raw_cfg.stage}, not 1")
    missing = [spec for spec in raw_cfg.inputs if spec not in cfg.inputs]
    if missing:
        raise ValueError(f"inputs must list {missing}: the kernel rebuilds the IQ from them")
    raw_input = any(m["folder"] == "raw" for m in mounts(cfg.inputs, user, stage))
    if STAGES[stage].plans_from_meta and not raw_input:
        raise ValueError(
            f"stage {stage} plans from data/raw/*.json before any IQ comes: add the rftrace-raw "
            "input (the .json of the same subset and threshold)"
        )
    if raw_input and not STAGES[stage].plans_from_meta:
        raise ValueError(
            "drop the rftrace-raw input: the kernel rebuilds data/raw/ with stage 1 and keeps "
            "its .json in the output"
        )
    listed = cfg.scenes.smoke_records if cfg.smoke and cfg.scenes else None
    steps = iq_steps(root, raw_config, cfg.smoke, listed)
    if not steps:
        raise ValueError(f"{raw_config}: its subset selects no records, so there is no IQ to read")
    return steps


# kernel-metadata.json `machine_shape` values the Kaggle API accepts for a GPU (kagglesdk
# ApiSaveKernelRequest.machine_shape; `kaggle kernels push --accelerator` sets the same field).
ACCELERATORS = ("NvidiaTeslaT4", "NvidiaTeslaP100")


def predicts_only(stage: str, cfg: RunConfig) -> bool:
    """Stage 5 with every model given as weights: inference only, which runs on a CPU
    (`classify.cnn.inference_device`), so the kernel need not wait in the GPU queue."""
    c = cfg.classify
    if stage != "5" or c is None or c.weights is None:
        return False
    return c.backend != "lstm" or (c.lstm is not None and c.lstm.weights is not None)


def build(
    root: Path,
    config_path: str,
    cfg: RunConfig,
    stage: str,
    user: str,
    commit: str,
    out: Path,
    raw_config: str | None = None,
    accelerator: str | None = None,
    cpu: bool = False,
) -> Path:
    """Render the kernel folder `out/<run_id>/` (plus run.json for kaggle_pull) and return it.

    `cpu` drops the GPU of a stage 5 run that only predicts (see `predicts_only`).
    """
    cli = stage_cli(stage, cfg)
    if cpu:
        if accelerator is not None:
            raise ValueError("--cpu and --accelerator exclude each other")
        if not predicts_only(stage, cfg):
            raise ValueError(
                f"--cpu: only a stage 5 run with all its weights given predicts on a CPU;"
                f" stage {stage} with this config does not"
            )
        cli = replace(cli, gpu=False)
    if accelerator is not None and not cli.gpu:
        raise ValueError(f"--accelerator {accelerator}: stage {stage} runs on CPU")
    steps = raw_plan(root, stage, cfg, raw_config, user)
    files = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted((root / "configs").rglob("*"))
        if p.is_file()
    }
    files["pyproject.toml"] = (root / "pyproject.toml").read_text(encoding="utf-8")
    slug = kernel_slug(cfg.run_id)
    kernel_mounts = mounts(cfg.inputs, user, stage)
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
        mounts=kernel_mounts,
        files=files,
        src_dataset=f"{user}/{SRC_DATASET}",
        raw_config=raw_config,
        iq_module=STAGES["1"].module,
        iq_steps=steps,
        iq_pending_env=IQ_PENDING_ENV,
        keep_raw_meta=not cli.plans_from_meta,
    )
    kernel = f"{user}/{slug}"
    kernel_dir = write_kernel(
        out / cfg.run_id,
        script,
        kernel,
        gpu=cli.gpu,
        dataset_sources=dataset_sources(user, kernel_mounts),
        kernel_sources=kernel_sources(kernel_mounts),
        machine_shape=accelerator,
    )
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


def kaggle(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    """The kaggle CLI in `cwd`, with `-p .`-style relative paths: on Windows it mangles an
    absolute upload path into its cache folder name."""
    return subprocess.run(["kaggle", *args], cwd=cwd, capture_output=True, text=True)


def build_wheel(root: Path, commit: str, out: Path) -> Path:
    """The rftrace wheel of `commit` (from `git archive`, not the working tree) in `out`, next
    to a `COMMIT` file the kernel checks."""
    with tempfile.TemporaryDirectory(prefix="rftrace-src-") as tmp:
        archive = Path(tmp) / "src.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", "-o", str(archive), commit], cwd=root, check=True
        )
        tree = Path(tmp) / "tree"
        with tarfile.open(archive) as tar:
            tar.extractall(tree, filter="data")
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(out.resolve())], cwd=tree, check=True
        )
    wheels = sorted(out.glob("rftrace-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one rftrace wheel in {out}, found {wheels}")
    (out / "COMMIT").write_text(f"{commit}\n", encoding="utf-8")
    return wheels[0]


def publish_src(root: Path, commit: str, user: str) -> None:
    """Upload the wheel of `commit` as a new version of the private dataset <user>/rftrace-src
    and wait until that version is the one a kernel gets, so the kernel pushed next attaches it
    (no GitHub token).

    `ready` alone is not enough: right after `datasets version` the status can still describe
    the previous version. So it also waits until the dataset's `COMMIT` file is this commit.
    """
    handle = f"{user}/{SRC_DATASET}"
    with tempfile.TemporaryDirectory(prefix="rftrace-src-ds-") as tmp:
        folder = Path(tmp)
        build_wheel(root, commit, folder)
        meta = {"title": SRC_DATASET, "id": handle, "licenses": [{"name": "other"}]}
        (folder / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        exists = kaggle("datasets", "status", handle, cwd=folder).returncode == 0
        if exists:
            proc = kaggle("datasets", "version", "-p", ".", "-m", commit[:12], cwd=folder)
        else:
            proc = kaggle("datasets", "create", "-p", ".", cwd=folder)
        if proc.returncode != 0:
            raise SystemExit(f"uploading {handle} failed:\n{proc.stdout}{proc.stderr}")
    deadline = time.time() + SRC_WAIT_S
    seen = None
    while time.time() < deadline:
        status = kaggle("datasets", "status", handle, cwd=root).stdout.strip().splitlines()
        if status and status[-1] == "ready":
            seen = published_commit(handle)
            if seen == commit:
                print(f"{handle}: wheel of {commit[:7]} is ready")
                return
        time.sleep(SRC_POLL_S)
    raise SystemExit(
        f"{handle} does not serve the wheel of {commit[:7]} after {SRC_WAIT_S} s (its COMMIT: "
        f"{seen}); push the kernel again later"
    )


def published_commit(handle: str) -> str | None:
    """The `COMMIT` of the dataset's current version: what a kernel attaching it now gets."""
    with tempfile.TemporaryDirectory(prefix="rftrace-src-check-") as tmp:
        folder = Path(tmp)
        proc = kaggle(
            "datasets", "download", handle, "-f", "COMMIT", "-p", ".", "-o", "-q", cwd=folder
        )
        path = folder / "COMMIT"
        if proc.returncode != 0 or not path.exists():
            return None
        return path.read_text(encoding="utf-8").strip()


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
        help="stage 1 config that rebuilds the raw IQ, for a stage that reads it (2, 6, scenes)",
    )
    p.add_argument("--user", help="Kaggle user that owns the kernel; default: your Kaggle API user")
    p.add_argument("--dry-run", action="store_true", help="render only, do not push")
    p.add_argument(
        "--retag",
        action="store_true",
        help="rerun of the same run_id at a new commit: move the run/<run_id> tag to HEAD",
    )
    p.add_argument(
        "--accelerator",
        choices=ACCELERATORS,
        help="GPU stages only: machine_shape of the kernel; default: Kaggle's default GPU (T4 x2)",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="stage 5 that only predicts (all weights given): run the kernel without a GPU",
    )
    args = p.parse_args(argv)

    config_path = repo_path(args.config)
    raw_config = repo_path(args.raw_config) if args.raw_config else None
    cfg, commit = check(args.stage, config_path, raw_config=raw_config)
    # A dry run pushes nothing, so it renders without Kaggle credentials (placeholder owner).
    user = args.user or kaggle_user(default=DRY_RUN_USER if args.dry_run else None)
    try:
        kernel_dir = build(
            ROOT,
            config_path,
            cfg,
            args.stage,
            user,
            commit,
            BUILD,
            raw_config,
            args.accelerator,
            args.cpu,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"built {kernel_dir} for {user}/{kernel_slug(cfg.run_id)}")
    if args.dry_run:
        return
    # Before any upload, so a run_id already tagged at other code stops here. Smoke runs are
    # not logged (workflow.md §4), so no journal entry needs their commit kept.
    if not cfg.smoke:
        ensure_run_tag(cfg.run_id, commit, root=ROOT, retag=args.retag)
    publish_src(ROOT, commit, user)
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], check=True)
    print(f"then: uv run python scripts/kaggle_pull.py {cfg.run_id}")


if __name__ == "__main__":
    sys.exit(main())
