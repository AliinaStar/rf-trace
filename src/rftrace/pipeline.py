"""Run the chain stage by stage on one data folder (docs/workflow.md §2).

    python -m rftrace.pipeline --data-dir data --config configs/a.yaml --config configs/b.yaml ...

One run config per stage; each config's `stage` says which step it drives, so the order on the
command line does not matter. The stages given must be consecutive (e.g. 2-6 when `raw/` is
already there). Each stage stays a separate step: the pipeline runs
`python -m <module> --config <config> --data-dir <dir>` exactly as the Kaggle stage kernel does,
and the stage reads the folder of the one before it and writes its own. Nothing is passed in
memory. The first stage that fails stops the run, and a rerun skips what is done, because every
stage is idempotent per record_id. Run it from the repo root: stages read repo paths such as
`configs/data_rfuav_subset.yaml`, as in the kernel.

`STAGES` is the one map from stage code to CLI module; scripts/kaggle_run.py uses it too.
"""

import argparse
import importlib.util
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rftrace.config import ConfigError, RunConfig, load_config


@dataclass(frozen=True)
class StageCli:
    module: str  # python -m <module> --config <file> --data-dir <dir>
    out_folder: str  # data/<out_folder> it writes (docs/contracts.md)
    gpu: bool  # whether its Kaggle kernel asks for a GPU
    # Reads data/raw/*.npy. The IQ is a cache (D11): the Kaggle kernel rebuilds it with stage 1,
    # one archive at a time, and runs the stage after each archive (scripts/kaggle_run.py,
    # iq_steps). The stage must skip a done record without its .npy, and its metrics.json is
    # overwritten per call: an evaluating stage must score all records (done ones included) on
    # every call, so the last one counts. The local pipeline ignores it: there raw/ is whole.
    needs_iq: bool = False
    # With needs_iq: reads every data/raw/*.json before any IQ comes (the scene generator plans
    # all scenes first, then renders each once its sources' IQ is there, rftrace.scenes).
    # The kernel takes data/raw/*.json from the rftrace-raw input, which other IQ stages refuse,
    # and stage 1 rewrites the .json of each archive it rebuilds.
    plans_from_meta: bool = False


# Stage code -> its CLI. Stage 1 reads Hugging Face itself; stage 6 updates results/ in place.
# Stage 2, stage 6 cnn1d and the generator read IQ (D11). A stage whose kernel depends on its
# backend (stage 3 oracle, stage 6 stub): `stage_cli`.
STAGES: dict[str, StageCli] = {
    "1": StageCli("rftrace.io", "raw", gpu=False),
    "2": StageCli("rftrace.spectrogram", "frames", gpu=False, needs_iq=True),
    "3": StageCli("rftrace.detect", "detections", gpu=True),
    "4": StageCli("rftrace.track", "tracks", gpu=False),
    "5": StageCli("rftrace.classify", "results", gpu=True),
    # Backend cnn1d: trains a 1D CNN on IQ pieces. The stub: see STUB_6 and stage_cli.
    "6": StageCli("rftrace.fingerprint", "results", gpu=True, needs_iq=True),
    # The generator reads data/raw and writes a raw-format folder data/scenes/raw. It runs as a
    # kernel of its own (scripts/kaggle_run.py --stage scenes), not as a step of the chain.
    "scenes": StageCli("rftrace.scenes", "scenes", gpu=False, needs_iq=True, plans_from_meta=True),
}
# Stage 3 with `detect.backend: oracle` cuts the labelled boxes: no model, so no GPU.
ORACLE_3 = StageCli("rftrace.detect", "detections", gpu=False)
# Stage 6 with `fingerprint.backend: stub` copies stage 5's answer: no model, no IQ.
STUB_6 = StageCli("rftrace.fingerprint", "results", gpu=False)
# The stages the pipeline chains, in order; `scenes` is not one of them.
CHAIN = ("1", "2", "3", "4", "5", "6")
# Stages read repo-relative paths; the run is refused when this file is not found from the cwd.
REPO_MARKER = Path("configs/data_rfuav_subset.yaml")


def stage_cli(stage: str, cfg: RunConfig | None = None) -> StageCli:
    """The CLI of `stage` as the run config `cfg` drives it: `STAGES[stage]`, except stage 3
    with the oracle backend (no GPU) and stage 6 with the stub backend (neither a GPU nor the
    raw IQ)."""
    if stage == "3" and cfg is not None and cfg.detect and cfg.detect.backend == "oracle":
        return ORACLE_3
    if stage == "6" and cfg is not None and cfg.fingerprint and cfg.fingerprint.backend == "stub":
        return STUB_6
    return STAGES[stage]


class PipelineError(ValueError):
    """A set of configs the pipeline cannot run; the message says why."""


@dataclass(frozen=True)
class Step:
    stage: str
    config: Path
    cli: StageCli

    def argv(self, data_dir: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            self.cli.module,
            "--config",
            str(self.config),
            "--data-dir",
            str(data_dir),
        ]


def plan(configs: Sequence[tuple[Path, RunConfig]]) -> list[Step]:
    """Steps in stage order; refuse duplicates, gaps, `e2e` configs and mixed smoke flags."""
    by_stage: dict[str, Path] = {}
    problems = []
    for path, cfg in configs:
        if cfg.stage not in CHAIN:
            problems.append(f"{path}: stage {cfg.stage}; give one config per stage 1-6")
        elif cfg.stage in by_stage:
            problems.append(
                f"{path}: a second config for stage {cfg.stage} ({by_stage[cfg.stage]})"
            )
        else:
            by_stage[cfg.stage] = path
    if len({cfg.smoke for _, cfg in configs}) > 1:
        problems.append("smoke is true in some configs and false in others")
    if problems:
        raise PipelineError("\n".join(problems))
    if not by_stage:
        raise PipelineError("no configs given")

    order = sorted(by_stage, key=int)
    gaps = [s for s in map(str, range(int(order[0]), int(order[-1]) + 1)) if s not in by_stage]
    if gaps:
        raise PipelineError(f"no config for stage {', '.join(gaps)}; stages must be consecutive")
    return [Step(s, by_stage[s], STAGES[s]) for s in order]


def missing_modules(steps: Sequence[Step]) -> list[str]:
    """Stage CLIs that are not installed (`<module>.__main__` cannot be found).

    Raises PipelineError if a stage package is there but one of its own imports is missing
    (e.g. torch without the `cpu` extra): that is a missing dependency, not a missing stage.
    """
    return [s.cli.module for s in steps if not _has_main(s.cli.module)]


def _has_main(module: str) -> bool:
    try:
        return importlib.util.find_spec(f"{module}.__main__") is not None
    except ModuleNotFoundError as exc:
        # find_spec imports the parent packages; only a missing package of the stage itself
        # means "no CLI", any other missing module is a dependency of an existing stage.
        name = exc.name or ""
        if name and (module == name or module.startswith(f"{name}.")):
            return False
        raise PipelineError(f"{module} is there but cannot be imported: {exc}") from exc


Runner = Callable[[list[str]], int]


def _subprocess(argv: list[str]) -> int:
    return subprocess.run(argv).returncode


def run(steps: Sequence[Step], data_dir: Path, runner: Runner = _subprocess) -> int:
    """Run the steps in order; stop at the first one that fails and return its exit code."""
    for i, step in enumerate(steps, start=1):
        print(f"[pipeline] stage {step.stage} ({i}/{len(steps)}): {step.cli.module}", flush=True)
        code = runner(step.argv(data_dir))
        if code != 0:
            print(f"[pipeline] stage {step.stage} exited {code}; stopped", file=sys.stderr)
            return code
    print(f"[pipeline] done: stages {steps[0].stage}-{steps[-1].stage} -> {data_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rftrace.pipeline", description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        action="append",
        required=True,
        help="run config of one stage; repeat it, one per stage",
    )
    p.add_argument("--data-dir", type=Path, required=True, help="root of the stage folders")
    args = p.parse_args(argv)

    try:
        steps = plan([(path, load_config(path)) for path in args.config])
        missing = missing_modules(steps)
    except (ConfigError, PipelineError) as exc:
        print(exc, file=sys.stderr)
        return 2
    if missing:
        print(f"stage CLIs not installed: {', '.join(missing)}", file=sys.stderr)
        return 2
    if not REPO_MARKER.is_file():
        # Checked before any stage runs, so a wrong folder does not fail halfway through.
        print(f"{REPO_MARKER} not found: run the pipeline from the repo root", file=sys.stderr)
        return 2
    return run(steps, args.data_dir)


if __name__ == "__main__":
    raise SystemExit(main())
