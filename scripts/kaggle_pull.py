"""Bring back a stage run started by scripts/kaggle_run.py and start its journal entry.

    uv run python scripts/kaggle_pull.py 2026-11-15-as-4-trk-greedy

Waits until the kernel stops, downloads only manifest.json into runs/<run_id>/, validates it and
writes docs/experiments/<run_id>.yaml pre-filled from it: status `done` if the kernel finished,
`failed` otherwise; `question` from the config; `who` from the run_id. baseline and conclusion
stay null for a human. A smoke run (`smoke: true`) gets no entry. The kernel id comes from
kaggle/_build/<run_id>/run.json; on another laptop pass --kernel and --config.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import yaml

import journal
from kaggle_common import BUILD, ROOT
from rftrace.config import ConfigError, load_config
from rftrace.manifest import RUN_ID, STAGE_METRICS, Manifest, read_manifest

RUNS = ROOT / "runs"
ENTRIES = ROOT / "docs" / "experiments"
DONE, FAILED = "complete", ("error", "cancel")
HEADER = (
    "# Pre-filled by scripts/kaggle_pull.py from manifest.json. Fill baseline and conclusion;\n"
    "# add the kernel version to artifacts (kaggle:<user>/<kernel>@v<N>).\n"
)


def journal_entry(run: dict, manifest: Manifest | None, finished: bool, question: str | None):
    """The journal entry for a stage run, keys in _template.yaml order.

    `run` is kaggle/_build/<run_id>/run.json (run_id, stage, config, raw_config, commit, inputs,
    kernel); the manifest, when there is one, wins over it. `finished`: the kernel ended without
    an error. `raw_config` (the stage 1 config a kernel rebuilt the IQ with, D11) is written only
    when there is one.
    """
    run_id = run["run_id"]
    stage = manifest.stage if manifest else str(run["stage"])
    done = finished and manifest is not None
    if manifest and manifest.metrics:
        metrics = dict(manifest.metrics)
    elif done:  # names to fill in, as in the template
        metrics = dict.fromkeys(sorted(STAGE_METRICS[stage] or ()))
    else:
        metrics = None
    started = manifest.started_at.date() if manifest else date.fromisoformat(run_id[:10])
    raw_config = manifest.raw_config if manifest else run.get("raw_config")
    return {
        "run_id": run_id,
        "date": started,
        "who": RUN_ID.match(run_id)[1],
        "stage": int(stage) if stage.isdigit() else stage,
        "question": question,
        "commit": manifest.commit if manifest else run["commit"],
        "config": manifest.config if manifest else run["config"],
        **({"raw_config": raw_config} if raw_config else {}),
        "inputs": list(manifest.inputs if manifest else run["inputs"]),
        "metrics": metrics or None,
        "baseline": None,
        "artifacts": f"kaggle:{run['kernel']}",
        "status": "done" if done else "failed",
        "conclusion": None,
    }


def kernel_status(kernel: str) -> str:
    out = subprocess.run(
        ["kaggle", "kernels", "status", kernel], capture_output=True, text=True, check=True
    ).stdout
    match = re.search(r'status "([^"]+)"', out)
    if not match:
        raise SystemExit(f"cannot read the status of {kernel}:\n{out}")
    return match[1].lower()  # e.g. "complete" or "kernelworkerstatus.complete"


def wait(kernel: str, poll: float, timeout: float) -> bool:
    """True if the kernel completed, False if it errored or was cancelled."""
    deadline = time.monotonic() + timeout
    while True:
        status = kernel_status(kernel)
        if status.endswith(DONE):
            return True
        if any(word in status for word in FAILED):
            print(f"{kernel}: {status}")
            return False
        if time.monotonic() > deadline:
            raise SystemExit(f"{kernel} still {status} after {timeout:.0f} s; pull again later")
        print(f"{kernel}: {status}, next check in {poll:.0f} s")
        time.sleep(poll)


def download_manifest(kernel: str, dest: Path) -> Manifest | None:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "manifest.json"
    path.unlink(missing_ok=True)  # a manifest from an earlier pull must not pass for this one
    subprocess.run(
        ["kaggle", "kernels", "output", kernel, "-p", str(dest), "-o", "-q"]
        # The CLI pages through the whole output to match the pattern: 20 files a page (its
        # default) is hundreds of calls for 12 000 frames and Kaggle answers 429; 200 is its max.
        + ["--page-size", "200", "--file-pattern", r"^manifest\.json$"],
        check=True,
        # The CLI also saves the kernel log; on Windows a non-cp1252 character in it crashes the
        # CLI ("'charmap' codec can't encode") after the manifest is saved.
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    return read_manifest(path) if path.exists() else None


def write_entry(entry: dict, entries: Path = ENTRIES) -> Path:
    """Write <run_id>.yaml after journal.validate; never overwrite (the journal is append-only)."""
    path = entries / f"{entry['run_id']}.yaml"
    if path.exists():
        raise SystemExit(f"{path} exists; the journal is append-only")
    problems = journal.validate({**entry, "_file": entry["run_id"]})
    if problems:
        raise SystemExit("\n".join(problems))
    text = yaml.safe_dump(entry, sort_keys=False, allow_unicode=True)
    path.write_text(HEADER + text, encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run_id")
    p.add_argument("--kernel", help="<user>/<slug>; default: from kaggle/_build/<run_id>/run.json")
    p.add_argument("--config", help="repo path of the run config; default: from run.json")
    p.add_argument("--poll", type=float, default=60, help="seconds between status checks")
    p.add_argument("--timeout", type=float, default=12 * 3600, help="seconds to wait at most")
    args = p.parse_args(argv)

    run_file = BUILD / args.run_id / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
    run = {**run, "run_id": args.run_id}
    if args.kernel:
        run["kernel"] = args.kernel
    if args.config:
        run["config"] = args.config
    if "kernel" not in run or "config" not in run:
        raise SystemExit(f"no {run_file}: pass --kernel and --config")
    try:
        cfg = load_config(ROOT / run["config"])
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if cfg.run_id != args.run_id:
        raise SystemExit(f"{run['config']} has run_id {cfg.run_id}, not {args.run_id}")
    run.setdefault("stage", cfg.stage)
    run.setdefault("inputs", list(cfg.inputs))

    finished = wait(run["kernel"], args.poll, args.timeout)
    manifest = download_manifest(run["kernel"], RUNS / args.run_id)
    if manifest is None:
        print("no manifest.json in the kernel output (the kernel died before writing it)")
        if "commit" not in run:
            raise SystemExit("no commit known for the failed entry; write it by hand")
    elif manifest.run_id != args.run_id:
        raise SystemExit(f"manifest is for {manifest.run_id}, not {args.run_id}")
    smoke = manifest.smoke if manifest else cfg.smoke  # the manifest records what ran
    if smoke:  # smoke runs are not logged (docs/workflow.md §4)
        state = "finished" if finished and manifest else "FAILED"
        print(f"smoke run {state}; manifest in {RUNS / args.run_id}; no journal entry")
        return
    entry = journal_entry(run, manifest, finished, cfg.question)
    path = write_entry(entry)
    print(f"{entry['status']}: {path.relative_to(ROOT)}; then: uv run python scripts/journal.py")


if __name__ == "__main__":
    sys.exit(main())
