"""Shared by the kernel builders (kaggle_notebook.py, kaggle_run.py): git checks and rendering;
and by the pull scripts (kaggle_pull.py, kaggle_pull_data.py): reading a kernel's output.

A kernel folder is `runner.py` (a template from kaggle/ rendered with jinja2, values inlined as
Python literals) plus `kernel-metadata.json` for `kaggle kernels push`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parents[1]
# Kaggle answers 429 (Too Many Requests) to the listing of a large kernel output (thousands of
# frames) for a while after the last call; it passes once it is left alone.
OUTPUT_TRIES = 6
OUTPUT_WAIT_S = 60.0  # first wait after a 429; doubles each time (about an hour over 6 tries)
KAGGLE = ROOT / "kaggle"
BUILD = KAGGLE / "_build"


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()


def dirty(paths: list[str], root: Path = ROOT) -> str:
    """`git status --porcelain` for these paths (untracked included); empty means clean."""
    return git("status", "--porcelain", "--untracked-files=all", "--", *paths, root=root)


def is_pushed(commit: str, root: Path = ROOT, remote: str = "origin") -> bool:
    """True if a branch of `remote` contains the commit (as of the last fetch).

    Only origin counts: kernels install from it, not from other remotes (e.g. fetched PR refs).
    """
    branches = git("branch", "--remotes", "--contains", commit, root=root).split()
    return any(b.startswith(f"{remote}/") for b in branches)


def kaggle_user(default: str | None = None) -> str:
    """The Kaggle API user: KAGGLE_USERNAME, else `username` in kaggle.json (key not read).

    Without either: `default` if given, else exit with a hint.
    """
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    try:
        return json.loads((config_dir / "kaggle.json").read_text(encoding="utf-8"))["username"]
    except (OSError, KeyError, ValueError) as exc:
        if default is not None:
            return default
        raise SystemExit("no Kaggle user: pass --user or set up ~/.kaggle/kaggle.json") from exc


def render(template: str, **context: object) -> str:
    """Render `kaggle/<template>`; `{{ x | py }}` writes x as a Python literal."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(KAGGLE),
        keep_trailing_newline=True,
        undefined=jinja2.StrictUndefined,
    )
    env.filters["py"] = repr
    return env.get_template(template).render(**context)


def write_kernel(
    kernel_dir: Path,
    script: str,
    kernel_id: str,
    *,
    gpu: bool = False,
    dataset_sources: list[str] | None = None,
    kernel_sources: list[str] | None = None,
) -> Path:
    """Write `runner.py` and `kernel-metadata.json` (private, internet on) into kernel_dir."""
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "runner.py").write_text(script, encoding="utf-8", newline="\n")
    meta = {
        "id": kernel_id,
        "title": kernel_id.split("/", 1)[1],
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": dataset_sources or [],
        "competition_sources": [],
        "kernel_sources": kernel_sources or [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return kernel_dir


def kernel_output(
    kernel: str, dest: Path, pattern: str, tries: int = OUTPUT_TRIES, wait_s: float = OUTPUT_WAIT_S
) -> None:
    """`kaggle kernels output` of the files matching `pattern` into `dest`, tried again after
    a 429 (waiting `wait_s`, then twice as long each time); any other failure is raised.

    200 a page, the CLI's max: the listing pages through the whole output to match the pattern.
    PYTHONUTF8: the CLI also saves the kernel log, and on Windows a non-cp1252 character in it
    crashes the CLI ("'charmap' codec can't encode") after the files are saved.
    """
    cmd = ["kaggle", "kernels", "output", kernel, "-p", str(dest), "-o", "-q"]
    cmd += ["--page-size", "200", "--file-pattern", pattern]
    for attempt in range(tries):
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            return
        except subprocess.CalledProcessError as exc:
            said = f"{exc.stdout or ''}{exc.stderr or ''}"
            if "429" not in said or attempt == tries - 1:
                sys.stderr.write(said)
                raise
            wait = wait_s * 2**attempt
            print(f"{kernel}: Kaggle answered 429 (too many requests), next try in {wait:.0f} s")
            time.sleep(wait)
