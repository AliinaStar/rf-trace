"""Shared by the kernel builders (kaggle_notebook.py, kaggle_run.py): git checks and rendering;
and by the pull scripts (kaggle_pull.py, kaggle_pull_data.py): reading a kernel's output.

A kernel folder is `runner.py` (a template from kaggle/ rendered with jinja2, values inlined as
Python literals) plus `kernel-metadata.json` for `kaggle kernels push`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"
BUILD = KAGGLE / "_build"
# The listing of a kernel output comes in pages; the Kaggle CLI asks for all of them back to back
# and Kaggle answers 429 (Too Many Requests) to a large output (thousands of frames). So pages
# are asked one at a time with a pause, and a page that gets 429 is asked again after a wait.
OUTPUT_PAGE = 200  # files a page, the API's max
OUTPUT_PAUSE_S = 2.0  # between two pages
OUTPUT_TRIES = 6  # per page
OUTPUT_WAIT_S = 60.0  # first wait after a 429; doubles each time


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


def run_tag(run_id: str) -> str:
    """The tag that keeps a run's commit reachable after its branch is deleted."""
    return f"run/{run_id}"


def tag_commits(
    tag: str, root: Path = ROOT, remote: str = "origin"
) -> tuple[str | None, str | None]:
    """(commit of the local tag, commit of the tag on `remote`); None where it is missing.

    Asks the remote (`ls-remote`), not the last fetch: the other person may have pushed the tag
    since.
    """
    ref = f"refs/tags/{tag}"
    local = subprocess.run(
        ["git", "rev-parse", "--quiet", "--verify", f"{ref}^{{commit}}"],
        cwd=root, capture_output=True, text=True,
    ).stdout.strip() or None  # fmt: skip
    lines = git("ls-remote", "--tags", remote, ref, f"{ref}^{{}}", root=root).splitlines()
    refs = dict(reversed(line.split("\t", 1)) for line in lines if "\t" in line)
    # An annotated tag lists the tag object under ref and its commit under ref^{}.
    return local, refs.get(f"{ref}^{{}}") or refs.get(ref)


def ensure_run_tag(
    run_id: str, commit: str, root: Path = ROOT, remote: str = "origin", *, retag: bool = False
) -> str:
    """Point the annotated tag `run/<run_id>` at `commit`, locally and on `remote`.

    Nothing to do where the tag is already at this commit (a re-push of the same run). When the
    local or the remote tag points at another commit, refuses (SystemExit) unless `retag`: a rerun
    of the same run_id after a fix (a new kernel version) moves the tag, and the journal entry,
    written by kaggle_pull.py from the last version's manifest, names the new commit too.
    """
    tag = run_tag(run_id)
    local, on_remote = tag_commits(tag, root=root, remote=remote)
    old = sorted({c for c in (local, on_remote) if c is not None and c != commit})
    if old and not retag:
        raise SystemExit(
            f"tag {tag} points at {', '.join(c[:7] for c in old)}, not HEAD ({commit[:7]}): "
            f"run_id {run_id} was run at other code. If this is a rerun of the same run, pass "
            "--retag to move the tag; otherwise give this run a new run_id."
        )
    if local != commit:
        message = f"Commit of run {run_id} (docs/experiments/{run_id}.yaml)"
        git("tag", "--force", "--annotate", "--message", message, tag, commit, root=root)
    if on_remote != commit:
        force = ["--force"] if on_remote is not None else []
        git("push", *force, remote, f"refs/tags/{tag}", root=root)
    if old:
        print(f"moved tag {tag}: {', '.join(c[:7] for c in old)} -> {commit[:7]}")
    elif on_remote != commit:
        print(f"pushed tag {tag} -> {commit[:7]}")
    return tag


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
    machine_shape: str | None = None,
) -> Path:
    """Write `runner.py` and `kernel-metadata.json` (private, internet on) into kernel_dir.

    `machine_shape` (a GPU kernel only) picks the accelerator; unset, Kaggle's default GPU.
    """
    if machine_shape is not None and not gpu:
        raise ValueError(f"machine_shape {machine_shape} set for a kernel without a GPU")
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
    if machine_shape is not None:
        meta["machine_shape"] = machine_shape
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return kernel_dir


class TooManyRequests(Exception):
    """Kaggle answered 429 to a listing page."""


def list_output_page(kernel: str, token: str | None) -> tuple[list[tuple[str, str]], str, str]:
    """One page of a kernel output's listing: ([(file name, download url)], log, next token).

    Raises TooManyRequests on a 429. Imports the Kaggle client only here (CI has no credentials).
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from requests import HTTPError

    owner, slug = kernel.split("/")[:2]
    api = KaggleApi()
    api.authenticate()
    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = owner, slug
    request.page_size = OUTPUT_PAGE
    request.page_token = token or ""
    try:
        with api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
    except HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 429:
            raise TooManyRequests(str(exc)) from exc
        raise
    files = [(f.file_name, f.url) for f in response.files or []]
    return files, response.log or "", response.next_page_token or ""


def fetch_file(url: str, path: Path) -> None:
    import requests

    response = requests.get(url, timeout=600)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def kernel_output(
    kernel: str,
    dest: Path,
    pattern: str,
    *,
    list_page=list_output_page,
    fetch=fetch_file,
    pause_s: float = OUTPUT_PAUSE_S,
    tries: int = OUTPUT_TRIES,
    wait_s: float = OUTPUT_WAIT_S,
) -> list[Path]:
    """Save the files of `kernel`'s output whose name matches `pattern` (re.search) under `dest`,
    and the kernel log as `<slug>.log`, as `kaggle kernels output` does; returns the saved files.

    The listing is read a page at a time with `pause_s` between pages; a page that gets 429 is
    asked again after `wait_s`, then twice as long each time, `tries` times at most.
    """
    rx = re.compile(pattern)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    token: str | None = None
    first = True
    while first or token:
        for attempt in range(tries):
            try:
                files, log, token = list_page(kernel, token)
                break
            except TooManyRequests:
                if attempt == tries - 1:
                    raise
                wait = wait_s * 2**attempt
                print(
                    f"{kernel}: Kaggle answered 429 (too many requests), next try in {wait:.0f} s"
                )
                time.sleep(wait)
        if first and log:
            (dest / f"{kernel.split('/')[1]}.log").write_text(log, encoding="utf-8")
        first = False
        for name, url in files:
            if rx.search(name):
                fetch(url, dest / name)
                saved.append(dest / name)
        if token:
            time.sleep(pause_s)
    return saved
