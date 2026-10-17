"""Build a Kaggle kernel that executes one notebook and keeps the executed .ipynb.

    uv run python scripts/kaggle_notebook.py notebooks/00_preconditions/03_as_pack_continuity.py \\
        --run-id 2026-10-17-as-0-pack-continuity-rerun --user alinastarchenko \\
        --config configs/chk_rfuav_pack_continuity.yaml --hf-dataset kitofrank/RFUAV
    uv run kaggle kernels push -p kaggle/_build/rftrace-03-as-pack-continuity

The kernel is kaggle/notebook_runner.py.j2 rendered with the notebook (as .ipynb, via jupytext),
the configs it reads and pyproject.toml (the notebooks find the repo root by it). One kernel per
notebook; every push is a new version. The notebook and configs must be committed: the kernel
records HEAD, and Kaggle is a runtime, not the source of truth (docs/workflow.md §4).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import jinja2
import jupytext

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "kaggle" / "notebook_runner.py.j2"
BUILD = ROOT / "kaggle" / "_build"


def kernel_slug(notebook: str) -> str:
    """`notebooks/00_x/03_as_pack_continuity.py` -> `rftrace-03-as-pack-continuity`."""
    return "rftrace-" + Path(notebook).stem.lower().replace("_", "-")


def build(
    root: Path,
    notebook: str,
    run_id: str,
    user: str,
    commit: str,
    configs: list[str],
    collect: list[str],
    hf_datasets: list[str],
    out: Path,
) -> Path:
    """Render the kernel folder `out/<slug>/` and return it. Paths are relative to `root`."""
    ipynb = jupytext.writes(jupytext.read(root / notebook), fmt="ipynb")
    files = {str(Path(notebook).with_suffix(".ipynb").as_posix()): ipynb}
    for rel in ["pyproject.toml", *configs]:
        files[rel] = (root / rel).read_text(encoding="utf-8")

    env = jinja2.Environment(keep_trailing_newline=True, undefined=jinja2.StrictUndefined)
    env.filters["py"] = repr
    script = env.from_string(TEMPLATE.read_text(encoding="utf-8")).render(
        run_id=run_id,
        notebook=Path(notebook).as_posix(),
        commit=commit,
        files=files,
        collect=collect,
        hf_datasets=hf_datasets,
    )

    slug = kernel_slug(notebook)
    kernel_dir = out / slug
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "runner.py").write_text(script, encoding="utf-8", newline="\n")
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return kernel_dir


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("notebook", help="repo-relative path of the py:percent notebook")
    p.add_argument("--run-id", required=True, help="journal run_id; names the executed .ipynb")
    p.add_argument("--user", required=True, help="Kaggle user name that owns the kernel")
    p.add_argument("--config", action="append", default=[], help="config file the notebook reads")
    p.add_argument("--collect", action="append", default=[], help="extra output glob")
    p.add_argument("--hf-dataset", action="append", default=[], help="log this dataset's revision")
    args = p.parse_args()

    dirty = git("status", "--porcelain", "--", args.notebook, *args.config)
    if dirty:
        sys.exit(f"commit these first, the kernel records HEAD:\n{dirty}")
    kernel_dir = build(
        ROOT,
        args.notebook,
        args.run_id,
        args.user,
        git("rev-parse", "HEAD"),
        args.config,
        args.collect,
        args.hf_dataset,
        BUILD,
    )
    print(f"built {kernel_dir}\npush: uv run kaggle kernels push -p {kernel_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
