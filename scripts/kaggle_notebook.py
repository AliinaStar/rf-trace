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
import sys
from pathlib import Path

import jupytext

from kaggle_common import BUILD, ROOT, dirty, git, render, write_kernel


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

    script = render(
        "notebook_runner.py.j2",
        run_id=run_id,
        notebook=Path(notebook).as_posix(),
        commit=commit,
        files=files,
        collect=collect,
        hf_datasets=hf_datasets,
    )
    slug = kernel_slug(notebook)
    return write_kernel(out / slug, script, f"{user}/{slug}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("notebook", help="repo-relative path of the py:percent notebook")
    p.add_argument("--run-id", required=True, help="journal run_id; names the executed .ipynb")
    p.add_argument("--user", required=True, help="Kaggle user name that owns the kernel")
    p.add_argument("--config", action="append", default=[], help="config file the notebook reads")
    p.add_argument("--collect", action="append", default=[], help="extra output glob")
    p.add_argument("--hf-dataset", action="append", default=[], help="log this dataset's revision")
    args = p.parse_args()

    changed = dirty([args.notebook, *args.config])
    if changed:
        sys.exit(f"commit these first, the kernel records HEAD:\n{changed}")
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
