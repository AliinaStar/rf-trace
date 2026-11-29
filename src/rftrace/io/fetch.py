"""Stage 1: get files of the RFUAV dataset from Hugging Face at a pinned revision."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def sevenzip() -> str:
    """The 7-Zip binary that reads RAR: the official `7zz` first, then `7z`, then the Windows path.

    Kaggle's own p7zip `7z` has no RAR codec; the stage kernel puts the official `7zz` on PATH.
    """
    for name in ("7zz", "7z"):
        if found := shutil.which(name):
            return found
    windows = Path(r"C:\Program Files\7-Zip\7z.exe")
    if windows.exists():
        return str(windows)
    raise RuntimeError("7-Zip not found: install it (7zz / 7z) or put it on PATH")


def hf_fetch(source: str, revision: str, archive: str, members: list[str], dest: Path) -> None:
    """Download `archive` at `revision`, extract `members` into `dest`, delete the archive."""
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / m).exists() for m in members):
        return
    rar = Path(
        hf_hub_download(source, archive, repo_type="dataset", revision=revision, local_dir=dest)
    )
    try:
        subprocess.run([sevenzip(), "x", str(rar), f"-o{dest}", "-y", *members], check=True)
    finally:
        rar.unlink(missing_ok=True)
    missing = [m for m in members if not (dest / m).exists()]
    if missing:
        raise FileNotFoundError(f"{archive} at {revision} has no {missing}")
