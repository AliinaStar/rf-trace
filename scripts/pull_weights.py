"""Pull the frozen weights and the demo record of a GitHub Release to the laptop.

    uv run python scripts/pull_weights.py [--tag weights-2026-12-07]

Downloads every asset of the release with `gh release download` (the repo is private, so `gh`
must be logged in) into runs/_release/<tag>/, checks each file against the sha256 in the
release's WEIGHTS.md and places it:

- `<file>.pt` -> runs/<run_id>/weights/<name>, run_id from its WEIGHTS.md row and <name> from
  its optional `name` column (default: the file itself). Two runs' weights may share a name on
  disk (each run's `frame_cnn.pt`), but not in one release, so the asset gets another name;
- `demo-<record_id>.zip` -> unzipped into data/demo/ (frames/, raw/, detections/, tracks/,
  results/). Files already in data/demo/ stay; the record's own files are overwritten.
  The zip carries the record's raw IQ too, so the UI pages build from it with no other source:
  `uv run python scripts/ui_demo.py --data-dir data/demo --record <record_id>`.

WEIGHTS.md is the source of truth for which files a release has and their hashes.
`TAG` pins the release on purpose, so a commit always pulls the weights it was tested with:
a new release changes it in the PR that moves to it (docs/workflow.md §4); `--tag` is for a
one-off look at another release.
Frozen weights only (docs/workflow.md §4); working weights stay in the kernel outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REPO = "AliinaStar/rf-trace"
TAG = "weights-2026-12-07"
INDEX = "WEIGHTS.md"
DEMO_DIRS = ("frames", "raw", "detections", "tracks", "results")


@dataclass(frozen=True)
class Asset:
    file: str
    run_id: str
    sha256: str
    name: str = ""  # file name on disk; empty: the asset's own name

    @property
    def disk_name(self) -> str:
        return self.name or self.file


def parse_weights_md(text: str) -> list[Asset]:
    """The rows of the first table in WEIGHTS.md that has `file`, `run_id` and `sha256` columns."""
    header: list[str] | None = None
    assets: list[Asset] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            if assets:
                break  # the table ended
            continue
        cells = [c.strip().strip("`").strip() for c in line.strip("|").split("|")]
        if header is None:
            if {"file", "run_id", "sha256"} <= set(cells):
                header = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue  # the |---|---| row
        row = dict(zip(header, cells, strict=False))
        name = row.get("name", "")
        assets.append(
            Asset(row["file"], row["run_id"], row["sha256"].lower(), "" if name == "—" else name)
        )
    if not assets:
        raise SystemExit(f"no file | run_id | sha256 table in {INDEX}")
    return assets


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_hash(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise SystemExit(f"{path.name}: sha256 {actual}, {INDEX} says {expected}")


def destination(asset: Asset, root: Path) -> Path:
    """Where an asset goes: a .pt file to runs/<run_id>/weights/, a demo zip to data/demo/."""
    if asset.file.endswith(".pt"):
        if not asset.disk_name.endswith(".pt") or "/" in asset.disk_name or "\\" in asset.disk_name:
            raise SystemExit(f"{asset.file}: name {asset.disk_name!r} is not a plain .pt file name")
        return root / "runs" / asset.run_id / "weights" / asset.disk_name
    if asset.file.startswith("demo-") and asset.file.endswith(".zip"):
        return root / "data" / "demo"
    raise SystemExit(f"{asset.file}: neither a .pt nor a demo-*.zip; no place for it")


def check_members(names: list[str]) -> str:
    """The folder prefix to strip from the zip's members ("" or "<top>/").

    Every file must sit under one of DEMO_DIRS, either at the root of the zip or inside one top
    folder; anything else (absolute paths, "..", other folders) is refused.
    """
    files = [PurePosixPath(n) for n in names if not n.endswith("/")]
    if not files:
        raise SystemExit("the demo zip is empty")
    for p in files:
        # a zip names its folders with "/" only; a "\" or a drive is a path Windows reads otherwise
        if p.is_absolute() or ".." in p.parts or "\\" in str(p) or ":" in str(p):
            raise SystemExit(f"unsafe path in the demo zip: {p}")
    if all(p.parts[0] in DEMO_DIRS for p in files):
        return ""
    tops = {p.parts[0] for p in files}
    if len(tops) == 1 and all(len(p.parts) > 2 and p.parts[1] in DEMO_DIRS for p in files):
        return f"{tops.pop()}/"
    bad = sorted({str(p) for p in files if p.parts[0] not in DEMO_DIRS})[:3]
    raise SystemExit(f"the demo zip has files outside {', '.join(DEMO_DIRS)}: {bad}")


def unzip_demo(zip_path: Path, dest: Path) -> int:
    """Unzip the demo record into dest, leaving other files there alone; the count written."""
    with zipfile.ZipFile(zip_path) as zf:
        prefix = check_members(zf.namelist())
        count, root = 0, dest.resolve()
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest / info.filename.removeprefix(prefix)
            if not target.resolve().is_relative_to(root):  # whatever the separator
                raise SystemExit(f"{info.filename} would land outside {dest}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def download(tag: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["gh", "release", "download", tag, "--repo", REPO, "--dir", str(dest), "--clobber"]
    if subprocess.run(cmd).returncode:
        raise SystemExit(f"gh release download {tag} failed (is gh logged in with repo access?)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tag", default=TAG, help=f"release tag (default {TAG})")
    args = p.parse_args(argv)

    staging = ROOT / "runs" / "_release" / args.tag
    download(args.tag, staging)
    index = staging / INDEX
    if not index.exists():
        raise SystemExit(f"release {args.tag} has no {INDEX}")
    assets = parse_weights_md(index.read_text(encoding="utf-8"))

    for asset in assets:  # check every hash before placing anything
        path = staging / asset.file
        if not path.exists():
            raise SystemExit(f"{asset.file} is in {INDEX} but not in release {args.tag}")
        check_hash(path, asset.sha256)

    for asset in assets:
        src, dest = staging / asset.file, destination(asset, ROOT)
        if asset.file.endswith(".zip"):
            n = unzip_demo(src, dest)
            print(f"{asset.file}: {n} files -> {dest.relative_to(ROOT).as_posix()}/")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            print(f"{asset.file} -> {dest.relative_to(ROOT).as_posix()}")
    print(f"all {len(assets)} sha256 match {INDEX} of {args.tag}")


if __name__ == "__main__":
    sys.exit(main())
