"""Bring the small files of a chain's kernel outputs into one data folder, for rftrace.evaluate.

    uv run python scripts/kaggle_pull_data.py --out data/eval/noise \\
        martahr/rftrace-2026-12-04-mh-2-stft-512-noise \\
        martahr/rftrace-2026-12-04-mh-3-oracle-noise \\
        martahr/rftrace-2026-12-04-mh-4-greedy-noise \\
        martahr/rftrace-2026-12-04-mh-5-frame-cnn-vote-noise
    uv run python -m rftrace.evaluate --stage e2e --data-dir data/eval/noise

Downloads from each kernel output only what evaluation reads: `data/raw/*.json` (truth),
`data/frames/<id>/meta.json` (frame geometry; never the pictures), and every file of
`data/detections/`, `data/tracks/`, `data/results/`. A folder comes from the first kernel listed
that has it, as in the stage kernel, so list the chain's own kernels, not an input it read
weights from (whose `data/results/` is another run's). The Kaggle CLI serves the latest version
of a kernel's output; the folder records which kernels it came from in `sources.txt`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Only what rftrace.evaluate reads; the frames' pictures (GBs) are never downloaded.
WANTED = r"^data/(raw/[^/]+\.json|frames/[^/]+/meta\.json|(detections|tracks|results)/.+)$"
FOLDERS = ("raw", "frames", "detections", "tracks", "results")


def download(kernel: str, dest: Path) -> None:
    subprocess.run(
        ["kaggle", "kernels", "output", kernel, "-p", str(dest), "-o", "-q"]
        # 200 a page (the CLI's max): it pages through every frame to match the pattern.
        + ["--page-size", "200", "--file-pattern", WANTED],
        check=True,
        env={**os.environ, "PYTHONUTF8": "1"},  # the kernel log may not fit cp1252 (Windows)
    )


def merge(outputs: list[tuple[str, Path]], out: Path) -> dict[str, str]:
    """Move `<output>/data/<folder>` into `out/<folder>`, the first output with a folder winning.

    Returns folder -> the kernel it came from.
    """
    taken: dict[str, str] = {}
    for kernel, root in outputs:
        for folder in FOLDERS:
            src = root / "data" / folder
            if folder in taken or not src.is_dir() or not any(src.iterdir()):
                continue
            shutil.move(str(src), str(out / folder))
            taken[folder] = kernel
    return taken


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("kernels", nargs="+", help="<user>/<slug> of each kernel of the chain")
    p.add_argument("--out", type=Path, required=True, help="data folder to create")
    args = p.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; pick a new folder (nothing is overwritten)")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        outputs = []
        for n, kernel in enumerate(args.kernels):
            dest = Path(tmp) / str(n)
            print(f"{kernel}: downloading the files evaluation reads")
            download(kernel, dest)
            outputs.append((kernel, dest))
        taken = merge(outputs, args.out)
    for folder, kernel in taken.items():
        n = sum(1 for f in (args.out / folder).rglob("*") if f.is_file())
        print(f"{folder}/: {n} files from {kernel}")
    missing = [k for k in args.kernels if k not in taken.values()]
    if missing:
        print(f"nothing taken from {', '.join(missing)}", file=sys.stderr)
    lines = [f"{folder}\t{kernel}" for folder, kernel in taken.items()]
    (args.out / "sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
