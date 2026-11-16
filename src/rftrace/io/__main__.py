"""Stage 1 CLI: `python -m rftrace.io --config <run config> --data-dir <dir>`.

Reads the subset named in the config's `read` block, downloads the RFUAV slices from Hugging Face
and writes `<data-dir>/raw/<record_id>.npy` and `.json` (docs/contracts.md, seam 1 -> 2).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from rftrace.config import ConfigError, load_config
from rftrace.io.fetch import hf_fetch
from rftrace.io.rfuav import Fetch, convert


def main(argv: list[str] | None = None, *, fetch: Fetch = hf_fetch) -> int:
    parser = argparse.ArgumentParser(prog="python -m rftrace.io", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="run config, stage 1")
    parser.add_argument(
        "--data-dir", required=True, type=Path, help="data/ folder; raw/ goes in it"
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if cfg.stage != "1":
        raise SystemExit(f"{args.config}: stage is {cfg.stage}, this CLI runs stage 1")
    assert cfg.read is not None  # the config schema guarantees it for stage 1
    subset = yaml.safe_load(Path(cfg.read.subset).read_text(encoding="utf-8"))
    pinned = f"{subset['source']}@{subset['revision']}"
    if pinned not in cfg.inputs:
        raise SystemExit(f"{args.config}: inputs must list {pinned} (the subset's revision)")

    counts = convert(subset, cfg.read.threshold, args.data_dir, smoke=cfg.smoke, fetch=fetch)
    print(
        f"stage 1: {counts['records']} records, {counts['written']} written, "
        f"{counts['skipped']} already there"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
