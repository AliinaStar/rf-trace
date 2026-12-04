"""Stage 2 CLI: `python -m rftrace.spectrogram --config <run config> --data-dir <dir>`.

Reads `<data-dir>/raw/` (stage 1) and writes `<data-dir>/frames/<record_id>/` (docs/contracts.md,
seam 2 -> 3).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rftrace.config import ConfigError, load_config
from rftrace.spectrogram.convert import convert_frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rftrace.spectrogram", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="run config, stage 2")
    parser.add_argument(
        "--data-dir", required=True, type=Path, help="data/ folder with raw/; frames/ goes in it"
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if cfg.stage != "2":
        raise SystemExit(f"{args.config}: stage is {cfg.stage}, this CLI runs stage 2")
    assert cfg.stft is not None  # the config schema guarantees it for stage 2
    if not (args.data_dir / "raw").is_dir():
        raise SystemExit(f"{args.data_dir / 'raw'} not found: run stage 1 first")

    counts = convert_frames(args.data_dir, cfg.stft, smoke=cfg.smoke, seed=cfg.seed)
    print(
        f"stage 2: {counts['records']} records, {counts['written']} written, "
        f"{counts['skipped']} already there"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
