"""Stage 4 CLI: data/detections/<record_id>.csv -> data/tracks/<record_id>.json.

    python -m rftrace.track --config configs/example_track.yaml --data-dir data

Idempotent per record_id: a record whose tracks file exists is skipped. Each file is written to a
temporary name and renamed, so a crash never leaves a half-written file that looks done.
"""

import argparse
import sys
from pathlib import Path

from rftrace.config import ConfigError, load_config
from rftrace.contracts import read_detections, write_tracks
from rftrace.track.greedy import track


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m rftrace.track",
        description="Stage 4: data/detections/<record_id>.csv -> data/tracks/<record_id>.json",
    )
    p.add_argument("--config", type=Path, required=True, help="run config with a 'track' block")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="root of the stage folders")
    args = p.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if cfg.track is None:
        print(f"{args.config}: stage {cfg.stage} has no 'track' block", file=sys.stderr)
        return 2

    det_dir = args.data_dir / "detections"
    out_dir = args.data_dir / "tracks"
    if not det_dir.is_dir():
        print(f"{det_dir}: no such folder", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    written = skipped = 0
    for csv_path in sorted(det_dir.glob("*.csv")):
        out = out_dir / f"{csv_path.stem}.json"
        if out.exists():
            skipped += 1
            continue
        detections = read_detections(csv_path)
        if any(d.record_id != csv_path.stem for d in detections):
            msg = f"{csv_path}: rows with a record_id other than {csv_path.stem!r}"
            print(msg, file=sys.stderr)
            return 1
        tmp = out.with_name(out.name + ".tmp")
        write_tracks(tmp, track(detections, cfg.track))
        tmp.replace(out)
        written += 1
    print(f"tracks: {written} written, {skipped} skipped (exist) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
