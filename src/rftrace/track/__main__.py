"""Stage 4 CLI: data/detections/<record_id>.csv -> data/tracks/<record_id>.json.

    python -m rftrace.track --config configs/example_track.yaml --data-dir data

`track.method` picks the tracker (`greedy`, `features`); `track.max_gap_share`, if set, then drops
tracks with too many missing frames (`common.filter_gaps`).

Idempotent per record_id and settings: a record is skipped only if its tracks file exists and
`data/tracks/settings/<record_id>.json` holds the same `TrackSettings`, so a run with another
`max_df` or `max_gap` redoes the record instead of keeping tracks of the old settings. The
settings file sits in a subfolder because stage 5 reads every `tracks/*.json` as tracks. Each file
is written to a temporary name and renamed, and the settings file is written last, so a crash
never leaves a record that looks done.
"""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from rftrace.config import ConfigError, TrackSettings, load_config
from rftrace.contracts import Detection, Track, read_detections, write_tracks
from rftrace.track import features, greedy
from rftrace.track.common import filter_gaps

TRACKERS = {"greedy": greedy.track, "features": features.track}


def track(detections: list[Detection], settings: TrackSettings) -> list[Track]:
    """The tracks of one record with the configured method, after the gap filter."""
    return filter_gaps(TRACKERS[settings.method](detections, settings), settings.max_gap_share)


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _is_done(out: Path, settings_path: Path, settings: TrackSettings) -> bool:
    """True if `out` exists and was made with exactly these settings (a stale one is redone)."""
    if not (out.exists() and settings_path.exists()):
        return False
    try:
        return TrackSettings.model_validate_json(settings_path.read_bytes()) == settings
    except ValidationError:
        return False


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
    settings_dir = out_dir / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    settings_json = cfg.track.model_dump_json(indent=2).encode()

    written = skipped = 0
    for csv_path in sorted(det_dir.glob("*.csv")):
        out = out_dir / f"{csv_path.stem}.json"
        settings_path = settings_dir / f"{csv_path.stem}.json"
        if _is_done(out, settings_path, cfg.track):
            skipped += 1
            continue
        detections = read_detections(csv_path)
        if any(d.record_id != csv_path.stem for d in detections):
            msg = f"{csv_path}: rows with a record_id other than {csv_path.stem!r}"
            print(msg, file=sys.stderr)
            return 1
        settings_path.unlink(missing_ok=True)  # old settings must not vouch for new tracks
        tmp = out.with_name(out.name + ".tmp")
        write_tracks(tmp, track(detections, cfg.track))
        tmp.replace(out)
        _write(settings_path, settings_json)  # last: marks the record done
        written += 1
    print(f"tracks: {written} written, {skipped} skipped (same settings) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
