"""Stage 3 CLI: `python -m rftrace.detect --config <run config> --data-dir <dir>`.

Backend `oracle`: reads `<data-dir>/raw/<id>.json` (labels) and `<data-dir>/frames/<id>/meta.json`
and writes `<data-dir>/detections/<id>.csv` (docs/contracts.md, seam 3 -> 4). It needs no model and
no pictures. The output depends only on those two files, so it is rewritten on every run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rftrace.config import ConfigError, load_config
from rftrace.contracts import read_frames_meta, read_raw_meta, write_detections
from rftrace.detect.oracle import oracle_detections
from rftrace.runtime import smoke_records


def run_oracle(data_dir: Path, *, smoke: bool) -> dict[str, int]:
    """Write `data_dir/detections/<record_id>.csv` for every record that has frames."""
    data_dir = Path(data_dir)
    ids = [p.parent.name for p in sorted((data_dir / "frames").glob("*/meta.json"))]
    if not ids:
        raise ValueError(f"no frames in {data_dir / 'frames'}: run stage 2 first")
    out_dir = data_dir / "detections"
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = smoke_records(ids, smoke)
    total = 0
    for record_id in chosen:
        raw_path = data_dir / "raw" / f"{record_id}.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"{raw_path}: the record has frames but no raw meta")
        detections = oracle_detections(
            read_raw_meta(raw_path), read_frames_meta(data_dir / "frames" / record_id / "meta.json")
        )
        write_detections(out_dir / f"{record_id}.csv", detections)
        total += len(detections)
    return {"records": len(chosen), "detections": total}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rftrace.detect", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="run config, stage 3")
    parser.add_argument(
        "--data-dir", required=True, type=Path, help="data/ folder with raw/ and frames/"
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        raise SystemExit(str(exc)) from exc
    if cfg.stage != "3":
        raise SystemExit(f"{args.config}: stage is {cfg.stage}, this CLI runs stage 3")
    assert cfg.detect is not None  # the config schema guarantees it for stage 3
    if cfg.detect.backend != "oracle":
        raise SystemExit("detect.backend yolo is not implemented yet (#30); use backend: oracle")
    try:
        counts = run_oracle(args.data_dir, smoke=cfg.smoke)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"stage 3 (oracle): {counts['records']} records, {counts['detections']} detections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
