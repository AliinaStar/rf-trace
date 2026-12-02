"""Stage 6 CLI: `python -m rftrace.fingerprint --config <run config> --data-dir <dir>`.

Reads `<data-dir>/results/<record_id>.json` (stage 5) and writes it back with the fingerprint
fields filled (docs/contracts.md, seam 5 -> 6). Stages 5 and 6 share `results/`, so stage 6
updates its input: each file is written to a temporary name and renamed, so a crash never leaves a
half-written result. Idempotent per record_id: a record the stub would not change is skipped.
"""

import argparse
import sys
from pathlib import Path

from rftrace.config import ConfigError, load_config
from rftrace.contracts import read_results, write_results
from rftrace.fingerprint.stub import fingerprint
from rftrace.runtime import smoke_records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m rftrace.fingerprint",
        description="Stage 6 (stub): fill device_* in data/results/<record_id>.json",
    )
    p.add_argument("--config", type=Path, required=True, help="run config, stage 6")
    p.add_argument("--data-dir", type=Path, required=True, help="data/ folder with results/")
    args = p.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if cfg.stage != "6":
        print(f"{args.config}: stage is {cfg.stage}, this CLI runs stage 6", file=sys.stderr)
        return 2
    assert cfg.fingerprint is not None  # the config schema guarantees it for stage 6
    if cfg.fingerprint.backend != "stub":
        print(f"{args.config}: fingerprint.backend {cfg.fingerprint.backend!r}", file=sys.stderr)
        return 2
    if cfg.fingerprint.level != "model":
        msg = f"{args.config}: fingerprint.level {cfg.fingerprint.level!r} is not in the stub"
        print(f"{msg}; RFUAV has no device id, use level: model", file=sys.stderr)
        return 2

    res_dir = args.data_dir / "results"
    if not res_dir.is_dir():
        print(f"{res_dir}: no such folder; run stage 5 first", file=sys.stderr)
        return 1

    paths = {p.stem: p for p in res_dir.glob("*.json")}
    written = skipped = 0
    for rid in smoke_records(paths, cfg.smoke):
        path = paths[rid]
        results = read_results(path)
        filled = fingerprint(results, cfg.fingerprint)
        if filled == results:
            skipped += 1
            continue
        tmp = path.with_name(path.name + ".tmp")
        try:
            write_results(tmp, filled)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        written += 1
    print(f"fingerprint: {written} written, {skipped} skipped (done) -> {res_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
