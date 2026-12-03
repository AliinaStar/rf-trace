"""What a stage CLI shares with the Kaggle stage kernel (kaggle/stage.py.j2).

- Smoke runs: `smoke: true` in the config means "a handful of records". Every stage CLI picks
  them with `smoke_records`, so all stages agree on which records those are. A stage that trains
  and tests picks them per split (`smoke_per_split`), so train, val and test are all present.
- Training: only on Kaggle's GPU. `train_on_cuda` refuses CPU training unless the tests allow it
  (`ALLOW_CPU_TRAINING_ENV=1`).
- Metrics and diagnostics: the kernel sets `RFTRACE_RUN_DIR`. A CLI that evaluates writes its
  main metrics with `write_metrics` and its diagnostics (docs/experiments/README.md) into
  `diagnostics_dir()`; the kernel copies both into manifest.json. Off Kaggle the variable is
  unset, `write_metrics` does nothing and `diagnostics_dir()` is None.
- Raw IQ per archive (D11): a kernel that rebuilds the IQ runs a `needs_iq` stage once per
  archive and tells it, in `RFTRACE_IQ_PENDING`, how many archives are still to come. A stage
  that must see every record before it trains (stage 6 `cnn1d`) waits for `iq_pending() == 0`;
  the scene generator renders a scene once its sources' IQ is there and, at `iq_pending() == 0`,
  treats IQ that is still missing as an error. Off Kaggle the variable is unset and
  `iq_pending()` is 0: all of raw/ is there at once.

This is CLI glue: stage core functions stay free of disk I/O.
"""

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

SMOKE_RECORDS = 3
RUN_DIR_ENV = "RFTRACE_RUN_DIR"
# Training on the laptop is against the project rules (CLAUDE.md); tests set this to 1.
ALLOW_CPU_TRAINING_ENV = "RFTRACE_ALLOW_CPU_TRAINING"
SPLITS = ("train", "val", "test")
METRICS_FILE = "metrics.json"
DIAGNOSTICS_DIR = "diagnostics"
IQ_PENDING_ENV = "RFTRACE_IQ_PENDING"


def smoke_records(record_ids: Iterable[str], smoke: bool) -> list[str]:
    """record_ids sorted; with smoke, only the first SMOKE_RECORDS of them."""
    ids = sorted(set(record_ids))
    return ids[:SMOKE_RECORDS] if smoke else ids


def smoke_per_split(splits: Mapping[str, str], smoke: bool) -> list[str]:
    """Record ids (record_id -> split) to use, sorted. With smoke, `smoke_records` of **each**
    split, so a stage that trains and tests has train, val and test (the first few ids overall
    could all be train)."""
    picked: list[str] = []
    for split in SPLITS:
        picked += smoke_records((rid for rid, s in splits.items() if s == split), smoke)
    return sorted(picked)


def train_on_cuda(cuda_available: bool) -> bool:
    """True: train on CUDA. False: train on CPU, only with ALLOW_CPU_TRAINING_ENV=1 (tests).

    Otherwise SystemExit: training runs on Kaggle, never on the laptop (CLAUDE.md).
    """
    if cuda_available:
        return True
    if os.environ.get(ALLOW_CPU_TRAINING_ENV) == "1":
        return False
    raise SystemExit(
        "refusing to train on CPU: training runs on Kaggle (CLAUDE.md). "
        f"Tests may set {ALLOW_CPU_TRAINING_ENV}=1."
    )


def run_dir() -> Path | None:
    value = os.environ.get(RUN_DIR_ENV)
    return Path(value) if value else None


def diagnostics_dir() -> Path | None:
    """`<run dir>/diagnostics/`, created; None outside a stage kernel."""
    root = run_dir()
    if root is None:
        return None
    path = root / DIAGNOSTICS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_metrics(metrics: Mapping[str, object]) -> Path | None:
    """Write the stage's main metrics for the manifest; names per docs/experiments/README.md.

    Validated against the stage when the kernel builds the Manifest, not here.
    """
    root = run_dir()
    if root is None:
        return None
    root.mkdir(parents=True, exist_ok=True)
    path = root / METRICS_FILE
    path.write_text(json.dumps(dict(metrics), indent=2), encoding="utf-8")
    return path


def iq_pending() -> int:
    """Archives whose IQ the kernel has still to rebuild after this call; 0 off Kaggle."""
    value = os.environ.get(IQ_PENDING_ENV, "").strip()
    if not value:
        return 0
    try:
        pending = int(value)
    except ValueError as exc:
        raise ValueError(f"{IQ_PENDING_ENV}={value!r} is not a whole number") from exc
    if pending < 0:
        raise ValueError(f"{IQ_PENDING_ENV}={value!r} is negative")
    return pending
