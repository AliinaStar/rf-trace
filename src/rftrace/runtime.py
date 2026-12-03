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


# Raw IQ arrives in parts on Kaggle (D11): the kernel rebuilds it one archive at a time and runs
# the stage after each. It sets this variable on every call but the last, so a stage that needs
# IQ of several archives together (the scene generator) knows that more is coming. Unset (the
# last call, or a local run on a whole raw/), IQ that is still missing is an error.
IQ_MORE_ENV = "RFTRACE_IQ_MORE"


def iq_more() -> bool:
    """Whether a later call of this stage gets more raw IQ (see IQ_MORE_ENV)."""
    return os.environ.get(IQ_MORE_ENV) == "1"
