"""Which records stage 5 uses and which classes the CNN names. Pure; no torch, no disk."""

from collections.abc import Mapping

from rftrace.contracts import RawMeta
from rftrace.runtime import smoke_records

SPLITS = ("train", "val", "test")


def model_classes(subset: Mapping) -> list[str]:
    """Sorted canonical `model` names of a subset config (configs/data_rfuav_subset.yaml).

    docs/contracts.md: model names are always this key, never an archive or xml spelling.
    """
    models = subset.get("models")
    if not models:
        raise ValueError("subset config has no `models` list")
    names = {m["model"] for m in models}
    if len(names) < 2:
        raise ValueError(f"a classifier needs at least 2 models, the subset has {sorted(names)}")
    return sorted(names)


def select_records(metas: Mapping[str, RawMeta], smoke: bool) -> list[str]:
    """Record ids to use, sorted. A smoke run takes `smoke_records` of **each** split, so train,
    val and test are all present (the first SMOKE_RECORDS overall could all be train)."""
    picked: list[str] = []
    for split in SPLITS:
        picked += smoke_records((rid for rid, m in metas.items() if m.split == split), smoke)
    return sorted(picked)


def records_of(metas: Mapping[str, RawMeta], ids: list[str], split: str) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return [rid for rid in ids if metas[rid].split == split]
