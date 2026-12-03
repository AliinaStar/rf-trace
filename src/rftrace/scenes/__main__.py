"""Scene generator CLI: `python -m rftrace.scenes --config <file> --data-dir <dir>`.

Reads the recordings in `<dir>/raw/` and writes scenes as a new raw-format folder,
`<dir>/scenes/raw/<record_id>.{npy,json}` (docs/contracts.md seam 1 -> 2), so that the stages
read it with `--data-dir <dir>/scenes`.

- Deterministic: every scene comes from the run's seed alone (`rftrace.scenes.core`), planned
  from `raw/*.json` only, so the plan does not depend on which IQ is there.
- Idempotent per scene id: a scene whose `.json` and `.npy` exist is skipped. The `.json` is
  written last and atomically (temp file, then rename), so it marks a finished scene. An
  existing scene with other sources or mixing parameters is an error, not something to
  overwrite: the folder belongs to another config.
- IQ that arrives in parts (D11, the Kaggle kernel rebuilds `raw/*.npy` one archive at a time and
  runs this CLI after each): a scene is rendered as soon as the IQ of all its sources is there.
  For a scene still waiting, the samples it reads of the sources that are there now are kept in
  `<dir>/_scenes_cache/` (see `keep_windows`), with each source's `mean_power`, so the kernel can
  delete `raw/*.npy` before the next archive. While `rftrace.runtime.iq_pending()` says more IQ
  comes, a waiting scene is fine; otherwise (the last call, or a whole local `raw/`) it is an
  error naming the records whose IQ never came. The cache is removed once every scene is written.
- `smoke: true`: sources are only `scenes.smoke_records`, or without that list the
  `smoke_records(...)` of `raw/`; at most `SMOKE_RECORDS` scenes per split, and splits without a
  usable smoke record are skipped.
"""

import argparse
import dataclasses
import json
import os
import shutil
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from rftrace.config import ConfigError, RunConfig, ScenesSettings, load_config
from rftrace.contracts import RawMeta, read_raw_iq, read_raw_meta, write_raw_iq, write_raw_meta
from rftrace.runtime import SMOKE_RECORDS, SPLITS, iq_pending, smoke_records, write_metrics
from rftrace.scenes.core import (
    SceneError,
    ScenePlan,
    is_usable,
    mean_power,
    plan_scenes,
    render_scene,
)

OUT_FOLDER = Path("scenes") / "raw"
CACHE_FOLDER = Path("_scenes_cache")  # outside OUT_FOLDER: never part of the output
PLAN_FILE = "plan.json"
POWERS_FILE = "powers.json"


def plan_run(cfg: RunConfig, metas: Sequence) -> list[ScenePlan]:
    """Plans of this run's scenes from the metadata of `raw/`; smoke rules applied."""
    s: ScenesSettings = cfg.scenes  # type: ignore[assignment]  # RunConfig checks it is there
    if cfg.smoke and s.smoke_records:
        unknown = sorted(set(s.smoke_records) - {m.record_id for m in metas})
        if unknown:
            raise SceneError(f"scenes.smoke_records not in raw/: {unknown}")
        ids = set(s.smoke_records)
    else:
        ids = set(smoke_records((m.record_id for m in metas), cfg.smoke))
    metas = [m for m in metas if m.record_id in ids]
    n_scenes = s.n_scenes.model_dump()
    if cfg.smoke:
        usable = {m.split for m in metas if is_usable(m)}
        n_scenes = {k: min(n, SMOKE_RECORDS) if k in usable else 0 for k, n in n_scenes.items()}
    return plan_scenes(
        metas,
        seed=cfg.seed,
        duration_s=s.duration_s,
        n_scenes=n_scenes,
        n_sources=s.n_sources,
        empty_share=s.empty_share,
        time_shift_s=s.time_shift_s,
        freq_shift_hz=s.freq_shift_hz,
        edge_margin_hz=s.edge_margin_hz,
        power_ratio_db=s.power_ratio_db,
        snr_db=s.snr_db,
    )


def _same_scene(path: Path, plan: ScenePlan) -> bool:
    """Whether the scene already at `path` was made from `plan` (sources and drawn values)."""
    meta = read_raw_meta(path)
    mix = meta.labels.mix
    drawn = plan.mix.as_labels()
    return (
        tuple(meta.labels.sources) == plan.sources
        and meta.split == plan.split
        and meta.duration == plan.duration_s
        and {k: mix.get(k) for k in drawn} == drawn
    )


def used_records(plan: ScenePlan) -> list[str]:
    """The records whose IQ rendering `plan` reads: its sources, or an empty scene's template."""
    return [*plan.sources, *([plan.template] if plan.template else [])]


def windows(plan: ScenePlan, metas: dict[str, RawMeta], lengths: dict[str, int]) -> Iterable:
    """`(record_id, start, stop)`: the samples of each source in `lengths` that rendering
    `plan` reads.

    Source sample `i` lands at scene sample `i + shift` (rftrace.scenes.core), and the scene has
    `round(duration_s * fs)` samples, so only `[max(0, -shift), min(len, n - shift))` is read.
    An empty scene's template gives its length and power only: no samples.
    """
    for rid, sm in zip(plan.sources, plan.mix.sources, strict=True):
        if rid not in lengths:
            continue
        fs = metas[rid].sample_rate
        shift = round(sm.time_shift_s * fs)
        n = round(plan.duration_s * fs)
        start, stop = max(0, -shift), min(lengths[rid], n - shift)
        if start < stop:
            yield rid, start, stop


def _plan_json(plans: Sequence[ScenePlan]) -> list:
    return json.loads(json.dumps([dataclasses.asdict(p) for p in plans]))


def check_plan(cache: Path, plans: Sequence[ScenePlan]) -> None:
    """Fail if an earlier call (whose waiting scenes are cached) planned other scenes.

    The plan comes from `raw/*.json`. In the kernel most of them come from the `rftrace-raw`
    dataset and stage 1 rewrites those of each archive it rebuilds: a different plan means that
    dataset was made with another subset, threshold or code than stage 1 here.
    """
    saved = cache / PLAN_FILE
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != _plan_json(plans):
        raise SceneError(
            f"the scenes planned from raw/*.json differ from those of an earlier call "
            f"({saved}): raw/*.json changed, e.g. rftrace-raw does not match stage 1 at this "
            "commit; remove the cache and use matching metadata"
        )


def keep_windows(
    cache: Path,
    waiting: Sequence[ScenePlan],
    present: set[str],
    raw: Path,
    metas: dict[str, RawMeta],
) -> None:
    """Cache what the waiting scenes read of the records whose IQ is in `raw/` now.

    Per record a full-length `.npy` is written only in the sample ranges of `windows`: the rest
    is never written, so the file is sparse where the file system allows it (Linux), and
    `render_scene` reads exactly the same samples from it as from `raw/<id>.npy`. Cache files of
    records no waiting scene reads are deleted.
    """
    needed = {r for p in waiting for r in used_records(p)}
    for path in cache.glob("*.npy"):
        if path.stem not in needed:
            path.unlink()
    todo = sorted(needed & present)
    if not todo:
        return
    sources = {r: read_raw_iq(raw / f"{r}.npy", mmap=True) for r in todo}
    lengths = {r: len(iq) for r, iq in sources.items()}
    spans: dict[str, list[tuple[int, int]]] = {r: [] for r in todo}
    for plan in waiting:
        for rid, start, stop in windows(plan, metas, lengths):
            spans[rid].append((start, stop))
    for rid in todo:
        tmp = cache / f"{rid}.npy.tmp"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.complex64, shape=(lengths[rid],))
        for start, stop in spans[rid]:
            out[start:stop] = sources[rid][start:stop]
        out.flush()
        del out
        os.replace(tmp, cache / f"{rid}.npy")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _render(
    plan: ScenePlan, files: dict, metas: dict[str, RawMeta], powers: dict[str, float]
) -> tuple[RawMeta, np.ndarray]:
    """`render_scene` on memory-mapped IQ files; the maps close when this returns (Windows
    cannot delete a mapped cache file)."""
    iqs = {r: read_raw_iq(f, mmap=True) for r, f in files.items()}
    sources = [(metas[r], iqs[r]) for r in plan.sources]
    template = (metas[plan.template], iqs[plan.template]) if plan.template else None
    return render_scene(plan, sources, template, powers)


def _write_scene(out: Path, meta: RawMeta, iq: np.ndarray) -> None:
    meta_path = out / f"{meta.record_id}.json"
    meta_path.unlink(missing_ok=True)
    write_raw_iq(out / f"{meta.record_id}.npy", iq)
    # written last and atomically: a .json marks a finished scene
    tmp = meta_path.with_suffix(".json.tmp")
    write_raw_meta(tmp, meta)
    os.replace(tmp, meta_path)


def run(cfg: RunConfig, data_dir: Path) -> Counter:
    """Write the run's scenes under `data_dir`; return counts for the log and metrics."""
    raw = data_dir / "raw"
    meta_paths = sorted(raw.glob("*.json"))
    if not meta_paths:
        raise SceneError(f"no recordings in {raw}")
    metas = {m.record_id: m for m in map(read_raw_meta, meta_paths)}
    plans = plan_run(cfg, list(metas.values()))
    cache = data_dir / CACHE_FOLDER
    check_plan(cache, plans)

    out = data_dir / OUT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    todo = []
    for plan in plans:
        meta_path = out / f"{plan.record_id}.json"
        if meta_path.exists() and (out / f"{plan.record_id}.npy").exists():
            if not _same_scene(meta_path, plan):
                raise SceneError(
                    f"{meta_path} exists with other sources or mixing parameters; "
                    "write this config into a fresh folder"
                )
            counts["skipped"] += 1
            counts[f"scenes_{plan.split}"] += 1
            counts[f"sources_{len(plan.sources)}"] += 1
        else:
            todo.append(plan)

    needed = {r for p in todo for r in used_records(p)}
    present = {r for r in needed if (raw / f"{r}.npy").exists()}
    # mean_power per record, over the whole recording: computed once, while its raw IQ is here
    powers: dict[str, float] = _load_json(cache / POWERS_FILE)
    for r in sorted(present - set(powers)):
        powers[r] = mean_power(read_raw_iq(raw / f"{r}.npy", mmap=True))

    def iq_file(r: str) -> Path | None:
        if r in present:
            return raw / f"{r}.npy"
        cached = cache / f"{r}.npy"
        return cached if cached.exists() and r in powers else None

    waiting = []
    for plan in todo:
        files = {r: iq_file(r) for r in used_records(plan)}
        if any(f is None for f in files.values()):
            waiting.append(plan)
            continue
        _write_scene(out, *_render(plan, files, metas, powers))
        counts["written"] += 1
        counts[f"scenes_{plan.split}"] += 1
        counts[f"sources_{len(plan.sources)}"] += 1

    if not waiting:
        shutil.rmtree(cache, ignore_errors=True)
        return counts
    if iq_pending() == 0:
        missing = sorted({r for p in waiting for r in used_records(p) if iq_file(r) is None})
        raise SceneError(
            f"{len(waiting)} scenes still wait for the raw IQ of {missing}; no more IQ comes"
        )
    cache.mkdir(parents=True, exist_ok=True)
    keep_windows(cache, waiting, present, raw, metas)
    (cache / POWERS_FILE).write_text(json.dumps(powers, indent=1), encoding="utf-8")
    (cache / PLAN_FILE).write_text(json.dumps(_plan_json(plans)), encoding="utf-8")
    counts["waiting"] = len(waiting)
    return counts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, type=Path, help="run config with stage: scenes")
    p.add_argument("--data-dir", required=True, type=Path, help="folder that holds raw/")
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if cfg.stage != "scenes":
        print(f"{args.config}: stage {cfg.stage}, expected scenes", file=sys.stderr)
        return 2
    try:
        counts = run(cfg, args.data_dir)
    except SceneError as exc:
        print(f"scenes: {exc}", file=sys.stderr)
        return 1
    print(f"scenes: {dict(sorted(counts.items()))} in {args.data_dir / OUT_FOLDER}")
    # the scenes written so far: on Kaggle the last call (every scene written) counts
    metrics = {f"scenes_{s}": counts[f"scenes_{s}"] for s in SPLITS}
    metrics |= {f"sources_{n}": counts[f"sources_{n}"] for n in range(4)}
    write_metrics(metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
