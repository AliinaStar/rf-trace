"""Scene generator CLI: `python -m rftrace.scenes --config <file> --data-dir <dir>`.

Reads the recordings in `<dir>/raw/` and writes scenes as a new raw-format folder,
`<dir>/scenes/raw/<record_id>.{npy,json}` (docs/contracts.md seam 1 -> 2), so that the stages
read it with `--data-dir <dir>/scenes`.

- Deterministic: every scene comes from the run's seed alone (`rftrace.scenes.core`).
- Idempotent per scene id: a scene whose `.json` and `.npy` exist is skipped. The `.json` is
  written last and atomically (temp file, then rename), so it marks a finished scene. An
  existing scene with other sources or mixing parameters is an error, not something to
  overwrite: the folder belongs to another config.
- `smoke: true`: sources are only `smoke_records(...)` of `raw/`, at most `SMOKE_RECORDS` scenes
  per split, and splits without a usable smoke record are skipped.
"""

import argparse
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from rftrace.config import ConfigError, RunConfig, ScenesSettings, load_config
from rftrace.contracts import read_raw_iq, read_raw_meta, write_raw_iq, write_raw_meta
from rftrace.runtime import SMOKE_RECORDS, smoke_records, write_metrics
from rftrace.scenes.core import (
    SPLITS,
    SceneError,
    ScenePlan,
    is_usable,
    mean_power,
    plan_scenes,
    render_scene,
)

OUT_FOLDER = Path("scenes") / "raw"


def plan_run(cfg: RunConfig, metas: Sequence) -> list[ScenePlan]:
    """Plans of this run's scenes from the metadata of `raw/`; smoke rules applied."""
    s: ScenesSettings = cfg.scenes  # type: ignore[assignment]  # RunConfig checks it is there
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


def run(cfg: RunConfig, data_dir: Path) -> Counter:
    """Write the run's scenes under `data_dir`; return counts for the log and metrics."""
    raw = data_dir / "raw"
    meta_paths = sorted(raw.glob("*.json"))
    if not meta_paths:
        raise SceneError(f"no recordings in {raw}")
    metas = {m.record_id: m for m in map(read_raw_meta, meta_paths)}
    plans = plan_run(cfg, list(metas.values()))

    out = data_dir / OUT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    powers: dict[str, float] = {}  # mean_power per record: a source recurs in many scenes
    for plan in plans:
        meta_path = out / f"{plan.record_id}.json"
        iq_path = out / f"{plan.record_id}.npy"
        if meta_path.exists() and iq_path.exists():
            if not _same_scene(meta_path, plan):
                raise SceneError(
                    f"{meta_path} exists with other sources or mixing parameters; "
                    "write this config into a fresh folder"
                )
            counts["skipped"] += 1
        else:
            used = [*plan.sources, *([plan.template] if plan.template else [])]
            iqs = {r: read_raw_iq(raw / f"{r}.npy", mmap=True) for r in used}
            for r in used:
                if r not in powers:
                    powers[r] = mean_power(iqs[r])
            sources = [(metas[r], iqs[r]) for r in plan.sources]
            template = (metas[plan.template], iqs[plan.template]) if plan.template else None
            meta, iq = render_scene(plan, sources, template, powers)
            meta_path.unlink(missing_ok=True)
            write_raw_iq(iq_path, iq)
            # written last and atomically: a .json marks a finished scene
            tmp = meta_path.with_suffix(".json.tmp")
            write_raw_meta(tmp, meta)
            os.replace(tmp, meta_path)
            counts["written"] += 1
        counts[f"scenes_{plan.split}"] += 1
        counts[f"sources_{len(plan.sources)}"] += 1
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
    metrics = {f"scenes_{s}": counts[f"scenes_{s}"] for s in SPLITS}
    metrics |= {f"sources_{n}": counts[f"sources_{n}"] for n in range(4)}
    write_metrics(metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
