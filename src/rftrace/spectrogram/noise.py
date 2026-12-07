"""Noisy copies of a recording at known SNR levels (P2-4), for data without such levels.

Pure: `RawMeta` + IQ in, `RawMeta` + IQ out, no disk. A copy is a one-source scene of the scene
generator without time, frequency or power shifts (`rftrace.scenes.core.render_scene`), so it
gets the same noise and the same labels: `source: synthetic`, `labels.sources` = the record,
`labels.mix` with `snr_db`, `ref_power` and `noise_power`, and `snr_db` = the level. The level
is white noise relative to the record's mean power, its own noise floor included: a nominal
level, the same decision as for scenes (D12, decided). It is not on the scale of RFUAV's own
`ReferenceSNRLevel`, so copies and original records are scored in separate folders.
"""

from __future__ import annotations

import zlib

import numpy as np

from rftrace.contracts import RawMeta
from rftrace.scenes.core import Mix, ScenePlan, SourceMix, render_scene


def copy_id(record_id: str, snr_db: float) -> str:
    """`rec-a`, -10.0 -> `rec-a-snr-10`; 2.5 -> `rec-a-snr2.5`."""
    return f"{record_id}-snr{float(snr_db):g}"


def is_copy(meta: RawMeta) -> bool:
    """A noisy copy (or a scene): never copied again."""
    return meta.source == "synthetic" or bool(meta.labels.sources)


def noisy_copy(
    meta: RawMeta, iq: np.ndarray, snr_db: float, seed: int, power: float | None = None
) -> tuple[RawMeta, np.ndarray]:
    """`meta`'s recording with white noise `snr_db` below its mean power (`power`, if known).

    The noise is seeded by `seed` and the copy's id alone, so a copy is the same whatever other
    records or levels a run has.
    """
    rid = copy_id(meta.record_id, snr_db)
    plan = ScenePlan(
        record_id=rid,
        split=meta.split,
        duration_s=round(meta.duration * meta.sample_rate) / meta.sample_rate,
        sources=(meta.record_id,),
        template=None,
        mix=Mix(snr_db=float(snr_db), sources=(SourceMix(0.0, 0.0, 0.0),)),
        noise_seed=(seed, zlib.crc32(rid.encode("utf-8"))),
    )
    powers = {meta.record_id: power} if power is not None else None
    return render_scene(plan, [(meta, iq)], None, powers)
