"""Scene generator core: mix 1-3 raw recordings of one split into one synthetic recording.

Pure: takes `RawMeta` + IQ arrays and returns `RawMeta` + IQ; never touches disk (the CLI in
`rftrace.scenes.__main__` does). Two steps, so that tests can fix the parameters exactly:

1. `plan_scenes` / `draw_mix` pick the sources and the mixing parameters from a seeded RNG,
   using metadata only;
2. `render_scene` builds the IQ and the labels from a plan.

What one source goes through (docs/contracts.md "Scene generator"):

- **time shift** `t`: source sample `i` lands at scene sample `i + round(t * fs)`; the scene
  is `duration_s` long, so a negative `t` picks a later window of the source and a positive one
  starts it late. `t` is drawn no lower than `-(source duration - duration_s)`, so the source
  always reaches the end of the scene. What falls outside the scene is cut; boxes are shifted by
  `t` and clipped (dropped when they fall outside). `t` is rounded to whole samples when drawn.
- **frequency shift** `df`: complex mixing with `exp(2j*pi*df*n/fs)`, boxes move by `df`. `df`
  is drawn so that every box of the source stays `edge_margin_hz` inside the recorded band; a
  source whose boxes already reach into the margin is never shifted further towards that edge.
- **power ratio** `r` dB: source 0 is the reference (`r = 0`); source `k` is scaled so that its
  mean power is `r_k` dB below source 0's.
- **noise**: complex white Gaussian noise added to the sum, at `snr_db` below the reference.

Assumption (D12): power is the mean |x|^2 over a whole source recording, its own noise floor
included, and a scene's `snr_db` is the added noise relative to that power of source 0. It is
a nominal level: the sources' own noise adds to it, and since the sources' own SNRs differ, the
reference need not hold the strongest *drone signal*. An empty scene takes the reference power,
sample rate, band and length of a *template* recording of its split, so its noise floor matches
the non-empty scenes.

Known artefacts of v0 (mixing whole recordings): complex mixing is circular, so a frequency
shift also moves the receiver's band-edge roll-off and any unboxed energy near one edge into the
band; a positive time shift leaves the part of the scene before the source without the source's
own noise floor. Both can show as edges in the spectrogram that are not signals.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from rftrace.contracts import Box, Labels, RawMeta
from rftrace.runtime import SPLITS

MAX_SOURCES = 3  # docs/contracts.md: 1-3 drones per scene
CHUNK = 1 << 20  # samples per step; keeps float64 temporaries small on 1 s @ 100 MS/s sources


class SceneError(ValueError):
    """Sources that cannot be mixed, or settings that leave no valid parameters."""


@dataclass(frozen=True)
class SourceMix:
    time_shift_s: float  # whole samples: round(time_shift_s * sample_rate) is exact
    freq_shift_hz: float
    power_ratio_db: float  # >= 0, below source 0; 0 for source 0


@dataclass(frozen=True)
class Mix:
    snr_db: float
    sources: tuple[SourceMix, ...] = ()  # one per source, in scene order; empty for an empty scene

    def as_labels(self) -> dict[str, float]:
        """The drawn values as `labels.mix` keys: `snr_db`, then `<name>_<k>` per source k."""
        out = {"snr_db": self.snr_db}
        for k, sm in enumerate(self.sources):
            out |= {
                f"time_shift_s_{k}": sm.time_shift_s,
                f"freq_shift_hz_{k}": sm.freq_shift_hz,
                f"power_ratio_db_{k}": sm.power_ratio_db,
            }
        return out


@dataclass(frozen=True)
class ScenePlan:
    """One scene before rendering: everything that is drawn, nothing that needs the IQ."""

    record_id: str
    split: str
    duration_s: float  # scene length; whole samples at the sources' sample rate
    sources: tuple[str, ...]  # record_ids, in scene order (index = gt_track_id)
    template: str | None  # empty scene: the record whose band, length and power it copies
    mix: Mix
    noise_seed: tuple[int, ...]  # seeds the noise RNG of this scene alone


# --- Checks ------------------------------------------------------------------------------------


def check_sources(metas: Sequence[RawMeta]) -> None:
    """Raise SceneError unless `metas` can be mixed into one scene (1-3, one split, one band)."""
    if not 1 <= len(metas) <= MAX_SOURCES:
        raise SceneError(f"a scene mixes 1-{MAX_SOURCES} recordings, got {len(metas)}")
    for m in metas:
        check_usable(m)
    ref = metas[0]
    for m in metas[1:]:
        if m.split != ref.split:
            raise SceneError(f"{m.record_id} is {m.split}, {ref.record_id} is {ref.split}")
        if (m.sample_rate, m.center_freq, m.receiver) != (
            ref.sample_rate,
            ref.center_freq,
            ref.receiver,
        ):
            raise SceneError(
                f"{m.record_id} and {ref.record_id} differ in sample_rate, center_freq or "
                "receiver; the generator does not resample"
            )
    ids = [m.record_id for m in metas]
    sessions = [m.session_id for m in metas]
    if len(set(ids)) != len(ids) or len(set(sessions)) != len(sessions):
        raise SceneError(f"one session twice in a scene: {ids}")


def check_usable(meta: RawMeta) -> None:
    """A source is a real single-drone recording with boxes."""
    if meta.source == "synthetic" or meta.labels.sources:
        raise SceneError(f"{meta.record_id} is a scene itself; mix real recordings only")
    if meta.labels.model is None:
        raise SceneError(f"{meta.record_id} has no drone model")
    if not meta.labels.boxes:
        raise SceneError(f"{meta.record_id} has no boxes; its signal would go unlabelled")


def is_usable(meta: RawMeta) -> bool:
    try:
        check_usable(meta)
    except SceneError:
        return False
    return True


# --- Drawing -----------------------------------------------------------------------------------


def freq_shift_range(
    meta: RawMeta, wanted: tuple[float, float], edge_margin_hz: float
) -> tuple[float, float]:
    """Shifts in `wanted` that keep every box of `meta` `edge_margin_hz` inside the band.

    Boxes already inside the margin (threshold boxes are quantised to whole bins) only forbid
    shifts further towards that edge, so 0 is always allowed.
    """
    lo = meta.center_freq - meta.sample_rate / 2 + edge_margin_hz
    hi = meta.center_freq + meta.sample_rate / 2 - edge_margin_hz
    f_low = min(b.f_low for b in meta.labels.boxes)
    f_high = max(b.f_high for b in meta.labels.boxes)
    low = max(wanted[0], min(lo - f_low, 0.0))
    high = min(wanted[1], max(hi - f_high, 0.0))
    if low > high:
        raise SceneError(
            f"{meta.record_id}: no frequency shift in {list(wanted)} Hz keeps its boxes "
            f"[{f_low}, {f_high}] Hz {edge_margin_hz} Hz inside the band"
        )
    return low, high


def draw_mix(
    metas: Sequence[RawMeta],
    rng: np.random.Generator,
    *,
    duration_s: float,
    time_shift_s: tuple[float, float],
    freq_shift_hz: tuple[float, float],
    edge_margin_hz: float,
    power_ratio_db: tuple[float, float],
    snr_db: Sequence[float],
) -> Mix:
    """Mixing parameters for `metas` (empty: an empty scene, noise level only)."""
    if metas:
        check_sources(metas)
    snr = float(snr_db[rng.integers(len(snr_db))])
    sources = []
    for k, meta in enumerate(metas):
        # never earlier than the window that ends with the source: it must reach the scene's end
        earliest = max(time_shift_s[0], duration_s - meta.duration)
        if earliest > time_shift_s[1]:
            raise SceneError(
                f"{meta.record_id}: no time shift in {list(time_shift_s)} s keeps its "
                f"{meta.duration} s inside a {duration_s} s scene"
            )
        shift = round(rng.uniform(earliest, time_shift_s[1]) * meta.sample_rate) / meta.sample_rate
        df = rng.uniform(*freq_shift_range(meta, freq_shift_hz, edge_margin_hz))
        ratio = 0.0 if k == 0 else rng.uniform(*power_ratio_db)
        sources.append(SourceMix(float(shift), float(df), float(ratio)))
    return Mix(snr_db=snr, sources=tuple(sources))


def plan_scenes(
    metas: Sequence[RawMeta],
    *,
    seed: int,
    duration_s: float,
    n_scenes: Mapping[str, int],
    n_sources: Mapping[int, float],
    empty_share: float,
    time_shift_s: tuple[float, float],
    freq_shift_hz: tuple[float, float],
    edge_margin_hz: float,
    power_ratio_db: tuple[float, float],
    snr_db: Sequence[float],
) -> list[ScenePlan]:
    """Plan `n_scenes[split]` scenes per split from the usable recordings among `metas`.

    Each scene has its own RNG, seeded by (seed, split, index): a scene does not change when
    another one does, which keeps reruns idempotent. The seed is part of the scene id
    (`scene-s<seed>-<split>-<index>`), so runs with different seeds can share one folder.
    A scene is empty with probability `empty_share`; otherwise its number of sources is drawn
    from `n_sources` and capped by the number of sessions in the band of its first source (all
    sources share sample rate and band). Sources come from different sessions of the scene's
    split only.
    """
    if seed < 0:
        raise SceneError(f"seed must be >= 0, got {seed}")
    pools = {
        s: sorted((m for m in metas if m.split == s and is_usable(m)), key=_rid) for s in SPLITS
    }
    short = [m.record_id for pool in pools.values() for m in pool if m.duration < duration_s]
    if short:
        raise SceneError(f"recordings shorter than duration_s {duration_s} s: {short}")
    counts = list(n_sources)
    mix_args = dict(
        duration_s=duration_s,
        time_shift_s=time_shift_s,
        freq_shift_hz=freq_shift_hz,
        edge_margin_hz=edge_margin_hz,
        power_ratio_db=power_ratio_db,
        snr_db=snr_db,
    )
    probs = np.array([n_sources[c] for c in counts], dtype=float)
    plans = []
    for split_idx, split in enumerate(SPLITS):
        n = n_scenes.get(split, 0)
        pool = pools[split]
        if n and not pool:
            raise SceneError(f"{n} {split} scenes wanted, but no usable {split} recording")
        for i in range(n):
            rng = np.random.default_rng([seed, split_idx, i, 0])
            record_id = f"scene-s{seed}-{split}-{i:06d}"
            first = pool[rng.integers(len(pool))]
            if rng.random() < empty_share:
                chosen: list[RawMeta] = []
                template: str | None = first.record_id
            else:
                want = int(counts[rng.choice(len(counts), p=probs)])
                chosen = [first]
                band = [m for m in pool if _band(m) == _band(first)]
                for idx in rng.permutation(len(band)):
                    if len(chosen) == want:
                        break
                    cand = band[idx]
                    if cand.session_id not in {c.session_id for c in chosen}:
                        chosen.append(cand)
                template = None
            mix = draw_mix(chosen, rng, **mix_args)
            plans.append(
                ScenePlan(
                    record_id=record_id,
                    split=split,
                    duration_s=round(duration_s * first.sample_rate) / first.sample_rate,
                    sources=tuple(m.record_id for m in chosen),
                    template=template,
                    mix=mix,
                    noise_seed=(seed, split_idx, i, 1),
                )
            )
    return plans


def _rid(meta: RawMeta) -> str:
    return meta.record_id


def _band(meta: RawMeta) -> tuple[float, float, str]:
    return meta.sample_rate, meta.center_freq, meta.receiver


# --- Rendering ---------------------------------------------------------------------------------


def mean_power(iq: np.ndarray) -> float:
    """Mean |x|^2, summed in float64 chunk by chunk (sources may be memory-mapped)."""
    if len(iq) == 0:
        raise SceneError("empty IQ")
    total = 0.0
    for start in range(0, len(iq), CHUNK):
        seg = np.asarray(iq[start : start + CHUNK])
        total += float(np.sum(seg.real.astype(np.float64) ** 2 + seg.imag.astype(np.float64) ** 2))
    return total / len(iq)


def _check_iq(iq: np.ndarray, record_id: str) -> None:
    if iq.dtype != np.complex64 or iq.ndim != 1:
        raise SceneError(f"{record_id}: IQ must be complex64 (N,), got {iq.dtype} {iq.shape}")


def _shift_boxes(meta: RawMeta, k: int, sm: SourceMix, duration: float) -> list[Box]:
    boxes = []
    for b in meta.labels.boxes:
        t0, t1 = b.t_start + sm.time_shift_s, b.t_end + sm.time_shift_s
        if t1 <= 0 or t0 >= duration:
            continue
        boxes.append(
            Box(
                t_start=max(0.0, t0),
                t_end=min(duration, t1),
                f_low=b.f_low + sm.freq_shift_hz,
                f_high=b.f_high + sm.freq_shift_hz,
                model=b.model,
                source_record=meta.record_id,
                gt_track_id=k,
            )
        )
    return boxes


def render_scene(
    plan: ScenePlan,
    sources: Sequence[tuple[RawMeta, np.ndarray]],
    template: tuple[RawMeta, np.ndarray] | None = None,
    powers: Mapping[str, float] | None = None,
) -> tuple[RawMeta, np.ndarray]:
    """Build one scene's `RawMeta` and complex64 IQ from its plan.

    `sources` are the plan's recordings in plan order; an empty scene passes none and its
    `template` instead. Every one must be at least `plan.duration_s` long. `powers` may hold
    `mean_power` per record_id, computed once for all scenes that use the record.
    """
    known = powers or {}

    def power(meta: RawMeta, iq: np.ndarray) -> float:
        return known[meta.record_id] if meta.record_id in known else mean_power(iq)

    metas = [m for m, _ in sources]
    if [m.record_id for m in metas] != list(plan.sources):
        raise SceneError(f"{plan.record_id}: sources {[m.record_id for m in metas]} != plan")
    if len(plan.mix.sources) != len(metas):
        raise SceneError(f"{plan.record_id}: {len(plan.mix.sources)} mix entries for {len(metas)}")
    for m, iq in sources:
        _check_iq(iq, m.record_id)
    if metas:
        check_sources(metas)
        ref, ref_iq = sources[0]
    else:
        if template is None or template[0].record_id != plan.template:
            raise SceneError(f"{plan.record_id}: an empty scene needs its template {plan.template}")
        ref, ref_iq = template
        _check_iq(ref_iq, ref.record_id)
    if ref.split != plan.split:
        raise SceneError(f"{plan.record_id} is {plan.split}, its sources are {ref.split}")

    fs = ref.sample_rate
    n = round(plan.duration_s * fs)
    shortest = min(len(iq) for _, iq in [*sources, (ref, ref_iq)])
    if not 0 < n <= shortest:
        raise SceneError(f"{plan.record_id}: {n} samples wanted, shortest source has {shortest}")
    ref_power = power(ref, ref_iq)
    noise_power = ref_power / 10 ** (plan.mix.snr_db / 10)
    gains = [
        np.sqrt(ref_power * 10 ** (-sm.power_ratio_db / 10) / power(m, iq))
        for (m, iq), sm in zip(sources, plan.mix.sources, strict=True)
    ]

    rng = np.random.default_rng(list(plan.noise_seed))
    sigma = np.float32(np.sqrt(noise_power / 2))
    out = np.empty(n, dtype=np.complex64)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        noise = rng.standard_normal((stop - start, 2), dtype=np.float32)
        chunk = noise.view(np.complex64)[:, 0] * sigma
        for (_, iq), sm, gain in zip(sources, plan.mix.sources, gains, strict=True):
            shift = round(sm.time_shift_s * fs)
            a, b = max(start, shift), min(stop, shift + len(iq))
            if a >= b:
                continue
            idx = np.arange(a - shift, b - shift, dtype=np.float64)
            turns = np.mod(sm.freq_shift_hz / fs * idx, 1.0)
            rot = np.exp(2j * np.pi * turns).astype(np.complex64)
            seg = np.asarray(iq[a - shift : b - shift])
            chunk[a - start : b - start] += np.complex64(gain) * seg * rot
        out[start:stop] = chunk

    duration = n / fs
    boxes = [
        box
        for k, (meta, sm) in enumerate(zip(metas, plan.mix.sources, strict=True))
        for box in _shift_boxes(meta, k, sm, duration)
    ]
    # docs/contracts.md: null when there are no boxes and when the boxes carry several models.
    models = {b.model for b in boxes}
    mix = plan.mix.as_labels() | {"ref_power": ref_power, "noise_power": noise_power}
    meta = RawMeta(
        record_id=plan.record_id,
        source="synthetic",
        receiver=ref.receiver,
        sample_rate=fs,
        center_freq=ref.center_freq,
        duration=duration,
        snr_db=plan.mix.snr_db,
        session_id=plan.record_id,
        split=plan.split,
        labels=Labels(
            model=models.pop() if len(models) == 1 else None,
            boxes=boxes,
            sources=list(plan.sources),
            mix=mix,
        ),
    )
    return meta, out
