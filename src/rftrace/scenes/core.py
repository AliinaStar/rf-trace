"""Scene generator core: mix 1-3 raw recordings of one split into one synthetic recording.

Pure: takes `RawMeta` + IQ arrays and returns `RawMeta` + IQ; never touches disk (the CLI in
`rftrace.scenes.__main__` does). Two steps, so that tests can fix the parameters exactly:

1. `plan_scenes` / `draw_mix` pick the sources and the mixing parameters from a seeded RNG,
   using metadata only;
2. `render_scene` builds the IQ and the labels from a plan.

What one source goes through (docs/contracts.md "Scene generator"):

- **centre frequency**: the scene is centred where source 0 was recorded. A source recorded at
  another centre is put on that axis by Δfc = `source.center_freq - scene.center_freq`, added to
  its frequency shift below, so its boxes keep their true absolute frequencies. Sources share
  `sample_rate` and `receiver`, and their bands must overlap (`|Δfc| < sample_rate`): 2.4 and
  5.8 GHz recordings never mix.
- **time shift** `t`: source sample `i` lands at scene sample `i + round(t * fs)`; the scene
  is `duration_s` long, so a negative `t` picks a later window of the source and a positive one
  starts it late. `t` is drawn no lower than `-(source duration - duration_s)`, so the source
  always reaches the end of the scene. What falls outside the scene is cut; boxes are shifted by
  `t` and clipped (dropped when they fall outside). `t` is rounded to whole samples when drawn.
- **frequency shift** `df`: complex mixing with `exp(2j*pi*(Δfc + df)*n/fs)`, boxes move by
  `df` (in absolute Hz; by `Δfc + df` relative to the scene centre). `df` is drawn so that every
  box of the source stays `edge_margin_hz` inside the *scene* band; a box that already reaches
  into the margin of its own recorded band is never shifted further towards that edge. A source
  with no such `df` in the configured range is not paired with that scene's source 0.
- **wrapped strip**: complex mixing is circular, so a total shift `s = Δfc + df` moves the
  source's band `|s|` out of the scene band at one edge and wraps that part in at the other. That
  strip (`[-fs/2, -fs/2 + s)` for `s > 0`, `[fs/2 + s, fs/2)` for `s < 0`, relative to the
  scene centre) is zeroed for that source by an FFT mask per chunk. Option 3 of #50, to be
  approved by both people: drawing keeps every box `edge_margin_hz` inside the covered part, and
  the strip carries nothing of the source, so it holds no foreign signal and no unboxed energy at
  a false frequency. Not filled with synthetic noise at the source's floor: that needs a model of
  each source's noise spectrum, and the scene's added white noise already covers the whole band.
  Boxes are clipped in frequency to the covered part of the scene band and dropped when nothing
  is left, the same rule as in time; drawn shifts never need it except for boxes already inside
  the margin. The mask works chunk by chunk, so its brick-wall edge effects leak a little of the
  source back into the strip near each chunk boundary: -34 dB of the source's power at
  4096-sample chunks (tests), -52 dB at `CHUNK` = 2^20 on white noise, below the added noise.
- **power ratio** `r` dB: source 0 is the reference (`r = 0`); source `k` is scaled so that its
  mean power is `r_k` dB below source 0's.
- **noise**: complex white Gaussian noise added to the sum, at `snr_db` below the reference.

Decision (D12, #14): power is the mean |x|^2 over a whole source recording, its own noise floor
included, and a scene's `snr_db` is the added noise relative to that power of source 0. It is
a nominal level: the sources' own noise adds to it, and since the sources' own SNRs differ, the
reference need not hold the strongest *drone signal*. An empty scene takes the reference power,
sample rate, band and length of a *template* recording of its split, so its noise floor matches
the non-empty scenes. Power ratios use a source's power before its wrapped strip is zeroed
(D12, decided).

Known artefacts (mixing whole recordings): a frequency shift moves the receiver's band-edge
roll-off of the source with it, into the scene band; the wrapped strip, zeroed since #50 (v0
wrapped the source's far edge into it), has no noise floor of that source, so it shows a step in
the floor at its edge; a positive time shift likewise leaves the part of the scene before the
source without the source's own noise floor. All can show as edges in the spectrogram that are
not signals; the added noise covers both steps when it is above the sources' own floor.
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
    """Raise SceneError unless `metas` can be mixed into one scene.

    1-3 sources of one split, one `sample_rate` and one `receiver`, each band overlapping the
    band of source 0 (the scene's centre). Whether every box fits the scene band is checked when
    the frequency shifts are drawn (`freq_shift_range`).
    """
    if not 1 <= len(metas) <= MAX_SOURCES:
        raise SceneError(f"a scene mixes 1-{MAX_SOURCES} recordings, got {len(metas)}")
    for m in metas:
        check_usable(m)
    ref = metas[0]
    for m in metas[1:]:
        if m.split != ref.split:
            raise SceneError(f"{m.record_id} is {m.split}, {ref.record_id} is {ref.split}")
        if m.sample_rate != ref.sample_rate:
            raise SceneError(
                f"{m.record_id} and {ref.record_id} differ in sample_rate; the generator does "
                "not resample"
            )
        if m.receiver != ref.receiver:
            raise SceneError(f"{m.record_id} and {ref.record_id} differ in receiver")
        if abs(m.center_freq - ref.center_freq) >= ref.sample_rate:
            raise SceneError(
                f"{m.record_id} ({m.center_freq} Hz) and {ref.record_id} ({ref.center_freq} Hz) "
                "record bands that do not overlap"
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
    meta: RawMeta,
    wanted: tuple[float, float],
    edge_margin_hz: float,
    center_freq: float | None = None,
) -> tuple[float, float]:
    """Shifts in `wanted` that keep every box of `meta` `edge_margin_hz` inside the scene band.

    The scene band has `meta`'s sample rate around `center_freq` (default: `meta`'s own centre).
    Boxes already inside the margin of `meta`'s own band (threshold boxes are quantised to whole
    bins) count as reaching only to that margin: at its own centre they forbid only shifts further
    towards that edge, so 0 is always allowed there. A box outside the scene band is never exempt.
    """
    own_lo = meta.center_freq - meta.sample_rate / 2 + edge_margin_hz
    own_hi = meta.center_freq + meta.sample_rate / 2 - edge_margin_hz
    centre = meta.center_freq if center_freq is None else center_freq
    lo = centre - meta.sample_rate / 2 + edge_margin_hz
    hi = centre + meta.sample_rate / 2 - edge_margin_hz
    f_low = max(min(b.f_low for b in meta.labels.boxes), own_lo)
    f_high = min(max(b.f_high for b in meta.labels.boxes), own_hi)
    low = max(wanted[0], lo - f_low)
    high = min(wanted[1], hi - f_high)
    if low > high:
        raise SceneError(
            f"{meta.record_id}: no frequency shift in {list(wanted)} Hz keeps its boxes "
            f"[{f_low}, {f_high}] Hz {edge_margin_hz} Hz inside the band around {centre} Hz"
        )
    return low, high


def can_join(
    meta: RawMeta, ref: RawMeta, *, freq_shift_hz: tuple[float, float], edge_margin_hz: float
) -> bool:
    """Whether `meta` can be mixed into a scene whose source 0 is `ref` (same split assumed)."""
    try:
        check_sources([ref, meta])
        freq_shift_range(meta, freq_shift_hz, edge_margin_hz, ref.center_freq)
    except SceneError:
        return False
    return True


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
        df = rng.uniform(
            *freq_shift_range(meta, freq_shift_hz, edge_margin_hz, metas[0].center_freq)
        )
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
    from `n_sources` and capped by the number of sessions that `can_join` its first source (same
    sample rate and receiver, an overlapping band, and a frequency shift in `freq_shift_hz` that
    keeps every box inside the band of the first source). Sources come from different sessions of
    the scene's split only.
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
                band = [
                    m
                    for m in pool
                    if m.session_id != first.session_id
                    and can_join(
                        m, first, freq_shift_hz=freq_shift_hz, edge_margin_hz=edge_margin_hz
                    )
                ]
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


def _zero_wrapped(x: np.ndarray, shift_hz: float, fs: float) -> np.ndarray:
    """`x` (already shifted by `shift_hz`) with the strip it wrapped into set to zero.

    A source band shifted by `shift_hz > 0` leaves the scene band at the top and wraps into
    `[-fs/2, -fs/2 + shift_hz)`; by `shift_hz < 0`, into `[fs/2 + shift_hz, fs/2)`.
    """
    if not -fs < shift_hz < fs:
        raise SceneError(f"a total frequency shift of {shift_hz} Hz leaves no band at {fs} S/s")
    freqs = np.fft.fftfreq(len(x), 1 / fs)
    strip = freqs < -fs / 2 + shift_hz if shift_hz > 0 else freqs >= fs / 2 + shift_hz
    spec = np.fft.fft(x)
    spec[strip] = 0
    return np.fft.ifft(spec).astype(np.complex64)


def _shift_boxes(
    meta: RawMeta, k: int, sm: SourceMix, duration: float, center_freq: float
) -> list[Box]:
    """Boxes of source `k` moved by its shifts, clipped to the scene in time and to the part of
    the scene band (around `center_freq`) that the shifted source covers; dropped when empty."""
    half = meta.sample_rate / 2
    f_min = max(center_freq - half, meta.center_freq - half + sm.freq_shift_hz)
    f_max = min(center_freq + half, meta.center_freq + half + sm.freq_shift_hz)
    boxes = []
    for b in meta.labels.boxes:
        t0, t1 = b.t_start + sm.time_shift_s, b.t_end + sm.time_shift_s
        f0, f1 = b.f_low + sm.freq_shift_hz, b.f_high + sm.freq_shift_hz
        if t1 <= 0 or t0 >= duration or f1 <= f_min or f0 >= f_max:
            continue
        boxes.append(
            Box(
                t_start=max(0.0, t0),
                t_end=min(duration, t1),
                f_low=max(f_min, f0),
                f_high=min(f_max, f1),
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

    dfcs = [m.center_freq - ref.center_freq for m in metas]  # Δfc: onto the scene's axis

    rng = np.random.default_rng(list(plan.noise_seed))
    sigma = np.float32(np.sqrt(noise_power / 2))
    out = np.empty(n, dtype=np.complex64)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        noise = rng.standard_normal((stop - start, 2), dtype=np.float32)
        chunk = noise.view(np.complex64)[:, 0] * sigma
        for (_, iq), sm, gain, dfc in zip(sources, plan.mix.sources, gains, dfcs, strict=True):
            shift = round(sm.time_shift_s * fs)
            a, b = max(start, shift), min(stop, shift + len(iq))
            if a >= b:
                continue
            total_hz = dfc + sm.freq_shift_hz
            idx = np.arange(a - shift, b - shift, dtype=np.float64)
            turns = np.mod(total_hz / fs * idx, 1.0)
            rot = np.exp(2j * np.pi * turns).astype(np.complex64)
            seg = np.complex64(gain) * np.asarray(iq[a - shift : b - shift]) * rot
            if total_hz:
                seg = _zero_wrapped(seg, total_hz, fs)
            chunk[a - start : b - start] += seg
        out[start:stop] = chunk

    duration = n / fs
    boxes = [
        box
        for k, (meta, sm) in enumerate(zip(metas, plan.mix.sources, strict=True))
        for box in _shift_boxes(meta, k, sm, duration, ref.center_freq)
    ]
    # docs/contracts.md: null when there are no boxes and when the boxes carry several models.
    models = {b.model for b in boxes}
    mix = plan.mix.as_labels() | {f"center_shift_hz_{k}": d for k, d in enumerate(dfcs)}
    mix |= {"ref_power": ref_power, "noise_power": noise_power}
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
