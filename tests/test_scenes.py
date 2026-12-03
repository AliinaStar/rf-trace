"""Scene generator core on synthetic tones and bursts built here (no real records needed)."""

import numpy as np
import pytest

from rftrace.contracts import Box, Labels, RawMeta
from rftrace.scenes import core
from rftrace.scenes.core import (
    Mix,
    SceneError,
    ScenePlan,
    SourceMix,
    can_join,
    check_sources,
    draw_mix,
    freq_shift_range,
    mean_power,
    plan_scenes,
    render_scene,
)

FS = 1e6  # Hz
CF = 2.44e9  # Hz
N = 20_000  # 20 ms


def tone(offset_hz: float, amp: float = 1.0, n: int = N, burst: slice | None = None) -> np.ndarray:
    """A complex tone at `CF + offset_hz`, optionally switched on only inside `burst`."""
    t = np.arange(n) / FS
    iq = amp * np.exp(2j * np.pi * offset_hz * t)
    if burst is not None:
        mask = np.zeros(n)
        mask[burst] = 1
        iq = iq * mask
    return iq.astype(np.complex64)


def source(
    rid: str,
    offset_hz: float,
    *,
    split: str = "train",
    session: str | None = None,
    model: str = "DJI Mini 3",
    t: tuple[float, float] = (0.0, N / FS),
    sample_rate: float = FS,
    center_freq: float = CF,
) -> RawMeta:
    """Meta of a tone at `offset_hz`, with one box of +-10 kHz around it."""
    f = center_freq + offset_hz
    box = Box(
        t_start=t[0],
        t_end=t[1],
        f_low=f - 10e3,
        f_high=f + 10e3,
        model=model,
        source_record=rid,
        gt_track_id=0,
    )
    return RawMeta(
        record_id=rid,
        source="rfuav",
        receiver="usrp",
        sample_rate=sample_rate,
        center_freq=center_freq,
        duration=N / FS,
        snr_db=None,
        session_id=session or rid,
        split=split,
        labels=Labels(model=model, boxes=[box]),
    )


MIX_RANGES = dict(
    time_shift_s=(-0.002, 0.002),
    freq_shift_hz=(-200e3, 200e3),
    edge_margin_hz=50e3,
    power_ratio_db=(0.0, 10.0),
    snr_db=[0.0, 10.0],
)


def plan(sources, mix, rid="scene-train-000000", split="train", template=None) -> ScenePlan:
    return ScenePlan(
        record_id=rid,
        split=split,
        duration_s=N / FS,
        sources=tuple(m.record_id for m in sources),
        template=template,
        mix=mix,
        noise_seed=(0, 0, 0, 1),
    )


def spectrum_db(iq: np.ndarray, offset_hz: float) -> float:
    """Power of the FFT bin at `CF + offset_hz`, dB."""
    spec = np.fft.fftshift(np.fft.fft(iq))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(iq), 1 / FS))
    return 10 * np.log10(np.abs(spec[np.argmin(np.abs(freqs - offset_hz))]) ** 2)


QUIET = 200.0  # dB: noise far below any signal


def test_freq_shift_moves_signal_and_boxes_together():
    meta = source("a", 100e3)
    sm = SourceMix(time_shift_s=0.0, freq_shift_hz=150e3, power_ratio_db=0.0)
    scene, iq = render_scene(plan([meta], Mix(QUIET, (sm,))), [(meta, tone(100e3))])

    (box,) = scene.labels.boxes
    assert box.f_low == pytest.approx(CF + 250e3 - 10e3)
    assert box.f_high == pytest.approx(CF + 250e3 + 10e3)
    # the peak of the spectrum sits at the centre of the shifted box
    freqs = np.fft.fftfreq(len(iq), 1 / FS)
    peak = CF + freqs[np.argmax(np.abs(np.fft.fft(iq)))]
    assert peak == pytest.approx((box.f_low + box.f_high) / 2, abs=FS / len(iq))


def test_time_shift_moves_burst_and_boxes_together():
    burst = slice(5_000, 6_000)
    meta = source("a", 0.0, t=(burst.start / FS, burst.stop / FS))
    sm = SourceMix(time_shift_s=0.003, freq_shift_hz=0.0, power_ratio_db=0.0)
    scene, iq = render_scene(plan([meta], Mix(QUIET, (sm,))), [(meta, tone(0.0, burst=burst))])

    (box,) = scene.labels.boxes
    assert box.t_start == pytest.approx(0.008)
    assert box.t_end == pytest.approx(0.009)
    on = np.flatnonzero(np.abs(iq) > 0.5)
    assert on[0] == 8_000 and on[-1] == 8_999


def test_time_shift_clips_and_drops_boxes_at_the_edges():
    meta = source("a", 0.0, t=(0.015, 0.019))
    late = SourceMix(time_shift_s=0.003, freq_shift_hz=0.0, power_ratio_db=0.0)
    scene, _ = render_scene(plan([meta], Mix(QUIET, (late,))), [(meta, tone(0.0))])
    (box,) = scene.labels.boxes
    assert (box.t_start, box.t_end) == pytest.approx((0.018, 0.020))

    gone = SourceMix(time_shift_s=0.006, freq_shift_hz=0.0, power_ratio_db=0.0)
    scene, _ = render_scene(plan([meta], Mix(QUIET, (gone,))), [(meta, tone(0.0))])
    assert scene.labels.boxes == []


def test_power_ratio_holds():
    a, b = source("a", -200e3), source("b", 200e3)
    mix = Mix(
        QUIET,
        (
            SourceMix(0.0, 0.0, 0.0),
            SourceMix(0.0, 0.0, 6.0),
        ),
    )
    # b starts 10x stronger than a; after mixing it must sit 6 dB below a
    _, iq = render_scene(plan([a, b], mix), [(a, tone(-200e3)), (b, tone(200e3, amp=10.0))])
    assert spectrum_db(iq, -200e3) - spectrum_db(iq, 200e3) == pytest.approx(6.0, abs=0.01)


def test_noise_level_follows_snr():
    meta = source("a", 0.0)
    _, iq = render_scene(plan([meta], Mix(10.0, (SourceMix(0.0, 0.0, 0.0),))), [(meta, tone(0.0))])
    noise = iq - tone(0.0)
    assert 10 * np.log10(mean_power(noise)) == pytest.approx(-10.0, abs=0.2)


def test_scene_meta_validates_and_labels_each_source():
    a, b = source("a", -200e3, model="DJI Mini 3"), source("b", 200e3, model="DJI Avata 2")
    mix = Mix(10.0, (SourceMix(0.001, 50e3, 0.0), SourceMix(-0.001, -50e3, 3.0)))
    scene, iq = render_scene(plan([a, b], mix), [(a, tone(-200e3)), (b, tone(200e3))])

    RawMeta.model_validate(scene.model_dump())
    assert iq.dtype == np.complex64 and iq.shape == (N,)
    assert scene.source == "synthetic"
    assert scene.session_id == scene.record_id
    assert scene.split == "train"
    assert scene.labels.model is None  # two models
    assert scene.labels.sources == ["a", "b"]
    assert [(x.source_record, x.gt_track_id, x.model) for x in scene.labels.boxes] == [
        ("a", 0, "DJI Mini 3"),
        ("b", 1, "DJI Avata 2"),
    ]
    assert scene.labels.mix["freq_shift_hz_1"] == -50e3
    assert scene.labels.mix["power_ratio_db_1"] == 3.0
    assert scene.snr_db == 10.0


def test_one_model_scene_keeps_the_model():
    a, b = source("a", -200e3), source("b", 200e3)
    mix = Mix(10.0, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0)))
    scene, _ = render_scene(plan([a, b], mix), [(a, tone(-200e3)), (b, tone(200e3))])
    assert scene.labels.model == "DJI Mini 3"


def test_empty_scene_is_noise_with_no_boxes():
    meta = source("a", 0.0)
    p = plan([], Mix(10.0), template="a")
    scene, iq = render_scene(p, [], template=(meta, tone(0.0)))
    assert scene.labels.boxes == [] and scene.labels.model is None
    assert scene.labels.sources == []
    assert 10 * np.log10(mean_power(iq)) == pytest.approx(-10.0, abs=0.2)


def test_mixing_two_splits_is_refused():
    a, b = source("a", 0.0), source("b", 0.0, split="test")
    mix = Mix(10.0, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0)))
    with pytest.raises(SceneError, match="test"):
        render_scene(plan([a, b], mix), [(a, tone(0.0)), (b, tone(0.0))])


@pytest.mark.parametrize(
    ("other", "match"),
    [
        (dict(sample_rate=2 * FS), "sample_rate"),
        (dict(center_freq=CF + FS), "do not overlap"),  # bands only touch
        (dict(center_freq=CF - 3 * FS), "do not overlap"),
        (dict(session="a"), "session"),
    ],
)
def test_sources_must_share_rate_and_overlap_and_differ_in_session(other, match):
    a, b = source("a", 0.0), source("b", 0.0, **other)
    with pytest.raises(SceneError, match=match):
        draw_mix([a, b], np.random.default_rng(0), duration_s=0.015, **MIX_RANGES)


def test_sources_must_share_receiver():
    a = source("a", 0.0)
    b = source("b", 0.0).model_copy(update={"receiver": "other"})  # one receiver in the contract
    with pytest.raises(SceneError, match="receiver"):
        check_sources([a, b])


def test_overlapping_centres_are_accepted():
    a, b = source("a", 0.0), source("b", 0.0, center_freq=CF + 300e3)
    check_sources([a, b])
    mix = draw_mix([a, b], np.random.default_rng(0), duration_s=0.015, **MIX_RANGES)
    assert len(mix.sources) == 2


def test_drawn_freq_shift_keeps_boxes_inside_the_band():
    meta = source("a", 400e3)  # box up to CF + 410 kHz; band edge CF + 500 kHz, margin 50 kHz
    low, high = freq_shift_range(meta, (-200e3, 200e3), 50e3)
    assert (low, high) == (-200e3, pytest.approx(40e3))
    with pytest.raises(SceneError):
        freq_shift_range(meta, (100e3, 200e3), 50e3)


def all_metas():
    return [
        source("tr-a1", -200e3, session="tr-a"),
        source("tr-a2", -200e3, session="tr-a"),
        source("tr-b1", 100e3, session="tr-b", model="DJI Avata 2"),
        source("tr-c1", 0.0, session="tr-c", model="FRSKY X14"),
        source("te-a1", 0.0, split="test", session="te-a"),
        source("te-b1", 0.0, split="test", session="te-b"),
    ]


PLAN_ARGS = dict(
    seed=7,
    duration_s=0.015,
    n_scenes={"train": 40, "val": 0, "test": 20},
    n_sources={1: 0.2, 2: 0.4, 3: 0.4},
    empty_share=0.2,
    **MIX_RANGES,
)


def test_plan_is_deterministic_and_keeps_splits_apart():
    metas = all_metas()
    plans = plan_scenes(metas, **PLAN_ARGS)
    assert plans == plan_scenes(metas, **PLAN_ARGS)
    assert plans != plan_scenes(metas, **(PLAN_ARGS | {"seed": 8}))
    by_id = {m.record_id: m for m in metas}
    assert {p.split for p in plans} == {"train", "test"}
    assert sum(p.split == "train" for p in plans) == 40
    for p in plans:
        assert p.record_id.startswith(f"scene-s7-{p.split}-")
        assert p.duration_s == 0.015
        chosen = [by_id[s] for s in p.sources]
        assert {m.split for m in chosen} <= {p.split}
        assert len({m.session_id for m in chosen}) == len(chosen)
        assert len(chosen) <= 2 if p.split == "test" else len(chosen) <= 3
        assert (p.template is None) == bool(p.sources)
        assert len(p.mix.sources) == len(p.sources)
        assert p.mix.snr_db in (0.0, 10.0)
    assert any(not p.sources for p in plans)
    assert any(len(p.sources) == 3 for p in plans)


def test_plan_of_one_scene_does_not_depend_on_the_count():
    few = plan_scenes(all_metas(), **(PLAN_ARGS | {"n_scenes": {"train": 3, "val": 0, "test": 0}}))
    many = plan_scenes(all_metas(), **PLAN_ARGS)
    assert few == many[:3]


def test_plan_refuses_a_split_without_records():
    with pytest.raises(SceneError, match="val"):
        plan_scenes(all_metas(), **(PLAN_ARGS | {"n_scenes": {"train": 1, "val": 1, "test": 0}}))


def test_rendering_is_deterministic():
    metas = {m.record_id: m for m in all_metas()}
    p = next(p for p in plan_scenes(list(metas.values()), **PLAN_ARGS) if len(p.sources) == 3)
    srcs = [(metas[s], tone(10e3 * k)) for k, s in enumerate(p.sources)]
    meta1, iq1 = render_scene(p, srcs)
    meta2, iq2 = render_scene(p, srcs)
    assert meta1 == meta2
    assert np.array_equal(iq1, iq2)


def test_plan_refuses_recordings_shorter_than_the_scene():
    with pytest.raises(SceneError, match="shorter"):
        plan_scenes(all_metas(), **(PLAN_ARGS | {"duration_s": 1.0}))


def test_scene_is_a_window_of_its_source():
    burst = slice(15_000, 16_000)
    meta = source("a", 0.0, t=(burst.start / FS, burst.stop / FS))
    p = plan([meta], Mix(QUIET, (SourceMix(-0.012, 0.0, 0.0),)))
    p = ScenePlan(**(p.__dict__ | {"duration_s": 0.005}))
    scene, iq = render_scene(p, [(meta, tone(0.0, burst=burst))])
    assert iq.shape == (5_000,) and scene.duration == pytest.approx(0.005)
    (box,) = scene.labels.boxes
    assert (box.t_start, box.t_end) == pytest.approx((0.003, 0.004))
    on = np.flatnonzero(np.abs(iq) > 0.5)
    assert on[0] == 3_000 and on[-1] == 3_999


def test_box_inside_the_margin_still_allows_no_shift():
    meta = source("a", 470e3)  # box up to CF + 480 kHz, already inside the 50 kHz margin
    low, high = freq_shift_range(meta, (-200e3, 200e3), 50e3)
    assert (low, high) == (-200e3, 0.0)


def test_time_shift_keeps_a_short_source_reaching_the_scene_end():
    meta = source("a", 0.0)  # 20 ms long
    ranges = MIX_RANGES | {"time_shift_s": (-0.5, 0.0)}
    for seed in range(20):
        mix = draw_mix([meta], np.random.default_rng(seed), duration_s=0.015, **ranges)
        assert mix.sources[0].time_shift_s >= -0.005 - 1e-9
    with pytest.raises(SceneError, match="no time shift"):
        draw_mix(
            [meta],
            np.random.default_rng(0),
            duration_s=0.015,
            time_shift_s=(-0.5, -0.1),
            **{k: v for k, v in MIX_RANGES.items() if k != "time_shift_s"},
        )


def test_source_without_boxes_in_the_window_leaves_no_model():
    meta = source("a", 0.0, t=(0.0, 0.002))  # its only burst is cut off by the shift
    p = plan([meta], Mix(QUIET, (SourceMix(-0.004, 0.0, 0.0),)))
    p = ScenePlan(**(p.__dict__ | {"duration_s": 0.015}))
    scene, _ = render_scene(p, [(meta, tone(0.0))])
    assert scene.labels.boxes == [] and scene.labels.model is None
    assert scene.labels.sources == ["a"]


def test_cached_powers_give_the_same_scene():
    a, b = source("a", -200e3), source("b", 200e3)
    srcs = [(a, tone(-200e3)), (b, tone(200e3, amp=3.0))]
    p = plan([a, b], Mix(10.0, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 4.0))))
    powers = {m.record_id: mean_power(iq) for m, iq in srcs}
    meta1, iq1 = render_scene(p, srcs)
    meta2, iq2 = render_scene(p, srcs, powers=powers)
    assert meta1 == meta2 and np.array_equal(iq1, iq2)


# --- Sources recorded at another centre frequency (#50) ----------------------------------------


def noise(n: int = N, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)


def band_power(iq: np.ndarray, lo_hz: float, hi_hz: float) -> float:
    """Mean |FFT|^2 over the bins in `[CF + lo_hz, CF + hi_hz)`."""
    spec = np.abs(np.fft.fft(iq)) ** 2
    freqs = np.fft.fftfreq(len(iq), 1 / FS)
    return float(np.mean(spec[(freqs >= lo_hz) & (freqs < hi_hz)]))


def test_centre_shift_puts_a_tone_at_its_absolute_frequency():
    a = source("a", -300e3)
    b = source("b", 100e3, center_freq=CF + 200e3)  # tone and box at CF + 300 kHz
    mix = Mix(QUIET, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0)))
    scene, iq = render_scene(plan([a, b], mix), [(a, tone(-300e3)), (b, tone(100e3))])

    assert scene.center_freq == CF
    box_a, box_b = scene.labels.boxes
    # absolute frequencies are kept: relative to the scene centre the box moved by Δfc
    assert (box_b.f_low, box_b.f_high) == pytest.approx((CF + 290e3, CF + 310e3))
    assert box_b.f_low - scene.center_freq == pytest.approx(100e3 + 200e3 - 10e3)
    assert (box_b.source_record, box_b.gt_track_id) == ("b", 1)
    assert (box_a.source_record, box_a.gt_track_id) == ("a", 0)
    assert scene.labels.mix["center_shift_hz_1"] == 200e3
    assert scene.labels.mix["center_shift_hz_0"] == 0.0
    assert spectrum_db(iq, 300e3) == pytest.approx(spectrum_db(iq, -300e3), abs=0.01)
    assert spectrum_db(iq, 100e3) < spectrum_db(iq, 300e3) - 100


def test_centre_shift_adds_to_the_drawn_shift():
    a = source("a", 0.0)
    b = source("b", 100e3, center_freq=CF - 200e3)  # tone at CF - 100 kHz
    mix = Mix(QUIET, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 50e3, 0.0)))
    scene, iq = render_scene(plan([a, b], mix), [(a, tone(0.0)), (b, tone(100e3))])
    box_b = scene.labels.boxes[1]
    assert (box_b.f_low + box_b.f_high) / 2 == pytest.approx(CF - 50e3)
    assert spectrum_db(iq, -50e3) == pytest.approx(spectrum_db(iq, 0.0), abs=0.01)


def test_wrapped_tone_leaves_nothing_in_the_strip():
    a = source("a", -300e3)
    # the band of b is CF - 300 .. CF + 700 kHz; its tone at CF + 600 kHz is outside the scene
    # band and would wrap to CF - 400 kHz; its boxed tone at CF + 100 kHz is inside
    b = source("b", -100e3, center_freq=CF + 200e3)
    b_iq = tone(-100e3) + tone(400e3)
    mix = Mix(QUIET, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0)))
    _, iq = render_scene(plan([a, b], mix), [(a, tone(-300e3)), (b, b_iq)])
    assert spectrum_db(iq, 100e3) > spectrum_db(iq, -300e3) - 10  # the boxed tone stays
    assert spectrum_db(iq, -400e3) < spectrum_db(iq, 100e3) - 100  # its wrap is gone


@pytest.mark.parametrize(
    ("centre_hz", "df_hz", "strip"),
    [
        (200e3, 0.0, (-500e3, -300e3)),  # Δfc > 0: the top wraps to the bottom
        (-150e3, 0.0, (350e3, 500e3)),  # Δfc < 0: the bottom wraps to the top
        (0.0, 100e3, (-500e3, -400e3)),  # same centre, drawn shift only
        (200e3, -50e3, (-500e3, -350e3)),  # both add up
    ],
)
def test_no_source_power_in_the_wrapped_strip(centre_hz, df_hz, strip):
    # a silent source 0 fixes the scene centre; b, white noise, is scaled to its nominal power 1
    ref, meta = source("a", 0.0), source("b", 0.0, center_freq=CF + centre_hz)
    srcs = [(ref, np.zeros(N, np.complex64)), (meta, noise())]
    sms = (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, df_hz, 0.0))
    powers = {"a": 1.0, "b": mean_power(noise())}
    _, iq = render_scene(plan([ref, meta], Mix(QUIET, sms)), srcs, powers=powers)

    lo, hi = (strip[1], 500e3) if strip[0] < 0 else (-500e3, strip[0])
    covered = band_power(iq, lo, hi)
    assert band_power(iq, *strip) < covered * 1e-10
    # the covered part keeps the source's level (white noise: flat)
    assert covered == pytest.approx(band_power(noise() / np.sqrt(2), lo, hi), rel=0.1)


def test_freq_shift_range_uses_the_scene_band():
    # box at CF + 390 .. 410 kHz; scene band edge CF + 500 kHz, margin 50 kHz
    meta = source("b", 100e3, center_freq=CF + 300e3)
    assert freq_shift_range(meta, (-200e3, 200e3), 50e3, CF) == (-200e3, pytest.approx(40e3))
    # inside its own band but outside the scene band: never exempt, must move down
    far = source("c", 190e3, center_freq=CF + 400e3)  # box up to CF + 600 kHz
    assert freq_shift_range(far, (-200e3, 200e3), 50e3, CF) == (-200e3, pytest.approx(-150e3))
    with pytest.raises(SceneError, match="around"):
        freq_shift_range(far, (-100e3, 100e3), 50e3, CF)
    ref = source("a", 0.0)
    assert can_join(meta, ref, freq_shift_hz=(-200e3, 200e3), edge_margin_hz=50e3)
    assert not can_join(far, ref, freq_shift_hz=(-100e3, 100e3), edge_margin_hz=50e3)


def test_plan_pairs_overlapping_centres_and_keeps_boxes_in_the_scene_band():
    margin = MIX_RANGES["edge_margin_hz"]
    metas = [
        source("tr-a1", -200e3, session="tr-a"),
        source("tr-b1", 100e3, session="tr-b", center_freq=CF + 300e3, model="DJI Avata 2"),
        source("tr-c1", -50e3, session="tr-c", center_freq=CF - 250e3, model="FRSKY X14"),
        source("tr-d1", 0.0, session="tr-d", center_freq=CF + 5 * FS),  # another band
        # overlaps the band of tr-a1, but its box (up to CF + 960 kHz) never fits that band
        source("tr-e1", 400e3, session="tr-e", center_freq=CF + 550e3),
    ]
    by_id = {m.record_id: m for m in metas}
    args = PLAN_ARGS | {"n_scenes": {"train": 60, "val": 0, "test": 0}, "empty_share": 0.0}
    plans = plan_scenes(metas, **args)
    paired = set()
    for p in plans:
        chosen = [by_id[s] for s in p.sources]
        if "tr-d1" in p.sources:
            assert p.sources == ("tr-d1",)
        if "tr-e1" in p.sources:
            assert p.sources[0] == "tr-e1"
        paired |= {m.center_freq - chosen[0].center_freq for m in chosen[1:]}
        scene, _ = render_scene(p, [(m, tone(0.0)) for m in chosen])
        for box in scene.labels.boxes:
            assert scene.center_freq - FS / 2 + margin <= box.f_low + 1e-6
            assert box.f_high <= scene.center_freq + FS / 2 - margin + 1e-6
    assert {300e3, -250e3} <= paired  # sources from other centres were paired with tr-a1


def test_boxes_outside_the_covered_band_are_clipped_or_dropped():
    a = source("a", 0.0)
    b = source("b", 0.0, center_freq=CF + 300e3)
    wide = Box(
        t_start=0.0,
        t_end=0.01,
        f_low=CF + 400e3,
        f_high=CF + 600e3,
        model="DJI Mini 3",
        source_record="b",
        gt_track_id=0,
    )
    gone = wide.model_copy(update={"f_low": CF + 700e3, "f_high": CF + 750e3})
    b = b.model_copy(update={"labels": Labels(model="DJI Mini 3", boxes=[wide, gone])})
    mix = Mix(QUIET, (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0)))  # hand-made plan
    scene, _ = render_scene(plan([a, b], mix), [(a, tone(0.0)), (b, tone(0.0))])
    clipped = [x for x in scene.labels.boxes if x.source_record == "b"]
    assert [(x.f_low, x.f_high) for x in clipped] == [(CF + 400e3, CF + 500e3)]


def test_mask_per_chunk_leaks_little_at_chunk_edges(monkeypatch):
    monkeypatch.setattr(core, "CHUNK", 4096)  # 5 chunks; the real 1 << 20 leaks far less
    ref, meta = source("a", 0.0), source("b", 0.0, center_freq=CF + 200e3)
    srcs = [(ref, np.zeros(N, np.complex64)), (meta, noise())]
    sms = (SourceMix(0.0, 0.0, 0.0), SourceMix(0.0, 0.0, 0.0))
    powers = {"a": 1.0, "b": mean_power(noise())}
    _, iq = render_scene(plan([ref, meta], Mix(QUIET, sms)), srcs, powers=powers)
    assert band_power(iq, -500e3, -300e3) < 1e-3 * band_power(iq, -300e3, 500e3)
