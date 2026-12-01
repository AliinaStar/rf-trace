"""Stage 3 yolo backend, pure part: labels, predicted boxes back to detections, box matching."""

import pytest

from rftrace.contracts import Box, Detection, FramesMeta, Labels, RawMeta
from rftrace.detect.oracle import oracle_detections
from rftrace.detect.yolo_data import (
    BoxCounts,
    geometry,
    iou,
    label_lines,
    match_frame,
    match_record,
    pick_records,
    shift_fraction,
    to_detections,
)

FS = 20e6
FC = 2.4e9
N_FFT = HOP = 512
WIDTH = round(0.010 * FS) // HOP  # 390 columns per frame


def _raw(boxes: list[Box], record_id: str = "r") -> RawMeta:
    return RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=0.05,
        session_id="s",
        split="train",
        labels=Labels(model="m", boxes=boxes),
    )


def _frames() -> FramesMeta:
    return FramesMeta(
        n_fft=N_FFT,
        hop_length=HOP,
        window="hann",
        scale="dB",
        vmin=-100.0,
        vmax=-40.0,
        freq_min=FC - FS / 2,
        freq_max=FC + FS / 2,
        frame_duration=0.010,
        frame_overlap=0.002,
        n_frames=6,
    )


def _box(t0: float, t1: float, f0: float = FC + 3e6, f1: float = FC + 5e6) -> Box:
    return Box(
        t_start=t0, t_end=t1, f_low=f0, f_high=f1, model="m", source_record="r", gt_track_id=0
    )


def _det(x, y, w, h, conf=1.0, frame_idx=0) -> Detection:
    return Detection(
        record_id="r",
        frame_idx=frame_idx,
        t_start=0.0,
        t_end=0.001,
        f_low=FC,
        f_high=FC + 1e6,
        x=x,
        y=y,
        w=w,
        h=h,
        confidence=conf,
    )


def test_geometry_matches_the_oracle_frame():
    geo = geometry(_raw([]), _frames())
    assert (geo.width, geo.height) == (WIDTH, N_FFT)
    assert geo.col_s == pytest.approx(HOP / FS)
    assert geo.step_s == pytest.approx(0.008)


def test_label_line_is_centre_and_size_as_fractions():
    (line,) = label_lines([_det(10, 20, 30, 40)], width=100, height=200)
    cls, xc, yc, w, h = line.split()
    assert cls == "0"
    assert [float(v) for v in (xc, yc, w, h)] == pytest.approx([0.25, 0.2, 0.3, 0.2])


def test_label_lines_clip_to_the_frame_and_drop_empty_boxes():
    lines = label_lines([_det(90, 0, 20, 10), _det(150, 0, 5, 5)], width=100, height=100)
    assert len(lines) == 1
    _, xc, _, w, _ = lines[0].split()
    assert (float(xc), float(w)) == pytest.approx((0.95, 0.1))


def test_oracle_box_round_trips_through_pixels():
    raw, frames = _raw([_box(0.002, 0.004)]), _frames()
    (truth,) = oracle_detections(raw, frames)
    xyxy = [(truth.x, truth.y, truth.x + truth.w, truth.y + truth.h)]
    (back,) = to_detections("r", truth.frame_idx, xyxy, [0.8], geometry(raw, frames))
    for name in ("t_start", "t_end", "f_low", "f_high", "x", "y", "w", "h"):
        assert getattr(back, name) == pytest.approx(getattr(truth, name)), name
    assert (back.confidence, back.class_id) == (0.8, 0)


def test_a_box_in_a_later_frame_gets_that_frames_time():
    geo = geometry(_raw([]), _frames())
    (d,) = to_detections("r", 2, [(10, 0, 20, 512)], [0.5], geo)
    assert d.t_start == pytest.approx(2 * 0.008 + 10 * HOP / FS)
    assert (d.f_low, d.f_high) == pytest.approx((FC - FS / 2, FC + FS / 2))


def test_predicted_boxes_are_clipped_sorted_and_empty_ones_dropped():
    geo = geometry(_raw([]), _frames())
    ds = to_detections(
        "r", 0, [(300, 0, 500, 10), (-5, 100, 10, 120), (400, 0, 450, 10)], [0.9, 1.2, 0.3], geo
    )
    assert [(d.x, d.x + d.w) for d in ds] == [(0.0, 10.0), (300.0, float(WIDTH))]
    assert ds[0].confidence == 1.0  # clipped to the contract's 0..1


def test_to_detections_needs_one_confidence_per_box():
    with pytest.raises(ValueError, match="confidences"):
        to_detections("r", 0, [(0, 0, 1, 1)], [], geometry(_raw([]), _frames()))


def test_smoke_picks_a_handful_of_every_split():
    splits = {f"{s}-{i}": s for s in ("train", "val", "test") for i in range(5)}
    picked = pick_records(splits, smoke=True)
    assert sorted(picked) == picked and len(picked) == 9
    assert {splits[r] for r in picked} == {"train", "val", "test"}
    assert pick_records(splits, smoke=False) == sorted(splits)


def test_shift_covers_20_mhz_of_the_band():
    # a square frame: the band fills the canvas height
    assert shift_fraction(50e6, 512, 512) == pytest.approx(0.4)
    assert shift_fraction(400e6, 512, 512) == pytest.approx(0.1)  # never below YOLO's default
    assert shift_fraction(20e6, 512, 512) == 0.5
    assert shift_fraction(50e6, 512, 256) == pytest.approx(0.4)  # taller than wide: band fills it
    with pytest.raises(ValueError):
        shift_fraction(0, 512, 512)
    with pytest.raises(ValueError):
        shift_fraction(100e6, 0, 512)


def test_shift_is_a_fraction_of_the_canvas_not_of_the_frame():
    """A 10 ms frame at 100 MS/s is 512 x 1953 px; loaded long side first, the 100 MHz band
    fills 512 / 1953 of the canvas, so 20 MHz is about 5% of it and YOLO's default 0.1 (about
    +-38 MHz) already covers it."""
    assert shift_fraction(100e6, 512, 1953) == pytest.approx(0.1)
    assert shift_fraction(25e6, 512, 1024) == pytest.approx(0.4)  # 20/25 of half the canvas


def test_iou():
    assert iou(_det(0, 0, 10, 10), _det(0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou(_det(0, 0, 10, 10), _det(5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou(_det(0, 0, 10, 10), _det(10, 0, 10, 10)) == 0.0


def test_match_frame_counts_found_missed_and_false():
    truth = [_det(0, 0, 10, 10), _det(50, 50, 10, 10)]
    preds = [_det(1, 0, 10, 10, conf=0.9), _det(0, 0, 10, 10, conf=0.5), _det(80, 80, 5, 5)]
    # the most confident one takes the first true box; the duplicate is a false box
    assert match_frame(preds, truth) == BoxCounts(found=1, missed=1, false=2)


def test_match_needs_half_overlap():
    assert match_frame([_det(6, 0, 10, 10)], [_det(0, 0, 10, 10)]).found == 0
    assert match_frame([_det(3, 0, 10, 10)], [_det(0, 0, 10, 10)]).found == 1


def test_match_record_keeps_frames_apart():
    truth = [_det(0, 0, 10, 10, frame_idx=0)]
    preds = [_det(0, 0, 10, 10, frame_idx=1)]
    assert match_record(preds, truth) == BoxCounts(found=0, missed=1, false=1)
