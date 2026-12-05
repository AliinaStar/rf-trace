"""Stage 3 yolo backend, pure part: labels, predicted boxes back to detections, box matching."""

import numpy as np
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


# --- tiles -------------------------------------------------------------------------------------


def test_tile_spans_cover_the_frame_evenly_with_at_least_the_overlap():
    from rftrace.detect.yolo_data import tile_spans

    spans = tile_spans(1953, 512, 128)
    assert spans[0][0] == 0 and spans[-1][1] == 1953
    assert all(x1 - x0 == 512 for x0, x1 in spans)
    overlaps = [a[1] - b[0] for a, b in zip(spans, spans[1:], strict=False)]
    assert min(overlaps) >= 128 and len(spans) == 5
    assert tile_spans(300, 512, 128) == [(0, 300)]


def test_tile_labels_move_and_clip_the_boxes_into_the_tile():
    from rftrace.detect.yolo_data import tile_label_lines

    (line,) = tile_label_lines([_det(90, 0, 20, 10)], (100, 200), height=100)
    _, xc, _, w, _ = line.split()
    assert (float(xc), float(w)) == pytest.approx((0.05, 0.1))  # 100..110 of the tile
    assert tile_label_lines([_det(10, 0, 20, 10)], (100, 200), height=100) == []


def test_merge_joins_a_burst_cut_by_tile_edges_across_three_tiles():
    from rftrace.detect.yolo_data import merge_tile_boxes

    # one burst at columns 300..1100, rows 10..20, seen in tiles starting at 0, 360 and 720
    parts = [
        (0, [[300, 10, 512, 20]], [0.6]),
        (360, [[0, 10, 512, 20]], [0.9]),
        (720, [[0, 10, 380, 21]], [0.7]),
    ]
    boxes, confs = merge_tile_boxes(parts, min_y_iou=0.7)
    assert boxes == [[300.0, 10.0, 1100.0, 21.0]] and confs == [0.9]


def test_merge_keeps_apart_what_is_not_one_burst():
    from rftrace.detect.yolo_data import merge_tile_boxes

    parts = [
        (0, [[400, 10, 512, 20], [400, 60, 512, 70]], [0.9, 0.8]),  # two bands in one tile
        (360, [[60, 40, 120, 50], [160, 60, 200, 70]], [0.7, 0.6]),  # other band; after a gap
    ]
    boxes, _ = merge_tile_boxes(parts, min_y_iou=0.7)
    assert len(boxes) == 4


def _merge_every_pair(parts, min_y_iou):
    """The join as first written: every pair of boxes compared (the reference)."""
    from rftrace.detect.yolo_data import _y_iou

    boxes, confs, tiles = [], [], []
    for t, (x0, xyxy, conf) in enumerate(parts):
        for (a, b, c, d), p in zip(xyxy, conf, strict=True):
            boxes.append([float(a) + x0, float(b), float(c) + x0, float(d)])
            confs.append(float(p))
            tiles.append(t)
    group = list(range(len(boxes)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if tiles[i] != tiles[j] and min(a[2], b[2]) > max(a[0], b[0]):
                if _y_iou(a, b) >= min_y_iou:
                    old, new = group[j], group[i]
                    group = [new if g == old else g for g in group]
    out = {}
    for i, g in enumerate(group):
        out.setdefault(g, []).append(i)
    return sorted(
        [min(boxes[i][0] for i in m), min(boxes[i][1] for i in m),
         max(boxes[i][2] for i in m), max(boxes[i][3] for i in m), max(confs[i] for i in m)]
        for m in out.values()
    )  # fmt: skip


@pytest.mark.parametrize("seed", range(20))
def test_merge_by_sweep_gives_the_groups_of_every_pair(seed):
    """Review of #67: the sweep over left edges joins exactly what comparing every pair does."""
    from rftrace.detect.yolo_data import merge_tile_boxes

    rng = np.random.default_rng(seed)
    parts = []
    for x0 in (0, 96, 192, 288):  # tiles 128 wide, overlap 32
        n = int(rng.integers(0, 25))
        a = rng.uniform(0, 120, n)
        y = rng.choice([10.0, 40.0, 70.0], n) + rng.uniform(-2, 2, n)  # a few bands
        xyxy = [[a[k], y[k], min(a[k] + rng.uniform(1, 60), 128), y[k] + 10] for k in range(n)]
        parts.append((x0, xyxy, rng.uniform(0.001, 1, n).tolist()))
    boxes, confs = merge_tile_boxes(parts, min_y_iou=0.7)
    got = sorted([*b, c] for b, c in zip(boxes, confs, strict=True))
    assert got == _merge_every_pair(parts, 0.7)  # same floats, same min/max: exact


def test_merge_keeps_a_box_below_min_conf_as_it_is():
    from rftrace.detect.yolo_data import merge_tile_boxes

    parts = [(0, [[300, 10, 512, 20]], [0.9]), (360, [[100, 10, 300, 20]], [0.01])]
    assert merge_tile_boxes(parts, 0.7)[0] == [[300.0, 10.0, 660.0, 20.0]]
    boxes, confs = merge_tile_boxes(parts, 0.7, min_conf=0.25)
    assert sorted(boxes) == [[300.0, 10.0, 512.0, 20.0], [460.0, 10.0, 660.0, 20.0]]
    assert sorted(confs) == [0.01, 0.9]


def test_merge_checks_boxes_against_confidences():
    from rftrace.detect.yolo_data import merge_tile_boxes

    with pytest.raises(ValueError, match="confidences"):
        merge_tile_boxes([(0, [[0, 0, 1, 1]], [])], 0.7)


def test_average_precision_on_101_recall_points():
    from rftrace.detect.yolo_data import average_precision

    assert average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    # half the boxes found, all right: precision 1 up to recall 0.5 (51 of 101 points)
    assert average_precision([(0.9, True)], 2) == pytest.approx(51 / 101)
    # a false box ranked first halves the precision everywhere
    assert average_precision([(0.9, False), (0.5, True)], 1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        average_precision([], 0)
