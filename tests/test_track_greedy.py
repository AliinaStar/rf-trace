"""Stage 4 greedy tracker. Detections are built in code until tests/fixtures/ lands (#7)."""

import pytest

from rftrace.config import TrackSettings
from rftrace.contracts import Detection
from rftrace.track.greedy import track

RID = "rec-0001"
FRAME_STEP = 0.008  # s, a new frame every 8 ms (docs/contracts.md)
FRAME_LEN = 0.010
CFG = TrackSettings(method="greedy", max_df=2e6, max_gap=2)


def det(frame: int, f_centre: float, *, bw: float = 1e6, rid: str = RID) -> Detection:
    t0 = frame * FRAME_STEP
    return Detection(
        record_id=rid,
        frame_idx=frame,
        t_start=t0,
        t_end=t0 + FRAME_LEN,
        f_low=f_centre - bw / 2,
        f_high=f_centre + bw / 2,
        x=0,
        y=0,
        w=10,
        h=10,
        confidence=1.0,
    )


def frames_of(t) -> list[int]:
    return [d.frame_idx for d in t.detections]


def test_empty_input_gives_no_tracks():
    assert track([], CFG) == []


def test_one_signal_gives_one_track():
    dets = [det(i, 2.44e9 + 1e5 * (i % 2)) for i in range(10)]
    (t,) = track(dets, CFG)
    assert t.track_id == 0
    assert t.record_id == RID
    assert frames_of(t) == list(range(10))
    assert (t.n_frames, t.gaps) == (10, 0)
    assert t.t_start == dets[0].t_start
    assert t.t_end == dets[-1].t_end


def test_input_order_does_not_matter():
    dets = [det(i, 2.44e9) for i in range(5)] + [det(i, 2.47e9) for i in range(5)]
    assert track(dets, CFG) == track(list(reversed(dets)), CFG)


def test_two_signals_far_apart_give_two_tracks():
    dets = [det(i, f) for i in range(6) for f in (2.47e9, 2.44e9)]
    tracks = track(dets, CFG)
    assert len(tracks) == 2
    # ids follow creation order; inside a frame new tracks start by frequency
    low, high = tracks
    assert {(d.f_low + d.f_high) / 2 for d in low.detections} == {2.44e9}
    assert {(d.f_low + d.f_high) / 2 for d in high.detections} == {2.47e9}
    assert frames_of(low) == frames_of(high) == list(range(6))


def test_gaps_count_missing_frames_inside_the_track():
    dets = [det(i, 2.44e9) for i in (0, 1, 3, 4, 7)]  # missing 2, 5, 6
    (t,) = track(dets, CFG)
    assert (t.n_frames, t.gaps) == (5, 3)


def test_gap_longer_than_max_gap_splits_the_track():
    dets = [det(i, 2.44e9) for i in (0, 1, 5, 6)]  # 3 missing frames > max_gap 2
    first, second = track(dets, CFG)
    assert frames_of(first) == [0, 1]
    assert frames_of(second) == [5, 6]
    assert (second.track_id, second.gaps) == (1, 0)


def test_max_gap_zero_links_only_consecutive_frames():
    cfg = TrackSettings(method="greedy", max_df=2e6, max_gap=0)
    dets = [det(i, 2.44e9) for i in (0, 1, 3)]
    assert [frames_of(t) for t in track(dets, cfg)] == [[0, 1], [3]]


def test_frequency_jump_over_max_df_starts_a_new_track():
    dets = [det(0, 2.44e9), det(1, 2.44e9 + 2.5e6)]
    assert len(track(dets, CFG)) == 2


def test_nearer_detection_wins_a_track_within_one_frame():
    dets = [det(0, 2.44e9), det(1, 2.44e9 + 1.5e6), det(1, 2.44e9 + 0.2e6)]
    first, second = track(dets, CFG)
    assert [d.f_low for d in first.detections] == [dets[0].f_low, dets[2].f_low]
    assert second.detections == [dets[1]]


def test_one_detection_per_track_per_frame():
    dets = [det(0, 2.44e9), det(0, 2.4405e9), det(1, 2.4402e9)]
    tracks = track(dets, CFG)
    for t in tracks:
        assert len(set(frames_of(t))) == len(t.detections)


def test_detections_from_two_records_are_rejected():
    with pytest.raises(ValueError, match="more than one record"):
        track([det(0, 2.44e9), det(1, 2.44e9, rid="rec-0002")], CFG)
