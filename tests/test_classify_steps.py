"""The steps the stage 5 `lstm` backend reads: geometry per detection and windows. No torch."""

import numpy as np
import pytest

from rftrace.classify.steps import (
    MAX_TIME,
    N_GEOMETRY,
    n_geometry,
    split_val_tracks,
    step_geometry,
    windows,
)
from rftrace.contracts import Detection, Track

FS = 100e6


def det(t: float, f_low: float, f_high: float, dur: float = 0.001, frame_idx: int = 0):
    return Detection(
        record_id="r", frame_idx=frame_idx, t_start=t, t_end=t + dur, f_low=f_low,
        f_high=f_high, x=0.0, y=0.0, w=1.0, h=1.0, confidence=1.0,
    )  # fmt: skip


def track(dets: list[Detection]) -> Track:
    return Track(
        track_id=0, record_id="r", t_start=dets[0].t_start, t_end=max(d.t_end for d in dets),
        n_frames=1, gaps=0, detections=dets,
    )  # fmt: skip


def test_geometry_is_relative_to_the_previous_detection():
    t = track([det(0.0, 2.40e9, 2.41e9), det(0.005, 2.42e9, 2.43e9, dur=0.002)])
    g = step_geometry(t, FS)
    assert g.shape == (2, N_GEOMETRY) and g.dtype == np.float32
    assert g[0].tolist() == pytest.approx([0.0, 0.1, 0.1, 0.0])  # first step: no Δ
    assert g[1].tolist() == pytest.approx([0.2, 0.1, 0.2, 0.5])  # +20 MHz, 10 MHz, 2 ms, 5 ms


def test_geometry_without_bandwidth_drops_only_that_column():
    t = track([det(0.0, 2.40e9, 2.41e9), det(0.005, 2.42e9, 2.43e9, dur=0.002)])
    full, short = step_geometry(t, FS), step_geometry(t, FS, use_bandwidth=False)
    assert short.shape == (2, n_geometry(False)) == (2, N_GEOMETRY - 1)
    np.testing.assert_array_equal(short, full[:, [0, 2, 3]])
    assert n_geometry() == N_GEOMETRY


def test_absolute_frequency_does_not_change_the_steps():
    low = track([det(0.0, 2.40e9, 2.41e9), det(0.004, 2.43e9, 2.44e9)])
    high = track([det(0.0, 5.76e9, 5.77e9), det(0.004, 5.79e9, 5.80e9)])
    np.testing.assert_allclose(step_geometry(low, FS), step_geometry(high, FS), atol=1e-6)


def test_geometry_is_clipped():
    t = track([det(0.0, 1e9, 1.001e9, dur=5.0), det(4.0, 3e9, 3.001e9)])
    g = step_geometry(t, FS)
    assert g[1, 0] == 1.0  # a 2 GHz jump at 100 MS/s
    assert g[0, 2] == MAX_TIME and g[1, 3] == MAX_TIME
    with pytest.raises(ValueError, match="sample_rate"):
        step_geometry(t, 0.0)


def test_windows_cover_every_step_once():
    assert windows(5, 2) == [(0, 2), (2, 4), (4, 5)]
    assert windows(4, 4) == [(0, 4)]
    assert windows(3, 10) == [(0, 3)]
    assert windows(0, 3) == []
    with pytest.raises(ValueError, match="max_len"):
        windows(3, 0)


def test_val_tracks_split_the_latest_starting_off_to_select_the_epoch():
    starts = [0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4]  # 8 tracks of one record, any order
    fit, select = split_val_tracks(starts, 0.25)
    assert select == [2, 6]  # starts 0.9 and 0.8
    assert fit == [0, 1, 3, 4, 5, 7]


def test_every_record_of_two_or_more_tracks_feeds_both_sides():
    assert split_val_tracks([], 0.25) == ([], [])
    assert split_val_tracks([0.3], 0.25) == ([0], [])  # a lone track fits
    assert split_val_tracks([0.3, 0.1], 0.25) == ([1], [0])  # round(0.5) = 0, raised to 1
    assert split_val_tracks([0.3, 0.1, 0.2], 0.9) == ([1], [0, 2])  # at least one fits
    with pytest.raises(ValueError, match="share"):
        split_val_tracks([0.1, 0.2], 1.0)
