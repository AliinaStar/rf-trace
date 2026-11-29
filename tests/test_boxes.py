"""Threshold boxes (stage 1): the self-test of notebook 05, on synthetic bursts with known boxes."""

import numpy as np
import pytest

from rftrace.config import ThresholdSettings
from rftrace.io.boxes import pooled_power, threshold_boxes

# The values of configs/chk_rfuav_threshold_boxes.yaml (`measurement`).
SETTINGS = ThresholdSettings(
    nfft=512,
    pool_rows=8,
    noise_percentile=20,
    margin_db=8.0,
    min_area_cells=6,
    closing=3,
    edge_mhz=3.0,
)
FS = 20e6
FC = 2.4e9


def _scene(seed: int = 0):
    """0.1 s of noise with bursts in the first half; returns (iq, true boxes (t0, t1, f0, f1))."""
    rng = np.random.default_rng(seed)
    n = int(0.1 * FS)
    t = np.arange(n) / FS
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (0.05 / np.sqrt(2))
    truth = []
    for t0 in np.arange(0.002, 0.05, 0.004):
        f0, bw = rng.uniform(-7e6, 7e6), rng.uniform(0.5e6, 2e6)
        dur = rng.uniform(0.6e-3, 1.5e-3)
        i0, i1 = int(t0 * FS), int((t0 + dur) * FS)
        noise = rng.standard_normal(i1 - i0) + 1j * rng.standard_normal(i1 - i0)
        spec = np.fft.fft(noise)
        spec[np.abs(np.fft.fftfreq(i1 - i0, 1 / FS)) > bw / 2] = 0
        band = np.fft.ifft(spec)
        iq[i0:i1] += 0.3 * band / np.abs(band).std() * np.exp(2j * np.pi * f0 * t[i0:i1])
        truth.append((t0, t0 + dur, FC + f0 - bw / 2, FC + f0 + bw / 2))
    return iq.astype(np.complex64), truth


def _iou(a, b) -> float:
    dt = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    df = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    inter = dt * df
    return inter / ((a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter)


def test_synthetic_bursts_are_found_and_noise_gives_no_boxes():
    iq, truth = _scene()
    boxes = threshold_boxes(iq, FS, FC, SETTINGS, model="synthetic", source_record="rec")
    found = [(b.t_start, b.t_end, b.f_low, b.f_high) for b in boxes]
    recall = np.mean([max((_iou(tr, f) for f in found), default=0) >= 0.5 for tr in truth])
    assert recall >= 0.9
    assert sum(b.t_start > 0.06 for b in boxes) == 0  # the second half is noise only


def test_boxes_lie_inside_the_recording_and_carry_the_labels():
    iq, _ = _scene()
    boxes = threshold_boxes(iq, FS, FC, SETTINGS, model="DJI AVATA2", source_record="rec-1")
    assert boxes
    for b in boxes:
        assert 0 <= b.t_start < b.t_end <= len(iq) / FS + 1e-9
        assert FC - FS / 2 <= b.f_low < b.f_high <= FC + FS / 2
        assert (b.model, b.source_record, b.gt_track_id) == ("DJI AVATA2", "rec-1", 0)
    assert [b.t_start for b in boxes] == sorted(b.t_start for b in boxes)


def test_pure_noise_gives_almost_no_boxes():
    rng = np.random.default_rng(1)
    n = int(0.1 * FS)
    iq = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.05).astype(np.complex64)
    assert len(threshold_boxes(iq, FS, FC, SETTINGS, model="m", source_record="r")) <= 1


def test_a_burst_at_the_start_of_the_recording_keeps_its_first_rows():
    iq, _ = _scene()
    iq = iq.copy()
    iq[: int(0.0005 * FS)] = 0  # silence, then a burst we put right at sample 0 below
    n = int(1.2e-3 * FS)
    t = np.arange(n) / FS
    iq[:n] += (0.5 * np.exp(2j * np.pi * 3e6 * t)).astype(np.complex64)  # a strong tone from t=0
    boxes = threshold_boxes(iq, FS, FC, SETTINGS, model="m", source_record="r")
    assert boxes[0].t_start == 0.0


def test_empty_or_too_short_recording_gives_no_boxes():
    iq = np.zeros(100, dtype=np.complex64)
    assert threshold_boxes(iq, FS, FC, SETTINGS, model="m", source_record="r") == []


def test_pooled_power_shape():
    iq = np.zeros(512 * 8 * 3 + 100, dtype=np.complex64)
    assert pooled_power(iq, 512, 8).shape == (3, 512)


def test_settings_reject_a_closing_of_zero():
    with pytest.raises(ValueError):
        ThresholdSettings(
            nfft=512,
            pool_rows=8,
            noise_percentile=20,
            margin_db=8.0,
            min_area_cells=6,
            closing=0,
            edge_mhz=3.0,
        )


def test_settings_reject_a_pool_of_more_than_4096_rows():
    with pytest.raises(ValueError):
        ThresholdSettings(
            nfft=512,
            pool_rows=4097,
            noise_percentile=20,
            margin_db=8.0,
            min_area_cells=6,
            closing=3,
            edge_mhz=3.0,
        )
