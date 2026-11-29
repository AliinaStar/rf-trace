"""Every fixture file loads into its contract model, and the seams agree with each other.

The fixture (scripts/make_fixtures.py, preset `small`) is ONE frame of 0.8 ms with 0.16 ms
overlap, not the contract's 10 / 2 ms, to stay under 1 MB. The overlap between frames is not
exercised here, and code that hard-codes 10 ms is not caught by these tests.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rftrace.contracts import (
    frame_path,
    read_detections,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    read_results,
    read_tracks,
)

FIX = Path(__file__).parent / "fixtures"
IDS = sorted(p.stem for p in (FIX / "raw").glob("*.json"))

pytestmark = pytest.mark.skipif(not IDS, reason="no fixtures yet: run scripts/make_fixtures.py")


@pytest.fixture(params=IDS)
def rid(request):
    return request.param


def test_total_size_is_under_1_mb():
    assert sum(f.stat().st_size for f in FIX.rglob("*") if f.is_file()) <= 1_000_000


def test_every_file_loads(rid):
    meta = read_raw_meta(FIX / "raw" / f"{rid}.json")
    iq = read_raw_iq(FIX / "raw" / f"{rid}.npy")
    assert len(iq) == round(meta.duration * meta.sample_rate)
    fm = read_frames_meta(FIX / "frames" / rid / "meta.json")
    for i in range(fm.n_frames):
        png = np.asarray(Image.open(frame_path(FIX / "frames", rid, i)))
        assert png.dtype == np.uint8 and png.shape[0] == fm.n_fft
    assert read_detections(FIX / "detections" / f"{rid}.csv")
    assert read_tracks(FIX / "tracks" / f"{rid}.json")
    assert read_results(FIX / "results" / f"{rid}.json")


def test_pixels_agree_with_hz_and_seconds(rid):
    """Pixels are fractional (docs/contracts.md seam 3 -> 4), so they match Hz and s exactly,
    and no box reaches past what the frame's picture shows."""
    fm = read_frames_meta(FIX / "frames" / rid / "meta.json")
    fs = read_raw_meta(FIX / "raw" / f"{rid}.json").sample_rate
    df = (fm.freq_max - fm.freq_min) / fm.n_fft
    dt = fm.hop_length / fs
    width = np.asarray(Image.open(frame_path(FIX / "frames", rid, 0))).shape[1]
    for d in read_detections(FIX / "detections" / f"{rid}.csv"):
        t0 = d.frame_idx * (fm.frame_duration - fm.frame_overlap)
        assert fm.freq_max - d.y * df == pytest.approx(d.f_high)
        assert fm.freq_max - (d.y + d.h) * df == pytest.approx(d.f_low)
        assert t0 + d.x * dt == pytest.approx(d.t_start)
        assert t0 + (d.x + d.w) * dt == pytest.approx(d.t_end)
        assert d.x + d.w <= width + 1e-9


def test_track_and_results_match_detections(rid):
    dets = read_detections(FIX / "detections" / f"{rid}.csv")
    (track,) = read_tracks(FIX / "tracks" / f"{rid}.json")
    (result,) = read_results(FIX / "results" / f"{rid}.json")
    assert len(track.detections) == len(dets)
    assert [v.det_idx for v in result.votes] == list(range(len(track.detections)))
    assert [v.frame_idx for v in result.votes] == [d.frame_idx for d in track.detections]
    assert result.type_pred == read_raw_meta(FIX / "raw" / f"{rid}.json").labels.model
