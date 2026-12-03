"""Stage 6 `cnn1d` core: IQ pieces, the vote and the metrics. No torch."""

from pathlib import Path

import numpy as np
import pytest

from rftrace.config import Cnn1dSettings
from rftrace.contracts import (
    Detection,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    read_raw_iq,
    read_raw_meta,
    read_tracks,
)
from rftrace.fingerprint.metrics import LABEL, ScoredTrack, diagnostics, main_metrics
from rftrace.fingerprint.pieces import cut_piece, record_pieces, track_pieces
from rftrace.fingerprint.vote import fill_device, fill_record
from rftrace.manifest import metric_problems

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FS = 100e6
FC = 2.44e9
N = 20_000  # 0.2 ms
SETTINGS = Cnn1dSettings(piece_len=256, fs_out=25e6, width=4, epochs=1, batch_size=4, lr=1e-3)


def meta(rid: str = "r", n: int = N) -> RawMeta:
    return RawMeta(
        record_id=rid,
        source="synthetic",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=n / FS,
        session_id=rid,
        split="train",
        labels=Labels(model="A"),
    )


def det(t0: float, t1: float, f_lo: float, f_hi: float, rid: str = "r", frame: int = 0):
    return Detection(
        record_id=rid, frame_idx=frame, t_start=t0, t_end=t1, f_low=f_lo, f_high=f_hi,
        x=0, y=0, w=1, h=1, confidence=1.0,
    )  # fmt: skip


def tones(*offsets_hz: float, n: int = N) -> np.ndarray:
    t = np.arange(n) / FS
    return sum(np.exp(2j * np.pi * f * t) for f in offsets_hz).astype(np.complex64)


def peak_hz(piece: np.ndarray, fs: float = SETTINGS.fs_out) -> float:
    spec = np.abs(np.fft.fft(piece))
    return float(np.fft.fftfreq(len(piece), d=1 / fs)[int(np.argmax(spec))])


# --- pieces ------------------------------------------------------------------------------------


def test_piece_has_the_settings_shape_and_unit_rms():
    piece = cut_piece(tones(5e6), meta(), det(0, 1e-4, FC + 4e6, FC + 6e6), SETTINGS)
    assert piece.dtype == np.complex64 and piece.shape == (SETTINGS.piece_len,)
    assert np.sqrt(np.mean(np.abs(piece) ** 2)) == pytest.approx(1.0, rel=1e-4)


def test_piece_is_centred_on_the_box():
    """A tone 1 MHz above the box centre lands 1 MHz above 0 Hz, wherever the box sits."""
    for centre in (-20e6, 5e6, 30e6):
        box = det(0, 1e-4, FC + centre - 2e6, FC + centre + 2e6)
        piece = cut_piece(tones(centre + 1e6), meta(), box, SETTINGS)
        assert peak_hz(piece) == pytest.approx(1e6, abs=SETTINGS.fs_out / SETTINGS.piece_len)


# The 1024-sample segment of a 256-sample piece has bins of BIN Hz; tones on whole bins do not
# leak, so the comparisons below are exact up to float error.
BIN = FS / 1024


def test_same_signal_at_another_frequency_gives_the_same_piece():
    lo, hi = -100 * BIN, 200 * BIN
    a = cut_piece(tones(lo), meta(), det(0, 1e-4, FC + lo - 2e6, FC + lo + 2e6), SETTINGS)
    b = cut_piece(tones(hi), meta(), det(0, 1e-4, FC + hi - 2e6, FC + hi + 2e6), SETTINGS)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_piece_drops_what_is_outside_the_box_band():
    box = det(0, 1e-4, FC - 1e6, FC + 1e6)
    clean = cut_piece(tones(0.0), meta(), box, SETTINGS)
    with_neighbour = cut_piece(tones(0.0, 64 * BIN), meta(), box, SETTINGS)  # 6.25 MHz: outside
    np.testing.assert_allclose(clean, with_neighbour, atol=1e-3)


def test_piece_starts_at_the_box_start_and_pads_a_short_box():
    iq = np.zeros(N, dtype=np.complex64)
    iq[5000:5100] = tones(0.0, n=100)  # 1 us burst from 50 us
    piece = cut_piece(iq, meta(), det(5e-5, 5.1e-5, FC - 1e6, FC + 1e6), SETTINGS)
    burst = round(100 * SETTINGS.fs_out / FS)  # 25 samples at fs_out
    assert np.abs(piece[: burst - 2]).min() > 0.5
    assert np.abs(piece[burst + 2 :]).max() == 0  # zero padded


def test_piece_of_a_box_past_the_recording_is_zero():
    piece = cut_piece(tones(0.0), meta(), det(0.3e-3, 0.4e-3, FC - 1e6, FC + 1e6), SETTINGS)
    assert not piece.any()


def test_piece_refuses_an_fs_out_above_the_sample_rate():
    fast = SETTINGS.model_copy(update={"fs_out": 2 * FS})
    with pytest.raises(ValueError, match="fs_out"):
        cut_piece(tones(0.0), meta(), det(0, 1e-4, FC - 1e6, FC + 1e6), fast)


def test_track_pieces_one_row_per_detection():
    dets = [det(0, 2e-5, FC - 1e6, FC + 1e6), det(5e-5, 7e-5, FC + 3e6, FC + 5e6, frame=1)]
    track = Track(track_id=0, record_id="r", t_start=0, t_end=7e-5, n_frames=2, gaps=0,
                  detections=dets)  # fmt: skip
    pieces = track_pieces(tones(0.0, 4e6), meta(), track, SETTINGS)
    assert pieces.shape == (2, SETTINGS.piece_len)


def test_record_pieces_on_the_fixture():
    m = read_raw_meta(FIXTURES / "raw" / "fixture-h16.json")
    iq = read_raw_iq(FIXTURES / "raw" / "fixture-h16.npy")
    tracks = read_tracks(FIXTURES / "tracks" / "fixture-h16.json")
    (pieces,) = record_pieces(iq, m, tracks, SETTINGS)
    assert pieces.shape == (len(tracks[0].detections), SETTINGS.piece_len)
    assert np.isfinite(pieces).all() and np.abs(pieces).max() > 0


def test_record_pieces_refuses_a_track_of_another_record():
    track = Track(track_id=0, record_id="other", t_start=0, t_end=1e-5, n_frames=1, gaps=0,
                  detections=[det(0, 1e-5, FC - 1e6, FC + 1e6, rid="other")])  # fmt: skip
    with pytest.raises(ValueError, match="other"):
        record_pieces(tones(0.0), meta(), [track], SETTINGS)


# --- vote --------------------------------------------------------------------------------------


def stage5(track_id: int, n: int, pred: str = "A") -> TrackResult:
    votes = [Vote(det_idx=i, frame_idx=i, type_pred=pred, type_conf=0.9) for i in range(n)]
    return TrackResult(track_id=track_id, type_pred=pred, type_conf=0.9, votes=votes)


def track_of(track_id: int, n: int) -> Track:
    dets = [det(i * 1e-5, i * 1e-5 + 5e-6, FC - 1e6, FC + 1e6, frame=i) for i in range(n)]
    return Track(track_id=track_id, record_id="r", t_start=0, t_end=n * 1e-5, n_frames=n,
                 gaps=0, detections=dets)  # fmt: skip


CLASSES = ["A", "B"]


def test_pieces_vote_into_device_fields_and_keep_stage5():
    probs = np.array([[0.2, 0.8], [0.3, 0.7], [0.9, 0.1]])
    before = stage5(0, 3, pred="A")
    after = fill_device(before, track_of(0, 3), probs, CLASSES)
    assert (after.fingerprint_level, after.device_pred) == ("model", "B")
    assert after.device_conf == pytest.approx(2 / 3)
    keep = {"device_pred", "device_conf"}
    assert after.model_dump(exclude=keep) == before.model_dump(exclude=keep)


def test_vote_tie_goes_to_higher_mean_confidence():
    probs = np.array([[0.55, 0.45], [0.1, 0.9]])
    after = fill_device(stage5(0, 2), track_of(0, 2), probs, CLASSES)
    assert (after.device_pred, after.device_conf) == ("B", 0.5)


def test_fill_record_pairs_by_track_id():
    tracks = [track_of(0, 1), track_of(1, 2)]
    probs = [np.array([[0.9, 0.1]]), np.array([[0.1, 0.9], [0.2, 0.8]])]
    out = fill_record([stage5(1, 2), stage5(0, 1)], tracks, probs, CLASSES)
    assert [(r.track_id, r.device_pred) for r in out] == [(1, "B"), (0, "A")]


def test_fill_record_refuses_a_result_without_track():
    with pytest.raises(ValueError, match=r"tracks \[7\]"):
        fill_record([stage5(7, 1)], [track_of(0, 1)], [np.array([[1.0, 0.0]])], CLASSES)


def test_fill_device_refuses_a_wrong_pair_and_wrong_shapes():
    with pytest.raises(ValueError, match="paired"):
        fill_device(stage5(1, 1), track_of(0, 1), np.array([[1.0, 0.0]]), CLASSES)
    with pytest.raises(ValueError, match="shape"):
        fill_device(stage5(0, 2), track_of(0, 2), np.array([[1.0, 0.0]]), CLASSES)


# --- metrics -----------------------------------------------------------------------------------


def scored(rid: str, truth: str, pred: str, snr: float | None, pieces=()) -> ScoredTrack:
    r = stage5(0, 1).model_copy(update={"device_pred": pred, "device_conf": 1.0})
    return ScoredTrack(rid, r, truth, snr, tuple(pieces))


def test_acc_fp_overall_and_by_snr_are_valid_stage6_metrics():
    tracks = [
        scored("a", "A", "A", 10.0),
        scored("b", "B", "A", 10.0),
        scored("c", "B", "B", 0.0),
        scored("d", "A", "A", None),
    ]
    metrics = main_metrics(tracks)
    assert metrics["acc_fp"] == 0.75
    assert metrics["acc_fp_by_snr"] == {0: 1.0, 10: 0.5}
    assert metric_problems("6", metrics) == []


def test_diagnostics_are_labelled_and_per_class_per_snr():
    tracks = [scored("a", "A", "A", 10.0, ["A", "B"]), scored("b", "B", "A", 0.0, ["A"])]
    diag = diagnostics(tracks, CLASSES)
    assert diag["label"] == LABEL == "model-level fingerprint baseline"
    assert diag["track"]["confusion"] == [[1, 0], [1, 0]]
    assert diag["track"]["accuracy_per_class"] == {"A": 1.0, "B": 0.0}
    assert diag["piece"]["n"] == 3 and diag["n_pieces"] == 3
    assert set(diag["by_snr"]) == {"0", "10"}
    assert "macro_f1" in diag["by_snr"]["10"]["track"]


def test_diagnostics_without_pieces_and_scoring_needs_device_pred():
    assert diagnostics([scored("a", "A", "A", None)], CLASSES)["piece"] is None
    with pytest.raises(ValueError, match="no device_pred"):
        ScoredTrack("a", stage5(0, 1), "A")
