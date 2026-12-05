"""Stage 5 pure parts: crops, voting, metrics, record selection. No torch needed."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rftrace.classify.crops import box_pixels, cut_crop
from rftrace.classify.data import model_classes, records_of, select_records
from rftrace.classify.metrics import (
    ScoredTrack,
    acc_frame,
    acc_lstm,
    acc_vote,
    class_report,
    diagnostics,
    main_metrics,
)
from rftrace.classify.vote import majority, vote_track, votes_from_probs
from rftrace.contracts import Detection, Labels, RawMeta, Track, TrackResult, Vote
from rftrace.manifest import metric_problems
from rftrace.runtime import SMOKE_RECORDS

SUBSET = Path(__file__).resolve().parents[1] / "configs" / "data_rfuav_subset.yaml"


def det(frame_idx=0, x=2.0, y=3.0, w=4.0, h=5.0, t=0.0) -> Detection:
    return Detection(
        record_id="r",
        frame_idx=frame_idx,
        t_start=t,
        t_end=t + 0.01,
        f_low=2.40e9,
        f_high=2.41e9,
        x=x,
        y=y,
        w=w,
        h=h,
        confidence=1.0,
    )


def track(n=3, track_id=0) -> Track:
    dets = [det(frame_idx=i, t=i * 0.008) for i in range(n)]
    return Track(
        track_id=track_id,
        record_id="r",
        t_start=0.0,
        t_end=dets[-1].t_end,
        n_frames=n,
        gaps=0,
        detections=dets,
    )


def vote(pred: str, conf: float, i: int = 0) -> Vote:
    return Vote(det_idx=i, frame_idx=i, type_pred=pred, type_conf=conf)


# --- crops ---------------------------------------------------------------------------------


def test_crop_takes_the_box_from_the_top_left_corner():
    frame = np.zeros((20, 30), dtype=np.uint8)
    frame[3:8, 2:6] = 200  # rows y..y+h, columns x..x+w
    crop = cut_crop(frame, det(x=2, y=3, w=4, h=5), size=8)
    assert crop.shape == (8, 8) and crop.dtype == np.uint8
    assert (crop == 200).all()


def test_fractional_box_widens_outwards_and_is_clipped():
    assert box_pixels(det(x=1.5, y=2.2, w=2.0, h=1.1), 10, 10) == (2, 4, 1, 4)
    assert box_pixels(det(x=-3, y=8, w=6, h=10), 10, 10) == (8, 10, 0, 3)


def test_box_outside_the_frame_is_an_error():
    with pytest.raises(ValueError, match="outside"):
        cut_crop(np.zeros((10, 10), dtype=np.uint8), det(x=12, y=0, w=2, h=2), 4)


def test_crop_wants_a_grey_uint8_frame():
    with pytest.raises(ValueError, match="uint8"):
        cut_crop(np.zeros((10, 10, 3), dtype=np.uint8), det(), 4)


# --- vote ----------------------------------------------------------------------------------


def test_majority_wins():
    assert majority([vote("B", 0.9), vote("A", 0.4), vote("A", 0.5)]) == ("A", 2 / 3)


def test_tie_goes_to_the_higher_mean_confidence():
    votes = [vote("A", 0.9), vote("A", 0.1), vote("B", 0.6), vote("B", 0.6)]
    assert majority(votes)[0] == "B"
    assert majority(votes[::-1])[0] == "B"


def test_full_tie_goes_to_the_name_that_sorts_first():
    votes = [vote("B", 0.5), vote("A", 0.5)]
    assert majority(votes) == ("A", 0.5)
    assert majority(votes[::-1]) == ("A", 0.5)


def test_majority_needs_votes():
    with pytest.raises(ValueError):
        majority([])


def test_one_vote_per_detection_with_det_idx():
    t = track(n=3)
    probs = np.array([[0.2, 0.8], [0.7, 0.3], [0.1, 0.9]], dtype=np.float32)
    votes = votes_from_probs(t, probs, ["A", "B"])
    assert [(v.det_idx, v.frame_idx, v.type_pred) for v in votes] == [
        (0, 0, "B"),
        (1, 1, "A"),
        (2, 2, "B"),
    ]
    assert votes[0].type_conf == pytest.approx(0.8)
    result = vote_track(t, votes)
    assert (result.type_pred, result.type_conf) == ("B", pytest.approx(2 / 3))
    assert result.fingerprint_level == "model" and result.device_pred is None
    # the result round-trips through the contract
    assert TrackResult.model_validate_json(result.model_dump_json()) == result


def test_probs_must_match_the_track():
    with pytest.raises(ValueError, match="shape"):
        votes_from_probs(track(n=2), np.zeros((3, 2)), ["A", "B"])
    with pytest.raises(ValueError, match="votes for"):
        vote_track(track(n=2), [vote("A", 0.5)])


# --- metrics -------------------------------------------------------------------------------


def scored(truth: str, preds: list[str], snr=None, record="r", track_id=0) -> ScoredTrack:
    votes = [vote(p, 0.9, i) for i, p in enumerate(preds)]
    pred, conf = majority(votes)
    result = TrackResult(track_id=track_id, type_pred=pred, type_conf=conf, votes=votes)
    return ScoredTrack(record, result, truth, snr)


def test_accuracies_and_gain():
    tracks = [
        scored("A", ["A", "A", "B"], snr=9.0),  # 2/3 frames, track right
        scored("B", ["A", "B", "B", "A", "A"], snr=1.0),  # 2/5 frames, track wrong
        scored("B", ["B", "B"], snr=9.0),  # 2/2 frames, track right
    ]
    assert acc_frame(tracks) == pytest.approx(6 / 10)
    assert acc_vote(tracks) == pytest.approx(2 / 3)
    m = main_metrics(tracks)
    assert m["gain_pp"] == pytest.approx((2 / 3 - 0.6) * 100)
    assert m["acc_vote_by_snr"] == {1: 0.0, 9: 1.0}
    assert m["acc_frame_by_snr"][9] == pytest.approx(4 / 5)
    assert metric_problems("5", m) == []


def test_no_by_snr_without_snr():
    m = main_metrics([scored("A", ["A"])])
    assert set(m) == {"acc_frame", "acc_vote", "gain_pp"}


def lstm_scored(truth: str, preds: list[str], lstm: str, snr=None) -> ScoredTrack:
    """A track of an lstm run: votes from the frame CNN, `type_pred` from the LSTM."""
    votes = [vote(p, 0.9, i) for i, p in enumerate(preds)]
    result = TrackResult(track_id=0, type_pred=lstm, type_conf=0.8, votes=votes)
    return ScoredTrack("r", result, truth, snr)


def test_acc_vote_is_read_from_the_votes_not_type_pred():
    # the LSTM disagrees with the vote on both tracks
    tracks = [lstm_scored("A", ["A", "A", "B"], "B", 3.0), lstm_scored("B", ["A", "A"], "B", 3.0)]
    assert acc_vote(tracks) == pytest.approx(0.5)
    assert acc_lstm(tracks) == pytest.approx(0.5)
    assert acc_vote([lstm_scored("A", ["A"], "B")]) == 1.0
    assert acc_lstm([lstm_scored("A", ["A"], "B")]) == 0.0


def test_lstm_run_reports_all_three_and_gain_from_the_best_track_accuracy():
    tracks = [
        lstm_scored("A", ["A", "B", "B"], "A", 1.0),  # vote wrong, LSTM right
        lstm_scored("B", ["B", "A"], "B", 1.0),  # votes tie, A wins by name: vote wrong
        lstm_scored("A", ["A"], "A", 9.0),
    ]
    m = main_metrics(tracks, backend="lstm")
    assert set(m) >= {"acc_frame", "acc_vote", "acc_lstm", "gain_pp", "acc_lstm_by_snr"}
    assert m["acc_lstm"] == 1.0
    assert m["gain_pp"] == pytest.approx((1.0 - m["acc_frame"]) * 100)
    assert m["acc_lstm_by_snr"] == {1: 1.0, 9: 1.0}
    assert metric_problems("5", m) == []
    d = diagnostics(tracks, ["A", "B"], backend="lstm")
    assert d["lstm"]["n"] == 3 and set(d["by_snr"]["1"]) == {"frame", "vote", "lstm"}
    with pytest.raises(ValueError, match="unknown stage 5 backend"):
        main_metrics(tracks, backend="gru")


def test_vote_run_metrics_are_unchanged():
    tracks = [scored("A", ["A", "B", "B"]), scored("B", ["B"])]
    assert set(main_metrics(tracks)) == {"acc_frame", "acc_vote", "gain_pp"}
    assert "lstm" not in diagnostics(tracks, ["A", "B"])


def test_class_report():
    rep = class_report(["A", "A", "B", "B"], ["A", "B", "B", "B"], ["A", "B", "C"])
    assert rep["labels"] == ["A", "B", "C"]
    assert rep["confusion"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    assert rep["accuracy_per_class"] == {"A": 0.5, "B": 1.0, "C": None}
    # F1: A = 2/3, B = 4/5; C has no truth and no prediction, so it is not averaged
    assert rep["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_diagnostics_cover_frame_vote_and_snr():
    d = diagnostics([scored("A", ["A", "B"], snr=3.0), scored("B", ["B"])], ["A", "B"])
    assert d["n_tracks"] == 2 and d["n_detections"] == 3
    assert d["frame"]["n"] == 3 and d["vote"]["n"] == 2
    assert set(d["by_snr"]) == {"3"}


# --- data ----------------------------------------------------------------------------------


def test_classes_are_the_sorted_canonical_models():
    classes = model_classes(yaml.safe_load(SUBSET.read_text(encoding="utf-8")))
    assert classes == sorted(classes)
    assert "DJI MINI3" in classes and len(classes) == len(set(classes))


def meta(rid: str, split: str) -> RawMeta:
    return RawMeta(
        record_id=rid,
        source="rfuav",
        receiver="usrp",
        sample_rate=1e6,
        center_freq=2.4e9,
        duration=1.0,
        session_id=rid,
        split=split,
        labels=Labels(model="A"),
    )


def test_smoke_takes_records_from_every_split():
    metas = {f"r{i:02d}": meta(f"r{i:02d}", "train") for i in range(10)}
    metas |= {"v0": meta("v0", "val"), "z0": meta("z0", "test")}
    ids = select_records(metas, smoke=True)
    assert len(records_of(metas, ids, "train")) == SMOKE_RECORDS
    assert records_of(metas, ids, "val") == ["v0"] and records_of(metas, ids, "test") == ["z0"]
    assert select_records(metas, smoke=False) == sorted(metas)
