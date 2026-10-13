import pytest
from pydantic import ValidationError

from rftrace.contracts import (
    Detection,
    Track,
    TrackResult,
    Vote,
    read_detections,
    read_results,
    read_tracks,
    write_detections,
    write_results,
    write_tracks,
)

RID = "rfuav-mini3-0007"


def make_detection(**over):
    base = {
        "record_id": RID,
        "frame_idx": 3,
        "t_start": 0.120,
        "t_end": 0.124,
        "f_low": 2.4301e9,
        "f_high": 2.4321e9,
        "x": 10.0,
        "y": 40.5,
        "w": 4.0,
        "h": 12.0,
        "confidence": 1.0,
        "class_id": 0,
    }
    return Detection(**(base | over))


def make_track(**over):
    dets = [make_detection(frame_idx=i, t_start=0.1 * i, t_end=0.1 * i + 0.004) for i in (1, 2, 4)]
    base = {
        "track_id": 0,
        "record_id": RID,
        "t_start": 0.1,
        "t_end": 0.404,
        "n_frames": 3,
        "gaps": 1,
        "detections": dets,
    }
    return Track(**(base | over))


def make_result(**over):
    base = {
        "track_id": 0,
        "type_pred": "DJI Mini 3",
        "type_conf": 0.93,
        "frame_votes": [Vote(frame_idx=1, type_pred="DJI Mini 3", type_conf=0.71)],
    }
    return TrackResult(**(base | over))


# --- round trips -------------------------------------------------------------------------------


def test_detections_csv_round_trip(tmp_path):
    rows = [make_detection(), make_detection(frame_idx=4, t_start=0.2, t_end=0.2, confidence=0.5)]
    path = tmp_path / f"{RID}.csv"
    write_detections(path, rows)
    assert read_detections(path) == rows


def test_tracks_json_round_trip(tmp_path):
    tracks = [make_track(), make_track(track_id=1)]
    path = tmp_path / f"{RID}.json"
    write_tracks(path, tracks)
    assert read_tracks(path) == tracks


def test_results_json_round_trip(tmp_path):
    results = [make_result(), make_result(track_id=1, device_pred="DJI Mini 3", device_conf=0.6)]
    path = tmp_path / f"{RID}.json"
    write_results(path, results)
    assert read_results(path) == results


# --- rejected values ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over",
    [
        {"t_start": 0.2, "t_end": 0.1},
        {"f_low": 2.44e9, "f_high": 2.43e9},
        {"f_low": 2.43e9, "f_high": 2.43e9},
        {"f_low": 0.0},
        {"f_low": -2.0, "f_high": 2.0},
        {"confidence": 1.5},
        {"frame_idx": -1},
        {"w": 0.0},
        {"snr": 3.0},
    ],
)
def test_bad_detection_rejected(over):
    with pytest.raises(ValidationError):
        make_detection(**over)


def test_detections_csv_wrong_header_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("record_id,frame_idx,t_start\nx,0,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        read_detections(path)


def test_track_with_foreign_record_rejected():
    dets = [make_detection(record_id="other-record", t_start=0.1, t_end=0.104)]
    with pytest.raises(ValidationError, match="record_id"):
        make_track(detections=dets, t_end=0.104)


def test_track_with_unsorted_detections_rejected():
    dets = [make_detection(t_start=0.3, t_end=0.304), make_detection(t_start=0.1, t_end=0.104)]
    with pytest.raises(ValidationError, match="sorted"):
        make_track(detections=dets)


def test_track_bounds_must_cover_detections():
    with pytest.raises(ValidationError, match="misses"):
        make_track(t_end=0.3)


def test_empty_track_rejected():
    with pytest.raises(ValidationError):
        make_track(detections=[])


@pytest.mark.parametrize(
    "over",
    [
        {"fingerprint_level": "other"},
        {"frame_votes": []},
        {"type_conf": 1.2},
        {"device_conf": -0.1},
    ],
)
def test_bad_result_rejected(over):
    with pytest.raises(ValidationError):
        make_result(**over)
