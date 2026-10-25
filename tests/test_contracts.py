import numpy as np
import pytest
from pydantic import ValidationError

from rftrace.contracts import (
    Box,
    Detection,
    FramesMeta,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
    frame_path,
    raw_iq_path,
    read_detections,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    read_results,
    read_tracks,
    write_detections,
    write_frames_meta,
    write_raw_iq,
    write_raw_meta,
    write_results,
    write_tracks,
)

RID = "rfuav-mini3-0007"


def make_box(**over):
    base = {
        "t_start": 0.120,
        "t_end": 0.124,
        "f_low": 2.4301e9,
        "f_high": 2.4321e9,
        "model": "DJI Mini 3",
        "source_record": RID,
        "gt_track_id": 0,
    }
    return Box(**(base | over))


def make_raw_meta(**over):
    base = {
        "record_id": RID,
        "source": "rfuav",
        "receiver": "usrp",
        "sample_rate": 100e6,
        "center_freq": 2.44e9,
        "duration": 1.0,
        "snr_db": 20.0,
        "session_id": "rfuav-mini3-s02",
        "split": "train",
        "labels": Labels(model="DJI Mini 3", boxes=[make_box()]),
    }
    return RawMeta(**(base | over))


def make_frames_meta(**over):
    base = {
        "n_fft": 1024,
        "hop_length": 256,
        "window": "hann",
        "scale": "dB",
        "vmin": -120.0,
        "vmax": 0.0,
        "freq_min": 2.39e9,
        "freq_max": 2.49e9,
        "frame_duration": 0.010,
        "frame_overlap": 0.002,
        "n_frames": 100,
    }
    return FramesMeta(**(base | over))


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
        "votes": [Vote(det_idx=0, frame_idx=1, type_pred="DJI Mini 3", type_conf=0.71)],
    }
    return TrackResult(**(base | over))


# --- round trips -------------------------------------------------------------------------------


def test_raw_iq_path(tmp_path):
    assert raw_iq_path(tmp_path, RID) == tmp_path / "raw" / f"{RID}.npy"


def test_raw_iq_round_trip(tmp_path):
    iq = np.array([1 + 2j, 3 - 4j, -1 + 0.5j], dtype=np.complex64)
    path = raw_iq_path(tmp_path, RID)

    write_raw_iq(path, iq)

    np.testing.assert_array_equal(read_raw_iq(path), iq)


def test_raw_iq_round_trip_with_mmap(tmp_path):
    iq = np.array([1 + 2j, 3 - 4j, -1 + 0.5j], dtype=np.complex64)
    path = raw_iq_path(tmp_path, RID)
    write_raw_iq(path, iq)

    loaded = read_raw_iq(path, mmap=True)

    assert isinstance(loaded, np.memmap)
    np.testing.assert_array_equal(loaded, iq)


@pytest.mark.parametrize(
    "iq",
    [
        np.array([1 + 2j], dtype=np.complex128),
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([[1 + 2j, 3 + 4j]], dtype=np.complex64),
    ],
)
def test_bad_raw_iq_rejected_on_write(tmp_path, iq):
    with pytest.raises(ValueError):
        write_raw_iq(tmp_path / "bad.npy", iq)


def test_bad_raw_iq_file_rejected_on_read(tmp_path):
    path = tmp_path / "bad.npy"
    np.save(path, np.array([1.0, 2.0], dtype=np.float32), allow_pickle=False)

    with pytest.raises(ValueError, match="complex64"):
        read_raw_iq(path)


def test_raw_meta_json_round_trip(tmp_path):
    scene = make_raw_meta(
        record_id="scene-0001",
        session_id="scene-0001",
        source="synthetic",
        snr_db=None,
        labels=Labels(model=None, mix={"time_shift_s": 0.1, "power_ratio": 0.5}),
    )
    for meta in (make_raw_meta(), scene):
        path = tmp_path / f"{meta.record_id}.json"
        write_raw_meta(path, meta)
        assert read_raw_meta(path) == meta


def test_frames_meta_json_round_trip(tmp_path):
    meta = make_frames_meta()
    path = tmp_path / "meta.json"
    write_frames_meta(path, meta)
    assert read_frames_meta(path) == meta


def test_frame_path_is_zero_padded(tmp_path):
    assert frame_path(tmp_path, RID, 12) == tmp_path / RID / "000012.png"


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
        {"gt_track_id": -1},
        {"snr": 3.0},
    ],
)
def test_bad_box_rejected(over):
    with pytest.raises(ValidationError):
        make_box(**over)


@pytest.mark.parametrize(
    "over",
    [
        {"split": "dev"},
        {"source": "other"},
        {"source": "dronedetect"},
        {"receiver": "bladerf"},
        {"receiver": "mixed"},
        {"interference": "none"},
        {"sample_rate": 0.0},
        {"duration": 0.0},
        {"session": "s1"},
    ],
)
def test_bad_raw_meta_rejected(over):
    with pytest.raises(ValidationError):
        make_raw_meta(**over)


def test_box_after_recording_end_rejected():
    labels = Labels(model="DJI Mini 3", boxes=[make_box(t_start=0.9, t_end=1.2)])
    with pytest.raises(ValidationError, match="ends at"):
        make_raw_meta(labels=labels)


def test_box_outside_recorded_band_rejected():
    labels = Labels(model="DJI Mini 3", boxes=[make_box(f_low=2.6e9, f_high=2.61e9)])
    with pytest.raises(ValidationError, match="outside band"):
        make_raw_meta(labels=labels)


@pytest.mark.parametrize(
    "over",
    [
        {"vmin": 0.0, "vmax": 0.0},
        {"freq_min": 2.49e9, "freq_max": 2.39e9},
        {"frame_overlap": 0.010},
        {"scale": "linear"},
        {"n_frames": 0},
    ],
)
def test_bad_frames_meta_rejected(over):
    with pytest.raises(ValidationError):
        make_frames_meta(**over)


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
        {"votes": []},
        {"type_conf": 1.2},
        {"device_conf": -0.1},
    ],
)
def test_bad_result_rejected(over):
    with pytest.raises(ValidationError):
        make_result(**over)


def test_two_votes_for_one_detection_rejected():
    votes = [
        Vote(det_idx=0, frame_idx=1, type_pred="DJI Mini 3", type_conf=0.7),
        Vote(det_idx=0, frame_idx=1, type_pred="DJI Mini 3", type_conf=0.6),
    ]
    with pytest.raises(ValidationError, match="two votes"):
        make_result(votes=votes)
