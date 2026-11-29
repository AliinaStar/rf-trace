"""Stage 4 greedy tracker. Detections are built in code until tests/fixtures/ lands (#7)."""

from pathlib import Path

import pytest

from rftrace.config import TrackSettings
from rftrace.contracts import Detection, read_tracks, write_detections
from rftrace.track.__main__ import main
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


def test_bursts_of_one_transmitter_in_one_frame_stay_one_track():
    # H16 sends a burst every 5 ms, so a 10 ms frame holds 2-3 boxes of the same transmitter
    dets = [det(i, 2.435e9 + k * 0.3e6) for i in range(6) for k in range(3)]
    (t,) = track(dets, CFG)
    assert len(t.detections) == 18
    assert (t.n_frames, t.gaps) == (6, 0)  # frames, not detections


def test_new_bursts_in_one_frame_start_one_track():
    dets = [det(0, 2.44e9), det(0, 2.4415e9), det(0, 2.47e9)]
    near, far = track(dets, CFG)
    assert len(near.detections) == 2 and far.detections == [dets[2]]


def test_a_detection_joins_the_nearest_of_two_tracks():
    # two transmitters 3 MHz apart; the frame 1 box is within max_df of both, nearer to the first
    dets = [det(0, 2.440e9), det(0, 2.443e9), det(1, 2.4412e9)]
    first, second = track(dets, CFG)
    assert frames_of(first) == [0, 1] and frames_of(second) == [0]


def test_distance_is_to_any_box_of_the_last_frame():
    # the track's last frame spans 2.440-2.4436 GHz; 2.4452 is within 2 MHz of its top box only
    dets = [det(0, 2.440e9), det(0, 2.4418e9), det(0, 2.4436e9), det(1, 2.4452e9)]
    (t,) = track(dets, CFG)
    assert frames_of(t) == [0, 0, 0, 1]


def test_a_thin_line_apart_from_the_bursts_is_its_own_track():
    dets = [det(i, f, bw=bw) for i in range(4) for f, bw in ((2.406e9, 2e4), (2.435e9, 8e6))]
    line, bursts = track(dets, CFG)
    assert {(d.f_low + d.f_high) / 2 for d in line.detections} == {2.406e9}
    assert len(bursts.detections) == 4


def test_detections_from_two_records_are_rejected():
    with pytest.raises(ValueError, match="more than one record"):
        track([det(0, 2.44e9), det(1, 2.44e9, rid="rec-0002")], CFG)


# --- CLI ---------------------------------------------------------------------------------------

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "example_track.yaml"


def make_data(tmp_path: Path) -> Path:
    det_dir = tmp_path / "detections"
    det_dir.mkdir()
    two_signals = [det(i, f) for i in range(4) for f in (2.44e9, 2.47e9)]
    write_detections(det_dir / f"{RID}.csv", two_signals)
    write_detections(det_dir / "rec-empty.csv", [])
    return tmp_path


def test_cli_writes_one_tracks_file_per_record(tmp_path, capsys):
    data = make_data(tmp_path)
    assert main(["--config", str(CONFIG), "--data-dir", str(data)]) == 0
    tracks = sorted(p.name for p in (data / "tracks").glob("*.json"))
    assert tracks == [f"{RID}.json", "rec-empty.json"]
    settings = sorted(p.name for p in (data / "tracks" / "settings").iterdir())
    assert settings == tracks  # stage 5 globs tracks/*.json, so settings live in a subfolder
    assert len(read_tracks(data / "tracks" / f"{RID}.json")) == 2
    assert read_tracks(data / "tracks" / "rec-empty.json") == []
    assert "2 written, 0 skipped" in capsys.readouterr().out


def test_cli_rerun_skips_records_with_the_same_settings(tmp_path, capsys):
    data = make_data(tmp_path)
    main(["--config", str(CONFIG), "--data-dir", str(data)])
    out = data / "tracks" / f"{RID}.json"
    out.write_text("[]", encoding="utf-8")  # a rerun must not touch an existing file
    (data / "tracks" / "rec-empty.json").unlink()
    capsys.readouterr()
    assert main(["--config", str(CONFIG), "--data-dir", str(data)]) == 0
    assert out.read_text(encoding="utf-8") == "[]"
    assert (data / "tracks" / "rec-empty.json").exists()
    assert "1 written, 1 skipped" in capsys.readouterr().out


def write_config(tmp_path: Path, max_df: int) -> Path:
    text = CONFIG.read_text(encoding="utf-8")
    assert "max_df: 2000000" in text
    cfg = tmp_path / "track.yaml"
    cfg.write_text(text.replace("max_df: 2000000", f"max_df: {max_df}"), encoding="utf-8")
    return cfg


def test_cli_redoes_a_record_made_with_other_settings(tmp_path, capsys):
    data = make_data(tmp_path)
    main(["--config", str(CONFIG), "--data-dir", str(data)])
    out = data / "tracks" / f"{RID}.json"
    out.write_text("[]", encoding="utf-8")  # stands for tracks of the old settings
    capsys.readouterr()
    wide = write_config(tmp_path, max_df=100_000_000)  # wide enough to join both signals
    assert main(["--config", str(wide), "--data-dir", str(data)]) == 0
    assert len(read_tracks(out)) == 1
    assert "2 written, 0 skipped" in capsys.readouterr().out


def test_cli_redoes_a_record_without_settings_file(tmp_path, capsys):
    data = make_data(tmp_path)
    main(["--config", str(CONFIG), "--data-dir", str(data)])
    (data / "tracks" / "settings" / f"{RID}.json").unlink()  # a crash before it was written
    capsys.readouterr()
    assert main(["--config", str(CONFIG), "--data-dir", str(data)]) == 0
    assert "1 written, 1 skipped" in capsys.readouterr().out


def test_cli_rejects_a_config_without_track_block(tmp_path, capsys):
    data = make_data(tmp_path)
    other = CONFIG.with_name("example_detect.yaml")
    assert main(["--config", str(other), "--data-dir", str(data)]) == 2
    assert "no 'track' block" in capsys.readouterr().err
    assert not (data / "tracks").exists()


def test_cli_rejects_rows_of_another_record(tmp_path, capsys):
    data = make_data(tmp_path)
    write_detections(data / "detections" / "rec-a.csv", [det(0, 2.44e9, rid="rec-b")])
    assert main(["--config", str(CONFIG), "--data-dir", str(data)]) == 1
    assert "record_id other than 'rec-a'" in capsys.readouterr().err
    assert not (data / "tracks" / "rec-a.json").exists()
