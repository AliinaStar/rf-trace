"""Stage 3 oracle: labelled boxes cut to frames, in the pixels of the seam 2 -> 3 axes."""

from pathlib import Path

import pytest
import yaml

from rftrace.contracts import (
    Box,
    FramesMeta,
    Labels,
    RawMeta,
    read_detections,
    read_frames_meta,
    read_raw_meta,
    write_frames_meta,
    write_raw_meta,
)
from rftrace.detect.__main__ import main, run_oracle
from rftrace.detect.oracle import oracle_detections

FS = 20e6
FC = 2.4e9
N_FFT = HOP = 512
COL_S = HOP / FS  # 25.6 us per column
WIDTH = round(0.010 * FS) // HOP  # 390 columns per frame
SPAN = WIDTH * COL_S  # seconds shown by one frame
F_MIN, F_MAX = FC - FS / 2, FC + FS / 2


def _box(t0: float, t1: float, f0: float = FC + 3e6, f1: float = FC + 5e6) -> Box:
    return Box(
        t_start=t0, t_end=t1, f_low=f0, f_high=f1, model="m", source_record="r", gt_track_id=0
    )


def _raw(boxes: list[Box], duration: float = 0.05, record_id: str = "r") -> RawMeta:
    return RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=duration,
        session_id="s",
        split="train",
        labels=Labels(model="m", boxes=boxes),
    )


def _frames(n_frames: int = 6) -> FramesMeta:
    return FramesMeta(
        n_fft=N_FFT,
        hop_length=HOP,
        window="hann",
        scale="dB",
        vmin=-100.0,
        vmax=-40.0,
        freq_min=F_MIN,
        freq_max=F_MAX,
        frame_duration=0.010,
        frame_overlap=0.002,
        n_frames=n_frames,
    )


def test_a_box_inside_one_frame_maps_to_pixels():
    (d,) = oracle_detections(_raw([_box(0.002, 0.004)]), _frames())
    assert (d.record_id, d.frame_idx, d.confidence, d.class_id) == ("r", 0, 1.0, 0)
    assert (d.t_start, d.t_end) == (0.002, 0.004)
    assert (d.f_low, d.f_high) == (FC + 3e6, FC + 5e6)
    # x = t / column; row 0 is the top, so y counts down from freq_max
    assert d.x == pytest.approx(0.002 / COL_S)
    assert d.w == pytest.approx(0.002 / COL_S)
    assert d.y == pytest.approx((F_MAX - (FC + 5e6)) / FS * N_FFT)
    assert d.h == pytest.approx(2e6 / FS * N_FFT)


def test_a_box_in_the_overlap_is_in_two_frames():
    ds = oracle_detections(_raw([_box(0.0085, 0.0095)]), _frames())
    assert [d.frame_idx for d in ds] == [0, 1]
    assert ds[0].x == pytest.approx(0.0085 / COL_S)
    assert ds[1].x == pytest.approx((0.0085 - 0.008) / COL_S)  # frame 1 starts at 8 ms
    assert all(d.w == pytest.approx(0.001 / COL_S) for d in ds)


def test_a_box_across_the_frame_edge_is_cut_to_the_visible_part():
    ds = oracle_detections(_raw([_box(0.009, 0.0115)]), _frames())
    first, second = ds
    assert (first.frame_idx, second.frame_idx) == (0, 1)
    assert first.t_end == pytest.approx(SPAN)  # frame 0 shows up to its last column
    assert first.x + first.w == pytest.approx(WIDTH)  # and the box ends at the picture edge
    assert (second.t_start, second.t_end) == (0.009, 0.0115)  # whole box in frame 1 (8-18 ms)
    assert all(0 <= d.x and d.x + d.w <= WIDTH + 1e-9 for d in ds)


def test_a_piece_narrower_than_a_column_is_dropped():
    sliver = _box(SPAN - COL_S / 2, SPAN + 0.0005)  # half a column of it shows in frame 0
    ds = oracle_detections(_raw([sliver]), _frames())
    assert [d.frame_idx for d in ds] == [1]


def test_boxes_after_the_last_frame_are_ignored():
    ds = oracle_detections(_raw([_box(0.045, 0.049)]), _frames(n_frames=3))
    assert ds == []


def test_output_is_sorted_by_frame_time_and_frequency():
    boxes = [_box(0.0125, 0.0135), _box(0.002, 0.003, FC + 1e6, FC + 2e6), _box(0.002, 0.003)]
    ds = oracle_detections(_raw(boxes), _frames())
    keys = [(d.frame_idx, d.t_start, d.f_low) for d in ds]
    assert keys == sorted(keys)
    assert [d.frame_idx for d in ds] == [0, 0, 1]  # 12.5-13.5 ms: frame 1 (8-18 ms) only


def _write_record(data_dir: Path, record_id: str, boxes: list[Box]) -> None:
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    write_raw_meta(data_dir / "raw" / f"{record_id}.json", _raw(boxes, record_id=record_id))
    (data_dir / "frames" / record_id).mkdir(parents=True, exist_ok=True)
    write_frames_meta(data_dir / "frames" / record_id / "meta.json", _frames())


def test_run_oracle_writes_one_csv_per_record_and_is_repeatable(tmp_path):
    _write_record(tmp_path, "rec-a", [_box(0.002, 0.004), _box(0.0085, 0.0095)])
    _write_record(tmp_path, "rec-b", [])
    counts = run_oracle(tmp_path, smoke=False)
    assert counts == {"records": 2, "detections": 3}
    first = (tmp_path / "detections" / "rec-a.csv").read_text(encoding="utf-8")
    assert len(read_detections(tmp_path / "detections" / "rec-a.csv")) == 3
    assert read_detections(tmp_path / "detections" / "rec-b.csv") == []  # header only
    run_oracle(tmp_path, smoke=False)
    assert (tmp_path / "detections" / "rec-a.csv").read_text(encoding="utf-8") == first


def test_run_oracle_needs_frames_and_raw_meta(tmp_path):
    with pytest.raises(ValueError, match="run stage 2 first"):
        run_oracle(tmp_path, smoke=False)
    _write_record(tmp_path, "rec-a", [])
    (tmp_path / "raw" / "rec-a.json").unlink()
    with pytest.raises(FileNotFoundError, match="no raw meta"):
        run_oracle(tmp_path, smoke=False)


def _write_run(tmp_path: Path, backend: str = "oracle", stage: int = 3) -> Path:
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run_id": "2026-11-23-mh-3-test",
                "stage": stage,
                "inputs": ["rftrace-raw@v1", "rftrace-frames@v1"],
                "seed": 0,
                "smoke": False,
                "detect": {"backend": backend},
            }
        ),
        encoding="utf-8",
    )
    return config


def test_cli_runs_the_oracle_backend(tmp_path, capsys):
    _write_record(tmp_path / "d", "rec-a", [_box(0.002, 0.004)])
    code = main(["--config", str(_write_run(tmp_path)), "--data-dir", str(tmp_path / "d")])
    assert code == 0
    assert "1 records, 1 detections" in capsys.readouterr().out


def test_cli_does_not_run_yolo_yet(tmp_path):
    config = _write_run(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["detect"] = {
        "backend": "yolo",
        "yolo": {
            "weights": "yolov8n.pt",
            "epochs": 1,
            "imgsz": 640,
            "batch_size": 16,
            "conf": 0.25,
            "iou": 0.7,
        },
    }
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="not implemented"):
        main(["--config", str(config), "--data-dir", str(tmp_path)])


FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_IDS = sorted(p.stem for p in (FIXTURES / "raw").glob("*.json"))


@pytest.mark.skipif(not FIXTURE_IDS, reason="tests/fixtures/ comes with #49 (P1-2)")
@pytest.mark.parametrize("record_id", FIXTURE_IDS)
def test_oracle_on_the_fixture_equals_its_detections(record_id):
    """#9: the oracle reproduces the fixture's detections.csv, which make_fixtures.py computes
    with its own arithmetic (same seam 3 -> 4 rules, so equal up to float noise)."""
    got = oracle_detections(
        read_raw_meta(FIXTURES / "raw" / f"{record_id}.json"),
        read_frames_meta(FIXTURES / "frames" / record_id / "meta.json"),
    )
    want = read_detections(FIXTURES / "detections" / f"{record_id}.csv")
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        for name, value in w.model_dump().items():
            expected = pytest.approx(value) if isinstance(value, float) else value
            assert getattr(g, name) == expected, name
