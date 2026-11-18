"""Stage 2: frame geometry, dB scaling, the PNG writer and the idempotent conversion."""

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from rftrace.config import StftSettings
from rftrace.contracts import (
    Labels,
    RawMeta,
    frame_path,
    read_frames_meta,
    write_raw_iq,
    write_raw_meta,
)
from rftrace.spectrogram.__main__ import main
from rftrace.spectrogram.convert import convert_frames
from rftrace.spectrogram.frames import frame_count, frame_db, frame_samples, to_uint8
from rftrace.spectrogram.png import write_png

FS = 20e6
FC = 2.4e9
N_FFT = 512
HOP = 512
STFT = StftSettings(n_fft=N_FFT, hop_length=HOP, window="hann", vmin=-70.0, vmax=0.0)


def _read_png(path: Path) -> np.ndarray:
    """Decode a PNG written by write_png (8-bit gray, filter 0), without any image library."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        tag, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n : pos + 12 + n])
        assert crc == zlib.crc32(tag + body)
        if tag == b"IHDR":
            size = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    width, height, depth, color, *_ = size
    assert (depth, color) == (8, 0)
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:]


def _noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (0.05 / np.sqrt(2))).astype(
        np.complex64
    )


def _burst(iq: np.ndarray, t0: float, t1: float, offset_hz: float, amp: float = 0.5) -> None:
    i0, i1 = int(t0 * FS), int(t1 * FS)
    iq[i0:i1] += (amp * np.exp(2j * np.pi * offset_hz * np.arange(i1 - i0) / FS)).astype(
        np.complex64
    )


def test_frame_geometry_follows_the_contract():
    length, step = frame_samples(100e6, 0.010, 0.002)
    assert (length, step) == (1_000_000, 800_000)  # a new frame every 8 ms
    assert frame_count(100_000_000, length, step) == 124  # 1 s, as stage 1 slices
    assert frame_count(50_000_000, length, step) == 62  # 0.5 s, the H16 cut
    assert frame_count(length - 1, length, step) == 0
    assert frame_count(length, length, step) == 1


def test_picture_shape_and_frequency_axis():
    iq = _noise(int(0.05 * FS))
    _burst(iq, 0.0, 0.05, 3e6)
    length, _ = frame_samples(FS, 0.010, 0.002)
    db = frame_db(iq, 0, length, N_FFT, HOP, "hann")
    assert db.shape == (N_FFT, length // HOP)
    # freq_min / freq_max are the edges of the bottom / top row:
    # row = (fmax - f) / (fmax - fmin) * H
    fmin, fmax = FC - FS / 2, FC + FS / 2
    expected_row = (fmax - (FC + 3e6)) / (fmax - fmin) * N_FFT
    peak_row = int(np.argmax(db.mean(axis=1)))
    assert abs(peak_row + 0.5 - expected_row) <= 1.0
    # A tone of amplitude 0.5 reads about 20 log10(0.5) = -6 dB (a bin centre is not exactly on it).
    assert -9.0 < db.mean(axis=1).max() < -5.0


def test_time_axis_puts_a_burst_in_the_right_columns():
    iq = _noise(int(0.05 * FS))
    _burst(iq, 0.002, 0.004, 3e6)
    length, step = frame_samples(FS, 0.010, 0.002)
    db = frame_db(iq, 0, length, N_FFT, HOP, "hann")
    on = np.flatnonzero(db.max(axis=0) > -20)
    col_s = HOP / FS
    assert on[0] * col_s == pytest.approx(0.002, abs=2 * col_s)
    assert (on[-1] + 1) * col_s == pytest.approx(0.004, abs=2 * col_s)
    # The second frame starts 8 ms in, so the burst is not in it; frame 0 and frame 1 differ.
    later = frame_db(iq, step, length, N_FFT, HOP, "hann")
    assert later.max() < -20


def test_a_frame_past_the_end_is_zero_padded_not_an_error():
    iq = _noise(1000)
    db = frame_db(iq, 500, 2048, N_FFT, HOP, "hann")  # asks for samples beyond the recording
    assert db.shape == (N_FFT, 4)


def test_to_uint8_is_global_and_clips():
    db = np.array([[-100.0, -70.0, -35.0, 0.0, 20.0]], dtype=np.float32)
    assert to_uint8(db, -70.0, 0.0).tolist() == [[0, 0, 128, 255, 255]]
    # Global scaling: the same dB gives the same pixel whatever else is in the frame.
    quiet, loud = np.full((2, 2), -35.0), np.array([[-35.0, 0.0], [0.0, 0.0]])
    assert to_uint8(quiet, -70.0, 0.0)[0, 0] == to_uint8(loud, -70.0, 0.0)[0, 0]


def test_png_round_trip_and_bad_input(tmp_path):
    image = np.random.default_rng(0).integers(0, 256, size=(37, 91), dtype=np.uint8)
    write_png(tmp_path / "a.png", image)
    assert np.array_equal(_read_png(tmp_path / "a.png"), image)
    with pytest.raises(ValueError):
        write_png(tmp_path / "b.png", image.astype(np.float32))


def test_stft_settings_need_ordered_limits():
    with pytest.raises(ValueError, match="vmax"):
        StftSettings(n_fft=512, hop_length=512, window="hann", vmin=0.0, vmax=-10.0)


def _write_raw(data_dir: Path, record_id: str, seconds: float = 0.03, seed: int = 0) -> None:
    iq = _noise(int(seconds * FS), seed)
    _burst(iq, 0.002, 0.004, 3e6)
    write_raw_iq(data_dir / "raw" / f"{record_id}.npy", iq)
    meta = RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=seconds,
        snr_db=None,
        session_id="s",
        split="train",
        labels=Labels(model="m"),
    )
    write_raw_meta(data_dir / "raw" / f"{record_id}.json", meta)


def test_convert_writes_frames_and_meta_then_a_second_run_writes_nothing(tmp_path):
    for name in ("rec-a", "rec-b"):
        _write_raw(tmp_path, name)
    counts = convert_frames(tmp_path, STFT, smoke=False)
    assert counts == {"records": 2, "written": 2, "skipped": 0}

    meta = read_frames_meta(tmp_path / "frames" / "rec-a" / "meta.json")
    assert meta.n_frames == 3  # 30 ms: frames at 0, 8, 16 ms
    assert (meta.freq_min, meta.freq_max) == (FC - FS / 2, FC + FS / 2)
    assert (meta.vmin, meta.vmax, meta.frame_duration, meta.frame_overlap) == (
        -70.0,
        0.0,
        0.010,
        0.002,
    )
    for k in range(meta.n_frames):
        image = _read_png(frame_path(tmp_path / "frames", "rec-a", k))
        assert image.shape == (N_FFT, round(0.010 * FS) // HOP)
    assert not frame_path(tmp_path / "frames", "rec-a", 3).exists()
    # the burst at 2-4 ms is bright in frame 0 and absent from frame 1 (8-18 ms)
    first = _read_png(frame_path(tmp_path / "frames", "rec-a", 0))
    second = _read_png(frame_path(tmp_path / "frames", "rec-a", 1))
    assert first.max() > 200 and second.max() < 200

    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "frames").rglob("*") if p.is_file()}
    again = convert_frames(tmp_path, STFT, smoke=False)
    assert again == {"records": 2, "written": 0, "skipped": 2}
    assert before == {
        p: p.stat().st_mtime_ns for p in (tmp_path / "frames").rglob("*") if p.is_file()
    }


def test_an_unfinished_record_is_redone(tmp_path):
    _write_raw(tmp_path, "rec-a")
    convert_frames(tmp_path, STFT, smoke=False)
    (tmp_path / "frames" / "rec-a" / "meta.json").unlink()  # as after a crash before meta.json
    assert convert_frames(tmp_path, STFT, smoke=False)["written"] == 1


def test_changed_settings_redo_the_record_instead_of_keeping_old_frames(tmp_path):
    _write_raw(tmp_path, "rec-a")
    convert_frames(tmp_path, STFT, smoke=False)
    path = frame_path(tmp_path / "frames", "rec-a", 1)
    old = _read_png(path)
    stray = frame_path(tmp_path / "frames", "rec-a", 9)
    stray.write_bytes(b"left over")  # a frame of an older run must not survive a redo

    other = StftSettings(n_fft=N_FFT, hop_length=HOP, window="hann", vmin=-100.0, vmax=-40.0)
    assert convert_frames(tmp_path, other, smoke=False)["written"] == 1
    assert read_frames_meta(tmp_path / "frames" / "rec-a" / "meta.json").vmin == -100.0
    assert not np.array_equal(_read_png(path), old)
    assert not stray.exists()
    assert convert_frames(tmp_path, other, smoke=False)["written"] == 0  # same settings: skipped


def test_an_unreadable_meta_is_redone(tmp_path):
    _write_raw(tmp_path, "rec-a")
    convert_frames(tmp_path, STFT, smoke=False)
    (tmp_path / "frames" / "rec-a" / "meta.json").write_text("{not json", encoding="utf-8")
    assert convert_frames(tmp_path, STFT, smoke=False)["written"] == 1


def test_a_record_shorter_than_one_frame_is_an_error(tmp_path):
    _write_raw(tmp_path, "tiny", seconds=0.005)
    with pytest.raises(ValueError, match="shorter than one frame"):
        convert_frames(tmp_path, STFT, smoke=False)


def test_smoke_converts_only_a_handful(tmp_path):
    for i in range(5):
        _write_raw(tmp_path, f"rec-{i}")
    counts = convert_frames(tmp_path, STFT, smoke=True)
    assert 0 < counts["records"] < 5 and counts["written"] == counts["records"]


def _write_run(tmp_path: Path) -> Path:
    config = tmp_path / "run.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run_id": "2026-11-19-mh-2-test",
                "stage": 2,
                "inputs": ["rftrace-raw@v1"],
                "seed": 0,
                "smoke": False,
                "stft": STFT.model_dump(),
            }
        ),
        encoding="utf-8",
    )
    return config


def test_cli_runs_a_config_end_to_end(tmp_path, capsys):
    _write_raw(tmp_path / "d", "rec-a")
    assert main(["--config", str(_write_run(tmp_path)), "--data-dir", str(tmp_path / "d")]) == 0
    assert "1 records, 1 written" in capsys.readouterr().out
    assert (tmp_path / "d" / "frames" / "rec-a" / "meta.json").exists()


def test_cli_asks_for_stage_1_first(tmp_path):
    with pytest.raises(SystemExit, match="run stage 1 first"):
        main(["--config", str(_write_run(tmp_path)), "--data-dir", str(tmp_path / "nothing")])
