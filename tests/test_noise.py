"""Stage 2 noisy copies (P2-4): white noise at known SNR levels, frames of the copies only."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rftrace.config import NoiseSettings, StftSettings
from rftrace.contracts import (
    Box,
    Labels,
    RawMeta,
    read_frames_meta,
    read_raw_meta,
    write_raw_iq,
    write_raw_meta,
)
from rftrace.scenes.core import mean_power
from rftrace.spectrogram.convert import convert_frames
from rftrace.spectrogram.noise import copy_id, noisy_copy

FS = 20e6
FC = 2.4e9
SECONDS = 0.03


def _box(record_id: str) -> Box:
    return Box(
        t_start=0.002,
        t_end=0.004,
        f_low=FC + 2e6,
        f_high=FC + 4e6,
        model="m",
        source_record=record_id,
        gt_track_id=0,
    )


def _stft(**noise) -> StftSettings:
    return StftSettings(
        n_fft=512,
        hop_length=512,
        window="hann",
        vmin=-70.0,
        vmax=0.0,
        noise=NoiseSettings(**noise) if noise else None,
    )


def _record(record_id: str, split: str = "test", seed: int = 0) -> tuple[RawMeta, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(SECONDS * FS)
    iq = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01).astype(np.complex64)
    i0, i1 = int(0.002 * FS), int(0.004 * FS)
    iq[i0:i1] += (0.5 * np.exp(2j * np.pi * 3e6 * np.arange(i1 - i0) / FS)).astype(np.complex64)
    meta = RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=SECONDS,
        snr_db=15.0,
        session_id=f"s-{record_id}",
        split=split,
        labels=Labels(model="m", boxes=[_box(record_id)]),
    )
    return meta, iq


def _write(data_dir: Path, record_id: str, split: str = "test") -> None:
    meta, iq = _record(record_id, split)
    write_raw_iq(data_dir / "raw" / f"{record_id}.npy", iq)
    write_raw_meta(data_dir / "raw" / f"{record_id}.json", meta)


def test_copy_id_names_the_level():
    assert copy_id("rec-a", -10.0) == "rec-a-snr-10"
    assert copy_id("rec-a", 0) == "rec-a-snr0"
    assert copy_id("rec-a", 2.5) == "rec-a-snr2.5"


def test_noisy_copy_adds_noise_at_the_level_and_keeps_the_labels():
    meta, iq = _record("rec-a")
    copy, noisy = noisy_copy(meta, iq, -10.0, seed=0)
    assert copy.record_id == "rec-a-snr-10" and copy.snr_db == -10.0
    assert copy.source == "synthetic" and copy.labels.sources == ["rec-a"]
    assert copy.split == "test" and copy.labels.model == "m"
    assert copy.duration == pytest.approx(SECONDS)
    (box,) = copy.labels.boxes
    want = _box("rec-a")
    assert (box.t_start, box.t_end, box.f_low, box.f_high) == (
        want.t_start,
        want.t_end,
        want.f_low,
        want.f_high,
    )
    assert box.source_record == "rec-a" and box.gt_track_id == 0
    added = noisy - iq  # the record itself is untouched: gain 1, no shift
    ratio = mean_power(iq) / mean_power(added)
    assert 10 * np.log10(ratio) == pytest.approx(-10.0, abs=0.1)
    assert copy.labels.mix["snr_db"] == -10.0


def test_noisy_copy_is_the_same_for_the_same_seed_and_id():
    meta, iq = _record("rec-a")
    a = noisy_copy(meta, iq, 0.0, seed=0)[1]
    assert np.array_equal(a, noisy_copy(meta, iq, 0.0, seed=0)[1])
    assert not np.array_equal(a, noisy_copy(meta, iq, 0.0, seed=1)[1])
    assert not np.array_equal(a - iq, noisy_copy(meta, iq, 5.0, seed=0)[1] - iq)


def test_noise_writes_only_copies_of_the_chosen_splits_then_nothing(tmp_path):
    _write(tmp_path, "rec-a", "test")
    _write(tmp_path, "rec-b", "train")
    stft = _stft(snr_db=[-10, 0])
    assert convert_frames(tmp_path, stft, smoke=False) == {
        "records": 2,
        "written": 2,
        "skipped": 0,
    }
    frames = sorted(p.name for p in (tmp_path / "frames").iterdir())
    assert frames == ["rec-a-snr-10", "rec-a-snr0"]
    for name in frames:
        assert read_frames_meta(tmp_path / "frames" / name / "meta.json").n_frames == 3
        raw = read_raw_meta(tmp_path / "raw" / f"{name}.json")
        assert raw.labels.sources == ["rec-a"]
        assert not (tmp_path / "raw" / f"{name}.npy").exists()  # no IQ of a copy is kept
    # a second run (e.g. after the next archive on Kaggle) neither copies a copy nor redoes one
    assert convert_frames(tmp_path, stft, smoke=False)["written"] == 0
    (tmp_path / "raw" / "rec-a.npy").unlink()  # a done copy needs no IQ
    assert convert_frames(tmp_path, stft, smoke=False)["skipped"] == 2


def test_lower_snr_gives_brighter_background(tmp_path):
    _write(tmp_path, "rec-a")
    convert_frames(tmp_path, _stft(snr_db=[-10, 20]), smoke=False)

    def mean(name: str) -> float:
        return float(np.asarray(Image.open(tmp_path / "frames" / name / "000001.png")).mean())

    assert mean("rec-a-snr-10") > mean("rec-a-snr20") + 20


def test_noise_settings_need_distinct_levels():
    with pytest.raises(ValueError, match="twice"):
        NoiseSettings(snr_db=[0, 0])
    assert NoiseSettings(snr_db=[0]).splits == ["test"]
