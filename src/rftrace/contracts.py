"""Data contracts between pipeline stages (pydantic models + on-disk layout).

Prose spec lives in docs/contracts.md; models here are the executable version of it.
A contract change is a PR that touches this module, docs/contracts.md and tests/fixtures together.

Read/write helpers only move models to and from disk. Stage cores take and return the models and
never call them; the CLI wrapper of a stage does.
"""

import csv
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Seam 1 -> 2: the raw recording ------------------------------------------------------------

_TOL_S = 1e-6  # slack when comparing box edges with the recording edges
_TOL_HZ = 1.0


class Box(_Contract):
    """Ground-truth box: where a signal sits in a recording. An item of `labels.boxes`."""

    t_start: float = Field(ge=0, description="s from recording start")
    t_end: float = Field(ge=0, description="s from recording start")
    f_low: float = Field(gt=0, description="Hz, absolute")
    f_high: float = Field(gt=0, description="Hz, absolute")
    model: str = Field(description="drone model of this signal")
    source_record: str = Field(description="record_id the signal was taken from")
    gt_track_id: int = Field(ge=0, description="0 for a real single-drone recording")

    @model_validator(mode="after")
    def _box_is_ordered(self) -> Self:
        if self.t_end < self.t_start:
            raise ValueError(f"t_end {self.t_end} < t_start {self.t_start}")
        if self.f_high <= self.f_low:
            raise ValueError(f"f_high {self.f_high} <= f_low {self.f_low}")
        return self


class Labels(_Contract):
    model: str | None = Field(
        description="drone model of the whole recording; null for an empty scene or a mixed one"
    )
    device: str | None = Field(default=None, description="physical unit id; null for all RFUAV")
    boxes: list[Box] = Field(default_factory=list, description="empty if no boxes were drawn")
    sources: list[str] = Field(default_factory=list, description="generator only")
    mix: dict[str, float] = Field(default_factory=dict, description="generator only")


class RawMeta(_Contract):
    """Metadata of one recording. `data/raw/<record_id>.json`; the IQ is in `<record_id>.npy`."""

    record_id: str
    source: Literal["rfuav", "dronedetect", "synthetic"]
    receiver: Literal["usrp", "bladerf", "mixed"]
    sample_rate: float = Field(gt=0, description="Hz, the dataset's own rate")
    center_freq: float = Field(gt=0, description="Hz, centre of the recorded band")
    duration: float = Field(gt=0, description="s")
    snr_db: float | None = None
    interference: Literal["none", "bt", "wifi", "bt+wifi"] | None = None
    session_id: str = Field(description="equals record_id when the dataset does not cut captures")
    split: Literal["train", "val", "test"] = Field(description="assigned per session")
    labels: Labels

    @model_validator(mode="after")
    def _boxes_lie_inside_the_recording(self) -> Self:
        lo = self.center_freq - self.sample_rate / 2
        hi = self.center_freq + self.sample_rate / 2
        for b in self.labels.boxes:
            if b.t_end > self.duration + _TOL_S:
                raise ValueError(f"{self.record_id}: box ends at {b.t_end} s > {self.duration} s")
            if b.f_low < lo - _TOL_HZ or b.f_high > hi + _TOL_HZ:
                raise ValueError(f"{self.record_id}: box [{b.f_low}, {b.f_high}] Hz outside band")
        return self


def write_raw_meta(path: Path, meta: RawMeta) -> None:
    path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def read_raw_meta(path: Path) -> RawMeta:
    return RawMeta.model_validate_json(path.read_text(encoding="utf-8"))


def raw_iq_path(data_dir: Path, record_id: str) -> Path:
    """Path to data/raw/<record_id>.npy."""
    return Path(data_dir) / "raw" / f"{record_id}.npy"


def _check_iq(iq: np.ndarray) -> None:
    if iq.dtype != np.complex64:
        raise ValueError(f"raw IQ must be complex64, got {iq.dtype}")
    if iq.ndim != 1:
        raise ValueError(f"raw IQ must be 1-D (N,), got shape {iq.shape}")


def write_raw_iq(path: Path, iq: np.ndarray) -> None:
    """Write one recording's raw IQ samples as a NumPy file."""
    _check_iq(iq)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, iq, allow_pickle=False)


def read_raw_iq(path: Path, mmap: bool = False) -> np.ndarray:
    """Read raw IQ samples, optionally using memory mapping."""
    iq = np.load(
        Path(path),
        mmap_mode="r" if mmap else None,
        allow_pickle=False,
    )
    _check_iq(iq)
    return iq


# --- Seam 2 -> 3: spectrogram frames -----------------------------------------------------------


class FramesMeta(_Contract):
    """STFT settings of one recording. `data/frames/<record_id>/meta.json`."""

    n_fft: int = Field(gt=0)
    hop_length: int = Field(gt=0)
    window: str = Field(description="e.g. 'hann'")
    scale: Literal["dB"]
    vmin: float = Field(description="global, the same for all recordings")
    vmax: float = Field(description="global, the same for all recordings")
    freq_min: float = Field(gt=0, description="Hz, absolute, bottom row of the frame")
    freq_max: float = Field(gt=0, description="Hz, absolute, top row of the frame")
    frame_duration: float = Field(gt=0, description="s")
    frame_overlap: float = Field(ge=0, description="s")
    n_frames: int = Field(ge=1)

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> Self:
        if self.vmax <= self.vmin:
            raise ValueError(f"vmax {self.vmax} <= vmin {self.vmin}")
        if self.freq_max <= self.freq_min:
            raise ValueError(f"freq_max {self.freq_max} <= freq_min {self.freq_min}")
        if self.frame_overlap >= self.frame_duration:
            raise ValueError("frame_overlap must be shorter than frame_duration")
        return self


def frame_path(frames_dir: Path, record_id: str, frame_idx: int) -> Path:
    """`<frames_dir>/<record_id>/<frame_idx:06d>.png`: the one place that builds this name."""
    return frames_dir / record_id / f"{frame_idx:06d}.png"


def write_frames_meta(path: Path, meta: FramesMeta) -> None:
    path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def read_frames_meta(path: Path) -> FramesMeta:
    return FramesMeta.model_validate_json(path.read_text(encoding="utf-8"))


# --- Seam 3 -> 4: detections -------------------------------------------------------------------


class Detection(_Contract):
    """One box the detector found. A row of `data/detections/<record_id>.csv`."""

    record_id: str
    frame_idx: int = Field(ge=0, description="frame number within the recording, from 0")
    t_start: float = Field(ge=0, description="s from recording start")
    t_end: float = Field(ge=0, description="s from recording start")
    f_low: float = Field(gt=0, description="Hz, absolute")
    f_high: float = Field(gt=0, description="Hz, absolute")
    x: float = Field(description="px, top-left corner of the box on the frame")
    y: float = Field(description="px, top-left corner of the box on the frame")
    w: float = Field(gt=0, description="px")
    h: float = Field(gt=0, description="px")
    confidence: float = Field(ge=0, le=1, description="the oracle backend writes 1.0")
    class_id: int = Field(default=0, ge=0, description="0 = 'a signal' if the type is not named")

    @model_validator(mode="after")
    def _box_is_ordered(self) -> Self:
        if self.t_end < self.t_start:
            raise ValueError(f"t_end {self.t_end} < t_start {self.t_start}")
        if self.f_high <= self.f_low:
            raise ValueError(f"f_high {self.f_high} <= f_low {self.f_low}")
        return self


DETECTION_COLUMNS = tuple(Detection.model_fields)


def write_detections(path: Path, detections: list[Detection]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        writer.writerows(d.model_dump() for d in detections)


def read_detections(path: Path) -> list[Detection]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != DETECTION_COLUMNS:
            raise ValueError(f"{path}: header {reader.fieldnames}, expected {DETECTION_COLUMNS}")
        return [Detection.model_validate(row) for row in reader]


# --- Seam 4 -> 5: tracks -----------------------------------------------------------------------


class Track(_Contract):
    """Detections chained into one transmitter. An item of `data/tracks/<record_id>.json`."""

    track_id: int = Field(ge=0)
    record_id: str
    t_start: float = Field(ge=0, description="s from recording start")
    t_end: float = Field(ge=0, description="s from recording start")
    n_frames: int = Field(ge=1)
    gaps: int = Field(ge=0, description="frames missing inside the track")
    detections: list[Detection] = Field(min_length=1, description="sorted by t_start")

    @model_validator(mode="after")
    def _detections_fit_the_track(self) -> Self:
        if any(d.record_id != self.record_id for d in self.detections):
            raise ValueError(f"track {self.track_id}: detection from another record_id")
        starts = [d.t_start for d in self.detections]
        if starts != sorted(starts):
            raise ValueError(f"track {self.track_id}: detections not sorted by t_start")
        if self.t_start > starts[0] or self.t_end < max(d.t_end for d in self.detections):
            raise ValueError(f"track {self.track_id}: [t_start, t_end] misses a detection")
        return self


# --- Seams 5 -> 6 and 1 -> 6: results ----------------------------------------------------------


class Vote(_Contract):
    """One answer of the classifier for one detection of a track."""

    det_idx: int = Field(ge=0, description="index into the track's `detections`")
    frame_idx: int = Field(ge=0)
    type_pred: str
    type_conf: float = Field(ge=0, le=1)


class TrackResult(_Contract):
    """Final answer for one track. An item of `data/results/<record_id>.json`.

    Stage 5 fills `type_*` and `votes`; stage 6 fills `device_*`. With
    `fingerprint_level = "model"`, `device_pred` holds a model name.
    """

    track_id: int = Field(ge=0)
    type_pred: str
    type_conf: float = Field(ge=0, le=1)
    votes: list[Vote] = Field(min_length=1, description="one per detection; the baseline uses it")
    fingerprint_level: Literal["model", "device"] = "model"
    device_pred: str | None = None
    device_conf: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _one_vote_per_detection(self) -> Self:
        idx = [v.det_idx for v in self.votes]
        if len(set(idx)) != len(idx):
            raise ValueError(f"track {self.track_id}: two votes for one detection")
        return self


# --- JSON helpers ------------------------------------------------------------------------------

_TRACKS = TypeAdapter(list[Track])
_RESULTS = TypeAdapter(list[TrackResult])


def write_tracks(path: Path, tracks: list[Track]) -> None:
    path.write_bytes(_TRACKS.dump_json(tracks, indent=2))


def read_tracks(path: Path) -> list[Track]:
    return _TRACKS.validate_json(path.read_bytes())


def write_results(path: Path, results: list[TrackResult]) -> None:
    path.write_bytes(_RESULTS.dump_json(results, indent=2))


def read_results(path: Path) -> list[TrackResult]:
    return _RESULTS.validate_json(path.read_bytes())
