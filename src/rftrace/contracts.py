"""Data contracts between pipeline stages (pydantic models + on-disk layout).

Prose spec lives in docs/contracts.md; models here are the executable version of it.
A contract change is a PR that touches this module, docs/contracts.md and tests/fixtures together.

Read/write helpers only move models to and from disk. Stage cores take and return the models and
never call them; the CLI wrapper of a stage does.
"""

import csv
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Seam 3 -> 4: detections -------------------------------------------------------------------


class Detection(_Contract):
    """One box the detector found. A row of `data/detections/<record_id>.csv`."""

    record_id: str
    frame_idx: int = Field(ge=0, description="frame number within the recording, from 0")
    t_start: float = Field(ge=0, description="s from recording start")
    t_end: float = Field(ge=0, description="s from recording start")
    f_low: float = Field(gt=0, description="Hz, absolute")
    f_high: float = Field(gt=0, description="Hz, absolute")
    x: float = Field(description="px on the frame, for drawing and crops only")
    y: float = Field(description="px on the frame, for drawing and crops only")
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
    """One answer of the frame classifier. (D9): one vote per frame or per detection."""

    frame_idx: int = Field(ge=0)
    type_pred: str
    type_conf: float = Field(ge=0, le=1)


class TrackResult(_Contract):
    """Final answer for one track. An item of `data/results/<record_id>.json`.

    Stage 5 fills `type_*` and `frame_votes`; stage 6 fills `device_*`. With
    `fingerprint_level = "model"`, `device_pred` holds a model name (D2).
    """

    track_id: int = Field(ge=0)
    type_pred: str
    type_conf: float = Field(ge=0, le=1)
    frame_votes: list[Vote] = Field(min_length=1, description="acc_frame is computed from it")
    fingerprint_level: Literal["model", "device"] = "model"
    device_pred: str | None = None
    device_conf: float | None = Field(default=None, ge=0, le=1)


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
