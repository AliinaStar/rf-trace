"""Stage 1: RFUAV recordings into the raw format (docs/contracts.md, seam 1 -> 2).

`list_jobs` turns the subset config (configs/data_rfuav_subset.yaml) into one job per slice,
`build_raw_record` is the pure core (IQ + xml settings -> IQ and `RawMeta`, no disk access), and
`convert` runs the jobs: fetch an archive, write `data/raw/<record_id>.npy` and `.json`, delete the
extracted source files. A record whose `.json` and `.npy` both exist is skipped, so a second run
writes nothing; the `.json` is written last, so an interrupted run redoes its last record, and a
folder that has only the `.json` (from the `rftrace-raw` dataset, D11) gets its IQ written.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np

from rftrace.contracts import Labels, RawMeta, raw_iq_path, write_raw_iq, write_raw_meta
from rftrace.io.boxes import threshold_boxes
from rftrace.runtime import smoke_records

if TYPE_CHECKING:
    from rftrace.config import ThresholdSettings

# fetch(source, revision, archive, members, dest): make `dest/<member>` exist for every member.
Fetch = Callable[[str, str, str, list[str], Path], None]


@dataclass(frozen=True)
class SliceJob:
    """One slice of one pack: what to read and how to label it."""

    record_id: str
    session_id: str
    model: str
    split: str
    archive: str
    xml_member: str
    iq_member: str
    t_range: tuple[float, float] | None  # seconds from the slice start; None = the whole slice


def list_jobs(subset: Mapping) -> list[SliceJob]:
    """One job per slice of the subset config.

    record_id = `<session_id>-<pack>-<start>`: packs of one remote control share a session_id
    (in_session models), so the session alone does not name a slice.
    """
    slice_s = float(subset["slice_s"])
    jobs: list[SliceJob] = []
    for model in subset["models"]:
        for session in model["sessions"]:
            pack = session["pack"]
            pack_name = PurePosixPath(pack).name
            for sl in session["slices"]:
                start = int(sl["start"])
                t = sl.get("t")
                jobs.append(
                    SliceJob(
                        record_id=f"{session['session_id']}-{pack_name}-{start:02d}",
                        session_id=session["session_id"],
                        model=model["model"],
                        split=sl["split"],
                        archive=model["archive"],
                        xml_member=session["xml"],
                        iq_member=f"{pack}_{start}-{start + slice_s:g}s.iq",
                        t_range=(float(t[0]), float(t[1])) if t else None,
                    )
                )
    seen: set[str] = set()
    for job in jobs:
        if job.record_id in seen:
            raise ValueError(f"subset config names record_id {job.record_id} twice")
        seen.add(job.record_id)
    return jobs


def parse_xml(data: bytes) -> dict[str, str]:
    """The settings xml of a pack: `{tag: text}` of the root's children."""
    return {el.tag: (el.text or "").strip() for el in ET.fromstring(data)}


def _number(xml: Mapping[str, str], tag: str) -> float:
    try:
        return float(xml[tag])
    except KeyError:
        raise ValueError(f"xml has no {tag}") from None
    except ValueError:
        raise ValueError(f"xml {tag} is not a number: {xml[tag]!r}") from None


def _snr_db(xml: Mapping[str, str]) -> float | None:
    try:
        return float(xml["ReferenceSNRLevel"])
    except (KeyError, ValueError):
        return None


def build_raw_record(
    iq: np.ndarray,
    xml: Mapping[str, str],
    *,
    record_id: str,
    session_id: str,
    split: str,
    model: str,
    threshold: ThresholdSettings,
    t_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, RawMeta]:
    """The IQ to store (the `t_range` part of `iq`, a view) and its `RawMeta`, boxes included."""
    if iq.dtype != np.complex64 or iq.ndim != 1:
        raise ValueError(f"{record_id}: IQ must be 1-D complex64, got {iq.dtype} {iq.shape}")
    fs = _number(xml, "SampleRate")
    fc = _number(xml, "CenterFrequency")
    if t_range is not None:
        start, stop = (int(round(t * fs)) for t in t_range)
        iq = iq[start : min(stop, len(iq))]
    if len(iq) == 0:
        raise ValueError(f"{record_id}: no samples in the slice")
    boxes = threshold_boxes(iq, fs, fc, threshold, model=model, source_record=record_id)
    meta = RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=fs,
        center_freq=fc,
        duration=len(iq) / fs,
        snr_db=_snr_db(xml),
        session_id=session_id,
        split=split,
        labels=Labels(model=model, device=None, boxes=boxes),
    )
    return iq, meta


def _convert_one(job: SliceJob, src: Path, threshold: ThresholdSettings, data_dir: Path) -> None:
    xml = parse_xml((src / job.xml_member).read_bytes())
    iq = np.memmap(src / job.iq_member, dtype=np.complex64, mode="r")
    iq, meta = build_raw_record(
        iq,
        xml,
        record_id=job.record_id,
        session_id=job.session_id,
        split=job.split,
        model=job.model,
        threshold=threshold,
        t_range=job.t_range,
    )
    write_raw_iq(raw_iq_path(data_dir, job.record_id), iq)
    write_raw_meta(data_dir / "raw" / f"{job.record_id}.json", meta)  # last: marks the record done


def _is_done(data_dir: Path, record_id: str) -> bool:
    """Both files are there. The `.json` alone is not enough: `rftrace-raw` keeps only the
    `.json` (the IQ is a cache, D11), so a folder filled from it has meta but no IQ to read."""
    meta = data_dir / "raw" / f"{record_id}.json"
    return meta.exists() and raw_iq_path(data_dir, record_id).exists()


def _chosen(subset: Mapping, job_ids: list[str], smoke: bool) -> set[str]:
    """The records to convert: all, or with `smoke` the `smoke_records` of the subset config.

    Without that list, smoke falls back to the first ids of `runtime.smoke_records`.
    """
    listed = subset.get("smoke_records")
    if smoke and listed:
        unknown = sorted(set(listed) - set(job_ids))
        if unknown:
            raise ValueError(f"smoke_records not in the subset: {unknown}")
        return set(listed)
    return set(smoke_records(job_ids, smoke))


def convert(
    subset: Mapping,
    threshold: ThresholdSettings,
    data_dir: Path,
    *,
    smoke: bool,
    fetch: Fetch,
) -> dict[str, int]:
    """Write `data_dir/raw/` for the subset; returns the counts of records, written and skipped."""
    data_dir = Path(data_dir)
    jobs = list_jobs(subset)
    chosen = _chosen(subset, [j.record_id for j in jobs], smoke)
    jobs = [j for j in jobs if j.record_id in chosen]
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not _is_done(data_dir, j.record_id)]

    by_archive: dict[str, list[SliceJob]] = defaultdict(list)
    for job in pending:
        by_archive[job.archive].append(job)
    src = data_dir / "rfuav_src"
    for archive, group in by_archive.items():
        members = sorted({m for j in group for m in (j.xml_member, j.iq_member)})
        fetch(str(subset["source"]), str(subset["revision"]), archive, members, src)
        try:
            for job in group:
                _convert_one(job, src, threshold, data_dir)
        finally:  # keep the disk free: the raw .npy is the only copy we keep
            for member in members:
                try:
                    (src / member).unlink(missing_ok=True)
                except OSError as exc:
                    print(f"could not delete {src / member}: {exc}")
    return {"records": len(jobs), "written": len(pending), "skipped": len(jobs) - len(pending)}
