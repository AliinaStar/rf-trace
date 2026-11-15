"""Greedy tracker: chain detections by nearest centre frequency, frame by frame.

Rules (docs/contracts.md, seam 4 -> 5):
- Detections are taken in time order: by `frame_idx`, then `t_start`, then centre frequency.
- A track is open while it has missed at most `max_gap` frames: with its last detection in
  frame L, it may take a detection from frame F if `F - L - 1 <= max_gap`.
- A detection may join an open track whose last box centre is within `max_df` Hz of its own.
- A track takes at most one detection per frame. Inside one frame all (track, detection) pairs
  within the limits are ranked by frequency distance and matched greedily, nearest first; a
  detection left without a track starts a new one.
- `track_id` counts from 0 in the order tracks are started, so the output is deterministic.
"""

from dataclasses import dataclass, field
from itertools import groupby

from rftrace.config import TrackSettings
from rftrace.contracts import Detection, Track


def _centre(d: Detection) -> float:
    return (d.f_low + d.f_high) / 2


@dataclass
class _Open:
    track_id: int
    detections: list[Detection] = field(default_factory=list)

    @property
    def last(self) -> Detection:
        return self.detections[-1]


def _to_track(t: _Open) -> Track:
    dets = sorted(t.detections, key=lambda d: (d.t_start, d.frame_idx))
    frames = [d.frame_idx for d in t.detections]
    n_frames = len(frames)
    return Track(
        track_id=t.track_id,
        record_id=dets[0].record_id,
        t_start=min(d.t_start for d in dets),
        t_end=max(d.t_end for d in dets),
        n_frames=n_frames,
        gaps=max(frames) - min(frames) + 1 - n_frames,
        detections=dets,
    )


def track(detections: list[Detection], cfg: TrackSettings) -> list[Track]:
    """Chain one record's detections into tracks; see the module docstring for the rules."""
    if not detections:
        return []
    records = {d.record_id for d in detections}
    if len(records) > 1:
        raise ValueError(f"detections from more than one record: {sorted(records)}")

    ordered = sorted(detections, key=lambda d: (d.frame_idx, d.t_start, _centre(d)))
    tracks: list[_Open] = []
    live: list[_Open] = []  # frames only grow, so a track that closed never reopens
    for frame_idx, group in groupby(ordered, key=lambda d: d.frame_idx):
        frame_dets = list(group)
        live = [t for t in live if frame_idx - t.last.frame_idx - 1 <= cfg.max_gap]
        centres = [_centre(d) for d in frame_dets]
        pairs = sorted(
            (df, t.track_id, i)
            for t in live
            for i, c in enumerate(centres)
            if (df := abs(c - _centre(t.last))) <= cfg.max_df
        )
        by_id = {t.track_id: t for t in live}
        taken_tracks: set[int] = set()
        taken_dets: set[int] = set()
        for _, track_id, i in pairs:
            if track_id in taken_tracks or i in taken_dets:
                continue
            by_id[track_id].detections.append(frame_dets[i])
            taken_tracks.add(track_id)
            taken_dets.add(i)
        for i, d in enumerate(frame_dets):
            if i not in taken_dets:
                new = _Open(track_id=len(tracks), detections=[d])
                tracks.append(new)
                live.append(new)
    return [_to_track(t) for t in tracks]
