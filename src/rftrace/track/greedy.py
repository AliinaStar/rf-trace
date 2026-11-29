"""Greedy tracker: chain detections by nearest centre frequency, frame by frame.

Rules (docs/contracts.md, seam 4 -> 5: one chain per transmitter, several boxes per frame):
- Detections are taken in time order: by `frame_idx`, then `t_start`, then centre frequency.
- A track is open while it has missed at most `max_gap` frames: with its last frame L, it may take
  detections from frame F if `F - L - 1 <= max_gap`.
- The distance from a detection to an open track is the smallest gap between its box centre and
  the centres of the track's detections in the track's last frame.
- Each detection joins the nearest open track within `max_df` Hz (ties: the lower `track_id`).
  A track may take several detections of one frame: a bursting transmitter sends several bursts
  inside one 10 ms frame, and each burst is its own box.
- Detections of one frame that join no track are grouped among themselves: sorted by centre, a
  detection within `max_df` of the previous one joins its group. Each group starts one track.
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
    def last_frame(self) -> int:
        return self.detections[-1].frame_idx

    def last_centres(self) -> list[float]:
        """Centres of the detections in the track's last frame."""
        last = self.last_frame
        return [_centre(d) for d in self.detections if d.frame_idx == last]


def _to_track(t: _Open) -> Track:
    dets = sorted(t.detections, key=lambda d: (d.t_start, d.frame_idx))
    frames = {d.frame_idx for d in t.detections}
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


def _nearest(c: float, live: list[_Open], refs: dict[int, list[float]], max_df: float):
    """The live track nearest to centre `c` within `max_df`, or None."""
    best: tuple[float, int] | None = None
    for t in live:
        df = min(abs(c - r) for r in refs[t.track_id])
        if df <= max_df and (best is None or (df, t.track_id) < best):
            best = (df, t.track_id)
    return None if best is None else best[1]


def _groups(dets: list[Detection], max_df: float) -> list[list[Detection]]:
    """Unmatched detections of one frame, grouped by centre; groups in input order."""
    by_centre = sorted(range(len(dets)), key=lambda i: _centre(dets[i]))
    groups: list[list[int]] = []
    for i in by_centre:
        if groups and _centre(dets[i]) - _centre(dets[groups[-1][-1]]) <= max_df:
            groups[-1].append(i)
        else:
            groups.append([i])
    groups.sort(key=min)  # a group starts its track where its first detection is in time order
    return [[dets[i] for i in sorted(g)] for g in groups]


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
        live = [t for t in live if frame_idx - t.last_frame - 1 <= cfg.max_gap]
        # Distances use the tracks as they were before this frame, so the order of the
        # detections inside the frame does not change where they go.
        refs = {t.track_id: t.last_centres() for t in live}
        by_id = {t.track_id: t for t in live}
        joined: list[tuple[int, Detection]] = []
        unmatched: list[Detection] = []
        for d in frame_dets:
            track_id = _nearest(_centre(d), live, refs, cfg.max_df)
            if track_id is None:
                unmatched.append(d)
            else:
                joined.append((track_id, d))
        for track_id, d in joined:
            by_id[track_id].detections.append(d)
        for g in _groups(unmatched, cfg.max_df):
            new = _Open(track_id=len(tracks), detections=g)
            tracks.append(new)
            live.append(new)
    return [_to_track(t) for t in tracks]
