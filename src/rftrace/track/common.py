"""What every stage 4 tracker shares: box centres, building a `Track`, the gap filter. Pure."""

from collections.abc import Sequence

from rftrace.contracts import Detection, Track


def centre(d: Detection) -> float:
    """Centre frequency of a box, Hz."""
    return (d.f_low + d.f_high) / 2


def to_track(track_id: int, detections: Sequence[Detection]) -> Track:
    """A `Track` of these detections (one record), sorted by `t_start` as the contract asks."""
    dets = sorted(detections, key=lambda d: (d.t_start, d.frame_idx))
    frames = {d.frame_idx for d in dets}
    n_frames = len(frames)
    return Track(
        track_id=track_id,
        record_id=dets[0].record_id,
        t_start=min(d.t_start for d in dets),
        t_end=max(d.t_end for d in dets),
        n_frames=n_frames,
        gaps=max(frames) - min(frames) + 1 - n_frames,
        detections=dets,
    )


def gap_share(t: Track) -> float:
    """Missing frames / all frames the track spans."""
    return t.gaps / (t.n_frames + t.gaps)


def filter_gaps(tracks: Sequence[Track], max_gap_share: float | None) -> list[Track]:
    """Tracks whose `gap_share` is at most `max_gap_share` (all of them for None).

    docs/contracts.md seam 4 -> 5: a track with big gaps may be two transmitters glued together.
    Kept tracks keep their `track_id`, so ids may skip numbers.
    """
    if max_gap_share is None:
        return list(tracks)
    return [t for t in tracks if gap_share(t) <= max_gap_share]
