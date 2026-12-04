"""Features tracker (#17): chain detections by frequency, bandwidth, burst duration and period.

Greedy (`greedy.py`) splits a hopping link: its bursts jump further than `max_df`, and several
bursts of one link fall in one 10 ms frame at different frequencies. Here a jump costs at most
`w_freq`, and how the burst looks (bandwidth, duration) and when it comes (period) decide.

Rules:
- Detections are taken one by one in time order: `t_start`, then `frame_idx`, centre, `f_low`,
  `f_high`, `t_end`; so the answer does not depend on the input order, and a burst can join a
  track that an earlier burst of the same frame started.
- A track is open while it has missed at most `max_gap` frames: with its latest frame L, a
  detection of frame F may join it if `F - L - 1 <= max_gap`.
- The cost of a detection d for an open track T, over T's last `history` detections:
  `w_freq * min(df / max_df, 1)`, df the distance from d's centre to the nearest of their centres;
  `+ w_bw * |ln(bw_d / median bw)|` and `+ w_dur * |ln(dur_d / median dur)|`;
  `+ w_period * |ln(dt / median dt_T)|`, dt from T's latest start to d's start and dt_T between
  consecutive starts of T, once T has at least `MIN_FOR_PERIOD` detections (0 before).
  Durations and intervals are floored at `MIN_TIME`.
- d joins the open track of lowest cost (ties: the lower `track_id`) if that cost is at most
  `max_cost`; otherwise it starts a new track. `track_id` counts from 0 in start order.

What it follows is one **link**: a drone's wideband video and its narrow hopping control link
differ in bandwidth and become two tracks, while the truth (`gt_track_id`) is one per drone.
Merging the links of one drone is not in #17. Two links that look alike on separate fixed channels
can merge if one starts while the other is open (a jump costs only `w_freq`).
"""

from dataclasses import dataclass, field
from math import log
from statistics import median

from rftrace.config import TrackSettings
from rftrace.contracts import Detection, Track
from rftrace.track.common import centre, to_track

MIN_TIME = 1e-6  # s
MIN_FOR_PERIOD = 3  # detections a track needs before its period counts


@dataclass
class _Open:
    track_id: int
    detections: list[Detection] = field(default_factory=list)
    last_frame: int = 0

    def add(self, d: Detection) -> None:
        self.detections.append(d)
        self.last_frame = max(self.last_frame, d.frame_idx)


def _bw(d: Detection) -> float:
    return d.f_high - d.f_low


def _dur(d: Detection) -> float:
    return max(d.t_end - d.t_start, MIN_TIME)


def cost(d: Detection, recent: list[Detection], max_df: float, cfg: TrackSettings) -> float:
    """Association cost of `d` for a track whose last detections are `recent` (time order)."""
    w = cfg.features
    assert w is not None
    df = min(abs(centre(d) - centre(r)) for r in recent)
    total = w.w_freq * min(df / max_df, 1.0)
    total += w.w_bw * abs(log(_bw(d) / median(_bw(r) for r in recent)))
    total += w.w_dur * abs(log(_dur(d) / median(_dur(r) for r in recent)))
    if len(recent) >= MIN_FOR_PERIOD and w.w_period > 0:
        starts = [r.t_start for r in recent]
        steps = [max(b - a, MIN_TIME) for a, b in zip(starts, starts[1:], strict=False)]
        dt = max(d.t_start - starts[-1], MIN_TIME)
        total += w.w_period * abs(log(dt / median(steps)))
    return total


def track(detections: list[Detection], cfg: TrackSettings) -> list[Track]:
    """Chain one record's detections into tracks; see the module docstring for the rules."""
    if cfg.method != "features" or cfg.features is None:
        raise ValueError(f"the features tracker needs method features, got {cfg.method}")
    if not detections:
        return []
    records = {d.record_id for d in detections}
    if len(records) > 1:
        raise ValueError(f"detections from more than one record: {sorted(records)}")

    ordered = sorted(
        detections,
        key=lambda d: (d.t_start, d.frame_idx, centre(d), d.f_low, d.f_high, d.t_end),
    )
    history = cfg.features.history
    tracks: list[_Open] = []
    live: list[_Open] = []  # a track that closed never reopens
    for d in ordered:
        live = [t for t in live if d.frame_idx - t.last_frame - 1 <= cfg.max_gap]
        best: tuple[float, int] | None = None
        for t in live:
            c = cost(d, t.detections[-history:], cfg.max_df, cfg)
            if c <= cfg.features.max_cost and (best is None or (c, t.track_id) < best):
                best = (c, t.track_id)
        if best is None:
            new = _Open(track_id=len(tracks), last_frame=d.frame_idx)
            new.add(d)
            tracks.append(new)
            live.append(new)
        else:
            next(t for t in live if t.track_id == best[1]).add(d)
    return [to_track(t.track_id, t.detections) for t in tracks]
