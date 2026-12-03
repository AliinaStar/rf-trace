"""Stage 6 `cnn1d`: the pieces of a track vote into `device_pred` / `device_conf`.

The rule is stage 5's (`rftrace.classify.vote`): one vote per piece, most votes wins, a tie goes
to the higher mean confidence, then to the name that sorts first. `device_conf` is the winner's
share of the votes. The stage 5 fields (`type_*`, `votes`) stay as they are: `votes` holds stage
5's per-detection answers and the format has no slot for stage 6's (docs/contracts.md).
Pure over contract models; no torch, no disk.
"""

from collections.abc import Sequence

import numpy as np

from rftrace.classify.vote import majority, votes_from_probs
from rftrace.contracts import Track, TrackResult


def fill_device(
    result: TrackResult, track: Track, probs: np.ndarray, classes: Sequence[str]
) -> TrackResult:
    """`result` with `device_*` from the per-piece class probabilities of `track` (row i =
    `track.detections[i]`), at `fingerprint_level: model`."""
    if result.track_id != track.track_id:
        raise ValueError(f"result of track {result.track_id} paired with track {track.track_id}")
    device_pred, device_conf = majority(votes_from_probs(track, probs, classes))
    return TrackResult.model_validate(
        {
            **result.model_dump(),
            "fingerprint_level": "model",
            "device_pred": device_pred,
            "device_conf": device_conf,
        }
    )


def fill_record(
    results: list[TrackResult],
    tracks: list[Track],
    probs: Sequence[np.ndarray],
    classes: Sequence[str],
) -> list[TrackResult]:
    """`fill_device` for every result of one record, paired with its track by `track_id`.

    `probs[k]` belongs to `tracks[k]`. Every result needs its track; a track without a result
    (stage 5 skipped it) is ignored.
    """
    if len(probs) != len(tracks):
        raise ValueError(f"{len(probs)} probability blocks for {len(tracks)} tracks")
    by_id = {t.track_id: (t, p) for t, p in zip(tracks, probs, strict=True)}
    missing = sorted({r.track_id for r in results} - set(by_id))
    if missing:
        raise ValueError(f"results of tracks {missing} have no track")
    return [fill_device(r, *by_id[r.track_id], classes) for r in results]
