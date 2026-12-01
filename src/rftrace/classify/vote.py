"""The `vote` backend: one vote per detection, the majority names the track (D9).

Pure over contract models; no torch.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from rftrace.contracts import Track, TrackResult, Vote


def votes_from_probs(track: Track, probs: np.ndarray, classes: Sequence[str]) -> list[Vote]:
    """One `Vote` per detection of `track` from the CNN's class probabilities.

    `probs[i]` belongs to `track.detections[i]` (det_idx = i). Ties inside one row go to the
    first class in `classes` order (np.argmax), which is sorted, so the result is deterministic.
    """
    if probs.shape != (len(track.detections), len(classes)):
        raise ValueError(
            f"track {track.track_id}: probs shape {probs.shape},"
            f" expected ({len(track.detections)}, {len(classes)})"
        )
    votes = []
    for i, (det, row) in enumerate(zip(track.detections, probs, strict=True)):
        k = int(np.argmax(row))
        conf = float(np.clip(row[k], 0.0, 1.0))
        votes.append(Vote(det_idx=i, frame_idx=det.frame_idx, type_pred=classes[k], type_conf=conf))
    return votes


def majority(votes: Sequence[Vote]) -> tuple[str, float]:
    """The winning model and its share of the votes.

    Most votes wins; on a tie the higher mean `type_conf` of the tied models wins; if that ties
    too, the model name that sorts first wins, so the answer never depends on vote order.
    """
    if not votes:
        raise ValueError("no votes")
    confs: dict[str, list[float]] = defaultdict(list)
    for v in votes:
        confs[v.type_pred].append(v.type_conf)
    winner = min(confs, key=lambda m: (-len(confs[m]), -float(np.mean(confs[m])), m))
    return winner, len(confs[winner]) / len(votes)


def vote_track(track: Track, votes: list[Vote]) -> TrackResult:
    """`TrackResult` of the `vote` backend; `device_*` are left for stage 6."""
    if len(votes) != len(track.detections):
        raise ValueError(
            f"track {track.track_id}: {len(votes)} votes for {len(track.detections)} detections"
        )
    type_pred, type_conf = majority(votes)
    return TrackResult(
        track_id=track.track_id,
        type_pred=type_pred,
        type_conf=type_conf,
        votes=votes,
        fingerprint_level="model",
    )
