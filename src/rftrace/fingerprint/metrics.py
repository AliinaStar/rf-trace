"""Stage 6 metrics: `acc_fp` and the required diagnostics. Pure; no torch, no disk.

docs/experiments/README.md: `acc_fp` = correct tracks / all tracks, the track's `device_pred`
against its recording's `labels.model` (at `fingerprint_level: model`). Diagnostics for
classifiers: confusion matrix, accuracy per class, macro-F1, each per SNR level where SNR is
known. They are given per track and, when the piece answers are at hand, per piece (each piece
judged alone, like stage 5's `acc_frame`). Every report says what it is: a model-level
fingerprint baseline, not a device fingerprint (D2).
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rftrace.classify.metrics import accuracy, class_report, snr_key
from rftrace.contracts import TrackResult

LABEL = "model-level fingerprint baseline"


@dataclass(frozen=True)
class ScoredTrack:
    """One track's stage 6 answer next to the truth; `pieces` are the per-piece answers, if
    known (empty when only results/ is read)."""

    record_id: str
    result: TrackResult
    truth: str
    snr_db: float | None = None
    pieces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.result.device_pred is None:
            raise ValueError(f"{self.record_id} track {self.result.track_id}: no device_pred")


def acc_fp(tracks: Sequence[ScoredTrack]) -> float:
    """Correct tracks / all tracks."""
    return accuracy([t.truth for t in tracks], [t.result.device_pred for t in tracks])


def by_snr(tracks: Sequence[ScoredTrack]) -> dict[int | float, list[ScoredTrack]]:
    groups: dict[int | float, list[ScoredTrack]] = defaultdict(list)
    for t in tracks:
        if t.snr_db is not None:
            groups[snr_key(t.snr_db)].append(t)
    return dict(sorted(groups.items()))


def main_metrics(tracks: Sequence[ScoredTrack]) -> dict[str, float | dict[int | float, float]]:
    """`acc_fp`, plus `acc_fp_by_snr` when any SNR is known."""
    if not tracks:
        raise ValueError("no tracks to score")
    out: dict[str, float | dict[int | float, float]] = {"acc_fp": acc_fp(tracks)}
    groups = by_snr(tracks)
    if groups:
        out["acc_fp_by_snr"] = {snr: acc_fp(ts) for snr, ts in groups.items()}
    return out


def _reports(tracks: Sequence[ScoredTrack], classes: Sequence[str]) -> dict:
    track = class_report(
        [t.truth for t in tracks], [t.result.device_pred or "" for t in tracks], classes
    )
    truths = [t.truth for t in tracks for _ in t.pieces]
    piece = class_report(truths, [p for t in tracks for p in t.pieces], classes) if truths else None
    return {"track": track, "piece": piece}


def diagnostics(tracks: Sequence[ScoredTrack], classes: Sequence[str]) -> dict:
    """Required stage 6 diagnostics per track and per piece, overall and per SNR level."""
    return {
        "label": LABEL,
        "n_tracks": len(tracks),
        "n_pieces": sum(len(t.pieces) for t in tracks),
        "n_records": len({t.record_id for t in tracks}),
        **_reports(tracks, classes),
        "by_snr": {str(snr): _reports(ts, classes) for snr, ts in by_snr(tracks).items()},
    }
