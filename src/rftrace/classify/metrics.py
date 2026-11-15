"""Stage 5 metrics: `acc_frame`, `acc_vote`, `gain_pp` and the required diagnostics.

docs/experiments/README.md: `acc_frame` is per detection (from `votes`), `acc_vote` per track,
`gain_pp` = best track accuracy - `acc_frame` in percentage points (only `vote` exists in P1).
Diagnostics for classifiers: confusion matrix, accuracy per class, macro-F1, each per SNR level
where SNR is known. Pure functions; no torch, no disk.

The true model of a track is its recording's `labels.model` (oracle detections of a real
single-drone recording). Matching YOLO boxes to true boxes comes with the YOLO backend.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rftrace.contracts import TrackResult


@dataclass(frozen=True)
class ScoredTrack:
    """One track's answer next to the truth it is scored against."""

    record_id: str
    result: TrackResult
    truth: str
    snr_db: float | None = None


def _frame_pairs(tracks: Iterable[ScoredTrack]) -> tuple[list[str], list[str]]:
    pairs = [(t.truth, v.type_pred) for t in tracks for v in t.result.votes]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _track_pairs(tracks: Iterable[ScoredTrack]) -> tuple[list[str], list[str]]:
    pairs = [(t.truth, t.result.type_pred) for t in tracks]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError(f"{len(y_true)} truths for {len(y_pred)} predictions")
    if not y_true:
        raise ValueError("nothing to score")
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def acc_frame(tracks: Sequence[ScoredTrack]) -> float:
    """Correct detections / all detections, one vote per detection."""
    return accuracy(*_frame_pairs(tracks))


def acc_vote(tracks: Sequence[ScoredTrack]) -> float:
    """Correct tracks / all tracks."""
    return accuracy(*_track_pairs(tracks))


def snr_key(snr_db: float) -> int | float:
    """`9.0` -> `9`, so `_by_snr` maps read like the docs (`{0: 0.71, 10: 0.93}`)."""
    return int(snr_db) if float(snr_db).is_integer() else float(snr_db)


def by_snr(tracks: Sequence[ScoredTrack]) -> dict[int | float, list[ScoredTrack]]:
    """Tracks grouped by their recording's SNR; tracks with unknown SNR are left out."""
    groups: dict[int | float, list[ScoredTrack]] = defaultdict(list)
    for t in tracks:
        if t.snr_db is not None:
            groups[snr_key(t.snr_db)].append(t)
    return dict(sorted(groups.items()))


def main_metrics(tracks: Sequence[ScoredTrack]) -> dict[str, float | dict[int | float, float]]:
    """The journal metrics of a `vote` run, plus `_by_snr` maps when any SNR is known."""
    if not tracks:
        raise ValueError("no tracks to score")

    def three(ts: Sequence[ScoredTrack]) -> dict[str, float]:
        frame, vote = acc_frame(ts), acc_vote(ts)
        return {"acc_frame": frame, "acc_vote": vote, "gain_pp": (vote - frame) * 100}

    out: dict[str, float | dict[int | float, float]] = dict(three(tracks))
    groups = {snr: three(ts) for snr, ts in by_snr(tracks).items()}
    if groups:
        for name in ("acc_frame", "acc_vote", "gain_pp"):
            out[f"{name}_by_snr"] = {snr: m[name] for snr, m in groups.items()}
    return out


def class_report(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict:
    """Confusion matrix (rows true, columns predicted), accuracy per class, macro-F1.

    `labels` is `classes` plus any truth or prediction outside them, sorted. Accuracy per class is
    the recall of that class (None without support); macro-F1 averages F1 over the labels that
    occur as a truth or a prediction.
    """
    labels = sorted(set(classes) | set(y_true) | set(y_pred))
    index = {name: i for i, name in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[index[t]][index[p]] += 1
    per_class: dict[str, float | None] = {}
    f1s = []
    for i, name in enumerate(labels):
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        hit = matrix[i][i]
        per_class[name] = hit / support if support else None
        if support or predicted:
            f1s.append(2 * hit / (support + predicted))
    return {
        "n": len(y_true),
        "accuracy": accuracy(y_true, y_pred) if y_true else None,
        "labels": labels,
        "confusion": matrix,
        "accuracy_per_class": per_class,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
    }


def diagnostics(tracks: Sequence[ScoredTrack], classes: Sequence[str]) -> dict:
    """Required stage 5 diagnostics for the per-detection and the per-track level, overall and
    per SNR level."""

    def both(ts: Sequence[ScoredTrack]) -> dict:
        return {
            "frame": class_report(*_frame_pairs(ts), classes),
            "vote": class_report(*_track_pairs(ts), classes),
        }

    return {
        "n_tracks": len(tracks),
        "n_detections": sum(len(t.result.votes) for t in tracks),
        "n_records": len({t.record_id for t in tracks}),
        **both(tracks),
        "by_snr": {str(snr): both(ts) for snr, ts in by_snr(tracks).items()},
    }
