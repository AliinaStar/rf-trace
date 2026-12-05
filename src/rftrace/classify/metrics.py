"""Stage 5 metrics: `acc_frame`, `acc_vote`, `acc_lstm`, `gain_pp` and the diagnostics.

docs/experiments/README.md: `acc_frame` is per detection (from `votes`), `acc_vote` per track
from the majority of its `votes`, `acc_lstm` per track from `type_pred` of an `lstm` run,
`gain_pp` = best track accuracy - `acc_frame` in percentage points. The frame CNN votes in both
backends, so an `lstm` run reports all three; in a `vote` run `type_pred` is that majority.
Diagnostics for classifiers: confusion matrix, accuracy per class, macro-F1, each per SNR level
where SNR is known. Pure functions; no torch, no disk.

The true model of a track is its recording's `labels.model` (oracle detections of a real
single-drone recording). Matching YOLO boxes to true boxes comes with the YOLO backend.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rftrace.classify.vote import majority
from rftrace.contracts import TrackResult

BACKENDS = ("vote", "lstm")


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


def _vote_pairs(tracks: Iterable[ScoredTrack]) -> tuple[list[str], list[str]]:
    pairs = [(t.truth, majority(t.result.votes)[0]) for t in tracks]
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
    """Correct tracks / all tracks, each named by the majority of its votes."""
    return accuracy(*_vote_pairs(tracks))


def acc_lstm(tracks: Sequence[ScoredTrack]) -> float:
    """Correct tracks / all tracks, each named by its `type_pred` (the LSTM's answer)."""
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


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"unknown stage 5 backend {backend!r}, expected one of {BACKENDS}")


def main_metrics(
    tracks: Sequence[ScoredTrack], backend: str = "vote"
) -> dict[str, float | dict[int | float, float]]:
    """The journal metrics of a run (`acc_lstm` too for `lstm`), plus `_by_snr` maps when any
    SNR is known."""
    _check_backend(backend)
    if not tracks:
        raise ValueError("no tracks to score")

    def scores(ts: Sequence[ScoredTrack]) -> dict[str, float]:
        out = {"acc_frame": acc_frame(ts), "acc_vote": acc_vote(ts)}
        if backend == "lstm":
            out["acc_lstm"] = acc_lstm(ts)
        best = max(v for k, v in out.items() if k != "acc_frame")
        return {**out, "gain_pp": (best - out["acc_frame"]) * 100}

    main = scores(tracks)
    out: dict[str, float | dict[int | float, float]] = dict(main)
    groups = {snr: scores(ts) for snr, ts in by_snr(tracks).items()}
    if groups:
        for name in main:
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


def diagnostics(
    tracks: Sequence[ScoredTrack], classes: Sequence[str], backend: str = "vote"
) -> dict:
    """Required stage 5 diagnostics per detection, per track by vote (and by the LSTM for
    `lstm`), overall and per SNR level."""
    _check_backend(backend)

    def both(ts: Sequence[ScoredTrack]) -> dict:
        out = {
            "frame": class_report(*_frame_pairs(ts), classes),
            "vote": class_report(*_vote_pairs(ts), classes),
        }
        if backend == "lstm":
            out["lstm"] = class_report(*_track_pairs(ts), classes)
        return out

    return {
        "n_tracks": len(tracks),
        "n_detections": sum(len(t.result.votes) for t in tracks),
        "n_records": len({t.record_id for t in tracks}),
        **both(tracks),
        "by_snr": {str(snr): both(ts) for snr, ts in by_snr(tracks).items()},
    }
