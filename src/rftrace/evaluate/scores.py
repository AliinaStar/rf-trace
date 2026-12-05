"""Stage scores against the truth of `truth.py`, per record, then summed overall and per SNR.

Pure: contract models in, numbers out. Main metrics and required diagnostics per stage follow
docs/experiments/README.md ("Metrics, plainly"):

- stage 3: found, missed and false boxes, precision and recall at the written boxes;
- stage 4: `idf1` (main), MOTA, ID switches, tracks per true transmitter, track lengths;
- stage 5: `acc_frame`, `acc_vote`, `gain_pp` (main) and the classifier diagnostics, with each
  track's truth from the box matching (D10) instead of the recording's label, plus the number of
  false tracks (no matched box), which have no truth and are not scored.

Every metric that is a share is also given per SNR level (`<name>_by_snr`), for records whose SNR
is known.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields

import numpy as np
from scipy.optimize import linear_sum_assignment

from rftrace.classify.metrics import ScoredTrack, diagnostics, main_metrics, snr_key
from rftrace.contracts import Detection, Track, TrackResult
from rftrace.evaluate.truth import TruePiece, match, match_tracks, track_truth

LENGTH_BINS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # detections per track, lower edges


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


# --- stage 3: detections ---------------------------------------------------------------------


@dataclass(frozen=True)
class DetCounts:
    found: int = 0  # detections matched to a true piece
    missed: int = 0  # true pieces no detection matched
    false: int = 0  # detections that matched no true piece

    def __add__(self, other: DetCounts) -> DetCounts:
        return DetCounts(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    def report(self) -> dict:
        return {
            "found": self.found,
            "missed": self.missed,
            "false": self.false,
            "precision": _ratio(self.found, self.found + self.false),
            "recall": _ratio(self.found, self.found + self.missed),
        }


def detection_counts(detections: Sequence[Detection], pieces: Sequence[TruePiece]) -> DetCounts:
    matched = match(detections, pieces)
    found = sum(p is not None for p in matched)
    return DetCounts(found=found, missed=len(pieces) - found, false=len(detections) - found)


# --- stage 4: tracks -------------------------------------------------------------------------


@dataclass
class TrackCounts:
    n_true: int = 0  # true pieces
    n_pred: int = 0  # detections inside tracks
    idtp: int = 0  # detections whose track is the one assigned to their transmitter
    fn: int = 0  # true pieces with no detection
    fp: int = 0  # detections with no true piece
    id_switches: int = 0
    tracks_per_transmitter: list[int] = field(default_factory=list)
    track_lengths: list[int] = field(default_factory=list)

    def __add__(self, other: TrackCounts) -> TrackCounts:
        out = TrackCounts()
        for f in fields(self):
            setattr(out, f.name, getattr(self, f.name) + getattr(other, f.name))
        return out

    @property
    def idf1(self) -> float | None:
        return _ratio(2 * self.idtp, self.n_true + self.n_pred)

    @property
    def mota(self) -> float | None:
        if not self.n_true:
            return None
        return 1 - (self.fn + self.fp + self.id_switches) / self.n_true

    def report(self) -> dict:
        per_tx = Counter(self.tracks_per_transmitter)
        return {
            "idf1": self.idf1,
            "mota": self.mota,
            "id_switches": self.id_switches,
            "true_pieces": self.n_true,
            "detections_in_tracks": self.n_pred,
            "missed": self.fn,
            "false": self.fp,
            "tracks_per_true_transmitter": {str(k): v for k, v in sorted(per_tx.items())},
            "track_length_histogram": length_histogram(self.track_lengths),
        }


def length_histogram(lengths: Iterable[int]) -> dict[str, int]:
    """Tracks per length bin, `"<lo>-<hi>"` detections (the last bin open: `"1000+"`)."""
    edges = list(LENGTH_BINS)
    names = [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:], strict=False)] + [f"{edges[-1]}+"]
    counts = dict.fromkeys(names, 0)
    for n in lengths:
        i = int(np.searchsorted(edges, n, side="right")) - 1
        counts[names[max(i, 0)]] += 1
    return counts


def _pairs(tracks: Sequence[Track], pieces: Sequence[TruePiece]):
    """Detections shared by each (track_id, transmitter), and per transmitter its matched pieces
    as (frame, t_start, track_id)."""
    pairs = Counter()  # (track_id, transmitter) -> detections
    seen: dict[tuple, list[tuple[int, float, int]]] = defaultdict(list)
    for t, ms in zip(tracks, match_tracks(tracks, pieces), strict=True):
        for p in ms:
            if p is not None:
                pairs[(t.track_id, p.transmitter)] += 1
                seen[p.transmitter].append((p.det.frame_idx, p.det.t_start, t.track_id))
    return pairs, seen


def assignment(
    tracks: Sequence[Track], pieces: Sequence[TruePiece], pairs: Counter | None = None
) -> dict[tuple[str, int], tuple[int, int]]:
    """Transmitter -> (track_id, shared detections): the one-to-one pairing of tracks and true
    transmitters with the most shared detections (the IDF1 assignment). Pairs that share no
    detection are left out, so a transmitter no track found is missing."""
    if pairs is None:
        pairs, _ = _pairs(tracks, pieces)
    track_ids = sorted({t.track_id for t in tracks})
    transmitters = sorted({p.transmitter for p in pieces})
    if not track_ids or not transmitters:
        return {}
    cost = np.array([[pairs[(tid, tx)] for tx in transmitters] for tid in track_ids])
    rows, cols = linear_sum_assignment(cost, maximize=True)
    return {
        transmitters[c]: (track_ids[r], int(cost[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if cost[r, c] > 0
    }


def track_counts(tracks: Sequence[Track], pieces: Sequence[TruePiece]) -> TrackCounts:
    """Tracks of one record against its true pieces."""
    pairs, seen = _pairs(tracks, pieces)
    transmitters = sorted({p.transmitter for p in pieces})
    idtp = sum(n for _, n in assignment(tracks, pieces, pairs).values())
    switches = 0
    for hits in seen.values():
        ids = [tid for _, _, tid in sorted(hits)]
        switches += sum(a != b for a, b in zip(ids, ids[1:], strict=False))
    n_matched = sum(pairs.values())
    n_pred = sum(len(t.detections) for t in tracks)
    return TrackCounts(
        n_true=len(pieces),
        n_pred=n_pred,
        idtp=idtp,
        fn=len(pieces) - n_matched,
        fp=n_pred - n_matched,
        id_switches=switches,
        tracks_per_transmitter=[
            len({tid for _, _, tid in seen.get(tx, [])}) for tx in transmitters
        ],
        track_lengths=[len(t.detections) for t in tracks],
    )


# --- stage 5: track answers ------------------------------------------------------------------


def scored_tracks(
    record_id: str,
    tracks: Sequence[Track],
    results: Sequence[TrackResult],
    pieces: Sequence[TruePiece],
    snr_db: float | None,
) -> tuple[list[ScoredTrack], int]:
    """Stage 5 results with their true model (D10), and the number of false tracks."""
    by_id = {r.track_id: r for r in results}
    missing = sorted({t.track_id for t in tracks} - set(by_id))
    if missing:
        raise ValueError(f"{record_id}: no result for tracks {missing}")
    scored, false_tracks = [], 0
    for t, ms in zip(tracks, match_tracks(tracks, pieces), strict=True):
        truth = track_truth(ms)
        if truth is None:
            false_tracks += 1
            continue
        scored.append(ScoredTrack(record_id, by_id[t.track_id], truth, snr_db))
    return scored, false_tracks


# --- e2e: the final answer per true drone ----------------------------------------------------


@dataclass(frozen=True)
class E2ECounts:
    n_true: int = 0  # true transmitters (drones) in the recordings
    correct: int = 0  # whose assigned track names their model
    missed: int = 0  # no track shares a detection with them

    def __add__(self, other: E2ECounts) -> E2ECounts:
        return E2ECounts(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    @property
    def acc_e2e(self) -> float | None:
        return _ratio(self.correct, self.n_true)

    def report(self) -> dict:
        return {**{f.name: getattr(self, f.name) for f in fields(self)}, "acc_e2e": self.acc_e2e}


def e2e_counts(
    tracks: Sequence[Track], results: Sequence[TrackResult], pieces: Sequence[TruePiece]
) -> E2ECounts:
    """One record: each true transmitter gets the track the IDF1 assignment pairs it with, and is
    right when that track's stage 5 answer (`type_pred`) is the transmitter's model."""
    model = {p.transmitter: p.box.model for p in pieces}
    answer = {r.track_id: r.type_pred for r in results}
    assigned = assignment(tracks, pieces)
    correct = sum(answer.get(tid) == model[tx] for tx, (tid, _) in assigned.items())
    return E2ECounts(n_true=len(model), correct=correct, missed=len(model) - len(assigned))


# --- per SNR ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordTruth:
    """What the evaluation needs of one record."""

    record_id: str
    snr_db: float | None
    pieces: list[TruePiece]


def _by_snr(per_record: Mapping[str, object], records: Mapping[str, RecordTruth]) -> dict:
    groups: dict = {}
    for rid, value in per_record.items():
        snr = records[rid].snr_db
        if snr is not None:
            key = snr_key(snr)
            groups[key] = groups[key] + value if key in groups else value
    return dict(sorted(groups.items()))


def evaluate_detections(
    detections: Mapping[str, Sequence[Detection]], records: Mapping[str, RecordTruth]
) -> tuple[dict, dict]:
    """Stage 3: no journal metric (`map50` needs the scores over all confidences, so stage 3
    yolo writes it itself) and the diagnostics: found, missed, false, precision and recall at
    the written boxes, overall and per SNR."""
    per = {rid: detection_counts(dets, records[rid].pieces) for rid, dets in detections.items()}
    total = sum(per.values(), DetCounts())
    snr = _by_snr(per, records)
    report = {**total.report(), "by_snr": {str(k): v.report() for k, v in snr.items()}}
    return {}, report


def evaluate_tracks(
    tracks: Mapping[str, Sequence[Track]], records: Mapping[str, RecordTruth]
) -> tuple[dict, dict]:
    """Stage 4: `idf1` (+ `idf1_by_snr`) and the tracker diagnostics."""
    per = {rid: track_counts(ts, records[rid].pieces) for rid, ts in tracks.items()}
    total = sum(per.values(), TrackCounts())
    snr = _by_snr(per, records)
    metrics: dict = {"idf1": total.idf1}
    if snr:
        metrics["idf1_by_snr"] = {k: v.idf1 for k, v in snr.items()}
    report = {**total.report(), "by_snr": {str(k): v.report() for k, v in snr.items()}}
    return metrics, report


def evaluate_results(
    tracks: Mapping[str, Sequence[Track]],
    results: Mapping[str, Sequence[TrackResult]],
    records: Mapping[str, RecordTruth],
    classes: Sequence[str],
    backend: str = "vote",
) -> tuple[dict, dict]:
    """Stage 5: `acc_frame`, `acc_vote`, `gain_pp` (+ `_by_snr`) and the classifier
    diagnostics, each track scored against its matched truth; with backend `lstm` also
    `acc_lstm` (the tracks' `type_pred`) and its diagnostics, and `gain_pp` takes the better."""
    scored, false_tracks = [], 0
    for rid, ts in tracks.items():
        rec = records[rid]
        s, f = scored_tracks(rid, ts, results.get(rid, []), rec.pieces, rec.snr_db)
        scored += s
        false_tracks += f
    if not scored:
        raise ValueError("no track matched a true box: nothing to score")
    report = {**diagnostics(scored, classes, backend), "false_tracks": false_tracks}
    return main_metrics(scored, backend), report


def evaluate_e2e(
    tracks: Mapping[str, Sequence[Track]],
    results: Mapping[str, Sequence[TrackResult]],
    records: Mapping[str, RecordTruth],
) -> tuple[dict, dict]:
    """`acc_e2e` = true drones whose assigned track names their model / true drones
    (+ `acc_e2e_by_snr`), and its counts."""
    per = {
        rid: e2e_counts(ts, results.get(rid, []), records[rid].pieces) for rid, ts in tracks.items()
    }
    total = sum(per.values(), E2ECounts())
    if not total.n_true:
        raise ValueError("no true drone in these records: nothing to score")
    snr = _by_snr(per, records)
    metrics: dict = {"acc_e2e": total.acc_e2e}
    if snr:
        metrics["acc_e2e_by_snr"] = {k: v.acc_e2e for k, v in snr.items()}
    report = {**total.report(), "by_snr": {str(k): v.report() for k, v in snr.items()}}
    return metrics, report


def stage_losses(model: Mapping[str, float | None], reference: Mapping[str, float | None]) -> dict:
    """The e2e diagnostic "accuracy lost at each stage": each stage's number on the model chain,
    on the reference (oracle) chain, and the loss reference - model."""
    out = {}
    for name in model:
        m, r = model[name], reference.get(name)
        out[name] = {
            "model": m,
            "reference": r,
            "lost": None if m is None or r is None else r - m,
        }
    return out
