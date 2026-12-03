"""The true answer of every detection and track (D10): match them to the labelled boxes. Pure.

The truth is `labels.boxes` of each record, cut to frames exactly as the `oracle` backend cuts
them (one true piece per box and frame it is visible in, docs/contracts.md seam 3 -> 4). A
detection, from `oracle` or from `yolo`, is matched to a true piece of the same frame:

- greedy per frame, most confident detection first, each takes the free true piece it overlaps
  most if that IoU (in pixels) is at least `MATCH_IOU`, the same rule as `map50`;
- a matched detection gets the piece's `Box`: its drone `model` and its transmitter
  (`source_record`, `gt_track_id`);
- a track's true model is the most common model among its matched detections (ties: the name
  that sorts first); a track with no matched detection has no true model (a false track).

So the format does not change (D10): truth stays in raw/<id>.json, and the evaluation joins it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rftrace.contracts import Box, Detection, FramesMeta, RawMeta, Track
from rftrace.detect.oracle import oracle_detections
from rftrace.detect.yolo_data import iou

MATCH_IOU = 0.5


@dataclass(frozen=True)
class TruePiece:
    """One labelled box as seen in one frame."""

    det: Detection  # the oracle's cut of the box, in pixels and Hz
    box: Box

    @property
    def transmitter(self) -> tuple[str, int]:
        """Identity of the true transmitter: one per source recording and gt track."""
        return self.box.source_record, self.box.gt_track_id


def true_pieces(raw: RawMeta, frames: FramesMeta) -> list[TruePiece]:
    """Every labelled box of the record cut to the frames it is visible in."""
    out = []
    for box in raw.labels.boxes:
        one = raw.model_copy(update={"labels": raw.labels.model_copy(update={"boxes": [box]})})
        out += [TruePiece(det, box) for det in oracle_detections(one, frames)]
    out.sort(key=lambda p: (p.det.frame_idx, p.det.t_start, p.det.f_low))
    return out


def match(
    detections: Sequence[Detection], pieces: Sequence[TruePiece], min_iou: float = MATCH_IOU
) -> list[TruePiece | None]:
    """The true piece of each detection (None: a false detection), in the order given.

    One detection per true piece, per frame, most confident detection first.
    """
    free: dict[int, list[TruePiece]] = defaultdict(list)
    for p in pieces:
        free[p.det.frame_idx].append(p)
    out: list[TruePiece | None] = [None] * len(detections)
    order = sorted(range(len(detections)), key=lambda i: -detections[i].confidence)
    for i in order:
        d = detections[i]
        best, best_iou = None, min_iou
        for p in free[d.frame_idx]:
            v = iou(d, p.det)
            if v >= best_iou:
                best, best_iou = p, v
        if best is not None:
            free[d.frame_idx].remove(best)
            out[i] = best
    return out


def track_truth(matched: Sequence[TruePiece | None]) -> str | None:
    """True model of a track from the matches of its detections; None if none matched."""
    models = Counter(p.box.model for p in matched if p is not None)
    if not models:
        return None
    return min(models, key=lambda m: (-models[m], m))


def match_tracks(
    tracks: Sequence[Track], pieces: Sequence[TruePiece]
) -> list[list[TruePiece | None]]:
    """Per track, the true piece of each of its detections, matched over the whole record
    (a true piece goes to one detection of one track at most)."""
    flat = [d for t in tracks for d in t.detections]
    matched = match(flat, pieces)
    out, start = [], 0
    for t in tracks:
        out.append(matched[start : start + len(t.detections)])
        start += len(t.detections)
    return out
