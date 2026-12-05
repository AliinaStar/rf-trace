"""Stage 3, backend `yolo`: the pure part (P1-4b, #30). No torch, no ultralytics, no disk.

- Training labels are the oracle boxes (`oracle_detections`) in YOLO's text format: one line
  `class xc yc w h` per box, centre and size as fractions of the frame.
- A predicted box (`x1, y1, x2, y2` pixels, confidence) goes back to a `Detection` with the
  seam 2 -> 3 axes, the inverse of the oracle mapping: column j starts at
  `t0 + j * hop / fs`, row 0 is the top (`freq_max`). `x, y` is the top-left corner
  (docs/contracts.md, seam 3 -> 4).
- Missed and false boxes: predictions are matched to the oracle boxes of the same frame at
  IoU >= 0.5, the same rule as `map50`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from rftrace.contracts import Detection, FramesMeta, RawMeta
from rftrace.spectrogram.frames import frame_samples

CLASS_NAMES = {0: "signal"}  # one detector class (docs/contracts.md, `class_id`)
# docs/contracts.md seam 2 -> 3: training shifts the frequency by at least +-20 MHz (train only).
MIN_SHIFT_HZ = 20e6
MATCH_IOU = 0.5


@dataclass(frozen=True)
class Geometry:
    """Pixels and seconds of one recording's frames."""

    width: int  # columns of a frame
    height: int  # rows of a frame (n_fft)
    col_s: float  # seconds per column
    step_s: float  # seconds between frame starts
    freq_min: float
    freq_max: float

    @property
    def band(self) -> float:
        return self.freq_max - self.freq_min


def geometry(raw: RawMeta, frames: FramesMeta) -> Geometry:
    fs = raw.sample_rate
    length, step = frame_samples(fs, frames.frame_duration, frames.frame_overlap)
    return Geometry(
        width=length // frames.hop_length,
        height=frames.n_fft,
        col_s=frames.hop_length / fs,
        step_s=step / fs,
        freq_min=frames.freq_min,
        freq_max=frames.freq_max,
    )


def label_lines(detections: Iterable[Detection], width: int, height: int) -> list[str]:
    """YOLO label lines (`class xc yc w h`, fractions of the frame) of one frame's boxes.

    Boxes are clipped to the frame first; a box left with no area is dropped.
    """
    lines = []
    for d in detections:
        x1, y1 = max(0.0, d.x), max(0.0, d.y)
        x2, y2 = min(float(width), d.x + d.w), min(float(height), d.y + d.h)
        if x2 <= x1 or y2 <= y1:
            continue
        xc, yc = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{d.class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def to_detections(
    record_id: str,
    frame_idx: int,
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float],
    geo: Geometry,
) -> list[Detection]:
    """Predicted pixel boxes `(x1, y1, x2, y2)` of one frame -> `Detection`s, sorted like the
    oracle (time, then frequency). Boxes are clipped to the frame; one with no area is dropped."""
    if len(boxes) != len(confidences):
        raise ValueError(f"{len(boxes)} boxes for {len(confidences)} confidences")
    t0 = frame_idx * geo.step_s
    out = []
    for (x1, y1, x2, y2), conf in zip(boxes, confidences, strict=True):
        x1, x2 = max(0.0, float(x1)), min(float(geo.width), float(x2))
        y1, y2 = max(0.0, float(y1)), min(float(geo.height), float(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(
            Detection(
                record_id=record_id,
                frame_idx=frame_idx,
                t_start=t0 + x1 * geo.col_s,
                t_end=t0 + x2 * geo.col_s,
                f_low=geo.freq_max - y2 / geo.height * geo.band,
                f_high=geo.freq_max - y1 / geo.height * geo.band,
                x=x1,
                y=y1,
                w=x2 - x1,
                h=y2 - y1,
                confidence=min(1.0, max(0.0, float(conf))),
                class_id=0,
            )
        )
    out.sort(key=lambda d: (d.t_start, d.f_low))
    return out


def shift_fraction(
    band_hz: float, height: int, width: int, min_shift_hz: float = MIN_SHIFT_HZ
) -> float:
    """YOLO's `translate` that shifts the frequency axis by up to at least `min_shift_hz`; at
    least YOLO's default 0.1, at most 0.5.

    `translate` is a fraction of YOLO's square `imgsz` canvas, not of the frame: a frame is
    loaded with its long side at `imgsz`, so a wide frame (`height` rows < `width` columns) fills
    only `height / width` of the canvas height, and the band is that many canvas pixels.
    """
    if band_hz <= 0:
        raise ValueError(f"band {band_hz} Hz")
    if height <= 0 or width <= 0:
        raise ValueError(f"frame {height}x{width} px")
    band_share = min(1.0, height / width)  # canvas height taken by the band
    return min(0.5, max(0.1, min_shift_hz / band_hz * band_share))


def iou(a: Detection, b: Detection) -> float:
    """Intersection over union of two pixel boxes."""
    ix = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    iy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a.w * a.h + b.w * b.h - inter)


@dataclass(frozen=True)
class BoxCounts:
    found: int  # predictions matched to a true box
    missed: int  # true boxes no prediction matched
    false: int  # predictions that matched no true box

    def __add__(self, other: BoxCounts) -> BoxCounts:
        return BoxCounts(
            self.found + other.found, self.missed + other.missed, self.false + other.false
        )


def match_frame(
    predicted: Sequence[Detection], truth: Sequence[Detection], min_iou: float = MATCH_IOU
) -> BoxCounts:
    """Greedy one-to-one matching of one frame: most confident prediction first, each takes the
    free true box it overlaps most, if that IoU is at least `min_iou` (as in map50)."""
    free = list(truth)
    found = 0
    for p in sorted(predicted, key=lambda d: -d.confidence):
        best, best_iou = None, min_iou
        for t in free:
            v = iou(p, t)
            if v >= best_iou:
                best, best_iou = t, v
        if best is not None:
            free.remove(best)
            found += 1
    return BoxCounts(found=found, missed=len(free), false=len(predicted) - found)


def match_record(predicted: Iterable[Detection], truth: Iterable[Detection]) -> BoxCounts:
    """`match_frame` over every frame of one record."""
    by_frame: dict[int, tuple[list[Detection], list[Detection]]] = defaultdict(lambda: ([], []))
    for d in predicted:
        by_frame[d.frame_idx][0].append(d)
    for d in truth:
        by_frame[d.frame_idx][1].append(d)
    total = BoxCounts(0, 0, 0)
    for preds, trues in by_frame.values():
        total += match_frame(preds, trues)
    return total


# --- tiles (P2-3): frames cut along time, boxes joined back ------------------------------------


def tile_spans(width: int, tile_width: int, overlap: int) -> list[tuple[int, int]]:
    """Column ranges `[x0, x1)` of the tiles of a frame `width` columns wide.

    As few tiles as keep at least `overlap` columns between neighbours, spread evenly so the
    first starts at 0 and the last ends at `width`. A frame no wider than a tile is one tile.
    """
    if width <= tile_width:
        return [(0, width)]
    n = math.ceil((width - overlap) / (tile_width - overlap))
    starts = [round(i * (width - tile_width) / (n - 1)) for i in range(n)]
    return [(x0, x0 + tile_width) for x0 in starts]


def tile_label_lines(
    detections: Iterable[Detection], span: tuple[int, int], height: int
) -> list[str]:
    """YOLO label lines of one tile: the boxes moved into the tile's columns and clipped to it
    (a burst cut by the tile's edge keeps its visible part)."""
    x0, x1 = span
    moved = [d.model_copy(update={"x": d.x - x0}) for d in detections]
    return label_lines(moved, x1 - x0, height)


def _y_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = min(a[3], b[3]) - max(a[1], b[1])
    if inter <= 0:
        return 0.0
    return inter / ((a[3] - a[1]) + (b[3] - b[1]) - inter)


def merge_tile_boxes(
    parts: Sequence[tuple[int, Sequence[Sequence[float]], Sequence[float]]],
    min_y_iou: float,
    min_conf: float = 0.0,
) -> tuple[list[list[float]], list[float]]:
    """Boxes of a frame's tiles, `(x0, xyxy boxes in tile pixels, confidences)` per tile, as one
    list in frame pixels.

    Two boxes of different tiles that overlap in time and have at least `min_y_iou` IoU in
    frequency are pieces of one burst (cut by a tile edge, or seen twice in an overlap): they
    become one box, their union, with the higher confidence. Joining is transitive, so a burst
    wider than a tile, seen in three tiles, ends as one box. A box below `min_conf` joins
    nothing and is kept as it is (default 0: every box may join).

    Boxes are swept in order of their left edge, so a box is compared only with the boxes that
    start before it ends: the same groups as comparing every pair, without its O(n^2) cost at
    the low confidence of AP scoring (hundreds of boxes per tile).
    """
    boxes, confs, tiles = [], [], []
    for t, (x0, xyxy, conf) in enumerate(parts):
        if len(xyxy) != len(conf):
            raise ValueError(f"tile {t}: {len(xyxy)} boxes for {len(conf)} confidences")
        for (a, b, c, d), p in zip(xyxy, conf, strict=True):
            boxes.append([float(a) + x0, float(b), float(c) + x0, float(d)])
            confs.append(float(p))
            tiles.append(t)
    parent = list(range(len(boxes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(
        (i for i in range(len(boxes)) if confs[i] >= min_conf), key=lambda i: boxes[i][0]
    )
    for n, i in enumerate(order):
        a = boxes[i]
        for j in order[n + 1 :]:
            b = boxes[j]
            if b[0] >= a[2]:
                break  # this and every later box start after `a` ends
            if tiles[i] == tiles[j]:
                continue  # inside one tile YOLO's own NMS has decided
            if min(a[2], b[2]) > max(a[0], b[0]) and _y_iou(a, b) >= min_y_iou:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(boxes)):
        groups[root(i)].append(i)
    out_boxes, out_confs = [], []
    for members in groups.values():
        out_boxes.append(
            [
                min(boxes[i][0] for i in members),
                min(boxes[i][1] for i in members),
                max(boxes[i][2] for i in members),
                max(boxes[i][3] for i in members),
            ]
        )
        out_confs.append(max(confs[i] for i in members))
    return out_boxes, out_confs


def average_precision(scored: Iterable[tuple[float, bool]], n_true: int) -> float:
    """AP of detections `(confidence, matched a true box)` against `n_true` true boxes: the
    precision envelope read at 101 recall points (0, 0.01, ..., 1), as COCO and ultralytics do.
    With matches at IoU >= 0.5 this is `map50` (one class)."""
    if n_true <= 0:
        raise ValueError("no true boxes: AP is undefined")
    ranked = sorted(scored, key=lambda s: -s[0])
    tp = fp = 0
    recall, precision = [], []
    for _, hit in ranked:
        tp, fp = tp + hit, fp + (not hit)
        recall.append(tp / n_true)
        precision.append(tp / (tp + fp))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    total = 0.0
    k = 0
    for r in (i / 100 for i in range(101)):
        while k < len(recall) and recall[k] < r:
            k += 1
        total += precision[k] if k < len(recall) else 0.0
    return total / 101
