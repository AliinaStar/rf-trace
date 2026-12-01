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

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rftrace.contracts import Detection, FramesMeta, RawMeta
from rftrace.runtime import smoke_records
from rftrace.spectrogram.frames import frame_samples

SPLITS = ("train", "val", "test")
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


def pick_records(splits: Mapping[str, str], smoke: bool) -> list[str]:
    """Record ids to use, sorted. A smoke run takes `smoke_records` of **each** split, so the
    detector has train, val and test records (the first few overall could all be train)."""
    picked: list[str] = []
    for split in SPLITS:
        picked += smoke_records((rid for rid, s in splits.items() if s == split), smoke)
    return sorted(picked)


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
