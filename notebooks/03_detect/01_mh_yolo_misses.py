# %% [markdown]
# # Which bursts does the tiled YOLOv8n miss?
#
# - **Owner:** mh
# - **Stage:** 3
# - **Status:** active
# - **Inputs:** `data/eval/tiles`: `detections/` of `martahr/rftrace-2026-12-04-mh-3-yolov8n-tiles`,
#   `raw/*.json` and `frames/*/meta.json` of `martahr/rftrace-2026-12-01-mh-2-stft-512`
# - **Answer:** two test records hold 62 % of the misses: FUTABA T14SG (thin boxes, ~6 px) and
#   DJI AVATA2 (SNR 1 dB); both mostly not seen at all, not drawn loose.
#
# The tiled run (P2-3, #15, journal `2026-12-04-mh-3-yolov8n-tiles`) keeps 35 039 of 61 276 true
# boxes of the test split (recall 0.57 at conf 0.25). Before fine-tuning on scenes or changing the
# tiles: are the missed boxes spread evenly, or are they one drone model, one box size, low SNR,
# or bursts cut by the frame's edge? Each true box (the oracle boxes, as `map50` scores) is
# matched to the kept boxes as `yolo_data.match_frame` does (most confident first, IoU >= 0.5),
# but here we keep which true boxes were found.
#
#     uv run python scripts/kaggle_pull_data.py --out data/eval/tiles \
#         martahr/rftrace-2026-12-04-mh-3-yolov8n-tiles martahr/rftrace-2026-12-01-mh-2-stft-512
#     uv run python notebooks/03_detect/01_mh_yolo_misses.py

# %%
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rftrace.contracts import read_detections, read_frames_meta, read_raw_meta
from rftrace.detect.oracle import oracle_detections
from rftrace.detect.yolo_data import MATCH_IOU, geometry, iou

SHOW = "ipykernel" in sys.modules
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 and not SHOW else Path("data/eval/tiles")
RUNS = Path("runs/notebooks/03_detect")
SPLIT = "test"


def found_truth(predicted, truth) -> list[bool]:
    """For each true box of one frame: did a kept box take it (match_frame's greedy rule)?"""
    free = set(range(len(truth)))
    hit = [False] * len(truth)
    for p in sorted(predicted, key=lambda d: -d.confidence):
        best, best_iou = None, MATCH_IOU
        for i in free:
            v = iou(p, truth[i])
            if v >= best_iou:
                best, best_iou = i, v
        if best is not None:
            free.discard(best)
            hit[best] = True
    return hit


# %%
rows = []  # one per true box: model, snr_db, width px, height px, cut by the frame edge, found
false_by_model = defaultdict(int)
best_iou = defaultdict(list)  # model -> best IoU of each true box with any kept box
for raw_path in sorted((DATA / "raw").glob("*.json")):
    raw = read_raw_meta(raw_path)
    if raw.split != SPLIT:
        continue
    det_path = DATA / "detections" / f"{raw.record_id}.csv"
    meta_path = DATA / "frames" / raw.record_id / "meta.json"
    if not det_path.exists() or not meta_path.exists():
        print(f"skip {raw.record_id}: no detections or frames meta")
        continue
    fm = read_frames_meta(meta_path)
    truth, pred = defaultdict(list), defaultdict(list)
    for d in oracle_detections(raw, fm):
        truth[d.frame_idx].append(d)
    for d in read_detections(det_path):
        pred[d.frame_idx].append(d)
    width = geometry(raw, fm).width
    for f in set(truth) | set(pred):
        hits = found_truth(pred[f], truth[f])
        false_by_model[raw.labels.model] += len(pred[f]) - sum(hits)
        for d, h in zip(truth[f], hits, strict=True):
            cut = d.x <= 0.5 or d.x + d.w >= width - 0.5
            rows.append((raw.labels.model, raw.snr_db, d.w, d.h, cut, h))
            best_iou[raw.labels.model].append(max((iou(p, d) for p in pred[f]), default=0.0))
print(f"{len(rows)} true boxes in {SPLIT}, found {sum(r[-1] for r in rows)}")

# %% [markdown]
# Recall by group. `n` is the number of true boxes of the group, `share` its part of all misses.

# %%
n_missed = sum(not r[-1] for r in rows)


def table(title: str, key) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r[-1])
    print(f"\n{title:>24}  {'n':>7}  {'recall':>6}  {'share of misses':>15}")
    for k in sorted(groups):
        hits = groups[k]
        missed = len(hits) - sum(hits)
        label = k[1] if isinstance(k, tuple) else k
        print(
            f"{label!s:>24}  {len(hits):7d}  {sum(hits) / len(hits):6.3f}  {missed / n_missed:15.3f}"
        )


def size_bin(v: float, edges: tuple[int, ...]) -> tuple[int, str]:
    """(order, label) of a size in px, so the table lists the bins from small to large."""
    for n, edge in enumerate(edges):
        if v < edge:
            return n, f"< {edge} px"
    return len(edges), f">= {edges[-1]} px"


table("drone model", lambda r: r[0])
table("snr_db", lambda r: r[1])
table("box width (time)", lambda r: size_bin(r[2], (8, 32, 128, 512)))
table("box height (frequency)", lambda r: size_bin(r[3], (8, 32, 128)))
table("cut by the frame edge", lambda r: r[4])
print("\nfalse boxes by model:", dict(sorted(false_by_model.items())))

# %% [markdown]
# Missed, or found with a loose box? The best IoU of each true box with any kept box: a box at
# IoU 0.3-0.5 was seen but drawn off (a thin box loses IoU fast to a pixel or two), a box below
# 0.1 was not seen at all.

# %%
heights = defaultdict(list)
for r in rows:
    heights[r[0]].append(r[3])
print(
    f"{'model':>16}  {'median h':>8}  {'iou<0.1':>7}  {'0.1-0.3':>7}  {'0.3-0.5':>7}  {'>=0.5':>6}"
)
for model in sorted(best_iou):
    b = np.array(best_iou[model])
    shares = [np.mean(b < 0.1), np.mean((b >= 0.1) & (b < 0.3)), np.mean((b >= 0.3) & (b < 0.5))]
    print(f"{model:>16}  {np.median(heights[model]):8.1f}  "
          + "  ".join(f"{v:7.3f}" for v in shares) + f"  {np.mean(b >= 0.5):6.3f}")  # fmt: skip

# %%
w = np.array([r[2] for r in rows])
h = np.array([r[3] for r in rows])
found = np.array([r[-1] for r in rows])
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(w[found], h[found], s=3, alpha=0.3, label=f"found ({found.sum()})")
ax.scatter(w[~found], h[~found], s=3, alpha=0.3, label=f"missed ({(~found).sum()})")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("true box width, px (time)")
ax.set_ylabel("true box height, px (frequency)")
ax.set_title(f"tiled YOLOv8n, {SPLIT}: true boxes found and missed")
ax.legend(markerscale=4)
fig.tight_layout()
RUNS.mkdir(parents=True, exist_ok=True)
fig.savefig(RUNS / "01_mh_yolo_misses.png", dpi=150)
print(f"-> {RUNS / '01_mh_yolo_misses.png'}")
if SHOW:
    plt.show()

# %% [markdown]
# ## Conclusion
#
# The 15-epoch tiled run, test split, conf 0.25 (2026-12-04):
#
# - The misses are not spread evenly. FUTABA T14SG (recall 0.195) gives 44 % of them and
#   DJI AVATA2 (recall 0.194) 18 %; MINI3 and MINI4 PRO another 28 %. FPV COMBO, MAVIC3 PRO,
#   H16 and Herelink are at 0.87-0.99.
# - They are real misses: for FUTABA 76 % and for AVATA2 68 % of the true boxes have no kept box
#   even at IoU 0.1; boxes at IoU 0.3-0.5 are 2-5 % per model. A looser IoU would not help.
# - By shape: boxes under 8 px high (FUTABA's median is 6 px) have recall 0.25 and are 57 % of
#   the misses; SIYI and MINI3 (median 9-13 px) are next. Boxes under 8 px wide have recall 0.03. Boxes cut by the frame edge
#   are no worse than the rest (0.63 vs 0.57).
# - The test split has one record per model, so model and SNR cannot be told apart here:
#   AVATA2's misses may be its 1 dB SNR as much as the model. The noisy copies (#16) separate
#   the two.
# - For P2-3: the tiles do not help thin bursts. A 512 px tile keeps all 512 frequency rows, so
#   a 6 px FUTABA hop stays 6 px. Worth trying: an `imgsz` above the tile size (upscaling), or a
#   finer frequency axis for narrow-band signals. The e40 run will show whether more epochs alone
#   move FUTABA.
