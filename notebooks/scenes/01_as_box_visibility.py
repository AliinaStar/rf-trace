# %% [markdown]
# # How many labelled scene boxes are still visible after mixing?
#
# - **Owner:** as
# - **Stage:** scenes
# - **Status:** active
# - **Inputs:** `data/scenes_vis`: `frames/` (pictures and `meta.json`) of the 15 test scenes
#   from `martahr/rftrace-2026-12-04-mh-2-stft-512-scenes` (val was not pulled: Kaggle answered
#   429), their `raw/*.json` from `martahr/rftrace-scenes-v0@v1`; clean baseline: `data/demo`
#   (two RFUAV recordings)
# - **Answer:** most labelled scene boxes are not visible: 70 % of box pieces have a median
#   under 3 dB above the floor around them (60 % by the looser top-decile measure), against
#   1-8 % on clean RFUAV frames. It is not the 0 vs 10 dB level and not only the scaled sources:
#   references at 10 dB are 63 % invisible. It is mixing: the one single-source scene has 4 %.
#
# Issue #123 (audit 2026-12-07, item 5). A scene box is drawn on its clean source, 8 dB above
# that source's own floor; in the scene, source k is scaled 0-10 dB below source 0 and white noise
# is added at source 0's mean power (0 dB) or 10 dB below it (`scenes/core.py`, D12: the level is
# nominal). So some labelled boxes may sit under the scene's noise: bursts that nobody could see,
# which count as YOLO misses and hand the CNN pure-noise crops.
#
# Measure: for every labelled box piece on a frame (the oracle's cut, `oracle_detections`, so the
# unit YOLO is scored on and the CNN crops), the median dB inside the box minus the frame's noise
# floor around it: the median of the rows just above and below the box, in the box's own
# columns, with every labelled box of the frame (all sources) masked out. A piece is *invisible*
# when that contrast is below `MARGIN` dB. The same measure on clean RFUAV frames calibrates it.
#
#     uv run kaggle kernels output martahr/rftrace-2026-12-04-mh-2-stft-512-scenes \
#         -p <tmp> --file-pattern "scene-s0-(val|test)-"         # -> data/scenes_vis/frames
#     uv run kaggle datasets download martahr/rftrace-scenes-v0 \
#         -f data/scenes/raw/scene-s0-<split>-<i>.json -p data/scenes_vis/raw   # per scene
#     uv run python notebooks/scenes/01_as_box_visibility.py [scenes dir] [clean dir]

# %%
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from rftrace.contracts import FramesMeta, RawMeta, read_frames_meta, read_raw_meta
from rftrace.detect.oracle import oracle_detections

SHOW = "ipykernel" in sys.modules
ARGS = [] if SHOW else sys.argv[1:]
SCENES = Path(ARGS[0]) if len(ARGS) > 0 else Path("data/scenes_vis")
CLEAN = Path(ARGS[1]) if len(ARGS) > 1 else Path("data/demo")
RUNS = Path("runs/notebooks/scenes")

MARGIN = 3.0  # dB of contrast below which a piece counts as invisible
MARGINS = (1.0, 3.0, 6.0)  # reported side by side: the share depends on this choice
GAP = 2  # px kept free between a box and its floor rows
RING = 24  # px of floor rows on each side (~4.7 MHz at 100 MS/s, n_fft 512)
MIN_FLOOR_PX = 40  # fewer free floor pixels: fall back to the frame's free pixels


def to_db(img: np.ndarray, frames: FramesMeta) -> np.ndarray:
    """Undo `to_uint8`: pixel 0 is vmin or below (clipped), 255 is vmax or above."""
    return frames.vmin + img.astype(np.float32) / 255.0 * (frames.vmax - frames.vmin)


def span(lo: float, size: float, limit: int) -> tuple[int, int]:
    a = max(0, int(np.floor(lo)))
    return a, min(limit, max(a + 1, int(np.ceil(lo + size))))


def overlaps(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def pieces(raw: RawMeta, frames: FramesMeta) -> dict[int, list[dict]]:
    """The oracle's pieces per frame, each with the box it came from (`box`, `source`)."""
    out = defaultdict(list)
    for i, box in enumerate(raw.labels.boxes):
        one = raw.model_copy(update={"labels": raw.labels.model_copy(update={"boxes": [box]})})
        for d in oracle_detections(one, frames):
            out[d.frame_idx].append(dict(x=d.x, y=d.y, w=d.w, h=d.h, box=i, source=box.gt_track_id))
    return out


def measure(folder: Path, record_id: str) -> list[dict]:
    """One row per box piece: median dB inside, floor around it, contrast and its context."""
    raw = read_raw_meta(folder / "raw" / f"{record_id}.json")
    frames = read_frames_meta(folder / "frames" / record_id / "meta.json")
    mix = raw.labels.mix
    out = []
    for k, group in sorted(pieces(raw, frames).items()):
        img = np.asarray(Image.open(folder / "frames" / record_id / f"{k:06d}.png"))
        db = to_db(img, frames)
        height, width = img.shape
        spans = [(*span(p["y"], p["h"], height), *span(p["x"], p["w"], width)) for p in group]
        taken = np.zeros(img.shape, dtype=bool)  # every box of the frame, grown by GAP
        for r0, r1, c0, c1 in spans:
            taken[max(0, r0 - GAP) : r1 + GAP, c0:c1] = True
        for p, (r0, r1, c0, c1) in zip(group, spans, strict=True):
            lo = slice(max(0, r0 - GAP - RING), max(0, r0 - GAP))
            hi = slice(min(height, r1 + GAP), min(height, r1 + GAP + RING))
            floor_px = np.concatenate([db[s, c0:c1][~taken[s, c0:c1]] for s in (lo, hi)])
            fallback = floor_px.size < MIN_FLOOR_PX
            if fallback:
                floor_px = db[~taken]
            box_px = db[r0:r1, c0:c1]
            inside, floor = float(np.median(box_px)), float(np.median(floor_px))
            # looser: a burst filling only part of a loose box (a thin line) still lifts its
            # top decile above the floor's top decile
            top = float(np.percentile(box_px, 90) - np.percentile(floor_px, 90))
            src = p["source"]
            out.append(
                dict(
                    record_id=record_id,
                    split=raw.split,
                    snr_db=raw.snr_db,
                    source=src,
                    role="reference" if src == 0 else "scaled",
                    power_ratio_db=mix.get(f"power_ratio_db_{src}", 0.0),
                    model=raw.labels.boxes[p["box"]].model,
                    box=p["box"],
                    frame=k,
                    w_px=c1 - c0,
                    h_px=r1 - r0,
                    inside_db=inside,
                    floor_db=floor,
                    contrast_db=inside - floor,
                    top_contrast_db=top,
                    floor_clipped=float(np.mean(floor_px <= frames.vmin)),
                    fallback=fallback,
                    # another source's box on top: its energy lifts this box's inside median
                    overlap=any(
                        q["source"] != src and overlaps(s, (r0, r1, c0, c1))
                        for q, s in zip(group, spans, strict=True)
                    ),
                )
            )
    return out


def ids(folder: Path) -> list[str]:
    return sorted(p.name for p in (folder / "frames").iterdir() if (p / "meta.json").exists())


def table(rows: list[dict], *keys: str, title: str = "", metric: str = "contrast_db") -> None:
    """Print n, the share of rows under each margin and the median `metric`, per group."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r[metric])
    head = " / ".join(keys) or "all"
    print(f"\n{title or head} [{metric}]")
    print(f"{head:>24} {'n':>6} " + " ".join(f"{f'<{m:g} dB':>8}" for m in MARGINS) + "  median")
    for key in sorted(groups, key=str):
        c = np.array(groups[key])
        name = " / ".join(str(v) for v in key) or "all"
        shares = " ".join(f"{np.mean(c < m):8.3f}" for m in MARGINS)
        print(f"{name:>24} {len(c):6d} {shares}  {np.median(c):6.1f}")


def ratio_bin(db: float) -> str:
    return "0" if db == 0 else "0-3.3" if db < 3.3 else "3.3-6.7" if db < 6.7 else "6.7-10"


# %% [markdown]
# ## Calibration: clean RFUAV frames
#
# On a clean recording every labelled burst is drawn 8 dB above its own floor, so the share under
# the margin here is what the measure itself gets wrong (box edges, gaps inside a box, a floor
# that is not flat), not what mixing hides.

# %%
clean = [r for rid in ids(CLEAN) for r in measure(CLEAN, rid)]
table(clean, "model", title="clean RFUAV")
table(clean, "model", title="clean RFUAV", metric="top_contrast_db")
print("floor pixels clipped at vmin:", round(np.mean([r["floor_clipped"] for r in clean]), 3))

# %% [markdown]
# ## Scenes: val and test of scenes v0

# %%
scenes = [r for rid in ids(SCENES) for r in measure(SCENES, rid)]
for r in scenes:
    r["ratio_bin"] = ratio_bin(r["power_ratio_db"])
n_boxes = len({(r["record_id"], r["box"]) for r in scenes})
print(f"{len(ids(SCENES))} scenes, {len(scenes)} box pieces, {n_boxes} labelled boxes")
for flag in ("floor_clipped", "fallback", "overlap"):
    print(f"{flag}: {np.mean([r[flag] for r in scenes]):.3f}")
table(scenes)
table(scenes, "snr_db")
table(scenes, "role")
table(scenes, "snr_db", "role")
table(scenes, "source")
table([r for r in scenes if r["role"] == "scaled"], "snr_db", "ratio_bin")
table(scenes, "snr_db", "role", metric="top_contrast_db")
table(scenes, "model")
table(scenes, "split")
table(scenes, "record_id", "snr_db", metric="top_contrast_db")

# %% [markdown]
# Per labelled box rather than per piece: a box counts as visible if its best frame is above
# the margin (a tracker can carry a burst seen in one frame through the others).

# %%
best: dict[tuple, dict] = {}
for r in scenes:
    key = (r["record_id"], r["box"])
    if key not in best or r["contrast_db"] > best[key]["contrast_db"]:
        best[key] = r
table(list(best.values()), "snr_db", "role", title="per labelled box (its best piece)")

# %% [markdown]
# Without pieces that overlap another source's box (their inside median carries the other
# source's energy, so they look more visible than they are):

# %%
table([r for r in scenes if not r["overlap"]], "snr_db", "role", title="no overlap")
table(
    [r for r in scenes if not r["overlap"]],
    *("snr_db", "role"),
    title="no overlap",
    metric="top_contrast_db",
)

# %%
RUNS.mkdir(parents=True, exist_ok=True)
for name, rows in (("scenes", scenes), ("clean", clean)):
    with (RUNS / f"box_visibility_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
bins = np.arange(-6, 31, 1.0)
for ax, level in zip(axes, sorted({r["snr_db"] for r in scenes}), strict=True):
    for role in ("reference", "scaled"):
        c = [r["contrast_db"] for r in scenes if r["snr_db"] == level and r["role"] == role]
        ax.hist(c, bins=bins, histtype="step", density=True, label=role)
    c = [r["contrast_db"] for r in clean]
    ax.hist(c, bins=bins, histtype="step", density=True, ls=":", label="clean RFUAV")
    ax.axvline(MARGIN, color="k", lw=0.8)
    ax.set_title(f"scene level {level:g} dB")
    ax.set_xlabel("median inside - floor around, dB")
axes[0].legend()
fig.tight_layout()
fig.savefig(RUNS / "box_visibility.png", dpi=120)
if SHOW:
    plt.show()

# %% [markdown]
# ## Conclusion
#
# Run on the 15 test scenes of scenes v0 (14 with drones, 10 527 box pieces of 8 004 labelled
# boxes), 2026-12-13. Share of pieces under the margin, median contrast / top-decile contrast:
#
# | scene level | source | n | < 1 dB | < 3 dB | < 6 dB | < 3 dB, top decile |
# |---|---|---|---|---|---|---|
# | 0 dB | reference | 1 338 | 0.40 | 0.63 | 0.77 | 0.52 |
# | 0 dB | scaled | 2 621 | 0.69 | 0.85 | 0.91 | 0.77 |
# | 10 dB | reference | 3 214 | 0.50 | 0.63 | 0.75 | 0.56 |
# | 10 dB | scaled | 3 354 | 0.48 | 0.69 | 0.90 | 0.53 |
# | clean RFUAV | MINI4 PRO / H16 | 3 739 / 532 | 0.01 / 0.00 | 0.08 / 0.01 | 0.53 / 0.04 | 0.06 / 0.01 |
#
# - The share hardly depends on the scene level (0 dB 77 %, 10 dB 66 % under 3 dB) and only a
#   little on the role: references lose as many boxes as scaled sources at 10 dB. By power ratio
#   it is not monotonic either. By number of sources (top decile, < 3 dB): 1 source 4 %
#   (one scene, MAVIC3 PRO), 2 sources 54-63 %, 3 sources 63-66 %. So the boxes are lost to the
#   mix, not to the added noise: each source brings its own receiver floor into the sum (D12:
#   "the sources' own noise adds to it"), and a weak drone's boxes, drawn 8 dB above its own
#   floor, sink under the floors of the others. One single-source scene is too little to call
#   this proven.
# - By model: DJI MINI3, MINI4 PRO, FUTABA T14SG and SIYI MK15 pieces are 69-88 % invisible;
#   AVATA2, MAVIC3 PRO, Herelink and H16 4-31 %. The scenes that pair weak models lose almost all
#   their truth; the AVATA2 + FPV COMBO scenes keep it.
# - Per labelled box (visible if its best frame is) the shares stay the same: the loss is not a
#   matter of single frames. Pieces under another source's box (39 %) read as more visible than
#   they are; without them the shares rise (0 dB scaled: 97 % under 3 dB).
# - Limits: test split only; the floor falls back to the whole frame for 8 % of pieces (a box
#   with no free rows around it); the median of a loose box holding a thin burst is low even
#   when the burst shows, which is why the top-decile measure is reported next to it.
#
# So a large share of scene truth is invisible: YOLO is scored as missing it and the CNN is
# trained and scored on crops of noise. Proposed (issue #123, roadmap D13, not decided): a
# visibility rule for scene truth applied in the evaluation, numbers reported both ways.
