# %% [markdown]
# # Which `features` weights keep a scene's drone under one id, and do they beat greedy on val?
#
# - **Owner:** as
# - **Stage:** 4
# - **Status:** frozen
# - **Inputs:** scenes-v0@v1 `raw/*.json` (labels), `detections/` of
#   `alinastarchenko/rftrace-2026-12-06-as-3-oracle-scenes@k1`, `frames/*/meta.json` rebuilt from
#   the labels with the stage 2 plan of `configs/stft_512_scenes.yaml` (no IQ needed)
# - **Answer:** no: the features weights beat greedy on val scenes only by gluing a scene's drones
#   into one track, which the trivial one-track-per-scene tracker matches (idf1 0.736 vs 0.566).
#
# #17 verdict run (`2026-12-06-as-4-features-scenes`): features idf1 0.20 on test vs 0.58 for
# greedy. Here: why it starts so many tracks, then a small grid scored on the **val** scenes only
# (test is never used to select). CPU only: stage 4 core + `rftrace.evaluate` scoring.

# %%
import os
import statistics as st
from collections import Counter
from itertools import pairwise, product
from math import log
from pathlib import Path

from rftrace.config import TrackSettings
from rftrace.contracts import read_detections
from rftrace.evaluate.__main__ import load_truth
from rftrace.evaluate.scores import evaluate_tracks
from rftrace.evaluate.truth import match, match_tracks
from rftrace.track import features as F
from rftrace.track import greedy
from rftrace.track.common import centre, to_track

# A folder with raw/, frames/ and detections/ of the scenes (assembled from the Kaggle outputs).
DATA = Path(os.environ.get("RFTRACE_TUNE_DATA", "data"))
SPLIT = "val"

truth = load_truth(DATA, SPLIT)
dets = {rid: read_detections(DATA / "detections" / f"{rid}.csv") for rid in truth}
print(len(truth), "val scenes,", sum(map(len, dets.values())), "detections")

# %%
VERDICT = dict(w_freq=1.0, w_bw=1.0, w_dur=0.5, w_period=0.5, max_cost=1.5, history=8)


def settings(max_gap=3, **features) -> TrackSettings:
    feats = {**VERDICT, **features}
    return TrackSettings.model_validate(
        dict(method="features", max_df=15e6, max_gap=max_gap, features=feats)
    )


def score(method: str, cfg: TrackSettings) -> dict:
    run = greedy.track if method == "greedy" else F.track
    tracks = {rid: run(ds, cfg) for rid, ds in dets.items()}
    metrics, report = evaluate_tracks(tracks, truth)
    tptt = report["tracks_per_true_transmitter"]
    return {
        "idf1": metrics["idf1"],
        "mota": report["mota"],
        "id_switches": report["id_switches"],
        "tracks": sum(map(len, tracks.values())),
        "max_tracks_per_tx": max(map(int, tptt)) if tptt else 0,
        "idf1_by_snr": {k: round(v, 3) for k, v in metrics.get("idf1_by_snr", {}).items()},
    }


bar = score("greedy", TrackSettings(method="greedy", max_df=15e6, max_gap=3))
base = score("features", settings())
print("greedy  ", bar)
print("features", base)

# %% [markdown]
# ## Why a new track: the cost terms against the drone's own open track
#
# Replay the verdict settings. Each time a detection starts a new track while a track of the same
# true transmitter (by the IoU match of the evaluation) is open, split the cost it would have paid
# into its terms.


# %%
def terms(d, recent, cfg):
    w, b = cfg.features, F._bursts(recent)
    df = min(abs(centre(d) - centre(r)) for r in recent)
    t = dict(
        freq=w.w_freq * min(df / cfg.max_df, 1.0),
        bw=w.w_bw * abs(log(F._bw(d) / st.median(x.f_high - x.f_low for x in b))),
        dur=0.0,
        period=0.0,
    )
    if not F._piece_of(d, b[-1]):
        durs = (max(x.t_end - x.t_start, F.MIN_TIME) for x in b)
        t["dur"] = w.w_dur * abs(log(F._dur(d) / st.median(durs)))
        if len(b) >= F.MIN_FOR_PERIOD:
            steps = [max(y.t_start - x.t_start, F.MIN_TIME) for x, y in pairwise(b)]
            dt = max(d.t_start - b[-1].t_start, F.MIN_TIME)
            t["period"] = w.w_period * abs(log(dt / st.median(steps)))
    t["total"] = t["freq"] + t["bw"] + t["dur"] + t["period"]
    return t


def rejections(cfg):
    """Cost terms of every (new-track detection, open same-transmitter track) pair."""
    out, w = [], cfg.features
    for rid, ds in dets.items():
        tx = {
            id(d): (p.transmitter if p else None)
            for d, p in zip(ds, match(ds, truth[rid].pieces), strict=True)
        }
        order = sorted(ds, key=lambda d: (d.t_start, d.t_start - d.t_end, d.frame_idx, centre(d)))
        tracks, live, owner = [], [], {}
        for d in order:
            live = [t for t in live if d.frame_idx - t.last_frame - 1 <= cfg.max_gap]
            costs = [
                (F.cost(d, t.detections[-w.history :], cfg.max_df, cfg), t.track_id) for t in live
            ]
            ok = [c for c in costs if c[0] <= w.max_cost]
            if ok:
                tid = min(ok)[1]
                next(t for t in live if t.track_id == tid).add(d)
                continue
            out += [
                terms(d, t.detections[-w.history :], cfg)
                for t in live
                if owner[t.track_id] == tx[id(d)]
            ]
            new = F._Open(track_id=len(tracks), last_frame=d.frame_idx)
            new.add(d)
            tracks.append(new)
            live.append(new)
            owner[new.track_id] = tx[id(d)]
    return out


rej = rejections(settings())
print(len(rej), "rejected joins to the drone's own open track")
print("dominant term:", Counter(max(("freq", "bw", "dur", "period"), key=r.get) for r in rej))
for k in ("freq", "bw", "dur", "period", "total"):
    v = sorted(r[k] for r in rej)
    print(
        f"{k:7s} p25 {v[len(v) // 4]:.2f}  median {st.median(v):.2f}  p75 {v[3 * len(v) // 4]:.2f}"
    )

# %% [markdown]
# ## Small grid on val
#
# Coarse: `max_cost` x `w_bw` x `w_period` (the terms that dominate the rejections), then
# `w_freq`, `w_dur`, `history`, `max_gap` one at a time around the best coarse point.

# %%
rows = []
for max_cost, w_bw, w_period in product(
    [1.5, 2.5, 3.5, 5.0], [1.0, 0.5, 0.25, 0.0], [0.5, 0.25, 0.0]
):
    p = dict(max_cost=max_cost, w_bw=w_bw, w_period=w_period)
    rows.append((p, score("features", settings(**p))))
rows.sort(key=lambda r: -r[1]["idf1"])
for p, s in rows[:8]:
    print(p, {k: s[k] for k in ("idf1", "mota", "tracks", "max_tracks_per_tx")})

# %%
best = dict(rows[0][0])
for key, values in [
    ("w_freq", [1.0, 0.5, 2.0]),
    ("w_dur", [0.5, 0.25, 0.0]),
    ("history", [8, 4, 16]),
    ("max_gap", [3, 6]),
]:
    trial = [(v, score("features", settings(**{**best, key: v}))) for v in values]
    for v, s in trial:
        print(key, v, {k: s[k] for k in ("idf1", "mota", "tracks", "max_tracks_per_tx")})
    best[key] = max(trial, key=lambda t: t[1]["idf1"])[0]
tuned = score("features", settings(**best))
print("best", best)
print("tuned   ", tuned)
print("greedy  ", bar)

# %% [markdown]
# ## Is the grid's best a tracker? One track per scene, and purity
#
# The best point keeps one track per scene. Compare with the trivial tracker that puts every
# detection of a scene into one track, and measure **purity**: the share of a track's matched
# detections that belong to its majority true transmitter (1 = no two drones glued together).

# %%
ntx = {rid: len({p.transmitter for p in t.pieces}) for rid, t in truth.items()}
print("true transmitters per val scene:", Counter(ntx.values()), "total", sum(ntx.values()))


def purity(tracks: dict) -> tuple[float, int]:
    pure = total = mixed = 0
    for rid, ts in tracks.items():
        for matched in match_tracks(ts, truth[rid].pieces):
            c = Counter(p.transmitter for p in matched if p)
            if c:
                pure += c.most_common(1)[0][1]
                total += sum(c.values())
                mixed += len(c) > 1
    return pure / total, mixed


one = {
    rid: [to_track(0, sorted(ds, key=lambda d: (d.frame_idx, d.t_start)))]
    for rid, ds in dets.items()
}
candidates = {
    "greedy": (greedy.track, TrackSettings(method="greedy", max_df=15e6, max_gap=3)),
    "features, verdict weights": (F.track, settings()),
    "features, max_cost 2.5 w_bw 0.25 w_period 0": (
        F.track,
        settings(max_cost=2.5, w_bw=0.25, w_period=0.0),
    ),
    "features, grid best": (F.track, settings(**best)),
}
table = {
    name: {rid: fn(ds, cfg) for rid, ds in dets.items()} for name, (fn, cfg) in candidates.items()
}
table["one track per scene"] = one
for name, tracks in table.items():
    m, rep = evaluate_tracks(tracks, truth)
    pur, mixed = purity(tracks)
    tptt = max(map(int, rep["tracks_per_true_transmitter"]))
    n = sum(map(len, tracks.values()))
    print(
        f"{name:45s} idf1 {m['idf1']:.3f}  tracks {n:3d}  max tracks/tx {tptt:2d}  "
        f"purity {pur:.3f}  mixed tracks {mixed}"
    )

# %% [markdown]
# ## Conclusion
#
# Features starts a new track for most detections because one true transmitter is one **drone**
# (gt_track_id), and a drone's links differ in bandwidth and hop in frequency: the bandwidth term
# alone is the largest term in about half of the rejected joins to the drone's own open track
# (median 1.2, a ~3.3x bandwidth ratio), then the period term; the median total is 3.4 against
# `max_cost` 1.5. Not a code bug: the module docstring says it follows a link, not a drone.
#
# Loosening the cost lifts val idf1 only by gluing the drones of a scene together: idf1 rises
# while purity falls, and the grid's best (one track per scene, idf1 0.736) equals the trivial
# tracker that puts a whole scene in one track, which also beats greedy (0.566). With 1-2 drones
# per scene, idf1 alone cannot rank trackers here; purity and tracks per true transmitter must sit
# next to it. No weights lift features above greedy without merging drones, so no tuned config is
# proposed: the #17 verdict stays features below greedy (2026-12-06-as-4-features-scenes).
# Journal: docs/experiments/2026-12-06-as-4-features-tuning-val.yaml.
