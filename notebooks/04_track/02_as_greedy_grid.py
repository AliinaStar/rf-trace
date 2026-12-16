# %% [markdown]
# # Does a tuned `max_df` x `max_gap` make greedy beat the #41 setting (15 MHz, 3) on val?
#
# - **Owner:** as
# - **Stage:** 4
# - **Status:** frozen
# - **Inputs:** oracle detections, frames/*/meta.json and raw/*.json of two chains, pulled with
#   `scripts/kaggle_pull_data.py` into `data/eval/` (never into a stage folder):
#   - scenes: `martahr/rftrace-2026-12-04-mh-2-stft-512-scenes` (frames meta),
#     `alinastarchenko/rftrace-2026-12-06-as-3-oracle-scenes` (detections), raw/*.json of
#     `martahr/rftrace-scenes-v0` (labels);
#   - RFUAV: `martahr/rftrace-2026-12-01-mh-2-stft-512` (frames meta, raw/*.json),
#     `martahr/rftrace-2026-12-01-mh-3-oracle` (detections).
# - **Answer:** no. On scenes no point beats it (idf1 rises only as purity falls); on RFUAV the
#   points that beat it by the letter (max_df >= 20 MHz) widen the gate until a record is one
#   track, which RFUAV cannot penalise (one transmitter per record) and which glues the drones of
#   a scene together (purity 0.74-0.75 at the same settings).
#
# #122. Greedy was never tuned: 15 MHz / 3 frames is the #41 starting point. On scenes it merges
# drones (val purity 0.82, test 0.62), on RFUAV it splits one transmitter into 4-15 tracks.
# The grid is scored on **val only** (test is never used to select), CPU only, stage 4 core +
# `rftrace.evaluate` scoring. idf1 alone rewards merging (01_as_features_tuning.py), so every
# point is read with purity (scenes) and tracks per true transmitter (both) next to it.
#
# A point **beats** the #41 setting on a dataset when, on val, its idf1 is higher **and** it
# does not merge more (purity not lower) **and** it does not split more (mean tracks per true
# transmitter not higher). On RFUAV a record holds one transmitter, so purity is 1 by
# construction and only the last two count.

# %%
import os
from collections import Counter
from itertools import product
from pathlib import Path

from rftrace.config import TrackSettings
from rftrace.contracts import read_detections
from rftrace.evaluate.__main__ import load_truth
from rftrace.evaluate.scores import evaluate_tracks
from rftrace.evaluate.truth import match_tracks
from rftrace.track import greedy
from rftrace.track.common import to_track

DATA = {
    "scenes": Path(os.environ.get("RFTRACE_SCENES_DATA", "data/eval/grid-scenes")),
    "rfuav": Path(os.environ.get("RFTRACE_RFUAV_DATA", "data/eval/grid-rfuav")),
}
SPLIT = "val"
BASE = (15e6, 3)  # #41: configs/trk_greedy.yaml, configs/trk_greedy_scenes.yaml

truth, dets = {}, {}
for name, folder in DATA.items():
    truth[name] = load_truth(folder, SPLIT)
    dets[name] = {rid: read_detections(folder / "detections" / f"{rid}.csv") for rid in truth[name]}
    ntx = sum(len({p.transmitter for p in t.pieces}) for t in truth[name].values())
    n = sum(map(len, dets[name].values()))
    print(f"{name}: {len(truth[name])} val records, {n} detections, {ntx} true transmitters")

# %% [markdown]
# ## Scoring
#
# - **idf1**, `rftrace.evaluate` (the stage 4 metric);
# - **purity**: share of a track's matched detections that belong to its majority true
#   transmitter (1 = no two transmitters glued together); **mixed**: tracks with more than one;
# - **tracks per true transmitter**: mean and max over the true transmitters, from the
#   evaluation report.


# %%
def purity(tracks: dict, tr: dict) -> tuple[float, int]:
    pure = total = mixed = 0
    for rid, ts in tracks.items():
        for matched in match_tracks(ts, tr[rid].pieces):
            c = Counter(p.transmitter for p in matched if p)
            if c:
                pure += c.most_common(1)[0][1]
                total += sum(c.values())
                mixed += len(c) > 1
    return pure / total, mixed


def score_tracks(name: str, tracks: dict) -> dict:
    metrics, report = evaluate_tracks(tracks, truth[name])
    hist = {int(k): v for k, v in report["tracks_per_true_transmitter"].items()}
    pur, mixed = purity(tracks, truth[name])
    return {
        "idf1": round(metrics["idf1"], 4),
        "purity": round(pur, 4),
        "mixed": mixed,
        "tracks": sum(map(len, tracks.values())),
        "tptt_mean": round(sum(k * v for k, v in hist.items()) / sum(hist.values()), 3),
        "tptt_max": max(hist),
        "mota": round(report["mota"], 4),
    }


def score(name: str, max_df: float, max_gap: int) -> dict:
    cfg = TrackSettings(method="greedy", max_df=max_df, max_gap=max_gap)
    return score_tracks(name, {rid: greedy.track(ds, cfg) for rid, ds in dets[name].items()})


base = {name: score(name, *BASE) for name in DATA}
one = {
    name: score_tracks(
        name,
        {
            rid: [to_track(0, sorted(ds, key=lambda d: (d.frame_idx, d.t_start)))]
            for rid, ds in dets[name].items()
        },
    )
    for name in DATA
}
for name in DATA:
    print(f"{name:6s} #41 setting    ", base[name])
    print(f"{name:6s} one track/record", one[name])

# %% [markdown]
# ## The grid
#
# `max_df` from 0.5 MHz (narrower than most boxes) to 50 MHz (half the 100 MHz band);
# `max_gap` from 0 (a track dies on its first empty frame) to 20 frames (200 ms).

# %%
MAX_DF = [0.5e6, 1e6, 2e6, 3e6, 5e6, 7.5e6, 10e6, 15e6, 20e6, 30e6, 50e6]
MAX_GAP = [0, 1, 2, 3, 5, 8, 12, 20]

grid = {
    name: {(df, gap): score(name, df, gap) for df, gap in product(MAX_DF, MAX_GAP)} for name in DATA
}


def table(name: str, key: str) -> None:
    print(f"{name}: {key} (rows max_df MHz, columns max_gap)")
    print("        " + "".join(f"{g:>8d}" for g in MAX_GAP))
    for df in MAX_DF:
        cells = "".join(f"{grid[name][(df, g)][key]:>8}" for g in MAX_GAP)
        print(f"{df / 1e6:>6.1f}  {cells}")


for name in DATA:
    for key in ("idf1", "purity", "tptt_mean"):
        table(name, key)
        print()

# %% [markdown]
# ## Which points beat the #41 setting by both measures?


# %%
def beats(s: dict, b: dict) -> bool:
    return s["idf1"] > b["idf1"] and s["purity"] >= b["purity"] and s["tptt_mean"] <= b["tptt_mean"]


winners = {}
for name in DATA:
    ok = sorted(
        ((p, s) for p, s in grid[name].items() if beats(s, base[name])),
        key=lambda t: -t[1]["idf1"],
    )
    winners[name] = ok
    print(f"{name}: {len(ok)} of {len(grid[name])} points beat (15 MHz, 3) by both measures")
    for (df, gap), s in ok[:8]:
        print(f"   max_df {df / 1e6:5.1f} MHz  max_gap {gap:2d}  {s}")

# %% [markdown]
# ## The trade-off: idf1 against purity and splitting
#
# The best idf1 of each column of the grid, to see what the measures trade.

# %%
for name in DATA:
    best = max(grid[name].items(), key=lambda t: t[1]["idf1"])
    print(
        f"{name}: best idf1 anywhere at max_df {best[0][0] / 1e6} MHz, gap {best[0][1]}:", best[1]
    )
    pure = [(p, s) for p, s in grid[name].items() if s["purity"] >= base[name]["purity"]]
    bp = max(pure, key=lambda t: t[1]["idf1"])
    print(f"{name}: best idf1 with purity >= #41: {bp[0][0] / 1e6} MHz, gap {bp[0][1]}:", bp[1])

# %% [markdown]
# ## Do the RFUAV winners hold on scenes?
#
# RFUAV cannot show merging: a record holds one transmitter. Score every RFUAV winner on scenes.

# %%
for (df, gap), s in sorted(winners["rfuav"], key=lambda t: t[0]):
    sc = grid["scenes"][(df, gap)]
    print(
        f"max_df {df / 1e6:5.1f} MHz gap {gap:2d}: "
        f"rfuav idf1 {s['idf1']:.3f} tptt {s['tptt_mean']:6.2f}"
        f" | scenes idf1 {sc['idf1']:.3f} purity {sc['purity']:.3f} mixed {sc['mixed']:2d}"
        f" beats {beats(sc, base['scenes'])}"
    )

# %% [markdown]
# ## Conclusion
#
# **No: tuned greedy does not beat the #41 setting (15 MHz, 3) on val.**
#
# - **Scenes** (15 val scenes, 26 drones): no point of the 88 beats it by both measures. Along
#   `max_df` idf1 and purity trade one for the other (0.5 MHz: idf1 0.34, purity 0.97; 50 MHz:
#   idf1 0.74 = one track per scene, purity 0.74); `max_gap` barely matters. Among the points
#   with purity at least the #41 one (0.823), the #41 setting has the highest idf1: it is on the
#   idf1-purity front already, so the merging seen on test (purity 0.62) is not a tuning miss of
#   greedy: a nearest-centre gate cannot separate two drones whose links overlap in frequency.
# - **RFUAV** (19 val records, one transmitter each): 23 points beat it by the letter, all with
#   `max_df` >= 20 MHz; the best (50 MHz, any gap) gives idf1 0.94 with 22 tracks for 19
#   records, i.e. the trivial one track per record (idf1 1.0). RFUAV cannot penalise merging
#   (purity 1 by construction), and the same settings on scenes drop purity to 0.74-0.75 and
#   beat nothing there. A setting chosen on RFUAV alone would use the knowledge that a record has
#   one transmitter, which the chain does not have.
#
# So no `trk_greedy_v2*.yaml`, no stage 4/5 rerun: the test rows of docs/results.md stay. A
# better tracker needs a cue other than centre frequency (the `features` tracker failed on
# bandwidth/hopping, 01_as_features_tuning.py), which is out of #122's scope.
# Journal: docs/experiments/2026-12-13-as-4-greedy-grid-val.yaml.
