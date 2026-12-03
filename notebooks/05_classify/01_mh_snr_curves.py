"""P2-4 (#16), P2-2 (#14): how do the chain's numbers fall with SNR, and what is X for R1?

R1 (docs/one-pager.md §6): track-level accuracy of the drone model > 90 % at SNR >= X dB. X is
fixed from this curve **(D8)**: here it is the lowest level from which `acc_vote` stays above
0.9 at every higher level of the run. The number this notebook prints is a candidate for X,
not X: both of us decide it in the P2-2 meeting.

Reads only what `python -m rftrace.evaluate` wrote for one chain (stages 3, 4, 5 and e2e, one
split), so it needs no data and no Kaggle:

    uv run python scripts/kaggle_pull_data.py --out data/eval/noise <the chain's kernels>
    for s in 3 4 5 e2e; do
        uv run python -m rftrace.evaluate --stage $s --data-dir data/eval/noise \\
            --out runs/evaluate/noise
    done
    uv run python notebooks/05_classify/01_mh_snr_curves.py runs/evaluate/noise

The SNR of a noisy copy is nominal (D12): the level of the added noise against the recording,
which already has noise of its own. On the oracle chain stages 3 and 4 see only the true boxes,
so their lines are flat; only stage 5 reads the noisy pictures. Writes `snr_curves_<split>.png`
and `snr_curves_<split>.json` next to the evaluate files.
"""

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

SHOW = "ipykernel" in sys.modules  # inline in Jupyter; only saved from the terminal
EVAL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 and not SHOW else Path("runs/evaluate/noise")
SPLIT = "test"
R1_ACC = 0.9  # R1: track-level accuracy above 90 %

# One line per number: (label, evaluate tag, metric). Stage 3 has no `*_by_snr` in its metrics,
# so its per-SNR recall comes from the report.
LINES = [
    ("detection recall (stage 3)", "stage3", "recall"),
    ("idf1 (stage 4)", "stage4", "idf1"),
    ("acc_frame (stage 5)", "stage5", "acc_frame"),
    ("acc_vote (stage 5)", "stage5", "acc_vote"),
    ("acc_e2e", "e2e", "acc_e2e"),
]


def by_snr(eval_dir: Path, tag: str, metric: str, split: str) -> dict[float, float]:
    """{snr_db: value} of one metric, from `metrics_<tag>_<split>.json` or else the report."""
    metrics_file = eval_dir / f"metrics_{tag}_{split}.json"
    report_file = eval_dir / f"evaluate_{tag}_{split}.json"
    if not metrics_file.exists():
        return {}
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    if f"{metric}_by_snr" in metrics:
        pts = metrics[f"{metric}_by_snr"]
    else:
        report = json.loads(report_file.read_text(encoding="utf-8"))
        pts = {k: r.get(metric) for k, r in report.get("by_snr", {}).items()}
    return {
        float(k): v for k, v in sorted(pts.items(), key=lambda kv: float(kv[0])) if v is not None
    }


def lowest_level_above(points: dict[float, float], threshold: float) -> float | None:
    """The lowest SNR from which every level up to the top is above `threshold`, or None."""
    x = None
    for snr in sorted(points, reverse=True):
        if points[snr] <= threshold:
            break
        x = snr
    return x


# %%
curves = {label: by_snr(EVAL_DIR, tag, metric, SPLIT) for label, tag, metric in LINES}
missing = [label for label, pts in curves.items() if not pts]
if missing:
    print(f"no numbers in {EVAL_DIR} for: {', '.join(missing)}")
levels = sorted({snr for pts in curves.values() for snr in pts})
print("snr_db  " + "  ".join(f"{label.split(' (')[0]:>16}" for label in curves))
for snr in levels:
    row = [curves[label].get(snr) for label in curves]
    print(f"{snr:6g}  " + "  ".join(f"{'—' if v is None else f'{v:.3f}':>16}" for v in row))

# %% [markdown]
# Candidate X for R1 (D8): the lowest level from which `acc_vote` stays above 0.9. With oracle
# detections this is the classifier's own limit; on the YOLO chain `acc_e2e` is the number R1
# would be checked against.

# %%
x_vote = lowest_level_above(curves["acc_vote (stage 5)"], R1_ACC)
x_e2e = lowest_level_above(curves["acc_e2e"], R1_ACC)
print(f"acc_vote > {R1_ACC} from {x_vote} dB up" if x_vote is not None else
      f"acc_vote is not above {R1_ACC} at the top level: no X from this run")  # fmt: skip
print(f"acc_e2e > {R1_ACC} from {x_e2e} dB up" if x_e2e is not None else
      f"acc_e2e is not above {R1_ACC} at the top level")  # fmt: skip

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
for label, pts in curves.items():
    if pts:
        ax.plot(list(pts), list(pts.values()), marker="o", label=label)
ax.axhline(R1_ACC, color="0.5", linestyle="--", linewidth=1)
ax.text(levels[0] if levels else 0, R1_ACC + 0.01, "R1: 0.9", color="0.4", fontsize=8)
if x_vote is not None:
    ax.axvline(x_vote, color="0.5", linestyle=":", linewidth=1)
ax.set_xlabel("SNR of the added noise, dB (nominal, D12)")
ax.set_ylabel("share")
ax.set_ylim(-0.02, 1.02)
ax.set_title(f"{EVAL_DIR.name}, {SPLIT}")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))  # off the lines
fig.tight_layout()
png = EVAL_DIR / f"snr_curves_{SPLIT}.png"
fig.savefig(png, dpi=150)
(EVAL_DIR / f"snr_curves_{SPLIT}.json").write_text(
    json.dumps(
        {
            "split": SPLIT,
            "curves": {k: {str(s): v for s, v in pts.items()} for k, pts in curves.items()},
            "x_acc_vote_db": x_vote,
            "x_acc_e2e_db": x_e2e,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"-> {png}")
if SHOW:
    plt.show()
