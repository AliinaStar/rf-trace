"""P2-4 (#16), P2-2 (#14): how do the chain's numbers fall with SNR, and what is X for R1?

R1 (docs/one-pager.md §6): track-level accuracy of the drone model > 90 % at SNR >= X dB. D8 is
decided (#14): no level reaches 0.9, so there is no X and R1 is reported as not met, with this
curve. The notebook still prints the lowest level from which `acc_vote` stays above 0.9 (none
so far), for a later run trained on noisy copies.

Reads only what `python -m rftrace.evaluate` wrote for a chain (stages 3, 4, 5 and e2e, one
split), so it needs no data and no Kaggle:

    uv run python scripts/kaggle_pull_data.py --out data/eval/noise <the chain's kernels>
    for s in 3 4 5 e2e; do
        uv run python -m rftrace.evaluate --stage $s --data-dir data/eval/noise \\
            --out runs/evaluate/noise
    done
    uv run python notebooks/05_classify/01_mh_snr_curves.py runs/evaluate/noise

Several evaluate folders, one per chain on the same noisy copies (e.g. the oracle chain and the
YOLO chain), are drawn side by side, and the gap of `acc_e2e` between the first and each other
chain is printed per level: what the cascade loses at each SNR (P2-8):

    uv run python notebooks/05_classify/01_mh_snr_curves.py runs/evaluate/noise \\
        runs/evaluate/yolo-noise

The SNR of a noisy copy is nominal (D12, decided): the level of the added noise against the recording,
which already has noise of its own. On the oracle chain stages 3 and 4 see only the true boxes,
so their lines are flat; only stage 5 reads the noisy pictures. One folder: writes
`snr_curves_<split>.png` and `.json` next to its evaluate files; several: writes
`snr_curves_<first>_vs_<others>_<split>.png` and `.json` into the first folder's parent.
"""

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

SHOW = "ipykernel" in sys.modules  # inline in Jupyter; only saved from the terminal
EVAL_DIRS = (
    [Path(a) for a in sys.argv[1:]]
    if len(sys.argv) > 1 and not SHOW
    else [Path("runs/evaluate/noise")]
)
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


def fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


# %%
chains = {d.name: {lb: by_snr(d, tag, m, SPLIT) for lb, tag, m in LINES} for d in EVAL_DIRS}
for chain, curves in chains.items():
    print(f"== {chain}")
    missing = [label for label, pts in curves.items() if not pts]
    if missing:
        print(f"no numbers for: {', '.join(missing)}")
    levels = sorted({snr for pts in curves.values() for snr in pts})
    print("snr_db  " + "  ".join(f"{label.split(' (')[0]:>16}" for label in curves))
    for snr in levels:
        print(f"{snr:6g}  " + "  ".join(f"{fmt(curves[label].get(snr)):>16}" for label in curves))

# %% [markdown]
# Lowest level above 0.9 for R1 (D8 decided: none so far): the lowest level from which `acc_vote` stays above 0.9. With oracle
# detections this is the classifier's own limit; on the YOLO chain `acc_e2e` is the number R1
# would be checked against.

# %%
x = {}
for chain, curves in chains.items():
    x_vote = lowest_level_above(curves["acc_vote (stage 5)"], R1_ACC)
    x_e2e = lowest_level_above(curves["acc_e2e"], R1_ACC)
    x[chain] = {"x_acc_vote_db": x_vote, "x_acc_e2e_db": x_e2e}
    for name, label, level in (
        ("acc_vote", "acc_vote (stage 5)", x_vote),
        ("acc_e2e", "acc_e2e", x_e2e),
    ):
        if not curves[label]:
            print(f"{chain}: no {name} yet, so no X from it")
        elif level is None:
            print(f"{chain}: {name} is not above {R1_ACC} at the top level: no X from this run")
        else:
            print(f"{chain}: {name} > {R1_ACC} from {level:g} dB up")

# %% [markdown]
# With several chains: `acc_e2e` of the first chain minus each other's, per level. On the oracle
# chain against the YOLO chain this is what detection errors cost at that SNR.

# %%
first = next(iter(chains))
gaps = {}
for chain in list(chains)[1:]:
    ref, other = chains[first]["acc_e2e"], chains[chain]["acc_e2e"]
    gaps[chain] = {snr: ref[snr] - other[snr] for snr in sorted(ref) if snr in other}
    print(f"acc_e2e gap, {first} - {chain}:")
    for snr, gap in gaps[chain].items():
        print(f"  {snr:6g} dB  {gap:+.3f}")

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
styles = ["-", "--", ":", "-."]
levels = sorted({snr for curves in chains.values() for pts in curves.values() for snr in pts})
for n, (chain, curves) in enumerate(chains.items()):
    for k, (label, pts) in enumerate(curves.items()):
        if pts:
            name = label if len(chains) == 1 else f"{label}, {chain}"
            ax.plot(list(pts), list(pts.values()), marker="o", color=f"C{k}",
                    linestyle=styles[n % len(styles)], label=name)  # fmt: skip
ax.axhline(R1_ACC, color="0.5", linestyle="--", linewidth=1)
ax.text(levels[0] if levels else 0, R1_ACC + 0.01, "R1: 0.9", color="0.4", fontsize=8)
if len(chains) == 1 and x[first]["x_acc_vote_db"] is not None:
    ax.axvline(x[first]["x_acc_vote_db"], color="0.5", linestyle=":", linewidth=1)
ax.set_xlabel("SNR of the added noise, dB (nominal, D12)")
ax.set_ylabel("share")
ax.set_ylim(-0.02, 1.02)
ax.set_title(f"{' vs '.join(chains)}, {SPLIT}")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))  # off the lines
fig.tight_layout()
if len(EVAL_DIRS) == 1:
    out, stem = EVAL_DIRS[0], f"snr_curves_{SPLIT}"
else:
    out, stem = EVAL_DIRS[0].parent, f"snr_curves_{'_vs_'.join(chains)}_{SPLIT}"
png = out / f"{stem}.png"
fig.savefig(png, dpi=150)
summary = {
    "split": SPLIT,
    "chains": {
        chain: {
            "curves": {k: {str(s): v for s, v in pts.items()} for k, pts in curves.items()},
            **x[chain],
        }
        for chain, curves in chains.items()
    },
    "acc_e2e_gap": {c: {str(s): g for s, g in pts.items()} for c, pts in gaps.items()},
}
if len(chains) == 1:  # the one-chain layout of the first version, kept for its readers
    summary = {"split": SPLIT, **summary["chains"][first]}
(out / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"-> {png}")
if SHOW:
    plt.show()
