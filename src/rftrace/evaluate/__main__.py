"""Evaluate a stage's output against the labelled boxes (P2-4, #16).

    python -m rftrace.evaluate --stage 4 --data-dir data [--split test] [--out <dir>]
    python -m rftrace.evaluate --stage 5 --backend lstm --data-dir data  # acc_lstm too

Reads `<data-dir>/raw/<id>.json` (truth: boxes with model and transmitter, split, snr_db),
`<data-dir>/frames/<id>/meta.json` (the frame geometry the boxes are cut with) and the stage's
output: `detections/` (stage 3), `tracks/` (stage 4), `tracks/` + `results/` (stage 5). Needs no
pictures and no IQ, so it runs on a laptop on the pulled outputs, or in a kernel.

Writes the journal metrics (`write_metrics` in a kernel, else `<out>/metrics.json`), the
diagnostics with their per-SNR split (`evaluate_stage<N>_<split>.json`) and a plot of the
metrics over SNR (`snr_stage<N>_<split>.png`, if matplotlib is installed). The scoring is in
`rftrace.evaluate.scores` (pure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from rftrace.classify.data import model_classes
from rftrace.contracts import (
    read_detections,
    read_frames_meta,
    read_raw_meta,
    read_results,
    read_tracks,
)
from rftrace.evaluate.scores import (
    RecordTruth,
    evaluate_detections,
    evaluate_e2e,
    evaluate_results,
    evaluate_tracks,
    stage_losses,
)
from rftrace.evaluate.truth import true_pieces
from rftrace.runtime import SPLITS, diagnostics_dir, run_dir, write_metrics

DEFAULT_SUBSET = Path("configs/data_rfuav_subset.yaml")
# Shares drawn over SNR, per stage: (where in the report, the metric name).
CURVES = {
    "3": ["precision", "recall"],
    "4": ["idf1", "mota"],
    "5": ["acc_frame", "acc_vote", "acc_lstm"],  # acc_lstm only with --backend lstm
    "e2e": ["acc_e2e"],
}


class EvalError(Exception):
    """An evaluation that cannot run; the message is for the person running it."""


def load_truth(data_dir: Path, split: str) -> dict[str, RecordTruth]:
    """Truth of every record of `split` (or all) that has frames."""
    records = {}
    for meta_path in sorted((data_dir / "frames").glob("*/meta.json")):
        rid = meta_path.parent.name
        raw_path = data_dir / "raw" / f"{rid}.json"
        if not raw_path.exists():
            raise EvalError(f"{raw_path} not found: the truth is in raw/")
        raw = read_raw_meta(raw_path)
        if split != "all" and raw.split != split:
            continue
        records[rid] = RecordTruth(rid, raw.snr_db, true_pieces(raw, read_frames_meta(meta_path)))
    if not records:
        raise EvalError(f"no records of split {split!r} with frames under {data_dir}")
    return records


def _read_each(folder: Path, suffix: str, ids, reader) -> dict:
    out = {}
    for rid in ids:
        path = folder / f"{rid}{suffix}"
        if not path.exists():
            raise EvalError(f"{path} not found: run that stage first")
        out[rid] = reader(path)
    return out


def evaluate(
    stage: str,
    data_dir: Path,
    split: str,
    subset: Path,
    reference: Path | None = None,
    backend: str = "vote",
) -> tuple[dict, dict]:
    if stage == "e2e":
        return evaluate_chain(data_dir, split, subset, reference, backend)
    records = load_truth(data_dir, split)
    if stage == "3":
        dets = _read_each(data_dir / "detections", ".csv", records, read_detections)
        return evaluate_detections(dets, records)
    tracks = _read_each(data_dir / "tracks", ".json", records, read_tracks)
    if stage == "4":
        return evaluate_tracks(tracks, records)
    results = _read_each(data_dir / "results", ".json", records, read_results)
    classes = model_classes(yaml.safe_load(subset.read_text(encoding="utf-8")) or {})
    return evaluate_results(tracks, results, records, classes, backend)


def chain_numbers(
    data_dir: Path, split: str, subset: Path, backend: str = "vote"
) -> dict[str, float | None]:
    """One number per stage of a chain's outputs: recall and precision of the detections,
    `idf1`, `acc_vote` (and `acc_lstm` for an `lstm` chain), and `acc_e2e`."""
    _, det = evaluate("3", data_dir, split, subset)
    trk, _ = evaluate("4", data_dir, split, subset)
    cls, _ = evaluate("5", data_dir, split, subset, backend=backend)
    e2e, _ = evaluate_e2e_only(data_dir, split)
    out = {
        "stage3_recall": det["recall"],
        "stage3_precision": det["precision"],
        "stage4_idf1": trk["idf1"],
        "stage5_acc_vote": cls["acc_vote"],
    }
    if backend == "lstm":
        out["stage5_acc_lstm"] = cls["acc_lstm"]
    return {**out, "acc_e2e": e2e["acc_e2e"]}


def evaluate_e2e_only(data_dir: Path, split: str) -> tuple[dict, dict]:
    records = load_truth(data_dir, split)
    tracks = _read_each(data_dir / "tracks", ".json", records, read_tracks)
    results = _read_each(data_dir / "results", ".json", records, read_results)
    return evaluate_e2e(tracks, results, records)


def evaluate_chain(
    data_dir: Path, split: str, subset: Path, reference: Path | None, backend: str = "vote"
) -> tuple[dict, dict]:
    """`acc_e2e` of the chain in `data_dir`; with `reference` (the oracle chain on the same
    records) also the accuracy lost at each stage, reference minus this chain. Both chains are
    scored with `backend`; a `vote` run's `type_pred` is its majority vote, so a vote reference
    scored as `lstm` gives `acc_lstm` = its `acc_vote`."""
    metrics, report = evaluate_e2e_only(data_dir, split)
    if reference is not None:
        report["stage_losses"] = stage_losses(
            chain_numbers(data_dir, split, subset, backend),
            chain_numbers(reference, split, subset, backend),
        )
    return metrics, report


def curves(stage: str, metrics: dict, report: dict) -> dict[str, dict[str, float]]:
    """Metric name -> {snr: value} for the plot."""
    out = {}
    for name in CURVES[stage]:
        if f"{name}_by_snr" in metrics:
            pts = {str(k): v for k, v in metrics[f"{name}_by_snr"].items()}
        else:
            pts = {k: r.get(name) for k, r in report.get("by_snr", {}).items()}
        pts = {k: v for k, v in pts.items() if v is not None}  # a share of nothing is None
        if pts:
            out[name] = pts
    return out


def plot(points: dict[str, dict[str, float]], title: str, path: Path) -> Path | None:
    """One line per metric over SNR; None without matplotlib or with no SNR known."""
    if not points:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot", file=sys.stderr)
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name, pts in points.items():
        xs = sorted(pts, key=float)
        ax.plot([float(x) for x in xs], [pts[x] for x in xs], marker="o", label=name)
    ax.set_xlabel("SNR (dB)")
    lowest = min(v for pts in points.values() for v in pts.values())
    ax.set_ylim(min(0.0, lowest) - 0.02, 1.02)  # MOTA drops below 0 on a noisy run
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rftrace.evaluate", description=__doc__)
    p.add_argument("--stage", required=True, choices=sorted(CURVES), help="stage to evaluate")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", choices=[*SPLITS, "all"], default="test")
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET, help="stage 5: model list")
    p.add_argument("--out", type=Path, help="off Kaggle: where to write (default runs/evaluate)")
    p.add_argument(
        "--reference-dir",
        type=Path,
        help="e2e: the oracle chain's data folder; adds the accuracy lost at each stage",
    )
    p.add_argument(
        "--backend",
        choices=["vote", "lstm"],
        default="vote",
        help="stage 5 and e2e: the run's classify.backend; lstm also scores acc_lstm (type_pred)",
    )
    args = p.parse_args(argv)

    try:
        metrics, report = evaluate(
            args.stage, args.data_dir, args.split, args.subset, args.reference_dir, args.backend
        )
    except (EvalError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    stage_tag = "e2e" if args.stage == "e2e" else f"stage{args.stage}"
    tag = f"{stage_tag}_{args.split}"
    in_kernel = run_dir() is not None
    out = diagnostics_dir() if in_kernel else (args.out or Path("runs") / "evaluate")
    out.mkdir(parents=True, exist_ok=True)
    if in_kernel:
        write_metrics(metrics)
    else:
        (out / f"metrics_{tag}.json").write_text(
            json.dumps(metrics, indent=2, default=str), encoding="utf-8"
        )
    (out / f"evaluate_{tag}.json").write_text(
        json.dumps({"stage": args.stage, "split": args.split, **report}, indent=2), "utf-8"
    )
    png = plot(curves(args.stage, metrics, report), f"stage {args.stage}, {args.split}",
               out / f"snr_{tag}.png")  # fmt: skip
    print(json.dumps({"stage": args.stage, "split": args.split, **metrics}, indent=2, default=str))
    print(f"diagnostics -> {out}" + (f", plot {png.name}" if png else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
