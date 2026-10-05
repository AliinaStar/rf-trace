"""Validate docs/experiments/*.yaml and render them into docs/experiments.md.

The page has two tables: "Current state" (latest finished run per stage) and the full journal.
Invalid entries fail the script, so CI catches them (docs/experiments/README.md lists the rules).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ROOT / "docs" / "experiments"
OUT = ROOT / "docs" / "experiments.md"

WHO = {"as", "mh"}
STATUSES = {"planned", "done", "failed", "discarded"}
# Stage -> allowed metric names; None = free-form (checks and generator studies).
METRICS: dict[str, set[str] | None] = {
    "0": None,
    "1": None,
    "2": None,
    "3": {"map50"},
    "4": {"idf1"},
    "5": {"acc_frame", "acc_vote", "acc_lstm", "gain_pp"},
    "6": {"acc_fp"},
    "scenes": None,
    "e2e": {"acc_e2e"},
}
STAGE_NAMES = {
    "0": "checks",
    "1": "read",
    "2": "STFT",
    "3": "detector",
    "4": "tracker",
    "5": "track classifier",
    "6": "fingerprint",
    "scenes": "scene generator",
    "e2e": "whole chain",
}
REQUIRED_WHEN_DONE = ["commit", "config", "inputs"]
RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}-(as|mh)-[a-z0-9-]+$")

COLUMNS = ["run_id", "stage", "who", "question", "metrics", "baseline", "status", "conclusion"]


def load_entries() -> list[dict]:
    entries = []
    for path in sorted(ENTRIES.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        entry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entry["_file"] = path.stem
        entries.append(entry)
    return entries


def validate(entry: dict) -> list[str]:
    """Return a list of human-readable problems; empty means the entry is valid."""
    name = entry.get("_file", "?")
    errors = []
    run_id = entry.get("run_id")
    if run_id != name:
        errors.append(f"{name}: run_id must equal the file name, got {run_id!r}")
    if not RUN_ID.match(name):
        errors.append(f"{name}: file name must be YYYY-MM-DD-<as|mh>-<stage>-<slug>")
    if entry.get("who") not in WHO:
        errors.append(f"{name}: who must be one of {sorted(WHO)}, got {entry.get('who')!r}")
    if entry.get("status") not in STATUSES:
        errors.append(f"{name}: status must be one of {sorted(STATUSES)}")
    stage = str(entry.get("stage"))
    if stage not in METRICS:
        errors.append(f"{name}: stage must be one of {list(METRICS)}, got {stage!r}")
    else:
        allowed = METRICS[stage]
        for key in entry.get("metrics") or {}:
            base = key.removesuffix("_by_snr")
            if allowed is not None and base not in allowed:
                errors.append(f"{name}: metric {key!r} not allowed for stage {stage}")
    if entry.get("status") == "done":
        for field in REQUIRED_WHEN_DONE:
            if not entry.get(field):
                errors.append(f"{name}: a done run needs {field!r}")
    return errors


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return ", ".join(f"{k}={fmt(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(fmt(v) for v in value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def current_state(entries: list[dict]) -> list[str]:
    lines = [
        "## Current state",
        "",
        "Latest finished (`done`) run per stage.",
        "",
        "| stage | latest run | who | metrics |",
        "|---|---|---|---|",
    ]
    for stage, label in STAGE_NAMES.items():
        done = [e for e in entries if str(e.get("stage")) == stage and e.get("status") == "done"]
        if done:
            last = max(done, key=lambda e: e["_file"])
            row = [last["_file"], fmt(last.get("who")), fmt(last.get("metrics"))]
        else:
            row = ["not started", "", ""]
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    return lines


def render(entries: list[dict]) -> str:
    lines = [
        "# Experiments",
        "",
        "Generated from `docs/experiments/*.yaml` by `scripts/journal.py`; do not edit by hand.",
        "",
        *current_state(entries),
        "",
        "## All runs",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] * len(COLUMNS)) + "|",
    ]
    for entry in entries:
        lines.append("| " + " | ".join(fmt(entry.get(c)) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    entries = load_entries()
    errors = [e for entry in entries for e in validate(entry)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)
    OUT.write_text(render(entries), encoding="utf-8", newline="\n")
    print(f"{len(entries)} entries -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
