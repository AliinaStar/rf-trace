"""Render docs/experiments/*.yaml into a single Markdown table at docs/experiments.md."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = ROOT / "docs" / "experiments"
OUT = ROOT / "docs" / "experiments.md"

COLUMNS = ["run_id", "stage", "who", "question", "metrics", "baseline", "status", "conclusion"]


def load_entries() -> list[dict]:
    entries = []
    for path in sorted(ENTRIES.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        entry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entry.setdefault("run_id", path.stem)
        entries.append(entry)
    return entries


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value).replace("|", "\|").replace("\n", " ")


def render(entries: list[dict]) -> str:
    lines = [
        "# Experiments",
        "",
        "Generated from `docs/experiments/*.yaml` by `scripts/journal.py`; do not edit by hand.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] * len(COLUMNS)) + "|",
    ]
    for entry in entries:
        lines.append("| " + " | ".join(fmt(entry.get(c)) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    entries = load_entries()
    OUT.write_text(render(entries), encoding="utf-8")
    print(f"{len(entries)} entries -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
