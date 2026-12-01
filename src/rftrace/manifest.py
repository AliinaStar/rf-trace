"""`manifest.json`: the receipt every Kaggle stage run writes; the journal entry is copied from it.

This module is also the one source of the journal rules that a manifest shares with
`docs/experiments/*.yaml`: the run_id pattern, the stage codes and the metric names allowed per
stage (docs/experiments/README.md). scripts/journal.py imports them from here.

The notebook runner (kaggle/notebook_runner.py.j2) writes a different, notebook-only manifest;
this schema is for pipeline stage runs.
"""

import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}-(as|mh)-[a-z0-9-]+$")

# Stage code -> allowed metric names; None = free-form (checks and generator studies).
# A metric may also be given per SNR level as `<name>_by_snr: {snr_db: value}`.
STAGE_METRICS: dict[str, frozenset[str] | None] = {
    "0": None,
    "1": None,
    "2": None,
    "3": frozenset({"map50"}),
    "4": frozenset({"idf1"}),
    "5": frozenset({"acc_frame", "acc_vote", "acc_lstm", "gain_pp"}),
    "6": frozenset({"acc_fp"}),
    "scenes": None,
    "e2e": frozenset({"acc_e2e"}),
}
BY_SNR = "_by_snr"


def stage_code(value: object) -> object:
    """YAML and JSON give `stage: 4` as an int; stage codes are strings (`"4"`, `"e2e"`)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value


Stage = Annotated[
    Literal["0", "1", "2", "3", "4", "5", "6", "scenes", "e2e"], BeforeValidator(stage_code)
]
DatasetVersion = Annotated[
    str,
    Field(
        pattern=r"^[\w./-]+@[\w.-]+$",
        description="exact data version, `name@version`, e.g. rftrace-frames@v3",
    ),
]
# Strict: a bool is not a number. No NaN/inf: JSON would store them as null and the manifest
# could not be read back. SNR levels are ints in the docs (`{0: 0.71, 10: 0.93}`), floats allowed.
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Metric = Number | dict[int | float, Number]


def metric_problems(stage: str, metrics: dict[str, object]) -> list[str]:
    """Names not allowed for the stage, and `_by_snr` values that are not maps (and vice versa).

    Shared by Manifest and scripts/journal.py. A None value (a planned journal entry) is skipped.
    """
    allowed = STAGE_METRICS[stage]
    problems = []
    for name, value in metrics.items():
        base = name.removesuffix(BY_SNR)
        if allowed is not None and base not in allowed:
            problems.append(f"metric {name!r} not allowed for stage {stage}")
        elif value is not None and (name != base) != isinstance(value, dict):
            want = "a map snr_db -> value" if name != base else "a number"
            problems.append(f"metric {name!r} must be {want}")
    return problems


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=RUN_ID.pattern, description="YYYY-MM-DD-<as|mh>-<slug>")
    stage: Stage
    commit: str = Field(pattern=r"^[0-9a-f]{7,40}$", description="git SHA the kernel installed")
    config: str = Field(description="repo path of the run config, e.g. configs/trk_greedy.yaml")
    raw_config: str | None = Field(
        default=None,
        description="repo path of the stage 1 config whose IQ the kernel rebuilt in /tmp (D11); "
        "null for a stage that reads no IQ",
    )
    inputs: list[DatasetVersion] = Field(min_length=1)
    seed: int = Field(description="the run config's seed")
    smoke: bool = Field(description="true for a smoke run; its numbers are not journalled")
    outputs: list[DatasetVersion] = Field(
        default_factory=list, description="dataset versions written; empty for evaluation"
    )
    metrics: dict[str, Metric] = Field(default_factory=dict)
    diagnostics: list[str] = Field(
        default_factory=list, description="files under diagnostics/ in the kernel output"
    )
    seconds: dict[Stage, Annotated[float, Field(ge=0)]] = Field(
        default_factory=dict, description="wall time per stage code"
    )
    started_at: AwareDatetime = Field(description="ISO 8601 with a timezone, e.g. ...Z")
    ended_at: AwareDatetime

    @model_validator(mode="after")
    def _metrics_fit_the_stage(self) -> Self:
        problems = metric_problems(self.stage, self.metrics)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @model_validator(mode="after")
    def _ends_after_start(self) -> Self:
        if self.ended_at < self.started_at:
            raise ValueError(f"ended_at {self.ended_at} < started_at {self.started_at}")
        return self


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Write manifest.json, creating its folder (e.g. runs/<run_id>/) if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def read_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
