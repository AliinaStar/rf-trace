"""Run config: the YAML that holds every setting of one run (configs/README.md explains fields).

A config has a common block and exactly the stage block(s) its `stage` needs: one block for a
stage run, all six for `e2e`. A block that the stage does not read is an error, so a config never
carries settings that silently do nothing.

Stage-specific settings that change results (STFT size, tracker limits, training settings) have
no defaults: the config file is the record of the run, and a default changed later would change
what an old config means. Defaults exist only where docs/contracts.md fixes the value.
"""

import re
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}-(as|mh)-[a-z0-9-]+$")


def _stage_code(value: object) -> object:
    """YAML reads `stage: 4` as an int; stage codes are strings (`"4"`, `"e2e"`)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value


DatasetVersion = Annotated[
    str,
    Field(
        pattern=r"^[\w./-]+@[\w.-]+$",
        description="exact data version, `name@version`, e.g. rftrace-frames@v3",
    ),
]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Stage blocks ------------------------------------------------------------------------------
# Stages 1-3 are Marta's; their blocks hold only what is decided now and grow in her issues.


class ReadSettings(_Schema):
    """Stage 1: which RFUAV slices to read."""

    subset: str = Field(
        description="path to the subset config, e.g. configs/data_rfuav_subset.yaml"
    )


class StftSettings(_Schema):
    """Stage 2: IQ -> spectrogram frames (the settings that end up in FramesMeta)."""

    n_fft: int = Field(gt=0)
    hop_length: int = Field(gt=0)
    window: str = Field(description="e.g. 'hann'")
    scale: Literal["dB"] = "dB"
    frame_duration: float = Field(default=0.010, gt=0, description="s, D4")
    frame_overlap: float = Field(default=0.002, ge=0, description="s, D4")

    @model_validator(mode="after")
    def _settings_are_consistent(self) -> Self:
        if self.hop_length > self.n_fft:
            raise ValueError(f"hop_length {self.hop_length} > n_fft {self.n_fft}")
        if self.frame_overlap >= self.frame_duration:
            raise ValueError("frame_overlap must be shorter than frame_duration")
        return self


class YoloSettings(_Schema):
    weights: str = Field(description="starting weights, e.g. yolov8n.pt")
    epochs: int = Field(gt=0)
    imgsz: int = Field(gt=0, description="px")
    batch_size: int = Field(gt=0)


class DetectSettings(_Schema):
    """Stage 3: which detector backend writes the detections."""

    backend: Literal["oracle", "yolo"]
    yolo: YoloSettings | None = Field(default=None, description="only with backend: yolo")

    @model_validator(mode="after")
    def _yolo_block_matches_backend(self) -> Self:
        if self.backend == "oracle" and self.yolo is not None:
            raise ValueError("yolo settings are given but backend is oracle")
        if self.backend == "yolo" and self.yolo is None:
            raise ValueError("backend yolo needs a yolo block")
        return self


class TrackSettings(_Schema):
    """Stage 4: greedy association by nearest frequency."""

    method: Literal["greedy"]
    max_df: float = Field(gt=0, description="Hz, the largest frequency jump inside a track")
    max_gap: int = Field(ge=0, description="frames a track may miss and still continue")


class CnnSettings(_Schema):
    """Frame CNN, trained on detection crops; both stage 5 backends need it."""

    arch: Literal["resnet18"]
    pretrained: bool
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0)


class ClassifySettings(_Schema):
    """Stage 5: per-track classifier."""

    backend: Literal["vote", "lstm"]
    cell: Literal["lstm", "gru"] | None = Field(
        default=None, description="only with backend: lstm; defaults to lstm there"
    )
    crop_size: int = Field(gt=0, description="px, side of the square crop fed to the CNN")
    cnn: CnnSettings

    @model_validator(mode="before")
    @classmethod
    def _lstm_cell_defaults_to_lstm(cls, data: object) -> object:
        # docs/contracts.md: `classify.cell: lstm | gru`, default `lstm`.
        if isinstance(data, dict) and data.get("backend") == "lstm" and data.get("cell") is None:
            return {**data, "cell": "lstm"}
        return data

    @model_validator(mode="after")
    def _cell_only_with_lstm(self) -> Self:
        if self.backend == "vote" and self.cell is not None:
            raise ValueError("cell is set but backend is vote")
        return self


class FingerprintSettings(_Schema):
    """Stage 6: raw-IQ classifier; `device` needs a dataset with device ids (not RFUAV)."""

    level: Literal["model", "device"] = "model"


# --- The run config ----------------------------------------------------------------------------

ConfigStage = Annotated[Literal["1", "2", "3", "4", "5", "6", "e2e"], BeforeValidator(_stage_code)]
BLOCKS = ("read", "stft", "detect", "track", "classify", "fingerprint")
STAGE_BLOCKS: dict[str, tuple[str, ...]] = {
    **{str(i): (name,) for i, name in enumerate(BLOCKS, start=1)},
    "e2e": BLOCKS,
}


class RunConfig(_Schema):
    run_id: str = Field(pattern=RUN_ID.pattern, description="YYYY-MM-DD-<as|mh>-<slug>")
    stage: ConfigStage
    inputs: list[DatasetVersion] = Field(min_length=1)
    seed: int = 0
    smoke: bool = Field(default=False, description="1 epoch on a handful of records")
    question: str | None = Field(default=None, description="copied into the journal entry")

    read: ReadSettings | None = None
    stft: StftSettings | None = None
    detect: DetectSettings | None = None
    track: TrackSettings | None = None
    classify: ClassifySettings | None = None
    fingerprint: FingerprintSettings | None = None

    @model_validator(mode="after")
    def _blocks_match_the_stage(self) -> Self:
        needed = STAGE_BLOCKS[self.stage]
        problems = [f"stage {self.stage} needs a {b!r} block" for b in needed if not self._has(b)]
        problems += [
            f"block {b!r} is not read by stage {self.stage}"
            for b in BLOCKS
            if b not in needed and self._has(b)
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def _has(self, block: str) -> bool:
        return getattr(self, block) is not None


# --- Loading -----------------------------------------------------------------------------------


class ConfigError(ValueError):
    """A config that cannot be used; the message has one line per problem."""


def _format_error(path: Path, err: dict) -> str:
    loc = ".".join(str(part) for part in err["loc"])
    msg = err["msg"].removeprefix("Value error, ")
    return f"{path}: {loc}: {msg}" if loc else f"{path}: {msg}"


def load_config(path: str | Path) -> RunConfig:
    """Read and validate a run config; raise ConfigError with readable messages."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        where = getattr(exc, "problem_mark", None)
        line = f" (line {where.line + 1})" if where is not None else ""
        problem = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise ConfigError(f"{path}: not valid YAML{line}: {problem}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    try:
        return RunConfig.model_validate(data)
    except ValidationError as exc:
        lines = [_format_error(path, e) for e in exc.errors()]
        raise ConfigError("\n".join(lines)) from exc
