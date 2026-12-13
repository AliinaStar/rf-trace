"""Run config: the YAML that holds every setting of one run (configs/README.md explains fields).

A config has a common block and exactly the stage block(s) its `stage` needs: one block for a
stage run (or `scenes` for the scene generator), all six pipeline blocks for `e2e`. A block that the
stage does not read is an error, so a config never carries settings that silently do nothing.

Stage-specific settings that change results (STFT size, tracker limits, training settings) have
no defaults: the config file is the record of the run, and a default changed later would change
what an old config means. Defaults exist only where docs/contracts.md fixes the value.
"""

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

from rftrace.manifest import RUN_ID, DatasetVersion, stage_code


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Stage blocks ------------------------------------------------------------------------------
# Stages 1-3 are Marta's; their blocks hold only what is decided now and grow in her issues.


class ThresholdSettings(_Schema):
    """Stage 1: the rule that draws `labels.boxes` (docs/contracts.md, "Boxes for RFUAV")."""

    nfft: int = Field(gt=0, description="FFT size of one row; 512 gives 195 kHz bins at 100 MS/s")
    pool_rows: int = Field(
        gt=0, le=4096, description="FFT rows averaged into one cell (41 us at 100 MS/s)"
    )
    noise_percentile: float = Field(
        gt=0, lt=100, description="per-bin noise floor = this percentile over the recording"
    )
    margin_db: float = Field(gt=0, description="a cell is signal this far above its floor")
    min_area_cells: int = Field(gt=0, description="smaller connected areas are dropped as noise")
    closing: int = Field(
        ge=1, description="binary closing (cells) joining a burst split by a weak row"
    )
    edge_mhz: float = Field(ge=0, description="skipped at each band edge (receiver filter edge)")


class ReadSettings(_Schema):
    """Stage 1: which RFUAV slices to read and how the boxes are drawn."""

    subset: str = Field(
        description="path to the subset config, e.g. configs/data_rfuav_subset.yaml"
    )
    threshold: ThresholdSettings


class NoiseSettings(_Schema):
    """Stage 2: noisy copies at known SNR levels, for a dataset without them (P2-4).

    Each record of `splits` becomes one copy per level, `<record_id>-snr<level>`, with white noise
    added as in the scene generator: a one-source scene without shifts,
    nominal level (D12, decided).
    """

    snr_db: list[float] = Field(min_length=1, description="dB; noise vs the record's mean power")
    splits: list[Literal["train", "val", "test"]] = Field(
        default=["test"], min_length=1, description="splits whose records get copies"
    )

    @model_validator(mode="after")
    def _levels_differ(self) -> Self:
        if len(set(self.snr_db)) != len(self.snr_db):
            raise ValueError(f"snr_db has a level twice: {self.snr_db}")
        return self


class StftSettings(_Schema):
    """Stage 2: IQ -> spectrogram frames (the settings that end up in FramesMeta)."""

    n_fft: int = Field(gt=0)
    hop_length: int = Field(gt=0)
    window: Literal["hann", "hamming", "blackman"] = Field(description="scipy.signal window name")
    scale: Literal["dB"] = "dB"
    vmin: float = Field(description="dB of pixel value 0; global, the same for all recordings")
    vmax: float = Field(description="dB of pixel value 255; global, the same for all recordings")
    frame_duration: float = Field(default=0.010, gt=0, description="s, contracts seam 2 -> 3")
    frame_overlap: float = Field(default=0.002, ge=0, description="s, contracts seam 2 -> 3")
    noise: NoiseSettings | None = Field(
        default=None, description="write only noisy copies of these splits, not the records"
    )

    @model_validator(mode="after")
    def _settings_are_consistent(self) -> Self:
        if self.hop_length > self.n_fft:
            raise ValueError(f"hop_length {self.hop_length} > n_fft {self.n_fft}")
        if self.vmax <= self.vmin:
            raise ValueError(f"vmax {self.vmax} <= vmin {self.vmin}")
        if self.frame_overlap >= self.frame_duration:
            raise ValueError("frame_overlap must be shorter than frame_duration")
        return self


class TileSettings(_Schema):
    """Cut each frame along time into tiles before YOLO sees it (P2-3).

    A 512 x 1953 frame on YOLO's square canvas is squeezed about 3x in time at imgsz 640; tiles
    about as wide as they are tall are not. Boxes of a burst cut by a tile edge are joined again
    across tiles (`merge_y_iou`).
    """

    width: int = Field(gt=0, description="px (frame columns) per tile")
    overlap: int = Field(ge=0, description="px shared by neighbouring tiles, at least")
    merge_y_iou: float = Field(
        gt=0,
        le=1,
        description="boxes of two tiles that overlap in time and have at least this IoU in "
        "frequency are one burst",
    )

    @model_validator(mode="after")
    def _overlap_fits(self) -> Self:
        if self.overlap >= self.width:
            raise ValueError(f"tile overlap {self.overlap} px must be below its width {self.width}")
        return self


class YoloSettings(_Schema):
    weights: str = Field(
        description=(
            "starting weights: an ultralytics name (yolov8n.pt), or a path relative to the data"
            " dir (on Kaggle: `weights/yolo.pt` of a stage 3 kernel output listed in inputs)"
        )
    )
    epochs: int = Field(gt=0)
    imgsz: int = Field(gt=0, description="px")
    batch_size: int = Field(gt=0)
    scale: float | None = Field(
        default=None, ge=0, lt=1, description="ultralytics scale augmentation; null: its default"
    )
    mosaic: float | None = Field(
        default=None, ge=0, le=1, description="ultralytics mosaic probability; null: its default"
    )
    max_hours: float | None = Field(
        default=None,
        gt=0,
        description=(
            "stop training after the epoch past which another would not fit in these hours;"
            " never adds epochs (unlike ultralytics `time`)"
        ),
    )
    conf: float = Field(ge=0, le=1, description="confidence threshold of a kept box")
    iou: float = Field(ge=0, le=1, description="IoU threshold of non-maximum suppression")
    tiles: TileSettings | None = Field(
        default=None, description="cut frames into tiles along time; null: the whole frame"
    )
    trained: str | None = Field(
        default=None,
        description=(
            "trained YOLO weights, relative to the data dir (on Kaggle: `weights/yolo.pt` of a"
            " stage 3 kernel output listed in inputs); set, `run` skips training"
        ),
    )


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


class FeatureCost(_Schema):
    """Stage 4 `features`: weights of the association cost and the largest cost that joins."""

    w_freq: float = Field(ge=0, description="weight of min(centre distance / max_df, 1)")
    w_bw: float = Field(ge=0, description="weight of |ln(bandwidth / track median)|")
    w_dur: float = Field(ge=0, description="weight of |ln(burst duration / track median)|")
    w_period: float = Field(ge=0, description="weight of |ln(gap to last start / track median)|")
    max_cost: float = Field(gt=0, description="a detection joins a track only at or below it")
    history: int = Field(gt=0, description="recent detections of a track its medians use")


class TrackSettings(_Schema):
    """Stage 4: `greedy` association by nearest frequency, or `features` (#17): frequency,
    bandwidth, burst duration and period together."""

    method: Literal["greedy", "features"]
    max_df: float = Field(
        gt=0,
        description="Hz: greedy, the largest centre jump inside a track; features, the scale"
        " of the frequency term",
    )
    max_gap: int = Field(ge=0, description="frames a track may miss and still continue")
    features: FeatureCost | None = Field(default=None, description="required with features")
    max_gap_share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="drop tracks whose missing frames / spanned frames is above it (any method)",
    )

    @model_validator(mode="after")
    def _features_block_matches_method(self) -> Self:
        if self.method == "greedy" and self.features is not None:
            raise ValueError("a features block is set but method is greedy")
        if self.method == "features" and self.features is None:
            raise ValueError("method features needs a features block")
        return self


class NoiseAugSettings(_Schema):
    """White noise added to a train crop in the dB domain (#120), at a random level."""

    low_db: float = Field(description="lowest level, dB below the crop's mean power")
    high_db: float = Field(description="highest level, dB below the crop's mean power")
    p: float = Field(default=0.5, gt=0, le=1, description="share of train crops that get noise")

    @model_validator(mode="after")
    def _range_is_ordered(self) -> Self:
        if self.low_db > self.high_db:
            raise ValueError(f"low_db {self.low_db} is above high_db {self.high_db}")
        return self


class CnnSettings(_Schema):
    """Frame CNN, trained on detection crops; both stage 5 backends need it. The switches after
    `lr` (#120) default to the first CNN's training."""

    arch: Literal["resnet18"]
    pretrained: bool
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0)
    schedule: Literal["constant", "cosine"] = Field(
        default="constant", description="lr per epoch: constant, or cosine from lr to 0"
    )
    class_weights: bool = Field(
        default=False, description="weight the loss by inverse class frequency of the train crops"
    )
    per_crop_norm: bool = Field(
        default=False,
        description=(
            "feed each crop as (crop - its median) / its std instead of the global dB scale;"
            " saved in the weights, so predicting follows the trained CNN"
        ),
    )
    noise_aug: NoiseAugSettings | None = Field(
        default=None, description="noise on train crops in the dB domain; null: none"
    )


class LstmSettings(_Schema):
    """Stage 5 `lstm`: the recurrent model that reads a track's detections in time order."""

    hidden: int = Field(gt=0, description="units of the recurrent cell")
    layers: int = Field(gt=0, description="stacked recurrent layers")
    max_len: int = Field(
        gt=0, description="detections per window; a track is read as consecutive windows"
    )
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0, description="windows per batch")
    lr: float = Field(gt=0)
    select_share: float = Field(
        default=0.25,
        gt=0,
        lt=1,
        description=(
            "the LSTM learns on val tracks; this share of each val record's tracks (the latest"
            " starting) is held out to pick its epoch"
        ),
    )
    use_bandwidth: bool = Field(
        default=True,
        description=(
            "feed each step's bandwidth / fs; false drops it (RFUAV tests each DJI model at a"
            " video bandwidth its train and val records never have)"
        ),
    )
    dropout: float = Field(default=0.0, ge=0, lt=1, description="dropout on each step's input")
    weight_decay: float = Field(default=0.0, ge=0, description="AdamW weight decay; 0: Adam")
    class_weights: bool = Field(
        default=False,
        description="weight the loss by inverse class frequency of the fitting windows",
    )
    select_by: Literal["acc", "loss"] = Field(
        default="acc",
        description=(
            "how the select tracks pick the epoch: best track accuracy (earliest on a tie) or"
            " lowest track loss"
        ),
    )
    weights: str | None = Field(
        default=None,
        description=(
            "trained LSTM, relative to the data dir (on Kaggle: `weights/track_lstm.pt` of a"
            " stage 5 lstm kernel output listed in inputs); set, `run` skips training it"
        ),
    )


class ClassifySettings(_Schema):
    """Stage 5: per-track classifier."""

    backend: Literal["vote", "lstm"]
    cell: Literal["lstm", "gru"] | None = Field(
        default=None, description="only with backend: lstm; defaults to lstm there"
    )
    crop_size: int = Field(gt=0, description="px, side of the square crop fed to the CNN")
    cnn: CnnSettings
    weights: str | None = Field(
        default=None,
        description=(
            "trained frame CNN, relative to the data dir (on Kaggle: `weights/frame_cnn.pt` of"
            " a stage 5 kernel output listed in inputs); set, `run` skips training"
        ),
    )
    lstm: LstmSettings | None = Field(default=None, description="required with backend: lstm")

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
        if self.backend == "vote" and self.lstm is not None:
            raise ValueError("an lstm block is set but backend is vote")
        if self.backend == "lstm" and self.lstm is None:
            raise ValueError("backend lstm needs an lstm block")
        return self


class Cnn1dSettings(_Schema):
    """Stage 6 `cnn1d`: the IQ piece cut per detection and the 1D CNN trained on it."""

    piece_len: int = Field(gt=0, description="samples per piece after resampling to fs_out")
    fs_out: float = Field(
        gt=0, description="Hz, rate every piece is resampled to; a wider box is cut to it"
    )
    width: int = Field(gt=0, description="channels of the first conv layer (then 2w, 2w, 4w)")
    epochs: int = Field(gt=0)
    batch_size: int = Field(ge=2, description="batch norm needs batches of at least 2")
    lr: float = Field(gt=0)
    class_weights: bool = Field(
        default=False,
        description="weight the loss by inverse class frequency of the training pieces",
    )


class FingerprintSettings(_Schema):
    """Stage 6: raw-IQ classifier; `device` needs a dataset with device ids (not RFUAV)."""

    backend: Literal["stub", "cnn1d"] = Field(
        description="stub: device_* = type_* (no IQ); cnn1d: 1D CNN on IQ pieces, pieces vote"
    )
    level: Literal["model", "device"] = "model"
    cnn1d: Cnn1dSettings | None = Field(default=None, description="only with backend: cnn1d")

    @model_validator(mode="after")
    def _cnn1d_block_matches_backend(self) -> Self:
        if self.backend == "stub" and self.cnn1d is not None:
            raise ValueError("cnn1d settings are given but backend is stub")
        if self.backend == "cnn1d" and self.cnn1d is None:
            raise ValueError("backend cnn1d needs a cnn1d block")
        if self.backend == "cnn1d" and self.level != "model":
            raise ValueError("backend cnn1d names drone models: level must be model (D2)")
        return self


# --- Scene generator (not a pipeline stage; stage code `scenes`) ------------------------------

Span = tuple[float, float]


class SceneCounts(_Schema):
    """How many scenes to make per split; every split is written out, 0 included."""

    train: int = Field(ge=0)
    val: int = Field(ge=0)
    test: int = Field(ge=0)


class ScenesSettings(_Schema):
    """Scene generator: mix 1-3 raw recordings of one split (docs/contracts.md "Scene generator").

    Ranges are `[min, max]` and drawn uniformly. The run's `seed` seeds every scene.
    """

    n_scenes: SceneCounts
    duration_s: float = Field(gt=0, description="s, scene length; at most the shortest source")
    n_sources: dict[Annotated[int, Field(ge=1, le=3)], Annotated[float, Field(ge=0)]] = Field(
        description="probability of 1, 2 or 3 drones in a non-empty scene; sums to 1"
    )
    empty_share: float = Field(ge=0, le=1, description="probability of a scene with no drone")
    time_shift_s: Span = Field(description="s; source sample i lands at i + shift * sample_rate")
    freq_shift_hz: Span = Field(description="Hz; narrowed per source so its boxes stay in band")
    edge_margin_hz: float = Field(ge=0, description="Hz kept free at each band edge after a shift")
    power_ratio_db: Span = Field(description="dB below the reference source, for sources 2 and 3")
    snr_db: list[float] = Field(
        min_length=1,
        description="dB; one level drawn per scene, noise vs the reference, nominal (D12, decided)",
    )
    smoke_records: list[str] | None = Field(
        default=None,
        min_length=1,
        description="with smoke: the records to mix (default: the first SMOKE_RECORDS of raw/)",
    )

    @model_validator(mode="after")
    def _ranges_are_sane(self) -> Self:
        for name in ("time_shift_s", "freq_shift_hz", "power_ratio_db"):
            low, high = getattr(self, name)
            if low > high:
                raise ValueError(f"{name}: min {low} > max {high}")
        if self.power_ratio_db[0] < 0:
            raise ValueError("power_ratio_db: the reference is the strongest source, so min >= 0")
        if not self.n_sources:
            raise ValueError("n_sources is empty")
        if abs(sum(self.n_sources.values()) - 1) > 1e-6:
            raise ValueError(f"n_sources probabilities sum to {sum(self.n_sources.values())}")
        return self


# --- The run config ----------------------------------------------------------------------------

ConfigStage = Annotated[
    Literal["1", "2", "3", "4", "5", "6", "scenes", "e2e"], BeforeValidator(stage_code)
]
BLOCKS = ("read", "stft", "detect", "track", "classify", "fingerprint")  # pipeline, in order
ALL_BLOCKS = (*BLOCKS, "scenes")
STAGE_BLOCKS: dict[str, tuple[str, ...]] = {
    **{str(i): (name,) for i, name in enumerate(BLOCKS, start=1)},
    "scenes": ("scenes",),
    "e2e": BLOCKS,
}


class RunConfig(_Schema):
    run_id: str = Field(pattern=RUN_ID.pattern, description="YYYY-MM-DD-<as|mh>-<slug>")
    stage: ConfigStage
    inputs: list[DatasetVersion] = Field(min_length=1)
    seed: int = Field(description="random seed; no default, it changes results")
    smoke: bool = Field(default=False, description="1 epoch on a handful of records")
    question: str | None = Field(default=None, description="copied into the journal entry")

    read: ReadSettings | None = None
    stft: StftSettings | None = None
    detect: DetectSettings | None = None
    track: TrackSettings | None = None
    classify: ClassifySettings | None = None
    fingerprint: FingerprintSettings | None = None
    scenes: ScenesSettings | None = None

    @model_validator(mode="after")
    def _blocks_match_the_stage(self) -> Self:
        needed = STAGE_BLOCKS[self.stage]
        problems = [f"stage {self.stage} needs a {b!r} block" for b in needed if not self._has(b)]
        problems += [
            f"block {b!r} is not read by stage {self.stage}"
            for b in ALL_BLOCKS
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
