"""Frame CNN v2 (#120) crop preparation on the shared fixture: per-crop normalisation and noise
in the dB domain. Pure numpy, no torch."""

from pathlib import Path

import numpy as np
import pytest

from rftrace.classify.augment import MIN_STD, add_db_noise, normalise_crops
from rftrace.classify.crops import cut_crop
from rftrace.contracts import frame_path, read_frames_meta, read_tracks

FIX = Path(__file__).parent / "fixtures"
RID = "fixture-h16"
SIZE = 32


@pytest.fixture(scope="module")
def crops() -> np.ndarray:
    """The fixture's detection crops, uint8 (N, 32, 32)."""
    from PIL import Image

    with Image.open(frame_path(FIX / "frames", RID, 0)) as img:
        frame = np.asarray(img, dtype=np.uint8)
    dets = [d for t in read_tracks(FIX / "tracks" / f"{RID}.json") for d in t.detections]
    return np.stack([cut_crop(frame, d, SIZE) for d in dets])


@pytest.fixture(scope="module")
def db_range() -> tuple[float, float]:
    meta = read_frames_meta(FIX / "frames" / RID / "meta.json")
    return meta.vmin, meta.vmax


def test_normalised_crop_has_median_zero_and_unit_std(crops):
    x = normalise_crops(crops)
    assert x.dtype == np.float32 and x.shape == crops.shape
    np.testing.assert_allclose(np.median(x, axis=(1, 2)), 0.0, atol=1e-6)
    np.testing.assert_allclose(x.std(axis=(1, 2)), 1.0, rtol=1e-5)


def test_normalisation_ignores_the_crops_brightness(crops):
    """A louder recording (the same crop, brighter) feeds the network the same numbers."""
    brighter = np.clip(crops.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    unclipped = crops.max(axis=(1, 2)) <= 245
    np.testing.assert_allclose(
        normalise_crops(brighter)[unclipped], normalise_crops(crops)[unclipped], atol=1e-5
    )


def test_a_flat_crop_normalises_to_zeros():
    flat = np.full((1, 8, 8), 77, dtype=np.uint8)
    assert np.all(normalise_crops(flat) == 0.0)
    almost = flat.copy()
    almost[0, 0, 0] = 78  # std far below one grey level: scaled by MIN_STD, not blown up
    assert normalise_crops(almost).max() <= 1.0 / MIN_STD


def test_noise_never_darkens_a_pixel_and_is_seeded(crops, db_range):
    levels = np.zeros(len(crops))
    a = add_db_noise(crops, levels, db_range, np.random.default_rng(0))
    b = add_db_noise(crops, levels, db_range, np.random.default_rng(0))
    assert a.dtype == np.uint8 and a.shape == crops.shape
    assert np.array_equal(a, b)
    assert np.all(a >= crops)


def test_a_lower_level_is_noisier(crops, db_range):
    """Level L: noise L dB below the crop's mean power; -10 dB buries the crop, +30 barely
    touches it."""
    rng = np.random.default_rng(1)
    n = len(crops)
    mild = add_db_noise(crops, np.full(n, 30.0), db_range, rng)
    harsh = add_db_noise(crops, np.full(n, -10.0), db_range, rng)
    change = lambda x: np.abs(x.astype(int) - crops.astype(int)).mean()  # noqa: E731
    assert change(mild) < 2.0 < change(harsh)
    # the floor rises: the darkest quarter of each crop gets brighter under heavy noise
    q = lambda x: np.percentile(x, 25, axis=(1, 2))  # noqa: E731
    assert np.all(q(harsh) > q(crops))


def test_noise_wants_one_level_per_crop_and_a_valid_range(crops, db_range):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="one level per crop"):
        add_db_noise(crops, np.zeros(len(crops) + 1), db_range, rng)
    with pytest.raises(ValueError, match="vmax must be above vmin"):
        add_db_noise(crops, np.zeros(len(crops)), (0.0, -56.0), rng)
