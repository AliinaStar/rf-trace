"""What the frame CNN v2 (#120) does to a crop before the network sees it. Pure numpy; no torch.

- `normalise_crops`: each crop as (crop - its median) / its std. A frame's pixels carry one
  global dB scale (`stft.vmin..vmax`), so a crop's brightness says how strong the recording was,
  not which drone sent it; on noisy copies and scenes the floor rises and the first CNN read
  that as a model.
- `add_db_noise`: a train crop with white noise added at a random level, in power, as the noisy
  copies of stage 2 add it to the IQ (`rftrace.spectrogram.noise`). The level is relative to the
  crop's own mean power, not the recording's: a crop sits on a burst, so its mean power is above
  the recording's and a crop at level L is noisier than a copy at L only by that difference.
  The power of white noise in one STFT bin is exponential, so each pixel gets an exponential
  draw. Pixels are clipped back to the frame's dB range and rounded to uint8.
"""

import numpy as np

MIN_STD = 1.0  # grey levels: a flatter crop is scaled as if its std were this


def normalise_crops(crops: np.ndarray) -> np.ndarray:
    """uint8 (N, S, S) -> float32 (N, S, S): per crop, minus its median, over its std (at least
    `MIN_STD`). Adding a constant to a crop, or scaling it, changes nothing."""
    if crops.ndim != 3:
        raise ValueError(f"crops must be (N, S, S), got {crops.shape}")
    x = crops.astype(np.float32)
    med = np.median(x, axis=(1, 2), keepdims=True)
    std = np.maximum(x.std(axis=(1, 2), keepdims=True), MIN_STD)
    return (x - med) / std


def add_db_noise(
    crops: np.ndarray,
    levels_db: np.ndarray,
    db_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """uint8 (N, S, S) crops with white noise `levels_db[i]` dB below crop i's mean power.

    `db_range` is the frame's (vmin, vmax): grey 0 is vmin dB, 255 is vmax dB. Noise only adds
    power, so no pixel gets darker.
    """
    if crops.ndim != 3 or crops.dtype != np.uint8:
        raise ValueError(f"crops must be uint8 (N, S, S), got {crops.dtype} {crops.shape}")
    levels = np.asarray(levels_db, dtype=np.float64)
    if levels.shape != (len(crops),):
        raise ValueError(f"one level per crop: {levels.shape} for {len(crops)} crops")
    vmin, vmax = db_range
    if vmax <= vmin:
        raise ValueError(f"db_range {db_range}: vmax must be above vmin")
    span = vmax - vmin
    db = vmin + crops.astype(np.float64) / 255.0 * span
    power = 10.0 ** (db / 10.0)
    noise_mean = power.mean(axis=(1, 2)) / 10.0 ** (levels / 10.0)
    noisy = power + rng.exponential(1.0, size=power.shape) * noise_mean[:, None, None]
    grey = (10.0 * np.log10(noisy) - vmin) / span * 255.0
    return np.clip(np.rint(grey), 0, 255).astype(np.uint8)
