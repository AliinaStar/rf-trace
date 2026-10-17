"""P0-1 (#2), D4: frame length and overlap, now with the 5.8 GHz drones.

Notebook 01 proposed 10 ms frames from two 2.4 GHz recordings (YUNZHUO H16, DJI MINI4 PRO) and
named no overlap. This notebook measures the bursts of the 5.8 GHz drones (DJI AVATA2, FPV COMBO,
MAVIC3 PRO) the same way and puts all five recordings in one table:

- burst duration (median, 95th percentile, max) and start-to-start period in the main band;
- frames with signal per 1 s recording, for 5 / 10 / 20 ms frames (D1 again);
- for each frame length and overlap: the share of bursts that lie WHOLE inside at least one
  frame. An overlap at least as long as a burst guarantees that burst a whole frame.

The main band of each record is read off its picture and given in the config, as notebook 01
did. Finding it automatically (the loudest bins of the mean spectrum) failed on these
recordings: it picked the receiver filter edge, then the always-on LO line at the centre
frequency (DJI AVATA2), so it is kept only as a fallback for records with no band. A "burst" longer than `continuous_ms` is a continuous signal; it is
in every frame anyway, so it does not set the overlap. All thresholds are our own choices.

The full run downloads about 33 GB, so it runs on Kaggle through `scripts/kaggle_notebook.py`
(RFTRACE_RUN_REAL=1). Without it only the self-test on synthetic bursts runs.
"""

# %%
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import ndimage

REPO_ID = "kitofrank/RFUAV"
RUN_REAL = os.environ.get("RFTRACE_RUN_REAL") == "1"
SHOW = "ipykernel" in sys.modules  # figures inline in Jupyter; only saved from the terminal


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError(f"repo root not found from {here}")


ROOT = repo_root()
CONFIG = yaml.safe_load((ROOT / "configs" / "chk_rfuav_frame_length.yaml").read_text("utf-8"))
M = CONFIG["measurement"]
OUT = ROOT / "runs" / "p0-1_frame_length"
DATA = ROOT / "data" / "rfuav" / "frame_length"
FIGS = OUT / "figs"
for _d in (OUT, DATA, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Measuring


# %%
def power_rows(iq: np.ndarray, nfft: int) -> np.ndarray:
    """|FFT|^2 of non-overlapping Hann rows, shape (rows, bins), DC in the middle."""
    n = len(iq) // nfft
    win = np.hanning(nfft).astype(np.float32)
    out = np.empty((n, nfft), dtype=np.float32)
    for s in range(0, n, 4096):
        e = min(s + 4096, n)
        seg = np.asarray(iq[s * nfft : e * nfft]).reshape(-1, nfft) * win
        out[s:e] = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2
    return out


def main_band(P: np.ndarray, fs: float) -> tuple[int, int]:
    """Bins [lo, hi) around the peak of the mean spectrum that stay above median + margin.

    The spectrum is median-filtered over about 1 MHz first, so a narrow spur (one bin) cannot
    pass for the main band, and `edge_mhz` at each band edge is left out: the receiver filter
    edge can be the loudest bin. Used only when the config gives no band for a record."""
    bin_hz = fs / P.shape[1]
    width = max(3, int(round(1e6 / bin_hz)) | 1)
    spec = ndimage.median_filter(10 * np.log10(P.mean(axis=0) + 1e-20), size=width, mode="nearest")
    edge = int(np.ceil(M["edge_mhz"] * 1e6 / bin_hz))
    spec[:edge] = spec[len(spec) - edge :] = -np.inf
    above = spec > np.median(spec) + M["band_margin_db"]
    peak = int(np.argmax(spec))
    lo = hi = peak
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(spec) - 1 and above[hi + 1]:
        hi += 1
    return lo, hi + 1


def find_bursts(db: np.ndarray, dt: float) -> np.ndarray:
    """Runs above (5th percentile + margin); (n, 2) array of [start, end] seconds."""
    on = db > np.percentile(db, 5) + M["burst_margin_db"]
    d = np.diff(on.astype(int))
    starts, ends = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
    if on[0]:
        starts = np.r_[0, starts]
    if on[-1]:
        ends = np.r_[ends, on.size]
    runs: list[list[float]] = []
    for s, e in zip(starts * dt, ends * dt, strict=True):
        if runs and s - runs[-1][1] < M["burst_min_gap_us"] / 1e6:
            runs[-1][1] = e
        else:
            runs.append([s, e])
    kept = [r for r in runs if r[1] - r[0] >= M["burst_min_dur_us"] / 1e6]
    return np.array(kept, dtype=float).reshape(-1, 2)


def whole_in_a_frame(b: np.ndarray, length: float, overlap: float) -> float:
    """Share of bursts that lie whole inside at least one frame (frames start every hop)."""
    if len(b) == 0:
        return float("nan")
    hop = length - overlap
    # Frame k spans [k*hop, k*hop + length]; it holds [s, e] iff (e - length)/hop <= k <= s/hop.
    eps = 1e-9
    k_max = np.floor(b[:, 0] / hop + eps)
    k_min = np.maximum(np.ceil((b[:, 1] - length) / hop - eps), 0)
    return float(np.mean(k_min <= k_max))


def measure(iq: np.ndarray, fs: float, fc: float, name: str, band_mhz=None) -> dict:
    nfft = M["nfft"]
    dt = nfft / fs
    P = power_rows(iq, nfft)
    freq_all = (np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)) + fc) / 1e6
    if band_mhz:  # read off the pictures, as in notebook 01
        lo = int(np.searchsorted(freq_all, band_mhz[0]))
        hi = int(np.searchsorted(freq_all, band_mhz[1], side="right"))
    else:
        lo, hi = main_band(P, fs)
    freq = (np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)) + fc) / 1e6
    db = 10 * np.log10(P[:, lo:hi].sum(axis=1) + 1e-20)
    b = find_bursts(db, dt)
    total = len(iq) / fs
    dur_ms = (b[:, 1] - b[:, 0]) * 1e3
    cont = dur_ms >= M["continuous_ms"]
    bursts = b[~cont]
    d = dur_ms[~cont]
    res = {
        "band_mhz": [round(float(freq[lo]), 1), round(float(freq[hi - 1]), 1)],
        "bursts": int(len(bursts)),
        "continuous_runs": int(cont.sum()),
        "burst_ms_median_p95_max": [round(float(x), 3) for x in np.percentile(d, [50, 95, 100])]
        if len(d)
        else None,
        "period_ms_median": round(float(np.median(np.diff(bursts[:, 0])) * 1e3), 3)
        if len(bursts) > 1
        else None,
        "frames_with_signal": {},
        "whole_in_a_frame": {},
    }
    for length_ms in M["frame_lengths_ms"]:
        length = length_ms / 1e3
        n = int(round(total / length))
        touched = np.zeros(n, dtype=bool)
        for s, e in b:
            touched[int(s // length) : min(int(math.ceil(e / length)), n)] = True
        res["frames_with_signal"][f"{length_ms} ms"] = [int(touched.sum()), n]
        res["whole_in_a_frame"][f"{length_ms} ms"] = {
            f"overlap {o} ms": round(whole_in_a_frame(bursts, length, o / 1e3), 3)
            for o in M["overlaps_ms"]
            if o < length_ms
        }

    # Picture: first 20 ms, with the main band and the bursts marked.
    rows = int(0.02 / dt)
    S = 10 * np.log10(P[:rows] + 1e-20)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(
        S.T,
        origin="lower",
        aspect="auto",
        extent=[0, rows * dt * 1e3, freq[0], freq[-1]],
        vmin=np.percentile(S, 5),
        vmax=np.percentile(S, 99.9),
    )
    ax.axhspan(freq[lo], freq[hi - 1], color="w", alpha=0.08)
    for s, e in b[b[:, 0] < 0.02]:
        ax.axvspan(s * 1e3, min(e, 0.02) * 1e3, ymin=0, ymax=0.03, color="r")
    ax.set_xlabel("time, ms")
    ax.set_ylabel("frequency, MHz")
    ax.set_title(f"{name}: first 20 ms, main band shaded, bursts in red", fontsize=9)
    fig.savefig(FIGS / f"{name.replace(' ', '_')}.png", dpi=100, bbox_inches="tight")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)
    return res


# %% [markdown]
# ## Self-test on synthetic bursts
# Bursts of known length and period, 2 MHz of band-limited noise at +1.3 MHz, plus a narrow
# spur that must not be taken for the main band. The measured duration and period must come
# back within one spectrogram row.


# %%
def self_test() -> dict:
    rng = np.random.default_rng(0)
    fs, period, burst, n = 10e6, 2.5e-3, 0.8e-3, int(0.2 * 10e6)
    t = np.arange(n) / fs
    on = (t % period) < burst
    spec = np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    spec[np.abs(np.fft.fftfreq(n, 1 / fs)) > 1e6] = 0
    band = np.fft.ifft(spec) * np.exp(2j * np.pi * 1.3e6 * t)
    spur = 0.5 * np.exp(2j * np.pi * -3.1e6 * t)  # always on, one bin wide
    noise = 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    iq = on * band / np.abs(band).std() + spur + noise
    res = measure(iq.astype(np.complex64), fs, 0.0, "selftest")
    row_ms = M["nfft"] / fs * 1e3
    assert abs(res["burst_ms_median_p95_max"][0] - burst * 1e3) <= row_ms, res
    assert abs(res["period_ms_median"] - period * 1e3) <= row_ms, res
    # 0.8 ms bursts every 2.5 ms in 5 ms frames: no overlap cuts some, 1 ms overlap cuts none.
    assert res["whole_in_a_frame"]["5 ms"]["overlap 0 ms"] < 1.0, res
    assert res["whole_in_a_frame"]["5 ms"]["overlap 1 ms"] == 1.0, res
    return res


results: dict = {"config": CONFIG, "self_test": self_test(), "records": {}}
print(json.dumps(results["self_test"], indent=1))

# %% [markdown]
# ## The recordings (full run only)


# %%
def sevenzip() -> str:
    for name in ("7zz", "7z"):
        if found := shutil.which(name):
            return found
    windows = Path(r"C:\Program Files\7-Zip\7z.exe")
    if windows.exists():
        return str(windows)
    raise RuntimeError("7-Zip not found: install it (7zz / 7z) or put it on PATH")


def fetch_members(archive: str, members: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    if all((DATA / m).exists() for m in members):
        return
    rar = Path(hf_hub_download(REPO_ID, archive, repo_type="dataset", local_dir=DATA))
    subprocess.run([sevenzip(), "x", str(rar), f"-o{DATA}", "-y", *members], check=True)
    rar.unlink()


def read_xml(path: Path) -> dict:
    return {el.tag: (el.text or "").strip() for el in ET.parse(path).getroot()}


if RUN_REAL:
    for rec in CONFIG["records"]:
        fetch_members(rec["archive"], [rec["xml"], rec["slice"]])
        meta = read_xml(DATA / rec["xml"])
        fs, fc = float(meta["SampleRate"]), float(meta["CenterFrequency"])
        iq = np.memmap(DATA / rec["slice"], dtype=np.complex64, mode="r")
        results["records"][rec["name"]] = {"fc_mhz": fc / 1e6, **measure(iq, fs, fc, rec["name"], rec.get("band_mhz"))}
        del iq
        print(rec["name"], json.dumps(results["records"][rec["name"]]))
        (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
else:
    print("RFTRACE_RUN_REAL is not set: self-test only.")
(OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

# %% [markdown]
# ## One table and a proposal
# Frame length: the shortest of the candidates where every model keeps >= 10 frames with signal
# per recording and the longest burst (95th percentile) fits inside a frame. Overlap: the
# smallest candidate at which >= 95 % of the bursts of every model lie whole in some frame.

# %%
if results["records"]:
    print(f"{'model':11s} {'fc MHz':>7s} {'band MHz':>15s} {'bursts':>6s} {'ms med/p95/max':>20s} "
          f"{'period':>7s} {'frames 5/10/20':>18s}")
    for name, r in results["records"].items():
        fr = " ".join(f"{a}/{b}" for a, b in r["frames_with_signal"].values())
        print(f"{name:11s} {r['fc_mhz']:7.0f} {str(r['band_mhz']):>15s} {r['bursts']:6d} "
              f"{str(r['burst_ms_median_p95_max']):>20s} {str(r['period_ms_median']):>7s} {fr:>18s}")
    recs = list(results["records"].values())
    proposal = {}
    for length_ms in M["frame_lengths_ms"]:
        key = f"{length_ms} ms"
        enough = all(r["frames_with_signal"][key][0] >= 10 for r in recs)
        fits = all((r["burst_ms_median_p95_max"] or [0, 0, 0])[1] <= length_ms for r in recs)
        if enough and fits:
            overlaps = [
                o for o in M["overlaps_ms"] if o < length_ms and all(
                    math.isnan(r["whole_in_a_frame"][key][f"overlap {o} ms"])
                    or r["whole_in_a_frame"][key][f"overlap {o} ms"] >= 0.95 for r in recs
                )
            ]
            proposal = {"frame_ms": length_ms, "overlap_ms": overlaps[0] if overlaps else None}
            break
    results["proposal"] = proposal
    print("\nproposal:", proposal)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
