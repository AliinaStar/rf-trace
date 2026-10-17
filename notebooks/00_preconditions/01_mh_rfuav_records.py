"""P0-1 (#2): how RFUAV recordings look.

Answers, for ONE 1-second slice of two recordings, the questions of issue #2:
burst length and period, whether the signal moves in frequency (check 2), a frame length that
holds a burst (D4), how many bursts share one frame (D9), and whether there are enough frames
with signal (D1).

Recordings: YUNZHUO H16 (a remote control) and DJI MINI4 PRO (a drone), the first slice
(`pack1_0-1s.iq`) of one pack each. Everything else (all archives, sessions, sizes) is in
`02_mh_rfuav_inventory.py`; the D1 median over all recordings comes from there.

What the run measured (one slice each, so not final):
- Format: `.iq` is complex64 (`DataType` "Complex Float" in the pack xml), 100 MS/s, 100 000 000
  samples = 1 s per file.
- H16: main bursts of 3.0 ms every 5.0 ms inside 2426-2444 MHz (centre 2.44 GHz); this band does
  not hop. Short extra components appear on other frequencies. The in-band level falls by about
  17 dB over the second, so a fixed threshold misses bursts late in the slice (125 found at
  noise + 10 dB, 146 at + 4 dB, about 200 expected).
- MINI4 PRO (VTSBW=10): video bursts of about 0.5 ms (median, max 1.0 ms) every 2.5 ms around
  2450 MHz. Narrow bursts sit on a few fixed frequencies (about 2414.5, 2426 and 2481 MHz), not
  all over the band. Whether this is one transmitter switching channels or several sources is
  not established. About 17 separate blobs per 10 ms frame (rough count).
- `SerialNumber` in the xml is a running pack number across the dataset, not a drone id (D2).

All thresholds below are our own choices, not properties of the signal.
Figures and `results.json` go to `runs/p0-1_records/` (git-ignored).
"""

# %%
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from huggingface_hub import hf_hub_download
from scipy import ndimage

REPO_ID = "kitofrank/RFUAV"
# Official 7-Zip (`7zz`) first: p7zip's `7z` on Linux (Kaggle) has no RAR codec.
SEVENZ = shutil.which("7zz") or shutil.which("7z") or shutil.which("7za")
if SEVENZ is None and Path(r"C:\Program Files\7-Zip\7z.exe").exists():
    SEVENZ = r"C:\Program Files\7-Zip\7z.exe"
if SEVENZ is None:
    raise RuntimeError("7-Zip not found: install it (7zz / 7z) or put it on PATH")
SHOW = "ipykernel" in sys.modules  # figures inline in Jupyter; only saved from the terminal

CHUNK = 4096  # FFT rows per step; keeps memory small. Must be divisible by every `pool` below.


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError(f"repo root not found from {here}")


ROOT = repo_root()
DATA = ROOT / "data" / "rfuav"
RAW = DATA / "raw"
CACHE = DATA / "cache"
FIGS = ROOT / "runs" / "p0-1_records"
for _d in (RAW, CACHE, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# Measurement settings (our choices), read from the run config so the journal entry's
# `config` is what was actually used.
CONFIG = yaml.safe_load(
    (ROOT / "configs" / "chk_rfuav_records.yaml").read_text(encoding="utf-8")
)
_m = CONFIG["measurement"]
BURST_MARGIN_DB = float(_m["burst_margin_db"])  # in-band power above (5th percentile + this)
BURST_MIN_GAP_S = _m["burst_min_gap_us"] / 1e6  # shorter gaps are merged into one burst
BURST_MIN_DUR_S = _m["burst_min_dur_us"] / 1e6  # shorter bursts are dropped
BLOB_MARGIN_DB = float(_m["blob_margin_db"])  # connected area above (median + this)
BLOB_MIN_AREA = int(_m["blob_min_area_cells"])  # cells; smaller blobs are dropped
FRAME_LENGTHS_MS = tuple(_m["frame_lengths_ms"])
H16_BAND_MHZ = tuple(_m["h16_band_mhz"])  # read off the zoom picture
H16_MAIN_MIN_MS = float(_m["h16_main_min_ms"])  # shorter bursts are separate components
MINI4_VIDEO_BAND_MHZ = tuple(_m["mini4_video_band_mhz"])  # wide, steady band on the zoom

results: dict = {"config": CONFIG}

# %% [markdown]
# ## Getting the files
# Each archive is one `.rar` per model. We download it once and unpack only the files we need
# (pack xml + one 1 s slice); the rest stays packed.


# %%
def member_path(member: str) -> Path:
    """Path of an archive member (written with backslashes) after unpacking into RAW."""
    return RAW / Path(*member.split("\\"))


def fetch(archive: str) -> Path:
    rar = DATA / f"{archive}.rar"
    if rar.exists():
        return rar
    return Path(hf_hub_download(REPO_ID, f"{archive}.rar", repo_type="dataset", local_dir=DATA))


def extract(rar: Path, members: list[str]) -> None:
    # Members are written with backslashes; 7-Zip on Linux matches only "/".
    missing = [m.replace("\\", os.sep) for m in members if not member_path(m).exists()]
    if missing:
        subprocess.run(
            [SEVENZ, "x", str(rar), f"-o{RAW}", "-y", *missing], check=True, capture_output=True
        )


def read_meta(path: Path) -> dict:
    root = ET.parse(path).getroot()

    def get(tag: str) -> str:
        return (root.findtext(tag) or "").strip()

    return {
        "drone": get("Drone"),
        "serial": get("SerialNumber"),
        "snr_db": float(get("ReferenceSNRLevel")),
        "fc": float(get("CenterFrequency")),
        "fs": float(get("SampleRate")),
        "n": int(get("SampleCount")),
        "dtype": get("DataType"),
    }


@dataclass
class Rec:
    archive: str
    xml: str
    iq: str


RECS = {
    "h16": Rec("YUNZHUO H16", r"YUNZHUO H16\pack1.xml", r"YUNZHUO H16\pack1_0-1s.iq"),
    "mini4": Rec(
        "DJI MINI4 PRO",
        r"DJI MINI4 PRO\VTSBW=10\pack1.xml",
        r"DJI MINI4 PRO\VTSBW=10\pack1_0-1s.iq",
    ),
}
# Second pack of each model: only its xml, to compare serial numbers and SNR (D2).
EXTRA_XML = {
    "h16": ("YUNZHUO H16", r"YUNZHUO H16\pack2.xml"),
    "mini4": ("DJI MINI4 PRO", r"DJI MINI4 PRO\VTSBW=20\pack2.xml"),
}
# The config lists the same records (with forward slashes); keep the two in step.
assert [
    (r["archive"].removesuffix(".rar"), r["pack_xml"], r["slice"]) for r in CONFIG["records"]
] == [(r.archive, r.xml.replace("\\", "/"), r.iq.replace("\\", "/")) for r in RECS.values()]

for key, rec in RECS.items():
    rar = fetch(rec.archive)
    extract(rar, [rec.xml, rec.iq])
    extract(rar, [EXTRA_XML[key][1]])

META = {k: read_meta(member_path(r.xml)) for k, r in RECS.items()}
META2 = {k: read_meta(member_path(m)) for k, (_, m) in EXTRA_XML.items()}
for key in RECS:
    m, m2 = META[key], META2[key]
    print(
        f"{key}: {m['drone']} | {m['dtype']} | fs {m['fs'] / 1e6:.0f} MS/s | fc {m['fc'] / 1e6:.0f} MHz"
        f" | {m['n'] / m['fs']:.2f} s | serial {m['serial']} (pack2: {m2['serial']})"
        f" | SNR {m['snr_db']:.0f} dB (pack2: {m2['snr_db']:.0f} dB)"
    )
    assert m["dtype"] == "Complex Float", "unexpected sample type; the reader assumes complex64"


# %% [markdown]
# ## Helpers


# %%
def load_iq(rec: Rec) -> np.memmap:
    return np.memmap(member_path(rec.iq), dtype=np.complex64, mode="r")


def freq_axis_mhz(nfft: int, fs: float, fc: float) -> np.ndarray:
    return (np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)) + fc) / 1e6


def _power_rows(iq, a: int, s: int, e: int, nfft: int, win: np.ndarray) -> np.ndarray:
    x = np.asarray(iq[a + s * nfft : a + e * nfft]).reshape(-1, nfft) * win
    return np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2


def spectrogram_db(iq, fs: float, t0: float, t1: float, nfft: int, pool: int = 1):
    """Spectrogram in dB, shape (time rows, freq bins); `pool` rows are averaged into one.

    Returns (S, seconds per row).
    """
    assert CHUNK % pool == 0
    win = np.hanning(nfft).astype(np.float32)
    a = int(round(t0 * fs))
    n = int(round((t1 - t0) * fs)) // nfft
    n -= n % pool
    parts = []
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        p = _power_rows(iq, a, s, e, nfft, win)
        if pool > 1:
            p = p.reshape(-1, pool, nfft).mean(axis=1)
        parts.append(p.astype(np.float32))
    return 10 * np.log10(np.concatenate(parts) + 1e-20), nfft * pool / fs


def band_power_db(iq, fs: float, fc: float, f_lo: float, f_hi: float, t1: float, nfft: int = 512):
    """Power inside [f_lo, f_hi] MHz per time bin, in dB. Returns (db, seconds per bin)."""
    freq = freq_axis_mhz(nfft, fs, fc)
    band = (freq >= f_lo) & (freq <= f_hi)
    win = np.hanning(nfft).astype(np.float32)
    n = int(round(t1 * fs)) // nfft
    p = np.empty(n, dtype=np.float32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        p[s:e] = _power_rows(iq, 0, s, e, nfft, win)[:, band].sum(axis=1)
    return 10 * np.log10(p + 1e-20), nfft / fs


def find_bursts(db: np.ndarray, dt: float, margin_db: float = BURST_MARGIN_DB) -> np.ndarray:
    """Runs above (5th percentile + margin); returns an (n, 2) array of [start, end] seconds.

    The 5th percentile stands for the noise floor. It is wrong if the signal is present for
    more than ~95 % of the time.
    """
    on = db > np.percentile(db, 5) + margin_db
    d = np.diff(on.astype(int))
    starts, ends = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
    if on[0]:
        starts = np.r_[0, starts]
    if on[-1]:
        ends = np.r_[ends, on.size]
    runs: list[list[float]] = []
    for s, e in zip(starts * dt, ends * dt, strict=True):
        if runs and s - runs[-1][1] < BURST_MIN_GAP_S:
            runs[-1][1] = e
        else:
            runs.append([s, e])
    kept = [r for r in runs if r[1] - r[0] >= BURST_MIN_DUR_S]
    return np.array(kept, dtype=float).reshape(-1, 2)


def describe(b: np.ndarray, min_ms: float | None = None) -> dict:
    """Duration and start-to-start period of bursts (optionally only those >= min_ms)."""
    dur = (b[:, 1] - b[:, 0]) * 1e3
    sel = b if min_ms is None else b[dur >= min_ms]
    if len(sel) < 2:
        return {"bursts_all": int(len(b)), "bursts_used": int(len(sel))}
    d = (sel[:, 1] - sel[:, 0]) * 1e3
    per = np.diff(sel[:, 0]) * 1e3
    vals, cnt = np.unique(per.round(1), return_counts=True)
    return {
        "bursts_all": int(len(b)),
        "bursts_used": int(len(sel)),
        "duration_ms_min_median_max": [round(float(x), 2) for x in (d.min(), np.median(d), d.max())],
        "period_ms_median": round(float(np.median(per)), 2),
        "period_ms_most_common": [(float(vals[i]), int(cnt[i])) for i in np.argsort(-cnt)[:5]],
    }


def frame_table(b: np.ndarray, total_s: float) -> list[dict]:
    """For several frame lengths: frames touched by a burst and burst starts per frame."""
    rows = []
    for length_ms in FRAME_LENGTHS_MS:
        length = length_ms / 1e3
        n = int(total_s // length)
        first = np.floor(b[:, 0] / length).astype(int)
        starts = np.bincount(first[first < n], minlength=n)
        touched = np.zeros(n, dtype=bool)
        for s, e in b:
            touched[int(s // length) : min(int(e // length) + 1, n)] = True
        rows.append(
            {
                "frame_ms": length_ms,
                "frames": n,
                "frames_with_signal": int(touched.sum()),
                "burst_starts_per_frame_mean": round(float(starts.mean()), 2),
                "burst_starts_per_frame_max": int(starts.max()),
            }
        )
    return rows


def find_blobs(S: np.ndarray, dt: float, freq: np.ndarray):
    """Connected areas well above the median level. Returns (start s, centre MHz, width MHz)."""
    mask = S > np.median(S) + BLOB_MARGIN_DB
    lab, n = ndimage.label(mask)
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    objs = ndimage.find_objects(lab)
    keep = np.flatnonzero(areas >= BLOB_MIN_AREA)
    step = float(freq[1] - freq[0])
    t0 = np.array([objs[i][0].start for i in keep]) * dt
    lo = freq[[objs[i][1].start for i in keep]]
    hi = freq[[objs[i][1].stop - 1 for i in keep]]
    return t0, (lo + hi) / 2, hi - lo + step


def finish(fig, name: str) -> None:
    fig.savefig(FIGS / name, dpi=120, bbox_inches="tight")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)


def plot_spectrogram(S, dt, t0, fs, fc, unit, name):
    k = 1e3 if unit == "ms" else 1.0
    extent = [t0 * k, (t0 + S.shape[0] * dt) * k, (fc - fs / 2) / 1e6, (fc + fs / 2) / 1e6]
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(
        S.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        vmin=np.percentile(S, 1),
        vmax=np.percentile(S, 99.9),
    )
    ax.set_xlabel(f"time, {unit}")
    ax.set_ylabel("frequency, MHz")
    fig.colorbar(im, label="dB (relative)")
    finish(fig, name)


# %% [markdown]
# ## YUNZHUO H16 (remote control)
# Overview of the whole slice is only for orientation: 16 rows are averaged into one, so short
# bursts blur. Measure on the zoom and on the band power, never on the overview.

# %%
rec, meta = RECS["h16"], META["h16"]
FS, FC = meta["fs"], meta["fc"]
T = meta["n"] / FS
iq = load_iq(rec)
assert iq.shape[0] == meta["n"], "file size does not match SampleCount in the xml"

S, dt = spectrogram_db(iq, FS, 0.0, T, nfft=1024, pool=16)
plot_spectrogram(S, dt, 0.0, FS, FC, "s", "h16_overview.png")
S, dt = spectrogram_db(iq, FS, 0.0, 0.010, nfft=512)
plot_spectrogram(S, dt, 0.0, FS, FC, "ms", "h16_zoom_10ms.png")

# %%
db, dt = band_power_db(iq, FS, FC, *H16_BAND_MHZ, t1=T)
b = find_bursts(db, dt)
h16 = {
    "band_mhz": H16_BAND_MHZ,
    "all_bursts": describe(b),
    "main_bursts": describe(b, H16_MAIN_MIN_MS),
    "frames": frame_table(b, T),
}

# The level falls during the slice, so a fixed margin loses late bursts: compare margins.
main_starts = {}
for margin in (10.0, 6.0, 4.0):
    bm = find_bursts(db, dt, margin_db=margin)
    bm = bm[(bm[:, 1] - bm[:, 0]) * 1e3 >= H16_MAIN_MIN_MS]
    per_100ms = np.histogram(bm[:, 0], bins=np.arange(0, T + 0.1, 0.1))[0]
    main_starts[f"+{margin:g} dB"] = {"count": int(len(bm)), "per_100ms": per_100ms.tolist()}
h16["main_bursts_by_margin"] = main_starts
results["h16"] = h16
print(json.dumps(h16, indent=1))

# %% [markdown]
# ## DJI MINI4 PRO (drone), pack1 with VTSBW=10

# %%
rec, meta = RECS["mini4"], META["mini4"]
FS, FC = meta["fs"], meta["fc"]
T = meta["n"] / FS
iq = load_iq(rec)
assert iq.shape[0] == meta["n"], "file size does not match SampleCount in the xml"

S, dt = spectrogram_db(iq, FS, 0.0, T, nfft=1024, pool=64)
plot_spectrogram(S, dt, 0.0, FS, FC, "s", "mini4_overview.png")
S, dt = spectrogram_db(iq, FS, 0.0, 0.010, nfft=512)
plot_spectrogram(S, dt, 0.0, FS, FC, "ms", "mini4_zoom_10ms.png")

# %%
db, dt = band_power_db(iq, FS, FC, *MINI4_VIDEO_BAND_MHZ, t1=T)
b = find_bursts(db, dt)
mini4 = {
    "video_band_mhz": MINI4_VIDEO_BAND_MHZ,
    "video_bursts": describe(b),
    "frames_video_only": frame_table(b, T),
}

# %% [markdown]
# Blobs: separate bright areas on the whole band during the first 0.2 s. A blob is a rough
# stand-in for one detector box; the count is an order of magnitude, not a prediction.

# %%
BLOB_T = min(0.2, T)
NFFT_B, POOL_B = 256, 16
cache = CACHE / f"mini4_pack1_0-1s_n{NFFT_B}_p{POOL_B}_{BLOB_T}s.npy"
if cache.exists():
    S = np.load(cache)
else:
    S, _ = spectrogram_db(iq, FS, 0.0, BLOB_T, nfft=NFFT_B, pool=POOL_B)
    np.save(cache, S)
dt = NFFT_B * POOL_B / FS
freq = freq_axis_mhz(NFFT_B, FS, FC)

t0, fc_blob, width = find_blobs(S, dt, freq)
wide, narrow = width >= 8, width < 5  # MHz; blobs in between are in neither group
edge = 5.0  # MHz: skip the first and last MHz of the captured band (receiver filter edge)
inner = narrow & (fc_blob > freq[0] + edge) & (fc_blob < freq[-1] - edge)

blobs = {
    "window_s": BLOB_T,
    "blobs": int(len(t0)),
    "wide": int(wide.sum()),
    "narrow": int(narrow.sum()),
    "between": int((~wide & ~narrow).sum()),
    "narrow_width_mhz_median": round(float(np.median(width[narrow])), 1),
    "narrow_channels_mhz": {
        float(k): int(v) for k, v in zip(*np.unique(fc_blob[inner].round(0), return_counts=True), strict=True)
    },
    "per_frame": {},
}
for length_ms in (5, 10, 20):
    k = np.bincount((t0 // (length_ms / 1e3)).astype(int), minlength=int(BLOB_T / (length_ms / 1e3)))
    blobs["per_frame"][f"{length_ms} ms"] = {"mean": round(float(k.mean()), 1), "max": int(k.max())}
mini4["blobs"] = blobs
results["mini4"] = mini4
print(json.dumps(mini4, indent=1))

hist, edges = np.histogram(fc_blob[narrow], bins=np.arange(freq[0], freq[-1] + 5, 5))
for h, e in zip(hist, edges[:-1], strict=False):
    if h:
        print(f"{e:7.0f}-{e + 5:.0f} MHz: {'#' * int(h)} {int(h)}")

print("\nnarrow blobs in time order (first 30):")
for i in np.flatnonzero(narrow)[np.argsort(t0[narrow])][:30]:
    print(f"{t0[i] * 1e3:8.2f} ms  {fc_blob[i]:7.1f} MHz  width {width[i]:.1f} MHz")

# %%
fig, ax = plt.subplots(figsize=(12, 4))
ax.scatter(t0[inner] * 1e3, fc_blob[inner], s=10, label="narrow")
ax.scatter(t0[wide] * 1e3, fc_blob[wide], s=6, c="tab:orange", label="wide (video)")
ax.set_xlim(0, min(100, BLOB_T * 1e3))
ax.set_xlabel("time, ms")
ax.set_ylabel("centre frequency, MHz")
ax.legend()
finish(fig, "mini4_blobs_time_freq.png")

# %% [markdown]
# ## Save the numbers for the issue comment

# %%
results["pack_meta"] = {k: {"pack1": META[k], "pack2": META2[k]} for k in RECS}
(FIGS / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
print("saved:", FIGS / "results.json")
