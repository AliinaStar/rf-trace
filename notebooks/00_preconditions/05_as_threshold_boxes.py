"""P0-1b (#26), D3: can a threshold draw the boxes that the `oracle` backend needs?

RFUAV ships no boxes for its raw recordings: ImageSet has only .jpg, and the detection set on
Roboflow (rui-shi/drone-signal-detect-few-shot, 364 images, 15 signal-type classes) is drawn on
its own pictures, with no link to our recordings or our STFT. So `oracle` can only work if a
simple rule draws the boxes: "power well above the noise floor, as connected areas".

This notebook draws such boxes per 10 ms frame on one 1 s slice of four kinds of signal:
YUNZHUO H16 (periodic remote control), DJI MINI4 PRO (2.4 GHz drone), DJI AVATA2 (5.8 GHz
drone) and FUTABA T14SG (a remote control with no clear burst period in notebook 03), and shows
them over the spectrogram. Per recording:

- boxes per frame (mean, median, max) and frames with at least one box;
- the share of above-floor energy that lies inside kept boxes (low = much signal lost as
  "noise" specks);
- the share of connected areas dropped as too small;
- box duration and bandwidth (medians);
- the share of boxes cut by a frame edge.

A self-test on synthetic bursts with known boxes runs first: recall at IoU >= 0.5, and false
boxes on pure noise. RFUAV has no true boxes, so on real data the pictures are the check. All
thresholds are our own choices.

The full run downloads about 20 GB, so it runs on Kaggle through `scripts/kaggle_notebook.py`
(RFTRACE_RUN_REAL=1). Without it only the self-test runs.
"""

# %%
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle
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
CONFIG = yaml.safe_load((ROOT / "configs" / "chk_rfuav_threshold_boxes.yaml").read_text("utf-8"))
M = CONFIG["measurement"]
OUT = ROOT / "runs" / "p0-1b_threshold_boxes"
DATA = ROOT / "data" / "rfuav" / "threshold_boxes"
FIGS = OUT / "figs"
for _d in (OUT, DATA, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Drawing boxes


# %%
def pooled_power(iq: np.ndarray, nfft: int, pool: int) -> np.ndarray:
    """Hann |FFT|^2 rows of `nfft` samples, `pool` rows averaged; shape (cells, bins)."""
    n = len(iq) // nfft
    n -= n % pool
    win = np.hanning(nfft).astype(np.float32)
    out = np.empty((n // pool, nfft), dtype=np.float32)
    step = 4096 - 4096 % pool
    for s in range(0, n, step):
        e = min(s + step, n)
        seg = np.asarray(iq[s * nfft : e * nfft]).reshape(-1, nfft) * win
        p = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2
        out[s // pool : e // pool] = p.reshape(-1, pool, nfft).mean(axis=1)
    return out


def boxes_in_frame(P: np.ndarray, floor_db: np.ndarray, edge: int) -> tuple[list, float, int, int]:
    """Boxes (row0, row1, bin0, bin1), half-open, in one frame of pooled power `P`.

    `edge` bins at each side of the band are skipped: the receiver filter edge makes false
    boxes there. Also returns the share of above-floor energy inside kept boxes, and the counts
    of all and of dropped (too small) connected areas."""
    db = 10 * np.log10(P + 1e-20)
    mask = db > floor_db + M["margin_db"]
    mask[:, :edge] = False
    mask[:, mask.shape[1] - edge :] = False
    c = M["closing"]
    # Pad by repeating the edges first: plain closing erodes away the first and last rows, so a
    # burst cut by the frame edge would lose its edge cells.
    padded = np.pad(mask, c, mode="edge")
    mask = ndimage.binary_closing(padded, structure=np.ones((c, c)))[c:-c, c:-c]
    lab, n = ndimage.label(mask)
    excess = np.clip(P - 10 ** (floor_db / 10), 0, None) * mask
    boxes, kept_energy = [], 0.0
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if areas[i] < M["min_area_cells"]:
            continue
        boxes.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop))
        kept_energy += float(excess[sl][lab[sl] == i].sum())
    total = float(excess.sum())
    return boxes, (kept_energy / total if total > 0 else float("nan")), n, n - len(boxes)


def draw_boxes(iq: np.ndarray, fs: float) -> dict:
    """Boxes for every frame of a recording, plus the per-recording numbers."""
    P = pooled_power(iq, M["nfft"], M["pool_rows"])
    cell_s = M["nfft"] * M["pool_rows"] / fs
    per_frame = int(round(M["frame_ms"] / 1e3 / cell_s))
    floor_db = np.percentile(10 * np.log10(P[::4] + 1e-20), M["noise_percentile"], axis=0)
    edge = int(np.ceil(M["edge_mhz"] * 1e6 / (fs / M["nfft"])))
    frames, shares, areas, dropped = [], [], 0, 0
    for f0 in range(0, len(P) - per_frame + 1, per_frame):
        b, share, n, d = boxes_in_frame(P[f0 : f0 + per_frame], floor_db, edge)
        frames.append(b)
        if not np.isnan(share):
            shares.append(share)
        areas += n
        dropped += d
    counts = np.array([len(b) for b in frames])
    allb = [x for b in frames for x in b]
    bin_hz = fs / M["nfft"]
    return {
        "P": P,
        "floor_db": floor_db,
        "per_frame": per_frame,
        "cell_s": cell_s,
        "frames": frames,
        "stats": {
            "frames": int(len(frames)),
            "frames_with_boxes": int((counts > 0).sum()),
            "boxes_per_frame_mean_median_max": [
                round(float(counts.mean()), 2),
                float(np.median(counts)),
                int(counts.max()),
            ],
            "energy_in_kept_boxes": round(float(np.mean(shares)), 3) if shares else None,
            "areas_dropped_as_small": round(dropped / areas, 3) if areas else None,
            "box_ms_median": round(float(np.median([(r1 - r0) * cell_s * 1e3 for r0, r1, _, _ in allb])), 3)
            if allb
            else None,
            "box_mhz_median": round(float(np.median([(c1 - c0) * bin_hz / 1e6 for _, _, c0, c1 in allb])), 2)
            if allb
            else None,
            "boxes_cut_by_frame_edge": round(
                float(np.mean([r0 == 0 or r1 == per_frame for r0, r1, _, _ in allb])), 3
            )
            if allb
            else None,
        },
    }


def show_frame(res: dict, k: int, fs: float, fc: float, name: str) -> None:
    per = res["per_frame"]
    S = 10 * np.log10(res["P"][k * per : (k + 1) * per] + 1e-20)
    cell_ms = res["cell_s"] * 1e3
    bin_mhz = fs / M["nfft"] / 1e6
    f_lo = (fc - fs / 2) / 1e6
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(
        S.T,
        origin="lower",
        aspect="auto",
        extent=[0, per * cell_ms, f_lo, f_lo + M["nfft"] * bin_mhz],
        vmin=np.percentile(S, 5),
        vmax=np.percentile(S, 99.9),
    )
    for r0, r1, c0, c1 in res["frames"][k]:
        ax.add_patch(
            Rectangle(
                (r0 * cell_ms, f_lo + c0 * bin_mhz),
                (r1 - r0) * cell_ms,
                (c1 - c0) * bin_mhz,
                fill=False,
                edgecolor="r",
                linewidth=0.8,
            )
        )
    ax.set_xlabel("time in frame, ms")
    ax.set_ylabel("frequency, MHz")
    ax.set_title(f"{name}, frame {k}: {len(res['frames'][k])} boxes", fontsize=9)
    fig.savefig(FIGS / f"{name.replace(' ', '_')}_frame{k}.png", dpi=100, bbox_inches="tight")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)


# %% [markdown]
# ## Self-test on synthetic bursts
# Bursts of band-limited noise at known times and frequencies, plus one noise-only stretch. The
# boxes must find >= 90 % of them at IoU >= 0.5, and noise alone must give almost no boxes.


# %%
def self_test() -> dict:
    rng = np.random.default_rng(0)
    fs, n = 20e6, int(0.1 * 20e6)
    t = np.arange(n) / fs
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (0.05 / np.sqrt(2))
    truth = []
    for t0 in np.arange(0.002, 0.05, 0.004):  # bursts only in the first half
        f0, bw, dur = rng.uniform(-7e6, 7e6), rng.uniform(0.5e6, 2e6), rng.uniform(0.6e-3, 1.5e-3)
        i0, i1 = int(t0 * fs), int((t0 + dur) * fs)
        noise = rng.standard_normal(i1 - i0) + 1j * rng.standard_normal(i1 - i0)
        spec = np.fft.fft(noise)
        spec[np.abs(np.fft.fftfreq(i1 - i0, 1 / fs)) > bw / 2] = 0  # exactly bw wide around 0
        band = np.fft.ifft(spec)
        iq[i0:i1] += 0.3 * band / np.abs(band).std() * np.exp(2j * np.pi * f0 * t[i0:i1])
        truth.append((t0, t0 + dur, f0 - bw / 2, f0 + bw / 2))
    res = draw_boxes(iq.astype(np.complex64), fs)
    cell_s, bin_hz, per = res["cell_s"], fs / M["nfft"], res["per_frame"]
    found = []
    for k, frame in enumerate(res["frames"]):
        for r0, r1, c0, c1 in frame:
            found.append(((k * per + r0) * cell_s, (k * per + r1) * cell_s,
                          c0 * bin_hz - fs / 2, c1 * bin_hz - fs / 2))

    def iou(a, b):
        dt = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        df = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
        inter = dt * df
        return inter / ((a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter)

    # A burst cut by a frame edge is two boxes; match each true box to its best box.
    recall = np.mean([max((iou(tr, f) for f in found), default=0) >= 0.5 for tr in truth])
    noise_only = [b for k, b in enumerate(res["frames"]) if (k + 1) * per * cell_s > 0.06]
    false_per_frame = float(np.mean([len(b) for b in noise_only]))
    out = {"bursts": len(truth), "recall_iou50": round(float(recall), 3),
           "false_boxes_per_noise_frame": round(false_per_frame, 3), **res["stats"]}
    assert recall >= 0.9, out
    assert false_per_frame <= 0.1, out
    return out


results: dict = {"config": CONFIG, "self_test": self_test(), "records": {}}
print(json.dumps(results["self_test"], indent=1))

# %% [markdown]
# ## The recordings (full run only)
# Two frames per recording are shown: the first one and the one with the most boxes.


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
        res = draw_boxes(iq, fs)
        del iq
        busiest = int(np.argmax([len(b) for b in res["frames"]]))
        for k in sorted({0, busiest}):
            show_frame(res, k, fs, fc, rec["name"])
        results["records"][rec["name"]] = {"fc_mhz": fc / 1e6, **res["stats"]}
        print(rec["name"], json.dumps(results["records"][rec["name"]]))
        (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
else:
    print("RFTRACE_RUN_REAL is not set: self-test only.")
(OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
