"""P0-1b (#26): are the packs of one RFUAV remote control one continuous capture?

`docs/contracts.md` ("Splitting RFUAV") treats alike packs of one model as one session until
this check says otherwise. For each archive in `configs/chk_rfuav_pack_continuity.yaml` the
notebook lists the packs, unpacks only the slices at pack edges, and for every ordered pair of
packs (A, B) tests the boundary "last slice of A -> first slice of B" as if B went on from A:

- xml: fields that differ between the two packs (`SerialNumber`, `SampleCount` ignored);
- noise: per-bin noise floor at the end of A vs the start of B, as a level and a shape change;
- burst phase: the period P of the burst train is measured on A, then both edges are folded
  modulo P on ONE time axis that runs on from A into B. If B continues A, the two folded
  profiles line up (lag about 0); separate captures land at a random lag.

Controls. Positive: the same test between two neighbouring slices of one pack, which are one
capture by construction; if that fails, the test says nothing for that model. Negative: the
packs of a drone cut 46 h apart (DJI MAVIC3 PRO), where a break is expected. A self-test on
synthetic bursts runs first, everywhere.

What a verdict means: "continuous" = B starts where A ended. A gap inside one capture also
reads as a break, and a break does not prove different conditions (same unit on the same
cable, minutes apart). All thresholds are our own choices.

Runs as a Kaggle script kernel (CPU, internet on) so the archives (about 19 GB) never reach the
laptop: the kernel is this file with CONFIG_TEXT and GIT_SHA filled in. Locally only the
self-test runs, unless RUN_REAL=1. Output: `results.json` and one figure per boundary, in
/kaggle/working on Kaggle or `runs/p0-1b_pack_continuity/` locally.
"""

# %%
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

CONFIG_TEXT: str | None = None  # the Kaggle build pastes the config here
GIT_SHA: str | None = None  # the Kaggle build pastes the commit here

REPO_ID = "kitofrank/RFUAV"
ON_KAGGLE = Path("/kaggle/working").is_dir()
RUN_REAL = ON_KAGGLE or os.environ.get("RUN_REAL") == "1"


def repo_root() -> Path | None:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    return None


ROOT = repo_root()
if CONFIG_TEXT is None:
    CONFIG_TEXT = (ROOT / "configs" / "chk_rfuav_pack_continuity.yaml").read_text(encoding="utf-8")
CONFIG = yaml.safe_load(CONFIG_TEXT)
M = CONFIG["measurement"]

OUT = Path("/kaggle/working") if ON_KAGGLE else ROOT / "runs" / "p0-1b_pack_continuity"
WORK = Path("/tmp/rfuav") if ON_KAGGLE else ROOT / "data" / "rfuav" / "continuity"
FIGS = OUT / "figs"
for _d in (OUT, WORK, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## The boundary test


# %%
def spectrogram_db(x: np.ndarray, nfft: int) -> np.ndarray:
    """Rows of `nfft` samples (no overlap, Hann window) -> dB power, shape (rows, bins)."""
    n = len(x) // nfft
    win = np.hanning(nfft).astype(np.float32)
    out = np.empty((n, nfft), dtype=np.float32)
    for s in range(0, n, 4096):
        e = min(s + 4096, n)
        seg = np.asarray(x[s * nfft : e * nfft]).reshape(-1, nfft) * win
        p = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2
        out[s:e] = 10 * np.log10(p + 1e-20)
    return out


def edge_features(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin noise floor (dB) and, per row, 1.0 if a burst is on.

    On/off, not a bin count: the count depends on which frequency a hopping burst lands on,
    and that variation would hide the timing."""
    floor = np.percentile(S, M["noise_percentile"], axis=0)
    occupied = (S > floor + M["occupancy_margin_db"]).sum(axis=1)
    return floor, (occupied >= M["min_active_bins"]).astype(np.float64)


def find_period(occ: np.ndarray, dt: float) -> tuple[float | None, float]:
    """Burst period from the autocorrelation of the occupancy: the first peak that is at
    least half the strongest one. A multiple of the period can peak higher (rows line up with
    the burst edges there), and folding at a multiple makes the lag ambiguous by whole periods."""
    x = occ - occ.mean()
    if not x.any():
        return None, 0.0
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    lo = max(int(M["period_ms"][0] / 1e3 / dt), 2)
    hi = min(int(M["period_ms"][1] / 1e3 / dt), n // 4)
    seg = acf[lo:hi]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks:
        return None, 0.0
    best = max(seg[i] for i in peaks)
    first = next(i for i in peaks if seg[i] >= 0.5 * best)
    return (first + lo) * dt, float(seg[first])


def fold(occ: np.ndarray, t: np.ndarray, period: float, bins: int) -> np.ndarray:
    """Mean occupancy per phase bin of `period`; `t` is the absolute time of each row."""
    ph = np.floor((t % period) / period * bins).astype(int) % bins
    total = np.bincount(ph, weights=occ, minlength=bins)
    count = np.bincount(ph, minlength=bins)
    return total / np.maximum(count, 1)


def refine_period(occ: np.ndarray, t: np.ndarray, p0: float, bins: int) -> float:
    """The period within +-1 % of p0 that gives the sharpest folded profile."""
    grid = p0 * (1 + np.linspace(-0.01, 0.01, 401))
    contrast = [fold(occ, t, p, bins).std() for p in grid]
    return float(grid[int(np.argmax(contrast))])


def profile_lag(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float]:
    """Circular shift of b against a, in periods (-0.5, 0.5], and the correlation there."""
    a, b = a - a.mean(), b - b.mean()
    if not a.any() or not b.any():
        return None, 0.0
    cc = np.fft.irfft(np.fft.rfft(b) * np.conj(np.fft.rfft(a)), len(a))
    cc /= np.linalg.norm(a) * np.linalg.norm(b)
    k = int(np.argmax(cc))
    lag = k / len(a)
    return (lag - 1 if lag > 0.5 else lag), float(cc[k])


def test_boundary(x_end: np.ndarray, y_start: np.ndarray, fs: float, x_len: int, name: str):
    """Treat `y_start` as the samples right after `x_end`, which are the last samples of a
    slice `x_len` samples long. Returns the measurements and a verdict."""
    nfft = M["nfft"]
    dt = nfft / fs
    floor_x, occ_x = edge_features(spectrogram_db(x_end, nfft))
    floor_y, occ_y = edge_features(spectrogram_db(y_start, nfft))
    tx = (x_len - len(x_end) + np.arange(len(occ_x)) * nfft + nfft / 2) / fs
    ty = (x_len + np.arange(len(occ_y)) * nfft + nfft / 2) / fs
    diff = floor_y - floor_x
    res = {
        "noise_level_db": round(float(np.median(diff)), 2),
        "noise_shape_db": round(float(np.std(diff - np.median(diff))), 2),
    }
    p0, acf_peak = find_period(occ_x, dt)
    res["acf_peak"] = round(acf_peak, 3)
    if p0 is None or acf_peak < M["min_acf_peak"]:
        res.update(period_ms=None, lag=None, profile_corr=None, verdict="no_period")
        return res
    bins = M["fold_bins"]
    period = refine_period(occ_x, tx, p0, bins)
    px, py = fold(occ_x, tx, period, bins), fold(occ_y, ty, period, bins)
    lag, corr = profile_lag(px, py)
    res.update(period_ms=round(period * 1e3, 4), lag=round(lag, 4), profile_corr=round(corr, 3))
    if corr < M["min_profile_corr"]:
        res["verdict"] = "unclear"
    elif abs(lag) <= M["lag_tol"] and abs(res["noise_level_db"]) <= M["noise_tol_db"]:
        res["verdict"] = "continuous"
    else:
        res["verdict"] = "break"

    fig, ax = plt.subplots(figsize=(7, 3))
    phase = np.arange(bins) / bins
    ax.plot(phase, px, label="end of A")
    ax.plot(phase, py, label="start of B")
    ax.set_xlabel(f"phase of P = {period * 1e3:.3f} ms")
    ax.set_ylabel("share of rows with a burst on")
    ax.set_title(f"{name}: lag {lag:+.3f} P, corr {corr:.2f} -> {res['verdict']}", fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(FIGS / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return res


# %% [markdown]
# ## Self-test on synthetic bursts
# One stream cut in two must read "continuous"; the same stream with B shifted by part of a
# period must read "break". The period is not a multiple of the row length on purpose.


# %%
def synth(n: int, fs: float, t0: float, period: float, burst: float, rng) -> np.ndarray:
    """Bursts of `burst` s every `period` s, each on a random one of three tones, plus noise."""
    t = t0 + np.arange(n) / fs
    k = np.floor(t / period).astype(np.int64)
    tones = np.array([-2e6, 0.7e6, 3.1e6])[(k * 7919) % 3]  # tone fixed per burst, any t0
    on = (t - k * period) < burst
    sig = on * np.exp(2j * np.pi * tones * t)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (0.1 / np.sqrt(2))
    return (sig + noise).astype(np.complex64)


def self_test() -> dict:
    rng = np.random.default_rng(0)
    fs, period, burst, x_len = 10e6, 4.987e-3, 2.9e-3, int(1.0 * 10e6)
    e = int(M["edge_s"] * fs)
    x_end = synth(e, fs, (x_len - e) / fs, period, burst, rng)
    same = synth(e, fs, x_len / fs, period, burst, rng)
    shifted = synth(e, fs, x_len / fs + 0.37 * period, period, burst, rng)
    out = {
        "continuous": test_boundary(x_end, same, fs, x_len, "selftest_continuous"),
        "break": test_boundary(x_end, shifted, fs, x_len, "selftest_break"),
    }
    assert out["continuous"]["verdict"] == "continuous", out
    assert out["break"]["verdict"] == "break", out
    assert abs(out["continuous"]["period_ms"] - period * 1e3) < 0.01, out
    return out


results: dict = {"git_sha": GIT_SHA, "config": CONFIG, "self_test": self_test(), "archives": {}}
print(json.dumps(results["self_test"], indent=1))

# %% [markdown]
# ## Getting the edge slices
# 7-Zip is the only reader of these RAR5 archives here; on Kaggle the official Linux build is
# fetched when `7zz` is not installed.


# %%
def sevenzip() -> str:
    """Official 7-Zip. Not p7zip's `7z` on Linux: Kaggle ships it without the RAR codec
    ("Unsupported Method" on every member)."""
    if found := shutil.which("7zz"):
        return found
    if sys.platform == "linux":  # Kaggle: fetch the official build
        dst = WORK / "7zip"
        dst.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CONFIG["tools"]["sevenzip_linux_url"]) as r:
            data = r.read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as tf:
            tf.extract("7zz", dst)
        (dst / "7zz").chmod(0o755)
        return str(dst / "7zz")
    if found := shutil.which("7z"):
        return found
    windows = Path(r"C:\Program Files\7-Zip\7z.exe")
    if windows.exists():
        return str(windows)
    raise RuntimeError("7-Zip not found: install it or put it on PATH")


def run7z(*args: str) -> str:
    res = subprocess.run([SEVENZ, *args], capture_output=True, text=True, errors="replace")
    if res.returncode not in (0, 1):  # 1 = warning
        raise RuntimeError(f"7z {args[0]} failed ({res.returncode}): {res.stderr[:500]}")
    return res.stdout


SLICE = re.compile(r"^(pack\d+)_(\d+)-(\d+)s\.iq$")


def packs_of(members: list[str]) -> dict[tuple[str, str], dict]:
    """(folder, pack prefix) -> {"slices": {start_s: member}, "xml": member or None}."""
    slices: dict = defaultdict(dict)
    xmls: dict = defaultdict(list)
    for m in members:
        p = PurePosixPath(m)
        if p.suffix == ".xml":
            xmls[str(p.parent)].append(m)
        elif sl := SLICE.match(p.name):
            slices[(str(p.parent), sl[1])][int(sl[2])] = m
    packs = {}
    for (folder, prefix), s in sorted(slices.items()):
        own = f"{folder}/{prefix}.xml" if folder != "." else f"{prefix}.xml"
        xml = own if own in xmls[folder] else (xmls[folder][0] if len(xmls[folder]) == 1 else None)
        packs[(folder, prefix)] = {"slices": dict(sorted(s.items())), "xml": xml}
    return packs


def read_xml(path: Path) -> dict:
    return {el.tag: (el.text or "").strip() for el in ET.parse(path).getroot()}


def pack_name(key: tuple[str, str]) -> str:
    return f"{key[0]}/{key[1]}"


# %% [markdown]
# ## One archive: download, unpack the edges, test every boundary, delete


# %%
def check_archive(archive: str) -> dict:
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    rar = Path(hf_hub_download(REPO_ID, archive, repo_type="dataset", local_dir=WORK))
    listing = run7z("l", "-slt", str(rar))
    members = [
        line[7:].replace("\\", "/") for line in listing.splitlines() if line.startswith("Path = ")
    ][1:]  # the first "Path" is the archive itself
    packs = packs_of(members)

    need, boundaries = set(), []
    for key, pk in packs.items():
        starts = list(pk["slices"])
        if pk["xml"]:
            need.add(pk["xml"])
        need.update([pk["slices"][starts[0]], pk["slices"][starts[-1]]])
        if len(starts) >= 2 and starts[-1] - starts[-2] == 1:  # positive control
            a, b = pk["slices"][starts[-2]], pk["slices"][starts[-1]]
            need.add(a)
            boundaries.append(("within_pack", key, key, a, b))
    for ka, kb in itertools.permutations(packs, 2):
        a = packs[ka]["slices"][max(packs[ka]["slices"])]
        b = packs[kb]["slices"][min(packs[kb]["slices"])]
        boundaries.append(("between_packs", ka, kb, a, b))

    out_dir = WORK / "x"
    shutil.rmtree(out_dir, ignore_errors=True)
    run7z("x", str(rar), f"-o{out_dir}", "-y", *sorted(need))
    rar.unlink()

    def local(member: str) -> Path:
        return out_dir / Path(*member.split("/"))

    xml = {k: read_xml(local(pk["xml"])) if pk["xml"] else {} for k, pk in packs.items()}
    rows = []
    for kind, ka, kb, a, b in boundaries:
        fs = float(xml[ka].get("SampleRate") or 100e6)
        xa = np.memmap(local(a), dtype=np.complex64, mode="r")
        yb = np.memmap(local(b), dtype=np.complex64, mode="r")
        e = int(M["edge_s"] * fs)
        name = f"{archive[:-4]}__{kind}__{PurePosixPath(a).name}__{PurePosixPath(b).name}"
        row = {
            "kind": kind,
            "a": a,
            "b": b,
            "xml_diff": {
                k: [xml[ka].get(k), xml[kb].get(k)]
                for k in sorted(set(xml[ka]) | set(xml[kb]))
                if k not in ("SerialNumber", "SampleCount") and xml[ka].get(k) != xml[kb].get(k)
            },
            **test_boundary(xa[-e:], yb[:e], fs, len(xa), name),
        }
        del xa, yb
        rows.append(row)
        print(f"  {row['verdict']:10s} lag {row['lag']} corr {row['profile_corr']} "
              f"noise {row['noise_level_db']:+.2f} dB  xml {row['xml_diff']}  {a} -> {b}")
    shutil.rmtree(out_dir, ignore_errors=True)
    return {
        "packs": {
            pack_name(k): {
                "slices": len(pk["slices"]),
                "xml": {t: xml[k].get(t) for t in ("SerialNumber", "ReferenceSNRLevel")},
            }
            for k, pk in packs.items()
        },
        "boundaries": rows,
        "seconds": round(time.time() - t0),
    }


# %% [markdown]
# ## Run (Kaggle, or locally with RUN_REAL=1)

# %%
if RUN_REAL:
    SEVENZ = sevenzip()
    print("7-Zip:", SEVENZ, "| free disk:", shutil.disk_usage(WORK).free // 2**30, "GB")
    for archive in CONFIG["archives"] + CONFIG["negative_controls"]:
        print(archive)
        try:
            results["archives"][archive] = check_archive(archive)
        except Exception as exc:  # one broken archive must not lose the others
            results["archives"][archive] = {"error": repr(exc)}
            print("  ERROR", repr(exc))
        (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
else:
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("RUN_REAL is off: self-test only.")

# %% [markdown]
# ## Verdicts per model

# %%
for archive, r in results["archives"].items():
    if "error" in r:
        print(f"{archive:24s} ERROR {r['error']}")
        continue
    by_kind = defaultdict(list)
    for row in r["boundaries"]:
        by_kind[row["kind"]].append(row["verdict"])
    print(f"{archive:24s} within pack: {by_kind['within_pack']}  between packs: {by_kind['between_packs']}")
