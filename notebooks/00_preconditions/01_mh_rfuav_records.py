# %%
from collections import defaultdict

from huggingface_hub import HfApi

api = HfApi()
files = [
    (f.path, getattr(f, "size", None))
    for f in api.list_repo_tree("kitofrank/RFUAV", repo_type="dataset", recursive=True)
    if hasattr(f, "size")
]
print("files:", len(files))

by_top = defaultdict(lambda: [0, 0])
for path, size in files:
    top = "/".join(path.split("/")[:2])
    by_top[top][0] += 1
    by_top[top][1] += size or 0
for top, (n, total) in sorted(by_top.items()):
    print(f"{top:60s} {n:5d} files {total / 1e9:8.2f} GB")

# %%
from collections import Counter
from pathlib import PurePosixPath

img = [p for p, _ in files if p.startswith("ImageSet-AllDrones-MatlabPipeline/")]
print(Counter(PurePosixPath(p).suffix.lower() for p in img))
for p in img[:8] + img[-4:]:
    print(p)

# %%
from huggingface_hub import hf_hub_download

readme = hf_hub_download(
    "kitofrank/RFUAV", "README.md", repo_type="dataset", local_dir="data/rfuav_meta"
)
print(open(readme, encoding="utf-8").read()[:6000])

# %%
from huggingface_hub import hf_hub_download

p = hf_hub_download(
    "kitofrank/RFUAV", "YUNZHUO H16.rar", repo_type="dataset", local_dir="data/rfuav"
)
print(p)
# %%

# %%
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError(f"repo root not found from {here}")


ROOT = repo_root()
raw = ROOT / "data" / "rfuav" / "raw" / "YUNZHUO H16"
print("root:", ROOT)
print(sorted(p.name for p in raw.iterdir()))

print((raw / "pack1.xml").read_text(encoding="utf-8"))

iq = np.memmap(raw / "pack1_0-1s.iq", dtype=np.complex64, mode="r")
print("samples:", iq.shape[0], "seconds at 100 MS/s:", iq.shape[0] / 100e6)
print(iq[:5])
print("max |x| in first 1M samples:", np.abs(iq[:1_000_000]).max())
print("any NaN in first 1M:", bool(np.isnan(iq[:1_000_000]).any()))
# %%

# %%
import matplotlib.pyplot as plt

FS, CF = 100e6, 2.44e9
NFFT, POOL = 1024, 16
win = np.hanning(NFFT).astype(np.float32)
iq = np.memmap(raw / "pack1_0-1s.iq", dtype=np.complex64, mode="r")

n_frames = iq.shape[0] // NFFT
step = POOL * 256
cols = []
for s in range(0, n_frames - POOL + 1, step):
    e = min(s + step, n_frames)
    e -= (e - s) % POOL
    x = np.asarray(iq[s * NFFT : e * NFFT]).reshape(-1, NFFT) * win
    p = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2
    cols.append(p.astype(np.float32).reshape(-1, POOL, NFFT).mean(axis=1))
S = np.concatenate(cols)  # (time, freq)
S_db = 10 * np.log10(S + 1e-20)

t_end = S.shape[0] * POOL * NFFT / FS
extent = [0, t_end, (CF - FS / 2) / 1e6, (CF + FS / 2) / 1e6]
fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(
    S_db.T, origin="lower", aspect="auto", extent=extent,
    vmin=np.percentile(S_db, 1), vmax=np.percentile(S_db, 99.9),
)
ax.set_xlabel("time, s")
ax.set_ylabel("frequency, MHz")
fig.colorbar(im, label="dB (relative)")
plt.show()
print("median level, dB:", float(np.median(S_db)))
print("share of cells > median+10 dB:", float((S_db > np.median(S_db) + 10).mean()))
# %%

# %%
from pathlib import Path


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("repo root not found")


raw = repo_root() / "data" / "rfuav" / "raw" / "YUNZHUO H16"
print((raw / "pack2.xml").read_text(encoding="utf-8"))
# %%

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("repo root not found")


raw = repo_root() / "data" / "rfuav" / "raw" / "YUNZHUO H16"
FS, CF = 100e6, 2.44e9
T0, T1 = 0.0, 0.010  # seconds
NFFT = 512

iq = np.memmap(raw / "pack1_0-1s.iq", dtype=np.complex64, mode="r")
x = np.asarray(iq[int(T0 * FS) : int(T1 * FS)])
n = len(x) // NFFT
X = x[: n * NFFT].reshape(n, NFFT) * np.hanning(NFFT).astype(np.float32)
S = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(X, axis=1), axes=1)) ** 2 + 1e-20)

extent = [T0 * 1e3, T0 * 1e3 + n * NFFT / FS * 1e3, (CF - FS / 2) / 1e6, (CF + FS / 2) / 1e6]
fig, ax = plt.subplots(figsize=(12, 5))
im = ax.imshow(
    S.T, origin="lower", aspect="auto", extent=extent,
    vmin=np.percentile(S, 1), vmax=np.percentile(S, 99.9),
)
ax.set_xlabel("time, ms")
ax.set_ylabel("frequency, MHz")
fig.colorbar(im, label="dB (relative)")
plt.show()
# %%
# %%
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("repo root not found")


raw = repo_root() / "data" / "rfuav" / "raw" / "YUNZHUO H16"
FS, CF, NFFT, T = 100e6, 2.44e9, 512, 0.2  # T=1.0 for the whole file
iq = np.memmap(raw / "pack1_0-1s.iq", dtype=np.complex64, mode="r")

f = (np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS)) + CF) / 1e6
band = (f >= 2426) & (f <= 2444)
win = np.hanning(NFFT).astype(np.float32)

n_fr = int(T * FS) // NFFT
p = np.empty(n_fr, dtype=np.float32)
for s in range(0, n_fr, 4096):
    e = min(s + 4096, n_fr)
    x = np.asarray(iq[s * NFFT : e * NFFT]).reshape(-1, NFFT) * win
    P = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2
    p[s:e] = P[:, band].sum(axis=1)
db = 10 * np.log10(p + 1e-20)

noise = np.percentile(db, 5)
on = db > noise + 10
d = np.diff(on.astype(int))
starts, ends = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
if on[0]:
    starts = np.r_[0, starts]
if on[-1]:
    ends = np.r_[ends, on.size]
dt = NFFT / FS
merged = []
for s, e in zip(starts * dt, ends * dt):
    if merged and s - merged[-1][1] < 100e-6:
        merged[-1][1] = e
    else:
        merged.append([s, e])
merged = [(s, e) for s, e in merged if e - s >= 100e-6]

dur = np.array([e - s for s, e in merged]) * 1e3
st = np.array([s for s, _ in merged])
per = np.diff(st) * 1e3
print("noise floor dB:", round(float(noise), 1), "| threshold dB:", round(float(noise) + 10, 1))
print("bursts:", len(merged), "in", T, "s; duty cycle:", round(float(dur.sum() / 1e3 / T), 3))
print("duration ms  min/median/max:", dur.min().round(2), np.median(dur).round(2), dur.max().round(2))
print("period ms (start to start)  min/median/max:", per.min().round(2), np.median(per).round(2), per.max().round(2))
for s, e in merged[:8]:
    print(f"start {s * 1e3:8.2f} ms  duration {(e - s) * 1e3:5.2f} ms")
# %%

# %%
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("repo root not found")


raw = repo_root() / "data" / "rfuav" / "raw" / "YUNZHUO H16"
FS, CF, NFFT, T = 100e6, 2.44e9, 512, 1.0
iq = np.memmap(raw / "pack1_0-1s.iq", dtype=np.complex64, mode="r")
f = (np.fft.fftshift(np.fft.fftfreq(NFFT, 1 / FS)) + CF) / 1e6
band = (f >= 2426) & (f <= 2444)
win = np.hanning(NFFT).astype(np.float32)

n_fr = int(T * FS) // NFFT
p = np.empty(n_fr, dtype=np.float32)
for s in range(0, n_fr, 4096):
    e = min(s + 4096, n_fr)
    x = np.asarray(iq[s * NFFT : e * NFFT]).reshape(-1, NFFT) * win
    p[s:e] = (np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2)[:, band].sum(axis=1)
db = 10 * np.log10(p + 1e-20)
noise = np.percentile(db, 5)
on = db > noise + 10
d = np.diff(on.astype(int))
starts, ends = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
if on[0]:
    starts = np.r_[0, starts]
if on[-1]:
    ends = np.r_[ends, on.size]
dt = NFFT / FS
b = []
for s, e in zip(starts * dt, ends * dt):
    if b and s - b[-1][1] < 100e-6:
        b[-1][1] = e
    else:
        b.append([s, e])
b = np.array([(s, e) for s, e in b if e - s >= 100e-6])
dur_ms = (b[:, 1] - b[:, 0]) * 1e3
print("all bursts in band:", len(b), "| main (>=2.5 ms):", int((dur_ms >= 2.5).sum()))
print("duration histogram (ms bins 0.5):", np.histogram(dur_ms, bins=np.arange(0, 6.5, 0.5)))

main = b[dur_ms >= 2.5, 0]
per = np.diff(main) * 1e3
vals, cnt = np.unique(per.round(1), return_counts=True)
print("main-burst periods, ms (top 6 by count):")
for i in np.argsort(-cnt)[:6]:
    print(f"  {vals[i]:6.1f} ms  x{cnt[i]}")

for L in (5, 10, 20, 100):
    n = int(T * 1e3 // L)
    fr = np.floor(b[:, 0] * 1e3 / L).astype(int)
    c = np.bincount(fr[fr < n], minlength=n)
    print(f"frame {L:3d} ms: {n} frames, with a burst start: {(c > 0).sum()}, "
          f"bursts per frame mean {c.mean():.2f}, max {c.max()}")
# %%
# %%
from pathlib import Path

import numpy as np

FS = 100e6


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError("repo root not found")


def band_power_db(iq, cf, f_lo, f_hi, nfft=512, chunk=4096):
    """In-band power per time bin, dB. f_lo/f_hi in MHz. Returns (db, dt)."""
    f = (np.fft.fftshift(np.fft.fftfreq(nfft, 1 / FS)) + cf) / 1e6
    band = (f >= f_lo) & (f <= f_hi)
    win = np.hanning(nfft).astype(np.float32)
    n = iq.shape[0] // nfft
    p = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = np.asarray(iq[s * nfft : e * nfft]).reshape(-1, nfft) * win
        spec = np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2
        p[s:e] = spec[:, band].sum(axis=1)
    return 10 * np.log10(p + 1e-20), nfft / FS


def find_bursts(db, dt, margin_db=10.0, min_gap=100e-6, min_dur=100e-6):
    """Runs above (5th percentile + margin). Returns [[start, end], ...] in seconds."""
    on = db > np.percentile(db, 5) + margin_db
    d = np.diff(on.astype(int))
    starts, ends = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
    if on[0]:
        starts = np.r_[0, starts]
    if on[-1]:
        ends = np.r_[ends, on.size]
    out = []
    for s, e in zip(starts * dt, ends * dt):
        if out and s - out[-1][1] < min_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return np.array([x for x in out if x[1] - x[0] >= min_dur])


# --- H16, pack1, first second ---
path = repo_root() / "data" / "rfuav" / "raw" / "YUNZHUO H16" / "pack1_0-1s.iq"
iq = np.memmap(path, dtype=np.complex64, mode="r")
db, dt = band_power_db(iq, 2.44e9, 2426, 2444)
b = find_bursts(db, dt)
main = b[(b[:, 1] - b[:, 0]) >= 2.5e-3]

print("main bursts per 100 ms:", np.histogram(main[:, 0], bins=np.arange(0, 1.01, 0.1))[0])
print("burst level, dB (median of in-band power during bursts, by 100 ms):")
for k in range(10):
    seg = db[int(k * 0.1 / dt) : int((k + 1) * 0.1 / dt)]
    print(f"  {k * 100:4d} ms: 5th pct {np.percentile(seg, 5):6.1f}  95th pct {np.percentile(seg, 95):6.1f}")

for L in (5e-3, 10e-3, 20e-3):
    n = int(1.0 / L)
    has = np.zeros(n, bool)
    for s, e in b:
        has[int(s / L) : min(int(e / L) + 1, n)] = True
    print(f"frame {L * 1e3:4.0f} ms: frames overlapping a burst {has.sum()} / {n}")
# %%
# %%
for margin in (10.0, 6.0, 4.0):
    b = find_bursts(db, dt, margin_db=margin)
    main = b[(b[:, 1] - b[:, 0]) >= 2.5e-3]
    per100 = np.histogram(main[:, 0], bins=np.arange(0, 1.01, 0.1))[0]
    print(f"margin +{margin:4.1f} dB: main bursts {len(main):3d}, per 100 ms: {per100}")
# %%

# %%
from huggingface_hub import hf_hub_download

p = hf_hub_download(
    "kitofrank/RFUAV", "DJI MINI4 PRO.rar", repo_type="dataset", local_dir="data/rfuav"
)
print(p)
# %%
