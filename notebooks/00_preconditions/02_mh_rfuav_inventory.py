"""P0-1b (#26): inventory of the RFUAV archives.

For every model archive on Hugging Face: how many packs (= sessions), how many 1 s slices and
how many seconds each pack has, the unpacked size, and the metadata from each pack's xml
(serial number, reference SNR, centre frequency). From this come D2, D6 and the median
recording length for D1, and the candidates for the subset.

Pack = session (see `docs/contracts.md`, "Recording and session"): the unit of the
train/val/test split. Each pack has its own xml and a set of 1 s slices.

Facts about the dataset seen so far (check them again after a full run):
- One `.rar` per model in the repo root, plus `ValidationSet_5Drones/` (large) and
  `ImageSet-AllDrones-MatlabPipeline/` (only `.jpg`, no label files, so no boxes there: D3).
- `SerialNumber` runs across the whole dataset in pack order (00001, 00003..00006, ...). It is a
  pack counter, not a drone id, so xml metadata cannot say how many physical units exist (D2).
- File names are not always consistent: in `DJI MINI3\\VTSBW=10` the xml is `pack1.xml` but the
  slices are `pack2_*.iq`; the pack is therefore found by FOLDER, not by name. Some packs skip
  a slice (`7-8s` is followed by `9-10s`), so use the slice index from the name, not its position.

Not done here (manual): D3 (Roboflow detection subset), D5 (DroneDetect model list, IEEE
DataPort), the subset itself (`configs/data_rfuav_subset.yaml`), Kaggle size limits (D6).

Downloading is off by default (about 109 GB in total): it runs only with RFTRACE_RUN_REAL=1,
which the Kaggle runner sets (`scripts/kaggle_notebook.py`).
Results: `data/rfuav/inventory/` (git-ignored): `tree.json`, one `<archive>.txt` listing and the
extracted xml per archive, `sessions.csv` and `models.csv`.
"""

# %%
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "kitofrank/RFUAV"
# Official 7-Zip (`7zz`) first: p7zip's `7z` on Linux (Kaggle) has no RAR codec.
SEVENZ = shutil.which("7zz") or shutil.which("7z") or shutil.which("7za")
if SEVENZ is None and Path(r"C:\Program Files\7-Zip\7z.exe").exists():
    SEVENZ = r"C:\Program Files\7-Zip\7z.exe"
if SEVENZ is None:
    raise RuntimeError("7-Zip not found: install it (7zz / 7z) or put it on PATH")

# Download every archive in `todo` (about 109 GB for all 37) only on a full run.
DOWNLOAD = os.environ.get("RFTRACE_RUN_REAL") == "1"
INCLUDE_VALIDATION = False  # True: also ValidationSet_5Drones/ (about 162 GB)
WANT: list[str] | None = None  # e.g. ["DJI MINI3"]; None = all
KEEP = {"DJI MINI4 PRO", "YUNZHUO H16"}  # used by notebook 01: do not delete after listing
REFRESH_TREE = False  # True: ask Hugging Face again instead of using tree.json


def repo_root() -> Path:
    here = Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise RuntimeError(f"repo root not found from {here}")


ROOT = repo_root()
DATA = ROOT / "data" / "rfuav"
OUT = DATA / "inventory"
XML_DIR = OUT / "xml"
for _d in (DATA, OUT, XML_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. What is on Hugging Face

# %%
TREE_CACHE = OUT / "tree.json"
if TREE_CACHE.exists() and not REFRESH_TREE:
    tree = [tuple(x) for x in json.loads(TREE_CACHE.read_text(encoding="utf-8"))]
else:
    tree = [
        (f.path, f.size)
        for f in HfApi().list_repo_tree(REPO_ID, repo_type="dataset", recursive=True)
        if hasattr(f, "size")
    ]
    TREE_CACHE.write_text(json.dumps(tree), encoding="utf-8")

by_top: dict[str, list[float]] = defaultdict(lambda: [0, 0])
for path, size in tree:
    key = path.split("/")[0] if "/" in path else "(files in the repo root)"
    by_top[key][0] += 1
    by_top[key][1] += size or 0
print(len(tree), "files in the repo")
for top, (n, total) in sorted(by_top.items()):
    print(f"{top:45s} {int(n):6d} files {total / 1e9:8.2f} GB")

# %%
# ImageSet: only pictures? (answers whether it carries boxes: D3)
images = [p for p, _ in tree if p.startswith("ImageSet-AllDrones-MatlabPipeline/")]
print("ImageSet file types:", dict(Counter(PurePosixPath(p).suffix.lower() for p in images)))
per_model: Counter = Counter()
for p in images:
    parts = PurePosixPath(p).parts
    if len(parts) >= 4:
        per_model[(parts[2], parts[1])] += 1
for (model, split), n in sorted(per_model.items()):
    print(f"  {model:30s} {split:6s} {n}")

# %% [markdown]
# ## 2. Download, list, unpack the xml, delete
# For each archive: unpack only `*.xml`, save the listing, delete the archive. The listing is
# written LAST: if it exists, the archive was processed completely. Safe to interrupt and rerun.

# %%
archives = sorted((p, s) for p, s in tree if p.endswith(".rar") and (INCLUDE_VALIDATION or "/" not in p))


def stem_of(path: str) -> str:
    return path[:-4].replace("/", "__")


def run7z(*args: str) -> str:
    # 7-Zip exit codes: 0 ok, 1 warning (e.g. no file matched), 2 and above fatal.
    res = subprocess.run(
        [SEVENZ, *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if res.returncode not in (0, 1):
        raise RuntimeError(f"7z {' '.join(args)} failed ({res.returncode}): {res.stderr[:500]}")
    return res.stdout


def process(path: str) -> None:
    stem = stem_of(path)
    local = Path(hf_hub_download(REPO_ID, path, repo_type="dataset", local_dir=DATA))
    run7z("x", str(local), f"-o{XML_DIR}", "*.xml", "-r", "-y")
    listing = run7z("l", str(local))
    (OUT / f"{stem}.txt").write_text(listing, encoding="utf-8")
    if stem not in KEEP:
        local.unlink()


todo = [
    (p, s)
    for p, s in archives
    if not (OUT / f"{stem_of(p)}.txt").exists() and (WANT is None or stem_of(p) in WANT)
]
print(
    f"{len(archives)} archives in scope, {len(todo)} not listed yet, "
    f"{sum(s for _, s in todo) / 1e9:.1f} GB to download"
)
if DOWNLOAD:
    for p, _ in todo:
        process(p)
        print("done:", stem_of(p))
else:
    print("Not a full run: nothing downloaded. Set RFTRACE_RUN_REAL=1 to fetch the archives above.")

# %% [markdown]
# ## 3. Packs, slices, metadata

# %%
LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \.{4}A\s+(\d+)\s+(?:\d+\s+)?(.+)$", re.M)
SLICE = re.compile(r"^(pack\d+)_(\d+)-(\d+)s\.iq$")


def read_xml(path: Path) -> dict:
    root = ET.parse(path).getroot()

    def get(tag: str) -> str:
        return (root.findtext(tag) or "").strip()

    return {
        "drone": get("Drone"),
        "serial": get("SerialNumber"),
        "snr_db": get("ReferenceSNRLevel"),
        "fc_mhz": float(get("CenterFrequency") or 0) / 1e6,
        "samples": get("SampleCount"),
    }


def sessions_of(listing: Path) -> tuple[list[dict], Counter]:
    """One row per pack (= session) found in one archive listing."""
    text = listing.read_text(encoding="utf-8", errors="replace")
    iq_by_folder: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    xml_by_folder: dict[str, list[str]] = defaultdict(list)
    other: Counter = Counter()
    for m in LINE.finditer(text):
        size, name = int(m.group(1)), m.group(2).replace("\\", "/")
        p = PurePosixPath(name)
        if p.suffix == ".xml":
            xml_by_folder[str(p.parent)].append(p.stem)
        elif sl := SLICE.match(p.name):
            iq_by_folder[str(p.parent)][sl[1]].append((int(sl[2]), int(sl[3]), size))
        else:
            other[p.suffix or p.name] += 1

    rows = []
    for folder in sorted(set(xml_by_folder) | set(iq_by_folder)):
        xs = sorted(xml_by_folder.get(folder, []))
        gs = sorted(iq_by_folder.get(folder, {}))
        if xs == gs:
            pairs = [(x, x, False) for x in xs]
        elif len(xs) == 1 and len(gs) == 1:
            pairs = [(xs[0], gs[0], True)]  # xml and slices are named differently
        else:
            pairs = [(x, None, True) for x in xs] + [(None, g, True) for g in gs if g not in xs]
        for x, g, mismatch in pairs:
            slices = sorted(iq_by_folder[folder].get(g, [])) if g else []
            starts = [a for a, _, _ in slices]
            meta = {}
            xml_file = XML_DIR / Path(*folder.split("/")) / f"{x}.xml" if x else None
            if xml_file and xml_file.exists():
                meta = read_xml(xml_file)
            rows.append(
                {
                    "archive": listing.stem,
                    "folder": folder,
                    "xml": x or "",
                    "slice_prefix": g or "",
                    "name_mismatch": mismatch,
                    "drone": meta.get("drone", ""),
                    "serial": meta.get("serial", ""),
                    "snr_db": meta.get("snr_db", ""),
                    "fc_mhz": meta.get("fc_mhz", ""),
                    "slices": len(slices),
                    "seconds": sum(b - a for a, b, _ in slices),
                    "first_s": min(starts) if starts else "",
                    "last_s": max(b for _, b, _ in slices) if slices else "",
                    "missing_slices": [s for s in range(min(starts), max(starts)) if s not in starts]
                    if starts
                    else [],
                    "not_1s_slices": sum(1 for a, b, _ in slices if b - a != 1),
                    "unpacked_gb": round(sum(sz for _, _, sz in slices) / 1e9, 2),
                }
            )
    return rows, other


sessions: list[dict] = []
for listing in sorted(OUT.glob("*.txt")):
    rows, other = sessions_of(listing)
    sessions.extend(rows)
    if other:
        print(f"{listing.stem}: other file types {dict(other)}")

print(f"\n{len(sessions)} sessions in {len({r['archive'] for r in sessions})} archives\n")
print(f"{'archive':22s} {'folder':26s} {'serial':>6s} {'snr':>4s} {'fc MHz':>7s} {'slices':>6s} {'s':>4s}  notes")
for r in sessions:
    notes = []
    if r["name_mismatch"]:
        notes.append("xml/slice names differ")
    if r["missing_slices"]:
        notes.append(f"missing slices {r['missing_slices']}")
    if r["not_1s_slices"]:
        notes.append(f"{r['not_1s_slices']} slices not 1 s")
    print(
        f"{r['archive']:22s} {r['folder'][-26:]:26s} {r['serial']:>6s} {str(r['snr_db']):>4s} "
        f"{r['fc_mhz']:>7} {r['slices']:>6} {r['seconds']:>4}  {'; '.join(notes)}"
    )

# %% [markdown]
# ## 4. Per model, and the numbers for the issue comments

# %%
models: dict[str, dict] = {}
for r in sessions:
    m = models.setdefault(
        r["archive"], {"archive": r["archive"], "sessions": 0, "seconds": [], "unpacked_gb": 0.0}
    )
    m["sessions"] += 1
    m["seconds"].append(r["seconds"])
    m["unpacked_gb"] += r["unpacked_gb"]
    m.setdefault("fc_mhz", set()).add(r["fc_mhz"])
    m.setdefault("snr_db", []).append(r["snr_db"])

print(f"{'model':22s} {'sessions':>8s} {'seconds per session':>22s} {'GB':>7s}  fc MHz / SNR")
for m in sorted(models.values(), key=lambda x: -x["sessions"]):
    print(
        f"{m['archive']:22s} {m['sessions']:>8d} {str(m['seconds']):>22s} {m['unpacked_gb']:>7.1f}  "
        f"{sorted(m['fc_mhz'])} / {m['snr_db']}"
    )

secs = [r["seconds"] for r in sessions if r["seconds"]]
print(f"\nmedian session length: {statistics.median(secs)} s  (min {min(secs)}, max {max(secs)})")
print(f"  = {statistics.median(secs) * 100:.0f} frames of 10 ms per median session (D1 needs >= 10 with signal)")
print(f"unpacked size of the archives listed: {sum(m['unpacked_gb'] for m in models.values()):.1f} GB")
print("models with >= 3 sessions:", [m["archive"] for m in models.values() if m["sessions"] >= 3])
print("models with 2 sessions:   ", [m["archive"] for m in models.values() if m["sessions"] == 2])
print("models with 1 session:    ", [m["archive"] for m in models.values() if m["sessions"] == 1])

# %%
with (OUT / "sessions.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(sessions[0]))
    w.writeheader()
    w.writerows(sessions)
with (OUT / "models.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["archive", "sessions", "seconds_per_session", "unpacked_gb", "fc_mhz", "snr_db"])
    for m in models.values():
        w.writerow(
            [m["archive"], m["sessions"], m["seconds"], round(m["unpacked_gb"], 1), sorted(m["fc_mhz"]), m["snr_db"]]
        )
print("saved:", OUT / "sessions.csv", "and", OUT / "models.csv")

# %%
from datetime import datetime

TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \.{4}A\s+\d+\s+(?:\d+\s+)?(.+)$", re.M)
for txt in sorted(OUT.glob("*.txt")):
    packs = defaultdict(list)
    for m in TS.finditer(txt.read_text(encoding="utf-8", errors="replace")):
        name = m.group(2).replace("\\", "/")
        if name.endswith(".iq"):
            p = PurePosixPath(name)
            packs[(str(p.parent), p.name.split("_")[0])].append(datetime.fromisoformat(m.group(1)))
    if len(packs) > 1:
        firsts = sorted(min(v) for v in packs.values())
        gaps = [round((b - a).total_seconds() / 60, 1) for a, b in zip(firsts, firsts[1:])]
        print(f"{txt.stem:22s} packs={len(packs)}  minutes between packs: {gaps}")
