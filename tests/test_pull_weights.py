import zipfile
from pathlib import Path

import pytest

import pull_weights
from pull_weights import Asset

# The table of the release weights-2026-12-05, as Marta wrote it.
WEIGHTS_MD = """\
# Frozen weights, weights-2026-12-05 (#84)

Pulled from Marta's kernel outputs.

| file | run_id | commit | bytes | sha256 |
|---|---|---|---|---|
| `yolo.pt` | 2026-12-02-mh-3-yolov8n-base | dbc089163fad | 6208362 | 3A7D472F |
| `frame_cnn.pt` | 2026-12-02-mh-5-frame-cnn-vote-yolo | 60b2296f3d3f | 44800139 | dd1f5ba7 |
| `demo-rfuav-yunzhuo-h16-s00047-pack2-01.zip` | demo, see below | — | 52903452 | eb2f51fb |

- `yolo.pt`: YOLOv8n trained on whole frames.

| other | table |
|---|---|
| a | b |
"""


def test_parse_weights_md_reads_the_first_table_only():
    assert pull_weights.parse_weights_md(WEIGHTS_MD) == [
        Asset("yolo.pt", "2026-12-02-mh-3-yolov8n-base", "3a7d472f"),
        Asset("frame_cnn.pt", "2026-12-02-mh-5-frame-cnn-vote-yolo", "dd1f5ba7"),
        Asset("demo-rfuav-yunzhuo-h16-s00047-pack2-01.zip", "demo, see below", "eb2f51fb"),
    ]


def test_parse_weights_md_without_a_table_fails():
    with pytest.raises(SystemExit, match="no file"):
        pull_weights.parse_weights_md("# nothing here\n")


def test_check_hash(tmp_path: Path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"weights")
    pull_weights.check_hash(path, pull_weights.sha256(path))
    with pytest.raises(SystemExit, match="w.pt: sha256"):
        pull_weights.check_hash(path, "0" * 64)


def test_destination(tmp_path: Path):
    pt = Asset("yolo.pt", "2026-12-02-mh-3-yolov8n-base", "x")
    assert pull_weights.destination(pt, tmp_path) == (
        tmp_path / "runs" / "2026-12-02-mh-3-yolov8n-base" / "weights" / "yolo.pt"
    )
    demo = Asset("demo-r1.zip", "demo, see below", "x")
    assert pull_weights.destination(demo, tmp_path) == tmp_path / "data" / "demo"
    with pytest.raises(SystemExit, match="no place"):
        pull_weights.destination(Asset("notes.txt", "r", "x"), tmp_path)


@pytest.mark.parametrize(
    ("names", "prefix"),
    [
        (["frames/r1/0000.png", "raw/r1.json", "tracks/"], ""),
        (["r1/", "r1/frames/r1/0000.png", "r1/results/r1.json"], "r1/"),
    ],
)
def test_check_members_accepts(names, prefix):
    assert pull_weights.check_members(names) == prefix


@pytest.mark.parametrize(
    ("names", "error"),
    [
        (["../frames/x.png"], "unsafe"),
        (["/frames/x.png"], "unsafe"),
        (["frames/..\\..\\x.png"], "unsafe"),
        (["frames/C:x.png"], "unsafe"),
        (["frames/x.png", "notes/x.txt"], "outside"),
        (["a/frames/x.png", "b/raw/x.json"], "outside"),
        ([], "empty"),
    ],
)
def test_check_members_refuses(names, error):
    with pytest.raises(SystemExit, match=error):
        pull_weights.check_members(names)


def test_unzip_demo_keeps_other_records(tmp_path: Path):
    zip_path = tmp_path / "demo-r1.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("r1/frames/r1/0000.png", b"png")
        zf.writestr("r1/raw/r1.json", b"{}")
    dest = tmp_path / "data" / "demo"
    (dest / "raw").mkdir(parents=True)
    (dest / "raw" / "r0.json").write_text("old")

    assert pull_weights.unzip_demo(zip_path, dest) == 2
    assert (dest / "frames" / "r1" / "0000.png").read_bytes() == b"png"
    assert (dest / "raw" / "r1.json").read_bytes() == b"{}"
    assert (dest / "raw" / "r0.json").read_text() == "old"
