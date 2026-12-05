"""Stage 3 yolo with tiles (P2-3): tiled dataset, tiled prediction joined back, frame-level map50.

The frames are black with the oracle box painted white, and the fake ultralytics "detects" the
white pixels of each image it gets, so cutting into tiles and joining the boxes back is checked
for real, without torch.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rftrace.config import load_config
from rftrace.contracts import frame_path, read_detections, read_raw_meta
from rftrace.detect import yolo
from rftrace.detect.oracle import oracle_detections
from rftrace.detect.yolo_data import tile_spans
from test_yolo_cli import N_FFT, N_FRAMES, WIDTH, _frames_meta, write_config, write_data

TILES = {"width": 128, "overlap": 32, "merge_y_iou": 0.7}


def paint_boxes(data_dir: Path) -> None:
    """Each frame white inside its oracle boxes, black elsewhere."""
    for meta_path in sorted((data_dir / "raw").glob("*.json")):
        raw = read_raw_meta(meta_path)
        for k in range(N_FRAMES):
            img = np.zeros((N_FFT, WIDTH), dtype=np.uint8)
            for d in oracle_detections(raw, _frames_meta()):
                if d.frame_idx == k:
                    img[round(d.y) : round(d.y + d.h), round(d.x) : round(d.x + d.w)] = 255
            Image.fromarray(img).save(frame_path(data_dir / "frames", raw.record_id, k))


def tiled_config(tmp_path: Path) -> Path:
    path = write_config(tmp_path)
    text = path.read_text(encoding="utf-8")
    tiles = "".join(f"      {k}: {v}\n" for k, v in TILES.items())
    path.write_text(text.replace("    iou: 0.7\n", "    iou: 0.7\n    tiles:\n" + tiles))
    return path


class _List(list):
    def cpu(self):
        return self

    def tolist(self):
        return list(self)


class BrightYOLO:
    """Boxes the white pixels of each image (a path or an array): one box per image, if any."""

    calls: list = []

    def __init__(self, weights: str):
        self.weights = weights

    def predict(self, images, **kw):
        BrightYOLO.calls.append(("predict", len(images), kw))
        out = []
        for img in images:
            a = np.asarray(Image.open(img)) if isinstance(img, str) else np.asarray(img)
            a = a[..., 0] if a.ndim == 3 else a
            rows, cols = np.nonzero(a)
            boxes = [[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]] if len(rows) else []
            out.append(
                types.SimpleNamespace(
                    boxes=types.SimpleNamespace(xyxy=_List(boxes), conf=_List([0.9] * len(boxes)))
                )
            )
        return out

    def val(self, **kw):
        BrightYOLO.calls.append(("val", kw))
        box = types.SimpleNamespace(map50=0.4, map=0.2, mp=0.5, mr=0.5, maps=[0.2])
        return types.SimpleNamespace(box=box)


@pytest.fixture
def bright(monkeypatch, tmp_path):
    module = types.ModuleType("ultralytics")
    module.YOLO = BrightYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    monkeypatch.setattr(yolo, "inference_device", lambda: "cpu")
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(tmp_path / "run"))
    BrightYOLO.calls = []
    data = tmp_path / "data"
    write_data(data)
    paint_boxes(data)
    return data


def test_tiles_config_needs_overlap_below_width(tmp_path):
    path = tiled_config(tmp_path)
    assert load_config(path).detect.yolo.tiles.width == 128
    path.write_text(path.read_text(encoding="utf-8").replace("overlap: 32", "overlap: 128"))
    with pytest.raises(Exception, match="overlap"):
        load_config(path)


def test_tiled_dataset_writes_every_tile_with_the_boxes_it_shows(tmp_path, bright):
    s = load_config(tiled_config(tmp_path)).detect.yolo
    inputs = yolo.load_inputs(bright)
    yolo.build_dataset(tmp_path / "ds", bright, inputs, ["rec-a"], s.tiles)
    spans = tile_spans(WIDTH, 128, 32)
    images = sorted(p.name for p in (tmp_path / "ds" / "images" / "train").iterdir())
    assert len(images) == N_FRAMES * len(spans)
    assert Image.open(tmp_path / "ds" / "images" / "train" / images[0]).size == (128, N_FFT)
    labels = tmp_path / "ds" / "labels" / "train"
    (truth,) = oracle_detections(read_raw_meta(bright / "raw" / "rec-a.json"), _frames_meta())
    for i, (x0, x1) in enumerate(spans):
        lines = (labels / f"rec-a__{truth.frame_idx:06d}__t{i}.txt").read_text("utf-8")
        shows = min(x1, truth.x + truth.w) > max(x0, truth.x)
        assert bool(lines.strip()) == shows, (i, x0, x1)


def test_tiled_predict_joins_a_box_cut_by_a_tile_edge(tmp_path, bright):
    cfg = load_config(tiled_config(tmp_path))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    yolo.predict(cfg, bright, weights)
    raw = read_raw_meta(bright / "raw" / "rec-a.json")
    (truth,) = oracle_detections(raw, _frames_meta())
    spans = tile_spans(WIDTH, 128, 32)
    cut = [i for i, (x0, x1) in enumerate(spans) if x0 < truth.x + truth.w and truth.x < x1]
    assert len(cut) >= 2  # the box really crosses a tile edge
    (d,) = read_detections(bright / "detections" / "rec-a.csv")
    assert d.frame_idx == truth.frame_idx
    assert (d.x, d.x + d.w) == pytest.approx((truth.x, truth.x + truth.w), abs=1.0)
    (_, n, kw) = BrightYOLO.calls[0]
    assert n == N_FRAMES * len(spans) and kw["conf"] == 0.25


def test_tiled_evaluate_scores_map50_on_whole_frames(tmp_path, bright):
    cfg = load_config(tiled_config(tmp_path))
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"w")
    yolo.predict(cfg, bright, weights)
    assert yolo.evaluate(cfg, bright, weights, "test") == {"map50": pytest.approx(1.0)}
    report = json.loads(
        (tmp_path / "run" / "diagnostics" / "detect_test.json").read_text(encoding="utf-8")
    )
    assert report["map50_source"] == "frames, rftrace"
    assert report["frame_ap50"] == pytest.approx(1.0)
    assert report["frame_ap50_join_above_conf"] == pytest.approx(1.0)  # one bright box: no change
    assert report["matched"] == report["matched_join_above_conf"] == 1
    assert report["val_tiles"]["map50"] == 0.4  # ultralytics on tiles, a diagnostic only
    assert report["kept_boxes"]["found"] == 1 and report["kept_boxes"]["false"] == 0
    ap_calls = [c for c in BrightYOLO.calls if c[0] == "predict" and c[2]["conf"] == yolo.AP_CONF]
    assert ap_calls
