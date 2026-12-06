import base64
import importlib.util
import io
from pathlib import Path

import numpy as np
from PIL import Image

from rftrace.contracts import (
    frame_path,
    raw_iq_path,
    read_frames_meta,
    read_raw_iq,
    read_raw_meta,
    read_results,
    read_tracks,
)

_spec = importlib.util.spec_from_file_location(
    "ui_demo", Path(__file__).resolve().parents[1] / "scripts" / "ui_demo.py"
)
ui_demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui_demo)

FIX = Path(__file__).parent / "fixtures"
RID = "fixture-h16"


def load():
    raw = read_raw_meta(FIX / "raw" / f"{RID}.json")
    fm = read_frames_meta(FIX / "frames" / RID / "meta.json")
    frames = [
        np.asarray(Image.open(frame_path(FIX / "frames", RID, i))) for i in range(fm.n_frames)
    ]
    iq = read_raw_iq(raw_iq_path(FIX, RID))
    tracks = read_tracks(FIX / "tracks" / f"{RID}.json")
    return raw, fm, frames, iq, tracks


def test_demo_of_the_fixture_has_every_part():
    raw, fm, frames, iq, tracks = load()
    demo = ui_demo.build_demo(raw, fm, frames, iq, tracks, {}, width=40, height=30)

    atlas = Image.open(io.BytesIO(base64.b64decode(demo["atlas"]["png"])))
    cols = demo["atlas"]["cols"]
    assert atlas.size == (cols * 40, -(-fm.n_frames // cols) * 30)
    assert len(demo["env"]) == ui_demo.ENV_BINS and max(demo["env"]) == 1.0
    assert [len(c) for c in demo["iq"]] == [ui_demo.IQ_SAMPLES] * 2
    assert len(demo["dets"]) == sum(len(t.detections) for t in tracks)
    for _, x, y, w, h, *_ in demo["dets"]:
        assert 0 <= x and x + w <= 40 + 1e-6 and 0 <= y and y + h <= 30 + 1e-6
    n = [t["n_frames"] for t in demo["tracks"]]
    assert n == sorted(n, reverse=True)
    assert demo["meta"]["label"] == "YUNZHUO H16" and demo["pins"]


def test_verdicts_ride_on_the_track_rows_only_with_results():
    raw, fm, frames, iq, tracks = load()
    results = read_results(FIX / "results" / f"{RID}.json")
    demo = ui_demo.build_demo(raw, fm, frames, iq, tracks, {}, results=results, width=40, height=30)
    by_id = {r.track_id: r for r in results}
    for row in demo["tracks"]:
        r = by_id[row["track_id"]]
        assert row["type_pred"] == r.type_pred and row["type_conf"] == round(r.type_conf, 3)
        assert [v[0] for v in row["votes"]] == [b.frame_idx for b in r.votes]
        assert [v[1] for v in row["votes"]] == [b.type_pred for b in r.votes]

    bare = ui_demo.build_demo(raw, fm, frames, iq, tracks, {}, width=40, height=30)
    assert not any({"type_pred", "votes"} & row.keys() for row in bare["tracks"])


def test_results_note_names_what_does_not_line_up():
    _, _, _, _, tracks = load()
    results = read_results(FIX / "results" / f"{RID}.json")
    assert ui_demo.results_note(tracks, results) is None
    r = results[0]
    stray = r.model_copy(update={"track_id": 99})
    short = r.model_copy(update={"votes": r.votes + r.votes})
    note = ui_demo.results_note(tracks, [short, stray])
    assert "unknown tracks [99]" in note and f"tracks [{r.track_id}]" in note
    assert "no verdict" in ui_demo.results_note(tracks, [])


def test_boxes_from_tells_yolo_from_threshold_boxes():
    _, _, _, _, tracks = load()
    assert ui_demo.boxes_from(tracks) == "threshold"  # the fixture holds oracle boxes
    d = tracks[0].detections[0].model_copy(update={"confidence": 0.62})
    yolo = [tracks[0].model_copy(update={"detections": [d]})]
    assert ui_demo.boxes_from(yolo) == "yolo"


def test_pool_max_keeps_a_one_pixel_burst():
    img = np.zeros((512, 1953), dtype=np.uint8)
    img[100, 977] = 200
    small = ui_demo.pool_max(img, 180, 240)
    assert small.shape == (180, 240) and small.max() == 200


def entries():
    def entry(frame, vote):
        return {
            "metrics": {
                "acc_frame": 0.7,
                "acc_vote": 0.8,
                "acc_frame_by_snr": {31: frame},
                "acc_vote_by_snr": {31: vote},
            }
        }

    return {ui_demo.RUNS["oracle"]: entry(0.69, 0.83), ui_demo.RUNS["yolo"]: entry(0.68, 0.88)}


def subset(*sessions):
    return {
        "models": [
            {
                "sessions": [
                    {"session_id": sid, "meta": {"snr_db": snr}, "slices": [{"split": "test"}]}
                    for sid, snr in sessions
                ]
            }
        ]
    }


def test_pack_numbers_only_when_the_snr_names_this_session():
    raw = read_raw_meta(FIX / "raw" / f"{RID}.json").model_copy(
        update={"snr_db": 31.0, "session_id": "s-a"}
    )
    own = ui_demo.pack_numbers(entries(), subset(("s-a", 31), ("s-b", 29)), raw)
    assert own["pack"]["oracle"]["acc_vote"] == 0.83 and own["pack"]["yolo"]["acc_frame"] == 0.68
    shared = ui_demo.pack_numbers(entries(), subset(("s-a", 31), ("s-b", 31)), raw)
    assert "pack" not in shared and shared["oracle"]["acc_vote"] == 0.8
