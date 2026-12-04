"""Stage 4 features tracker (#17) on synthetic scenes built in code, scored with the real
`rftrace.evaluate.scores.track_counts` against hand-made true pieces."""

import numpy as np
import pytest

from rftrace.config import FeatureCost, TrackSettings
from rftrace.contracts import Box, Detection
from rftrace.evaluate.scores import track_counts
from rftrace.evaluate.truth import TruePiece
from rftrace.track import features, greedy

RID = "scene-0001"
FRAME_STEP = 0.008  # s between frame starts (docs/contracts.md)
COST = FeatureCost(w_freq=1, w_bw=1, w_dur=0.5, w_period=0.5, max_cost=1.5, history=8)
FEATURES = TrackSettings(method="features", max_df=15e6, max_gap=3, features=COST)
GREEDY = TrackSettings(method="greedy", max_df=15e6, max_gap=3)


def det(t: float, f_centre: float, bw: float, dur: float, rid: str = RID) -> Detection:
    """A box at `t` s; its frame is the one it starts in; x/y place it so that boxes of one
    frame never overlap in pixels (the truth matching is by IoU)."""
    return Detection(
        record_id=rid, frame_idx=int(t / FRAME_STEP), t_start=t, t_end=t + dur,
        f_low=f_centre - bw / 2, f_high=f_centre + bw / 2, x=t * 1e5, y=f_centre / 1e6, w=1.0,
        h=1.0, confidence=1.0,
    )  # fmt: skip


def hopper(n: int, seed: int = 0, period: float = 0.002, start: float = 0.0) -> list[Detection]:
    """A narrow control link: 1 MHz, 0.4 ms bursts every `period`, hopping over 60 MHz."""
    rng = np.random.default_rng(seed)
    return [
        det(start + i * period, float(rng.uniform(2.41e9, 2.47e9)), 1e6, 4e-4) for i in range(n)
    ]


def video(n: int, f_centre: float = 2.44e9) -> list[Detection]:
    """A wideband video link: 20 MHz, one 8 ms burst per frame on a fixed channel."""
    return [det(i * FRAME_STEP + 1e-4, f_centre, 20e6, 8e-3) for i in range(n)]


def truth(links: list[list[Detection]]) -> list[TruePiece]:
    """Each link is its own drone (gt_track_id), with the detections as its true pieces."""
    return [
        TruePiece(
            det=d,
            box=Box(
                t_start=d.t_start,
                t_end=d.t_end,
                f_low=d.f_low,
                f_high=d.f_high,
                model=f"M{k}",
                source_record=f"src-{k}",
                gt_track_id=k,
            ),  # fmt: skip
        )
        for k, link in enumerate(links)
        for d in link
    ]


def test_a_hopping_link_stays_one_track_next_to_another_drone():
    links = [hopper(60), video(15)]
    dets = [d for link in links for d in link]
    tracks = features.track(dets, FEATURES)
    assert len(tracks) == 2
    assert sorted(len(t.detections) for t in tracks) == [15, 60]
    ours = track_counts(tracks, truth(links))
    theirs = track_counts(greedy.track(dets, GREEDY), truth(links))
    assert ours.idf1 == pytest.approx(1.0) and ours.id_switches == 0
    assert theirs.idf1 < 0.8 and theirs.id_switches > 10  # greedy splits the hopper


def test_the_answer_does_not_depend_on_the_input_order():
    dets = hopper(40) + video(10)
    shuffled = list(dets)
    np.random.default_rng(1).shuffle(shuffled)
    assert features.track(shuffled, FEATURES) == features.track(dets, FEATURES)


def test_bursts_of_one_frame_join_the_track_an_earlier_burst_started():
    dets = hopper(4, period=0.001)  # all four in frame 0, at four frequencies
    (t,) = features.track(dets, FEATURES)
    assert [d.frame_idx for d in t.detections] == [0, 0, 0, 0]


def test_a_track_closes_after_max_gap_missed_frames():
    dets = [det(0.0, 2.44e9, 1e6, 4e-4), det(5 * FRAME_STEP, 2.44e9, 1e6, 4e-4)]  # 4 frames missed
    assert len(features.track(dets, FEATURES)) == 2
    near = [dets[0], det(4 * FRAME_STEP, 2.44e9, 1e6, 4e-4)]  # 3 missed: still open
    assert len(features.track(near, FEATURES)) == 1


def test_the_period_counts_only_once_a_track_has_three_detections():
    recent = hopper(2, period=0.002)
    late = det(recent[-1].t_start + 0.02, 2.44e9, 1e6, 4e-4)  # 10 x the period
    no_period = FEATURES.features.model_copy(update={"w_freq": 0, "w_bw": 0, "w_dur": 0})
    cfg = FEATURES.model_copy(update={"features": no_period})
    assert features.cost(late, recent, cfg.max_df, cfg) == 0.0
    three = hopper(3, period=0.002)
    late3 = det(three[-1].t_start + 0.02, 2.44e9, 1e6, 4e-4)
    assert features.cost(late3, three, cfg.max_df, cfg) == pytest.approx(0.5 * np.log(10))


def test_a_jump_costs_at_most_w_freq():
    recent = [det(0.0, 2.41e9, 1e6, 4e-4)]
    far = det(0.002, 2.47e9, 1e6, 4e-4)  # 60 MHz away, 4 x max_df
    assert features.cost(far, recent, FEATURES.max_df, FEATURES) == pytest.approx(1.0)


def test_empty_input_one_record_and_the_method_are_checked():
    assert features.track([], FEATURES) == []
    with pytest.raises(ValueError, match="more than one record"):
        features.track([det(0.0, 2.4e9, 1e6, 1e-3), det(0.0, 2.4e9, 1e6, 1e-3, rid="x")], FEATURES)
    with pytest.raises(ValueError, match="needs method features"):
        features.track(hopper(2), GREEDY)


# --- gap filter and the stage 4 CLI ------------------------------------------------------------


def test_the_gap_filter_drops_tracks_with_many_missing_frames():
    from rftrace.track.common import filter_gaps, gap_share, to_track

    full = to_track(0, [det(i * FRAME_STEP, 2.44e9, 1e6, 4e-4) for i in range(4)])
    holey = to_track(1, [det(i * FRAME_STEP, 2.40e9, 1e6, 4e-4) for i in (0, 3)])  # 2 of 4 missing
    assert (gap_share(full), gap_share(holey)) == (0.0, 0.5)
    assert filter_gaps([full, holey], None) == [full, holey]
    assert filter_gaps([full, holey], 0.5) == [full, holey]
    assert [t.track_id for t in filter_gaps([full, holey], 0.4)] == [0]


def test_cli_runs_the_configured_method_and_the_gap_filter(tmp_path, capsys):
    import yaml

    from rftrace.contracts import read_tracks, write_detections
    from rftrace.track.__main__ import main

    data = tmp_path / "data"
    (data / "detections").mkdir(parents=True)
    links = [hopper(30), video(8)]
    write_detections(data / "detections" / f"{RID}.csv", [d for link in links for d in link])
    block = {"method": "features", "max_df": 15e6, "max_gap": 3, "features": COST.model_dump()}
    cfg = {
        "run_id": "2026-12-04-as-4-features-test", "stage": 4,
        "inputs": ["rftrace-detections@v1"], "seed": 0, "track": block,
    }  # fmt: skip
    path = tmp_path / "trk.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["--config", str(path), "--data-dir", str(data)]) == 0
    assert len(read_tracks(data / "tracks" / f"{RID}.json")) == 2

    cfg["track"]["method"] = "greedy"  # other settings: the record is redone with greedy
    del cfg["track"]["features"]
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    capsys.readouterr()
    assert main(["--config", str(path), "--data-dir", str(data)]) == 0
    assert "1 written, 0 skipped" in capsys.readouterr().out
    assert len(read_tracks(data / "tracks" / f"{RID}.json")) > 2
