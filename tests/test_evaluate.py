"""P2-4 evaluation: truth by box matching (D10), stage 3-5 scores, per SNR, and the CLI."""

import json
from pathlib import Path

import pytest

from rftrace.classify.metrics import ScoredTrack
from rftrace.contracts import (
    Box,
    Detection,
    FramesMeta,
    Labels,
    RawMeta,
    Track,
    TrackResult,
    Vote,
)
from rftrace.detect.oracle import oracle_detections
from rftrace.evaluate.__main__ import main
from rftrace.evaluate.scores import (
    DetCounts,
    RecordTruth,
    detection_counts,
    evaluate_results,
    evaluate_tracks,
    length_histogram,
    scored_tracks,
    track_counts,
)
from rftrace.evaluate.truth import match, track_truth, true_pieces

FS = 20e6
FC = 2.4e9
FIXTURES = Path(__file__).parent / "fixtures"


def _box(t0, t1, f0, f1, model="A", gt=0, src="r") -> Box:
    return Box(
        t_start=t0, t_end=t1, f_low=f0, f_high=f1, model=model, source_record=src, gt_track_id=gt
    )


def _raw(boxes, snr=10.0, record_id="r") -> RawMeta:
    return RawMeta(
        record_id=record_id,
        source="rfuav",
        receiver="usrp",
        sample_rate=FS,
        center_freq=FC,
        duration=0.05,
        snr_db=snr,
        session_id="s",
        split="test",
        labels=Labels(model=None, boxes=boxes),
    )


def _frames() -> FramesMeta:
    return FramesMeta(
        n_fft=512,
        hop_length=512,
        window="hann",
        scale="dB",
        vmin=-100.0,
        vmax=-40.0,
        freq_min=FC - FS / 2,
        freq_max=FC + FS / 2,
        frame_duration=0.010,
        frame_overlap=0.002,
        n_frames=6,
    )


# Two transmitters: A low in frequency, B high; each has a burst in frame 0 and one in frame 2
# (outside the 2 ms overlaps, so every box is one true piece).
BOXES = [
    _box(0.001, 0.003, FC - 6e6, FC - 4e6, "A", 0),
    _box(0.019, 0.021, FC - 6e6, FC - 4e6, "A", 0),
    _box(0.002, 0.004, FC + 4e6, FC + 6e6, "B", 1),
    _box(0.020, 0.022, FC + 4e6, FC + 6e6, "B", 1),
]


def _pieces():
    return true_pieces(_raw(BOXES), _frames())


def _track(tid, dets) -> Track:
    dets = sorted(dets, key=lambda d: d.t_start)
    frames = sorted({d.frame_idx for d in dets})
    return Track(
        track_id=tid,
        record_id="r",
        t_start=dets[0].t_start,
        t_end=max(d.t_end for d in dets),
        n_frames=len(frames),
        gaps=frames[-1] - frames[0] + 1 - len(frames),
        detections=dets,
    )


def _result(tid, n, pred="A") -> TrackResult:
    votes = [Vote(det_idx=i, frame_idx=0, type_pred=pred, type_conf=0.9) for i in range(n)]
    return TrackResult(track_id=tid, type_pred=pred, type_conf=0.9, votes=votes)


def _moved(d: Detection, dx: float, conf: float = 1.0) -> Detection:
    return d.model_copy(update={"x": d.x + dx, "confidence": conf})


# --- truth -------------------------------------------------------------------------------------


def test_true_pieces_are_the_oracle_cut_with_the_box_kept():
    pieces = _pieces()
    assert len(pieces) == len(BOXES)
    in_overlap = true_pieces(_raw([_box(0.0085, 0.0095, FC, FC + 1e6)]), _frames())
    assert [p.det.frame_idx for p in in_overlap] == [0, 1]  # one box, two frames
    assert [p.det for p in pieces] == oracle_detections(_raw(BOXES), _frames())
    assert {p.box.model for p in pieces} == {"A", "B"}
    assert {p.transmitter for p in pieces} == {("r", 0), ("r", 1)}


def test_match_needs_half_overlap_and_takes_each_piece_once():
    pieces = _pieces()
    a0 = pieces[0].det
    width = a0.w
    near, far = _moved(a0, 0.1 * width, 0.9), _moved(a0, 0.9 * width, 0.8)
    duplicate = _moved(a0, 0.0, 0.5)
    matched = match([far, duplicate, near], pieces)
    assert matched[0] is None  # too little overlap
    assert matched[2] is pieces[0]  # the most confident one wins the piece
    assert matched[1] is None  # the piece is taken


def test_track_truth_is_the_majority_model():
    pieces = _pieces()
    a = [p for p in pieces if p.box.model == "A"]
    b = [p for p in pieces if p.box.model == "B"]
    assert track_truth([a[0], a[1], b[0], None]) == "A"
    assert track_truth([a[0], b[0]]) == "A"  # tie: the name that sorts first
    assert track_truth([None, None]) is None


# --- stage 3 -----------------------------------------------------------------------------------


def test_detection_counts_found_missed_false():
    pieces = _pieces()
    dets = [pieces[0].det, pieces[1].det, _moved(pieces[2].det, 300)]
    assert detection_counts(dets, pieces) == DetCounts(found=2, missed=2, false=1)
    assert DetCounts(2, 2, 1).report()["precision"] == pytest.approx(2 / 3)


# --- stage 4 -----------------------------------------------------------------------------------


def _by_tx(pieces, gt):
    return [p.det for p in pieces if p.box.gt_track_id == gt]


def test_perfect_tracks_score_one():
    pieces = _pieces()
    c = track_counts([_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1))], pieces)
    assert (c.idf1, c.mota, c.id_switches) == (1.0, 1.0, 0)
    assert c.tracks_per_transmitter == [1, 1]


def test_a_split_transmitter_costs_idf1_and_one_switch():
    pieces = _pieces()
    a = _by_tx(pieces, 0)
    tracks = [_track(0, a[:1]), _track(2, a[1:]), _track(1, _by_tx(pieces, 1))]
    c = track_counts(tracks, pieces)
    assert c.id_switches == 1
    assert c.idf1 == pytest.approx(2 * 3 / (4 + 4))  # one A piece lost its identity
    assert c.mota == pytest.approx(1 - 1 / 4)
    assert sorted(c.tracks_per_transmitter) == [1, 2]


def test_false_and_missed_detections_in_tracks():
    pieces = _pieces()
    ghost = _moved(pieces[0].det, 300)
    c = track_counts([_track(0, [*_by_tx(pieces, 0), ghost])], pieces)
    assert (c.fp, c.fn, c.n_pred, c.n_true) == (1, 2, 3, 4)
    assert c.idf1 == pytest.approx(2 * 2 / (4 + 3))


def test_length_histogram_bins():
    h = length_histogram([1, 3, 4, 120, 5000])
    assert h["1-1"] == 1 and h["2-4"] == 2 and h["100-199"] == 1 and h["1000+"] == 1


def test_evaluate_tracks_sums_records_and_splits_by_snr():
    pieces = _pieces()
    good = [_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1))]
    a = _by_tx(pieces, 0)
    split = [_track(0, a[:1]), _track(2, a[1:]), _track(1, _by_tx(pieces, 1))]
    records = {"hi": RecordTruth("hi", 20.0, pieces), "lo": RecordTruth("lo", 0.0, pieces)}
    metrics, report = evaluate_tracks({"hi": good, "lo": split}, records)
    assert metrics["idf1_by_snr"] == {0: pytest.approx(0.75), 20: 1.0}
    assert metrics["idf1"] == pytest.approx(2 * 7 / 16)
    assert report["by_snr"]["0"]["id_switches"] == 1


# --- stage 5 -----------------------------------------------------------------------------------


def test_scored_tracks_take_the_matched_model_and_count_false_tracks():
    pieces = _pieces()
    ghost = _track(7, [_moved(pieces[0].det, 300)])
    tracks = [_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1)), ghost]
    results = [_result(0, 2, "A"), _result(1, 2, "A"), _result(7, 1, "B")]
    scored, false_tracks = scored_tracks("r", tracks, results, pieces, 10.0)
    assert false_tracks == 1
    assert [(s.result.track_id, s.truth) for s in scored] == [(0, "A"), (1, "B")]
    assert all(isinstance(s, ScoredTrack) and s.snr_db == 10.0 for s in scored)


def test_scored_tracks_need_a_result_per_track():
    pieces = _pieces()
    with pytest.raises(ValueError, match="no result for tracks"):
        scored_tracks("r", [_track(0, _by_tx(pieces, 0))], [], pieces, None)


def test_evaluate_results_scores_against_box_truth():
    pieces = _pieces()
    tracks = {"r": [_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1))]}
    results = {"r": [_result(0, 2, "A"), _result(1, 2, "A")]}
    metrics, report = evaluate_results(
        tracks, results, {"r": RecordTruth("r", 10.0, pieces)}, ["A", "B"]
    )
    assert metrics["acc_vote"] == 0.5 and metrics["acc_vote_by_snr"] == {10: 0.5}
    assert report["false_tracks"] == 0 and report["vote"]["labels"] == ["A", "B"]


def test_evaluate_results_of_an_lstm_run_scores_acc_lstm_by_type_pred():
    """Review of #73: an lstm run scored here gets acc_lstm, and gain_pp takes the better."""
    pieces = _pieces()
    tracks = {"r": [_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1))]}
    lstm_right = _result(1, 2, "A").model_copy(update={"type_pred": "B"})  # votes A, LSTM B
    results = {"r": [_result(0, 2, "A"), lstm_right]}
    truth = {"r": RecordTruth("r", 10.0, pieces)}
    vote, _ = evaluate_results(tracks, results, truth, ["A", "B"])
    assert "acc_lstm" not in vote
    metrics, report = evaluate_results(tracks, results, truth, ["A", "B"], backend="lstm")
    assert (metrics["acc_vote"], metrics["acc_lstm"]) == (0.5, 1.0)
    assert metrics["acc_lstm_by_snr"] == {10: 1.0}
    assert metrics["gain_pp"] == pytest.approx((1.0 - metrics["acc_frame"]) * 100)
    assert report["lstm"]["labels"] == ["A", "B"]


# --- CLI ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["3", "4", "5"])
def test_cli_on_the_fixtures_writes_metrics_diagnostics_and_plot(tmp_path, stage, monkeypatch):
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    args = ["--stage", stage, "--data-dir", str(FIXTURES), "--split", "all", "--out", str(tmp_path)]
    assert main(args) == 0
    metrics = json.loads((tmp_path / f"metrics_stage{stage}_all.json").read_text("utf-8"))
    report = json.loads((tmp_path / f"evaluate_stage{stage}_all.json").read_text("utf-8"))
    assert report["stage"] == stage and "by_snr" in report
    if stage == "4":
        assert metrics["idf1"] == 1.0  # the fixture's one track is its one transmitter
    if stage == "5":
        assert metrics["acc_vote"] == 1.0 and report["false_tracks"] == 0
    pytest.importorskip("matplotlib")
    assert (tmp_path / f"snr_stage{stage}_all.png").exists()


def test_cli_scores_acc_lstm_with_backend_lstm(tmp_path, monkeypatch):
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    args = ["--stage", "5", "--data-dir", str(FIXTURES), "--split", "all", "--out", str(tmp_path)]
    assert main([*args, "--backend", "lstm"]) == 0
    metrics = json.loads((tmp_path / "metrics_stage5_all.json").read_text("utf-8"))
    assert {"acc_frame", "acc_vote", "acc_lstm", "gain_pp"} <= set(metrics)


def test_cli_in_a_kernel_writes_the_journal_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("RFTRACE_RUN_DIR", str(tmp_path / "run"))
    assert main(["--stage", "4", "--data-dir", str(FIXTURES), "--split", "all"]) == 0
    assert json.loads((tmp_path / "run" / "metrics.json").read_text("utf-8"))["idf1"] == 1.0
    assert (tmp_path / "run" / "diagnostics" / "evaluate_stage4_all.json").exists()


def test_cli_reports_missing_inputs(tmp_path, capsys):
    assert main(["--stage", "4", "--data-dir", str(tmp_path)]) == 1
    assert "no records" in capsys.readouterr().err


def test_plot_keeps_a_negative_mota_on_the_chart(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from rftrace.evaluate.__main__ import plot

    seen = {}
    save = Figure.savefig

    def spy(fig, *args, **kwargs):
        seen["ylim"] = fig.axes[0].get_ylim()
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy)
    points = {"mota": {"0": -0.4, "10": 0.6}, "idf1": {"0": 0.3, "10": 0.9}}
    assert plot(points, "t", tmp_path / "p.png").exists()
    assert seen["ylim"][0] < -0.4 and seen["ylim"][1] >= 1.0


# --- e2e ---------------------------------------------------------------------------------------


def test_e2e_counts_each_true_drone_once_by_its_assigned_track():
    from rftrace.evaluate.scores import E2ECounts, e2e_counts

    pieces = _pieces()
    a = _by_tx(pieces, 0)
    # A is split in two tracks: the one with more of A's detections is A's (here both have one,
    # the assignment picks one); B's track says "A", so B is wrong
    tracks = [_track(0, a[:1]), _track(2, a[1:]), _track(1, _by_tx(pieces, 1))]
    results = [_result(0, 1, "A"), _result(2, 1, "A"), _result(1, 2, "A")]
    assert e2e_counts(tracks, results, pieces) == E2ECounts(n_true=2, correct=1, missed=0)


def test_e2e_a_drone_no_track_found_is_missed():
    from rftrace.evaluate.scores import E2ECounts, e2e_counts

    pieces = _pieces()
    tracks = [_track(0, _by_tx(pieces, 0))]
    assert e2e_counts(tracks, [_result(0, 2, "A")], pieces) == E2ECounts(2, 1, 1)


def test_evaluate_e2e_sums_records_and_splits_by_snr():
    from rftrace.evaluate.scores import evaluate_e2e

    pieces = _pieces()
    tracks = [_track(0, _by_tx(pieces, 0)), _track(1, _by_tx(pieces, 1))]
    good = [_result(0, 2, "A"), _result(1, 2, "B")]
    bad = [_result(0, 2, "B"), _result(1, 2, "B")]
    records = {"hi": RecordTruth("hi", 20.0, pieces), "lo": RecordTruth("lo", 0.0, pieces)}
    metrics, report = evaluate_e2e({"hi": tracks, "lo": tracks}, {"hi": good, "lo": bad}, records)
    assert metrics == {"acc_e2e": 0.75, "acc_e2e_by_snr": {0: 0.5, 20: 1.0}}
    assert (report["n_true"], report["correct"]) == (4, 3)


def test_stage_losses_are_reference_minus_model():
    from rftrace.evaluate.scores import stage_losses

    out = stage_losses({"idf1": 0.5, "acc_e2e": None}, {"idf1": 0.75, "acc_e2e": 0.9})
    assert out["idf1"] == {"model": 0.5, "reference": 0.75, "lost": 0.25}
    assert out["acc_e2e"]["lost"] is None


def test_cli_e2e_with_a_reference_writes_the_stage_losses(tmp_path, monkeypatch):
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    args = ["--stage", "e2e", "--data-dir", str(FIXTURES), "--split", "all"]
    args += ["--reference-dir", str(FIXTURES), "--out", str(tmp_path)]
    assert main(args) == 0
    metrics = json.loads((tmp_path / "metrics_e2e_all.json").read_text("utf-8"))
    report = json.loads((tmp_path / "evaluate_e2e_all.json").read_text("utf-8"))
    assert metrics["acc_e2e"] == 1.0
    assert set(report["stage_losses"]) == {
        "stage3_recall",
        "stage3_precision",
        "stage4_idf1",
        "stage5_acc_vote",
        "acc_e2e",
    }
    assert all(v["lost"] == 0.0 for v in report["stage_losses"].values())


def test_cli_e2e_of_an_lstm_chain_takes_acc_lstm_as_the_stage_5_number(tmp_path, monkeypatch):
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    args = ["--stage", "e2e", "--data-dir", str(FIXTURES), "--split", "all", "--backend", "lstm"]
    args += ["--reference-dir", str(FIXTURES), "--out", str(tmp_path)]
    assert main(args) == 0
    report = json.loads((tmp_path / "evaluate_e2e_all.json").read_text("utf-8"))
    losses = report["stage_losses"]
    assert {"stage5_acc_vote", "stage5_acc_lstm"} <= set(losses)
    assert losses["stage5_acc_lstm"] == {"model": 1.0, "reference": 1.0, "lost": 0.0}


def test_vote_answers_take_the_majority_of_the_votes_not_type_pred():
    from rftrace.contracts import TrackResult, Vote
    from rftrace.evaluate.__main__ import vote_answers

    votes = [Vote(det_idx=i, frame_idx=i, type_pred=m, type_conf=0.9) for i, m in enumerate("AAB")]
    lstm = TrackResult(track_id=0, type_pred="B", type_conf=0.8, votes=votes)
    (out,) = vote_answers([lstm])
    assert out.type_pred == "A" and out.votes == votes and lstm.type_pred == "B"


def test_cli_e2e_scored_by_votes(tmp_path, monkeypatch):
    monkeypatch.delenv("RFTRACE_RUN_DIR", raising=False)
    args = ["--stage", "e2e", "--data-dir", str(FIXTURES), "--split", "all", "--answer", "vote"]
    assert main([*args, "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "evaluate_e2e_all.json").read_text("utf-8"))
    assert report["answer"] == "vote" and report["acc_e2e"] == 1.0


def test_curves_leave_out_a_snr_level_with_no_value():
    from rftrace.evaluate.__main__ import curves

    metrics = {"idf1_by_snr": {0: None, 10: 0.8}}
    report = {"by_snr": {"0": {"mota": None}, "10": {"mota": 0.5}}}
    assert curves("4", metrics, report) == {"idf1": {"10": 0.8}, "mota": {"10": 0.5}}
