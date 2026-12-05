"""The stage 5 `lstm` model on hand-made steps (torch; skipped where it is not installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rftrace.classify import lstm  # noqa: E402

CPU = torch.device("cpu")


def seqs(lengths, n_in=3, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, n_in)).astype(np.float32) for n in lengths]


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_a_track_answer_is_the_mean_over_its_windows_weighted_by_length(cell):
    """Review of #73: the 1-step last window counts for 1 step of 5, not for a third."""
    torch.manual_seed(0)
    model = lstm.TrackLstm(cell, 3, hidden=4, layers=1, n_classes=2)
    (track,) = seqs([5])
    probs = lstm.predict_tracks(model, [track], max_len=2, batch_size=2, device=CPU)
    parts = lstm.predict_tracks(
        model, [track[0:2], track[2:4], track[4:5]], max_len=2, batch_size=8, device=CPU
    )
    weighted = (2 * parts[0] + 2 * parts[1] + 1 * parts[2]) / 5
    np.testing.assert_allclose(probs[0], weighted, atol=1e-6)
    assert not np.allclose(probs[0], parts.mean(axis=0), atol=1e-6)
    assert probs.shape == (1, 2) and probs.sum() == pytest.approx(1.0)


def test_batching_and_padding_do_not_change_the_answer():
    torch.manual_seed(0)
    model = lstm.TrackLstm("lstm", 3, hidden=4, layers=2, n_classes=3)
    tracks = seqs([1, 4, 7])
    one = lstm.predict_tracks(model, tracks, max_len=3, batch_size=1, device=CPU)
    many = lstm.predict_tracks(model, tracks, max_len=3, batch_size=16, device=CPU)
    np.testing.assert_allclose(one, many, atol=1e-6)


def test_training_learns_an_easy_order_and_keeps_the_best_epoch():
    # class 0: steps rise, class 1: steps fall; same values, only the order differs
    up = [np.linspace(0, 1, 6, dtype=np.float32)[:, None] for _ in range(8)]
    down = [s[::-1].copy() for s in up]
    tracks, y = up + down, np.array([0] * 8 + [1] * 8)
    model = lstm.TrackLstm("lstm", 1, hidden=8, layers=1, n_classes=2)
    result = lstm.train_lstm(
        model, tracks, y, tracks, y, max_len=6, epochs=60, batch_size=8, lr=0.05, seed=0,
        device=CPU,
    )  # fmt: skip
    assert result.history[result.best_epoch - 1]["val_track_acc"] == 1.0
    model.load_state_dict(result.state_dict)
    pred = lstm.predict_tracks(model, tracks, max_len=6, batch_size=8, device=CPU).argmax(axis=1)
    assert (pred == y).all()


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="unknown cell"):
        lstm.TrackLstm("mamba", 3, 4, 1, 2)
    model = lstm.TrackLstm("lstm", 3, 4, 1, 2)
    with pytest.raises(ValueError, match="without steps"):
        lstm.predict_tracks(model, [np.zeros((0, 3), np.float32)], 2, 2, CPU)
    with pytest.raises(ValueError, match="one label per track"):
        lstm.train_lstm(
            model, seqs([2]), np.array([0, 1]), [], np.array([]), max_len=2, epochs=1,
            batch_size=2, lr=0.01, seed=0, device=CPU,
        )  # fmt: skip
