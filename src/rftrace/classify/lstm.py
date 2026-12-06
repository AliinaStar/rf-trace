"""The `lstm` backend: a recurrent model that names the drone model of a track from its steps.

A step is one detection: the frame CNN's feature of its crop next to `steps.step_geometry`. A
track is read as consecutive windows of `max_len` steps (`steps.windows`); training treats every
window as a sample labelled with its recording's model, and a track's answer is the mean softmax
over its windows, each weighted by its length (a short last window counts for its few steps).
Imports torch, so only the CLI imports this module (CI has no torch). Core functions take and
return arrays and modules; saving the weights is the CLI's job.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from rftrace.classify.cnn import TrainResult
from rftrace.classify.steps import windows

CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}


class TrackLstm(nn.Module):
    """A `cell` (lstm | gru) over the steps and a linear head on its last state.

    No LayerNorm across a step: it would rescale the 4 geometry values by the statistics of the
    512 CNN features (and zero a one-value step)."""

    def __init__(
        self, cell: str, n_in: int, hidden: int, layers: int, n_classes: int, dropout: float = 0.0
    ):
        super().__init__()
        if cell not in CELLS:
            raise ValueError(f"unknown cell {cell!r}, expected one of {sorted(CELLS)}")
        self.drop = nn.Dropout(dropout)  # no weights: a checkpoint loads with any dropout
        self.rnn = CELLS[cell](n_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Padded (B, T, n_in) steps and their lengths -> logits (B, n_classes)."""
        x = self.drop(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.rnn(packed)
        h = state[0] if isinstance(state, tuple) else state  # LSTM: (h, c); GRU: h
        return self.head(h[-1])


def cut_windows(seqs: Sequence[np.ndarray], max_len: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Every window of every sequence, and the index of the sequence it came from."""
    out, owner = [], []
    for i, seq in enumerate(seqs):
        for start, end in windows(len(seq), max_len):
            out.append(seq[start:end])
            owner.append(i)
    return out, np.asarray(owner, dtype=np.int64)


def _batch(items: Sequence[np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = [torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)) for w in items]
    lengths = torch.tensor([len(t) for t in tensors], dtype=torch.int64)
    return pad_sequence(tensors, batch_first=True).to(device), lengths


@torch.no_grad()
def predict_tracks(
    model: nn.Module,
    seqs: Sequence[np.ndarray],
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Mean softmax over each track's windows weighted by their lengths, float32
    (n_tracks, n_classes): a 1-step last window does not weigh as much as a full one."""
    model.to(device)
    model.eval()
    n_classes = model.head.out_features
    if any(len(s) == 0 for s in seqs):
        raise ValueError("a track without steps")
    wins, owner = cut_windows(seqs, max_len)
    sums = np.zeros((len(seqs), n_classes), dtype=np.float64)
    for start in range(0, len(wins), batch_size):
        x, lengths = _batch(wins[start : start + batch_size], device)
        probs = torch.softmax(model(x, lengths), dim=1).double().cpu().numpy()
        np.add.at(sums, owner[start : start + batch_size], probs * lengths.numpy()[:, None])
    steps = np.bincount(owner, weights=[len(w) for w in wins], minlength=len(seqs))
    return (sums / steps[:, None]).astype(np.float32)


def inverse_frequency(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """float32 (n_classes,): n / (k * count) per present class (sklearn's "balanced"), so each of
    the k present classes weighs n / k in total; 0 for a class without samples (never a target)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes)
    if len(counts) > n_classes:
        raise ValueError(f"a label is outside 0..{n_classes - 1}")
    present = counts > 0
    out = np.zeros(n_classes, dtype=np.float64)
    out[present] = counts.sum() / (present.sum() * counts[present])
    return out.astype(np.float32)


def track_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log of the true class's track probability."""
    p = probs[np.arange(len(y)), np.asarray(y, dtype=np.int64)]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def train_lstm(
    model: nn.Module,
    train_seqs: Sequence[np.ndarray],
    y_train: np.ndarray,
    val_seqs: Sequence[np.ndarray],
    y_val: np.ndarray,
    *,
    max_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    weight_decay: float = 0.0,
    class_weights: bool = False,
    select_by: str = "acc",
) -> TrainResult:
    """Cross-entropy over the windows of the training tracks (Adam, AdamW with weight decay;
    optionally weighted by inverse class frequency); keeps the weights of the epoch with the best
    val **track** accuracy, or the lowest val track loss with `select_by="loss"` (earliest on a
    tie), the last without val."""
    if len(train_seqs) != len(y_train) or len(val_seqs) != len(y_val):
        raise ValueError("one label per track")
    if select_by not in ("acc", "loss"):
        raise ValueError(f"select_by must be acc or loss, got {select_by!r}")
    wins, owner = cut_windows(train_seqs, max_len)
    if not wins:
        raise ValueError("no training windows")
    y_win_np = np.asarray(y_train, dtype=np.int64)[owner]
    y_win = torch.from_numpy(y_win_np)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model.to(device)
    if weight_decay > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    weight = None
    if class_weights:
        n_classes = model.head.out_features
        weight = torch.from_numpy(inverse_frequency(y_win_np, n_classes)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    best: TrainResult | None = None
    best_score = -float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        order = torch.randperm(len(wins), generator=gen)
        for start in range(0, len(wins), batch_size):
            idx = order[start : start + batch_size]
            x, lengths = _batch([wins[i] for i in idx.tolist()], device)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y_win[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        row: dict = {"epoch": epoch, "train_loss": total / seen, "train_windows": len(wins)}
        score = float(epoch)  # without val: the latest epoch wins
        if len(val_seqs):
            probs = predict_tracks(model, val_seqs, max_len, batch_size, device)
            row["val_track_acc"] = float((probs.argmax(axis=1) == np.asarray(y_val)).mean())
            row["val_track_loss"] = track_loss(probs, y_val)
            score = row["val_track_acc"] if select_by == "acc" else -row["val_track_loss"]
        history.append(row)
        if score > best_score:
            best_score = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = TrainResult(state_dict=state, best_epoch=epoch)
    assert best is not None
    best.history = history
    return best
