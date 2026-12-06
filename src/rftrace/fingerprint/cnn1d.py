"""Stage 6 `cnn1d`: a small 1D CNN that names the drone model from one IQ piece.

Imports torch, so only the CLI imports this module (CI's fast job has no torch). Core functions
take and return arrays and modules; saving the weights is the CLI's job. The CPU guard and the
device choice are stage 5's (`rftrace.classify.cnn`), so there is one rule for both stages.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from rftrace.classify.cnn import inference_device, training_device

__all__ = [
    "build_model",
    "inference_device",
    "predict_probs",
    "to_input",
    "train_cnn1d",
    "training_device",
]


def build_model(n_classes: int, width: int) -> nn.Module:
    """4 x [Conv1d k7 -> BatchNorm -> ReLU -> MaxPool 2] (widths w, 2w, 2w, 4w), global average
    pooling, one linear layer. Global pooling makes it indifferent to where in the piece a
    feature sits."""
    layers: list[nn.Module] = []
    c_in = 2  # I and Q
    for c_out in (width, 2 * width, 2 * width, 4 * width):
        layers += [
            nn.Conv1d(c_in, c_out, kernel_size=7, padding=3),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        ]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c_in, n_classes))


def to_input(pieces: np.ndarray) -> torch.Tensor:
    """complex (N, L) pieces -> float (N, 2, L): channel 0 is I, channel 1 is Q."""
    if pieces.ndim != 2 or not np.iscomplexobj(pieces):
        raise ValueError(f"pieces must be complex (N, L), got {pieces.dtype} {pieces.shape}")
    return torch.from_numpy(np.stack([pieces.real, pieces.imag], axis=1).astype(np.float32))


def _rotate(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random carrier phase per piece (train only): the phase at the box start is arbitrary."""
    phi = torch.rand(x.shape[0], 1, generator=gen) * (2 * torch.pi)
    cos, sin = torch.cos(phi), torch.sin(phi)
    i, q = x[:, 0], x[:, 1]
    return torch.stack([i * cos - q * sin, i * sin + q * cos], dim=1)


def inverse_frequency(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """float32 (n_classes,): n / (k * count) per present class (sklearn's "balanced"), so each of
    the k present classes weighs n / k in total; 0 for a class without pieces (never a target)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes)
    if len(counts) > n_classes:
        raise ValueError(f"a label is outside 0..{n_classes - 1}")
    present = counts > 0
    out = np.zeros(n_classes, dtype=np.float64)
    out[present] = counts.sum() / (present.sum() * counts[present])
    return out.astype(np.float32)


@dataclass
class TrainResult:
    state_dict: dict
    best_epoch: int  # 1-based; picked by val accuracy, the last epoch without val
    history: list[dict] = field(default_factory=list)


def train_cnn1d(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    class_weights: bool = False,
) -> TrainResult:
    """Adam + cross-entropy, optionally weighted by `inverse_frequency` of the training pieces;
    keeps the weights of the epoch with the best val accuracy (earliest on a tie), the last
    epoch without val pieces. As stage 5's `train_cnn`."""
    if batch_size < 2 or len(x_train) < 2:
        raise ValueError("batch norm needs at least 2 pieces per batch and 2 training pieces")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    weight = None
    if class_weights:
        weight = torch.from_numpy(inverse_frequency(y_train, model[-1].out_features)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    x_t, y_t = to_input(x_train), torch.from_numpy(y_train.astype(np.int64))
    best: TrainResult | None = None
    best_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        order = torch.randperm(len(x_t), generator=gen)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            if len(idx) < 2:  # batch norm cannot train on a batch of one; skip that remainder
                continue
            xb = _rotate(x_t[idx], gen).to(device)
            yb = y_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        row: dict = {"epoch": epoch, "train_loss": total / seen}
        if len(x_val):
            pred = predict_probs(model, x_val, batch_size, device).argmax(axis=1)
            row["val_acc"] = float((pred == y_val).mean())
        history.append(row)
        acc = row.get("val_acc", float(epoch))  # without val: the latest epoch wins
        if acc > best_acc:
            best_acc = acc
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = TrainResult(state_dict=state, best_epoch=epoch)
    assert best is not None
    best.history = history
    return best


@torch.no_grad()
def predict_probs(
    model: nn.Module, pieces: np.ndarray, batch_size: int, device: torch.device
) -> np.ndarray:
    """Softmax class probabilities, float32 (N, n_classes)."""
    model.to(device)
    model.eval()
    n_classes = model[-1].out_features
    if len(pieces) == 0:
        return np.zeros((0, n_classes), dtype=np.float32)
    x = to_input(pieces)
    out = [
        torch.softmax(model(x[s : s + batch_size].to(device)), dim=1).float().cpu().numpy()
        for s in range(0, len(x), batch_size)
    ]
    return np.concatenate(out)
