"""Frame CNN: ResNet18 that names a drone model from one detection crop.

Imports torch, so only the CLI imports this module (CI has no torch). Core functions take and
return arrays and modules; saving the weights is the CLI's job.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from rftrace import runtime

# Crops are grey; pretrained ResNet18 expects ImageNet-normalised RGB, so the grey channel is
# repeated three times and normalised with the ImageNet statistics.
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(n_classes: int, pretrained: bool) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def to_input(crops: np.ndarray) -> torch.Tensor:
    """uint8 (N, S, S) crops -> float (N, 3, S, S) ImageNet-normalised tensor."""
    if crops.ndim != 3 or crops.dtype != np.uint8:
        raise ValueError(f"crops must be uint8 (N, S, S), got {crops.dtype} {crops.shape}")
    x = torch.from_numpy(crops).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - _MEAN) / _STD


def training_device() -> torch.device:
    """CUDA, or CPU only when the tests allow it (`runtime.train_on_cuda`)."""
    return torch.device("cuda" if runtime.train_on_cuda(torch.cuda.is_available()) else "cpu")


def inference_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainResult:
    state_dict: dict
    best_epoch: int  # 1-based; picked by val accuracy, the last epoch without val
    history: list[dict] = field(default_factory=list)


def _batches(n: int, batch_size: int, order: torch.Tensor | None = None):
    idx = order if order is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        yield idx[start : start + batch_size]


def train_cnn(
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
) -> TrainResult:
    """Adam + cross-entropy on train; keeps the weights of the epoch with the best val accuracy
    (earliest on a tie). Without val crops the last epoch is kept."""
    if batch_size < 2:
        raise ValueError(f"batch_size {batch_size}: batch norm needs batches of at least 2")
    if len(x_train) < 2:
        raise ValueError(f"{len(x_train)} training crops; batch norm needs at least 2")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    y_t = torch.from_numpy(y_train.astype(np.int64))
    best: TrainResult | None = None
    best_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for idx in _batches(len(x_train), batch_size, torch.randperm(len(x_train), generator=gen)):
            if len(idx) < 2:  # batch norm cannot train on a batch of one; skip that remainder
                continue
            xb = to_input(x_train[idx.numpy()]).to(device)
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


def _features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """ResNet18 up to its average pool: the input of `fc`, (N, fc.in_features)."""
    for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
        x = getattr(model, name)(x)
    return torch.flatten(model.avgpool(x), 1)


@torch.no_grad()
def features_and_probs(
    model: nn.Module, crops: np.ndarray, batch_size: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """One pass: the penultimate features (N, 512) the `lstm` backend reads and the softmax
    class probabilities (N, n_classes) that vote, both float32."""
    model.to(device)
    model.eval()
    feats, probs = [], []
    for idx in _batches(len(crops), batch_size):
        f = _features(model, to_input(crops[idx.numpy()]).to(device))
        feats.append(f.float().cpu().numpy())
        probs.append(torch.softmax(model.fc(f), dim=1).float().cpu().numpy())
    if not feats:
        return (
            np.zeros((0, model.fc.in_features), dtype=np.float32),
            np.zeros((0, model.fc.out_features), dtype=np.float32),
        )
    return np.concatenate(feats), np.concatenate(probs)


@torch.no_grad()
def predict_probs(
    model: nn.Module, crops: np.ndarray, batch_size: int, device: torch.device
) -> np.ndarray:
    """Softmax class probabilities, float32 (N, n_classes)."""
    model.to(device)
    model.eval()
    out = []
    for idx in _batches(len(crops), batch_size):
        logits = model(to_input(crops[idx.numpy()]).to(device))
        out.append(torch.softmax(logits, dim=1).float().cpu().numpy())
    if not out:
        n_classes = model.fc.out_features if hasattr(model, "fc") else 0
        return np.zeros((0, n_classes), dtype=np.float32)
    return np.concatenate(out)
