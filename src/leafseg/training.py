"""Training loops for both stages."""

from dataclasses import dataclass

import torch
from segmentation_models_pytorch.losses import DiceLoss
from torch import nn

from leafseg.models import predict_labels, predict_masks

EPS = 1e-10


@dataclass
class Metrics:
    """Mean batch loss, and scores from counts pooled over a whole epoch."""

    loss: float
    tp: float
    fp: float
    fn: float
    accuracy: float

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp + EPS)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn + EPS)

    @property
    def f1(self) -> float:
        """F1 score, which for pixel counts is the Dice score."""
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn + EPS)


def run_epoch(model, loader, criterion, predict, device, optimizer=None) -> Metrics:
    """Run one pass over ``loader``, training only if ``optimizer`` is given."""
    training = optimizer is not None
    model.train(training)
    loss_sum = tp = fp = fn = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device).float()
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            loss_sum += loss.item()
            predicted, actual = predict(logits.detach()) > 0.5, targets > 0.5
            tp += (predicted & actual).sum().item()
            fp += (predicted & ~actual).sum().item()
            fn += (~predicted & actual).sum().item()
            correct += (predicted == actual).sum().item()
            total += actual.numel()
    return Metrics(loss_sum / len(loader), tp, fp, fn, correct / total)


def _report(epoch, epochs, train, val, score_name):
    parts = [
        f"{name} loss {m.loss:.4f} acc {m.accuracy:.4f} {score_name} {m.f1:.4f}"
        for name, m in (("train", train), ("val", val))
    ]
    print(f"Epoch {epoch}/{epochs} | " + " | ".join(parts), flush=True)


def train_classifier(model, train_loader, val_loader, device, epochs=20, patience=1):
    """Train the head, stopping after ``patience`` epochs without improvement.

    The model keeps its weights from the last epoch run, not the best one.
    """
    model.to(device)
    bce = nn.BCEWithLogitsLoss()

    def criterion(logits, labels):
        return bce(logits.squeeze(1), labels)

    def predict(logits):
        return predict_labels(logits).squeeze(1)

    optimizer = torch.optim.Adam(model.fc.parameters())
    best_loss, stale = float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, criterion, predict, device, optimizer)
        val = run_epoch(model, val_loader, criterion, predict, device)
        history.append((train, val))
        _report(epoch, epochs, train, val, "F1")
        if val.loss < best_loss:
            best_loss, stale = val.loss, 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
    return history


def train_segmenter(model, train_loader, val_loader, device, epochs=10):
    """Train UNet++ with Dice loss, keeping the last epoch's weights."""
    model.to(device)
    criterion = DiceLoss(mode="binary")
    optimizer = torch.optim.Adam(model.parameters(), weight_decay=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        train = run_epoch(
            model, train_loader, criterion, predict_masks, device, optimizer
        )
        val = run_epoch(model, val_loader, criterion, predict_masks, device)
        history.append((train, val))
        _report(epoch, epochs, train, val, "Dice")
    return history
