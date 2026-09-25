from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from spore.tasks.cell_type.expression_models import hierarchical_cross_entropy_loss


@dataclass(frozen=True)
class TrainResult:
    train_loss: float
    test_accuracy: float
    test_macro_f1: float


def split_indices(n_items: int, seed: int = 13, test_fraction: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n_items)
    rng.shuffle(indices)
    n_test = max(1, int(round(n_items * test_fraction)))
    return indices[n_test:], indices[:n_test]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    scores = []
    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def train_eval_model(
    model: nn.Module,
    expression: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = 15,
    lr: float = 0.03,
    class_weights: np.ndarray | None = None,
    child_matrix: np.ndarray | None = None,
    use_hierarchical_loss: bool = False,
) -> TrainResult:
    x = torch.tensor(expression.tolist(), dtype=torch.float32)
    y = torch.tensor(labels.tolist(), dtype=torch.long)
    train_ids = [int(i) for i in train_idx.tolist()]
    test_ids = [int(i) for i in test_idx.tolist()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    weight = None if class_weights is None else torch.tensor(class_weights.tolist(), dtype=torch.float32)
    child_lookup = None if child_matrix is None else torch.tensor(child_matrix.tolist(), dtype=torch.float32)
    final_loss = 0.0

    def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if use_hierarchical_loss:
            if child_lookup is None:
                raise ValueError("child_matrix is required when use_hierarchical_loss=True")
            return hierarchical_cross_entropy_loss(logits, targets, child_lookup, weight=weight)
        return F.cross_entropy(logits, targets, weight=weight)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x[train_ids])
        loss = loss_fn(logits, y[train_ids])
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        pred = np.asarray(model(x[test_ids]).argmax(dim=1).cpu().tolist(), dtype=np.int64)
    truth = labels[test_idx]
    return TrainResult(
        train_loss=final_loss,
        test_accuracy=float((pred == truth).mean()),
        test_macro_f1=macro_f1(truth, pred),
    )


def extract_embeddings(model: nn.Module, expression: np.ndarray) -> np.ndarray:
    x = torch.tensor(expression.tolist(), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return np.asarray(model.encode(x).cpu().tolist(), dtype=np.float32)
