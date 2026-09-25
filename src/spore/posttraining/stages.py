"""Shared stage and optimizer rules for post-training adapters."""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any

import torch
from torch import nn

STAGES = frozenset({"head_only", "full_after_head", "eval_only"})


def configure_trainable(
    model: nn.Module,
    stage: str,
    *,
    backbone_prefix: str = "backbone.",
    gene_embedding_prefixes: Iterable[str] = (),
    freeze_gene_embeddings: bool = True,
    top_n_backbone_layers: int | None = None,
    layer_prefixes: Iterable[str] = (),
) -> None:
    """Apply the staged contract, including semantic projectors.

    ``top_n_backbone_layers`` is an opt-in development control for large
    encoders.  It limits the trainable cellular backbone to the highest-index
    transformer layers described by ``layer_prefixes`` while retaining all
    non-backbone heads/projectors.  Existing callers leave it unset and keep
    the historical full-backbone behavior.
    """
    if stage not in STAGES:
        raise ValueError(f"unsupported post-training stage: {stage!r}")
    for name, parameter in model.named_parameters():
        if name.startswith(backbone_prefix):
            parameter.requires_grad = stage == "full_after_head"
        else:
            parameter.requires_grad = stage != "eval_only"
    if stage == "full_after_head" and freeze_gene_embeddings:
        prefixes = tuple(gene_embedding_prefixes)
        for name, parameter in model.named_parameters():
            if any(name.startswith(prefix) for prefix in prefixes):
                parameter.requires_grad = False

    if top_n_backbone_layers is None:
        return
    if stage != "full_after_head":
        raise ValueError("top_n_backbone_layers requires stage='full_after_head'")
    if top_n_backbone_layers < 1:
        raise ValueError("top_n_backbone_layers must be positive")
    prefixes = tuple(layer_prefixes)
    if not prefixes:
        raise ValueError("layer_prefixes are required with top_n_backbone_layers")

    layer_indices: set[int] = set()
    for name, _ in model.named_parameters():
        for prefix in prefixes:
            match = re.match(rf"^{re.escape(prefix)}(\d+)\.", name)
            if match:
                layer_indices.add(int(match.group(1)))
                break
    if not layer_indices:
        raise ValueError(f"No backbone layers matched prefixes: {prefixes}")
    selected = set(sorted(layer_indices)[-top_n_backbone_layers:])
    gene_prefixes = tuple(gene_embedding_prefixes)
    for name, parameter in model.named_parameters():
        if not name.startswith(backbone_prefix):
            continue
        is_selected_layer = any(
            name.startswith(f"{prefix}{index}.")
            for prefix in prefixes
            for index in selected
        )
        is_trainable_gene = (
            not freeze_gene_embeddings
            and any(name.startswith(prefix) for prefix in gene_prefixes)
        )
        parameter.requires_grad = is_selected_layer or is_trainable_gene


def trainable_parameter_summary(
    model: nn.Module,
    *,
    backbone_prefix: str = "backbone.",
    gene_embedding_prefixes: Iterable[str] = (),
) -> dict[str, int]:
    """Return an auditable parameter-count receipt for one training run."""
    gene_prefixes = tuple(gene_embedding_prefixes)
    summary = {
        "total": 0,
        "trainable": 0,
        "backbone_total": 0,
        "backbone_trainable": 0,
        "gene_embedding_total": 0,
        "gene_embedding_trainable": 0,
        "head_total": 0,
        "head_trainable": 0,
    }
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        trainable = int(parameter.requires_grad)
        summary["total"] += count
        summary["trainable"] += count * trainable
        if any(name.startswith(prefix) for prefix in gene_prefixes):
            group = "gene_embedding"
        elif name.startswith(backbone_prefix):
            group = "backbone"
        else:
            group = "head"
        summary[f"{group}_total"] += count
        summary[f"{group}_trainable"] += count * trainable
    return summary


def build_adamw(
    model: nn.Module,
    *,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    backbone_prefix: str = "backbone.",
    gene_embedding_prefixes: Iterable[str] = (),
    gene_embedding_lr: float | None = None,
    lora_suffixes: Iterable[str] = (".lora_A", ".lora_B"),
    lora_lr: float | None = None,
) -> torch.optim.AdamW:
    """Create non-empty groups for heads, LoRA, backbone, and gene table."""
    gene_prefixes = tuple(gene_embedding_prefixes)
    suffixes = tuple(lora_suffixes)
    head = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith(backbone_prefix)
    ]
    lora = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.endswith(suffixes)
    ]
    gene_embeddings = [
        p for name, p in model.named_parameters()
        if p.requires_grad and any(name.startswith(prefix) for prefix in gene_prefixes)
        and not name.endswith(suffixes)
    ]
    backbone = [
        p for name, p in model.named_parameters()
        if p.requires_grad
        and name.startswith(backbone_prefix)
        and not any(name.startswith(prefix) for prefix in gene_prefixes)
        and not name.endswith(suffixes)
    ]
    groups: list[dict[str, Any]] = []
    if head:
        groups.append({"params": head, "lr": head_lr})
    if lora:
        groups.append({"params": lora, "lr": lora_lr if lora_lr is not None else head_lr})
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    if gene_embeddings:
        groups.append({"params": gene_embeddings, "lr": gene_embedding_lr or backbone_lr})
    if not groups:
        raise ValueError("no trainable parameters remain after stage configuration")
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
