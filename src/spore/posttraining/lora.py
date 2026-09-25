"""Minimal shared LoRA support for the TF-Sapiens and UCE post-training runners.

A rank-r low-rank update wraps selected linear projections inside a frozen
backbone.  ``lora_A`` is kaiming-initialized and ``lora_B`` starts at zero, so
the wrapped model reproduces the frozen forward exactly before the first
optimizer step.  Checkpoints are saved with the update merged into the base
weights, which keeps every downstream native-inference path LoRA-unaware.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a rank-r low-rank update.

    Parameters of the wrapped base module are frozen in place; only
    ``lora_A``/``lora_B`` receive gradients.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        out_features, in_features = base.weight.shape
        # Create the update on the wrapped module's device (the backbone is
        # already on its accelerator when LoRA is applied).
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.empty(out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)

    # Attribute shims: torch's MultiheadAttention reads ``out_proj.weight``
    # directly instead of calling the module.  Expose the merged weight so
    # the LoRA update applies on those external code paths as well.
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def in_features(self) -> int:
        return self.base.in_features


def apply_lora(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    match: Callable[[str], bool],
    layer_prefixes: Iterable[str] = (),
) -> list[str]:
    """Replace matching linear projections with rank-r LoRA wrappers.

    ``match`` receives fully-qualified module names.  When ``layer_prefixes``
    is given, only modules under at least one prefix are eligible.  Returns
    the replaced names for the run receipt.
    """
    if rank < 1:
        raise ValueError("lora rank must be positive")
    prefixes = tuple(layer_prefixes)
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, LoRALinear):
            continue
        if prefixes and not any(name.startswith(prefix) for prefix in prefixes):
            continue
        if not match(name):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, rank, alpha))
        replaced.append(name)
    return replaced


def configure_lora_trainable(
    model: nn.Module,
    *,
    backbone_prefix: str = "backbone.",
    gene_embedding_prefixes: Iterable[str] = (),
    freeze_gene_embeddings: bool = True,
) -> None:
    """Freeze the wrapped backbone except LoRA parameters.

    Heads, projectors, and (optionally) the gene table stay trainable under
    the usual staged contract; the cellular backbone keeps gradients only on
    ``lora_A``/``lora_B``.
    """
    gene_prefixes = tuple(gene_embedding_prefixes)
    for name, parameter in model.named_parameters():
        if not name.startswith(backbone_prefix):
            parameter.requires_grad = True
            continue
        is_lora = name.endswith((".lora_A", ".lora_B"))
        is_trainable_gene = (
            not freeze_gene_embeddings
            and any(name.startswith(prefix) for prefix in gene_prefixes)
        )
        parameter.requires_grad = is_lora or is_trainable_gene


def load_merged_state_dict(model: nn.Module, merged: dict[str, torch.Tensor]) -> None:
    """Restore a merged checkpoint into a LoRA-wrapped model.

    Base parameters inside LoRA wrappers are set from the merged tensors and
    the low-rank deltas are zeroed, so the wrapped model reproduces the merged
    forward exactly.  Used when a runner reloads its validation-selected best
    state after training.
    """
    for name, parameter in model.named_parameters():
        with torch.no_grad():
            if name.endswith((".lora_A", ".lora_B")):
                parameter.zero_()
                continue
            merged_name = name
            if ".base." in name:
                prefix, _, suffix = name.rpartition(".base.")
                merged_name = f"{prefix}.{suffix}"
            if merged_name not in merged:
                raise KeyError(f"merged checkpoint missing {merged_name}")
            parameter.copy_(merged[merged_name].to(parameter.device))


def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a state dict with every LoRA update folded into its base weight.

    ``lora_A``/``lora_B`` and the wrapped base parameters are omitted, so the
    result matches the unwrapped native architecture exactly and can be loaded
    by LoRA-unaware inference paths.
    """
    plain = dict(model.state_dict())
    merged: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        for key in list(plain):
            if key.startswith(f"{name}.base."):
                plain.pop(key)
        plain.pop(f"{name}.lora_A", None)
        plain.pop(f"{name}.lora_B", None)
        weight = module.base.weight.detach() + module.scale * (
            module.lora_B.detach() @ module.lora_A.detach()
        )
        merged[f"{name}.weight"] = weight
        if module.base.bias is not None:
            merged[f"{name}.bias"] = module.base.bias.detach()
    merged.update(plain)
    return merged
