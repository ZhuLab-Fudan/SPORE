"""Backbone-specific training and extraction utilities."""

from .contracts import BackboneAdapter, CallableBackboneAdapter, NativeInputContract
from .transcriptformer import TRANSCRIPTFORMER_INPUT_CONTRACT, TranscriptFormerBackboneAdapter
from .uce import UCEBackboneAdapter, UCE_INPUT_CONTRACT

__all__ = [
    "BackboneAdapter",
    "CallableBackboneAdapter",
    "NativeInputContract",
    "TRANSCRIPTFORMER_INPUT_CONTRACT",
    "TranscriptFormerBackboneAdapter",
    "UCEBackboneAdapter",
    "UCE_INPUT_CONTRACT",
]
