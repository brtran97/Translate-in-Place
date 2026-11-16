"""Device selection shared by all stages."""

from __future__ import annotations


def resolve_device(device: str = "auto") -> str:
    """'auto' picks cuda, then mps (Apple GPU), then cpu."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
