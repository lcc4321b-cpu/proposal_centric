from __future__ import annotations

import torch


def resolve_device(device_arg: str | None) -> str:
    """Resolve user device string to a usable torch/Ultralytics device spec."""
    d = (device_arg or "").strip().lower()
    if d in {"cpu", "mps"}:
        return d if (d == "cpu" or torch.backends.mps.is_available()) else "cpu"
    if d.startswith("cuda"):
        return d if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if d and all(ch.isdigit() or ch == "," for ch in d):
        if torch.cuda.is_available():
            return d
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
