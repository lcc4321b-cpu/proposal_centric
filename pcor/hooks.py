# pcor/hooks.py
from __future__ import annotations
import torch
import torch.nn as nn

class FeatureHook:
    def __init__(self, module: nn.Module):
        self.feat = None
        self.h = module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.feat = out

    def close(self):
        self.h.remove()

def find_last_feature_module(model: nn.Module) -> nn.Module:
    """
    Heuristic: choose the last nn.Conv2d-containing block output.
    You may need to adapt this for your YOLOv12 build.
    """
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("Cannot find Conv2d in model to hook.")
    return last

def find_module_by_path(model: nn.Module, path: str) -> nn.Module:
    mods = dict(model.named_modules())
    if path not in mods:
        # 给一个更友好的报错（列出相近项）
        near = [k for k in mods.keys() if k.startswith(path.split(".")[0])]
        raise KeyError(f"Module path not found: {path}\nExample keys: {near[:30]}")
    return mods[path]
