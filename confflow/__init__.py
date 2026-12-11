import torch

from .network import ConfFlowUNet

__all__ = ["ConfFlowUNet", "load_weights"]


def load_weights(model: torch.nn.Module, path: str, strict: bool = True) -> dict:
    """Loads a checkpoint saved by train.py (or a plain state_dict) into `model`."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=strict)
    return ckpt
