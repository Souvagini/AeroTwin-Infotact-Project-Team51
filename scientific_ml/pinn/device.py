"""Shared device configuration for AeroTwin PINN."""

import torch


def get_device():
    """Select CUDA when available; otherwise use CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


def get_device_info():
    """Return information about the selected compute device."""
    info = {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "pytorch_version": torch.__version__,
    }

    if DEVICE.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(DEVICE)

    return info
