"""Original observed-c0 collision head, feature pooling and action flag."""

import numpy as np
import torch

FEATURE_KEYS = ("big_features", "hand_features", "language_eot", "proprio")


class CollisionHead(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension
        self.layers = torch.nn.Sequential(
            torch.nn.LayerNorm(dimension),
            torch.nn.Linear(dimension, 256),
            torch.nn.GELU(),
            torch.nn.Linear(256, 128),
            torch.nn.GELU(),
            torch.nn.Linear(128, 2),
        )

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError("Head input dimension differs")
        return self.layers(x)


def featurize(observed):
    if set(observed) != set(FEATURE_KEYS):
        raise ValueError("Only four explicitly observed feature fields allowed")
    chunks = []
    batch = None
    for key in FEATURE_KEYS[:2]:
        x = observed[key].detach().to(dtype=torch.float16).cpu().float()
        if x.ndim != 5 or tuple(x.shape[1:3]) != (3, 128):
            raise ValueError("Native [B,3,128,H,W] spatial tensor required")
        if batch is None:
            batch = x.shape[0]
        if x.shape[0] != batch:
            raise ValueError("Observed batch differs")
        chunks.extend([x.mean((-2, -1)).flatten(1), x.amax((-2, -1)).flatten(1)])
    for key, width in [("language_eot", 512), ("proprio", 13)]:
        x = observed[key].detach().cpu().float()
        if x.shape != (batch, width):
            raise ValueError("Full observed " + key + " shape differs")
        chunks.append(x)
    result = torch.cat(chunks, 1)
    if result.shape[1] != 2061 or not bool(torch.isfinite(result).all()):
        raise ValueError("Finite observed2061 contract required")
    return result


def replace_collision(action, flag):
    if type(flag) not in (int, np.int64) or flag not in (0, 1):
        raise ValueError("Predicted binary collision class required")
    if (
        not isinstance(action, np.ndarray)
        or action.shape != (9,)
        or action.dtype.kind != "f"
    ):
        raise ValueError("Original floating numpy action9 required")
    before = action[:8].tobytes()
    out = action.copy()
    out[8] = flag
    if out[:8].tobytes() != before:
        raise AssertionError("Position/quaternion/gripper bytes changed")
    return out


def standardize(x, statistics):
    return (x - statistics["mean"].to(x.device)) / statistics["std"].to(x.device)
