"""Build position, orientation, and gripper supervision from an expert record."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def target_from_record(record, domain, scene_bounds, *, include_root=True):
    target = record["target"]
    p = torch.as_tensor(target["position_world_m"], dtype=torch.float32)
    bounds = torch.as_tensor(scene_bounds, dtype=torch.float32).reshape(2, 3)
    p = ((p - bounds.mean(0)) * (2 / (bounds[1] - bounds[0]).max())).double()
    q = np.asarray(target["quaternion_xyzw_raw"], dtype=np.float64)
    g = target["gripper_open"]
    lo = torch.tensor(domain["lo"], dtype=torch.float64)
    hi = torch.tensor(domain["hi"], dtype=torch.float64)
    grid = torch.tensor(domain["grid"], dtype=torch.long)
    if p.shape != (3,) or not torch.isfinite(p).all():
        raise ValueError("Invalid demo target position")
    if include_root and (torch.any(p < lo) or torch.any(p > hi)):
        raise ValueError("Demo target outside field domain")
    if (
        q.shape != (4,)
        or not np.isfinite(q).all()
        or np.linalg.norm(q) < 1e-12
        or g not in (0, 1)
    ):
        raise ValueError("Invalid demo rotation/gripper")
    result = {
        "p": p,
        "R": torch.from_numpy(Rotation.from_quat(q).as_matrix()),
        "g": torch.tensor(g, dtype=torch.long),
    }
    if include_root:
        index = torch.minimum(
            torch.floor((p - lo) / ((hi - lo) / grid)).long(), grid - 1
        )
        result["root"] = (index[0] * grid[1] + index[1]) * grid[2] + index[2]
    return result
