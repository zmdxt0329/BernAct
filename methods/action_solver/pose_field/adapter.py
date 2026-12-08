"""Fixed region geometry and world/action coordinate conversions."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def grid_boxes(grid=(2, 2, 2), lo=(-1.0, -1.0, -1.0), hi=(1.0, 1.0, 1.0)):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    grid = np.asarray(grid, int)
    if np.any(grid <= 0) or np.any(hi <= lo):
        raise ValueError("Invalid domain/grid")
    width = (hi - lo) / grid
    lower = np.array([lo + np.array(ijk) * width for ijk in np.ndindex(*grid)])
    return lower, lower + width


def box_descriptors(lower, upper, dtype=torch.float32):
    return torch.as_tensor(
        np.concatenate(((lower + upper) / 2, upper - lower), -1), dtype=dtype
    )


def normalize_world(points, scene_bounds):
    """RVT bounds mode: center per axis, ONE scale from longest side."""
    bounds = np.asarray(scene_bounds, float).reshape(2, 3)
    width = bounds[1] - bounds[0]
    if np.any(width <= 0):
        raise ValueError("Invalid scene bounds")
    center, scale = bounds.mean(0), 2 / width.max()
    return (np.asarray(points) - center) * scale


def denormalize_world(points, scene_bounds):
    bounds = np.asarray(scene_bounds, float).reshape(2, 3)
    width = bounds[1] - bounds[0]
    if np.any(width <= 0):
        raise ValueError("Invalid scene bounds")
    return np.asarray(points) * (width.max() / 2) + bounds.mean(0)


def action_vector(position, rotation, gripper, collision_flag):
    """Original RVT action [world xyz, quaternion xyzw, gripper, collision].

    collision_flag must be supplied by caller/original collision head; this is
    an interface bit, not a physical feasibility check or learned v01 output.
    """
    position, rotation = np.asarray(position, float), np.asarray(rotation, float)
    if (
        position.shape != (3,)
        or rotation.shape != (3, 3)
        or not np.isfinite(position).all()
    ):
        raise ValueError("Bad action shape/position")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-6
    ):
        raise ValueError("Rotation must be SO(3)")
    if gripper not in (0, 1) or collision_flag not in (0, 1):
        raise ValueError("Discrete action bits must be 0/1")
    return np.r_[
        position,
        Rotation.from_matrix(rotation).as_quat(),
        float(gripper),
        float(collision_flag),
    ]
