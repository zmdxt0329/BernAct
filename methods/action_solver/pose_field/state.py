"""The current robot observation used by both V04 pose heads.

Positions share the renderer's fixed scene-bounds frame. Rotations stay in
world axes; the 6D representation stores column 0 followed by column 1.
This module consumes current observations only, never candidate actions.
"""

from numbers import Integral

import torch


PROPRIO_FIELDS = (
    "position_x_normalized",
    "position_y_normalized",
    "position_z_normalized",
    "rotation_col0_x",
    "rotation_col0_y",
    "rotation_col0_z",
    "rotation_col1_x",
    "rotation_col1_y",
    "rotation_col1_z",
    "gripper_open",
    "finger_position_0_m",
    "finger_position_1_m",
    "decision_progress",
)
PROPRIO_DIM = len(PROPRIO_FIELDS)
_ROTATION_ATOL = 1e-4


def _real_tensor(value, name, *, allow_bool=False):
    try:
        value = torch.as_tensor(value).detach().cpu()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a numeric tensor/array") from exc
    if value.is_complex() or (value.dtype == torch.bool and not allow_bool):
        raise ValueError(f"{name} must contain real numbers")
    value = value.to(dtype=torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")
    return value


def _decision_index(value, name):
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if (
        isinstance(value, torch.Tensor)
        and value.ndim == 0
        and value.dtype
        in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    ):
        return int(value)
    raise ValueError(f"{name} must be an integer scalar")


def validate_proprio(proprio):
    """Return a CPU float32 [13] tensor after checking its state semantics.

    Normalized position can exceed [-1,1]. The packed 6D rotation must already
    contain two orthonormal world-frame columns; it is not reorthogonalized.
    """
    proprio = _real_tensor(proprio, "proprio")
    if proprio.shape != (PROPRIO_DIM,):
        raise ValueError(f"proprio must have shape [{PROPRIO_DIM}]")
    columns = torch.stack((proprio[3:6], proprio[6:9]), dim=-1)
    if not torch.allclose(
        columns.T @ columns, torch.eye(2), atol=_ROTATION_ATOL, rtol=0
    ):
        raise ValueError("proprio rotation columns must be orthonormal (atol=1e-4)")
    if proprio[9] != 0 and proprio[9] != 1:
        raise ValueError("proprio gripper_open must be 0 or 1")
    if torch.any(proprio[10:12] < 0):
        raise ValueError("proprio finger positions must be nonnegative meters")
    if proprio[12] < -1 or proprio[12] > 1:
        raise ValueError("proprio decision_progress must belong to [-1,1]")
    return proprio


def build_proprio(
    *,
    position_world,
    rotation_world,
    gripper_open,
    finger_positions,
    decision_step,
    decision_horizon,
    scene_bounds,
):
    """Pack a current observation into CPU float32 [13] in PROPRIO_FIELDS order.

    World position uses the same center and longest-side scale as rendered
    points, without clipping. ``rotation_world`` is the current end-effector
    SO(3) matrix in those world axes. Fingers are their current positions in
    meters, and progress runs from +1 at step 0 to -1 at horizon - 1.
    """
    position = _real_tensor(position_world, "position_world")
    rotation = _real_tensor(rotation_world, "rotation_world")
    fingers = _real_tensor(finger_positions, "finger_positions")
    opened = _real_tensor(gripper_open, "gripper_open", allow_bool=True)
    bounds = _real_tensor(scene_bounds, "scene_bounds")
    if position.shape != (3,):
        raise ValueError("position_world must have shape [3]")
    if rotation.shape != (3, 3):
        raise ValueError("rotation_world must have shape [3,3]")
    if not torch.allclose(
        rotation.T @ rotation, torch.eye(3), atol=_ROTATION_ATOL, rtol=0
    ) or not torch.isclose(
        torch.linalg.det(rotation), torch.tensor(1.0), atol=_ROTATION_ATOL, rtol=0
    ):
        raise ValueError(
            "rotation_world must be SO(3): orthogonal with determinant +1 (atol=1e-4)"
        )
    if fingers.shape != (2,) or torch.any(fingers < 0):
        raise ValueError("finger_positions must be nonnegative meters with shape [2]")
    if opened.ndim != 0 or (opened != 0 and opened != 1):
        raise ValueError("gripper_open must be a scalar 0 or 1")
    if bounds.shape not in ((6,), (2, 3)):
        raise ValueError("scene_bounds must have shape [6] or [2,3]")
    bounds = bounds.reshape(2, 3)
    if torch.any(bounds[1] <= bounds[0]):
        raise ValueError("scene_bounds must have strictly positive widths")
    step = _decision_index(decision_step, "decision_step")
    horizon = _decision_index(decision_horizon, "decision_horizon")
    if horizon < 2 or not 0 <= step < horizon:
        raise ValueError(
            "Require decision_horizon >= 2 and 0 <= decision_step < decision_horizon"
        )
    position_normalized = (position - bounds.mean(dim=0)) * (
        2 / (bounds[1] - bounds[0]).max()
    )
    progress = torch.tensor([1 - 2 * step / (horizon - 1)], dtype=torch.float32)
    return validate_proprio(
        torch.cat(
            (
                position_normalized,
                rotation[:, 0],
                rotation[:, 1],
                opened.reshape(1),
                fingers,
                progress,
            )
        )
    )
