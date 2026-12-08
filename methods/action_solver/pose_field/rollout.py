"""Convert current RLBench observations and decoded actions at the simulator boundary."""

from dataclasses import dataclass, field

import numpy as np
import torch

from .adapter import action_vector, denormalize_world
from .rlbench_data import CAMERAS, _calibration, _robot_state
from .state import build_proprio


HORIZON = 25


@dataclass(frozen=True)
class Prediction:
    g: int
    R: np.ndarray
    p_normalized: np.ndarray
    diagnostics: dict = field(default_factory=dict)


def observation_to_sample(
    observation,
    *,
    scene_bounds,
    decision_step,
    horizon=HORIZON,
    finger_position_limits_m=(0.0, 0.04),
):
    """Copy live metric RGB-D and current state into the training input frame.

    The simulator observation must have depth_in_meters=True. No normalized
    depth guess, recorded observation lookup, target or expert action is used.
    """
    if not isinstance(getattr(observation, "misc", None), dict):
        raise ValueError("Current RLBench observation requires misc calibration")
    state = _robot_state(observation, decision_step, horizon, finger_position_limits_m)
    proprio = build_proprio(**state, scene_bounds=scene_bounds)
    cameras = []
    for camera in CAMERAS:
        intrinsics, extrinsics, _, _ = _calibration(observation.misc, camera)
        rgb = np.asarray(getattr(observation, f"{camera}_rgb", None))
        depth = np.asarray(getattr(observation, f"{camera}_depth", None))
        if (
            rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[-1] != 3
            or min(rgb.shape[:2], default=0) < 1
        ):
            raise ValueError(f"Current {camera} RGB requires nonempty uint8 HWC")
        if (
            depth.shape != rgb.shape[:2]
            or not np.issubdtype(depth.dtype, np.floating)
            or not np.isfinite(depth).all()
            or np.any(depth <= 0)
        ):
            raise ValueError(
                f"Current {camera} depth requires finite positive camera-Z meters"
            )
        cameras.append(
            {
                "rgb": rgb.copy(),
                "depth": depth.copy(),
                "intrinsics": intrinsics.copy(),
                "camera_to_world": extrinsics.copy(),
                "depth_units": "meters",
            }
        )
    return {
        "cameras": cameras,
        "scene_bounds": torch.as_tensor(scene_bounds).float().clone(),
        "robot_state": state,
        "proprio": proprio,
    }


def normalized_action_to_rlbench(prediction, scene_bounds):
    """Convert the new field's (g,R,p) to world xyz/XYZW/open/collision=1."""
    position = np.asarray(prediction.p_normalized, dtype=np.float64)
    if (
        position.shape != (3,)
        or not np.isfinite(position).all()
        or np.any(position < -1.000001)
        or np.any(position > 1.000001)
    ):
        raise ValueError("Decoded position must be finite normalized [3] within [-1,1]")
    # Ignore-collision bit is a fixed protocol setting, not an inferred label.
    return action_vector(
        denormalize_world(position, scene_bounds),
        prediction.R,
        prediction.g,
        collision_flag=1,
    )
