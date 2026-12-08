"""Read one current observation from an original RLBench episode on disk.

The low-dimensional file is a pickled ``rlbench.demo.Demo`` containing passive
``Observation`` objects. Loading their upstream modules would import PyRep via
``rlbench.__init__``. The reader instead restores their dictionary state into
local passive classes, allowing only the NumPy globals needed for array data.
No simulator package, environment, keypoint discovery or model is initialized.

The entire low-dimensional pickle must be deserialized, but only the requested
frame's attributes and RGB/depth files are consulted. Target frames, actions,
language and candidates are outside this reader's contract.
"""

from collections import OrderedDict
import codecs
import importlib
from numbers import Integral
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch


CAMERAS = ("front", "left_shoulder", "right_shoulder", "wrist")
DEPTH_SCALE = 2**24 - 1


class _StoredDemo:
    """Dictionary state of the upstream Demo, without executable methods."""


class _StoredObservation:
    """Dictionary state of the upstream Observation, without simulator imports."""


class _RLBenchUnpickler(pickle.Unpickler):
    """Restore original numeric Demo data without importing RLBench or PyRep."""

    def find_class(self, module, name):
        if (module, name) == ("rlbench.demo", "Demo"):
            return _StoredDemo
        if (module, name) == ("rlbench.backend.observation", "Observation"):
            return _StoredObservation
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            return getattr(importlib.import_module("numpy.core.multiarray"), name)
        if (
            module in ("numpy.core.numeric", "numpy._core.numeric")
            and name == "_frombuffer"
        ):
            return getattr(importlib.import_module("numpy.core.numeric"), name)
        if (module, name) == ("_codecs", "encode"):
            # Python 3's protocol-2 NumPy pickles use this to restore bytes.
            return codecs.encode
        raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")


def _real_array(value, shape, name, *, allow_bool=False):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc
    allowed = "biuf" if allow_bool else "iuf"
    if array.shape != shape or array.dtype.kind not in allowed:
        raise ValueError(f"{name} must contain real numbers with shape {shape}")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _read_low_dim_episode(path):
    try:
        with path.open("rb") as stream:
            demo = _RLBenchUnpickler(stream).load()
    except (
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        raise ValueError(
            f"Invalid original RLBench low-dimensional pickle {path}: {exc}"
        ) from exc
    if not isinstance(demo, _StoredDemo):
        raise ValueError(f"Expected an original rlbench.demo.Demo pickle: {path}")
    observations = getattr(demo, "_observations", None)
    if not isinstance(observations, (list, tuple)) or not observations:
        raise ValueError(
            f"RLBench Demo must contain a nonempty _observations sequence: {path}"
        )
    return observations


def _read_rgb_png(path, name):
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError(
                    f"{name} must be an original three-channel RGB PNG: {path}"
                )
            array = np.array(image, copy=True)
    except FileNotFoundError:
        raise
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Cannot decode {name} PNG: {path}") from exc
    if (
        array.dtype != np.uint8
        or array.ndim != 3
        or array.shape[2] != 3
        or min(array.shape[:2]) < 1
    ):
        raise ValueError(f"{name} must have nonempty uint8 [H,W,3] pixels: {path}")
    return array


def _calibration(misc, camera):
    prefix = f"{camera}_camera"
    required = (
        f"{prefix}_intrinsics",
        f"{prefix}_extrinsics",
        f"{prefix}_near",
        f"{prefix}_far",
    )
    missing = [key for key in required if key not in misc]
    if missing:
        raise ValueError(
            f"Current RLBench observation lacks camera calibration: {missing}"
        )
    intrinsics = _real_array(misc[required[0]], (3, 3), required[0])
    camera_to_world = _real_array(misc[required[1]], (4, 4), required[1])
    near = float(_real_array(misc[required[2]], (), required[2]))
    far = float(_real_array(misc[required[3]], (), required[3]))
    # PyRep's native focal lengths are negative. Preserve them: its camera
    # backprojection uses the same inverse-K and absolute pose as our renderer.
    if (
        not np.allclose(intrinsics[2], [0.0, 0.0, 1.0], atol=1e-8, rtol=0)
        or intrinsics[0, 0] == 0
        or intrinsics[1, 1] == 0
        or abs(np.linalg.det(intrinsics)) <= 1e-12
    ):
        raise ValueError(f"{required[0]} must be an invertible pinhole camera matrix")
    rotation = camera_to_world[:3, :3]
    if (
        not np.allclose(camera_to_world[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4, rtol=0)
    ):
        raise ValueError(f"{required[1]} must be a rigid camera-to-world transform")
    if near < 0 or far <= near:
        raise ValueError(f"{prefix} clipping planes require 0 <= near < far")
    return intrinsics, camera_to_world, near, far


def _robot_state(
    observation, decision_step, decision_horizon, finger_position_limits_m
):
    required = ("gripper_pose", "gripper_open", "gripper_joint_positions")
    missing = [key for key in required if not hasattr(observation, key)]
    if missing:
        raise ValueError(f"Current RLBench observation lacks robot state: {missing}")
    pose = _real_array(observation.gripper_pose, (7,), "gripper_pose")
    quaternion = pose[3:]
    if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-4, rtol=0):
        raise ValueError("Current gripper_pose must contain a unit XYZW quaternion")
    rotation = Rotation.from_quat(quaternion).as_matrix()
    opened = float(
        _real_array(observation.gripper_open, (), "gripper_open", allow_bool=True)
    )
    if opened not in (0.0, 1.0):
        raise ValueError("Current gripper_open must be a scalar 0 or 1")
    fingers = _real_array(
        observation.gripper_joint_positions, (2,), "gripper_joint_positions"
    )
    # RVT/peract's extract_obs applies np.clip(..., 0., 0.04) to current
    # gripper readings. Apply the configured physical limits to our copy only;
    # no future action or label supplies any part of this state.
    fingers = np.clip(fingers, *finger_position_limits_m)
    return {
        "position_world": pose[:3].copy(),
        "rotation_world": rotation,
        "gripper_open": opened,
        "finger_positions": fingers,
        "decision_step": decision_step,
        "decision_horizon": decision_horizon,
    }


class RLBenchObservationReader:
    """Decode original RGB-D and measured robot state for a manifest entry.

    ``episode_dir`` is absolute or relative to ``workspace_root``. The required
    ``frame_index`` selects the recorded simulator observation; independently,
    ``policy_timestep`` and ``episode_length`` supply the policy decision clock.
    The latter must have horizon >= 2, as required by V04's proprio contract.

    Camera order is front, left_shoulder, right_shoulder, wrist. RGB is uint8
    HWC, depth is camera-Z in meters, and camera calibration remains in the
    original world frame. A bounded LRU caches only low-dimensional episodes;
    the selected frame's PNG files are decoded on each read.

    Current measured finger positions are clipped to the explicit
    ``finger_position_limits_m`` before packing robot_state, matching RVT's
    upstream current-observation preprocessing (default [0, 0.04] meters).
    This operates on copied readings and preserves the cached raw observation.
    """

    def __init__(
        self,
        scene_bounds,
        workspace_root,
        episode_cache_size=2,
        *,
        finger_position_limits_m=(0.0, 0.04),
    ):
        try:
            bounds = torch.as_tensor(scene_bounds).detach().cpu()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("scene_bounds must contain real numeric values") from exc
        if (
            bounds.shape not in ((6,), (2, 3))
            or bounds.is_complex()
            or bounds.dtype == torch.bool
        ):
            raise ValueError(
                "scene_bounds must contain real numbers with shape [6] or [2,3]"
            )
        bounds = bounds.to(dtype=torch.float32).reshape(2, 3)
        if not torch.isfinite(bounds).all() or torch.any(bounds[1] <= bounds[0]):
            raise ValueError(
                "scene_bounds must be finite with strictly positive widths"
            )
        try:
            self.workspace_root = Path(workspace_root).expanduser().resolve()
        except (TypeError, ValueError, OSError) as exc:
            raise ValueError("workspace_root must be a valid directory path") from exc
        if not self.workspace_root.is_dir():
            raise FileNotFoundError(self.workspace_root)
        self.scene_bounds = bounds.flatten().clone()
        self.episode_cache_size = _integer(
            episode_cache_size, "episode_cache_size", minimum=1
        )
        limits = _real_array(finger_position_limits_m, (2,), "finger_position_limits_m")
        if limits[0] < 0 or limits[1] <= limits[0]:
            raise ValueError("finger_position_limits_m requires 0 <= lower < upper")
        self.finger_position_limits_m = (float(limits[0]), float(limits[1]))
        self._episode_cache = OrderedDict()

    def _load_episode(self, episode_dir):
        if episode_dir in self._episode_cache:
            observations = self._episode_cache.pop(episode_dir)
            self._episode_cache[episode_dir] = observations
            return observations
        observations = _read_low_dim_episode(episode_dir / "low_dim_obs.pkl")
        self._episode_cache[episode_dir] = observations
        while len(self._episode_cache) > self.episode_cache_size:
            self._episode_cache.popitem(last=False)
        return observations

    def read(self, entry):
        """Return cameras, fixed scene_bounds and current robot_state only."""
        required = {"episode_dir", "frame_index", "policy_timestep", "episode_length"}
        if not isinstance(entry, dict) or not required.issubset(entry):
            raise ValueError(
                "RLBench entry requires episode_dir/frame_index/policy_timestep/episode_length"
            )
        episode_path = entry["episode_dir"]
        if not isinstance(episode_path, str) or not episode_path.strip():
            raise ValueError("episode_dir must be a nonempty string path")
        frame = _integer(entry["frame_index"], "frame_index")
        decision_step = _integer(entry["policy_timestep"], "policy_timestep")
        decision_horizon = _integer(
            entry["episode_length"], "episode_length", minimum=2
        )
        if decision_step >= decision_horizon:
            raise ValueError("policy_timestep must be smaller than episode_length")
        episode_dir = Path(episode_path).expanduser()
        if not episode_dir.is_absolute():
            episode_dir = self.workspace_root / episode_dir
        episode_dir = episode_dir.resolve()
        if not episode_dir.is_dir():
            raise FileNotFoundError(episode_dir)
        observations = self._load_episode(episode_dir)
        if frame >= len(observations):
            raise ValueError(
                f"frame_index {frame} is outside the recorded episode ({len(observations)} frames): {episode_dir}"
            )
        observation = observations[frame]
        if not hasattr(observation, "misc") or not isinstance(observation.misc, dict):
            raise ValueError(
                "Current RLBench observation requires its misc calibration dictionary"
            )
        state = _robot_state(
            observation, decision_step, decision_horizon, self.finger_position_limits_m
        )
        cameras = []
        for camera in CAMERAS:
            intrinsics, camera_to_world, near, far = _calibration(
                observation.misc, camera
            )
            rgb = _read_rgb_png(
                episode_dir / f"{camera}_rgb" / f"{frame}.png", f"{camera} RGB"
            )
            encoded_depth = _read_rgb_png(
                episode_dir / f"{camera}_depth" / f"{frame}.png",
                f"{camera} encoded depth",
            )
            if rgb.shape != encoded_depth.shape:
                raise ValueError(
                    f"{camera} RGB and encoded depth must have matching [H,W,3] shapes"
                )
            # RLBench backend.utils.image_to_float_array uses these RGB24
            # weights; rlbench.utils then maps normalized depth to meters.
            normalized_depth = (
                np.sum(encoded_depth * [65536, 256, 1], axis=2) / DEPTH_SCALE
            )
            depth = near + normalized_depth * (far - near)
            if not np.isfinite(depth).all():
                raise ValueError(f"{camera} decoded depth must contain finite meters")
            cameras.append(
                {
                    "rgb": rgb,
                    "depth": depth,
                    "intrinsics": intrinsics,
                    "camera_to_world": camera_to_world,
                    "depth_units": "meters",
                }
            )
        return {
            "cameras": cameras,
            "scene_bounds": self.scene_bounds.clone(),
            "robot_state": state,
        }
