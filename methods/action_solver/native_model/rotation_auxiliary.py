"""Live same-forward rotation classification and position-only language FiLM.

No renderer, encoder, action prediction, or target is used by these modules.
Native labels load only the original standalone augmentation utility.
"""

from pathlib import Path
import importlib.util
import warnings

import torch
from torch import nn
from scipy.spatial.transform import Rotation

ARMS = ("rotation_aux", "rotation_aux_language")
AUXILIARY_SEED = 20261033
LANGUAGE_SEED = 20261034
AUXILIARY_K = 0.0007880086374630178
AUXILIARY_ELEMENTS = 900824
LANGUAGE_ELEMENTS = 198144
from bernact_paths import UPSTREAM

NATIVE_LABEL_SOURCE = UPSTREAM / "RVT/rvt/mvt/aug_utils.py"
SOURCE_DEPENDENCIES = (NATIVE_LABEL_SOURCE,)
_spec = importlib.util.spec_from_file_location(
    "_rotation_aux_readonly_native_aug_utils", NATIVE_LABEL_SOURCE
)
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)


class RotationAuxiliary(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.LayerNorm(1536), nn.Linear(1536, 512), nn.SiLU(), nn.Linear(512, 216)
        )
        nn.init.normal_(self[-1].weight, std=0.01)
        nn.init.zeros_(self[-1].bias)

    def forward(self, hidden):
        if (
            hidden.ndim != 3
            or tuple(hidden.shape[1:]) != (27, 1536)
            or len(hidden) == 0
        ):
            raise ValueError("Require live F hidden[B,27,1536]")
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("Nonfinite F hidden")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return super().forward(hidden.float()).reshape(len(hidden), 27, 3, 72)


class PositionLanguageAdapter(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.LayerNorm(512), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 256)
        )
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, language_eot):
        if (
            language_eot.ndim != 2
            or language_eot.shape[1] != 512
            or len(language_eot) == 0
        ):
            raise ValueError("Require actual cached CLIP language_eot[B,512]")
        if not bool(torch.isfinite(language_eot).all()):
            raise ValueError("Nonfinite cached language_eot")
        with torch.autocast(device_type=language_eot.device.type, enabled=False):
            return super().forward(language_eot.float())


def attach_auxiliary_modules(head, auxiliary_arm):
    """Append only new named modules; each private CPU RNG restores caller state."""
    if auxiliary_arm not in ARMS:
        raise ValueError("Unknown auxiliary arm: " + str(auxiliary_arm))
    if hasattr(head, "rotation_auxiliary") or hasattr(
        head, "position_language_adapter"
    ):
        raise ValueError("Auxiliary modules already installed")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(AUXILIARY_SEED)
        head.rotation_auxiliary = RotationAuxiliary()
    if auxiliary_arm == "rotation_aux_language":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(LANGUAGE_SEED)
            head.position_language_adapter = PositionLanguageAdapter()


def run_auxiliary_forward(head, original_forward, frozen_features, auxiliary_arm):
    """Execute the complete original forward once, then classify its live h.

    Temporary hooks exist only during that call, including exception paths.
    FiLM replaces solely the position head's input; the frozen cache and all
    original readout/rotation inputs keep their original objects and values.
    """
    if auxiliary_arm not in ARMS:
        raise ValueError("Unknown auxiliary arm: " + str(auxiliary_arm))
    if not isinstance(head.F_head[-2], nn.SiLU):
        raise ValueError("Require original final F SiLU before its output Linear")
    captured = []
    handles = []
    position_calls = 0

    def capture(module, args, output):
        captured.append(output)  # Live object, never detach/interpolate/recompute.

    conditioning = None
    if auxiliary_arm == "rotation_aux_language":
        if frozen_features is None or "language_eot" not in frozen_features:
            raise ValueError("Language arm requires actual cached language_eot")
        language = frozen_features["language_eot"]
        if not isinstance(language, torch.Tensor):
            raise ValueError("language_eot must be a Tensor[B,512]")
        conditioning = head.position_language_adapter(language)

    def condition_position(module, args):
        nonlocal position_calls
        position_calls += 1
        if position_calls != 1:
            raise RuntimeError("Original position_heatmap must be called exactly once")
        if not args or not isinstance(args[0], torch.Tensor):
            raise ValueError("Require position head big tensor as first argument")
        big = args[0]
        if (
            big.ndim != 5
            or tuple(big.shape[1:]) != (3, 128, 16, 16)
            or len(big) != len(conditioning)
        ):
            raise ValueError(
                "Require aligned position input[B,3,128,16,16] and language_eot"
            )
        if big.device != conditioning.device:
            raise ValueError(
                "Position input and language conditioning must share device"
            )
        with torch.autocast(device_type=big.device.type, enabled=False):
            gamma, beta = conditioning.chunk(2, dim=-1)
            conditioned = (
                big.float() * (1 + gamma[:, None, :, None, None])
                + beta[:, None, :, None, None]
            )
        return (conditioned, *args[1:])

    try:
        handles.append(head.F_head[-2].register_forward_hook(capture))
        if conditioning is not None:
            handles.append(
                head.position_heatmap.register_forward_pre_hook(condition_position)
            )
        result = original_forward()
    finally:
        for handle in reversed(handles):
            handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Original final F SiLU must be called exactly once")
    if conditioning is not None and position_calls != 1:
        raise RuntimeError("Original position_heatmap must be called exactly once")
    hidden = captured[0]
    if torch.is_grad_enabled() and not hidden.requires_grad:
        raise RuntimeError("Auxiliary F hidden lost its live training gradient")
    logits = head.rotation_auxiliary(hidden)
    if conditioning is not None and len(conditioning) != len(logits):
        raise ValueError("Language and F batch sizes differ")
    if not hasattr(result, "geometry_context"):
        raise ValueError("Original forward must return same-forward geometry_context")
    result.geometry_context.update(
        auxiliary_arm=auxiliary_arm, rotation_auxiliary_logits=logits
    )
    if conditioning is not None:
        result.geometry_context["position_language_conditioning"] = (
            "real_cached_clip_EOT"
        )
    return result


@torch.no_grad()
def euler_bin_labels(matrices):
    """Native XYZW->xyz->default sensitive_gimble_fix->round->wrap, 5 degrees."""
    R = torch.as_tensor(matrices).detach().to(device="cpu", dtype=torch.float64)
    if (
        R.ndim != 3
        or tuple(R.shape[1:]) != (3, 3)
        or len(R) == 0
        or not bool(torch.isfinite(R).all())
    ):
        raise ValueError("Require finite expert R[B,3,3]")
    quaternion_xyzw = Rotation.from_matrix(R.numpy()).as_quat()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Gimbal lock detected.*", category=UserWarning
        )
        labels = _native.quaternion_to_discrete_euler(quaternion_xyzw, 5)
    return torch.as_tensor(labels, dtype=torch.long)
