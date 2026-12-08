"""Tensor representations and packing of scalar and matrix field coefficients."""

from dataclasses import dataclass

import torch


@dataclass
class TorchField:
    b: torch.Tensor  # [batch, region, 3, 3, 3, gripper]
    F: torch.Tensor  # [batch, region, 3, 3, 3, gripper, 3, 3]

    def numpy_field(self, batch: int, region: int):
        from .field import PoseField

        return PoseField(
            self.b[batch, region].detach().double().cpu().numpy(),
            self.F[batch, region].detach().double().cpu().numpy(),
        )


@dataclass
class CoarseOutput:
    field: TorchField


def pack_field(raw):
    """Explicit last-axis packing: 54 scalars, then 54 contiguous 3x3 matrices."""
    leading = raw.shape[:-1]
    if raw.shape[-1] != 540:
        raise ValueError("Expected 540 field coefficients per region")
    return TorchField(
        raw[..., :54].reshape(*leading, 3, 3, 3, 2),
        raw[..., 54:].reshape(*leading, 3, 3, 3, 2, 3, 3),
    )
