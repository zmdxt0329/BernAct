"""Fixed observation-only projection and invertible nodal coordinates.

The native sampler is reused verbatim. Geometry/distance weights are FP32 even
under AMP; inverse Bernstein evaluation is CPU64 with a live autograd path.
"""

from pathlib import Path
import importlib.util
import torch

from bernact_paths import UPSTREAM

NATIVE_OPS = UPSTREAM / "RVT/rvt/libs/point-renderer/point_renderer/rvt_ops.py"
_spec = importlib.util.spec_from_file_location(
    "_node_reader_native_rvt_ops", NATIVE_OPS
)
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)

# Constant construction consumes no random numbers and is never a trainable.
_u = torch.tensor([1 / 16, 0.5, 15 / 16], dtype=torch.float64)
_E = torch.stack(((1 - _u).square(), 2 * _u * (1 - _u), _u.square()), dim=1)
_E_INV = torch.linalg.inv(_E)
_T_INV = torch.kron(torch.kron(_E_INV, _E_INV), _E_INV)
INVERSE_CONDITION2 = float(torch.linalg.cond(_T_INV))
INVERSE_OPERATOR_NORM2 = float(torch.linalg.matrix_norm(_T_INV, ord=2))


def node_xyz(*, device=None, dtype=torch.float32):
    axis = torch.tensor([-0.875, 0.0, 0.875], device=device, dtype=dtype)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(
        27, 3
    )


def project_feature_coordinates(points):
    """[...,3] big/hand local XYZ -> [...,view(top,front,right),XY]."""
    q = points.to(dtype=torch.float32)
    x, y, z = q.unbind(-1)
    return torch.stack(
        (
            torch.stack((8 * (x + 1), 8 * (1 - y)), -1),
            torch.stack((8 * (y + 1), 8 * (1 - z)), -1),
            torch.stack((8 * (1 - x), 8 * (1 - z)), -1),
        ),
        dim=-2,
    )


def sample_native(features, coordinates):
    """Native [N,C,H,W], [N,Q,2] -> FP32 values [N,Q,C], bool validity.

    Out-of-range queries have zero weight. Native safe integer indexing uses
    fmod internally; it does not clamp continuous queries onto the border.
    """
    coordinates = coordinates.to(device=features.device, dtype=torch.float32)
    valid = (
        (coordinates[..., 0] >= 0)
        & (coordinates[..., 0] <= features.shape[-1] - 1)
        & (coordinates[..., 1] >= 0)
        & (coordinates[..., 1] <= features.shape[-2] - 1)
    )
    sampled, _, _ = _native.select_feat_from_hm(coordinates, features)
    return sampled, valid


def sample_views(features, points):
    """[B,3,C,16,16], [B,27,3] -> [B,27,3,C], [B,27,3]."""
    B, V, C, H, W = features.shape
    coordinates = (
        project_feature_coordinates(points).permute(0, 2, 1, 3).reshape(B * V, 27, 2)
    )
    sampled, valid = sample_native(features.reshape(B * V, C, H, W), coordinates)
    return sampled.reshape(B, V, 27, C).permute(0, 2, 1, 3).to(
        dtype=features.dtype
    ), valid.reshape(B, V, 27).permute(0, 2, 1)


def nodes_to_raw540(values):
    """[B,27,20] STANDARDIZED point values -> original packed coefficients.

    First two values are b_g; then F_g row-major. This is not nodal MSE or a
    restriction to a pose manifold: the linear map is bijective on all540.
    """
    if values.ndim != 3 or values.shape[1:] != (27, 20):
        raise ValueError("Require [B,27,20] standardized polynomial point values")
    v = values.to(device="cpu", dtype=torch.float64).reshape(-1, 3, 3, 3, 20)
    z = torch.einsum("ia,nabcg->nibcg", _E_INV, v)
    z = torch.einsum("jb,nibcg->nijcg", _E_INV, z)
    z = torch.einsum("kc,nijcg->nijkg", _E_INV, z)
    return torch.cat(
        (z[..., :2].reshape(len(v), 54), z[..., 2:].reshape(len(v), 486)), dim=-1
    )
