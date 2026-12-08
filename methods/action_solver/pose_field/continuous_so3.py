"""Exact SO(3) trace maximizer with an implicit, double-differentiable VJP.

Forward agrees with the original SVD decoder.  SVD factors never participate
in backward; repeated singular values are allowed when the rotation is unique.
An ill-conditioned/nonunique optimum is rejected, never jittered or regularized.
"""

import torch


class DegenerateRotationError(RuntimeError):
    """The exact rotation derivative is undefined or below our curvature gate."""


def _skew(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *vector.shape[:-1], 3, 3
    )


def _vee(skew_matrix):
    return torch.stack(
        (skew_matrix[..., 2, 1], skew_matrix[..., 0, 2], skew_matrix[..., 1, 0]), -1
    )


def _curvature(field, rotation):
    body = rotation.transpose(-1, -2) @ field
    body = (body + body.transpose(-1, -2)) * 0.5
    trace = body.diagonal(dim1=-2, dim2=-1).sum(-1)
    identity = torch.eye(3, dtype=field.dtype, device=field.device)
    return trace[..., None, None] * identity - body


class _OptimalRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field):
        left, _, right_t = torch.linalg.svd(field, full_matrices=False)
        sign = torch.where(torch.linalg.det(left @ right_t) < 0, -1.0, 1.0)
        correction = torch.stack(
            (torch.ones_like(sign), torch.ones_like(sign), sign), -1
        )
        rotation = (left * correction[..., None, :]) @ right_t

        eigenvalues = torch.linalg.eigvalsh(_curvature(field, rotation))
        minimum, maximum = eigenvalues[..., 0], eigenvalues[..., -1]
        # Explicit numerical eligibility gate.  Rejecting a unique but nearly
        # degenerate input changes the domain, never the returned decoder value.
        relative_tolerance = max(1e-8, 64 * torch.finfo(field.dtype).eps)
        threshold = torch.maximum(
            maximum.abs() * relative_tolerance, torch.full_like(minimum, 1e-12)
        )
        invalid = minimum <= threshold
        if bool(invalid.any()):
            raise DegenerateRotationError(
                "SO(3) optimum has nonunique or unresolved curvature: "
                f"min={minimum[invalid].detach().cpu().tolist()}, "
                f"threshold={threshold[invalid].detach().cpu().tolist()}; "
                f"require lambda_min(K) > max(1e-12, {relative_tolerance:g} * lambda_max(K))"
            )

        # Saving the output, rather than a detached copy/intermediate SVD factor,
        # makes higher derivatives traverse this same implicit rotation map.
        ctx.save_for_backward(field, rotation)
        return rotation

    @staticmethod
    def backward(ctx, rotation_gradient):
        field, rotation = ctx.saved_tensors
        curvature = _curvature(field, rotation)
        body_gradient = rotation.transpose(-1, -2) @ rotation_gradient
        rhs = _vee(body_gradient - body_gradient.transpose(-1, -2))
        adjoint = torch.linalg.solve(curvature.transpose(-1, -2), rhs[..., None])[
            ..., 0
        ]
        return rotation @ _skew(adjoint)


def optimal_rotation(field):
    """Return argmax_R <field,R> for finite [...,3,3] float32/float64 tensors.

    K=tr(sym(R^T F)) I-sym(R^T F) must have lambda_min above the
    explicit absolute/relative curvature gate; otherwise raise
    DegenerateRotationError.  The input dtype is preserved; the isolated
    derivative verification uses float64.
    """
    if not isinstance(field, torch.Tensor) or field.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise TypeError("field must be a float32 or float64 Torch tensor")
    if (
        field.ndim < 2
        or field.shape[-2:] != (3, 3)
        or not bool(torch.isfinite(field).all())
    ):
        raise ValueError("field must be finite with trailing shape (3,3)")
    return _OptimalRotation.apply(field)


def support(field):
    """Exact support value, with first and second derivatives on the same domain."""
    return (field * optimal_rotation(field)).sum(dim=(-2, -1))
