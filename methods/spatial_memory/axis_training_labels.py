"""Native TRAIN Axis endpoints, Gaussian labels and support."""

import math
from .native_objectives import _native_heatmap


class TargetPreflightFailure(ValueError):
    pass


def endpoint_points(torch, p, R, centers, ell_n):
    if p.shape != (len(p), 3) or R.shape != (len(p), 3, 3) or centers.shape != p.shape:
        raise ValueError("Existing target_p/R and predicted centers shape mismatch")
    if p.dtype != torch.float64 or R.dtype != torch.float64:
        raise ValueError("Original float64 normalized target_p/R required")
    if not all(bool(torch.isfinite(v).all()) for v in (p, R, centers)):
        raise FloatingPointError("Nonfinite target pose or predicted center")
    eye = torch.eye(3, device=R.device, dtype=torch.float64)
    if bool(
        ((R.transpose(-1, -2) @ R - eye).abs().amax((-1, -2)) > 1e-8).any()
    ) or bool((torch.linalg.det(R) - 1).abs().gt(1e-8).any()):
        raise ValueError("Stored target_R must already be proper SO3; no projection")
    axes = R.transpose(-1, -2)
    signs = torch.tensor([1.0, -1.0], dtype=torch.float64, device=R.device)
    offsets = (axes[:, :, None, :] * signs[None, None, :, None] * ell_n).reshape(
        len(p), 6, 3
    )
    return 4 * (p[:, None, :] - centers.double()[:, None, :] + offsets)


def make_labels(torch, np, moment, p, R, centers, ell_n):
    points = endpoint_points(torch, p, R, centers, ell_n)
    pixels = moment.project_points(points.reshape(-1, 3).float())
    if pixels.shape != (len(p) * 6, 3, 2):
        raise ValueError("Exact original three-view projector required")
    h = _native_heatmap(
        pixels.reshape(-1, 2), (224, 224), sigma=1.5, thres_sigma_times=3
    )
    return (
        h.reshape(len(p), 6, 3, 224, 224).float(),
        pixels.reshape(len(p), 6, 3, 2),
        points,
    )


def inspect_labels(torch, labels, pixels):
    finite = bool(torch.isfinite(pixels).all()) and bool(torch.isfinite(labels).all())
    mass = labels.sum((-1, -2))
    positive = bool(torch.isfinite(mass).all()) and bool((mass > 0).all())
    inside = finite and bool(((pixels >= 4.5) & (pixels <= 218.5)).all())
    bad = (
        (~torch.isfinite(pixels).all(-1))
        | ((pixels < 4.5) | (pixels > 218.5)).any(-1)
        | (~torch.isfinite(mass))
        | (mass <= 0)
    )
    scalar = lambda value: float(value) if math.isfinite(float(value)) else None
    return dict(
        valid=finite and positive and inside,
        reason=None if finite and positive and inside else "finite_margin_or_mass",
        pixel_min=scalar(pixels.min()),
        pixel_max=scalar(pixels.max()),
        mass_min=scalar(mass.min()),
        mass_max=scalar(mass.max()),
        bad_endpoint_views=bad.nonzero().detach().cpu().tolist(),
    )
