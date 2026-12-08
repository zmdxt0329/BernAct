"""ROOT-only tensor geometry; module import itself uses only stdlib."""


def spectrum_unknown(singular_values, negative_det):
    a, b, c = singular_values
    if a <= 1e-6:
        return "sigma1_too_small"
    if b / a <= 1e-6:
        return "rank_below_two"
    if negative_det and abs(b - c) / a <= 1e-6:
        return "negative_det_near_tied_minimum"
    return None


def target_only_logits(torch, heatmaps):
    """Finite target-only log bridge, never modifies original CE targets."""
    h = heatmaps.detach().double()
    if not bool(torch.isfinite(h).all()) or bool((h < 0).any()):
        raise FloatingPointError("Finite nonnegative target heatmaps required")
    mass = h.sum((-1, -2), keepdim=True)
    if not bool(torch.isfinite(mass).all()) or bool((mass <= 0).any()):
        raise FloatingPointError("Positive finite target mass required")
    # Clamp only an unused log argument at H==0, never a label/probability/pixel.
    log_arg = torch.where(h > 0, h, torch.ones_like(h))
    logits = torch.where(h > 0, log_arg.log(), torch.full_like(h, -1000000000.0))
    probability = logits.flatten(-2).softmax(-1).reshape_as(h)
    reference = h / mass
    difference = (probability - reference).abs()
    error = float(difference.max())
    zero = ~(h > 0)
    zero_error = float(probability[zero].abs().max()) if bool(zero.any()) else 0.0
    if error > 1e-12 or zero_error > 1e-12:
        raise FloatingPointError(
            "Target-only finite logit bridge violates rtol0/atol1e-12 support probability"
        )
    return logits, dict(
        absolute_tolerance=1e-12,
        relative_tolerance=0,
        maximum_probability_error=error,
        maximum_zero_support_probability=zero_error,
        exact_zero_support_equal=bool((probability[zero] == 0).all()),
        zero_logit=-1000000000.0,
        CE_targets_modified=False,
    )


def proper_rotation(torch, points, ell_n):
    diagnostics = dict(status="unknown", reason=None)
    if (
        tuple(points.shape) != (6, 3)
        or points.dtype != torch.float64
        or not bool(torch.isfinite(points).all())
    ):
        diagnostics["reason"] = "nonfinite_or_invalid_endpoint_shape"
        return None, diagnostics
    differences = points[::2] - points[1::2]
    midpoints = (points[::2] + points[1::2]) / 2
    D = (differences / (8 * ell_n)).transpose(0, 1)
    diagnostics.update(
        axis_difference_lengths=differences.square().sum(-1).sqrt().tolist(),
        axis_midpoints=midpoints.tolist(),
        common_midpoint=midpoints.mean(0).tolist(),
        common_midpoint_residual_norms=(midpoints - midpoints.mean(0))
        .square()
        .sum(-1)
        .sqrt()
        .tolist(),
        D=D.tolist(),
    )
    try:
        U, s, Vh = torch.linalg.svd(D, full_matrices=False)
        if not bool(torch.isfinite(s).all()):
            raise FloatingPointError("Nonfinite SVD spectrum")
        values = s.tolist()
        det = float(torch.linalg.det(U @ Vh))
        negative = det < 0
        diagnostics.update(singular_values=values, det_UVt=det, negative_det=negative)
        reason = spectrum_unknown(values, negative)
        if reason is not None:
            diagnostics["reason"] = reason
            return None, diagnostics
        correction = torch.eye(3, device=D.device, dtype=torch.float64)
        correction[2, 2] = det
        R = U @ correction @ Vh
        orth = float(
            (R.T @ R - torch.eye(3, device=R.device, dtype=torch.float64)).abs().max()
        )
        det_R = float(torch.linalg.det(R))
        diagnostics.update(orthogonality_maxabs=orth, det_R=det_R)
        if not bool(torch.isfinite(R).all()) or orth > 1e-8 or abs(det_R - 1) > 1e-8:
            diagnostics["reason"] = "invalid_proper_SO3"
            return None, diagnostics
        diagnostics.update(status="complete", reason=None)
        return R, diagnostics
    except Exception as error:
        diagnostics.update(
            reason="SVD_or_proper_rotation_error",
            error_type=type(error).__name__,
            error=str(error),
        )
        return None, diagnostics


def decode_endpoints(torch, moment, logits, ell_n):
    if logits.ndim != 5 or tuple(logits.shape[1:]) != (6, 3, 224, 224):
        raise ValueError("Require endpoint logits[B,6,3,224,224]")
    # Full original finite guard + FP64 softmax/product expectation. No helper
    # substitution, new moment/camera instance, cube/grid search or argmax.
    points, moment_diagnostics = moment(logits.reshape(-1, 3, 224, 224))
    points = points.reshape(len(logits), 6, 3).detach().cpu().double()
    rotations = []
    records = []
    for row in points:
        R, diagnostics = proper_rotation(torch, row, ell_n)
        rotations.append(R)
        records.append(diagnostics)
    observed = {
        key: value.detach().cpu().tolist() for key, value in moment_diagnostics.items()
    }
    return points, rotations, dict(rows=records, moment=observed)
