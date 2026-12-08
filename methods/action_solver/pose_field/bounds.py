"""Practical float64 bounds; NOT outward-rounded interval certificates."""

import numpy as np
from .rotation import support


def _guarded_max(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite upper bound")
    v = float(np.max(values))
    # Protect ordinary rounding, without claiming a rigorous SVD error enclosure.
    return float(
        np.nextafter(
            v + 256 * np.finfo(np.float64).eps * max(1, float(np.max(np.abs(values)))),
            np.inf,
        )
    )


def bound_seen(field):
    return _guarded_max(field.b + support(field.F))


def bound_final_initial(final, *, depth=3, tau=0.05, lower=None, upper=None):
    """Finite de Casteljau H upper using an already generated actual final.

    This is not an envelope for an ungenerated fine field. The barrier remains
    in original root coordinates, including on workspace intersections.
    """
    return _bound_initial(
        (final.b, final.F), depth=depth, tau=tau, lower=lower, upper=upper
    )


def _bound_initial(coefficients, *, depth, tau, lower, upper):
    from .bernstein import restrict, split_axis

    if type(depth) is not int or not 0 <= depth <= 16:
        raise ValueError("initial_bound_depth must be an integer in [0,16]")
    if isinstance(tau, bool) or not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    lo = np.zeros(3) if lower is None else np.asarray(lower, dtype=np.float64)
    hi = np.ones(3) if upper is None else np.asarray(upper, dtype=np.float64)
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
    ):
        raise ValueError("initial bound domain must have finite shape3")
    if np.any(lo >= hi):
        return -np.inf
    if np.any(lo < 0) or np.any(hi > 1):
        raise ValueError("initial bound domain must belong to original root")
    if np.any(lo != 0) or np.any(hi != 1):
        coefficients = tuple(restrict(c, lo, hi) for c in coefficients)
    stack = [(coefficients, lo.copy(), hi.copy(), 0)]
    maximum = -np.inf
    while stack:
        values, node_lo, node_hi, level = stack.pop()
        b, F = values
        if level == depth:
            raw = b + support(F)
            raw = _guarded_max(raw)
            correction = 0.0
            if tau:
                middle = np.minimum(np.maximum(0.5, node_lo), node_hi)
                correction = float(tau * np.log(4 * middle * (1 - middle)).sum())
            padding = 512 * np.finfo(np.float64).eps * (1 + abs(raw) + abs(correction))
            maximum = max(
                maximum, float(np.nextafter(raw + correction + padding, np.inf))
            )
            continue
        axis = level % 3
        split = [split_axis(c, axis) for c in values]
        midpoint = (node_lo[axis] + node_hi[axis]) * 0.5
        left_hi, right_lo = node_hi.copy(), node_lo.copy()
        left_hi[axis], right_lo[axis] = midpoint, midpoint
        stack.append(
            (tuple(pair[1] for pair in split), right_lo, node_hi.copy(), level + 1)
        )
        stack.append(
            (tuple(pair[0] for pair in split), node_lo.copy(), left_hi, level + 1)
        )
    return maximum
