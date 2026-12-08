"""Analytic maximization of one trace over SO(3), using float64 SVD."""

import numpy as np


def best_rotation(F):
    F = np.asarray(F, dtype=np.float64)
    if F.shape[-2:] != (3, 3) or not np.isfinite(F).all():
        raise ValueError("F must be finite with trailing shape (3,3)")
    P, s, Qt = np.linalg.svd(F)
    d = np.linalg.det(P @ Qt)
    sign = np.where(d < 0, -1.0, 1.0)
    correction = np.ones_like(s)
    correction[..., 2] = sign
    R = (P * correction[..., None, :]) @ Qt
    h = s[..., 0] + s[..., 1] + sign * s[..., 2]
    if not np.isfinite(h).all() or not np.isfinite(R).all():
        raise FloatingPointError("nonfinite rotation solution")
    if not np.allclose(
        np.swapaxes(R, -1, -2) @ R, np.eye(3), rtol=0, atol=1e-10
    ) or not np.allclose(np.linalg.det(R), 1, rtol=0, atol=1e-10):
        raise FloatingPointError("SVD did not produce a valid SO(3) rotation")
    return h, R


def support(F):
    return best_rotation(F)[0]
