"""Two independent counterfactuals on one physical FP64 quadratic field.

No labels, expert scores, actions, normalization statistics or solver state enter
these transforms. Support compensation does not guarantee a peak at q: the
nonnegative Jensen gap may vary spatially.
"""

import numpy as np


def _physical(b, F):
    if not isinstance(b, np.ndarray) or not isinstance(F, np.ndarray):
        raise TypeError("physical numpy FP64 arrays required")
    if b.dtype != np.float64 or F.dtype != np.float64:
        raise TypeError(
            "physical FP64 required; no implicit standardization/conversion"
        )
    if b.shape != (3, 3, 3, 2) or F.shape != (3, 3, 3, 2, 3, 3):
        raise ValueError("single-record physical b/F exact shapes required")
    if not np.isfinite(b).all() or not np.isfinite(F).all():
        raise ValueError("finite physical coefficients required")


def support_center(b, F, constant=3.0):
    _physical(b, F)
    if (
        isinstance(constant, bool)
        or not np.isscalar(constant)
        or not np.isfinite(constant)
    ):
        raise ValueError("finite common scalar constant required")
    U, s, Vt = np.linalg.svd(F)
    h = (
        s[..., 0]
        + s[..., 1]
        + np.where(np.linalg.det(U @ Vt) < 0, -1.0, 1.0) * s[..., 2]
    )
    result = b - h + float(constant)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite compensated controls")
    return result, F.copy()


def freeze_F_at_q(b, F, q_local):
    _physical(b, F)
    q = np.asarray(q_local, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all() or np.any(np.abs(q) > 1):
        raise ValueError("q_local must be finite shape (3,) in [-1,1]")
    u = (q + 1) / 2
    basis = np.stack(((1 - u) ** 2, 2 * u * (1 - u), u**2), axis=1)
    at_q = np.einsum("i,j,k,ijkgmn->gmn", *basis, F)
    return b.copy(), np.broadcast_to(at_q, F.shape).copy()
