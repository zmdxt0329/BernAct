"""Quadratic tensor Bernstein evaluation and de Casteljau restrictions."""

from itertools import product
import numpy as np


def basis(u):
    u = np.asarray(u, dtype=np.float64)
    if not np.isfinite(u).all() or np.any(u < 0) or np.any(u > 1):
        raise ValueError("Bernstein coordinates must be finite and in [0,1]")
    return np.stack(((1 - u) ** 2, 2 * u * (1 - u), u**2), axis=-1)


def tensor_weights(u):
    u = np.asarray(u, dtype=np.float64)
    if u.shape != (3,):
        raise ValueError("position must have shape (3,)")
    b = basis(u)
    return np.einsum("i,j,k->ijk", b[0], b[1], b[2])


def evaluate(coefficients, u):
    c = np.asarray(coefficients, dtype=np.float64)
    if c.shape[:3] != (3, 3, 3) or not np.isfinite(c).all():
        raise ValueError("coefficients must be finite with leading shape (3,3,3)")
    return np.tensordot(tensor_weights(u), c, axes=3)


def split_axis(coefficients, axis, t=0.5):
    if axis not in (0, 1, 2) or not 0 < t < 1:
        raise ValueError("axis must be 0,1,2 and 0<t<1")
    c = np.moveaxis(np.asarray(coefficients, dtype=np.float64), axis, 0)
    if c.shape[0] != 3 or not np.isfinite(c).all():
        raise ValueError("expected finite quadratic coefficients")
    d0 = (1 - t) * c[0] + t * c[1]
    d1 = (1 - t) * c[1] + t * c[2]
    mid = (1 - t) * d0 + t * d1
    return (
        np.moveaxis(np.stack((c[0], d0, mid)), 0, axis),
        np.moveaxis(np.stack((mid, d1, c[2])), 0, axis),
    )


def restrict(coefficients, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.all((0 <= lo) & (lo < hi) & (hi <= 1))
    ):
        raise ValueError("restriction must be a nonempty subbox of [0,1]^3")
    c = np.array(coefficients, dtype=np.float64, copy=True)
    for axis in range(3):
        if hi[axis] < 1:
            c = split_axis(c, axis, hi[axis])[0]
        if lo[axis] > 0:
            c = split_axis(c, axis, lo[axis] / hi[axis])[1]
    return c


def subdivide(coefficients, axes=(0, 1, 2)):
    axes = tuple(axes)
    if not axes or len(set(axes)) != len(axes) or any(a not in (0, 1, 2) for a in axes):
        raise ValueError("axes must be a nonempty subset of (0,1,2)")
    nodes = [(np.zeros(3), np.ones(3), np.asarray(coefficients, dtype=np.float64))]
    for axis in axes:
        children = []
        for lo, hi, c in nodes:
            left, right = split_axis(c, axis)
            mid = (lo[axis] + hi[axis]) / 2
            lhi, rlo = hi.copy(), lo.copy()
            lhi[axis], rlo[axis] = mid, mid
            children.extend(((lo.copy(), lhi, left), (rlo, hi.copy(), right)))
        nodes = children
    return nodes
