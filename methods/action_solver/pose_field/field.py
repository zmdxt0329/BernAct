from dataclasses import dataclass
import numpy as np
from . import bernstein
from .rotation import best_rotation


@dataclass(frozen=True)
class PoseField:
    b: np.ndarray
    F: np.ndarray

    def __post_init__(self):
        b, F = (
            np.array(self.b, dtype=np.float64, copy=True),
            np.array(self.F, dtype=np.float64, copy=True),
        )
        if b.shape != (3, 3, 3, 2) or F.shape != (3, 3, 3, 2, 3, 3):
            raise ValueError("expected b=(3,3,3,2), F=(3,3,3,2,3,3)")
        if not np.isfinite(b).all() or not np.isfinite(F).all():
            raise ValueError("field coefficients must be finite")
        b.setflags(write=False)
        F.setflags(write=False)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "F", F)

    def interpolate(self, u):
        return bernstein.evaluate(self.b, u), bernstein.evaluate(self.F, u)

    def evaluate(self, u, g, R):
        if g not in (0, 1):
            raise ValueError("gripper must be 0 or 1")
        R = np.asarray(R, dtype=np.float64)
        if (
            R.shape != (3, 3)
            or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-9, rtol=0)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-9, rtol=0)
        ):
            raise ValueError("rotation must belong to SO(3)")
        b, F = self.interpolate(u)
        score = float(b[g] + np.sum(F[g] * R))
        if not np.isfinite(score):
            raise FloatingPointError("nonfinite candidate score")
        return score

    def best_at(self, u):
        b, F = self.interpolate(u)
        h, R = best_rotation(F)
        scores = b + h
        g = int(np.argmax(scores))
        return float(scores[g]), R[g], g

    def restrict(self, lo, hi):
        return PoseField(
            bernstein.restrict(self.b, lo, hi), bernstein.restrict(self.F, lo, hi)
        )

    def subdivide(self, axes=(0, 1, 2)):
        bs, Fs = bernstein.subdivide(self.b, axes), bernstein.subdivide(self.F, axes)
        return [(lo, hi, PoseField(b, ff[2])) for (lo, hi, b), ff in zip(bs, Fs)]
