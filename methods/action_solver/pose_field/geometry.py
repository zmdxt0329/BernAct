from dataclasses import dataclass
import numpy as np
from .field import PoseField


@dataclass(frozen=True)
class Cell:
    id: str
    lo: np.ndarray
    hi: np.ndarray
    coarse: PoseField
    upper_closed: object = (True, True, True)

    def __post_init__(self):
        lo, hi = np.array(self.lo, float), np.array(self.hi, float)
        closed = np.array(self.upper_closed, dtype=bool)
        if (
            lo.shape != (3,)
            or hi.shape != (3,)
            or closed.shape != (3,)
            or not np.isfinite(lo).all()
            or not np.isfinite(hi).all()
            or not np.all(hi > lo)
        ):
            raise ValueError("invalid cell bounds or closure flags")
        for name, x in [("lo", lo), ("hi", hi), ("upper_closed", closed)]:
            x.setflags(write=False)
            object.__setattr__(self, name, x)

    def contains(self, p):
        p = np.asarray(p, float)
        return p.shape == (3,) and bool(
            np.all(p >= self.lo)
            & np.all(np.where(self.upper_closed, p <= self.hi, p < self.hi))
        )

    def to_local(self, p):
        return (np.asarray(p, float) - self.lo) / (self.hi - self.lo)

    def to_world(self, u):
        return self.lo + np.asarray(u, float) * (self.hi - self.lo)


def validate_partition(cells):
    if len({c.id for c in cells}) != len(cells):
        raise ValueError("cell ids must be unique")
    # Arbitrary disjoint union is supported. Coverage of a desired external Ω is
    # a caller obligation; domain_cells constructs the fixed root partition.
    for i, a in enumerate(cells):
        for b in cells[i + 1 :]:
            lower = np.maximum(a.lo, b.lo)
            upper = np.minimum(a.hi, b.hi)
            if np.any(lower > upper):
                continue
            if np.all(lower < upper):
                raise ValueError("root cell interiors overlap")
            # A contact belongs to both only if both cells own every contact axis.
            p = (lower + upper) / 2
            if a.contains(p) and b.contains(p):
                raise ValueError("shared root boundary must have unique ownership")
