from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Candidate:
    p: np.ndarray
    R: np.ndarray
    g: int
    score: float
    cell_id: str

    def __post_init__(self):
        for name in ("p", "R"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def as_dict(self):
        return {
            "p": self.p.tolist(),
            "R": self.R.tolist(),
            "g": self.g,
            "score": self.score,
            "cell_id": self.cell_id,
        }
