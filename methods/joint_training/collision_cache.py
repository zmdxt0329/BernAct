"""Write and validate the pooled BernAct TRAIN collision feature cache."""

import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .collision_features import CONTRACT, N_BASE, json_sha, sha


class CacheWriter:
    def __init__(self, path, rows, *, actor, sources, dimension=2061):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.rows = rows
        self.actor = actor
        self.sources = sources
        self.offset = 0
        self.began = time.monotonic()
        self.dimension = dimension
        self.x = np.lib.format.open_memmap(
            self.path / "features.npy.partial",
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), dimension),
        )
        self.y = np.lib.format.open_memmap(
            self.path / "labels.npy.partial",
            mode="w+",
            dtype=np.int64,
            shape=(len(rows),),
        )

    def append(self, x, labels):
        n = len(x)
        if (
            tuple(x.shape) != (n, self.dimension)
            or n != len(labels)
            or self.offset + n > len(self.rows)
            or not bool(torch.isfinite(x).all())
            or any(v not in (0, 1) for v in labels)
        ):
            raise ValueError("Aligned finite cache rows/binary labels required")
        self.x[self.offset : self.offset + n] = x.detach().cpu().numpy()
        self.y[self.offset : self.offset + n] = labels
        self.offset += n
        self.x.flush()
        self.y.flush()
        (self.path / "progress.json").write_text(
            json.dumps(
                dict(
                    rows=self.offset,
                    total_rows=len(self.rows),
                    seconds=time.monotonic() - self.began,
                )
            )
            + "\n"
        )

    def finish(self):
        if self.offset != len(self.rows):
            raise ValueError("All original rows required before publishing cache")
        self.x.flush()
        self.y.flush()
        for name in ("features.npy", "labels.npy"):
            os.replace(self.path / (name + ".partial"), self.path / name)
        rows = [dict(sample_id=r["sample_id"], task=r["task"]) for r in self.rows]
        (self.path / "rows.json").write_text(json.dumps(rows) + "\n")
        m = dict(
            schema="collision_observed_feature_cache_v1",
            contract=CONTRACT,
            dimension=self.dimension,
            split="train",
            rows=len(rows),
            actor=self.actor,
            sources=self.sources,
            uid_order_sha256=json_sha([r["sample_id"] for r in rows]),
            tasks=[r["task"] for r in rows],
            canonical_rows=N_BASE,
            official_val=None,
            backend=None,
            feature_dtype="float32",
            label_dtype="int64",
            label_counts=[int((self.y == i).sum()) for i in (0, 1)],
            artifacts={
                n: sha(self.path / n)
                for n in ("features.npy", "labels.npy", "rows.json")
            },
            seconds=time.monotonic() - self.began,
            feature_bytes=int(self.x.nbytes),
            target_entered_encoder=False,
            actor_forward_calls=0,
        )
        temporary = self.path / "manifest.json.partial"
        temporary.write_text(json.dumps(m, indent=2) + "\n")
        os.replace(temporary, self.path / "manifest.json")
        return m


def load_cache(path, *, expected_rows):
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    if m["contract"] != CONTRACT or m["split"] != "train" or m["rows"] != expected_rows:
        raise ValueError("Cache contract/split/full row count differs")
    if (
        set(m["artifacts"]) != {"features.npy", "labels.npy", "rows.json"}
        or m["dimension"] != 2061
        or m.get("feature_dtype") != "float32"
        or m.get("label_dtype") != "int64"
    ):
        raise ValueError("Exact production cache artifacts/dimension/dtypes required")
    for name, digest in m["artifacts"].items():
        if sha(path / name) != digest:
            raise ValueError("Cache artifact bytes changed: " + name)
    rows = json.loads((path / "rows.json").read_text())
    uids = [r["sample_id"] for r in rows]
    if (
        len(rows) != m["rows"]
        or len(set(uids)) != len(rows)
        or any(not uid.startswith("train/") for uid in uids)
        or json_sha(uids) != m["uid_order_sha256"]
        or [r["task"] for r in rows] != m["tasks"]
    ):
        raise ValueError("Cache UID order/task/split differs")
    xa = np.load(path / "features.npy", allow_pickle=False)
    ya = np.load(path / "labels.npy", allow_pickle=False)
    if (
        xa.dtype != np.dtype("float32")
        or ya.dtype != np.dtype("int64")
        or not np.isfinite(xa).all()
    ):
        raise ValueError("Cache payload dtype/nonfinite features differ")
    x = torch.from_numpy(xa.copy())
    y = torch.from_numpy(ya.copy())
    if (
        x.shape != (m["rows"], m["dimension"])
        or y.shape != (m["rows"],)
        or [int((y == i).sum()) for i in (0, 1)] != m["label_counts"]
        or not bool(((y == 0) | (y == 1)).all())
    ):
        raise ValueError("Cache tensor layout/labels differ")
    return x, y, m
