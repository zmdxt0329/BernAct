"""Frozen observed-only collision feature contract. No legacy imports or writes."""

import hashlib
import json
from pathlib import Path
import torch

from native_model.collision import FEATURE_KEYS, featurize

N_BASE = 11953
ROWS = 59765
SEED = 20260922
CONTRACT = dict(
    schema="collision_native_c0_meanmax_v1",
    dimension=2061,
    views=3,
    channels=128,
    order=[
        "big_mean_views_channels",
        "big_max_views_channels",
        "hand_mean_views_channels",
        "hand_max_views_channels",
        "language_eot512",
        "native_observed_proprio13",
    ],
    spatial_precision="float16_round_then_float32_pool",
    pool_device="cpu_for_bitwise_offline_online_reduction",
    spatial_center="original_native_c0_and_measured_EEF",
    proprio_coordinates="unaltered_native_FIELD_observed13_no_center_subtraction",
    labels="expert_demo[target_frame-1].ignore_collisions",
    history=False,
    actor="frozen_c1_epoch040",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def json_sha(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def record_label(record):
    m = record.get("source_metadata", record)
    k = m.get("target_frame", record.get("target_frame"))
    if (
        not isinstance(k, int)
        or k < 1
        or m.get("label_source", {}).get("ignore_collisions_frame") != k - 1
    ):
        raise ValueError("Expert target-frame-minus1 label provenance required")
    v = m.get("target", {}).get("ignore_collisions")
    if type(v) not in (int, bool) or v not in (0, 1):
        raise ValueError("Binary metadata target label required")
    return int(v)


def validate_records(records, *, n_base=N_BASE, expected_counts=(6072, 5881)):
    if len(records) != 5 * n_base:
        raise ValueError("Exact canonical plus four fixed variants required")
    seen = set()
    labels = []
    for i, r in enumerate(records):
        p = i % n_base
        v = i // n_base - 1
        uid = r.get("sample_id")
        if (
            r.get("row") != i
            or r.get("physical_index") != p
            or r.get("variant") != v
            or r.get("source_split", "train") != "train"
            or r.get("split") != ("train" if v == -1 else "train_aug")
            or not isinstance(uid, str)
            or not uid.startswith("train/")
            or uid in seen
        ):
            raise ValueError("Immutable TRAIN UID order/split/variant differs")
        seen.add(uid)
        label = record_label(r)
        if v >= 0 and (
            label != labels[p]
            or r.get("canonical_uid") != records[p].get("canonical_uid")
        ):
            raise ValueError("Rigid variant must retain canonical label/UID")
        labels.append(label)
    if expected_counts is not None and tuple(
        labels[:n_base].count(i) for i in (0, 1)
    ) != tuple(expected_counts):
        raise ValueError("Canonical label6072/5881 count differs")
    return labels


def fit_statistics(x, *, split):
    if split != "train":
        raise ValueError("Statistics must fit TRAIN rows only")
    x = x.double()
    if x.ndim != 2 or len(x) == 0 or not bool(torch.isfinite(x).all()):
        raise ValueError("Finite nonempty TRAIN features required")
    return dict(
        mean=x.mean(0).float(),
        std=x.std(0, unbiased=False).clamp_min(1e-6).float(),
        rows=len(x),
        split="train",
    )
