"""Detached coarse-centered geometry and fixed affine coefficient statistics."""

import hashlib
import json
from pathlib import Path

from bernact_paths import MEMORY, relative_reference


NORMALIZATION_SOURCE = MEMORY / "training_recipe/normalization.json"
NORMALIZATION_SHA256 = (
    "a836d67c129310c9730f2fcd487ce972149729d70f99b26a888d105b8d405d58"
)


def contract():
    return dict(
        schema="e45_FIELD_c1_native_chart_original_objective_v1",
        field_origin="same_step_GLOBAL_native_detached_c1",
        frame_scale=4.0,
        field_features="original_frozen_eval_MVT2_c1_not_LOCAL_LoRA",
        hand_crop="original_measured_EEF_scale4_unchanged",
        hand_coordinates="original_FIELD_relative_to_its_current_c1_origin",
        target_frame="c1_dynamic",
        target_local="4*(p_star-c1)",
        qR_global="c1+qR/4",
        qP_global="c1+qP/4",
        separate_qR_qP=True,
        axis_center="same_step_detached_c1+qR/4",
        axis_target="original_4*(p_star-cAxis)_plus_minus_0.24_R",
        axis_head="original_native10_no_context_FiLM",
        normalization_reference_frame="c0_legacy_fixed",
        normalization_reference_sha256=NORMALIZATION_SHA256,
        normalization_policy="fixed_original_affine_K_lambdas_no_refit",
        diagnostic_target_statistics_update_objective=False,
        collision_features="immutable_original_frozen_c0_EEF_2061",
        loss_reduction="sum_native_per_sample_over_valid_micro_rows_then_divide_by_component_valid_logical_count",
    )


def json_sha(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def fuse_positions(cold, cnew, qR, qP):
    import numpy as np

    for center in (cold, cnew):
        if (
            center.shape != (3,)
            or center.dtype != np.float32
            or not np.isfinite(center).all()
        ):
            raise ValueError("Native/learned coarse center must retain exact FP32 bits")
    for query in (qR, qP):
        if (
            query.shape != (3,)
            or query.dtype != np.float64
            or not np.isfinite(query).all()
        ):
            raise ValueError("Separate qR/qP must retain finite FP64")
    changed = cold.tobytes() != cnew.tobytes()
    alpha = 1.0 if changed else 0.5
    origin = cnew.astype(np.float64)
    pr = origin + qR / 4.0
    pp = origin + qP / 4.0
    desired = pr + alpha * (pp - pr)
    return dict(
        coarse_center_changed=changed,
        alpha=alpha,
        qR_world=pr.tolist(),
        qP_world=pp.tolist(),
        desired_world=desired.tolist(),
        desired_local=(4.0 * (desired - origin)).tolist(),
        coarse_bit_comparison="native c0 vs learned c1 FP32 bytes; original alpha rule",
        FIELD_origin="learned c1",
        LOCAL_origin="learned c1",
        uses_GT_or_error_or_variation=False,
    )


def reference_statistics():
    """Return exact old numeric values plus explicit new-frame metadata."""
    raw = NORMALIZATION_SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != NORMALIZATION_SHA256:
        raise ValueError("Original fixed normalization source changed")
    value = json.loads(raw)
    value["field_c1_contract"] = contract()
    value["normalization_reference"] = dict(
        path=relative_reference(NORMALIZATION_SOURCE.resolve()),
        sha256=NORMALIZATION_SHA256,
        canonical_rows=11920,
        canonical_rows_excluded=33,
        refitted=False,
    )
    return value


def matches_reference_statistics(value):
    expected = reference_statistics()
    if not isinstance(value, dict):
        return False
    recorded = value.get("normalization_reference")
    if not isinstance(recorded, dict) or not isinstance(recorded.get("path"), str):
        return False
    if recorded.get("sha256") != NORMALIZATION_SHA256:
        return False
    reference = dict(recorded, path=expected["normalization_reference"]["path"])
    return json_sha(dict(value, normalization_reference=reference)) == json_sha(
        expected
    )


def fixed_statistics(destination):
    """Keep every numerical normalization value from the exact old best run."""
    value = reference_statistics()
    path = Path(destination)
    if path.exists():
        saved = json.loads(path.read_text())
        if not matches_reference_statistics(saved):
            raise ValueError("Existing fixed normalization differs")
        return saved
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    return value
