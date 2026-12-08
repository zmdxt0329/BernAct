"""Axis reliability overlay for the E45 predictor.

The .50 span threshold is exploratory and has not been TEST validated. The
native Axis query and support compensation still run; only the extra all-F
left product can be bypassed, before both unmodified full solves.
"""

from contextlib import contextmanager
import hashlib
import math

import numpy as np

_THRESHOLD = 0.50
_MARKER = "_e45_axis_policy_decision"


def _geometry(context):
    ends = np.asarray(context["endpoints_crop"], dtype=np.float64)
    ell, scale = float(context["ell_n"]), float(context["input_scale"])
    expected = 2.0 * ell * scale
    if (
        ends.shape != (6, 3)
        or not np.isfinite(ends).all()
        or not math.isfinite(ell)
        or not math.isfinite(scale)
        or ell <= 0
        or scale <= 0
        or not math.isfinite(expected)
        or expected <= 0
    ):
        raise ValueError("invalid endpoints or expected span")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        differences = ends[::2] - ends[1::2]
        spans = np.linalg.norm(differences, axis=1)
        ratios = spans / expected
        matrix = (differences / expected).T
        singular = np.linalg.svd(matrix, compute_uv=False)
        midpoint = (ends[::2] + ends[1::2]) / 2.0
        midpoint_residual = np.linalg.norm(midpoint - midpoint.mean(axis=0), axis=1)
        midpoint_offset = np.linalg.norm(midpoint.mean(axis=0))
        # Undefined angles for zero-length axes are explicitly null.
        unit = np.divide(
            differences,
            spans[:, None],
            out=np.zeros_like(differences),
            where=spans[:, None] > 0,
        )
        cosines = unit @ unit.T
    if not all(
        np.isfinite(x).all() for x in (spans, ratios, singular, midpoint_residual)
    ) or not math.isfinite(midpoint_offset):
        raise ValueError("nonfinite derived geometry")
    pair_cosines = [
        float(cosines[i, j]) if spans[i] > 0 and spans[j] > 0 else None
        for i, j in ((0, 1), (0, 2), (1, 2))
    ]
    rotations = {}
    for name in ("R_old", "R_axis", "Dextra"):
        rotation = np.asarray(context[name], dtype=np.float64)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("invalid rotation geometry: " + name)
        rotations[name + "_orthogonality_maxabs"] = float(
            np.max(np.abs(rotation.T @ rotation - np.eye(3)))
        )
        rotations[name + "_det"] = float(np.linalg.det(rotation))
    return dict(
        **rotations,
        expected_span_crop=expected,
        spans_crop=spans.tolist(),
        span_ratios=ratios.tolist(),
        min_span_ratio=float(min(ratios)),
        normalized_axis_matrix=matrix.tolist(),
        singular_values=singular.tolist(),
        axis_pair_cosines=pair_cosines,
        midpoint_residual_crop=midpoint_residual.tolist(),
        midpoint_offset_crop=float(midpoint_offset),
        midpoint_residual_mm=(midpoint_residual * (500.0 / scale)).tolist(),
        midpoint_offset_mm=float(midpoint_offset * (500.0 / scale)),
    )


@contextmanager
def install_axis_policy(predictor, policy="baseline", event_sink=None):
    """Wrap the predictor's Axis operations and restore them on exit.

    policy is 'baseline' or 'span_backoff'. Event sink receives one geometry
    decision per completed native Axis query. Invalid geometry retains native
    behavior; native exceptions and SO(3) validation are never suppressed.
    """
    if policy not in ("baseline", "span_backoff"):
        raise ValueError("unknown Axis policy")
    if event_sink is not None and not callable(event_sink):
        raise TypeError("event_sink must be callable")
    if policy == "baseline":
        yield
        return
    old_query = predictor.axis_rotation_at_query
    old_correct = predictor.correct_physical_field
    if getattr(old_query, "_e45_axis_overlay", False) or getattr(
        old_correct, "_e45_axis_overlay", False
    ):
        raise RuntimeError("Axis policy already installed in this predictor scope")

    def query(*args, **kwargs):
        original = old_query(*args, **kwargs)
        try:
            geometry = _geometry(original)
            decision = (
                "skip_extra_left_rotation"
                if geometry["min_span_ratio"] < _THRESHOLD
                else "native_rotation"
            )
            reason = None
        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            geometry, decision, reason = None, "native_invalid_geometry", str(exc)
        record = dict(
            stage="axis_reliability_decision",
            policy="span_backoff",
            threshold=_THRESHOLD,
            threshold_status="exploratory_not_TEST_validated",
            decision=decision,
            geometry=geometry,
            invalid_reason=reason,
            labels_or_GT_used=False,
            decision_point="after_axis_query_before_support_center",
            source="current_model_predicted_axis_endpoints",
        )
        context = dict(original)
        if _MARKER in context:
            raise ValueError("native context contains reserved Axis overlay marker")
        context[_MARKER] = record
        if event_sink is not None:
            event_sink(record.copy())
        return context

    def correct(np_module, context, b, F, bc, Fc):
        # Preserve every native input check and raw/SC receipt. Compute the native
        # correction first even when it will be discarded, so invalid Dextra is
        # rejected exactly as native. No source coefficient is mutated.
        original = dict(context)
        record = original.pop(_MARKER)
        result, receipt = old_correct(np_module, original, b, F, bc, Fc)
        if record["decision"] == "skip_extra_left_rotation":
            result = Fc.copy()
            receipt["solve_F_sha256"] = hashlib.sha256(result.tobytes()).hexdigest()
            receipt["all54_same_left_rotation"] = False
        receipt["axis_reliability"] = record
        return result, receipt

    query._e45_axis_overlay = True
    correct._e45_axis_overlay = True
    predictor.axis_rotation_at_query, predictor.correct_physical_field = query, correct
    try:
        yield
    finally:
        predictor.axis_rotation_at_query, predictor.correct_physical_field = (
            old_query,
            old_correct,
        )
