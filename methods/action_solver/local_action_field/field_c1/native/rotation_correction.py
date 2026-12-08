"""Calibrate field coefficients with the rotation decoded from six endpoints."""

import hashlib
import json


class AxisRotationUnknown(RuntimeError):
    """Selected existing decoder returned unknown; never a solver-cap fallback."""


def axis_rotation_at_query(
    predictor, fields, c0, points, colors, proprio, language_features
):
    """Same prefix cloud/context; raw R0 first, then one targetA4 and Axis decode."""
    torch, np = predictor.torch, predictor.np
    qhat = fields.standardized_source_fields.geometry_context["qhat"]
    if tuple(qhat.shape) != (1, 3) or qhat.dtype != torch.float64:
        raise ValueError("Same original predicted Float64 local4x qhat required")
    if (
        tuple(proprio.shape) != (1, 13)
        or tuple(language_features.shape) != (1, 77, 512)
        or language_features.dtype != torch.float32
    ):
        raise ValueError("Same prefix legal13D/full77FP32 context required")
    # Reference is the final RAW physical field, before SC3 and both solves.
    Rold, gref = predictor.rotation_pointwise(fields.final.b, fields.final.F, qhat)
    Rold = Rold[0].detach().cpu().double().numpy().copy()
    gref = int(gref[0])
    if gref not in (0, 1):
        raise ValueError("Original raw-score query gripper must be0/1")
    require_so3(np, Rold, "R_old_raw_at_same_qhat")
    center = predictor.axis_inputs.center_from_old_query(torch, c0, qhat)
    counters = {
        "target_evaluation_render_calls": {"A": 0},
        "target_evaluation_encoder_calls": {"A": 0},
    }
    inputs = dict(
        points=points,
        colors=colors,
        proprio=proprio[0],
        language_features=language_features[0],
    )
    big = predictor.axis_inputs.render_A4(
        torch, predictor, inputs, center, counters, "evaluation"
    )
    if counters != {
        "target_evaluation_render_calls": {"A": 1},
        "target_evaluation_encoder_calls": {"A": 1},
    }:
        raise ValueError("Exactly one additional A4 render/encoder required")
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        logits = predictor.rotation_model(big.to(predictor.device).float())
        if (
            tuple(logits.shape) != (1, 6, 3, 224, 224)
            or logits.dtype != torch.float32
            or not bool(torch.isfinite(logits).all())
        ):
            raise ValueError("Axis FP32 six-endpoint logits required")
        endpoints, rotations, decoder = predictor.axis_geometry.decode_endpoints(
            torch, predictor.field.position_moment, logits, 0.06
        )
    if len(rotations) != 1 or rotations[0] is None:
        predictor.event_sink(
            dict(
                stage="axis_rotation_unknown",
                qhat=qhat[0].tolist(),
                decoder=decoder,
                solver_calls=0,
                action_submitted=False,
                old_R_or_GT_fallback=False,
            )
        )
        raise AxisRotationUnknown(
            "Existing six-endpoint decoder unknown: "
            + json.dumps(decoder, allow_nan=False)
        )
    Raxis = rotations[0].detach().cpu().double().numpy().copy()
    require_so3(np, Raxis, "R_axis")
    Dextra = Raxis @ Rold.T
    validity = require_so3(np, Dextra, "Dextra")
    return dict(
        Dextra=Dextra,
        R_old=Rold,
        R_axis=Raxis,
        g_ref=gref,
        qhat=qhat[0].detach().cpu().double().tolist(),
        target_center_fp32=center[0].detach().cpu().tolist(),
        reference="final_physical_raw_b_plus_SO3_support_before_SC3",
        same_qhat=True,
        field_input="same_step_native_c1_big_hand",
        input_scale=4,
        decoder=decoder,
        endpoints_crop=endpoints[0].tolist(),
        ell_world_m=0.03,
        ell_n=0.06,
        same_existing_position_moment=True,
        logits_shape=list(logits.shape),
        extra_A4_render_calls=1,
        extra_A4_encoder_calls=1,
        extra_PROJECT_CURRENT_calls=0,
        extra_CLIP_calls=0,
        extra_FIELD_calls=0,
        extra_original_prefix_calls=0,
        new_geometry_or_encoder_instances=0,
        axis_head_forward_calls=1,
        endpoint_count=6,
        hand_or_c1_used_for_axis=True,
        target_only_bridge_used=False,
        SO3_validity=validity,
        no_teacher_forcing=True,
        checkpoint=predictor.rotation_checkpoint_receipt,
    )


def require_so3(np, value, name):
    if (
        not isinstance(value, np.ndarray)
        or value.shape != (3, 3)
        or value.dtype != np.float64
        or not np.isfinite(value).all()
    ):
        raise ValueError("Finite physical Float64 SO3 required: " + name)
    orth = float(np.max(np.abs(value.T @ value - np.eye(3, dtype=np.float64))))
    determinant = float(np.linalg.det(value))
    if (
        not np.isfinite(orth)
        or not np.isfinite(determinant)
        or orth > 1e-8
        or abs(determinant - 1.0) > 1e-8
    ):
        raise ValueError("Predeclared SO3 validity gate failed: " + name)
    return dict(orthogonality_maxabs=orth, determinant=determinant)


def broadcast_left(np, Dextra, Fc0):
    if (
        not isinstance(Fc0, np.ndarray)
        or Fc0.dtype != np.float64
        or Fc0.shape != (3, 3, 3, 2, 3, 3)
    ):
        raise ValueError("All54 physical Float64 F controls required")
    result = np.ascontiguousarray(np.matmul(Dextra, Fc0), dtype=np.float64)
    if (
        result.shape != Fc0.shape
        or result.dtype != np.float64
        or not np.isfinite(result).all()
    ):
        raise ValueError("Finite whole-field left-product required")
    return result


def correct_physical_field(np, context, b, F, bc, Fc0):
    before = tuple(x.tobytes() for x in (b, F, bc, Fc0))
    if (
        b.dtype != np.float64
        or bc.dtype != np.float64
        or b.shape != (3, 3, 3, 2)
        or bc.shape != b.shape
    ):
        raise ValueError("Original physical b/SC3 arrays required")
    if F.dtype != np.float64 or F.shape != Fc0.shape or F.tobytes() != Fc0.tobytes():
        raise ValueError("Original SC3 F copy must remain exact")
    Dextra = context["Dextra"]
    require_so3(np, Dextra, "Dextra")
    Fsolve = broadcast_left(np, Dextra, Fc0)
    if tuple(x.tobytes() for x in (b, F, bc, Fc0)) != before:
        raise ValueError("Correction mutated raw b/F or original SC3 b/F copy")
    receipt = {
        key: value
        for key, value in context.items()
        if key not in ("Dextra", "R_old", "R_axis")
    }
    receipt.update(
        Dextra=Dextra.tolist(),
        R_old=context["R_old"].tolist(),
        R_axis=context["R_axis"].tolist(),
        raw_b_sha256=hashlib.sha256(before[0]).hexdigest(),
        raw_F_sha256=hashlib.sha256(before[1]).hexdigest(),
        original_SC3_b_sha256=hashlib.sha256(before[2]).hexdigest(),
        original_SC3_F_sha256=hashlib.sha256(before[3]).hexdigest(),
        solve_F_sha256=hashlib.sha256(Fsolve.tobytes()).hexdigest(),
        all54_same_left_rotation=True,
        SC3_calls=1,
        fixed_field_support_invariant_theory_only=True,
        finite_budget_or_success_equivalence_claim=False,
        final_cert_R_equals_R_axis_claim=False,
        labels_or_GT_used=False,
    )
    return Fsolve, receipt
