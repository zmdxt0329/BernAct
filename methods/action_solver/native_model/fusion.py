"""Native position-chart transport with the original legal-domain checks."""

import math

import numpy as np

GEOMETRY_SOURCE_SHA256 = (
    "23595fd1de0f9a385a89bf04b40079a4b1d9c33d7a54a3a05e4fa04cd94db8a5"
)


def change_chart(cnew, cold, qnew):
    if any(
        len(v) != 3 or not all(math.isfinite(x) for x in v) for v in (cnew, cold, qnew)
    ):
        raise ValueError("Finite3D newcenter/oldcenter/newq required")
    qold = [4 * (a - b) + q for a, b, q in zip(cnew, cold, qnew)]
    return dict(
        qP_old=qold,
        pP=[a + q / 4 for a, q in zip(cnew, qnew)],
        within_old_box=all(abs(q) <= 1 for q in qold),
    )


def transport_geometry(cold, cnew, qnew, qr):
    chart = change_chart(cnew, cold, qnew)
    qold = chart["qP_old"]
    d = [(p - r) / 4 for p, r in zip(qold, qr)]
    translated = [c + step for c, step in zip(cold, d)]
    if any(not math.isfinite(v) for v in translated):
        raise ValueError("Finite translated frame origin required")

    def domain(origin):
        return [[max(-1.0, 4 * (-1 - c)), min(1.0, 4 * (1 - c))] for c in origin]

    def cube(origin):
        return [[c - 0.25, c + 0.25] for c in origin]

    oldcube, newcube = cube(cold), cube(translated)
    olddomain, newdomain = domain(cold), domain(translated)
    return dict(
        qP_old=qold,
        pP=chart["pP"],
        qP_old_within_box=chart["within_old_box"],
        d=d,
        old_origin=list(cold),
        translated_origin=translated,
        old_cube=oldcube,
        new_cube=newcube,
        old_origin_legal=all(abs(c) <= 1 for c in cold),
        new_origin_legal=all(abs(c) <= 1 for c in translated),
        old_cube_inside=all(lo >= -1 and hi <= 1 for lo, hi in oldcube),
        new_cube_inside=all(lo >= -1 and hi <= 1 for lo, hi in newcube),
        old_local_domain=olddomain,
        new_local_domain=newdomain,
        transport_domain_identical=olddomain == newdomain,
    )


def same_array_bytes(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and left.tobytes(order="C") == right.tobytes(order="C")
    )


def _vector(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Finite 3D " + name + " required")
    return value


def plan_transport(old_origin, qR, baseline_peak_local, boxes, scale):
    """Geometry-only rule; no target, error, field coefficient or action output."""
    origin = _vector(old_origin, "old origin")
    q = _vector(qR, "original qR")
    peak = _vector(baseline_peak_local, "old complete peak")
    if (
        not isinstance(boxes, np.ndarray)
        or boxes.dtype != np.float64
        or boxes.shape != (1, 6)
        or not np.array_equal(
            boxes, np.array([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]], dtype=np.float64)
        )
        or isinstance(scale, (bool, np.bool_))
        or float(scale) != 4.0
    ):
        raise ValueError("Original single full root cube and native scale4 required")
    # CN's exact pure formula with cnew=cold, qnew=original qR, reference=old peak:
    # qold=qR; d=(qR-old_peak)/4. No C prediction or C state is loaded.
    native = transport_geometry(
        origin.tolist(), origin.tolist(), q.tolist(), peak.tolist()
    )
    old_domain = np.asarray(native["old_local_domain"], dtype=np.float64)
    if np.any(peak < old_domain[:, 0]) or np.any(peak > old_domain[:, 1]):
        raise ValueError(
            "Saved old complete peak must belong to its actual original local domain"
        )
    full = [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]
    reasons = []
    for key, reason in (
        ("old_origin_legal", "old_origin_outside_workspace"),
        ("new_origin_legal", "new_origin_outside_workspace"),
        ("old_cube_inside", "old_cube_outside_workspace"),
        ("new_cube_inside", "new_cube_outside_workspace"),
        ("transport_domain_identical", "local_domain_changed"),
    ):
        if not native[key]:
            reasons.append(reason)
    if native["old_local_domain"] != full:
        reasons.append("old_local_domain_not_full")
    if native["new_local_domain"] != full:
        reasons.append("new_local_domain_not_full")
    applied = not reasons
    candidate = np.asarray(native["translated_origin"], dtype=np.float64)
    actual = candidate.copy() if applied else origin.copy()
    requested = (q - peak) / 4.0
    effective = actual - origin
    return dict(
        schema="old_score_peak_to_own_qR_transport_v1",
        transport_applied=applied,
        fallback=not applied,
        fallback_reasons=reasons,
        rule="both entire cubes inside workspace AND identical full actual local domain; else original origin",
        old_origin=origin.tolist(),
        candidate_origin=candidate.tolist(),
        actual_origin=actual.tolist(),
        baseline_peak_local=peak.tolist(),
        qR=q.tolist(),
        requested_delta_global=requested.tolist(),
        effective_delta_global=effective.tolist(),
        requested_delta_mm=(requested * 500).tolist(),
        effective_delta_mm=(effective * 500).tolist(),
        old_peak_world=(origin + peak / 4).tolist(),
        desired_world_position=(origin + q / 4).tolist(),
        transported_old_peak_world=(actual + peak / 4).tolist(),
        desired_world_within_workspace=bool(np.all(np.abs(origin + q / 4) <= 1)),
        old_cube=native["old_cube"],
        candidate_cube=native["new_cube"],
        old_local_domain=native["old_local_domain"],
        candidate_local_domain=native["new_local_domain"],
        actual_local_domain=native["new_local_domain"]
        if applied
        else native["old_local_domain"],
        candidate_domain_identical=native["transport_domain_identical"],
        actual_local_domain_identical=True,
        full_domain_transport=applied,
        native_geometry_source_sha256=GEOMETRY_SOURCE_SHA256,
        labels_or_errors_used=False,
        equation="S_new(p,R,g)=S_old(p-effective_delta_global,R,g); same local function/argmax set",
        finite_solver_selection_preservation_assumed=False,
    )


def geometry_plan(cold, mix, baseline_peak, boxes, scale):
    import numpy as np

    geo = plan_transport(
        cold.astype(np.float64),
        np.asarray(mix["desired_local"], dtype=np.float64),
        baseline_peak,
        boxes,
        scale,
    )
    geo["desired_local"] = geo.pop("qR")
    geo["desired_source"] = "immutable qR_world + alpha*(qP_world-qR_world)"
    return geo
