"""Process-local inference overlay. Not thread-safe; install in each worker.

S2 uses padded float64 estimates, not interval certificates. S1 adds at most
32 L-BFGS-B iterations per gripper near an owned face (distance <= 1e-5).
For changed positions replay uses a fixed position: this is inference-only and
is not equivalent to the native unrolled position/action training gradient.
"""

from contextlib import contextmanager
from functools import partial
import numpy as np
import torch
from scipy.optimize import minimize

from pose_field import bernstein, regional_search as R
from pose_field.rotation import best_rotation
from pose_field.continuous_decoder import (
    Refinement,
    reduced_score,
    refine_barrier_positions,
)
from pose_field.continuous_so3 import DegenerateRotationError


def _derivative(c, i, j, width):
    return (
        np.diff(np.diff(c, axis=i) * 2 / width[i], axis=j)
        * (1 if i == j else 2)
        / width[j]
    )


def _taylor(b, F, lo, hi, anchor):
    width = hi - lo
    if (
        not np.isfinite(b).all()
        or not np.isfinite(F).all()
        or not np.isfinite(width).all()
        or np.any(width <= 0)
    ):
        return np.inf
    center = bernstein.evaluate(F, np.full(3, 0.5))
    _, rotation = best_rotation(center)
    singular = np.linalg.svd(center, compute_uv=False)
    mu = singular[1] + (1 if np.linalg.det(center) >= 0 else -1) * singular[2]
    delta = np.max(np.linalg.norm(F - center, axis=(-2, -1)))
    if delta >= singular[2] or mu <= 2 * delta:
        return np.inf
    scalar = b + np.einsum("ijkab,ab->ijk", F, rotation)
    mid = np.zeros((3, 3))
    rad = np.zeros((3, 3))
    fn = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            d = _derivative(scalar, i, j, width)
            low, high = np.min(d), np.max(d)
            mid[i, j] = mid[j, i] = (low + high) / 2
            rad[i, j] = rad[j, i] = (high - low) / 2
            fn[i, j] = fn[j, i] = np.max(
                np.linalg.norm(_derivative(F, i, j, width), axis=(-2, -1))
            )
    jac = sum(
        np.max(np.linalg.norm(np.diff(F, axis=i) * 2 / width[i], axis=(-2, -1))) ** 2
        for i in range(3)
    )
    curvature = (
        np.linalg.eigvalsh(mid)[-1]
        + np.max(rad.sum(axis=1))
        + min(2 * np.sqrt(2), 4 * delta / mu) * np.linalg.eigvalsh(fn)[-1]
        + 2 * jac / (mu - 2 * delta)
    )
    curvature = np.nextafter(
        curvature + 4096 * np.finfo(float).eps * max(1, abs(curvature)), np.inf
    )
    anchor = np.clip(anchor, lo, hi)
    local = (anchor - lo) / width
    # Exact derivatives in the restricted coefficient coordinates.
    value_b = bernstein.evaluate(b, local)
    value_F = bernstein.evaluate(F, local)
    _, rot = best_rotation(value_F)
    value = value_b + np.sum(value_F * rot)
    gradient = np.empty(3)
    for i in range(3):
        db = np.diff(b, axis=i) * 2 / width[i]
        df = np.diff(F, axis=i) * 2 / width[i]
        # degree-one on differentiated axis, degree-two elsewhere
        bases = [
            np.array([1 - x, x])
            if k == i
            else np.array([(1 - x) ** 2, 2 * x * (1 - x), x * x])
            for k, x in enumerate(local)
        ]
        weights = np.einsum("i,j,k->ijk", *bases)
        gradient[i] = np.sum(weights * db) + np.sum(
            np.einsum("ijk,ijkab->ab", weights, df) * rot
        )
    dmin = lo - anchor
    dmax = hi - anchor
    if curvature < 0:
        d = np.clip(-gradient / curvature, dmin, dmax)
    else:
        d = np.where(
            gradient * dmin + 0.5 * curvature * dmin * dmin
            >= gradient * dmax + 0.5 * curvature * dmax * dmax,
            dmin,
            dmax,
        )
    upper = float(value + np.sum(gradient * d + 0.5 * curvature * d * d))
    if not np.isfinite(upper):
        return np.inf
    return np.nextafter(
        upper + 8192 * np.finfo(float).eps * max(1, abs(value), abs(upper)), np.inf
    )


@contextmanager
def install_solver_policy(policy="native", event_sink=None):
    """Install native, s1, s2, or combined until context exit, including errors.

    Bindings are process-global, so concurrent threads and nested contexts are
    unsupported. Call inside the worker before regional search/replay.
    """
    if policy not in ("native", "s1", "s2", "combined"):
        raise ValueError("Unknown solver policy")

    def emit(kind, **data):
        if event_sink is not None:
            event_sink(dict(kind=kind, **data))

    originals = {
        name: getattr(R, name)
        for name in (
            "node_objective_upper",
            "refine_barrier_positions",
            "_refine_seed",
            "solve_root",
            "replay_result",
            "_split_axis",
        )
    }
    if policy == "native":
        yield
        return
    try:
        if policy in ("s2", "combined"):

            def upper(coefficients, lower, upper, tau, *, tangent_anchor=None):
                native = originals["node_objective_upper"](
                    coefficients, lower, upper, tau, tangent_anchor=tangent_anchor
                )
                if tau != 0:
                    return native
                lo = np.asarray(lower)
                hi = np.asarray(upper)
                anchor = (
                    (lo + hi) / 2
                    if tangent_anchor is None
                    else np.asarray(tangent_anchor)
                )
                try:
                    if anchor.shape != (3,) or not np.isfinite(anchor).all():
                        return native
                    candidates = [
                        _taylor(
                            coefficients.b[..., g],
                            coefficients.F[..., g, :, :],
                            lo,
                            hi,
                            anchor,
                        )
                        for g in range(2)
                    ]
                    new = max(candidates)
                    result = min(native, new) if np.isfinite(new) else native
                    emit(
                        "upper",
                        native=float(native),
                        upper=float(result),
                        fallback=not np.isfinite(new),
                    )
                    return result
                except (
                    ValueError,
                    FloatingPointError,
                    np.linalg.LinAlgError,
                    OverflowError,
                ):
                    emit("upper_fallback")
                    return native

            R.node_objective_upper = upper
        if policy in ("s1", "combined"):
            R.refine_barrier_positions = partial(
                refine_barrier_positions, zero_barrier_diagonal=True
            )

            def split(node, tau, anchor):
                if tau != 0:
                    return originals["_split_axis"](node, tau, anchor)
                # Original split formula with its tau-zero terms evaluated as zero.
                values = node.coefficients.b + R.support(node.coefficients.F)
                return int(
                    np.argmax(
                        [
                            float(np.max(np.abs(np.diff(values, axis=i))))
                            + 1e-3
                            * float(
                                np.max(
                                    np.linalg.norm(
                                        np.diff(node.coefficients.F, axis=i),
                                        axis=(-2, -1),
                                    )
                                )
                            )
                            for i in range(3)
                        ]
                    )
                )

            R._split_axis = split

            def refine(cell, tensor_field, seed, config, *, differentiable):
                result = originals["_refine_seed"](
                    cell, tensor_field, seed, config, differentiable=differentiable
                )
                if config.tau != 0:
                    return result
                b, F = tensor_field
                lo, hi = R.safe_root_bounds(cell)
                positions = []
                changed = []
                for g in range(2):
                    bg = b[..., g].detach().unsqueeze(0)
                    fg = F[..., g, :, :].detach().unsqueeze(0)

                    def objective(x):
                        with torch.enable_grad():
                            u = torch.tensor(
                                x, dtype=b.dtype, requires_grad=True
                            ).reshape(1, 3)
                            score, _ = reduced_score(bg, fg, u)
                            grad = torch.autograd.grad(score.sum(), u)[0]
                        return -float(score.detach()[0]), -grad.detach().numpy()[
                            0
                        ].astype(float)

                    start = result.u[g].detach().numpy().copy()
                    if np.min(np.minimum(start - lo, hi - start)) > 1e-5:
                        positions.append(start)
                        changed.append(False)
                        continue
                    original = start.copy()
                    try:
                        opt = minimize(
                            objective,
                            start,
                            jac=True,
                            method="L-BFGS-B",
                            bounds=list(zip(lo, hi)),
                            options={
                                "maxiter": 32,
                                "maxls": 20,
                                "ftol": 1e-15,
                                "gtol": 0,
                            },
                        )
                        candidate = np.asarray(opt.x)
                        score = -float(opt.fun)
                        valid = (
                            np.isfinite(candidate).all()
                            and np.isfinite(score)
                            and np.all(candidate >= lo)
                            and np.all(candidate <= hi)
                            and cell.contains(cell.to_world(candidate))
                        )
                        if valid and score >= float(result.score[g].detach()):
                            start = candidate.copy()
                    except (
                        ValueError,
                        FloatingPointError,
                        np.linalg.LinAlgError,
                        DegenerateRotationError,
                    ):
                        pass
                    positions.append(start)
                    changed.append(not np.array_equal(start, original))
                if not any(changed):
                    return result
                u = torch.stack(
                    [
                        torch.as_tensor(positions[g], dtype=b.dtype, device=b.device)
                        if changed[g]
                        else result.u[g]
                        for g in range(2)
                    ]
                )
                try:
                    scores, rotation = reduced_score(
                        b.movedim(-1, 0), F.movedim(-3, 0), u
                    )
                except DegenerateRotationError:
                    return result
                rot = rotation.detach().numpy()
                if (
                    not np.isfinite(rot).all()
                    or np.max(np.abs(rot @ rot.transpose(0, 2, 1) - np.eye(3))) > 1e-8
                    or np.any(np.linalg.det(rot) < 1 - 1e-8)
                ):
                    return result
                if not differentiable:
                    u, rotation, scores = u.detach(), rotation.detach(), scores.detach()
                history = list(result.scores)
                history[-1] = scores.detach().clone()
                emit(
                    "polish",
                    improved=bool(torch.any(scores.detach() > result.score.detach())),
                )
                return Refinement(
                    u,
                    rotation,
                    scores,
                    result.accepted_steps,
                    result.backtracks,
                    result.failed,
                    history,
                    result.decisions,
                )

            R._refine_seed = refine

            def solve_root(*args, **kwargs):
                config = R.RegionalSearchConfig.from_value(
                    args[2] if len(args) > 2 else kwargs.get("config")
                )
                if config.tau == 0:
                    kwargs["initial_refinement"] = None
                return originals["solve_root"](*args, **kwargs)

            def replay(*args, **kwargs):
                config = R.RegionalSearchConfig.from_value(
                    args[3] if len(args) > 3 else kwargs.get("config")
                )
                if config.tau == 0:
                    kwargs["initial_refinements"] = None
                return originals["replay_result"](*args, **kwargs)

            R.solve_root = solve_root
            R.replay_result = replay
        yield
    finally:
        for name, value in originals.items():
            setattr(R, name, value)
