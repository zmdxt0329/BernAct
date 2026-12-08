"""V04 tensor Bernstein evaluation and validated analytic-SO(3) refinement."""

from dataclasses import dataclass
import math
import torch
from .continuous_so3 import optimal_rotation


@dataclass
class Refinement:
    u: torch.Tensor
    rotation: torch.Tensor
    score: torch.Tensor
    accepted_steps: torch.Tensor
    backtracks: torch.Tensor
    failed: torch.Tensor
    scores: list
    decisions: tuple = ()


def interpolate(b, F, u):
    """Evaluate exactly the tensor-product degree-2 Bernstein field."""
    basis = torch.stack(((1 - u).square(), 2 * u * (1 - u), u.square()), -1)
    weights = torch.einsum("ni,nj,nk->nijk", basis[:, 0], basis[:, 1], basis[:, 2])
    return ((weights * b).sum((1, 2, 3)), torch.einsum("nijk,nijkab->nab", weights, F))


def reduced_score(b, F, u):
    scalar, matrix = interpolate(b, F, u)
    rotation = optimal_rotation(matrix)
    return scalar + (matrix * rotation).sum((-1, -2)), rotation


def barrier_value(u):
    """Root-normalized log barrier; caller must supply 0<u<1, without clipping."""
    return (math.log(4.0) + u.log() + torch.log1p(-u)).sum(-1)


def barrier_score(b, F, u, tau):
    original, rotation = reduced_score(b, F, u)
    if tau == 0:
        return original, rotation
    return original + tau * barrier_value(u), rotation


def refine_barrier_positions(
    b,
    F,
    *,
    initial=None,
    lower=None,
    upper=None,
    steps=16,
    step_size=1.0,
    tau=0.05,
    max_backtracks=24,
    shrink=0.5,
    armijo=1e-4,
    gradient_tol=1e-8,
    displacement_tol=1e-10,
    seed_inset=1e-3,
    fraction_to_boundary=0.95,
    roundoff_factor=64.0,
    differentiable=True,
    zero_barrier_diagonal=False,
):
    """Return Refinement with score/history equal to H (equal to S if tau=0).

    Shapes match refine_positions: b [N,3,3,3], F [N,3,3,3,3,3]. Default bounds
    are the closed unit root; the returned point is strictly inside supplied
    bounds and hence the root. Exact/near-endpoint seeds are explicitly inset.

    Direct u direction is grad(H)/(1+diag(-tau*Hessian(barrier))). This positive
    preconditioner limits barrier stiffness near faces; it is part of both
    forward and backward. Smooth per-axis fraction-to-boundary limits followed by
    scalar Armijo backtracking maintain strict feasibility and monotone H.
    One axis nearing its face does not force other axes' first trial to zero.
    With zero_barrier_diagonal, a zero-weight barrier supplies an exact zero
    diagonal. The budget rescue uses this to avoid multiplying zero by infinity.
    A zero convergence tolerance disables that stopping criterion.
    If predicted gain is no larger than float rounding allowance, the forward
    Armijo comparison permits roundoff_factor*eps*max(1,|H|,|H_trial|). Thus H
    is monotone within that stated tolerance, not necessarily bitwise monotone.
    No tanh, projected endpoint, altered rotation solution, or fake derivative.
    """
    if (
        b.ndim != 4
        or b.shape[1:] != (3, 3, 3)
        or F.shape != (*b.shape, 3, 3)
        or len(b) == 0
    ):
        raise ValueError("Expected nonempty b [N,3,3,3], F [N,3,3,3,3,3]")
    if (
        b.dtype != F.dtype
        or b.device != F.device
        or not b.is_floating_point()
        or not bool(torch.isfinite(b).all())
        or not bool(torch.isfinite(F).all())
    ):
        raise ValueError("Finite fields must share floating dtype/device")
    if (
        not isinstance(tau, (int, float))
        or isinstance(tau, bool)
        or not math.isfinite(tau)
        or tau < 0
        or type(steps) is not int
        or steps < 1
        or type(max_backtracks) is not int
        or max_backtracks < 1
        or not math.isfinite(step_size)
        or step_size <= 0
        or not 0 < shrink < 1
        or not 0 < armijo < 1
        or not 0 < seed_inset < 0.5
        or not 0 < fraction_to_boundary < 1
        or not math.isfinite(gradient_tol)
        or not math.isfinite(displacement_tol)
        or gradient_tol < 0
        or displacement_tol < 0
        or not math.isfinite(roundoff_factor)
        or roundoff_factor < 0
    ):
        raise ValueError("Invalid nonnegative barrier/refinement settings")
    shape = (len(b), 3)
    lo = (
        torch.zeros(shape, dtype=b.dtype, device=b.device)
        if lower is None
        else torch.as_tensor(lower, dtype=b.dtype, device=b.device).expand(shape)
    )
    hi = (
        torch.ones(shape, dtype=b.dtype, device=b.device)
        if upper is None
        else torch.as_tensor(upper, dtype=b.dtype, device=b.device).expand(shape)
    )
    if (
        not bool(torch.isfinite(lo).all())
        or not bool(torch.isfinite(hi).all())
        or bool((lo < 0).any())
        or bool((hi > 1).any())
        or bool((lo >= hi).any())
    ):
        raise ValueError("Bounds must increase inside the unit root")
    u = (
        (lo + hi) / 2
        if initial is None
        else torch.as_tensor(initial, dtype=b.dtype, device=b.device)
    )
    if (
        u.shape != shape
        or not bool(torch.isfinite(u).all())
        or bool((u < lo).any())
        or bool((u > hi).any())
    ):
        raise ValueError("Initial positions must belong to the supplied box")
    relative = ((u - lo) / (hi - lo)).clamp(seed_inset, 1 - seed_inset)
    u = lo + (hi - lo) * relative
    if not bool(((u > lo) & (u < hi)).all()):
        raise ValueError("Supplied bounds have no representable strictly inset seed")
    if not differentiable:
        b, F = b.detach(), F.detach()
    active = torch.ones(len(b), dtype=torch.bool, device=b.device)
    counts = torch.zeros(len(b), dtype=torch.long, device=b.device)
    backtracks = counts.clone()
    failed = torch.zeros_like(active)
    history = []
    decisions = []
    with torch.enable_grad():
        if not u.requires_grad:
            u = u.clone().requires_grad_(True)
        for _ in range(steps):
            active_before = active.clone()
            backtracks_before = backtracks.clone()
            if not differentiable:
                u = u.detach().requires_grad_(True)
            score, _ = barrier_score(b, F, u, tau)
            if not bool(torch.isfinite(score).all()):
                raise FloatingPointError("Nonfinite current barrier objective")
            if not history:
                history.append(score.detach().clone())
            gradient = torch.autograd.grad(score.sum(), u, create_graph=differentiable)[
                0
            ]
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError("Nonfinite barrier position gradient")
            if zero_barrier_diagonal and tau == 0:
                diagonal = torch.zeros_like(u)
            else:
                diagonal = tau * (
                    u.reciprocal().square() + (1 - u).reciprocal().square()
                )
            direction = step_size * gradient / (1 + diagonal)
            # A bounded smooth step avoids both shared-axis starvation and a
            # hard clip's exact coefficient-gradient plateau. For d != 0,
            # |d/sqrt(1+(d/limit)^2)| < limit < distance to directed face.
            distance = torch.where(direction >= 0, hi - u, u - lo)
            limit = fraction_to_boundary * distance
            direction = direction / torch.sqrt(1 + (direction / limit).square())
            eta = torch.ones_like(score)
            accepted = torch.zeros_like(active)
            next_u = u
            for _ in range(max_backtracks):
                pending = active & ~accepted
                if not bool(pending.any()):
                    break
                proposal = u + eta[:, None] * direction
                feasible = ((proposal > lo) & (proposal < hi)).all(-1)
                with torch.no_grad():
                    safe_proposal = torch.where(
                        (pending & feasible)[:, None], proposal, u
                    )
                    trial, _ = barrier_score(b, F, safe_proposal, tau)
                    predicted = (
                        (gradient.detach() * (proposal.detach() - u.detach()))
                        .sum(-1)
                        .clamp_min(0)
                    )
                    scale = torch.maximum(
                        torch.ones_like(trial),
                        torch.maximum(score.detach().abs(), trial.abs()),
                    )
                    allowance = roundoff_factor * torch.finfo(b.dtype).eps * scale
                    allowance = torch.where(
                        predicted <= allowance, allowance, torch.zeros_like(allowance)
                    )
                    take = (
                        pending
                        & feasible
                        & torch.isfinite(trial)
                        & (trial + allowance >= score.detach() + armijo * predicted)
                        & (trial + allowance >= score.detach())
                    )
                next_u = torch.where(take[:, None], proposal, next_u)
                accepted = accepted | take
                rejected = pending & ~take
                backtracks += rejected.long()
                eta = torch.where(rejected, eta * shrink, eta)
            counts += accepted.long()
            failed = failed | (active & ~accepted)
            movement = (next_u.detach() - u.detach()).norm(dim=-1)
            u = next_u
            with torch.no_grad():
                next_score, _ = barrier_score(b, F, u, tau)
            history.append(next_score.detach().clone())
            decisions.append(
                (
                    active_before.detach().clone(),
                    accepted.detach().clone(),
                    (backtracks - backtracks_before).detach().clone(),
                )
            )
            # Even stationary initial seeds retain one actual tensor update.
            converged = torch.zeros_like(active)
            if gradient_tol > 0:
                converged = converged | (gradient.detach().norm(dim=-1) <= gradient_tol)
            if displacement_tol > 0:
                converged = converged | (movement <= displacement_tol)
            active = active & accepted & ~converged
            if not bool(active.any()):
                break
        score, rotation = barrier_score(b, F, u, tau)
    if not differentiable:
        u, rotation, score = u.detach(), rotation.detach(), score.detach()
    return Refinement(
        u, rotation, score, counts, backtracks, failed, history, tuple(decisions)
    )
