"""Detached regional queue, continuous Bernstein search and exact replay.

The final_field mode loads all feasible final fields for initial numerical
bounds, then completes only regions selected by the original global-gap queue.
Bounds use practical padded float64 values, not interval certificates.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field as dc_field, fields as dataclass_fields
import heapq
import math
from time import perf_counter

import numpy as np
import torch

from .bounds import _guarded_max, bound_final_initial
from .candidates import Candidate
from .continuous_decoder import refine_barrier_positions
from .field import PoseField
from .geometry import Cell, validate_partition
from .rotation import support


@dataclass(frozen=True)
class RegionalSearchConfig:
    tau: float = 0.05
    epsilon: float = 0.01
    refinement_steps: int = 16
    step_size: float = 1.0
    max_root_expansions: int | None = 2048
    max_root_nodes: int | None = 4096
    max_depth: int = 48
    max_roots: int | None = 27
    time_limit_s: float | None = None
    numeric_workers: int = 0
    initial_bound_depth: int = 3
    reuse_center_refinements: bool = True
    region_selection: str = "final_field"

    def __post_init__(self):
        if self.region_selection != "final_field":
            raise ValueError("region_selection must be final_field")
        for key in ("tau", "epsilon"):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if type(self.refinement_steps) is not int or self.refinement_steps < 1:
            raise ValueError("refinement_steps must be positive")
        for key in ("max_root_expansions", "max_root_nodes", "max_roots"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{key} must be a nonnegative integer or None")
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if (
            type(self.initial_bound_depth) is not int
            or not 0 <= self.initial_bound_depth <= 16
        ):
            raise ValueError("initial_bound_depth must be an integer in [0,16]")
        if type(self.reuse_center_refinements) is not bool:
            raise ValueError("reuse_center_refinements must be boolean")
        if type(self.numeric_workers) is not int or self.numeric_workers < 0:
            raise ValueError("numeric_workers must be a nonnegative integer")
        if self.time_limit_s is not None and (
            not math.isfinite(self.time_limit_s) or self.time_limit_s < 0
        ):
            raise ValueError("time_limit_s must be finite and nonnegative")

    @classmethod
    def from_value(cls, value=None):
        if value is None or isinstance(value, cls):
            return value or cls()
        if not isinstance(value, Mapping):
            raise TypeError("decoder config must be RegionalSearchConfig or a mapping")
        allowed = {item.name for item in dataclass_fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown decoder config: {sorted(unknown)}")
        return cls(**value)

    def refinement_options(self):
        return dict(steps=self.refinement_steps, step_size=self.step_size, tau=self.tau)


@dataclass
class CandidateSource:
    root_id: str
    gripper: int
    seed: np.ndarray
    node_lower: np.ndarray
    node_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    accepted_steps: int
    backtracks: int
    failed: bool
    candidate: Candidate
    raw_score: float
    node_upper_bound: float
    candidate_in_node: bool
    path_signature: tuple = ()
    score_history: tuple = ()


@dataclass
class RootNode:
    lo: np.ndarray
    hi: np.ndarray
    coefficients: PoseField
    upper: float
    depth: int = 0
    path: tuple = ()


@dataclass
class RootResult:
    root_id: str
    status: str
    reason: str
    L: float
    U: float
    gap: float
    source: CandidateSource | None
    remaining: list
    expansions: int
    candidates: int
    trace: list
    center_probes: int = 0
    continuous_starts: int = 0
    remaining_count: int | None = None

    @property
    def complete(self):
        return self.status == "accuracy"


@dataclass
class RegionalSearchResult:
    status: str
    reason: str
    L: float
    U: float
    gap: float
    candidate: Candidate | None
    source: CandidateSource | None
    visited_roots: tuple
    remaining: list
    completed_root_uppers: dict
    root_results: list
    trace: list
    cache: dict = dc_field(repr=False)
    certified: bool = False
    initial_root_uppers: dict = dc_field(default_factory=dict)
    frame_origin: object = None
    frame_scale: float = 1.0
    initial_bound_seconds: float = 0.0
    loaded_roots: tuple = ()
    region_selection: str = "final_field"

    @property
    def accuracy_met(self):
        return self.status == "accuracy"

    @property
    def candidate_available(self):
        return self.candidate is not None

    def as_dict(self):
        return dict(
            status=self.status,
            reason=self.reason,
            L=self.L,
            U=self.U,
            gap=self.gap,
            candidate=None if self.candidate is None else self.candidate.as_dict(),
            visited_roots=list(self.visited_roots),
            remaining_roots=len(self.remaining),
            loaded_roots=list(self.loaded_roots),
            region_selection=self.region_selection,
            completed_root_uppers=dict(self.completed_root_uppers),
            initial_root_uppers=dict(self.initial_root_uppers),
            initial_bound_seconds=self.initial_bound_seconds,
            frame_origin=None
            if self.frame_origin is None
            else np.asarray(self.frame_origin).tolist(),
            frame_scale=self.frame_scale,
            root_expansions=sum(r.expansions for r in self.root_results),
            certified=False,
            numerics="padded float64; no interval certificate",
        )


@dataclass
class SearchReplay:
    search: RegionalSearchResult
    source: CandidateSource
    refinement: object
    position: torch.Tensor
    visited_roots: tuple
    replay_position_error: float
    replay_rotation_error: float
    replay_score_error: float
    replay_path_equal: bool

    @property
    def global_position(self):
        origin = self.search.frame_origin
        base = (
            torch.zeros(3, dtype=self.position.dtype)
            if origin is None
            else torch.tensor(np.array(origin, copy=True), dtype=self.position.dtype)
        )
        return base + self.position / self.search.frame_scale


def root_geometry(boxes):
    """Canonical 3x3x3 edges avoid float32 descriptor gaps or overlaps."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if len(boxes) == 27:
        edges = np.linspace(-1.0, 1.0, 4)
        indices = np.array(list(np.ndindex(3, 3, 3)))
        lo, hi = edges[indices], edges[indices + 1]
        expected = np.concatenate(((lo + hi) / 2, hi - lo), -1)
        if not np.allclose(boxes, expected, atol=1e-6, rtol=0):
            raise ValueError("V04 boxes must be the fixed 3x3x3 partition of [-1,1]")
        return lo, hi, indices == 2
    lo, hi = boxes[:, :3] - boxes[:, 3:] / 2, boxes[:, :3] + boxes[:, 3:] / 2
    return lo, hi, hi == hi.max(0)


@dataclass(frozen=True)
class DomainCell(Cell):
    valid_lower: object = (0.0, 0.0, 0.0)
    valid_upper: object = (1.0, 1.0, 1.0)
    frame_origin: object = None
    frame_scale: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        for name in ("valid_lower", "valid_upper"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("Valid domain must be finite root coordinates")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.frame_origin is not None:
            origin = np.array(self.frame_origin, dtype=np.float64, copy=True)
            origin.setflags(write=False)
            object.__setattr__(self, "frame_origin", origin)

    @property
    def empty(self):
        return bool(np.any(self.valid_lower >= self.valid_upper))

    def contains(self, position):
        if self.empty or not super().contains(position):
            return False
        origin = np.zeros(3) if self.frame_origin is None else self.frame_origin
        global_position = origin + np.asarray(position) / self.frame_scale
        return bool(np.all(global_position >= -1.0) and np.all(global_position <= 1.0))


def domain_cells(boxes, coarse_fields, *, frame_origin=None, frame_scale=1.0):
    """Preserve fixed root fields; intersect only their feasible action domains."""
    lower, upper, closed = root_geometry(boxes)
    origin = (
        np.zeros(3)
        if frame_origin is None
        else np.asarray(frame_origin, dtype=np.float64)
    )
    feasible_lo = (-1.0 - origin) * frame_scale
    feasible_hi = (1.0 - origin) * frame_scale
    cells = []
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        valid_lo = np.maximum(0.0, (feasible_lo - lo) / (hi - lo))
        valid_hi = np.minimum(1.0, (feasible_hi - lo) / (hi - lo))
        cells.append(
            DomainCell(
                str(i),
                lo,
                hi,
                coarse_fields[i],
                upper_closed=closed[i],
                valid_lower=valid_lo,
                valid_upper=valid_hi,
                frame_origin=frame_origin,
                frame_scale=frame_scale,
            )
        )
    validate_partition(cells)
    return cells


def domain_bounds(cell):
    return (
        np.asarray(getattr(cell, "valid_lower", np.zeros(3))),
        np.asarray(getattr(cell, "valid_upper", np.ones(3))),
    )


class _TimeBudget(Exception):
    pass


def barrier_node_upper(lower, upper, tau):
    """Barrier supremum on this child, in original root coordinates."""
    if tau == 0:
        return 0.0
    lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.all((0 <= lo) & (lo < hi) & (hi <= 1))
    ):
        raise ValueError("Barrier bounds must increase within the root")
    maximum = np.minimum(np.maximum(0.5, lo), hi)
    return float(tau * np.log(4 * maximum * (1 - maximum)).sum())


def objective_upper(raw_upper, lower, upper, tau):
    correction = barrier_node_upper(lower, upper, tau)
    if np.isposinf(raw_upper):
        return float(raw_upper)
    value = raw_upper + correction
    padding = 512 * np.finfo(np.float64).eps * (1 + abs(raw_upper) + abs(correction))
    return float(np.nextafter(value + padding, np.inf))


def node_objective_upper(coefficients, lower, upper, tau, *, tangent_anchor=None):
    """Bernstein+barrier-max bound tightened by a concave-barrier tangent.

    The log barrier lies below every interior tangent. Affine functions have
    exact quadratic Bernstein coefficients at each control-point coordinate,
    so their addition to b preserves the same convex-combination S bound. The
    minimum of this bound and the separable barrier-maximum bound is valid.
    This reduces slack from separately maximizing the field and its barrier.
    """
    values = coefficients.b + support(coefficients.F)
    raw_upper = _guarded_max(values)
    basic = objective_upper(raw_upper, lower, upper, tau)
    if tau == 0:
        return basic
    lo, hi = np.asarray(lower), np.asarray(upper)
    anchors = [(lo + hi) * 0.5]
    if tangent_anchor is not None:
        anchors.append(np.asarray(tangent_anchor))
    for anchor in anchors:
        if not np.all((anchor > 0) & (anchor < 1)):
            continue
        center_barrier = tau * float(np.log(4 * anchor * (1 - anchor)).sum())
        gradient = tau * (1 / anchor - 1 / (1 - anchor))
        tangent = np.full((3, 3, 3), center_barrier)
        for axis in range(3):
            control = lo[axis] + (hi[axis] - lo[axis]) * np.arange(3) * 0.5
            shape = [1, 1, 1]
            shape[axis] = 3
            tangent += (gradient[axis] * (control - anchor[axis])).reshape(shape)
        tangent_upper = _guarded_max(values + tangent[..., None])
        padding = (
            512
            * np.finfo(np.float64).eps
            * (1 + abs(raw_upper) + float(np.max(np.abs(tangent))))
        )
        basic = min(basic, float(np.nextafter(tangent_upper + padding, np.inf)))
    return basic


def safe_root_bounds(cell):
    """Keep optimization strictly inside owned half-open root faces."""
    lower, upper = (np.array(v, copy=True) for v in domain_bounds(cell))
    for axis in range(3):
        if not cell.upper_closed[axis] and upper[axis] >= 1.0:
            world = np.nextafter(cell.hi[axis], cell.lo[axis])
            local = min(
                (world - cell.lo[axis]) / (cell.hi[axis] - cell.lo[axis]),
                np.nextafter(1.0, 0.0),
            )
            while (
                cell.lo[axis] + local * (cell.hi[axis] - cell.lo[axis]) >= cell.hi[axis]
            ):
                local = np.nextafter(local, 0.0)
            upper[axis] = local
    return lower, upper


def validate_torch_field(value):
    b, F = (value.b, value.F) if hasattr(value, "b") else value
    if (
        not isinstance(b, torch.Tensor)
        or not isinstance(F, torch.Tensor)
        or b.shape != (3, 3, 3, 2)
        or F.shape != (3, 3, 3, 2, 3, 3)
    ):
        raise ValueError("Each root requires Torch b [3,3,3,2], F [3,3,3,2,3,3]")
    if (
        b.dtype != torch.float64
        or F.dtype != torch.float64
        or b.device.type != "cpu"
        or F.device.type != "cpu"
    ):
        raise ValueError("Decoder fields must be CPU float64")
    if not bool(torch.isfinite(b).all()) or not bool(torch.isfinite(F).all()):
        raise ValueError("Decoder fields must be finite")
    return b, F


def _check_upper(score, upper, kind):
    tolerance = 512 * np.finfo(np.float64).eps * max(1, abs(score), abs(upper))
    if score - upper > tolerance:
        raise FloatingPointError(f"Candidate exceeds {kind} upper bound")


def _refine_seed(cell, tensor_field, seed, config, *, differentiable):
    b, F = tensor_field
    lower, upper = safe_root_bounds(cell)
    initial = np.broadcast_to(np.minimum(np.maximum(seed, lower), upper), (2, 3)).copy()
    return refine_barrier_positions(
        b.movedim(-1, 0),
        F.movedim(-3, 0),
        initial=torch.from_numpy(initial),
        lower=lower,
        upper=upper,
        differentiable=differentiable,
        **config.refinement_options(),
    )


def _split_axis(node, tau, anchor):
    """Prioritize H coefficient variation and local barrier curvature.

    Axis choice only schedules exact de Casteljau children and never changes
    their upper bounds. Matrix variation is measured in Frobenius norm.
    """
    values = node.coefficients.b + support(node.coefficients.F)
    width = node.hi - node.lo
    center = (node.lo + node.hi) * 0.5
    barrier_gradient = tau * (1 / anchor - 1 / (1 - anchor))
    variation = []
    for axis in range(3):
        scalar = np.diff(values, axis=axis) + barrier_gradient[axis] * width[axis] * 0.5
        matrix = np.diff(node.coefficients.F, axis=axis)
        curvature = (
            tau * width[axis] ** 2 * (center[axis] ** -2 + (1 - center[axis]) ** -2) / 8
        )
        # The small matrix term also schedules directions whose coefficient
        # supports agree but whose rotations differ between control points.
        variation.append(
            float(np.max(np.abs(scalar)))
            + curvature
            + 1e-3 * float(np.max(np.linalg.norm(matrix, axis=(-2, -1))))
        )
    return int(np.argmax(variation))


def solve_root(
    cell,
    tensor_field,
    config=None,
    *,
    check_time=None,
    inherited_upper=np.inf,
    initial_refinement=None,
):
    """Fully solve one fixed final root, with root-wide child-center starts.

    The parent remains in the heap until all child bounds and starts succeed.
    New starts optimize over the owned root, not the child. Such lower bounds
    are checked against the root upper; they need not stay inside their child.
    """
    config = RegionalSearchConfig.from_value(config)
    b, F = validate_torch_field(tensor_field)
    field = PoseField(b.detach().numpy(), F.detach().numpy())
    domain_lo, domain_hi = domain_bounds(cell)
    if np.any(domain_lo >= domain_hi):
        raise ValueError("Cannot solve an empty action domain")
    restricted = (
        field
        if np.all(domain_lo == 0) and np.all(domain_hi == 1)
        else field.restrict(domain_lo, domain_hi)
    )
    root_upper = min(
        float(inherited_upper),
        node_objective_upper(restricted, domain_lo, domain_hi, config.tau),
    )
    queue = [
        (
            -root_upper,
            0,
            RootNode(domain_lo.copy(), domain_hi.copy(), restricted, root_upper),
        )
    ]
    serial, expansions, candidates = 1, 0, 0
    center_probes, continuous_starts = 0, 0
    best = None
    trace = []
    check_time = check_time or (lambda: None)

    def finish(status, reason):
        lower = -np.inf if best is None else best.candidate.score
        upper = max(lower, -queue[0][0] if queue else lower)
        return RootResult(
            cell.id,
            status,
            reason,
            lower,
            upper,
            upper - lower,
            best,
            [item[2] for item in queue],
            expansions,
            candidates,
            trace,
            center_probes,
            continuous_starts,
        )

    def starts(node, *, force=False):
        nonlocal best, candidates, center_probes, continuous_starts
        check_time()
        seed = (node.lo + node.hi) * 0.5
        if not force:
            # A cheap exact center score selects additional continuous starts.
            # Skipping a start changes lower-bound discovery only: its child
            # remains queued with its full Bernstein+barrier upper until safe.
            center_probes += 1
            center_score = field.best_at(seed)[0]
            if config.tau:
                center_score += config.tau * float(np.log(4 * seed * (1 - seed)).sum())
            if best is not None and center_score <= best.candidate.score:
                return
        continuous_starts += 1
        if force and initial_refinement is not None:
            from .continuous_decoder import Refinement

            def detach(value):
                return value.detach()

            result = Refinement(
                detach(initial_refinement.u),
                detach(initial_refinement.rotation),
                detach(initial_refinement.score),
                detach(initial_refinement.accepted_steps),
                detach(initial_refinement.backtracks),
                detach(initial_refinement.failed),
                [detach(v) for v in initial_refinement.scores],
                tuple(
                    tuple(detach(v) for v in row)
                    for row in initial_refinement.decisions
                ),
            )
        else:
            result = _refine_seed(
                cell, (b.detach(), F.detach()), seed, config, differentiable=False
            )
        lower, upper = safe_root_bounds(cell)
        for g in range(2):
            u = result.u[g].numpy()
            position = cell.to_world(u)
            if not cell.contains(position):
                raise ValueError("Continuous root candidate escaped owned root")
            score = float(result.score[g])
            in_node = bool(np.all(u >= node.lo) and np.all(u <= node.hi))
            _check_upper(score, root_upper, "fixed root")
            if in_node:
                _check_upper(score, node.upper, "child")
            candidate = Candidate(
                position, result.rotation[g].numpy(), g, score, cell.id
            )
            raw = field.evaluate(u, g, candidate.R)
            exact_score = raw + (
                config.tau * float(np.log(4 * u * (1 - u)).sum()) if config.tau else 0.0
            )
            if abs(exact_score - score) > 2048 * np.finfo(np.float64).eps * max(
                1.0, abs(exact_score), abs(score)
            ):
                raise RuntimeError(
                    "Cached center score differs from selected fixed field"
                )
            source = CandidateSource(
                cell.id,
                g,
                seed.copy(),
                node.lo.copy(),
                node.hi.copy(),
                lower.copy(),
                upper.copy(),
                int(result.accepted_steps[g]),
                int(result.backtracks[g]),
                bool(result.failed[g]),
                candidate,
                raw,
                node.upper,
                in_node,
                tuple(
                    (bool(active[g]), bool(accepted[g]), int(backtracks[g]))
                    for active, accepted, backtracks in result.decisions
                ),
                tuple(float(value[g]) for value in result.scores),
            )
            candidates += 1
            if best is None or score > best.candidate.score:
                best = source
        check_time()

    try:
        # One center start is evaluated even if no subdivision budget remains.
        starts(queue[0][2], force=True)
        initial_node = queue[0][2]
        initial_node.upper = min(
            initial_node.upper,
            node_objective_upper(
                initial_node.coefficients,
                initial_node.lo,
                initial_node.hi,
                config.tau,
                tangent_anchor=cell.to_local(best.candidate.p),
            ),
        )
        queue[0] = (-initial_node.upper, 0, initial_node)
        while queue:
            check_time()
            top_upper, _, node = queue[0]
            if -top_upper <= best.candidate.score:
                heapq.heappop(queue)
                continue
            if -top_upper - best.candidate.score <= config.epsilon:
                return finish("accuracy", "root_score_gap")
            if (
                config.max_root_expansions is not None
                and expansions >= config.max_root_expansions
            ):
                return finish("budget", "max_root_expansions")
            if node.depth >= config.max_depth:
                return finish("resolution_limit", "max_depth_with_unresolved_upper")
            if (
                config.max_root_nodes is not None
                and len(queue) + 1 > config.max_root_nodes
            ):
                return finish("budget", "max_root_nodes")
            replacement = []
            axis = _split_axis(node, config.tau, cell.to_local(best.candidate.p))
            for slo, shi, coefficients in node.coefficients.subdivide((axis,)):
                check_time()
                lo = node.lo + slo * (node.hi - node.lo)
                hi = node.lo + shi * (node.hi - node.lo)
                if np.any(hi <= lo):
                    return finish("resolution_limit", "floating_point_child_collapse")
                upper = min(
                    node.upper,
                    node_objective_upper(
                        coefficients,
                        lo,
                        hi,
                        config.tau,
                        tangent_anchor=cell.to_local(best.candidate.p),
                    ),
                )
                child = RootNode(
                    lo,
                    hi,
                    coefficients,
                    upper,
                    node.depth + 1,
                    node.path + (len(replacement),),
                )
                if upper > best.candidate.score:
                    starts(child)
                replacement.append(child)
            check_time()
            # Transaction commit: until here the unresolved parent is retained.
            new_queue = list(queue)
            heapq.heappop(new_queue)
            for child in replacement:
                if child.upper > best.candidate.score:
                    heapq.heappush(new_queue, (-child.upper, serial, child))
                    serial += 1
            queue = new_queue
            expansions += 1
            trace.append(
                dict(
                    path=node.path,
                    depth=node.depth,
                    lower=best.candidate.score,
                    upper=max(best.candidate.score, -queue[0][0] if queue else -np.inf),
                    remaining=len(queue),
                )
            )
        return finish("accuracy", "root_queue_exhausted")
    except _TimeBudget:
        return finish("budget", "time_limit_s")


def search(cells, field_source, config=None, *, initial_refinements=None):
    """Schedule fixed roots by initial bounds; solve each selected root once."""
    config = RegionalSearchConfig.from_value(config)
    cells = list(cells)
    if not cells:
        raise ValueError("At least one root is required")
    validate_partition(cells)
    started = perf_counter()

    def check_time():
        if (
            config.time_limit_s is not None
            and perf_counter() - started >= config.time_limit_s
        ):
            raise _TimeBudget()

    initial_uppers = {c.id: np.inf for c in cells}
    queue = [(-np.inf, i, c) for i, c in enumerate(cells)]
    heapq.heapify(queue)
    cache, completed = {}, {}
    visited, root_results, trace = [], [], []
    best = None
    incomplete_root = None
    initial_bound_seconds = 0.0

    def load_final(cell):
        if cell.id not in cache:
            value = (
                field_source[cell.id]
                if isinstance(field_source, Mapping)
                else field_source(cell)
            )
            cache[cell.id] = validate_torch_field(value)
        return cache[cell.id]

    def finish(status, reason):
        lower = -np.inf if best is None else best.candidate.score
        values = [lower, -queue[0][0] if queue else -np.inf, *completed.values()]
        # Keep every unresolved root even if an inner solve or the initial
        # all-root prepass exhausts its budget.
        if incomplete_root is not None:
            values = [lower, *completed.values(), incomplete_root.U]
            values += [
                -entry[0] for entry in queue if entry[2].id != incomplete_root.root_id
            ]
        upper = max(values)
        return RegionalSearchResult(
            status,
            reason,
            lower,
            upper,
            upper - lower,
            None if best is None else best.candidate,
            best,
            tuple(visited),
            [
                dict(
                    root_id=c.id,
                    upper=incomplete_root.U
                    if incomplete_root is not None and c.id == incomplete_root.root_id
                    else -bound,
                    visited=c.id in visited,
                    final_loaded=c.id in cache,
                )
                for bound, _, c in queue
            ],
            completed,
            root_results,
            trace,
            cache,
            initial_root_uppers=dict(initial_uppers),
            frame_origin=getattr(cells[0], "frame_origin", None),
            frame_scale=getattr(cells[0], "frame_scale", 1.0),
            initial_bound_seconds=initial_bound_seconds,
            loaded_roots=tuple(cache),
            region_selection=config.region_selection,
        )

    try:
        # Every feasible root gets one initial bound before regional scheduling.
        # final_field reads each real final once here; its cached tensors are
        # reused for selected solves and differentiable replay. No coarse or
        # residual envelope participates in that mode.
        bounds_started = perf_counter()
        for cell in cells:
            check_time()
            lo, hi = domain_bounds(cell)
            if np.any(lo >= hi):
                initial_uppers[cell.id] = -np.inf
                continue
            tensor_field = load_final(cell)
            final = PoseField(
                tensor_field[0].detach().numpy(), tensor_field[1].detach().numpy()
            )
            initial_uppers[cell.id] = bound_final_initial(
                final,
                depth=config.initial_bound_depth,
                tau=config.tau,
                lower=lo,
                upper=hi,
            )
        initial_bound_seconds = perf_counter() - bounds_started
        queue = [
            (-initial_uppers[c.id], i, c)
            for i, c in enumerate(cells)
            if initial_uppers[c.id] != -np.inf
        ]
        heapq.heapify(queue)
        if not queue:
            return finish("no_candidate", "empty_workspace_intersection")
        while queue:
            check_time()
            upper, _, cell = queue[0]
            upper = -upper
            if best is not None and upper - best.candidate.score <= config.epsilon:
                return finish("accuracy", "global_score_gap")
            if config.max_roots is not None and len(visited) >= config.max_roots:
                return finish("budget", "max_roots")
            if cell.id in visited:
                raise RuntimeError("A selected fixed root was revisited")
            tensor_field = load_final(cell)
            visited.append(cell.id)
            result = solve_root(
                cell,
                tensor_field,
                config,
                check_time=check_time,
                inherited_upper=upper,
                initial_refinement=None
                if initial_refinements is None
                else initial_refinements.get(cell.id),
            )
            root_results.append(result)
            if result.source is not None and (
                best is None or result.L > best.candidate.score
            ):
                best = result.source
            trace.append(
                dict(
                    root_id=cell.id,
                    status=result.status,
                    lower=result.L,
                    upper=result.U,
                    gap=result.gap,
                    root_expansions=result.expansions,
                    remaining_unvisited=len(queue) - 1,
                    center_probes=result.center_probes,
                    continuous_starts=result.continuous_starts,
                )
            )
            if not result.complete:
                incomplete_root = result
                return finish(result.status, "incomplete_root:" + result.reason)
            # A completed root's unresolved <=epsilon upper is retained for
            # global accounting, rather than replaced by the observed lower.
            completed[cell.id] = result.U
            heapq.heappop(queue)
        return finish("accuracy", "all_roots_complete")
    except _TimeBudget:
        return finish("budget", "time_limit_s")


def search_and_replay(cells, field_source, config=None, *, initial_refinements=None):
    """Replay the actual winning seed and branch, keeping the same tensor path."""
    config = RegionalSearchConfig.from_value(config)
    cells = list(cells)
    result = search(
        cells, field_source, config, initial_refinements=initial_refinements
    )
    return replay_result(
        cells, field_source, result, config, initial_refinements=initial_refinements
    )


def replay_result(
    cells, field_source, result, config=None, *, initial_refinements=None
):
    """Replay a local or process-discovered winner on original gradient fields."""
    config = RegionalSearchConfig.from_value(config)
    if result.source is None:
        raise RuntimeError(
            "Search returned no action: " + result.status + ": " + result.reason
        )
    source = result.source
    cell = next(c for c in cells if c.id == source.root_id)
    # Replay both grippers as in discovery. They are independent, but matching
    # the original batched linear-algebra path also avoids batch-shape changes.
    if source.root_id in result.cache:
        tensor_field = result.cache[source.root_id]
    else:
        value = (
            field_source[source.root_id]
            if isinstance(field_source, Mapping)
            else field_source(cell)
        )
        tensor_field = validate_torch_field(value)
    lo, hi = domain_bounds(cell)
    center_seed = (lo + hi) * 0.5
    cached = (
        None if initial_refinements is None else initial_refinements.get(source.root_id)
    )
    if cached is not None and np.array_equal(source.seed, center_seed):
        both = cached
    else:
        both = _refine_seed(
            cell, tensor_field, source.seed, config, differentiable=True
        )
    g = source.gripper
    from .continuous_decoder import Refinement

    refinement = Refinement(
        both.u[g : g + 1],
        both.rotation[g : g + 1],
        both.score[g : g + 1],
        both.accepted_steps[g : g + 1],
        both.backtracks[g : g + 1],
        both.failed[g : g + 1],
        [entry[g : g + 1] for entry in both.scores],
        tuple(
            (active[g : g + 1], accepted[g : g + 1], backtracks[g : g + 1])
            for active, accepted, backtracks in both.decisions
        ),
    )
    position = (
        torch.tensor(cell.lo.copy(), dtype=torch.float64)
        + torch.tensor((cell.hi - cell.lo).copy(), dtype=torch.float64)
        * refinement.u[0]
    )
    pe = float(np.max(np.abs(position.detach().numpy() - source.candidate.p)))
    re = float(
        np.max(np.abs(refinement.rotation[0].detach().numpy() - source.candidate.R))
    )
    se = abs(float(refinement.score[0].detach()) - source.candidate.score)
    same_path = (
        int(refinement.accepted_steps[0]) == source.accepted_steps
        and int(refinement.backtracks[0]) == source.backtracks
        and bool(refinement.failed[0]) == source.failed
        and tuple(
            (bool(active[0]), bool(accepted[0]), int(backtracks[0]))
            for active, accepted, backtracks in refinement.decisions
        )
        == source.path_signature
        and tuple(float(value[0]) for value in refinement.scores)
        == source.score_history
    )
    if pe > 2e-12 or re > 2e-12 or se > 2e-12 or not same_path:
        raise RuntimeError(
            f"Differentiable replay differs from actual winner: p={pe}, R={re}, H={se}, path={same_path}"
        )
    return SearchReplay(
        result,
        source,
        refinement,
        position,
        result.visited_roots,
        pe,
        re,
        se,
        same_path,
    )
