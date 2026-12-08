"""Continuous numerical action decoding for Bernstein field coefficients."""

from dataclasses import dataclass
from collections.abc import Mapping
import math

import numpy as np
import torch

from .continuous_decoder import Refinement, refine_barrier_positions
from .network import CoarseOutput, TorchField
from .regional_search import (
    RegionalSearchConfig,
    domain_bounds,
    domain_cells,
    replay_result,
    root_geometry,
    safe_root_bounds,
    search_and_replay,
)


@dataclass
class ContinuousFields:
    coarse: CoarseOutput
    final: TorchField
    boxes: torch.Tensor
    frame_origins: torch.Tensor | None = None
    frame_scale: float = 1.0

    def __post_init__(self):
        self.boxes = (
            torch.as_tensor(self.boxes).detach().to(device="cpu", dtype=torch.float64)
        )
        b, F = self.final.b, self.final.F
        if (
            b.ndim != 6
            or b.shape[2:] != (3, 3, 3, 2)
            or F.shape != (*b.shape, 3, 3)
            or self.boxes.shape != (b.shape[1], 6)
            or b.shape[0] == 0
        ):
            raise ValueError("Expected [B,R,3,3,3,2] scalar fields and [R,6] boxes")
        for value in (b, F, self.coarse.field.b, self.coarse.field.F):
            if value.device.type != "cpu" or value.dtype != torch.float64:
                raise ValueError("Continuous fields must be composed in CPU float64")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Continuous fields must be finite")
        if self.coarse.field.b.shape != b.shape or self.coarse.field.F.shape != F.shape:
            raise ValueError("Coarse and final shapes must agree")
        if not bool(torch.isfinite(self.boxes).all()) or bool(
            (self.boxes[:, 3:] <= 0).any()
        ):
            raise ValueError("Root widths must be finite and positive")
        if (
            isinstance(self.frame_scale, bool)
            or not isinstance(self.frame_scale, (int, float))
            or not math.isfinite(self.frame_scale)
            or self.frame_scale <= 0
        ):
            raise ValueError("frame_scale must be finite and positive")
        self.frame_scale = float(self.frame_scale)
        if self.frame_origins is not None:
            self.frame_origins = (
                torch.as_tensor(self.frame_origins)
                .detach()
                .to(device="cpu", dtype=torch.float64)
            )
            if self.frame_origins.shape != (len(b), 3) or not bool(
                torch.isfinite(self.frame_origins).all()
            ):
                raise ValueError("frame_origins must be finite [B,3]")
            if bool((self.frame_origins.abs() > 1).any()):
                raise ValueError(
                    "Predicted frame origins must belong to global workspace [-1,1]"
                )
        root_geometry(self.boxes.numpy())

    def origin(self, batch_index):
        return (
            None
            if self.frame_origins is None
            else self.frame_origins[batch_index].numpy()
        )

    def cells(self, batch_index):
        coarse = [
            self.coarse.field.numpy_field(batch_index, r)
            for r in range(len(self.boxes))
        ]
        return domain_cells(
            self.boxes.numpy(),
            coarse,
            frame_origin=self.origin(batch_index),
            frame_scale=self.frame_scale,
        )

    def to_global_positions(self, local):
        origin = (
            torch.zeros_like(local)
            if self.frame_origins is None
            else self.frame_origins
        )
        return origin + local / self.frame_scale

    def to_local_positions(self, global_position):
        origin = (
            torch.zeros_like(global_position)
            if self.frame_origins is None
            else self.frame_origins
        )
        return (global_position - origin) * self.frame_scale


def as_continuous_fields(outputs, boxes=None):
    if isinstance(outputs, ContinuousFields):
        return outputs
    if isinstance(outputs, Mapping):
        return ContinuousFields(
            outputs["coarse"],
            outputs["final"],
            outputs.get("boxes") if boxes is None else boxes,
            outputs.get("frame_origins"),
            outputs.get("frame_scale", 1.0),
        )
    if isinstance(outputs, (tuple, list)) and len(outputs) in (2, 3):
        if boxes is None:
            raise ValueError(
                "boxes= is required with policy (coarse, final, diagnostics) outputs"
            )
        metadata = (
            outputs[2] if len(outputs) == 3 and isinstance(outputs[2], Mapping) else {}
        )
        return ContinuousFields(
            outputs[0],
            outputs[1],
            boxes,
            metadata.get("frame_origins"),
            metadata.get("frame_scale", 1.0),
        )
    raise TypeError("Expected ContinuousFields or policy field outputs")


def decode_fields(
    outputs, config=None, *, boxes=None, batch_index=0, initial_refinements=None
):
    fields = as_continuous_fields(outputs, boxes)
    cells = fields.cells(batch_index)
    source = {
        str(r): (fields.final.b[batch_index, r], fields.final.F[batch_index, r])
        for r in range(len(cells))
    }
    return search_and_replay(
        cells, source, config, initial_refinements=initial_refinements
    )


def decode_batch(outputs, config=None, *, boxes=None, center_refinements=None):
    fields = as_continuous_fields(outputs, boxes)
    config = RegionalSearchConfig.from_value(config)
    if config.numeric_workers == 0:
        return [
            decode_fields(
                fields,
                config,
                batch_index=i,
                initial_refinements=None
                if center_refinements is None
                else center_refinements.by_sample[i],
            )
            for i in range(len(fields.final.b))
        ]
    from .continuous_workers import discover_many

    discoveries = discover_many(
        fields,
        config,
        initial_refinements=None
        if center_refinements is None
        else center_refinements.by_sample,
    )
    replays = []
    for i, discovery in enumerate(discoveries):
        origin = fields.origin(i)
        if (
            discovery.frame_scale != fields.frame_scale
            or ((origin is None) != (discovery.frame_origin is None))
            or (
                origin is not None
                and not np.array_equal(origin, discovery.frame_origin)
            )
        ):
            raise RuntimeError(
                "Numeric worker frame metadata differs from original observation"
            )
        source = {
            str(r): (fields.final.b[i, r], fields.final.F[i, r])
            for r in range(len(fields.boxes))
        }
        replays.append(
            replay_result(
                fields.cells(i),
                source,
                discovery,
                config,
                initial_refinements=None
                if center_refinements is None
                else center_refinements.by_sample[i],
            )
        )
    return replays


@dataclass
class CenterRefinements:
    logits: torch.Tensor
    by_sample: list


def root_center_refinements(outputs, config=None, *, boxes=None):
    """One feasible-domain center seed/16 steps per root/g; empty roots=-inf."""
    fields = as_continuous_fields(outputs, boxes)
    config = RegionalSearchConfig.from_value(config)
    b, F = fields.final.b, fields.final.F
    batch, regions = b.shape[:2]
    scalar = b.permute(0, 1, 5, 2, 3, 4).reshape(-1, 3, 3, 3)
    matrix = F.permute(0, 1, 5, 2, 3, 4, 6, 7).reshape(-1, 3, 3, 3, 3, 3)
    lowers, uppers, seeds, valid = [], [], [], []
    for i in range(batch):
        for cell in fields.cells(i):
            lo, hi = safe_root_bounds(cell)
            domain_lo, domain_hi = domain_bounds(cell)
            for _ in range(2):
                lowers.append(lo)
                uppers.append(hi)
                seeds.append(
                    np.minimum(np.maximum((domain_lo + domain_hi) * 0.5, lo), hi)
                )
                valid.append(bool(np.all(lo < hi)))
    active = torch.tensor(valid, dtype=torch.bool)
    ids = active.nonzero().flatten()
    if len(ids) == 0:
        raise ValueError("No feasible branch in global workspace intersection")
    lo, hi, initial = (
        torch.from_numpy(np.array(value))[active] for value in (lowers, uppers, seeds)
    )
    options = config.refinement_options()
    options["steps"] = 16
    result = refine_barrier_positions(
        scalar[active],
        matrix[active],
        initial=initial,
        lower=lo,
        upper=hi,
        differentiable=True,
        **options,
    )
    scores = b.new_full((batch * regions * 2,), -torch.inf).index_copy(
        0, ids, result.score
    )
    by_sample = [{} for _ in range(batch)]
    cursor = 0
    for i in range(batch):
        for r in range(regions):
            if not valid[(i * regions + r) * 2]:
                continue
            group = slice(cursor, cursor + 2)
            steps = sum(bool(active[group].any()) for active, _, _ in result.decisions)
            by_sample[i][str(r)] = Refinement(
                result.u[group],
                result.rotation[group],
                result.score[group],
                result.accepted_steps[group],
                result.backtracks[group],
                result.failed[group],
                [v[group] for v in result.scores[: steps + 1]],
                tuple(tuple(v[group] for v in row) for row in result.decisions[:steps]),
            )
            cursor += 2
    return CenterRefinements(scores.reshape(batch, regions * 2), by_sample)
