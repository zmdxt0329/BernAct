"""Persistent spawn-only CPU workers for detached, independent discoveries.

Workers receive NumPy arrays, never CUDA objects or differentiable tensors.
Only compact winners and root statistics cross back to the training process;
its original tensors are used for the exact differentiable winner replay.
"""

import atexit
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing
import os

import numpy as np
import torch

from .continuous_decoder import Refinement
from .field import PoseField
from .regional_search import RegionalSearchConfig, domain_cells, search


_POOL = None
_POOL_OWNER = None
_POOL_WORKERS = None


def _initialize_numeric_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def shutdown_numeric_workers():
    """Release this process's pool, including in tests and normal rank exit."""
    global _POOL, _POOL_OWNER, _POOL_WORKERS
    if _POOL is not None and _POOL_OWNER == os.getpid():
        _POOL.shutdown(wait=True, cancel_futures=True)
    _POOL = _POOL_OWNER = _POOL_WORKERS = None


atexit.register(shutdown_numeric_workers)


def _pool(workers):
    global _POOL, _POOL_OWNER, _POOL_WORKERS
    if _POOL is not None and (_POOL_OWNER != os.getpid() or _POOL_WORKERS != workers):
        shutdown_numeric_workers()
    if _POOL is None:
        _POOL = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_numeric_worker,
        )
        _POOL_OWNER, _POOL_WORKERS = os.getpid(), workers
    return _POOL


def _discover_numpy(payload):
    """Top-level picklable entry point; no model, target, or GPU enters here."""
    arrays, config, origin, frame_scale, packed_centers = payload
    cb, cf, b, F, boxes = arrays
    coarse = [PoseField(cb[r], cf[r]) for r in range(len(boxes))]
    cells = domain_cells(boxes, coarse, frame_origin=origin, frame_scale=frame_scale)

    def selected_source(cell):
        region = int(cell.id)
        return torch.from_numpy(b[region]), torch.from_numpy(F[region])

    centers = (
        None
        if packed_centers is None
        else {key: _unpack_refinement(value) for key, value in packed_centers.items()}
    )
    result = search(cells, selected_source, config, initial_refinements=centers)
    # Local remaining coefficients and refinement traces are unnecessary for
    # parent replay. Their unresolved uppers stay in result.U/root.U and the
    # remaining-node count is preserved explicitly.
    roots = [
        replace(root, remaining=[], trace=[], remaining_count=len(root.remaining))
        for root in result.root_results
    ]
    return replace(result, cache={}, root_results=roots)


def _pack_refinement(refinement):
    def array(value):
        return value.detach().numpy()

    return dict(
        u=array(refinement.u),
        rotation=array(refinement.rotation),
        score=array(refinement.score),
        accepted_steps=array(refinement.accepted_steps),
        backtracks=array(refinement.backtracks),
        failed=array(refinement.failed),
        scores=[array(v) for v in refinement.scores],
        decisions=[tuple(array(v) for v in row) for row in refinement.decisions],
    )


def _unpack_refinement(value):
    def tensor(array):
        return torch.from_numpy(array)

    return Refinement(
        tensor(value["u"]),
        tensor(value["rotation"]),
        tensor(value["score"]),
        tensor(value["accepted_steps"]),
        tensor(value["backtracks"]),
        tensor(value["failed"]),
        [tensor(v) for v in value["scores"]],
        tuple(tuple(tensor(v) for v in row) for row in value["decisions"]),
    )


def discover_many(fields, config=None, *, initial_refinements=None):
    """Return compact results in input batch order; worker errors propagate."""
    config = RegionalSearchConfig.from_value(config)
    if config.numeric_workers < 1:
        raise ValueError("discover_many requires numeric_workers >= 1")

    def array(value):
        return value.detach().numpy()

    boxes = array(fields.boxes)
    payloads = []
    for index in range(len(fields.final.b)):
        arrays = tuple(
            array(value[index])
            for value in (
                fields.coarse.field.b,
                fields.coarse.field.F,
                fields.final.b,
                fields.final.F,
            )
        ) + (boxes,)
        centers = (
            None
            if initial_refinements is None
            else {
                key: _pack_refinement(value)
                for key, value in initial_refinements[index].items()
            }
        )
        payloads.append(
            (arrays, config, fields.origin(index), fields.frame_scale, centers)
        )
    return list(
        _pool(config.numeric_workers).map(_discover_numpy, payloads, chunksize=1)
    )
