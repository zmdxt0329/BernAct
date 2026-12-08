"""Self-normalized row objectives and deterministic logical training policy."""

import math
import random


def weighted_numerator(per, weights, mask=None):
    import torch

    if per.ndim != 1:
        raise ValueError("Live per-example loss vector required")
    weights = torch.as_tensor(weights, device=per.device, dtype=per.dtype).detach()
    if mask is None:
        mask = torch.ones_like(weights, dtype=torch.bool)
    else:
        mask = torch.as_tensor(mask, device=per.device, dtype=torch.bool).detach()
    if weights.shape != per.shape or mask.shape != per.shape:
        raise ValueError("Row shapes differ")
    if not bool(torch.isfinite(weights).all()) or bool((weights <= 0).any()):
        raise ValueError("Positive finite weights required")
    selected = weights[mask]
    denominator = float(selected.double().sum())
    # An empty branch must never acquire a zero gradient (AdamW would decay it).
    if denominator == 0:
        return per.new_zeros(()), 0.0
    return (per[mask] * selected).sum(), denominator


def training_batches(cfg, completed_updates=0):
    updates = math.ceil(cfg["total_rows"] / cfg["batch_size"])
    if (
        type(completed_updates) is not int
        or not 0 <= completed_updates <= updates * cfg["stop_after_epoch"]
    ):
        raise ValueError("Invalid resume update cursor")
    for epoch in range(completed_updates // updates + 1, cfg["stop_after_epoch"] + 1):
        rows = list(range(cfg["total_rows"]))
        random.Random(cfg["seed"] + epoch).shuffle(rows)
        start = (
            completed_updates % updates
            if epoch == completed_updates // updates + 1
            else 0
        )
        for i in range(start, updates):
            yield epoch, rows[i * cfg["batch_size"] : (i + 1) * cfg["batch_size"]]


def lr_scale(completed, cfg):
    total = math.ceil(cfg["total_rows"] / cfg["batch_size"]) * cfg["scheduler_epochs"]
    if type(completed) is not int or not 0 <= completed < total:
        raise ValueError("Scheduler cursor out of range")
    update = completed + 1
    warm = cfg["warmup_updates"]
    return (
        update / warm
        if update <= warm
        else cfg["minimum_lr_ratio"]
        + (1 - cfg["minimum_lr_ratio"])
        * (1 + math.cos(math.pi * (update - warm) / (total - warm)))
        / 2
    )


def retain_epoch(epoch):
    return epoch in (10, 20) or 30 <= epoch <= 60
