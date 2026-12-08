"""Original detached frozen2061 attachment, joint optimizer support.

The collision objective is deliberately disjoint from all native actor graphs.
"""

import hashlib
import json
import torch
from . import collision_features as feature_core
from native_model.collision import CollisionHead, standardize

FEATURE_CONTRACT = feature_core.CONTRACT


def json_sha(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def make_head(seed=20260922):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return CollisionHead(2061)


def fit_statistics(x):
    return feature_core.fit_statistics(x, split="train")


def statistics_sha(statistics):
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {k: v for k, v in statistics.items() if k not in ("mean", "std")},
            sort_keys=True,
        ).encode()
    )
    for key in ("mean", "std"):
        value = statistics[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def validate_cache_alignment(
    records, manifest, targets, *, n_base=11953, expected_counts=(6072, 5881)
):
    labels = feature_core.validate_records(
        records, n_base=n_base, expected_counts=expected_counts
    )
    if (
        json_sha([r["sample_id"] for r in records]) != manifest["uid_order_sha256"]
        or [r["task"] for r in records] != manifest["tasks"]
        or targets.tolist() != labels
        or manifest["label_counts"] != [labels.count(0), labels.count(1)]
    ):
        raise ValueError(
            "Collision cache/native TRAIN UID/task/label alignment differs"
        )
    return labels


def ce_sum(logits, targets):
    return torch.nn.functional.cross_entropy(logits, targets, reduction="sum")


def normalize(parameters, denominators):
    for name, values in parameters.items():
        denominator = denominators[name]
        for p in values:
            if denominator:
                if p.grad is None:
                    raise ValueError("Active gradient missing: " + name)
                p.grad.div_(denominator)
            elif p.grad is not None:
                raise ValueError("All-invalid component acquired gradient: " + name)


def add_head_group(optimizer, head):
    named = dict(head.named_parameters())
    seen = {id(p) for g in optimizer.param_groups for p in g["params"]}
    if any(id(p) in seen for p in named.values()):
        raise ValueError("Duplicate collision optimizer ownership")
    optimizer.add_param_group(
        dict(
            params=list(named.values()),
            param_names=["collision." + n for n in named],
            component="collision",
            native_group_index=0,
            lr=1e-4,
            _schedule_peak=1e-4,
            weight_decay=1e-4,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    )
    return named


class CollisionBranch:
    component = "collision"

    def __init__(self, model, digest):
        self.model = model
        self.named = dict(model.named_parameters())
        self.digest = digest
        self.last_valid_count = 0
        self.last_logical_count = 0
        self.last_valid_rows = []
        self._native_forward_count = 0

    def forward_rows(self, rows, features, targets, statistics):
        self.last_valid_rows = list(rows)
        self.last_valid_count = len(rows)
        self.last_logical_count = len(rows)
        device = next(self.model.parameters()).device
        x = features[rows].to(device).float().detach()
        y = targets[rows].to(device).long()
        numerator = ce_sum(self.model(standardize(x, statistics)), y)
        self._native_forward_count += 1
        return numerator / len(rows), numerator

    def release_batch(self):
        pass


def forward_joint(
    components, branches, inputs, rows, epoch, features, targets, statistics
):
    result = components.forward_joint(branches, inputs, rows, epoch)
    loss, num = branches["collision"].forward_rows(rows, features, targets, statistics)
    result["losses"]["collision"] = loss
    result["backward_loss"] = result["backward_loss"] + num.to(
        result["backward_loss"].device
    )
    result["total_loss"] = result["total_loss"] + loss.to(result["total_loss"].device)
    result["weighted_denominators"]["collision"] = float(len(rows))
    result["effective_batch_sizes"]["collision"] = len(rows)
    result["eligible_row_ids"]["collision"] = list(rows)
    return result


def head_gradient_gate(branch):
    if not branch.last_valid_count:
        if any(p.grad is not None for p in branch.named.values()):
            raise ValueError("All-invalid collision has gradients")
        return dict(
            active=False,
            optimizer_update_skipped=True,
            valid_count=0,
            frozen_gradients_absent=True,
        )
    norms = {
        name: float(p.grad.detach().double().norm()) if p.grad is not None else None
        for name, p in branch.named.items()
    }
    if any(v is None or not torch.isfinite(torch.tensor(v)) for v in norms.values()):
        raise ValueError("Missing/nonfinite collision gradient")
    total = sum(v * v for v in norms.values()) ** 0.5
    if total <= 0:
        raise ValueError("Collision gradient must be nonzero")
    return dict(
        active=True,
        finite=True,
        nonzero=True,
        gradient_norm_before_clip=total,
        per_parameter_norm64=norms,
        parameter_tensors=len(norms),
        valid_count=branch.last_valid_count,
        frozen_gradients_absent=True,
        clipping=None,
    )


def ce_disjoint_proof(numerator, actor_parameters, head):
    selected = [
        (name + "." + key, p)
        for name, parameters in actor_parameters.items()
        for key, p in parameters.items()
    ]
    heads = list(head.parameters())
    grads = torch.autograd.grad(
        numerator,
        [p for n, p in selected] + heads,
        retain_graph=True,
        allow_unused=True,
    )
    if any(g is not None for g in grads[: len(selected)]):
        raise ValueError("Collision CE must be disjoint from native actors")
    norms = [
        float(g.detach().double().norm()) if g is not None else 0.0
        for g in grads[len(selected) :]
    ]
    if not all(torch.isfinite(torch.tensor(norms))) or sum(norms) <= 0:
        raise ValueError("Live collision CE gradient missing")
    return dict(
        loss="CE_sum",
        all_actor_gradients_absent=True,
        actor_tensors=len(selected),
        head_tensor_norms=norms,
        normal_grad_untouched=True,
        attachment="original_frozen2061_TRAIN_standardization",
    )
