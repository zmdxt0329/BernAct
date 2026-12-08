"""Gradient, optimizer, and batch checks for spatial-memory training."""

from collections import Counter
import math
import os
from pathlib import Path

import joint_common as C
from joint_components import COMPONENTS


def validate_counts(counts, updates, exposures, cfg):
    budget = C.plan(cfg)
    if counts != Counter(
        {row: budget["epochs"] for row in range(budget["total_rows"])}
    ):
        raise ValueError("Every logical TRAIN row must occur exactly cfg epochs times")
    if updates != budget["total_updates"] or exposures != budget["total_exposures"]:
        raise ValueError("Full joint training budget incomplete")
    canonical = Counter()
    for row, count in counts.items():
        canonical[row % cfg["n_base"]] += count
    if canonical != Counter(
        {row: budget["each_canonical_exposures"] for row in range(cfg["n_base"])}
    ):
        raise ValueError(
            "Every canonical TRAIN row must have all five variants each epoch"
        )


def _finite(torch, items, stage):
    bad, grouped = [], {}
    for name, value in items:
        if value is None:
            bad.append(name)
        else:
            grouped.setdefault(str(value.device), []).append(
                (name, torch.isfinite(value.detach()).all())
            )
    for values in grouped.values():
        flags = torch.stack([flag for _, flag in values]).cpu().tolist()
        bad.extend(name for (name, _), flag in zip(values, flags) if not flag)
    if bad:
        raise FloatingPointError(stage + ": " + repr(bad))


def _frozen(branch):
    return dict(
        [
            (name, value)
            for name, value in branch.model.named_parameters()
            if not value.requires_grad
        ]
        + [("buffer:" + name, value) for name, value in branch.model.named_buffers()]
    )


def _memory(torch, device):
    return dict(
        allocated=torch.cuda.memory_allocated(device),
        reserved=torch.cuda.memory_reserved(device),
        peak_allocated=torch.cuda.max_memory_allocated(device),
        peak_reserved=torch.cuda.max_memory_reserved(device),
        scope="this_process_torch_allocator",
    )


def _optimizer_tensors(optimizer, torch):
    return (
        (str(index) + "." + key, value)
        for index, state in enumerate(optimizer.state.values())
        for key, value in state.items()
        if torch.is_tensor(value)
    )


def _first_native_gradient(branch, torch):
    gradients = {
        name: float(value.grad.detach().double().norm())
        for name, value in branch.named.items()
    }
    proof = branch.last_gate
    if branch.component in ("global", "local"):
        values = [value for name, value in gradients.items() if name.endswith("lora_B")]
        bad_a = any(
            value != 0 for name, value in gradients.items() if name.endswith("lora_A")
        )
        bad_b = not values or (
            any(value <= 0 for value in values)
            if branch.component == "local"
            else not any(value > 0 for value in values)
        )
        if bad_a or bad_b:
            raise ValueError(
                "Native fresh zero-A/live-B LoRA gradient rule failed: "
                + branch.component
            )
    elif branch.component == "field":
        for prefix in (
            "readout",
            "head.b_head",
            "head.F_head",
            "head.position_heatmap",
            "head.rotation_auxiliary",
        ):
            if not any(
                value > 0
                for name, value in gradients.items()
                if name.startswith(prefix + ".")
            ):
                raise ValueError("Live native FIELD group gradient required: " + prefix)
        rotation = [
            value
            for name, value in gradients.items()
            if name.startswith("head.rotation_correction.")
        ]
        if len(rotation) < 2 or any(value <= 0 for value in rotation[-2:]):
            raise ValueError(
                "Live identity rotation final weight/bias gradient required"
            )
        qgrad = proof.geometry_context["qhat"].grad
        _finite(
            torch,
            [("same_forward_qhat_gradient", qgrad)],
            "Native FIELD geometry gradient",
        )
        qnorm = float(qgrad.detach().double().norm())
        if qnorm <= 0:
            raise ValueError("Live same-forward FIELD qhat gradient required")
        proof = dict(qhat_gradient_norm=qnorm)
    return dict(per_parameter_norm64=gradients, native_gate=proof)


def gradient_gate(branches, torch, first=False):
    """Preserve native clipping policy; reject nonfinite/missing branch gradients."""
    receipts = {}
    for component in COMPONENTS:
        branch = branches[component]
        valid_count = branch.last_valid_count
        if valid_count == 0:
            if any(value.grad is not None for value in branch.named.values()):
                raise ValueError(
                    "All-invalid branch must have no gradients or AdamW update: "
                    + component
                )
            receipts[component] = dict(
                active=False,
                logical_count=branch.last_logical_count,
                valid_count=0,
                gradient_norm_before_clip=None,
                frozen_gradients_absent=True,
                clipping=None,
                optimizer_update_skipped=True,
            )
            continue
        _finite(
            torch,
            ((name, value.grad) for name, value in branch.named.items()),
            component + "_gradient",
        )
        if any(
            value.grad is not None
            for value in branch.model.parameters()
            if not value.requires_grad
        ):
            raise ValueError("Frozen parameter acquired gradient: " + component)
        norms = torch.stack(
            [value.grad.detach().float().norm() for value in branch.named.values()]
        )
        norm = float(norms.norm())
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(
                "All four components need finite nonzero gradient: " + component
            )
        item = dict(
            gradient_norm_before_clip=norm,
            finite=True,
            nonzero=True,
            parameter_tensors=len(branch.named),
            frozen_gradients_absent=True,
            clipping=1.0 if component == "global" else None,
            active=True,
            logical_count=branch.last_logical_count,
            valid_count=valid_count,
        )
        if first.get(component, False) if isinstance(first, dict) else first:
            item.update(_first_native_gradient(branch, torch))
        if component == "global":
            item["clip_return"] = float(
                torch.nn.utils.clip_grad_norm_(
                    list(branch.named.values()), 1.0, error_if_nonfinite=True
                )
            )
        receipts[component] = item
    return receipts


def _adam_receipt(branches, optimizer, expected_steps):
    result = {}
    for component, branch in branches.items():
        expected_step = (
            expected_steps[component]
            if isinstance(expected_steps, dict)
            else expected_steps
        )
        states = [
            optimizer.state.get(parameter, {}) for parameter in branch.named.values()
        ]
        steps = sorted({float(state["step"]) for state in states if "step" in state})
        if expected_step == 0:
            if any(states):
                raise ValueError(
                    "Never-active component must have no Adam state: " + component
                )
            result[component] = dict(
                state_entries=0,
                steps=[],
                component_optimizer_steps=0,
                active_this_update=False,
                all_match_recorded_component_updates=True,
            )
            continue
        if (
            len(states) != len(branch.named)
            or any("step" not in state for state in states)
            or steps != [float(expected_step)]
        ):
            raise ValueError(
                "Each native Adam state must advance exactly once: " + component
            )
        result[component] = dict(
            state_entries=len(states),
            steps=steps,
            component_optimizer_steps=expected_step,
            active_this_update=branch.last_valid_count > 0,
            all_match_recorded_component_updates=True,
        )
    return result


def _json_value(value):
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite log value")
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "detach"):
        tensor = value.detach()
        if tensor.numel() == 1:
            return _json_value(float(tensor))
        return dict(
            shape=list(tensor.shape),
            mean=_json_value(float(tensor.double().mean())),
            minimum=_json_value(float(tensor.min())),
            maximum=_json_value(float(tensor.max())),
        )
    raise TypeError("Unsupported JSON diagnostic type: " + type(value).__name__)


def _save_torch(torch, path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(
            "Fresh training must preserve existing checkpoint: " + str(path)
        )
    temporary = path.with_name(path.name + ".tmp." + str(os.getpid()))
    torch.save(payload, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def microbatches(rows, size):
    """Fixed physical cap; retain every logical row including each partial tail."""
    if type(size) is not int or size < 1:
        raise ValueError("Physical microbatch size must be a positive integer")
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])
