"""Official head plus optional private native LoRA; no full policy constructor."""

import copy
import torch
from torch import nn

from .spatial_position import NativePositionHead, JointPositionMoment
from .local_adapter import LatePositionSuffix


class PositionDelta(nn.Module):
    def __init__(self, suffix):
        super().__init__()
        self.live = suffix
        self.reference = copy.deepcopy(suffix).requires_grad_(False)
        self.train(False)
        for a, b in zip(self.live.parameters(), self.reference.parameters()):
            if a.data_ptr() == b.data_ptr():
                raise ValueError("Reference storage aliases live suffix")

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, prefix, old_big, *, verify_zero=False):
        if prefix.dtype != torch.float16:
            raise ValueError("Use original saved FP16 prefix")
        # Both calls share exactly one explicit original FP16 autocast scope.
        with torch.autocast(device_type=old_big.device.type, dtype=torch.float16):
            live = self.live(prefix.detach())
            with torch.no_grad():
                reference = self.reference(prefix.detach())
        with torch.autocast(device_type=old_big.device.type, enabled=False):
            adapted = old_big.float() + (live.float() - reference.float())
        gate = None
        if verify_zero:
            gate = dict(
                live_reference_equal=torch.equal(live.detach(), reference),
                position_input_oldbig_float_equal=torch.equal(
                    adapted.detach(), old_big.float()
                ),
                grad_enabled=torch.is_grad_enabled(),
                live_requires_grad=live.requires_grad,
                reference_requires_grad=reference.requires_grad,
                live_dtype=str(live.dtype),
                reference_dtype=str(reference.dtype),
                prefix_dtype=str(prefix.dtype),
                adapted_dtype=str(adapted.dtype),
                suffix_amp=True,
                suffix_amp_dtype="torch.float16",
                same_autocast_scope=True,
            )
            if (
                not all(
                    gate[k]
                    for k in (
                        "live_reference_equal",
                        "position_input_oldbig_float_equal",
                        "grad_enabled",
                        "live_requires_grad",
                    )
                )
                or reference.requires_grad
            ):
                raise RuntimeError("First optimizer-step zero-anchor gate failed")
        return adapted, gate


class PrivatePositionBranch(nn.Module):
    def __init__(self, official_head_state, *, suffix=None):
        super().__init__()
        self.head = NativePositionHead()
        self.head.load_state_dict(official_head_state, strict=True)
        self.moment = JointPositionMoment(resolution=224)
        self.delta = PositionDelta(suffix) if suffix is not None else None

    def forward(self, old_big, prefix=None, *, verify_zero=False):
        if self.delta is None:
            if prefix is not None:
                raise ValueError("Head-only arm has no prefix path")
            adapted, gate = old_big.float(), None
        else:
            if prefix is None:
                raise ValueError("Private LoRA requires detached prefix")
            adapted, gate = self.delta(prefix, old_big, verify_zero=verify_zero)
        with torch.autocast(device_type=old_big.device.type, enabled=False):
            logits = self.head(adapted.float())
            q, diagnostics = self.moment(logits)
        diagnostics["zero_anchor_gate"] = gate
        return logits, q, diagnostics


def private_state(branch):
    return {
        name: p.detach().cpu().clone()
        for name, p in branch.named_parameters()
        if p.requires_grad
    }


def restore_private_state(branch, state):
    parameters = {name: p for name, p in branch.named_parameters() if p.requires_grad}
    if set(parameters) != set(state):
        raise ValueError("Strict private checkpoint names differ")
    with torch.no_grad():
        for name, param in parameters.items():
            value = state[name]
            if (
                value.shape != param.shape
                or value.dtype != param.dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError("Invalid private checkpoint tensor " + name)
            param.copy_(value)


def build_branch(arm, head_state, suffix_state=None):
    if arm not in ("private_lora", "head_only"):
        raise ValueError("Unknown private arm")
    suffix = None
    if arm == "private_lora":
        suffix = LatePositionSuffix().load_frozen_state(suffix_state)
    branch = PrivatePositionBranch(head_state, suffix=suffix)
    expected = (1693413, 22) if arm == "private_lora" else (1636069, 10)
    trainable = [p for p in branch.parameters() if p.requires_grad]
    if (sum(p.numel() for p in trainable), len(trainable)) != expected:
        raise ValueError("Only private head/LoRA may be trainable")
    return branch
