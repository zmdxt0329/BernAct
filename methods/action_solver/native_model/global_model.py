"""Runtime-only private position model; no original policy is imported."""


def build_model(suffix_state, official, *, trained=None):
    import torch
    from torch import nn
    from .global_adapter import LateSuffix, make_reference, anchored_features
    from . import global_head as h

    SEED = 20260922
    HEAD_SHA = h.OFFICIAL_STATE_SHA256
    state = official.get("state_dict", {})
    if (
        official.get("schema") != "official_global_position_head_v1"
        or official.get("source_prefix") != "mvt1.up0."
        or official.get("head_state_sha256") != HEAD_SHA
        or h.state_digest(state) != HEAD_SHA
        or len(state) != 10
        or sum(x.numel() for x in state.values()) != 1636069
        or any(x.dtype != torch.float32 for x in state.values())
    ):
        raise ValueError("Strict original official MVT1 up0 required")

    class PrivateGlobalPosition(nn.Module):
        def __init__(self):
            super().__init__()
            self.live = LateSuffix().load_frozen_state(suffix_state)
            self.reference = make_reference(self.live)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED)
                self.head = h.OfficialCoarseHead().float()
            self.head.load_state_dict(state, strict=True)
            self.verify_u0 = True
            self.last_u0_receipt = None
            if h.state_digest(self.head.state_dict()) != HEAD_SHA:
                raise ValueError("Official U0 mismatch")

        def position_features(self, prefix, old_global, *, verify=False):
            info = {} if verify else None
            result = anchored_features(
                self.live,
                self.reference,
                prefix,
                old_global,
                verify=verify,
                diagnostics=info,
            )
            if verify:
                self.last_u0_receipt = info
            return result

        def forward(self, prefix, old_global):
            features = self.position_features(prefix, old_global, verify=self.verify_u0)
            self.verify_u0 = False
            with torch.autocast(features.device.type, enabled=False):
                logits = self.head(features)
            if (
                logits.dtype != torch.float32
                or tuple(logits.shape) != (len(prefix), 3, 224, 224)
                or not bool(torch.isfinite(logits).all())
            ):
                raise ValueError("Finite native FP32 global logits required")
            return logits

    model = PrivateGlobalPosition()
    names = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(names) != 22 or sum(p.numel() for p in names.values()) != 1693413:
        raise ValueError("Only official10+LoRA12 trainables required")
    if trained is not None:
        if set(trained) != set(names):
            raise ValueError("Exactly22 private checkpoint tensors required")
        with torch.no_grad():
            for k, p in names.items():
                t = trained[k]
                if (
                    t.shape != p.shape
                    or t.dtype != p.dtype
                    or not bool(torch.isfinite(t).all())
                ):
                    raise ValueError("Private checkpoint tensor mismatch: " + k)
                p.copy_(t)
        model.verify_u0 = False
    return model


def frozen_digest(model):
    from .global_head import state_digest

    return state_digest(
        {n: p for n, p in model.named_parameters() if not p.requires_grad}
    )


def trainable_state(model):
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def gradient_receipt(model, *, initial=False):
    import torch

    rows = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise ValueError("Frozen tensor has gradient: " + n)
            continue
        if (
            p.grad is None
            or p.grad.dtype != torch.float32
            or not bool(torch.isfinite(p.grad).all())
        ):
            raise ValueError("Private gradient missing/nonfinite: " + n)
        rows.append(
            dict(
                name=n,
                norm=float(p.grad.double().norm()),
                nonzero=int(torch.count_nonzero(p.grad)),
            )
        )
    if len(rows) != 22 or not any(
        r["nonzero"] for r in rows if r["name"].endswith("lora_B")
    ):
        raise ValueError("Actual private B gradient signal required")
    if initial and any(r["nonzero"] for r in rows if r["name"].endswith("lora_A")):
        raise ValueError("Bzero U0 must have zero A gradients")
    return dict(
        all22_present_finite_fp32=True,
        private_B_nonzero=True,
        initial_A_zero=initial,
        common_logit_bias_zero_allowed=True,
        rows=rows,
    )
