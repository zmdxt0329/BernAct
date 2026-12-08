"""Independent native last2 equations; no encoder/policy/runtime imports.
State layout follows project/v04/pose_field/rvt2_vision.py (upstream RVT license).
Only tiny synthetic dimensions are exercised by local CPU tests.
"""

import copy, math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def math_sdpa():
    from torch.nn.attention import sdpa_kernel, SDPBackend

    with sdpa_kernel(SDPBackend.MATH):
        yield


class Dense(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.linear = nn.Linear(a, b)

    def forward(self, x):
        return self.linear(x)


class GEGLU(nn.Module):
    def forward(self, x):
        a, g = x.chunk(2, dim=-1)
        return a * F.gelu(g)


class FeedForward(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d * 8), GEGLU(), nn.Linear(d * 4, d))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.heads = h
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_kv = nn.Linear(d, d * 2, bias=False)
        self.to_out = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, -1)
        q, k, v = [
            t.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)
            for t in (q, k, v)
        ]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.to_out(out.transpose(1, 2).reshape(b, n, d))


class PreNorm(nn.Module):
    def __init__(self, d, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.fn(self.norm(x))


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=generator)

    def forward(self, x):
        return (
            self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        )


class LateSuffix(nn.Module):
    def __init__(
        self, *, dim=512, heads=8, channels=128, grid=16, language=77, rank=8, alpha=8
    ):
        super().__init__()
        if min(dim, heads, channels, grid, language, rank, alpha) <= 0 or dim % heads:
            raise ValueError("Invalid native suffix dimensions")
        self.dim, self.channels, self.grid, self.language = (
            dim,
            channels,
            grid,
            language,
        )
        self.loaded = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20260922)
            self.layers = nn.ModuleDict(
                {
                    str(i): nn.ModuleList(
                        [
                            PreNorm(dim, Attention(dim, heads)),
                            PreNorm(dim, FeedForward(dim)),
                        ]
                    )
                    for i in (6, 7)
                }
            )
            self.fc_aft_attn = Dense(dim, channels)
            self.requires_grad_(False)
            g = torch.Generator(device="cpu").manual_seed(20260922)
            for block in self.layers.values():
                for k in ("to_q", "to_kv", "to_out"):
                    setattr(
                        block[0].fn,
                        k,
                        LoRALinear(getattr(block[0].fn, k), rank, alpha, g),
                    )
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    @staticmethod
    def native_name(k):
        for n in ("to_q", "to_kv", "to_out"):
            k = k.replace("." + n + ".base.", "." + n + ".")
        return k

    def native_state(self):
        return {
            self.native_name(k): v.detach().clone()
            for k, v in self.state_dict().items()
            if ".lora_" not in k
        }

    def load_frozen_state(self, state):
        dest = {
            self.native_name(k): v
            for k, v in self.state_dict().items()
            if ".lora_" not in k
        }
        if set(dest) != set(state):
            raise ValueError("Exact native MVT1 suffix keys required")
        for k, v in dest.items():
            s = state[k]
            if (
                not isinstance(s, torch.Tensor)
                or s.shape != v.shape
                or s.dtype != v.dtype
                or not bool(torch.isfinite(s).all())
            ):
                raise ValueError("Native suffix shape/dtype/finite mismatch: " + k)
        with torch.no_grad():
            for k, v in dest.items():
                v.copy_(state[k])
        self.loaded = True
        return self

    def forward(self, prefix):
        if (
            not self.loaded
            or prefix.ndim != 3
            or tuple(prefix.shape[1:]) != (self.language + 3 * self.grid**2, self.dim)
        ):
            raise ValueError("Loaded native suffix and exact prefix required")
        with torch.autocast(prefix.device.type, enabled=False), math_sdpa():
            x = prefix.float()
            for attn, ff in self.layers.values():
                x = attn(x) + x
                x = ff(x) + x
            x = self.fc_aft_attn(x[:, self.language :])
            return (
                x.reshape(len(x), 3, self.grid, self.grid, self.channels)
                .permute(0, 1, 4, 2, 3)
                .contiguous()
            )


def make_reference(live):
    return copy.deepcopy(live).requires_grad_(False).eval()


def anchored_features(live, reference, prefix, old, *, verify=False, diagnostics=None):
    with torch.no_grad():
        ref = reference(prefix)
    actual = live(prefix)
    if (
        actual.shape != old.shape
        or ref.shape != actual.shape
        or actual.dtype != torch.float32
        or ref.dtype != torch.float32
    ):
        raise ValueError("Exact FP32 suffix/anchor shapes required")
    delta = actual - ref
    result = old.float() + delta
    if verify or diagnostics is not None:
        info = dict(
            shape=list(result.shape),
            live_dtype=str(actual.dtype),
            reference_dtype=str(ref.dtype),
            anchor_dtype=str(result.dtype),
            live_reference_value_equal=torch.equal(actual.detach(), ref),
            delta_nonzero_elements=int(torch.count_nonzero(delta.detach())),
            anchor_value_equal=torch.equal(result.detach(), old.float()),
            anchor_byte_equal=torch.equal(
                result.detach().contiguous().view(torch.uint8),
                old.float().contiguous().view(torch.uint8),
            ),
        )
        if diagnostics is not None:
            diagnostics.update(info)
        if verify and (
            not info["live_reference_value_equal"]
            or info["delta_nonzero_elements"] != 0
            or not info["anchor_value_equal"]
        ):
            raise RuntimeError(
                "Actual U0 live/no-grad reference/zero-delta/value anchor mismatch"
            )
    # Signed-zero byte differences are recorded, never repaired with a gradient mask.
    return result


def optimizer_groups(model):
    groups = []
    for prefix, lr in [("head.", 1e-5), ("live.", 1e-4)]:
        for decay in (1e-4, 0.0):
            params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad
                and n.startswith(prefix)
                and (0.0 if p.ndim <= 1 or n.endswith(".bias") else 1e-4) == decay
            ]
            if params:
                groups.append(
                    dict(params=params, lr=lr, lr_base=lr, weight_decay=decay)
                )
    ids = [id(p) for g in groups for p in g["params"]]
    want = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != want:
        raise ValueError("Every private trainable exactly once required")
    return groups


def capture_residual(encoder, call):
    if len(encoder.layers) != 8:
        raise ValueError("Native8-layer post5 protocol required")
    got = []
    handle = encoder.layers[5][1].register_forward_hook(
        lambda module, args, out: got.append((out + args[0]).detach().clone())
    )
    try:
        with torch.no_grad():
            final = call()
    finally:
        handle.remove()
    if len(got) != 1:
        raise ValueError("Exactly one post-layer5 residual capture required")
    return got[0], final.detach()


def capture_prefix(encoder, images, language, proprio):
    if (
        encoder.config["pretrained_stage"] != "mvt1"
        or len(encoder.layers) != 8
        or encoder.intra_view_depth != 4
        or encoder.language_length != 77
        or any(m.training for m in encoder.modules())
    ):
        raise ValueError("Native MVT1 eval8/intra4/all77 contract")
    prefix, final = capture_residual(
        encoder, lambda: encoder(images, language_features=language, proprio=proprio)
    )
    if tuple(prefix.shape) != (len(images), 845, 512):
        raise ValueError("Exact native global post-layer5 shape required")
    return prefix, final
