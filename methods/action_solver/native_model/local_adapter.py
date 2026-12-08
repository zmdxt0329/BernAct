"""Private mvt2 blocks6/7 using the existing native transformer equations."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from pose_field.rvt2_vision import (
    _Attention,
    _FeedForward,
    _PreNorm,
    _DenseBlock,
    RVT2FeatureEncoder,
)

PREFIX_SHAPE = (845, 512)
BIG_SHAPE = (3, 128, 16, 16)
PRIVATE_SEED = 20261035


def lora_parameter_count(dim=512, rank=8):
    return (2 * rank * (7 * dim), 12)


class _LoRALinear(nn.Module):
    def __init__(self, base, *, rank, alpha, generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=generator)
        self.scale = alpha / rank

    def forward(self, x):
        return (
            self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        )


class LatePositionSuffix(nn.Module):
    """Two fixed native blocks with trainable rank8 Q, fusedKV and out factors.

    Defaults are the exact production845×512->3×128×16×16 contract. Smaller
    explicit dimensions are intended for CPU fixtures only. load_frozen_state
    consumes exactly native encoder keys layers.6/7.* and fc_aft_attn.*;
    it copies values into independent storage and never attaches teacher tensors.
    """

    def __init__(
        self,
        *,
        embed_dim=512,
        num_heads=8,
        output_channels=128,
        grid_size=16,
        language_length=77,
        rank=8,
        alpha=8,
        attention_implementation="sdpa",
    ):
        super().__init__()
        if rank != 8 or alpha != 8 or language_length != 77:
            raise ValueError("Protocol fixes rank8, alpha8 and all77 language tokens")
        if (
            embed_dim <= 0
            or num_heads <= 0
            or embed_dim % num_heads
            or output_channels <= 0
            or grid_size <= 0
            or attention_implementation not in ("sdpa", "eager")
        ):
            raise ValueError("Invalid suffix dimensions/attention implementation")
        self.embed_dim, self.output_channels = embed_dim, output_channels
        self.grid_size, self.language_length = grid_size, language_length
        self.prefix_shape = (language_length + 3 * grid_size**2, embed_dim)
        # Native constructors draw random base weights, too. fork_rng protects
        # original policy U0 RNG; no CUDA RNG is touched by this CPU construction.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(PRIVATE_SEED)
            self.layers = nn.ModuleDict(
                {
                    str(i): nn.ModuleList(
                        [
                            _PreNorm(
                                embed_dim,
                                _Attention(
                                    embed_dim, num_heads, 0.0, attention_implementation
                                ),
                            ),
                            _PreNorm(embed_dim, _FeedForward(embed_dim)),
                        ]
                    )
                    for i in (6, 7)
                }
            )
            self.fc_aft_attn = _DenseBlock(embed_dim, output_channels)
            self.requires_grad_(False)
            generator = torch.Generator(device="cpu").manual_seed(PRIVATE_SEED)
            for block in self.layers.values():
                attn = block[0].fn
                for name in ("to_q", "to_kv", "to_out"):
                    setattr(
                        attn,
                        name,
                        _LoRALinear(
                            getattr(attn, name),
                            rank=rank,
                            alpha=alpha,
                            generator=generator,
                        ),
                    )
        self._frozen_loaded = False
        self.train(False)

    def train(self, mode=True):
        # Evaluation mode controls stochastic behavior, not autograd.
        super().train(False)
        return self

    @staticmethod
    def _native_name(key):
        return (
            key.replace(".to_q.base.", ".to_q.")
            .replace(".to_kv.base.", ".to_kv.")
            .replace(".to_out.base.", ".to_out.")
        )

    def load_frozen_state(self, mapping):
        destinations = {
            self._native_name(k): v
            for k, v in self.state_dict().items()
            if ".lora_" not in k
        }
        if set(mapping) != set(destinations):
            raise ValueError(
                "Frozen suffix state must contain exactly native layers6/7 and projection keys"
            )
        for key, target in destinations.items():
            source = mapping[key]
            if (
                not isinstance(source, torch.Tensor)
                or source.shape != target.shape
                or source.dtype != target.dtype
                or not source.is_floating_point()
                or not bool(torch.isfinite(source).all())
            ):
                raise ValueError("Invalid frozen tensor: " + key)
        with torch.no_grad():
            for key, target in destinations.items():
                target.copy_(mapping[key])
        self._frozen_loaded = True
        return self

    def forward(self, prefix):
        if not self._frozen_loaded:
            raise RuntimeError(
                "Strict frozen teacher state must be loaded before suffix use"
            )
        if (
            not isinstance(prefix, torch.Tensor)
            or prefix.ndim != 3
            or tuple(prefix.shape[1:]) != self.prefix_shape
        ):
            raise ValueError(
                "Prefix must contain all language/image residual tokens with exact shape"
            )
        x = prefix
        for block in self.layers.values():
            x = RVT2FeatureEncoder._block(x, block)
        x = self.fc_aft_attn(x[:, self.language_length :])
        batch = prefix.shape[0]
        return (
            x.reshape(batch, 3, self.grid_size, self.grid_size, self.output_channels)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )


def encode_prefix(encoder, images, language, proprio, *, split_layer=5):
    """Run native encoder once; capture FF output PLUS its incoming residual.

    ModuleList blocks have no forward call in native encoder. Hooking the FF
    PreNorm captures its return before the outer residual add, so args[0] must
    be added to obtain the exact post-block state consumed by layer6.
    """
    if split_layer != 5 or len(encoder.layers) != 8 or encoder.intra_view_depth != 4:
        raise ValueError("Prefix protocol is post-layer5 of native8-layer encoder")
    if encoder.language_length != 77:
        raise ValueError("All77 contextual language tokens required")
    if any(module.training for module in encoder.modules()):
        raise ValueError("Teacher encoding requires eval mode")
    captured = []

    def capture(module, args, output):
        captured.append((output + args[0]).detach().clone())

    handle = encoder.layers[split_layer][1].register_forward_hook(capture)
    try:
        with torch.no_grad():
            final = encoder(images, language_features=language, proprio=proprio)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Exactly one post-layer5 residual capture required")
    prefix = captured[0]
    expected = (
        len(images),
        77 + 3 * (encoder.image_size // encoder.patch_size) ** 2,
        encoder.config["embed_dim"],
    )
    if tuple(prefix.shape) != expected or not bool(torch.isfinite(prefix).all()):
        raise ValueError("Invalid prefix tokens")
    if not bool(torch.isfinite(final).all()):
        raise ValueError("Nonfinite teacher output")
    return prefix, final.detach()
