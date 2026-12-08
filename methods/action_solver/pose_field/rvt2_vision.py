"""Feature-only RVT-2 trunk, initialized from the official two-stage weights.

The module and tensor names intentionally match ``mvt_single.MVT`` through
``fc_aft_attn``. No heatmap, predicted crop center, or official action decoder
is constructed. Architecture adapted from NVIDIA RVT (NVIDIA Source Code
License, upstream/RVT/LICENSE); equations and state layout follow that source.
PyTorch SDPA replaces the eager/xformers attention operation, without changing
weights. Activation checkpointing preserves dropout RNG during backward.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from bernact_paths import UPSTREAM, WORKSPACE, artifact_path


def _checkpoint_path(value):
    path = Path(value)
    if path.parts[:1] == ("upstream",):
        return UPSTREAM.joinpath(*path.parts[1:])
    return artifact_path(path if path.is_absolute() else WORKSPACE / path)


def official_proprio(proprio):
    """Current V04 state [p(3),R6(6),open,fingers(2),progress] -> official4."""
    if (
        not isinstance(proprio, torch.Tensor)
        or proprio.ndim != 2
        or proprio.shape[1] != 13
    ):
        raise ValueError("RVT-2 vision requires the current 13D V04 robot state")
    return proprio[:, 9:13]


class _DenseBlock(nn.Module):
    def __init__(self, inp, out, norm=False, activation=False):
        super().__init__()
        self.linear = nn.Linear(inp, out)
        self.norm = nn.GroupNorm(4, out) if norm else None
        self.activation = nn.LeakyReLU(0.02) if activation else None

    def forward(self, x):
        x = self.linear(x)
        x = self.norm(x) if self.norm is not None else x
        return self.activation(x) if self.activation is not None else x


class _Patchify(nn.Module):
    def __init__(self, channels, patch):
        super().__init__()
        self.conv2d = nn.Conv2d(
            10, channels, patch, stride=patch, padding=0, padding_mode="replicate"
        )
        self.norm = nn.GroupNorm(4, channels)
        self.activation = nn.LeakyReLU(0.02)

    def forward(self, x):
        return self.activation(self.norm(self.conv2d(x)))


class _GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class _FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 8), _GEGLU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim, heads, dropout, implementation):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        self.implementation = implementation

    def forward(self, x):
        batch, tokens, dim = x.shape
        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q, k, v = [
            t.reshape(batch, tokens, self.heads, dim // self.heads).transpose(1, 2)
            for t in (q, k, v)
        ]
        if self.implementation == "eager":
            attn = (q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1)
            out = self.dropout(attn) @ v
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0
            )
        return self.to_out(out.transpose(1, 2).reshape(batch, tokens, dim))


class _PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn, self.norm = fn, nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x))


class RVT2FeatureEncoder(nn.Module):
    """Independent full official trunk, feature output [B,3,128,16,16].

    Smaller dimensions are supported only for focused CPU tests without
    pretrained weights. Inputs are already rendered in official10 channel
    order; proprio has V04's full13 and CLIP has77 contextual512D tokens.
    """

    def __init__(
        self,
        *,
        views=3,
        image_size=224,
        patch_size=14,
        input_channels=10,
        embed_dim=512,
        depth=8,
        intra_view_depth=4,
        num_heads=8,
        output_channels=128,
        language_dim=512,
        language_length=77,
        dropout=0.1,
        im_channels=64,
        pretrained_checkpoint=None,
        pretrained_stage="mvt1",
        activation_checkpointing=False,
        attention_implementation="sdpa",
        **ignored,
    ):
        super().__init__()
        if ignored:
            raise ValueError(f"Unknown RVT-2 vision options: {sorted(ignored)}")
        if views != 3 or input_channels != 10 or image_size % patch_size:
            raise ValueError(
                "RVT-2 expects three 10-channel views and exact image patches"
            )
        if output_channels != 128 and im_channels == 64:
            raise ValueError("Official trunk output has128 channels")
        if depth <= 0 or not 0 < intra_view_depth < depth or embed_dim % num_heads:
            raise ValueError("Invalid attention depth or head dimensions")
        if attention_implementation not in ("sdpa", "eager"):
            raise ValueError("attention_implementation must be sdpa or eager")
        self.views, self.output_channels = views, 2 * im_channels
        self.activation_checkpointing = bool(activation_checkpointing)
        self.image_size, self.patch_size = image_size, patch_size
        self.language_length, self.language_dim = language_length, language_dim
        self.intra_view_depth = intra_view_depth
        self.config = dict(
            views=views,
            image_size=image_size,
            patch_size=patch_size,
            input_channels=input_channels,
            embed_dim=embed_dim,
            depth=depth,
            intra_view_depth=intra_view_depth,
            num_heads=num_heads,
            output_channels=2 * im_channels,
            language_dim=language_dim,
            language_length=language_length,
            dropout=dropout,
            im_channels=im_channels,
            pretrained_checkpoint=pretrained_checkpoint,
            pretrained_stage=pretrained_stage,
            activation_checkpointing=bool(activation_checkpointing),
            attention_implementation=attention_implementation,
        )
        grid = image_size // patch_size
        self.pos_encoding = nn.Parameter(
            torch.randn(1, 3 * grid * grid, 2 * im_channels)
        )
        self.proprio_preprocess = _DenseBlock(4, im_channels, True, True)
        self.patchify = _Patchify(im_channels, patch_size)
        self.lang_preprocess = _DenseBlock(language_dim, 2 * im_channels, True, True)
        self.fc_bef_attn = _DenseBlock(2 * im_channels, embed_dim)
        self.fc_aft_attn = _DenseBlock(embed_dim, 2 * im_channels)
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _PreNorm(
                            embed_dim,
                            _Attention(
                                embed_dim, num_heads, dropout, attention_implementation
                            ),
                        ),
                        _PreNorm(embed_dim, _FeedForward(embed_dim)),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.load_audit = None
        if pretrained_checkpoint is not None:
            self.load_pretrained(pretrained_checkpoint, pretrained_stage)

    def load_pretrained(self, path, stage):
        if stage not in ("mvt1", "mvt2"):
            raise ValueError("pretrained_stage must be mvt1 or mvt2")
        path = _checkpoint_path(path)
        source = torch.load(path, map_location="cpu", weights_only=False, mmap=True)[
            "model_state"
        ]
        needed = self.state_dict()
        prefix = stage + "."
        selected = {
            key: source[prefix + key] for key in needed if prefix + key in source
        }
        if len(selected) != len(needed):
            raise ValueError(
                f"Missing pretrained trunk tensors: {sorted(set(needed) - set(selected))}"
            )
        self.load_state_dict(selected, strict=True)
        self.load_audit = dict(
            checkpoint=str(path),
            stage=stage,
            loaded_tensors=len(selected),
            loaded_parameters=sum(p.numel() for p in self.parameters()),
            excluded_official_tensors=sum(k.startswith(prefix) for k in source)
            - len(selected),
            feature_output="[B,3,128,16,16] before heatmap/action decoders",
        )

    @staticmethod
    def _block(x, block):
        attention, ff = block
        x = attention(x) + x
        return ff(x) + x

    def forward(self, images, language_features=None, proprio=None):
        expected = (3, 10, self.image_size, self.image_size)
        if images.ndim != 5 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"RVT-2 images must have shape [B,{expected}]")
        batch = images.shape[0]
        if language_features is None or tuple(language_features.shape) != (
            batch,
            self.language_length,
            self.language_dim,
        ):
            raise ValueError("RVT-2 requires all contextual CLIP language tokens")
        state = official_proprio(proprio)
        if state.shape[0] != batch:
            raise ValueError("Robot state and images batch mismatch")
        grid = self.image_size // self.patch_size
        image = self.patchify(
            images.reshape(batch * 3, 10, self.image_size, self.image_size)
        )
        image = image.reshape(batch, 3, -1, grid, grid).transpose(1, 2)
        state = self.proprio_preprocess(state)[:, :, None, None, None]
        state = state.expand(-1, -1, 3, grid, grid)
        image = torch.cat((image, state), dim=1)
        image = image.permute(0, 2, 3, 4, 1).reshape(batch, 3 * grid * grid, -1)
        image = image + self.pos_encoding
        language = self.lang_preprocess(
            language_features.reshape(-1, self.language_dim)
        )
        language = language.reshape(batch, self.language_length, -1)
        x = self.fc_bef_attn(torch.cat((language, image), dim=1))
        lx, imgx = x[:, : self.language_length], x[:, self.language_length :]
        imgx = imgx.reshape(batch * 3, grid * grid, -1)
        for i, block in enumerate(self.layers):
            if i == self.intra_view_depth:
                imgx = imgx.reshape(batch, 3 * grid * grid, -1)
                imgx = torch.cat((lx, imgx), dim=1)
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                # Bind block now: late-bound loop closures would replay the last layer.
                imgx = checkpoint(
                    lambda x, b=block: self._block(x, b),
                    imgx,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                imgx = self._block(imgx, block)
        image = self.fc_aft_attn(imgx[:, self.language_length :])
        return (
            image.reshape(batch, 3, grid, grid, self.output_channels)
            .permute(0, 1, 4, 2, 3)
            .contiguous()
        )


class _ConvexUpSample(nn.Module):
    """Official RAFT convex upsampler, preserving all checkpoint key names."""

    def __init__(self, channels, up_ratio):
        super().__init__()
        self.in_dim, self.out_dim, self.up_ratio, self.up_kernel = (
            channels,
            1,
            up_ratio,
            3,
        )
        self.net_out = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * channels, 2 * channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * channels, 1, 3, padding=1),
        )
        self.net_mask = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * channels, up_ratio**2 * 9, 1),
        )

    def forward(self, x):
        batch, _, height, width = x.shape
        low = self.net_out(x)
        mask = (
            (0.1 * self.net_mask(x))
            .reshape(batch, 1, 9, self.up_ratio, self.up_ratio, height, width)
            .softmax(2)
        )
        low = F.unfold(low, kernel_size=[3, 3], padding=1).reshape(
            batch, 1, 9, 1, 1, height, width
        )
        result = (low * mask).sum(2).permute(0, 1, 4, 2, 5, 3)
        return result.reshape(batch, 1, height * self.up_ratio, width * self.up_ratio)


class RVT2HeatmapHead(nn.Module):
    """Frozen official mvt1 up0, called only to obtain its original heatmap."""

    def __init__(self, channels=128, patch_size=14, pretrained_checkpoint=None):
        super().__init__()
        self.up0 = _ConvexUpSample(channels, patch_size)
        self.load_audit = None
        if pretrained_checkpoint is not None:
            path = _checkpoint_path(pretrained_checkpoint)
            source = torch.load(
                path, map_location="cpu", weights_only=False, mmap=True
            )["model_state"]
            wanted = self.state_dict()
            state = {
                key: source["mvt1." + key] for key in wanted if "mvt1." + key in source
            }
            if len(state) != len(wanted):
                raise ValueError("Official heatmap checkpoint is incomplete")
            self.load_state_dict(state, strict=True)
            self.load_audit = dict(
                checkpoint=str(path),
                stage="mvt1.up0",
                loaded_tensors=len(state),
                loaded_parameters=sum(p.numel() for p in self.parameters()),
            )

    def forward(self, features):
        batch, views, channels, height, width = features.shape
        result = self.up0(features.reshape(batch * views, channels, height, width))
        return result.reshape(batch, views, result.shape[-2], result.shape[-1])
