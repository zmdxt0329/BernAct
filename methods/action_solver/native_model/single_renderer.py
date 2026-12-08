"""Frozen dual-centered RVT-2 vision, joint readout, and one coefficient field."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from pose_field.field_decoding import ContinuousFields
from pose_field.local_frontend import FrozenLocalFrontend
from pose_field.network import CoarseOutput, pack_field
from pose_field.rendering import ObservationRenderer, LocalObservationRenderer
from pose_field.spatial_readout import _CrossBlock


def local_state(proprio, centers, scale=4.0):
    """Express the measured EEF position in the predicted field frame, without clipping."""
    state = proprio.clone()
    state[:, :3] = (proprio[:, :3] - centers.to(proprio)) * scale
    return state


class SingleRenderer(LocalObservationRenderer):
    """Reuse official global/centered reprojection without the legacy 27-crop setup."""

    def __init__(self, domain_config, vision_config, device="cuda:0", backend=None):
        ObservationRenderer.__init__(
            self, domain_config, vision_config, device, backend
        )
        if tuple(domain_config["grid"]) != (1, 1, 1):
            raise ValueError("One field root required")
        self.local_scale = float(domain_config.get("local_scale", 4.0))
        if self.local_scale != 4.0:
            raise ValueError("Both views use the agreed scale4")
        self.context = float(domain_config["crop_context"])
        self.signature.update(
            version="single_root_dual_center_official10_v1",
            local_scale=4.0,
            large_cloud="whole_current_cloud_reprojection",
            hand_center="measured_current_eef",
            hand_encoder="same_frozen_mvt2",
            field_root_count=1,
        )


class JointReadout(nn.Module):
    """Three full two-branch attention blocks followed by one state-query readout."""

    def __init__(
        self,
        input_channels=128,
        embed_dim=512,
        num_heads=8,
        ffn_dim=2048,
        dropout=0.1,
        output_dim=768,
    ):
        super().__init__()
        self.config = dict(
            input_channels=input_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            output_dim=output_dim,
            joint_self_attention_blocks=3,
            query_attention_blocks=1,
        )
        self.memory_projection = nn.Linear(input_channels, embed_dim)
        self.position_projection = nn.Linear(3, embed_dim)
        self.branch_embeddings = nn.Parameter(torch.empty(2, embed_dim))
        nn.init.normal_(self.branch_embeddings, std=0.02)
        self.state_projection = nn.Linear(13, embed_dim)
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.fusion_blocks = nn.ModuleList(
            [_CrossBlock(embed_dim, num_heads, ffn_dim, dropout) for _ in range(3)]
        )
        self.read_block = _CrossBlock(embed_dim, num_heads, ffn_dim, dropout)
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, output_dim)

    def _tokens(self, features, branch):
        batch, views, channels, height, width = features.shape
        memory = features.permute(0, 1, 3, 4, 2).reshape(batch, -1, channels)
        axes = [
            torch.linspace(-1, 1, n, device=features.device, dtype=features.dtype)
            for n in (views, height, width)
        ]
        positions = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        return (
            self.memory_projection(memory)
            + self.position_projection(positions)[None]
            + self.branch_embeddings[branch][None, None]
        )

    def forward(self, big, hand, state):
        memory = torch.cat((self._tokens(big, 0), self._tokens(hand, 1)), dim=1)
        for block in self.fusion_blocks:
            if self.training and torch.is_grad_enabled():
                memory = checkpoint(
                    block, memory, memory, use_reentrant=False, preserve_rng_state=True
                )
            else:
                memory = block(memory, memory)
        query = self.query + self.state_projection(state)[:, None]
        query = self.read_block(query, memory)
        return self.output_projection(self.output_norm(query))[:, 0]


class CoefficientHead(nn.Module):
    def __init__(self, hidden_dims=(1024, 2048, 2048, 1024)):
        super().__init__()
        layers = []
        nin = 781
        for width in hidden_dims:
            layers.extend((nn.Linear(nin, width), nn.SiLU()))
            nin = width
        layers.append(nn.Linear(nin, 540))
        self.layers = nn.Sequential(*layers)
        nn.init.normal_(self.layers[-1].weight, std=0.01)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, embedding, state):
        return self.layers(torch.cat((embedding, state), dim=-1))


class SingleFieldPolicy(nn.Module):
    def __init__(
        self,
        vision_config,
        domain_config,
        readout_config=None,
        head_config=None,
        *,
        frontend=None,
        renderer=None,
    ):
        super().__init__()
        options = dict(vision_config)
        for name in (
            "backend",
            "freeze_global",
            "freeze_large_local",
            "region_pretrained_stage",
            "local_region_chunk_size",
            "local_activation_checkpointing",
        ):
            options.pop(name, None)
        self.frontend = FrozenLocalFrontend(options) if frontend is None else frontend
        self.frontend.requires_grad_(False)
        self.frontend.eval()
        self.readout = JointReadout(**dict(readout_config or {}))
        self.head = CoefficientHead(**dict(head_config or {}))
        self.domain_config = dict(domain_config)
        self.renderer = renderer
        self.config = dict(
            vision=dict(vision_config),
            domain=self.domain_config,
            joint_readout=self.readout.config,
            head=dict(head_config or {}),
            field_roots=1,
            coefficient_count=540,
            relative_state="4*(p_eef-c_big)",
        )
        self.register_buffer(
            "decoder_boxes",
            torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]], dtype=torch.float64),
            persistent=False,
        )

    def train(self, mode=True):
        super().train(mode)
        self.frontend.eval()
        return self

    def _renderer(self, device):
        if self.renderer is None:
            self.renderer = SingleRenderer(
                self.domain_config, self.config["vision"], device=device
            )
        return self.renderer

    @torch.no_grad()
    def encode_frozen(self, global_images, points, colors, proprio, language_features):
        self.frontend.eval()
        renderer = self._renderer(global_images.device)
        main = self.frontend(
            global_images, points, colors, proprio, language_features, renderer
        )
        hand_images = renderer.render_large(points, colors, proprio[:, :3])
        hand = self.frontend.local_encoder(hand_images, language_features, proprio)
        return dict(
            centers=main["centers"].detach(),
            big_features=main["local_features"].detach(),
            hand_features=hand.detach(),
        )

    def forward(
        self,
        global_images,
        points,
        colors,
        proprio,
        boxes=None,
        language_features=None,
        frozen_features=None,
    ):
        frozen = (
            self.encode_frozen(
                global_images, points, colors, proprio, language_features
            )
            if frozen_features is None
            else frozen_features
        )
        centers = (
            frozen["centers"].detach().to(device=proprio.device, dtype=torch.float32)
        )
        state = local_state(proprio, centers)
        embedding = self.readout(frozen["big_features"], frozen["hand_features"], state)
        raw = self.head(embedding, state)
        field = pack_field(raw[:, None].to(device="cpu", dtype=torch.float64))
        # Native compatibility metadata aliases the only learned field; no base/residual is generated.
        return ContinuousFields(
            CoarseOutput(field), field, self.decoder_boxes, centers, 4.0
        )
