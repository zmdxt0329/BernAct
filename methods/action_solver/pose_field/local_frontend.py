"""Frozen official global localization and one big-local feature extraction."""

import torch
from torch import nn
from .rvt2_vision import RVT2FeatureEncoder, RVT2HeatmapHead


class FrozenLocalFrontend(nn.Module):
    def __init__(self, vision_options):
        super().__init__()
        options = dict(vision_options)
        options.pop("pretrained_stage", None)
        options.pop("activation_checkpointing", None)
        self.global_encoder = RVT2FeatureEncoder(**options, pretrained_stage="mvt1")
        self.local_encoder = RVT2FeatureEncoder(**options, pretrained_stage="mvt2")
        self.heatmap_head = RVT2HeatmapHead(
            channels=self.global_encoder.output_channels,
            patch_size=self.global_encoder.patch_size,
            pretrained_checkpoint=options.get("pretrained_checkpoint"),
        )
        self.signature = dict(
            version="v04_frozen_local_frontend_1",
            vision=dict(self.global_encoder.config),
            global_load=self.global_encoder.load_audit,
            heatmap_load=self.heatmap_head.load_audit,
            local_load=self.local_encoder.load_audit,
            stage_scale=4.0,
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(
        self, global_images, points, colors, proprio, language_features, renderer
    ):
        self.eval()
        global_features = self.global_encoder(global_images, language_features, proprio)
        logits = self.heatmap_head(global_features)
        maps = logits.flatten(2).softmax(-1).reshape_as(logits)
        centers = renderer.heatmap_to_center(maps)
        if (
            not isinstance(centers, torch.Tensor)
            or centers.shape != (len(global_images), 3)
            or not bool(torch.isfinite(centers).all())
        ):
            raise ValueError("Official localization must return finite [B,3] centers")
        large_images = renderer.render_large(points, colors, centers)
        local = self.local_encoder(large_images, language_features, proprio)
        return dict(centers=centers.detach(), local_features=local.detach())
