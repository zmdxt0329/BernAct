"""Region-conditioned cross-attention over spatial visual tokens, without pooling."""

import torch
from torch import nn


class _CrossBlock(nn.Module):
    def __init__(self, dim, heads, mlp_dim, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query, memory):
        q = self.query_norm(query)
        m = self.memory_norm(memory)
        query = query + self.attention(q, m, m, need_weights=False)[0]
        return query + self.ff(self.ff_norm(query))


class RegionalSpatialReadout(nn.Module):
    def __init__(
        self,
        input_channels=128,
        embed_dim=256,
        depth=2,
        num_heads=8,
        mlp_dim=1024,
        dropout=0.1,
        output_dim=768,
    ):
        super().__init__()
        if embed_dim % num_heads or depth < 1 or output_dim != 768:
            raise ValueError(
                "V04 spatial readout requires valid attention and768D head interface"
            )
        self.input_channels = input_channels
        self.config = dict(
            input_channels=input_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            output_dim=output_dim,
        )
        self.memory_projection = nn.Linear(input_channels, embed_dim)
        self.position_projection = nn.Linear(3, embed_dim)
        self.geometry_projection = nn.Linear(19, embed_dim)
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [_CrossBlock(embed_dim, num_heads, mlp_dim, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, output_dim)

    def _read(self, features, boxes, proprio):
        batch, views, channels, height, width = features.shape
        if channels != self.input_channels:
            raise ValueError("Spatial feature channel mismatch")
        memory = features.permute(0, 1, 3, 4, 2).reshape(batch, -1, channels)
        view, row, col = torch.meshgrid(
            torch.linspace(-1, 1, views, device=features.device, dtype=features.dtype),
            torch.linspace(-1, 1, height, device=features.device, dtype=features.dtype),
            torch.linspace(-1, 1, width, device=features.device, dtype=features.dtype),
            indexing="ij",
        )
        position = torch.stack((view, row, col), -1).reshape(-1, 3)
        memory = (
            self.memory_projection(memory) + self.position_projection(position)[None]
        )
        state = proprio[:, None].expand(-1, boxes.shape[1], -1)
        query = self.geometry_projection(torch.cat((boxes, state), -1)) + self.query
        for block in self.blocks:
            query = block(query, memory)
        return self.output_projection(self.output_norm(query))

    def forward(self, features, boxes, proprio):
        if features.ndim not in (5, 6) or proprio.ndim != 2 or proprio.shape[1] != 13:
            raise ValueError("Expected spatial features and current [B,13] robot state")
        batch = features.shape[0]
        if boxes.ndim == 2:
            boxes = boxes[None].expand(batch, -1, -1)
        if (
            boxes.ndim != 3
            or boxes.shape[0] != batch
            or boxes.shape[-1] != 6
            or bool((boxes[..., 3:] <= 0).any())
        ):
            raise ValueError("Global region geometry must be [B,R,6] centers/widths")
        if features.ndim == 5:
            return self._read(features, boxes, proprio)
        regions = features.shape[1]
        if boxes.shape[1] != regions:
            raise ValueError("Fine feature/region count mismatch")
        read = self._read(
            features.flatten(0, 1),
            boxes.reshape(batch * regions, 1, 6),
            proprio.repeat_interleave(regions, 0),
        )
        return read.reshape(batch, regions, 768)
