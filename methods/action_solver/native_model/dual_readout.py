"""Fresh dual node readers with 24,282,132 or 74,851,348 trainable values.

Fixed S geometry and descriptors are reused without alteration. Each node has
shared fusion and two independent query/read/output paths. The b head consumes
zp/state; the F head consumes live zp/zR/state. Outputs are standardized point
values, followed by S's exact CPU64 inverse. External training code alone applies
the original TRAIN100 mean and sigma.
"""

from . import node_reader as S

torch, nn, geometry = S.torch, S.nn, S.geometry
EXPECTED_FRONTEND = S.EXPECTED_FRONTEND
ARMS = ("dual24", "dual75")


def architecture(arm):
    """Return an independent JSON-safe specification; no model or RNG use."""
    if arm not in ARMS:
        raise ValueError(f"Unknown dual-capacity arm: {arm}")
    small = arm == "dual24"
    return dict(
        arm=arm,
        readout_config=dict(
            input_channels=128,
            embed_dim=512,
            num_heads=8,
            ffn_dim=2048,
            dropout=0.1,
            output_dim=768,
            fusion_depth=3 if small else 5,
            read_depth=1 if small else 4,
        ),
        head_config=dict(
            hidden_dims=[1024, 1024, 1024, 512]
            if small
            else [1536, 2048, 2048, 2048, 1536]
        ),
        trainable_elements=24282132 if small else 74851348,
        trainable_tensors=108 if small else 224,
        readout_elements=16635904 if small else 41863168,
        head_elements=7646228 if small else 32988180,
        b_head_elements=3425794 if small else 15891970,
        F_head_elements=4220434 if small else 17096210,
        frontend_sha256=EXPECTED_FRONTEND,
    )


class JointReadout(nn.Module):
    # Keep the exact S sampler, raw-channel maxima, ordering and hand offset.
    node_descriptors = S.JointReadout.node_descriptors

    def __init__(
        self,
        input_channels=128,
        embed_dim=512,
        num_heads=8,
        ffn_dim=2048,
        dropout=0.1,
        output_dim=768,
        fusion_depth=3,
        read_depth=1,
    ):
        super().__init__()
        if embed_dim % num_heads or fusion_depth < 1 or read_depth < 1:
            raise ValueError(
                "Require valid attention heads and positive fusion/read depths"
            )
        self.config = dict(
            input_channels=input_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            output_dim=output_dim,
            fusion_depth=fusion_depth,
            read_depth=read_depth,
            nodal_queries=27,
            memory_tokens_per_node=12,
            output_paths=2,
            metadata="view,is_global,is_local_valid",
            local_validity="index_only_not_visibility",
            invalid_local="zero_raw_feature_and_metadata_minus1; no_attention_mask",
            sampler="native_inverse_distance_pixel_over14_geometry_FP32",
            point_values="standardized_residual_polynomial_not_Bernstein_controls",
        )
        self.memory_projection = nn.Linear(input_channels, embed_dim)
        self.position_projection = nn.Linear(3, embed_dim)
        self.branch_embeddings = nn.Parameter(torch.empty(2, embed_dim))
        nn.init.normal_(self.branch_embeddings, std=0.02)
        self.state_projection = nn.Linear(13, embed_dim)
        self.query_xyz_projection = nn.Linear(3, embed_dim, bias=False)
        self.fusion_blocks = nn.ModuleList(
            [
                S._original._CrossBlock(embed_dim, num_heads, ffn_dim, dropout)
                for _ in range(fusion_depth)
            ]
        )
        self.position_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.rotation_query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_read_blocks = nn.ModuleList(
            [
                S._original._CrossBlock(embed_dim, num_heads, ffn_dim, dropout)
                for _ in range(read_depth)
            ]
        )
        self.rotation_read_blocks = nn.ModuleList(
            [
                S._original._CrossBlock(embed_dim, num_heads, ffn_dim, dropout)
                for _ in range(read_depth)
            ]
        )
        self.position_output_norm = nn.LayerNorm(embed_dim)
        self.rotation_output_norm = nn.LayerNorm(embed_dim)
        self.position_output_projection = nn.Linear(embed_dim, output_dim)
        self.rotation_output_projection = nn.Linear(embed_dim, output_dim)
        self.node_audit = dict(
            nodes=27,
            memory_tokens_per_node=12,
            order=[
                "big_local_3",
                "hand_local_3",
                "big_raw_channel_max_3",
                "hand_raw_channel_max_3",
            ],
            view_order=["top", "front", "right"],
            query_axes=[-0.875, 0.0, 0.875],
            hand_coordinates="q_big - local_state[:3]",
            validity="2D_index_only_not_visibility",
            inverse_condition2=geometry.INVERSE_CONDITION2,
            inverse_operator_norm2=geometry.INVERSE_OPERATOR_NORM2,
        )
        self.last_node_audit = None

    def _block(self, block, query, memory):
        if self.training and torch.is_grad_enabled():
            return S._original.checkpoint(
                block, query, memory, use_reentrant=False, preserve_rng_state=True
            )
        return block(query, memory)

    def forward(self, big, hand, state):
        batch = len(big)
        content, metadata, valid = self.node_descriptors(big, hand, state)
        branch = torch.cat(
            (
                self.branch_embeddings[0].expand(3, -1),
                self.branch_embeddings[1].expand(3, -1),
                self.branch_embeddings[0].expand(3, -1),
                self.branch_embeddings[1].expand(3, -1),
            ),
            dim=0,
        )
        memory = (
            self.memory_projection(content)
            + self.position_projection(metadata)
            + branch[None, None]
        ).reshape(batch * 27, 12, -1)
        for block in self.fusion_blocks:
            memory = self._block(block, memory, memory)
        xyz = geometry.node_xyz(
            device=state.device, dtype=self.query_xyz_projection.weight.dtype
        )
        shared_query = (
            self.state_projection(state)[:, None, None]
            + self.query_xyz_projection(xyz)[None, :, None]
        )
        position = (self.position_query[:, None] + shared_query).reshape(
            batch * 27, 1, -1
        )
        rotation = (self.rotation_query[:, None] + shared_query).reshape(
            batch * 27, 1, -1
        )
        for block in self.position_read_blocks:
            position = self._block(block, position, memory)
        for block in self.rotation_read_blocks:
            rotation = self._block(block, rotation, memory)
        zp = self.position_output_projection(self.position_output_norm(position))[
            :, 0
        ].reshape(batch, 27, -1)
        zR = self.rotation_output_projection(self.rotation_output_norm(rotation))[
            :, 0
        ].reshape(batch, 27, -1)
        self.last_node_audit = dict(
            batch_size=batch,
            nodes=27,
            memory_tokens_per_node=12,
            local_valid=valid.detach(),
            descriptor_dtype=str(content.dtype),
            geometry_dtype="torch.float32",
            embedding_shape=[batch, 27, 2, zp.shape[-1]],
            position_embedding_shape=list(zp.shape),
            rotation_embedding_shape=list(zR.shape),
        )
        return zp, zR


def _mlp(input_dim, hidden_dims, output_dim):
    layers = []
    for width in hidden_dims:
        layers.extend((nn.Linear(input_dim, width), nn.SiLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    result = nn.Sequential(*layers)
    nn.init.normal_(result[-1].weight, std=0.01)
    nn.init.zeros_(result[-1].bias)
    return result


class CoefficientHead(nn.Module):
    def __init__(self, embedding_dim=768, hidden_dims=(1024, 1024, 1024, 512)):
        super().__init__()
        self.b_head = _mlp(embedding_dim + 13, hidden_dims, 2)
        self.F_head = _mlp(embedding_dim * 2 + 13, hidden_dims, 18)

    def forward(self, embedding, state):
        zp, zR = embedding
        if zp.ndim != 3 or zp.shape != zR.shape or zp.shape[1] != 27:
            raise ValueError("Require two aligned [B,27,D] node embeddings")
        if state.shape != (len(zp), 13):
            raise ValueError("Require current observation state [B,13]")
        state_nodes = state[:, None].expand(-1, 27, -1)
        b = self.b_head(torch.cat((zp, state_nodes), dim=-1))
        F = self.F_head(torch.cat((zp, zR, state_nodes), dim=-1))
        return torch.cat((b, F), dim=-1)


class SingleFieldPolicy(S._original.SingleFieldPolicy):
    arm = None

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
        spec = architecture(self.arm)
        reader_options = dict(spec["readout_config"])
        reader_options.update(readout_config or {})
        head_options = dict(spec["head_config"])
        head_options.update(head_config or {})
        # Reuse only the original observation/frontend setup. Reassignment below
        # unregisters both discarded modules, so no obsolete parameters survive.
        super().__init__(
            vision_config, domain_config, frontend=frontend, renderer=renderer
        )
        frontend_digest = S.state_digest(self.frontend.state_dict())
        if frontend is None and frontend_digest != EXPECTED_FRONTEND:
            raise ValueError("Official frozen frontend identity mismatch")
        self.readout = JointReadout(**reader_options)
        self.head = CoefficientHead(
            embedding_dim=reader_options["output_dim"], **head_options
        )
        named = [(name, p) for name, p in self.named_parameters() if p.requires_grad]
        elements = sum(p.numel() for _, p in named)
        tensors = len(named)
        if (
            reader_options == spec["readout_config"]
            and head_options == spec["head_config"]
        ):
            if (elements, tensors) != (
                spec["trainable_elements"],
                spec["trainable_tensors"],
            ):
                raise ValueError("Dual-capacity production parameter count mismatch")
        self.config.update(
            arm=self.arm,
            joint_readout=self.readout.config,
            head=dict(
                head_options,
                output_per_node=20,
                b_outputs=2,
                F_outputs=18,
                F_input="live_zp,zR,current_state",
                output_interpretation="standardized_residual_point_values",
            ),
            field_roots=1,
            coefficient_count=540,
            nodal_queries=27,
        )
        self.capacity_initialization_audit = dict(
            arm=self.arm,
            trainable_elements=elements,
            trainable_tensors=tensors,
            frontend_sha256=frontend_digest,
            frontend_expected_identity_enforced=frontend is None,
            frontend_frozen=all(
                not p.requires_grad for p in self.frontend.parameters()
            ),
            readout_elements=sum(p.numel() for p in self.readout.parameters()),
            head_elements=sum(p.numel() for p in self.head.parameters()),
            b_head_elements=sum(p.numel() for p in self.head.b_head.parameters()),
            F_head_elements=sum(p.numel() for p in self.head.F_head.parameters()),
            training_checkpoint_loaded=False,
            fresh_action_modules=True,
            raw_U0_equal_to_parent=False,
            physical_U0_equal_to_parent=False,
            output_coordinates="27x20 standardized point values -> CPU64 inverse -> raw540 -> external original mu+sigma",
            inverse_condition2=geometry.INVERSE_CONDITION2,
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
        state = S._original.local_state(proprio, centers)
        embedding = self.readout(frozen["big_features"], frozen["hand_features"], state)
        values = self.head(embedding, state)
        raw = geometry.nodes_to_raw540(values)
        field = S._original.pack_field(raw[:, None])
        return S._original.ContinuousFields(
            S._original.CoarseOutput(field), field, self.decoder_boxes, centers, 4.0
        )


class Dual24Policy(SingleFieldPolicy):
    arm = "dual24"


class Dual75Policy(SingleFieldPolicy):
    arm = "dual75"


def model_types(arm):
    architecture(arm)
    return (
        Dual24Policy if arm == "dual24" else Dual75Policy
    ), S._original.SingleRenderer
