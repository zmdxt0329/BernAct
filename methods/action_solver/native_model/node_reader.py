"""27 projected nodal readers, shared20 point head, full free540 coefficient field.

The original policy is fully constructed first. Existing readout/head hidden
weights retain their constructor values; the xyz projection and20-output layer
are fresh. No task-specific head weights or GT locations are loaded here.
"""

import hashlib
import json

from . import node_geometry as geometry
from . import single_renderer as _original

torch = _original.torch
nn = _original.nn
BaseJointReadout = _original.JointReadout
EXPECTED_PARENT_U0 = "1f51c2a08c112a3e2c7172c741a26e6a26e648a1ac2216254c2c68b1219cce8f"
EXPECTED_FRONTEND = "39affd5ae261d55e7ac7de09e136bb1793b404e32cf12be53a7b5498dd7dd2c6"


def _tensor_hash(value):
    v = value.detach().cpu().contiguous()
    header = json.dumps(
        dict(shape=list(v.shape), dtype=str(v.dtype)), sort_keys=True
    ).encode()
    return hashlib.sha256(
        header + v.reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _hash_map(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def state_digest(state):
    return _hash_map({k: _tensor_hash(v) for k, v in sorted(state.items())})


def _extend_reader(reader):
    # Promote the already constructed object rather than reconstructing and
    # reinitializing its preserved projection/attention/output parameters.
    reader.__class__ = JointReadout
    reader.query_xyz_projection = nn.Linear(3, reader.config["embed_dim"], bias=False)
    reader.config.update(
        nodal_queries=27,
        memory_tokens_per_node=12,
        metadata="view,is_global,is_local_valid",
        local_validity="index_only_not_visibility",
        invalid_local="zero_raw_feature_and_metadata_minus1; no_attention_mask",
        sampler="native_inverse_distance_pixel_over14_geometry_FP32",
        point_values="standardized_residual_polynomial_not_Bernstein_controls",
    )
    reader.node_audit = dict(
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
    reader.last_node_audit = None
    return reader


class JointReadout(BaseJointReadout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _extend_reader(self)

    def node_descriptors(self, big, hand, state):
        B, V, C, H, W = big.shape
        if (
            hand.shape != big.shape
            or (V, H, W) != (3, 16, 16)
            or state.shape != (B, 13)
        ):
            raise ValueError(
                "Require aligned two branches [B,3,C,16,16] and state[B,13]"
            )
        q = geometry.node_xyz(device=big.device)[None].expand(B, -1, -1)
        big_local, bv = geometry.sample_views(big, q)
        # local_state[:3]=4*(p_eef-c_big), supplied from current observation.
        hand_local, hv = geometry.sample_views(
            hand, q - state[:, :3].detach().to(dtype=torch.float32)[:, None]
        )
        big_global = big.amax(dim=(-2, -1))[:, None].expand(-1, 27, -1, -1)
        hand_global = hand.amax(dim=(-2, -1))[:, None].expand(-1, 27, -1, -1)
        content = torch.cat((big_local, hand_local, big_global, hand_global), dim=2)
        view = big.new_tensor([-1.0, 0.0, 1.0]).view(1, 1, 3).expand(B, 27, -1)

        def local_metadata(valid):
            return torch.stack(
                (view, torch.zeros_like(view), valid.to(big.dtype) * 2 - 1), dim=-1
            )

        global_metadata = torch.stack(
            (view, torch.ones_like(view), torch.zeros_like(view)), dim=-1
        )
        metadata = torch.cat(
            (local_metadata(bv), local_metadata(hv), global_metadata, global_metadata),
            dim=2,
        )
        return content, metadata, torch.cat((bv, hv), dim=-1)

    def forward(self, big, hand, state):
        B = len(big)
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
        ).reshape(B * 27, 12, -1)
        for block in self.fusion_blocks:
            if self.training and torch.is_grad_enabled():
                memory = _original.checkpoint(
                    block, memory, memory, use_reentrant=False, preserve_rng_state=True
                )
            else:
                memory = block(memory, memory)
        xyz = geometry.node_xyz(
            device=state.device, dtype=self.query_xyz_projection.weight.dtype
        )
        query = (
            self.query[:, None]
            + self.state_projection(state)[:, None, None]
            + self.query_xyz_projection(xyz)[None, :, None]
        ).reshape(B * 27, 1, -1)
        query = self.read_block(query, memory)
        embedding = self.output_projection(self.output_norm(query))[:, 0].reshape(
            B, 27, -1
        )
        self.last_node_audit = dict(
            batch_size=B,
            nodes=27,
            memory_tokens_per_node=12,
            local_valid=valid.detach(),
            descriptor_dtype=str(content.dtype),
            geometry_dtype="torch.float32",
            embedding_shape=list(embedding.shape),
        )
        return embedding


class SingleFieldPolicy(_original.SingleFieldPolicy):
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
        # Critically, the full original540 head is initialized before any new RNG.
        super().__init__(
            vision_config,
            domain_config,
            readout_config,
            head_config,
            frontend=frontend,
            renderer=renderer,
        )
        original_state = self.state_dict()
        hashes = {k: _tensor_hash(v) for k, v in sorted(original_state.items())}
        parent_digest = _hash_map(hashes)
        frontend_digest = _hash_map(
            {
                k[len("frontend.") :]: v
                for k, v in hashes.items()
                if k.startswith("frontend.")
            }
        )
        if frontend is None:
            if (
                parent_digest != EXPECTED_PARENT_U0
                or frontend_digest != EXPECTED_FRONTEND
            ):
                raise ValueError(
                    "Original fresh parent constructor/frontend identity mismatch before nodal replacement"
                )
        parent_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        parent_tensors = sum(1 for p in self.parameters() if p.requires_grad)
        _extend_reader(self.readout)
        last = self.head.layers[-1]
        new_last = nn.Linear(last.in_features, 20)
        nn.init.normal_(new_last.weight, std=0.01)
        nn.init.zeros_(new_last.bias)
        self.head.layers[-1] = new_last
        self.config.update(
            joint_readout=self.readout.config,
            head=dict(
                head_config or {},
                output_per_node=20,
                output_interpretation="standardized_residual_point_values",
            ),
            field_roots=1,
            coefficient_count=540,
            nodal_queries=27,
        )
        self.node_initialization_audit = dict(
            parent_raw_U0_sha256=parent_digest,
            parent_frontend_sha256=frontend_digest,
            frontend_sha256=frontend_digest,
            parent_trainable_elements=parent_count,
            parent_trainable_tensors=parent_tensors,
            parent_expected_identity_enforced=frontend is None,
            trainable_elements=sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
            trainable_tensors=sum(1 for p in self.parameters() if p.requires_grad),
            new_trainable_elements=sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
            new_trainable_tensors=sum(1 for p in self.parameters() if p.requires_grad),
            readout_elements=sum(p.numel() for p in self.readout.parameters()),
            head_elements=sum(p.numel() for p in self.head.parameters()),
            physical_U0_equal_to_parent=False,
            raw_U0_equal_to_parent=False,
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
        state = _original.local_state(proprio, centers)
        embedding = self.readout(frozen["big_features"], frozen["hand_features"], state)
        state_nodes = state[:, None].expand(-1, 27, -1).reshape(-1, 13)
        values = self.head(
            embedding.reshape(-1, embedding.shape[-1]), state_nodes
        ).reshape(len(state), 27, 20)
        raw = geometry.nodes_to_raw540(values)
        field = _original.pack_field(raw[:, None])
        return _original.ContinuousFields(
            _original.CoarseOutput(field), field, self.decoder_boxes, centers, 4.0
        )


def model_types():
    return SingleFieldPolicy, _original.SingleRenderer
