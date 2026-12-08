"""Causal spatial memory and detached training hooks for the FIELD and Axis heads."""

import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


def squared_ray_distance(query, keys, query_rays=None, key_rays=None):
    """Batched point/line or line/line squared distances without fake depths.

    A zero direction means an observed 3D point. Nonzero directions identify
    projection rays in the common scene coordinate system; directions may have
    been rotated with the saved anchor transform. Infinite projection lines
    model orthographic cameras, whose depth is not inferred here.
    """
    qr = (
        torch.zeros_like(query)
        if query_rays is None
        else F.normalize(query_rays, dim=-1)
    )
    kr = torch.zeros_like(keys) if key_rays is None else F.normalize(key_rays, dim=-1)
    q_line = qr.square().sum(-1) > 0.5
    k_line = kr.square().sum(-1) > 0.5
    distance = (
        query.square().sum(-1, keepdim=True)
        + keys.square().sum(-1)[:, None]
        - 2 * torch.bmm(query, keys.transpose(1, 2))
    ).clamp_min(0.0)
    along_key = torch.bmm(query, kr.transpose(1, 2)) - (keys * kr).sum(-1)[:, None]
    point_to_key = (distance - along_key.square()).clamp_min(0.0)
    along_query = (query * qr).sum(-1)[:, :, None] - torch.bmm(qr, keys.transpose(1, 2))
    point_to_query = (distance - along_query.square()).clamp_min(0.0)
    cosine = torch.bmm(qr, kr.transpose(1, 2))
    cross_norm2 = (1 - cosine.square()).clamp_min(0.0)
    # delta dot (query_direction cross key_direction), expanded as six bmm
    # terms to avoid allocating [B,Q,K,3] for the large Axis attention grid.
    qx, qy, qz = query.unbind(-1)
    ax, ay, az = qr.unbind(-1)
    kx, ky, kz = keys.unbind(-1)
    bx, by, bz = kr.unbind(-1)

    def outer(left, right):
        return left[:, :, None] * right[:, None, :]

    triple = (
        outer(qx * ay - qy * ax, bz)
        + outer(qz * ax - qx * az, by)
        + outer(qy * az - qz * ay, bx)
        + outer(ax, ky * bz - kz * by)
        + outer(ay, kz * bx - kx * bz)
        + outer(az, kx * by - ky * bx)
    )
    line_distance = torch.where(
        cross_norm2 > 1e-6, triple.square() / cross_norm2.clamp_min(1e-6), point_to_key
    )
    both_lines = q_line[:, :, None] & k_line[:, None, :]
    distance = torch.where(k_line[:, None, :], point_to_key, distance)
    distance = torch.where(q_line[:, :, None], point_to_query, distance)
    return torch.where(both_lines, line_distance, distance).clamp_min(0.0)


class _Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.width, self.heads = width, heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, queries, memory, bias):
        batch = len(queries)

        def heads(value):
            return value.reshape(
                batch, -1, self.heads, self.width // self.heads
            ).transpose(1, 2)

        result = F.scaled_dot_product_attention(
            heads(self.query(queries)),
            heads(self.key(memory)),
            heads(self.value(memory)),
            attn_mask=bias[:, None],
            dropout_p=0.0,
        )
        return self.output(
            result.transpose(1, 2).reshape(batch, len(queries[0]), self.width)
        )


class SpatialMemory(nn.Module):
    """One shared width256 encoder and spatial query reader for both heads."""

    def __init__(self, memory_kind="spatial", width=256, axis_grid=8, heads=4):
        super().__init__()
        if memory_kind != "spatial" or width != 256:
            raise ValueError("Spatial memory with hidden width 256 required")
        if axis_grid not in (4, 8, 16) or width % heads:
            raise ValueError(
                "Supported Axis attention grid4/8/16 and compatible heads required"
            )
        self.memory_kind, self.width, self.axis_grid = memory_kind, width, axis_grid
        self.token_projection = nn.Linear(128, width)
        self.position_projection = nn.Linear(3, width)
        self.ray_projection = nn.Linear(3, width, bias=False)
        self.time_projection = nn.Linear(1, width)
        self.state_projection = nn.Linear(13, width)
        self.confidence_projection = nn.Linear(1, width)
        self.view_embedding = nn.Embedding(4, width)
        self.encoder_norm = nn.LayerNorm(width)
        self.encoder_ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )
        self.query_feature_projection = nn.Linear(128, width)
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.reader = _Attention(width, heads)
        self.output_norm = nn.LayerNorm(width)
        self.field_adapter = nn.Linear(width, 512)
        self.axis_adapter = nn.Linear(width, 128)
        self.distance_scale = nn.Parameter(torch.tensor(1.0))
        for adapter in (self.field_adapter, self.axis_adapter):
            nn.init.zeros_(adapter.weight)
            nn.init.zeros_(adapter.bias)
        xyz = torch.tensor([-0.875, 0.0, 0.875])
        self.register_buffer(
            "field_xyz",
            torch.stack(torch.meshgrid(xyz, xyz, xyz, indexing="ij"), -1).reshape(
                27, 3
            ),
            persistent=False,
        )
        # Native feature indices are projected with coordinate/14, yielding the
        # 16-patch relation index=8*(local+1). Pool cells use mean raw indices.
        index = (torch.arange(axis_grid) + 0.5) * (16 / axis_grid) - 0.5
        row, col = torch.meshgrid(index, index, indexing="ij")
        rightward, upward = col / 8 - 1, 1 - row / 8
        zero = torch.zeros_like(row)
        planes = torch.stack(
            (
                torch.stack((rightward, upward, zero), -1),
                torch.stack((zero, rightward, upward), -1),
                torch.stack((-rightward, zero, upward), -1),
            )
        )
        rays = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.register_buffer("axis_planes", planes.reshape(-1, 3), persistent=False)
        self.register_buffer(
            "axis_rays",
            rays[:, None].expand(-1, axis_grid**2, -1).reshape(-1, 3),
            persistent=False,
        )
        self.register_buffer(
            "axis_views",
            torch.arange(3)[:, None].expand(-1, axis_grid**2).reshape(-1),
            persistent=False,
        )

    def architecture_metadata(self):
        return dict(
            schema="causal_scene_ray_or_object_track_memory_v1",
            memory_kind=self.memory_kind,
            width=self.width,
            max_decisions=4,
            field_context_shape=["B", 27, 512],
            axis_context_shape=["B", 3, 128, 16, 16],
            axis_attention_grid=[self.axis_grid, self.axis_grid],
            axis_resize="bilinear_align_corners_false_to16x16",
            spatial_geometry="point_to_rotated_ray_and_ray_to_ray_distance",
            track_geometry="measured_3D_points_with_causal_same_identity_attention",
            track_auxiliary_inputs=[],
            learned_feature_cache=False,
            output_adapter_initialization="zeros",
            parameter_tensors=len(list(self.parameters())),
            parameter_elements=sum(
                parameter.numel() for parameter in self.parameters()
            ),
        )

    def encode(self, payload, lengths=None):
        parameter = self.token_projection.weight

        def value(name, dtype=None):
            result = payload[name]
            if not isinstance(result, torch.Tensor):
                raise ValueError("Tensor memory field required: " + name)
            return result.detach().to(device=parameter.device, dtype=dtype)

        tokens = value("tokens", parameter.dtype)
        if (
            tokens.ndim != 4
            or tokens.shape[-1] != 128
            or not 1 <= tokens.shape[1] <= 4
            or not tokens.shape[0]
            or not tokens.shape[2]
        ):
            raise ValueError("Observed memory tokens[B,1..4,N,128] required")
        batch, steps, count, _ = tokens.shape
        lengths = payload.get("lengths") if lengths is None else lengths
        if (
            not isinstance(lengths, torch.Tensor)
            or lengths.device.type != "cpu"
            or lengths.dtype != torch.long
            or lengths.shape != (batch,)
            or bool(((lengths < 1) | (lengths > steps)).any())
        ):
            raise ValueError("CPU int64 valid memory lengths[B] required")
        valid = value("valid")
        views = value("view_ids")
        positions, state = (
            value("positions", parameter.dtype),
            value("proprio", parameter.dtype),
        )
        times = value("time_offsets", parameter.dtype)
        if (
            valid.dtype != torch.bool
            or valid.shape != (batch, steps, count)
            or views.dtype != torch.long
            or views.shape != valid.shape
            or positions.shape != (batch, steps, count, 3)
            or state.shape != (batch, steps, 13)
            or times.shape != (batch, steps)
        ):
            raise ValueError("Aligned observed memory geometry/state metadata required")
        time_valid = (
            torch.arange(steps, device=parameter.device)[None]
            < lengths.to(parameter.device)[:, None]
        )
        valid = valid & time_valid[:, :, None]
        active_times = times[time_valid]
        if (
            not bool(torch.isfinite(active_times).all())
            or bool((active_times > 0).any())
            or bool(((times[:, 1:] < times[:, :-1]) & time_valid[:, 1:]).any())
            or bool(
                (
                    times.gather(1, (lengths.to(parameter.device) - 1)[:, None]) != 0
                ).any()
            )
        ):
            raise ValueError(
                "Causal oldest-to-current times ending at zero; future inputs forbidden"
            )
        if bool(((views[valid] < 0) | (views[valid] > 2)).any()):
            raise ValueError("Spatial patches require source view IDs in 0..2")
        confidence = (
            value("confidence", parameter.dtype)
            if "confidence" in payload
            else tokens.new_ones(valid.shape)
        )
        if confidence.shape != valid.shape:
            raise ValueError("Aligned patch confidence required")
        if "ray_directions" in payload:
            rays = value("ray_directions", parameter.dtype)
        else:
            directions = tokens.new_tensor(
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            )
            rays = directions[views.clamp_min(0)]
        if rays.shape != positions.shape:
            raise ValueError("Aligned scene projection ray directions required")
        for name, tensor in (
            ("tokens", tokens),
            ("positions", positions),
            ("rays", rays),
            ("confidence", confidence),
        ):
            if not bool(torch.isfinite(tensor[valid]).all()):
                raise ValueError("Finite observed " + name + " required")
        if not bool(torch.isfinite(state[time_valid]).all()):
            raise ValueError("Finite observed proprioception required")
        tokens = torch.where(valid[..., None], tokens, 0.0)
        positions = torch.where(valid[..., None], positions, 0.0)
        rays = F.normalize(torch.where(valid[..., None], rays, 0.0), dim=-1)
        state = torch.where(time_valid[..., None], state, 0.0)
        times = torch.where(time_valid, times, 0.0)
        confidence = torch.where(valid, confidence, 0.0)
        encoded = (
            self.token_projection(tokens)
            + self.position_projection(positions)
            + self.ray_projection(rays)
            + self.view_embedding((views + 1).clamp(0, 3))
            + self.time_projection(times[..., None])[:, :, None]
            + self.state_projection(state)[:, :, None]
            + self.confidence_projection(confidence[..., None])
        )
        encoded = encoded + self.encoder_ff(self.encoder_norm(encoded))
        encoded = encoded.flatten(1, 2)
        flat_valid = valid.flatten(1)
        encoded = torch.where(flat_valid[..., None], encoded, 0.0)
        return dict(
            memory=encoded,
            valid=flat_valid,
            positions=positions.flatten(1, 2),
            rays=rays.flatten(1, 2),
            confidence=confidence.flatten(1),
            has_memory=flat_valid.any(-1),
            lengths=lengths,
        )

    def _read(self, encoded, query, positions, rays=None):
        memory, valid = encoded["memory"], encoded["valid"]
        # A safe null key prevents all-masked SDPA rows. It is eligible only for
        # empty histories, and those rows' final residuals are explicitly zero.
        memory = torch.cat((memory, memory.new_zeros((len(memory), 1, self.width))), 1)
        valid = torch.cat((valid, ~encoded["has_memory"][:, None]), 1)
        key_positions = torch.cat(
            (encoded["positions"], positions.new_zeros((len(positions), 1, 3))), 1
        )
        key_rays = torch.cat(
            (encoded["rays"], positions.new_zeros((len(positions), 1, 3))), 1
        )
        geometry = squared_ray_distance(positions, key_positions, rays, key_rays)
        confidence = torch.cat(
            (encoded["confidence"], positions.new_ones((len(positions), 1))), 1
        )
        bias = (
            -F.softplus(self.distance_scale) * geometry
            + confidence.clamp_min(1e-6).log()[:, None]
        ).masked_fill(~valid[:, None], -torch.inf)
        result = self.reader(self.query_norm(query), self.memory_norm(memory), bias)
        return self.output_norm(query + result)

    def _packet(self, packet):
        parameter = self.token_projection.weight
        center = packet["centers"].detach().to(parameter)
        state = packet["proprio"].detach().to(parameter)
        if (
            center.ndim != 2
            or center.shape[-1] != 3
            or state.shape != (len(center), 13)
        ):
            raise ValueError("Current observed centers[B,3] and proprio[B,13] required")
        return center, state

    def field_context(self, encoded, current_field_packet):
        center, state = self._packet(current_field_packet)
        big = current_field_packet["big_features"].detach().to(center)
        hand = current_field_packet["hand_features"].detach().to(center)
        if big.shape != (len(center), 3, 128, 16, 16) or hand.shape != big.shape:
            raise ValueError(
                "Native current FIELD big/hand maps[B,3,128,16,16] required"
            )
        xyz = self.field_xyz.to(center)
        positions = center[:, None] + xyz[None] / 4
        local_hand = xyz[None] - 4 * (state[:, :3] - center)[:, None]
        local_big = xyz[None].expand(len(center), -1, -1)

        def sample(features, points):
            x, y, z = points.unbind(-1)
            coordinates = torch.stack(
                (
                    torch.stack((8 * (x + 1), 8 * (1 - y)), -1),
                    torch.stack((8 * (y + 1), 8 * (1 - z)), -1),
                    torch.stack((8 * (1 - x), 8 * (1 - z)), -1),
                ),
                1,
            )
            grid = (coordinates * (2 / 15) - 1).reshape(-1, 27, 1, 2)
            sampled = F.grid_sample(
                features.reshape(-1, 128, 16, 16),
                grid,
                align_corners=True,
                mode="bilinear",
                padding_mode="zeros",
            )
            return sampled.reshape(len(center), 3, 128, 27).mean(1).transpose(1, 2)

        content = (sample(big, local_big) + sample(hand, local_hand)) / 2
        query = (
            self.query_feature_projection(content)
            + self.position_projection(positions)
            + self.state_projection(state)[:, None]
        )
        context = self.field_adapter(self._read(encoded, query, positions))
        return context * encoded["has_memory"][:, None, None]

    def axis_context(self, encoded, axis_packet):
        center, state = self._packet(axis_packet)
        features = axis_packet["features"].detach().to(center)
        if features.shape != (len(center), 3, 128, 16, 16):
            raise ValueError("Native current Axis maps[B,3,128,16,16] required")
        size = self.axis_grid
        pooled = F.adaptive_avg_pool2d(features.flatten(0, 1), (size, size))
        content = (
            pooled.reshape(len(center), 3, 128, size, size)
            .permute(0, 1, 3, 4, 2)
            .reshape(len(center), -1, 128)
        )
        positions = center[:, None] + self.axis_planes.to(center)[None] / 4
        rays = self.axis_rays.to(center)[None].expand(len(center), -1, -1)
        query = (
            self.query_feature_projection(content)
            + self.position_projection(positions)
            + self.ray_projection(rays)
            + self.view_embedding(self.axis_views + 1)[None]
            + self.state_projection(state)[:, None]
        )
        context = self.axis_adapter(self._read(encoded, query, positions, rays))
        context = context.reshape(len(center) * 3, size, size, 128).permute(0, 3, 1, 2)
        if size != 16:
            context = F.interpolate(
                context, size=(16, 16), mode="bilinear", align_corners=False
            )
        return (
            context.reshape(len(center), 3, 128, 16, 16)
            * encoded["has_memory"][:, None, None, None, None]
        )


def build_memory(kind, seed, device, **kwargs):
    """Private CPU initialization preserves the native actors' RNG streams."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        memory = SpatialMemory(memory_kind=kind, **kwargs)
    return memory.to(device)


class LazyContextBridge:
    """Share one encoder graph, then lazily create each head's spatial leaves."""

    def __init__(self, memory):
        self.memory, self.records, self.active = memory, [], None

    def begin(self, payload, lengths, row_ids):
        rows = list(row_ids)
        if (
            not rows
            or len(rows) != len(set(rows))
            or any(type(row) is not int or row < 0 for row in rows)
        ):
            raise ValueError("Distinct nonnegative logical memory row IDs required")
        encoded = self.memory.encode(payload, lengths)
        memory_flags = (
            encoded["has_memory"].detach().cpu().tolist()
            if isinstance(encoded, dict) and "has_memory" in encoded
            else [True] * len(rows)
        )
        if len(memory_flags) != len(rows):
            raise ValueError("Memory encoder and logical row count differ")
        record = dict(
            row_ids=rows,
            encoded=encoded,
            contexts={},
            leaves={},
            packets={},
            has_memory=memory_flags,
            supervised={},
        )
        self.records.append(record)
        self.active = record
        return encoded

    def _prepare(self, name, packet):
        if self.active is None or packet.get("row_ids") != self.active["row_ids"]:
            raise ValueError("Native packet and active memory logical row order differ")
        if name in self.active["leaves"]:
            if self.active["packets"][name] is not packet:
                raise ValueError(
                    "A head context cannot change its native packet within one microbatch"
                )
            return self.active["leaves"][name]
        context = getattr(self.memory, name + "_context")(
            self.active["encoded"], packet
        )
        if len(context) != len(self.active["row_ids"]):
            raise ValueError("One context per aligned native logical row required")
        leaf = context.detach().requires_grad_()
        self.active["contexts"][name] = context
        self.active["leaves"][name] = leaf
        self.active["packets"][name] = packet
        mask = packet.get("valid_mask")
        flags = [True] * len(context) if mask is None else mask.tolist()
        if len(flags) != len(context) or any(type(flag) is not bool for flag in flags):
            raise ValueError("Aligned native boolean supervision mask required")
        self.active["supervised"][name] = flags
        return leaf

    def prepare_field(self, packet):
        return self._prepare("field", packet)

    def prepare_axis(self, packet):
        return self._prepare("axis", packet)

    def context(self, component, offsets):
        if self.active is None or component not in self.active["leaves"]:
            raise ValueError("An active prepared FIELD/Axis memory context is required")
        offsets = list(offsets)
        if len(offsets) != len(set(offsets)) or any(
            type(offset) is not int or not 0 <= offset < len(self.active["row_ids"])
            for offset in offsets
        ):
            raise ValueError(
                "Distinct supported offsets in the active logical rows required"
            )
        return self.active["leaves"][component][offsets]

    def finish(self, denominators):
        try:
            normalized = {}
            for name in ("field", "axis"):
                denominator = denominators[name]
                if (
                    isinstance(denominator, bool)
                    or not math.isfinite(float(denominator))
                    or float(denominator) < 0
                ):
                    raise ValueError(
                        "Finite nonnegative native logical denominators required"
                    )
                normalized[name] = float(denominator)
            outputs, gradients = [], []
            used = dict(field=0, axis=0)
            native_used = dict(field=0, axis=0)
            eligible_rows = []
            has_memory_count = sum(sum(record["has_memory"]) for record in self.records)
            for record in self.records:
                row_union = [False] * len(record["row_ids"])
                for name, leaf in record["leaves"].items():
                    derivative = leaf.grad
                    if derivative is None:
                        continue
                    if not normalized[name]:
                        raise ValueError(
                            "All-invalid native head acquired a context gradient: "
                            + name
                        )
                    native_used[name] += 1
                    mask = [
                        observed and supervised
                        for observed, supervised in zip(
                            record["has_memory"], record["supervised"][name]
                        )
                    ]
                    row_union = [old or new for old, new in zip(row_union, mask)]
                    if not any(mask):
                        continue
                    outputs.append(record["contexts"][name])
                    row_mask = derivative.new_tensor(mask).reshape(
                        len(mask), *([1] * (derivative.ndim - 1))
                    )
                    gradients.append(derivative.detach() * row_mask / normalized[name])
                    used[name] += 1
                eligible_rows.extend(
                    row for row, valid in zip(record["row_ids"], row_union) if valid
                )
            if any(normalized[name] and not native_used[name] for name in normalized):
                raise ValueError("Active native loss did not reach its memory context")
            if gradients and not bool(
                torch.stack([torch.isfinite(value).all() for value in gradients]).all()
            ):
                raise FloatingPointError("Nonfinite native memory-context derivative")
            if outputs:
                torch.autograd.backward(outputs, gradients)
            else:
                # AdamW applies weight decay to tensors with a gradient, even a
                # zero gradient. No observed, supervised memory means no update.
                for parameter in self.memory.parameters():
                    parameter.grad = None
            return dict(
                active=bool(outputs),
                optimizer_update_skipped=not outputs,
                microbatches=len(self.records),
                denominators=normalized,
                context_graphs_by_head=used,
                memory_eligible_row_ids=eligible_rows,
                has_memory_count=has_memory_count,
                context_graph_backward_calls=int(bool(outputs)),
            )
        finally:
            self.records.clear()
            self.active = None


def install_hooks(branches, bridge):
    """Add per-node queries and per-pixel maps after native detach boundaries."""
    selected = dict(field=None, axis=None)
    field, axis = branches["field"], branches["axis"]
    for branch in (field, axis):
        if getattr(branch, "_spatial_memory_hooks_installed", False):
            raise ValueError("Spatial memory hooks are already installed")

    def field_input(module, arguments):
        context = selected["field"]
        if context is None or len(arguments) != 2:
            raise ValueError("Aligned FIELD node query/memory context required")
        query, native_memory = arguments
        if context.shape != (len(query) // 27, 27, 512) or query.shape[1:] != (1, 512):
            raise ValueError(
                "FIELD context must align with the27 expanded native queries"
            )
        return query + context.to(query).reshape_as(query), native_memory

    def axis_input(module, arguments):
        context = selected["axis"]
        if (
            context is None
            or len(arguments) != 1
            or context.shape != (len(arguments[0]) // 3, 3, 128, 16, 16)
        ):
            raise ValueError(
                "Aligned Axis spatial context after native detach required"
            )
        return (arguments[0] + context.to(arguments[0]).reshape_as(arguments[0]),)

    def eligible(packet):
        mask = packet.get("valid_mask")
        flags = [True] * len(packet["row_ids"]) if mask is None else mask.tolist()
        if len(flags) != len(packet["row_ids"]) or any(
            type(value) is not bool for value in flags
        ):
            raise ValueError("Aligned boolean native head eligibility required")
        if "valid_count" in packet and packet["valid_count"] != sum(flags):
            raise ValueError("Native eligibility mask and count differ")
        return [index for index, valid in enumerate(flags) if valid]

    def bind_forward(branch, name):
        original = branch.forward_batch

        def forward_batch(instance, packet, *args, **kwargs):
            getattr(bridge, "prepare_" + name)(packet)
            selected[name] = bridge.context(name, eligible(packet))
            try:
                return original(packet, *args, **kwargs)
            finally:
                selected[name] = None

        branch.forward_batch = MethodType(forward_batch, branch)
        branch._spatial_memory_hooks_installed = True

    handles = [
        field.model.readout.position_read_blocks[0].register_forward_pre_hook(
            field_input
        ),
        field.model.readout.rotation_read_blocks[0].register_forward_pre_hook(
            field_input
        ),
        axis.model.upsampler.register_forward_pre_hook(axis_input),
    ]
    bind_forward(field, "field")
    bind_forward(axis, "axis")
    # Handles remain owned by the native modules; return serializable metadata.
    return dict(
        field="first_position_and_rotation_read_block_expanded27_query_residual512",
        axis="upsampler_input_after_native_detach_spatial_3x128x16x16",
        hooks=len(handles),
        memory_registered_as_native_submodule=False,
    )
