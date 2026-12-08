"""Native trained spatial-token attention on four actually observed decisions.

The native frozen GLOBAL encoder is observed before LoRA; no encoder, crop,
action, supervision, or future frame is added to the original forward path.
"""

from collections import deque
from tensor_digest import tensor_digest
from spatial_memory.history import patch_rays


def pool_global_tokens(features):
    import torch

    if (
        features.shape != (1, 3, 128, 16, 16)
        or features.dtype != torch.float16
        or not bool(torch.isfinite(features).all())
    ):
        raise ValueError(
            "Actual native frozen canonical GLOBAL FP16 3x128x16x16 required"
        )
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        features.detach().cpu().float().flatten(0, 1), (8, 8)
    )
    return (
        pooled.reshape(3, 128, 8, 8)
        .permute(0, 2, 3, 1)
        .reshape(192, 128)
        .half()
        .contiguous()
    )


def spatial_payload(observations):
    """Same identity-anchor payload as SpatialHistoryEncoder.sequence."""
    import torch

    n = len(observations)
    if not 1 <= n <= 4:
        raise ValueError("One to four observed decisions required")
    steps = [v["decision_step"] for v in observations]
    if any(type(x) is not int or x < 0 for x in steps) or steps != list(
        range(steps[-1] - n + 1, steps[-1] + 1)
    ):
        raise ValueError("Consecutive causal oldest-to-current observations required")
    payload = dict(
        tokens=torch.zeros(1, 4, 192, 128, dtype=torch.float16),
        positions=torch.zeros(1, 4, 192, 3),
        ray_directions=torch.zeros(1, 4, 192, 3),
        valid=torch.zeros(1, 4, 192, dtype=torch.bool),
        view_ids=torch.full((1, 4, 192), -1, dtype=torch.long),
        confidence=torch.zeros(1, 4, 192),
        proprio=torch.zeros(1, 4, 13),
        time_offsets=torch.zeros(1, 4),
        lengths=torch.tensor([n], dtype=torch.long),
    )
    origins, directions, views = patch_rays(8)
    for i, record in enumerate(observations):
        tokens, state = record["tokens"], record["proprio"]
        if (
            tokens.shape != (192, 128)
            or tokens.dtype != torch.float16
            or state.shape != (13,)
            or state.dtype != torch.float32
            or tokens.device.type != "cpu"
            or state.device.type != "cpu"
            or not bool(torch.isfinite(tokens).all())
            or not bool(torch.isfinite(state).all())
        ):
            raise ValueError(
                "Finite actual frozen patches and absolute observed raw13 CPU state required"
            )
        payload["tokens"][0, i] = tokens
        payload["proprio"][0, i] = state
        payload["positions"][0, i] = origins
        payload["ray_directions"][0, i] = directions
        payload["view_ids"][0, i] = views
        payload["valid"][0, i] = True
        payload["confidence"][0, i] = 1.0
        payload["time_offsets"][0, i] = record["decision_step"] - steps[-1]
    return payload


def payload_digest(payload):
    return tensor_digest(payload)


class RolloutMemory:
    def __init__(self, actor, memory, event_sink):
        self.actor, self.memory, self.sink = actor, memory, event_sink
        self.past = deque(maxlen=3)
        self.pending = None
        self.current = None
        self.encoded = None
        self.last_step = None
        self.language = None
        self.closed = False
        self.field_calls = self.axis_calls = self.global_calls = 0
        self.field_read_calls = 0
        self.axis_center = None
        self.last_payload = self.last_field_packet = self.last_axis_packet = None
        self.last_field_context = self.last_axis_context = None
        self.handles = [
            actor.encoders["mvt1"].register_forward_hook(
                self._global, with_kwargs=True
            ),
            actor.field.register_forward_pre_hook(self._capture, with_kwargs=True),
            actor.field.register_forward_hook(self._field_result),
            actor.field.readout.position_read_blocks[0].register_forward_pre_hook(
                self._field
            ),
            actor.field.readout.rotation_read_blocks[0].register_forward_pre_hook(
                self._field
            ),
            actor.rotation_model.register_forward_pre_hook(self._prepare_axis),
            actor.rotation_model.upsampler.register_forward_pre_hook(self._axis),
        ]

    def begin(self, decision_step, language):
        if self.closed or self.pending is not None:
            raise ValueError("One open causal prediction required")
        if (
            type(decision_step) is not int
            or decision_step < 0
            or type(language) is not str
            or not language
        ):
            raise ValueError("Measured decision index/current language required")
        if decision_step == 0:
            self.past.clear()
            self.last_step = None
            self.language = language
        elif (
            self.last_step is None
            or decision_step != self.last_step + 1
            or language != self.language
        ):
            raise ValueError(
                "Consecutive observed decisions in one reset episode required"
            )
        self.pending = (decision_step, language)
        self.current = None
        self.encoded = None
        self.axis_center = None
        self.field_calls = self.axis_calls = self.global_calls = (
            self.field_read_calls
        ) = 0

    def _global(self, module, args, kwargs, output):
        import torch

        if self.pending is None or self.global_calls:
            raise ValueError(
                "Exactly one native frozen GLOBAL capture per decision required"
            )
        if any(p.requires_grad for p in module.parameters()) or any(
            m.training for m in module.modules()
        ):
            raise ValueError(
                "History must observe the frozen eval encoder before GLOBAL LoRA"
            )
        state = kwargs["proprio"].detach().cpu().float()
        if state.shape != (1, 13):
            raise ValueError("Current measured raw13 state required")
        self.current = dict(
            tokens=pool_global_tokens(output),
            proprio=state[0].clone(),
            decision_step=self.pending[0],
        )
        self.global_calls = 1

    def _capture(self, module, args, kwargs):
        import torch

        if (
            self.pending is None
            or self.field_calls
            or self.global_calls != 1
            or self.current is None
        ):
            raise ValueError(
                "Exactly one FIELD input after actual frozen GLOBAL capture required"
            )
        if any(p.requires_grad for p in self.memory.parameters()) or any(
            m.training for m in self.memory.modules()
        ):
            raise ValueError("Online selected memory must remain frozen/eval")
        frozen = kwargs["frozen_features"]
        state = args[3].detach().float()
        if not torch.equal(state.detach().cpu(), self.current["proprio"][None]):
            raise ValueError("GLOBAL/FIELD measured state must agree")
        packet = dict(
            big_features=frozen["big_features"].detach(),
            hand_features=frozen["hand_features"].detach(),
            centers=frozen["centers"].detach().float(),
            proprio=state,
        )
        observations = list(self.past) + [self.current]
        payload = spatial_payload(observations)
        with torch.no_grad(), torch.autocast(self.actor.device.type, enabled=False):
            self.encoded = self.memory.encode(payload, payload["lengths"])
            context = self.memory.field_context(self.encoded, packet)
        if (
            context.shape != (1, 27, 512)
            or context.dtype != torch.float32
            or not bool(torch.isfinite(context).all())
        ):
            raise ValueError("Finite trained per27 FIELD512 context required")
        self.last_payload = payload
        self.last_field_packet = packet
        self.last_field_context = context
        self.field_calls = 1
        self.past.append(self.current)
        self.last_step = self.pending[0]
        self.sink(
            dict(
                stage="causal_memory_window",
                decision_step=self.last_step,
                memory_kind="spatial",
                window_length=len(observations),
                observation_decisions=list(
                    range(max(0, self.last_step - 3), self.last_step + 1)
                ),
                right_zero_padding=True,
                observed_descriptor_sha256=payload_digest(payload),
                tokens_per_observation=192,
                memory_token_slots=768,
                field_context_shape=list(context.shape),
                axis_attention_grid=[8, 8],
                axis_context_shape=[1, 3, 128, 16, 16],
                historical_feature_source="actual_frozen_canonical_GLOBAL_before_LoRA",
                historical_local_reencoding=False,
                extra_encoder_calls=0,
                FIELD_origin="c1",
                labels_used_online=False,
                past_actions_used=False,
            )
        )

    def _field(self, module, args):
        if self.encoded is None or len(args) != 2:
            raise ValueError("Current FIELD node context required")
        query, native_memory = args
        context = self.last_field_context
        if (
            query.shape != (27, 1, 512)
            or context.shape != (1, 27, 512)
            or self.field_read_calls >= 2
        ):
            raise ValueError("Both original first FIELD27 query blocks must align")
        self.field_read_calls += 1
        return query + context.to(query).reshape_as(query), native_memory

    def _field_result(self, module, args, output):
        qhat = output.standardized_source_fields.geometry_context["qhat"]
        self.axis_center = (
            self.actor.axis_inputs.center_from_old_query(
                self.actor.torch
                if hasattr(self.actor, "torch")
                else __import__("torch"),
                self.last_field_packet["centers"],
                qhat,
            )
            .detach()
            .float()
        )

    def _prepare_axis(self, module, args):
        import torch

        if (
            self.encoded is None
            or self.axis_center is None
            or len(args) != 1
            or self.axis_calls
        ):
            raise ValueError("Actual native Axis crop after FIELD qR required")
        packet = dict(
            features=args[0].detach(),
            centers=self.axis_center,
            proprio=self.last_field_packet["proprio"],
        )
        with torch.no_grad(), torch.autocast(self.actor.device.type, enabled=False):
            context = self.memory.axis_context(self.encoded, packet)
        if (
            context.shape != (1, 3, 128, 16, 16)
            or context.dtype != torch.float32
            or not bool(torch.isfinite(context).all())
        ):
            raise ValueError("Finite trained per-pixel Axis128 context required")
        self.last_axis_packet = packet
        self.last_axis_context = context
        self.sink(
            dict(
                stage="spatial_axis_context",
                decision_step=self.pending[0],
                memory_kind="spatial",
                context_shape=list(context.shape),
                attention_grid=[8, 8],
                axis_context_shape=list(context.shape),
                axis_attention_grid=[8, 8],
                center_fp32=self.axis_center[0].cpu().tolist(),
                FIELD_origin="c1",
                labels_used_online=False,
                past_actions_used=False,
            )
        )

    def _axis(self, module, args):
        if (
            self.pending is None
            or self.encoded is None
            or len(args) != 1
            or self.axis_calls
        ):
            raise ValueError("One aligned native Axis memory insertion required")
        value = args[0]
        context = self.last_axis_context
        if value.shape != (3, 128, 16, 16) or context is None:
            raise ValueError("Native Axis spatial16 maps required")
        self.axis_calls += 1
        return (value + context.to(value).reshape_as(value),)

    def finish(self, success):
        try:
            if success and (
                self.global_calls,
                self.field_calls,
                self.field_read_calls,
                self.axis_calls,
            ) != (1, 1, 2, 1):
                raise ValueError(
                    "Actual frozen GLOBAL and both trained native memory sites must execute once"
                )
        finally:
            self.pending = None
            self.current = None
            self.encoded = None

    def close(self):
        if self.closed:
            return
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.past.clear()
        self.pending = None
        self.current = None
        self.encoded = None
        self.closed = True
