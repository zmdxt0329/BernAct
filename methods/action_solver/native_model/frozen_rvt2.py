"""Project the public RVT2 checkpoint onto BernAct's frozen inference modules."""

from bernact_paths import file_digest

RVT2_SHA256 = "25b4cdeae72ac98ecf7eac79604d6553f50d4f8bef6cb2610631875b42cf437f"
CLIP_SHA256 = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
SUFFIX_PREFIXES = ("layers.6.", "layers.7.", "fc_aft_attn.")
ENCODER_OPTIONS = {
    "views",
    "image_size",
    "patch_size",
    "input_channels",
    "embed_dim",
    "depth",
    "intra_view_depth",
    "num_heads",
    "output_channels",
    "language_dim",
    "language_length",
    "dropout",
    "im_channels",
    "attention_implementation",
}


def verify_weights(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"Weights differ from the original BernAct base model: {path}")


def load_rvt2_state(path):
    import torch

    verify_weights(path, RVT2_SHA256)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)[
        "model_state"
    ]


def stage_state(model_state, stage):
    prefix = stage + "."
    return {
        key.removeprefix(prefix): value
        for key, value in model_state.items()
        if key.startswith(prefix)
    }


def suffix_state(stage_weights):
    return {
        key: value
        for key, value in stage_weights.items()
        if key.startswith(SUFFIX_PREFIXES)
    }


def global_head_checkpoint(stage_weights):
    from .global_head import OFFICIAL_STATE_SHA256

    return dict(
        schema="official_global_position_head_v1",
        source_prefix="mvt1.up0.",
        head_state_sha256=OFFICIAL_STATE_SHA256,
        state_dict={
            key: value for key, value in stage_weights.items() if key.startswith("up0.")
        },
    )


def local_head_state(stage_weights):
    return {
        "upsample." + key.removeprefix("up0."): value
        for key, value in stage_weights.items()
        if key.startswith("up0.")
    }


def build_encoder(vision, stage, weights, device):
    from pose_field.rvt2_vision import RVT2FeatureEncoder

    options = {key: value for key, value in vision.items() if key in ENCODER_OPTIONS}
    encoder = RVT2FeatureEncoder(
        **options,
        pretrained_checkpoint=None,
        pretrained_stage=stage,
        activation_checkpointing=False,
    )
    encoder.load_state_dict(
        {key: weights[key] for key in encoder.state_dict()}, strict=True
    )
    return encoder.requires_grad_(False).eval().to(device)


def build_native_head(weights, device):
    from pose_field.rvt2_vision import RVT2HeatmapHead

    head = RVT2HeatmapHead(pretrained_checkpoint=None)
    head.load_state_dict({key: weights[key] for key in head.state_dict()}, strict=True)
    return head.requires_grad_(False).eval().to(device)
