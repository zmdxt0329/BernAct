"""Native Axis recentering, rendering, and frozen input encoding."""


def center_from_old_query(torch, c0, qhat):
    """One FP32 operation path; this SAME center is shared by both scales."""
    c0 = c0.detach().to(dtype=torch.float32)
    q = qhat.detach().to(device=c0.device, dtype=torch.float32)
    if (
        c0.shape != (1, 3)
        or q.shape != (1, 3)
        or not bool(torch.isfinite(c0).all())
        or not bool(torch.isfinite(q).all())
    ):
        raise ValueError("One original c0/model-predicted qhat only")
    return c0 + q / 4.0


def render_target(renderer, points, colors, center, scale):
    if type(scale) is not int or scale not in (4, 8) or center.shape != (1, 3):
        raise ValueError("Predeclared matched-center scale4/8 only")
    pc, rgb = renderer._cloud(points, colors)
    return renderer._render_points((pc - center[0].to(pc.device)) * scale, rgb)[None]


def render_A4(torch, predictor, inputs, center, counters, phase):
    if phase != "evaluation":
        raise ValueError("No new TRAIN target render/encoder")
    encoder = predictor.encoders["mvt2"]
    if any(p.requires_grad for p in encoder.parameters()) or any(
        m.training for m in encoder.modules()
    ):
        raise ValueError("Original frozen eval mvt2 only")
    if (
        inputs["proprio"].shape != (13,)
        or inputs["language_features"].shape != (77, 512)
        or inputs["language_features"].dtype != torch.float32
    ):
        raise ValueError("Original state13/full77FP32")
    before = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            counters["target_" + phase + "_render_calls"]["A"] += 1
            images = render_target(
                predictor.renderer, inputs["points"], inputs["colors"], center, 4
            )
            counters["target_" + phase + "_encoder_calls"]["A"] += 1
            final = encoder(
                images,
                language_features=inputs["language_features"][None].to(
                    predictor.device
                ),
                proprio=inputs["proprio"][None].to(predictor.device),
            )
            if (
                final.shape != (1, 3, 128, 16, 16)
                or final.dtype != torch.float16
                or not bool(torch.isfinite(final).all())
            ):
                raise ValueError("A4 original frozen feature contract")
            return final.detach().cpu().clone()
    finally:
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
        ) = before
