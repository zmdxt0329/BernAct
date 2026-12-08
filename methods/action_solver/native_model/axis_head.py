"""Fresh shared RAFT six-channel upsampler. Stdlib-only until ROOT factory call."""

import ast, copy, hashlib
from bernact_paths import UPSTREAM

SOURCE = UPSTREAM / "RVT/rvt/mvt/raft_utils.py"
SOURCE_SHA = "47f5157425ae7452c1aa3e83948c0ba9f8d623f3d9731366869b6ed552e3f0ca"


def source_class():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Original RAFT source changed")
    nodes = [
        n
        for n in ast.parse(raw).body
        if isinstance(n, ast.ClassDef) and n.name == "ConvexUpSample"
    ]
    if len(nodes) != 1:
        raise ValueError("One exact RAFT class required")
    return copy.deepcopy(nodes[0])


def architecture_metadata():
    shapes = {
        "net_out.0.weight": [256, 128, 3, 3],
        "net_out.0.bias": [256],
        "net_out.2.weight": [256, 256, 3, 3],
        "net_out.2.bias": [256],
        "net_out.4.weight": [6, 256, 3, 3],
        "net_out.4.bias": [6],
        "net_mask.0.weight": [256, 128, 3, 3],
        "net_mask.0.bias": [256],
        "net_mask.2.weight": [1764, 256, 1, 1],
        "net_mask.2.bias": [1764],
    }
    return dict(
        schema="fresh_shared_RAFT_virtual_axis_heatmap6_architecture_v1",
        trainable_tensors=10,
        trainable_elements=1647594,
        parameters=[dict(name="upsampler." + n, shape=s) for n, s in shapes.items()],
        buffers=[],
        in_channels=128,
        out_channels=6,
        views=3,
        up_ratio=14,
        up_kernel=3,
        with_bn=False,
        mask_shared_across_endpoint_channels=True,
        endpoint_order=["+x", "-x", "+y", "-y", "+z", "-z"],
        input_shape=["B", 3, 128, 16, 16],
        output_shape=["B", 6, 3, 224, 224],
        functional_U0_equal_to_classifier_claim=False,
        source=dict(path=str(SOURCE), sha256=SOURCE_SHA),
    )


def build_axis_head(torch):
    namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional)
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[source_class()], type_ignores=[])
            ),
            str(SOURCE),
            "exec",
        ),
        namespace,
    )
    Native = namespace["ConvexUpSample"]

    class AxisHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.upsampler = Native(128, 6, 14, up_kernel=3, with_bn=False)

        def forward(self, big):
            if (
                big.ndim != 5
                or tuple(big.shape[1:]) != (3, 128, 16, 16)
                or big.dtype != torch.float32
            ):
                raise ValueError("FP32 A4 frozen maps[B,3,128,16,16] required")
            if not bool(torch.isfinite(big).all()):
                raise FloatingPointError("Nonfinite A4 input")
            result = self.upsampler(big.detach().reshape(-1, 128, 16, 16))
            result = (
                result.reshape(len(big), 3, 6, 224, 224)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
            if result.dtype != torch.float32 or not bool(torch.isfinite(result).all()):
                raise FloatingPointError("Finite FP32 six-endpoint logits required")
            return result

    # One fresh CPU initialization. No old classifier/position-head weights,
    # extra pilot instance or random initialization of another head.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20260922)
        head = AxisHead().float()
    return head
