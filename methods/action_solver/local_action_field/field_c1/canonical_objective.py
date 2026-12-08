"""Exact scale-one known-peak coefficients and unweighted full-540 regression.

For l=4*(p-origin), the field scores
    <R*, R> - ||l-l*||^2 - 1[g != g*]
which equals 3-||l-l*||^2-.5*||R-R*||_F^2-1[g != g*] on SO(3).
Targets only construct detached labels; no numerical solver is called here.
"""
import torch

from pose_field.network import TorchField


@torch.no_grad()
def canonical_coefficients(fields, targets):
    """Return detached CPU-float64 labels for the unchanged single local root.

The entire root is represented exactly in the degree-two Bernstein basis.
An expert outside either the global workspace or local root is an error.
"""
    batch = len(fields.final.b)
    expected_b_shape = (batch, 1, 3, 3, 3, 2)
    if (tuple(fields.final.b.shape) != expected_b_shape
            or tuple(fields.final.F.shape) != (*expected_b_shape, 3, 3)
            or fields.frame_scale != 4. or fields.frame_origins is None):
        raise ValueError('Expected a single scale-four root with predicted frame origins')
    boxes = torch.as_tensor(fields.boxes).detach().to(device='cpu', dtype=torch.float64)
    if not torch.equal(boxes, torch.tensor([[0., 0., 0., 2., 2., 2.]], dtype=torch.float64)):
        raise ValueError('Expected the unchanged local [-1,1] root')
    origin = torch.as_tensor(fields.frame_origins).detach().to(device='cpu', dtype=torch.float64)
    p = torch.as_tensor(targets['p']).detach().to(device='cpu', dtype=torch.float64)
    R = torch.as_tensor(targets['R']).detach().to(device='cpu', dtype=torch.float64)
    g = torch.as_tensor(targets['g']).detach().to(device='cpu')
    if (origin.shape != (batch, 3) or p.shape != (batch, 3)
            or R.shape != (batch, 3, 3) or g.shape != (batch,)
            or not bool(torch.isfinite(origin).all() and torch.isfinite(p).all()
                        and torch.isfinite(R).all() and torch.isfinite(g).all())
            or not bool(((g == 0) | (g == 1)).all())):
        raise ValueError('Malformed or nonfinite expert/center')
    local = (p-origin)*fields.frame_scale
    if bool((p.abs() > 1).any() or (local.abs() > 1).any()):
        raise ValueError('expert is outside the original local root/global workspace; no projection')
    identity = torch.eye(3, dtype=torch.float64).expand(batch, -1, -1)
    if (not torch.allclose(R.transpose(-1, -2) @ R, identity, atol=2e-12, rtol=0)
            or bool((torch.linalg.det(R)-1.).abs().gt(2e-12).any())):
        raise ValueError('Expert rotation is not proper SO(3)')

    # l=-1+2u. Power coefficients A+B*u+C*u^2 map to
    # Bernstein controls [A, A+B/2, A+B+C], not midpoint samples.
    delta = -1.-local
    A, B, C = -delta.square(), -4.*delta, torch.full_like(delta, -4.)
    controls = torch.stack((A, A+B/2., A+B+C), dim=-1)
    spatial = (controls[:, 0, :, None, None] + controls[:, 1, None, :, None]
               + controls[:, 2, None, None, :])
    wrong_g = (g[:, None] != torch.arange(2)[None]).to(dtype=torch.float64)
    b = (spatial[..., None]-wrong_g[:, None, None, None, :])[:, None]
    F = R[:, None, None, None, None, None].expand(batch, 1, 3, 3, 3, 2, 3, 3).clone()
    return TorchField(b, F)


def coefficient_loss(fields, targets):
    """Mean each sample's 540 squared errors, then mean the actual batch.

Metrics contain detached [B] tensors. The b/F contributions report their
54/540 and 486/540 shares without adding separate optimization weights.
"""
    labels = canonical_coefficients(fields, targets)
    b_error = (fields.final.b-labels.b).flatten(1)
    F_error = (fields.final.F-labels.F).flatten(1)
    error = torch.cat((b_error, F_error), dim=1)
    per_sample_loss = error.square().mean(dim=1)
    b_mse = b_error.square().mean(dim=1)
    F_mse = F_error.square().mean(dim=1)
    metrics = dict(loss=per_sample_loss, b_mse=b_mse, F_mse=F_mse,
        b_contribution=b_mse*(54./540.), F_contribution=F_mse*(486./540.),
        coefficient_max_abs_error=error.abs().amax(dim=1))
    return per_sample_loss.mean(), {key: value.detach() for key, value in metrics.items()}
