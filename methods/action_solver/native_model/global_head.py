"""Position-only native up0. Native definitions are compiled, never a policy."""

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from bernact_paths import UPSTREAM

RVT_MVT = UPSTREAM / "RVT/rvt/mvt"
NATIVE = RVT_MVT / "mvt_single.py"
RAFT = RVT_MVT / "raft_utils.py"
UTILS = RVT_MVT / "utils.py"
OFFICIAL_STATE_SHA256 = (
    "60f39dbfcceb509ef0383999e25b4b0792b0cd32346a3129d0a71e0ac4d5682f"
)


def _definition(path, name):
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
    )


def _compile(nodes, path, namespace):
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


@lru_cache(maxsize=1)
def _native_definitions():
    up = _definition(RAFT, "ConvexUpSample")
    gaussian = _definition(UTILS, "generate_hm_from_pt")
    mvt = _definition(NATIVE, "MVT")
    init = next(
        n for n in mvt.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    branch = next(
        n
        for n in init.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Name)
        and n.test.id == "cvx_up"
    )
    constructor = ast.parse("def construct(self):\n pass").body[0]
    constructor.body = branch.body  # exact native ConvexUpSample constructor statement
    ns = dict(torch=torch, nn=nn, F=F, np=np)
    return _compile([up, gaussian, constructor], NATIVE, ns)


def native_source_receipt():
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (NATIVE, RAFT, UTILS)
    }


def state_digest(state):
    """Same basic tensor/state digest as reviewed Task1 official-head extraction."""
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        tensor_sha = hashlib.sha256(
            str((tuple(value.shape), str(value.dtype))).encode()
            + value.reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        result.update(key.encode())
        result.update(tensor_sha.encode())
    return result.hexdigest()


def position_forward(up0, features, *, force_fp32):
    b, v, c, h, w = features.shape
    if force_fp32:
        with torch.autocast(features.device.type, enabled=False):
            logits = up0(features.float().reshape(b * v, c, h, w))
    else:
        # Caller owns AMP. Casting here would invalidate the official AMP reference.
        logits = up0(features.reshape(b * v, c, h, w))
    return logits.reshape(b, v, logits.shape[-2], logits.shape[-1])


class FreshCoarseHead(nn.Module):
    """No checkpoint argument, encoder, renderer, rotation, dropout, or action head."""

    def __init__(self):
        super().__init__()
        self.input_dim_before_seq = 128
        self.img_patch_size = 14
        _native_definitions()["construct"](self)
        if (
            len(list(self.parameters())) != 10
            or sum(p.numel() for p in self.parameters()) != 1636069
        ):
            raise ValueError(
                "Native position head must have 10 tensors/1636069 parameters"
            )

    def forward(self, features):
        if tuple(features.shape[1:]) != (3, 128, 16, 16):
            raise ValueError("Expected cached global [B,3,128,16,16]")
        return position_forward(self.up0, features, force_fp32=True)


class OfficialCoarseHead(nn.Module):
    """Independent equivalent original up0; unlike fresh, respects caller AMP."""

    def __init__(self):
        super().__init__()
        self.input_dim_before_seq = 128
        self.img_patch_size = 14
        _native_definitions()["construct"](self)

    def forward(self, features):
        return position_forward(self.up0, features, force_fp32=False)


def native_heatmap_ce(logits, target_uv):
    """Unmodified native Gaussian: sigma1.5, cutoff3sigma, sum+1e-6."""
    if logits.ndim != 4 or tuple(target_uv.shape) != (*logits.shape[:2], 2):
        raise ValueError(
            "Expected [B,V,H,W] logits and global projected [B,V,2] labels"
        )
    b, v, h, w = logits.shape
    with torch.autocast(logits.device.type, enabled=False):
        target = _native_definitions()["generate_hm_from_pt"](
            target_uv.float().reshape(b * v, 2), (h, w), sigma=1.5, thres_sigma_times=3
        )
        per_view = -(
            target.flatten(1) * logits.float().reshape(b * v, h * w).log_softmax(-1)
        ).sum(-1)
        per_sample = per_view.reshape(b, v).mean(-1)
        return per_sample.mean(), per_sample
