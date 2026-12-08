"""Shared SHA-256 digest for named tensor state."""

import hashlib


def tensor_digest(state):
    """Hash sorted tensor names, dtypes, shapes, and contiguous CPU bytes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()
