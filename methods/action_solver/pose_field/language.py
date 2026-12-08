"""Frozen local CLIP text tokens for V04's trainable language projections.

The returned [77,512] features are the text Transformer's hidden states after
``ln_final``, before EOT pooling and ``text_projection``. This matches PerAct's
``encode_text_with_embeddings`` token branch. Model parameters and tokenization
load lazily from the workspace; this module never downloads checkpoints.
"""

from collections.abc import Mapping
import hashlib
import importlib.util
from pathlib import Path

import torch
from torch import nn

from bernact_paths import UPSTREAM, WORKSPACE, artifact_path


CONTEXT_LENGTH = 77
_TEXT_FIELDS = frozenset(
    {
        "token_embedding.weight",
        "positional_embedding",
        "ln_final.weight",
        "ln_final.bias",
    }
)


def _import_local_source(path):
    """Import an upstream source file without running clip/__init__.py."""
    if not path.is_file():
        raise FileNotFoundError(f"Local CLIP source file does not exist: {path}")
    spec = importlib.util.spec_from_file_location(f"_pose_field_clip_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import local CLIP source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_text_state_dict(checkpoint):
    """Release visual weights after reading a local JIT or plain checkpoint.

    OpenAI's RN50 file is a full TorchScript archive, so reading it transiently
    materializes both towers on CPU. Only text tensors leave this function;
    neither the visual tower nor the pooled text projection is retained.
    """
    try:
        archive = torch.jit.load(str(checkpoint), map_location="cpu")
    except RuntimeError:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        state = archive.state_dict()
        del archive
    if not isinstance(state, Mapping):
        raise ValueError("Local CLIP checkpoint must contain a state dictionary")
    text_state = {
        name: value
        for name, value in state.items()
        if isinstance(name, str)
        and (name in _TEXT_FIELDS or name.startswith("transformer."))
    }
    if any(not isinstance(value, torch.Tensor) for value in text_state.values()):
        raise ValueError("CLIP text weights must be tensors")
    return text_state


class _CLIPTextTower(nn.Module):
    """Only the official CLIP text modules, with their original state keys."""

    def __init__(self, source, *, width, layers, vocab_size):
        super().__init__()
        mask = torch.full((CONTEXT_LENGTH, CONTEXT_LENGTH), float("-inf")).triu_(1)
        self.transformer = source.Transformer(
            width=width, layers=layers, heads=width // 64, attn_mask=mask
        )
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(CONTEXT_LENGTH, width))
        self.ln_final = source.LayerNorm(width)


def _load_text_components(checkpoint, *, workspace_root, expected_dim):
    """Internal loading boundary; imports only workspace-local upstream files."""
    source_root = (
        UPSTREAM if workspace_root == WORKSPACE else workspace_root / "upstream"
    ) / "CLIP/clip"
    bpe_path = source_root / "bpe_simple_vocab_16e6.txt.gz"
    if not bpe_path.is_file():
        raise FileNotFoundError(
            f"Local CLIP tokenizer vocabulary does not exist: {bpe_path}"
        )
    state = _read_text_state_dict(checkpoint)
    missing = _TEXT_FIELDS - state.keys()
    if missing:
        raise ValueError(f"CLIP checkpoint lacks text weights: {sorted(missing)}")
    positional = state["positional_embedding"]
    embedding = state["token_embedding.weight"]
    if (
        positional.ndim != 2
        or tuple(positional.shape) != (CONTEXT_LENGTH, expected_dim)
        or embedding.ndim != 2
        or embedding.shape[1] != expected_dim
        or embedding.shape[0] < 2
        or tuple(state["ln_final.weight"].shape) != (expected_dim,)
        or tuple(state["ln_final.bias"].shape) != (expected_dim,)
    ):
        raise ValueError(
            f"CLIP text checkpoint must have 77 positions and width {expected_dim}"
        )
    if expected_dim % 64:
        raise ValueError("Official CLIP text width must be divisible by 64")
    try:
        blocks = sorted(
            {
                int(name.split(".")[2])
                for name in state
                if name.startswith("transformer.resblocks.")
            }
        )
    except (ValueError, IndexError) as error:
        raise ValueError("Invalid CLIP text Transformer state keys") from error
    if not blocks or blocks != list(range(len(blocks))):
        raise ValueError("CLIP checkpoint requires contiguous text Transformer blocks")

    source = _import_local_source(source_root / "model.py")
    tower = _CLIPTextTower(
        source, width=expected_dim, layers=len(blocks), vocab_size=embedding.shape[0]
    )
    tower.load_state_dict(state, strict=True)
    del state
    tokenizer_source = _import_local_source(source_root / "simple_tokenizer.py")
    tokenizer = tokenizer_source.SimpleTokenizer(bpe_path=str(bpe_path))
    return tower, tokenizer


class FrozenCLIPTextEncoder:
    """Lazy frozen local CLIP with an in-memory cache for each exact string.

    ``checkpoint`` is an explicit local file path. Relative paths resolve from
    ``workspace_root`` (default: this source checkout's workspace root), e.g.
    ``upstream/checkpoints/clip/RN50.pt``. CLIP model names are never downloaded.
    Each ``encode(text)`` or ``encoder(text)`` returns an independent CPU float32
    tensor of shape [77, expected_dim]. Padding hidden states are retained.
    The default expected_dim=512 is RN50's text width, rather than its pooled
    image/text embedding width. The cache belongs to this checkpoint instance.
    """

    def __init__(
        self, checkpoint, *, workspace_root=None, device="cpu", expected_dim=512
    ):
        if (
            isinstance(expected_dim, bool)
            or not isinstance(expected_dim, int)
            or expected_dim <= 0
        ):
            raise ValueError("expected_dim must be a positive integer")
        self.workspace_root = (
            WORKSPACE
            if workspace_root is None
            else Path(workspace_root).expanduser().resolve()
        )
        path = Path(checkpoint).expanduser()
        self.checkpoint = artifact_path(
            path if path.is_absolute() else self.workspace_root / path
        ).resolve()
        self.device = torch.device(device)
        self.expected_dim = expected_dim
        self._model = None
        self._tokenizer = None
        self._cache = {}
        self._signature = None

    @property
    def signature(self):
        """Return checkpoint identity as a JSON dictionary without loading CLIP.

        The streamed hash is memoized on first access for this encoder's
        lifetime. Each access returns a copy so callers cannot alter its cached
        identity while recording conditioning metadata in training checkpoints.
        """
        if self._signature is None:
            if not self.checkpoint.is_file():
                raise FileNotFoundError(
                    f"Local CLIP checkpoint file does not exist: {self.checkpoint}"
                )
            digest = hashlib.sha256()
            with self.checkpoint.open("rb") as checkpoint_file:
                for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._signature = {
                "kind": "clip_post_ln_tokens_v1",
                "checkpoint": str(self.checkpoint),
                "checkpoint_sha256": digest.hexdigest(),
                "context_length": CONTEXT_LENGTH,
                "width": self.expected_dim,
                "device": str(self.device),
            }
        return self._signature.copy()

    def _ensure_loaded(self):
        if self._model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Local CLIP checkpoint file does not exist: {self.checkpoint}"
            )
        # All construction/checkpoint reads happen on CPU. Restore its RNG so
        # the first cache miss cannot change training/dropout randomness; CUDA
        # generators are never sampled or initialized by this loading context.
        with torch.random.fork_rng(devices=[]):
            model, tokenizer = _load_text_components(
                self.checkpoint,
                workspace_root=self.workspace_root,
                expected_dim=self.expected_dim,
            )
        model = model.float().to(self.device).eval()
        model.requires_grad_(False)
        self._model, self._tokenizer = model, tokenizer

    def encode(self, text):
        """Encode all 77 token positions; reject overflow without truncation."""
        if not isinstance(text, str):
            raise TypeError("CLIP text must be a string")
        if text in self._cache:
            return self._cache[text].clone()
        self._ensure_loaded()
        tokenizer, model = self._tokenizer, self._model
        ids = (
            [tokenizer.encoder["<|startoftext|>"]]
            + tokenizer.encode(text)
            + [tokenizer.encoder["<|endoftext|>"]]
        )
        if len(ids) > CONTEXT_LENGTH:
            raise ValueError(
                "CLIP text exceeds 77 tokens including SOT/EOT (75 content tokens); "
                "truncation is disabled"
            )
        tokens = torch.zeros((1, CONTEXT_LENGTH), dtype=torch.long, device=self.device)
        tokens[0, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
        with torch.no_grad():
            hidden = model.token_embedding(tokens)
            hidden = hidden + model.positional_embedding.to(dtype=hidden.dtype)
            hidden = model.transformer(hidden.permute(1, 0, 2)).permute(1, 0, 2)
            hidden = model.ln_final(hidden)
            if tuple(hidden.shape) != (1, CONTEXT_LENGTH, self.expected_dim):
                raise ValueError(
                    f"CLIP hidden states must have shape [1,77,{self.expected_dim}]"
                )
            features = (
                hidden[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            if not torch.isfinite(features).all():
                raise ValueError("CLIP hidden states must be finite")
        self._cache[text] = features
        return features.clone()

    def __call__(self, text):
        return self.encode(text)
