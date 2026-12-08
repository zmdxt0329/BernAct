"""Resolve the release layout and portable source references."""

from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
METHODS = ROOT / "methods"
DATA = Path(os.environ.get("BERNACT_DATA", WORKSPACE / "data")).expanduser().absolute()
UPSTREAM = (
    Path(os.environ.get("BERNACT_UPSTREAM", WORKSPACE / "upstream"))
    .expanduser()
    .absolute()
)
VENDOR = WORKSPACE / "envs/vendor"

SOLVER = METHODS / "action_solver"
SOLVER_POLICIES = SOLVER / "solver_recovery"
FIELD_C1 = SOLVER / "local_action_field/field_c1"
PLANAR_CUBE_DECODER = SOLVER / "coarse_localization/plane_decoder.py"
NATIVE_CUBE_DECODER = SOLVER / "coarse_localization/native_cube_decoder.py"
MEMORY = METHODS / "spatial_memory"
JOINT_TRAINING = METHODS / "joint_training"
DRIVER_SUPPORT = METHODS / "runtime_environment"
EVAL_CODE = ROOT / "evaluation"
EVAL_NATIVE = EVAL_CODE / "native_simulation"
TRAIN_CODE = ROOT / "training"
WEIGHTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
FFMPEG = UPSTREAM / "ffmpeg/ffmpeg-linux64-v4.2.2"

EXTERNAL_ROOTS = {"$DATA": DATA, "$UPSTREAM": UPSTREAM, "$WORKSPACE": WORKSPACE}


def artifact_path(value):
    """Resolve a project-relative reference or a tagged external path."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] in EXTERNAL_ROOTS:
        return EXTERNAL_ROOTS[path.parts[0]].joinpath(*path.parts[1:])
    return ROOT / path


def relative_reference(value):
    """Encode source paths relative to the release or configured asset roots."""
    path = Path(value).absolute()
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    for marker, directory in EXTERNAL_ROOTS.items():
        if path.is_relative_to(directory):
            return (Path(marker) / path.relative_to(directory)).as_posix()
    return path.as_posix()


@lru_cache(maxsize=4096)
def _digest_at_stat(path, device, inode, size, mtime_ns, ctime_ns):
    del device, inode, size, mtime_ns, ctime_ns
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_digest(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _digest_at_stat(
        path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    )


@lru_cache(maxsize=4)
def _migration_pairs(mtime_ns):
    del mtime_ns
    return json.loads((METHODS / "source_migrations.json").read_text())


def matches_source(value, expected):
    """Check an existing binding against its verified migrated counterpart."""
    path = artifact_path(value)
    if not path.is_file():
        return False
    observed = file_digest(path)
    if observed == expected:
        return True
    pairs = METHODS / "source_migrations.json"
    if not pairs.is_file():
        return False
    originals = _migration_pairs(pairs.stat().st_mtime_ns).get(
        relative_reference(path), {}
    )
    return observed == originals.get(expected)
