"""Content-bound inputs for a fresh BernAct training run."""

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

from bernact_paths import DATA, MEMORY, UPSTREAM, file_digest
from . import native_data

RECIPE = MEMORY / "training_recipe"
N_BASE = 11953
TOTAL_ROWS = 5 * N_BASE
EXCLUDED_INDEX = 1953
EXCLUDED_UID = "train/turn_tap/episode74/aug0/decision0/frame0/target80"
RVT2_SHA = "25b4cdeae72ac98ecf7eac79604d6553f50d4f8bef6cb2610631875b42cf437f"
CLIP_SHA = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
CANONICAL_UID_SHA = "b90650a082b5cc358543a72e90c185a1808ee94b0ff33e8cb7e38a781f892aa7"
CANONICAL_CONTENT_SHA = (
    "898a98aabab1db2d2e5fe0b1075ca55df65e790a89c81dcfe063620fb505b79f"
)
BUNDLE_SCHEMA = "bernact_native_train_assets_v1"
DOCUMENTS = ("packet.json", "metadata.json", "raw_sources.json")
DTYPE_BYTES = {"float16": 2, "float32": 4, "float64": 8, "int64": 8}


def environment_path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def bundle_root():
    return environment_path("BERNACT_TRAIN_ASSETS", DATA / "bernact/train_assets")


def dataset_root():
    return environment_path("BERNACT_RLBENCH_ROOT", DATA / "rlbench_official_peract_v1")


def rvt2_path():
    return environment_path(
        "BERNACT_RVT2_WEIGHTS", UPSTREAM / "checkpoints/rvt2/model_99.pth"
    )


def clip_path():
    return environment_path(
        "BERNACT_CLIP_WEIGHTS", UPSTREAM / "checkpoints/clip/RN50.pt"
    )


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def json_digest(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("x") as stream:
            json.dump(
                value,
                stream,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_file(path, expected, purpose):
    if not path.is_file():
        raise FileNotFoundError(f"{purpose} is missing at {path}")
    if file_digest(path) != expected:
        raise ValueError(
            f"{purpose} does not match the registered content SHA-256 at {path}"
        )
    return path


def verify_weights(*, text=True):
    verify_file(
        rvt2_path(), RVT2_SHA, "Official RVT-2 model_99.pth (BERNACT_RVT2_WEIGHTS)"
    )
    if text:
        verify_file(
            clip_path(), CLIP_SHA, "Official CLIP RN50.pt (BERNACT_CLIP_WEIGHTS)"
        )


def model_config():
    value = read(RECIPE / "model_config.json")
    value["vision"]["pretrained_checkpoint"] = str(rvt2_path())
    value["data"]["text_encoder"]["checkpoint"] = str(clip_path())
    value["data"]["scene_bounds"] = list(native_data.SCENE_BOUNDS)
    return value


def path_in(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"Prepared training asset requires a bundle-relative path: {name}"
        )
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Prepared training asset escapes the bundle: {name}")
    return path


def inspect_inputs():
    root = bundle_root()
    paths = dict(
        bundle=root / "bundle.json",
        rvt2=rvt2_path(),
        clip=clip_path(),
        rlbench=dataset_root(),
    )
    available = {key: path.is_file() for key, path in paths.items() if key != "rlbench"}
    dataset = paths["rlbench"]
    raw = native_data.raw_train_directory(dataset)
    task = "put_item_in_drawer"
    available["rlbench"] = (dataset / "manifests/train" / f"{task}.json").is_file() or (
        raw / task / "all_variations/episodes/episode0/low_dim_obs.pkl"
    ).is_file()
    return dict(
        paths={key: str(path) for key, path in paths.items()},
        available=available,
        preparation="prepare_training.py prepare or prepare_training.py import-cache",
        validation="prepare_training.py check",
    )


def read_bundle(root=None):
    root = bundle_root() if root is None else Path(root).resolve()
    manifest_path = root / "bundle.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Prepared BernAct TRAIN bundle is missing: {manifest_path}. "
            "Run prepare_training.py prepare or import-cache first."
        )
    manifest = read(manifest_path)
    if (
        manifest.get("schema") != BUNDLE_SCHEMA
        or manifest.get("n_base") != N_BASE
        or manifest.get("total_rows") != TOTAL_ROWS
        or manifest.get("excluded_uid") != EXCLUDED_UID
        or manifest.get("rvt2_sha256") != RVT2_SHA
        or manifest.get("clip_sha256") != CLIP_SHA
        or set(manifest.get("documents", {})) != set(DOCUMENTS)
    ):
        raise ValueError("Invalid BernAct TRAIN bundle manifest")
    for name, digest in manifest["documents"].items():
        verify_file(path_in(root, name), digest, f"TRAIN bundle {name}")
    return dict(
        root=root,
        manifest=manifest,
        manifest_path=manifest_path,
        packet_path=root / "packet.json",
        packet=read(root / "packet.json"),
        metadata=read(root / "metadata.json"),
        raw_manifest=read(root / "raw_sources.json"),
    )


def validate_official_metadata(rows):
    keys = ("sample_id", "metadata_sha256", "image_sha256", "language", "target")
    content = ([row[key] for key in keys] for row in rows)
    if json_digest(list(content)) != CANONICAL_CONTENT_SHA:
        raise ValueError(
            "Official TRAIN canonical source observations, labels or language differ"
        )


def validate_bundle(bundle):
    root = bundle["root"]
    packet, metadata = bundle["packet"], bundle["metadata"]
    records, raw = packet["records"], bundle["raw_manifest"]["rows"]
    if (
        packet.get("base_checkpoint_sha256") != RVT2_SHA
        or packet.get("n_base") != N_BASE
        or packet.get("total_rows") != TOTAL_ROWS
        or metadata.get("base_count") != N_BASE
        or len(records) != TOTAL_ROWS
        or len(raw) != N_BASE
        or len(metadata["rows"]) != N_BASE
        or packet.get("scene_bounds") != native_data.SCENE_BOUNDS
        or packet.get("frame_scale") != 4.0
        or packet.get("decoder_boxes") != [[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]]
        or set(packet.get("tensor_storage", {})) != set(native_data.TENSOR_LAYOUT)
    ):
        raise ValueError("Prepared native TRAIN packet chart, layout or counts differ")
    if (
        bundle["manifest"]["canonical_uid_sha256"] != CANONICAL_UID_SHA
        or json_digest([row["sample_id"] for row in records[:N_BASE]])
        != CANONICAL_UID_SHA
    ):
        raise ValueError("Prepared native TRAIN packet canonical UID order differs")
    for key, (dtype, dimensions) in native_data.TENSOR_LAYOUT.items():
        spec = packet["tensor_storage"][key]
        shape = [TOTAL_ROWS, *dimensions]
        if (
            spec["dtype"] != dtype
            or spec["shape"] != shape
            or spec["nbytes"] != math.prod(shape) * DTYPE_BYTES[dtype]
        ):
            raise ValueError(f"Native TRAIN tensor layout differs for {key}")
        if path_in(root, spec["path"]).stat().st_size != spec["nbytes"]:
            raise ValueError(f"Native TRAIN tensor byte length differs for {key}")
    for i, (source, row) in enumerate(zip(raw, metadata["rows"])):
        old = i + (i >= EXCLUDED_INDEX)
        if (
            source["physical_index"] != i
            or source["source_physical_index"] != old
            or row["physical_index"] != old
            or row["sample_id"] != source["sample_id"]
            or records[i]["source_metadata"] != row
            or records[i]["sample_id"] != row["sample_id"]
            or row["sample_id"] == EXCLUDED_UID
            or path_in(root, source["path"]).stat().st_size != source["nbytes"]
        ):
            raise ValueError(f"Native TRAIN canonical source binding differs at {i}")
    validate_official_metadata(metadata["rows"])
    for address, row in enumerate(records):
        variant = address // N_BASE - 1
        physical = address % N_BASE
        canonical = records[physical]
        source_address = (variant + 1) * (N_BASE + 1) + raw[physical][
            "source_physical_index"
        ]
        expected = dict(
            row=address,
            physical_index=physical,
            variant=variant,
            source_physical_index=raw[physical]["source_physical_index"],
            source_row=source_address,
            canonical_uid=canonical["sample_id"],
            sample_id=native_data.variant_uid(canonical["sample_id"], variant),
            source_split="train",
            split="train" if variant == -1 else "train_aug",
        )
        if (
            any(row.get(key) != item for key, item in expected.items())
            or row["source_metadata"] != metadata["rows"][physical]
            or row["decision_horizon"] != 25
            or row["coverage"]["global_inside"] is not True
        ):
            raise ValueError(
                f"Native TRAIN, fixed rigid transform or row identity differs at {address}"
            )
    extra = bundle["manifest"]["history_only"]
    if (
        extra["sample_id"] != EXCLUDED_UID
        or path_in(root, extra["path"]).stat().st_size != extra["nbytes"]
    ):
        raise ValueError("History-only observation binding differs")
    return bundle


@lru_cache(maxsize=2)
def prepared_bundle(root):
    return validate_bundle(read_bundle(root))


def verified_payload(root, spec, proof_folder):
    """Rehash content on first use after copying or altering the local payload."""
    import fcntl

    path = path_in(root, spec["path"])
    digest = spec["sha256"]
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"Invalid TRAIN payload SHA-256 for {path}")
    stat = path.stat()
    if stat.st_size != spec["nbytes"]:
        raise ValueError(f"TRAIN payload byte length differs for {path}")

    def fingerprint(value):
        return [
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        ]

    identity = dict(path=str(path), sha256=digest, stat=fingerprint(stat))
    proof_folder.mkdir(parents=True, exist_ok=True)
    proof = proof_folder / f"{digest}.json"
    with (proof_folder / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = read(proof) if proof.exists() else {}
        if cached.get("sha256") != digest or cached.get("stat") != identity["stat"]:
            verify_file(path, digest, "Prepared TRAIN payload")
            if fingerprint(path.stat()) != identity["stat"]:
                raise ValueError(f"TRAIN payload changed while it was hashed: {path}")
            write(proof, identity)
    return path
