"""Prepare the original BernAct TRAIN rows on a filesystem chosen by the caller."""

import argparse
from contextlib import contextmanager
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys

from bernact_paths import SOLVER, UPSTREAM, file_digest
from . import native_data as native, training_assets as assets


def official_rows(tasks):
    rows = []
    root = assets.dataset_root()
    for task_index, task in enumerate(tasks):
        relative = Path("manifests/train") / f"{task}.json"
        path = root / relative
        if path.is_file():
            document = assets.read(path)
            if document["task"] != task or len(document["episodes"]) != 100:
                raise ValueError(
                    f"Exactly the official 100 TRAIN episodes required for {task}"
                )
            selected = native.select_document(document, tasks)
            for row in selected:
                row.update(
                    manifest_path=relative.as_posix(),
                    episode_dir=f"raw/train/{task}/all_variations/episodes/{row['episode_id']}",
                )
        else:
            selected = native.raw_task_rows(root, task)
        for row in selected:
            row.update(
                physical_index=len(rows),
                base_sample_id=row["sample_id"],
                canonical_uid=row["sample_id"],
                variant=-1,
                stage_index=row["policy_timestep"],
                task_index=task_index,
            )
            rows.append(row)
    if (
        len(rows) != assets.N_BASE + 1
        or rows[assets.EXCLUDED_INDEX]["sample_id"] != assets.EXCLUDED_UID
    ):
        raise ValueError(
            "Official TRAIN canonical row count and registered exclusion differ"
        )
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Official TRAIN canonical row UIDs must be unique")
    extra = rows.pop(assets.EXCLUDED_INDEX)
    assets.validate_official_metadata(rows)
    return dict(
        base_count=assets.N_BASE,
        scene_bounds=native.SCENE_BOUNDS,
        tasks=list(tasks),
        rows=rows,
    ), extra


def _save_raw(path, raw):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        torch.save(raw, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _spec(root, path, digest=None, **fields):
    return dict(
        path=path.relative_to(root).as_posix(),
        nbytes=path.stat().st_size,
        sha256=digest if digest is not None else file_digest(path),
        **fields,
    )


def _publish(root, packet, metadata, raw_sources, extra, origin):
    assets.write(root / "packet.json", packet)
    assets.write(root / "metadata.json", metadata)
    assets.write(root / "raw_sources.json", dict(rows=raw_sources))
    documents = {name: file_digest(root / name) for name in assets.DOCUMENTS}
    manifest = dict(
        schema=assets.BUNDLE_SCHEMA,
        n_base=assets.N_BASE,
        total_rows=assets.TOTAL_ROWS,
        excluded_uid=assets.EXCLUDED_UID,
        canonical_uid_sha256=assets.json_digest(
            [row["sample_id"] for row in metadata["rows"]]
        ),
        rvt2_sha256=assets.RVT2_SHA,
        clip_sha256=assets.CLIP_SHA,
        documents=documents,
        history_only=extra,
        origin=origin,
    )
    bundle = dict(
        root=root,
        manifest=manifest,
        packet=packet,
        metadata=metadata,
        raw_manifest=dict(rows=raw_sources),
    )
    assets.validate_bundle(bundle)
    assets.write(root / "bundle.json", manifest)
    return manifest


@contextmanager
def _locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "bundle.json").exists():
            raise FileExistsError(f"Prepared TRAIN bundle already exists at {root}")
        yield


def _legacy_file(source, destination, size):
    if not source.is_file() or source.stat().st_size != size:
        raise ValueError(f"Original cache payload size differs for {source}")
    if destination.exists():
        if destination.samefile(source):
            return
        if file_digest(destination) == file_digest(source):
            return
        raise ValueError(
            f"Existing destination cache contains different bytes at {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        source = source.resolve(strict=True)
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in (
            errno.EXDEV,
            errno.EPERM,
            errno.EOPNOTSUPP,
            errno.EMLINK,
        ):
            raise
        temporary = destination.with_name(destination.name + ".partial")
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def import_cache(root, source, extra_path):
    """Rehome the frozen native c0 cache using relative descriptors and content SHA-256."""
    source = source.resolve()
    if not (source / "packet.json").exists():
        source = source / "global"
    if root == source or root == source.parent:
        raise ValueError(
            "Prepared TRAIN assets require a destination separate from the source cache"
        )
    with _locked(root):
        paths = dict(
            packet=source / "packet.json",
            metadata=source.parent / "metadata.json",
            raw=source / "raw_sources.json",
        )
        receipt = assets.read(source / "receipt.json")
        for key, path in paths.items():
            field = "raw_sources_sha256" if key == "raw" else key + "_sha256"
            assets.verify_file(path, receipt[field], f"Original TRAIN cache {key}")
        if receipt["status"] != "complete" or receipt["coverage_outside_count"] != 0:
            raise ValueError("Complete original official TRAIN cache required")
        packet, metadata, raw = (
            assets.read(paths[key]) for key in ("packet", "metadata", "raw")
        )
        export_packet = {
            key: packet[key]
            for key in (
                "records",
                "n_base",
                "total_rows",
                "frame_scale",
                "scene_bounds",
                "decoder_boxes",
                "base_checkpoint_sha256",
            )
        }
        storage = {}
        for key, spec in packet["tensor_storage"].items():
            if receipt["tensor_storage_sha256"][key] != spec["sha256"]:
                raise ValueError(
                    f"Original TRAIN tensor digest receipt differs for {key}"
                )
            path = root / "tensors" / f"{key}.bin"
            _legacy_file(source / "tensors" / f"{key}.bin", path, spec["nbytes"])
            storage[key] = {**spec, "path": path.relative_to(root).as_posix()}
        export_packet["tensor_storage"] = storage
        raw_sources = []
        for row in raw["rows"]:
            name = Path(row["path"]).name
            path = root / "raw" / name
            _legacy_file(source / "raw" / name, path, row["nbytes"])
            raw_sources.append(
                {
                    key: row[key]
                    for key in (
                        "physical_index",
                        "source_physical_index",
                        "sample_id",
                        "nbytes",
                        "sha256",
                    )
                }
                | dict(path=path.relative_to(root).as_posix())
            )
        history = root / "history_only.pt"
        if extra_path is not None:
            import torch

            old = torch.load(
                extra_path, map_location="cpu", weights_only=True, mmap=True
            )
            if (
                old["sample_id"] != assets.EXCLUDED_UID
                or not old["raw_source_assets_verified"]
            ):
                raise ValueError(
                    "Supplied history-only raw input disagrees with the registered observation"
                )
            _legacy_file(extra_path, history, extra_path.stat().st_size)
        elif not history.exists():
            assets.verify_weights(text=True)
            config = assets.model_config()
            _, extra = official_rows(metadata["tasks"])
            reader = native.RawReader(assets.dataset_root(), config)
            _save_raw(history, reader.read(extra, assets.EXCLUDED_INDEX))
        extra = _spec(root, history, sample_id=assets.EXCLUDED_UID)
        wanted_metadata = dict(
            rows=metadata["rows"],
            base_count=assets.N_BASE,
            tasks=metadata["tasks"],
            scene_bounds=metadata["scene_bounds"],
        )
        return _publish(
            root,
            export_packet,
            wanted_metadata,
            raw_sources,
            extra,
            dict(
                kind="imported_native_cache",
                original_packet_sha256=receipt["packet_sha256"],
            ),
        )


def _encoding_arrays(root, torch):
    arrays = {}
    folder = root / "tensors"
    folder.mkdir(exist_ok=True)
    for key, (dtype, shape) in native.TENSOR_LAYOUT.items():
        size = assets.TOTAL_ROWS * math.prod(shape)
        path = folder / f"{key}.bin"
        nbytes = size * assets.DTYPE_BYTES[dtype]
        if path.exists() and path.stat().st_size != nbytes:
            raise ValueError(f"Incomplete native TRAIN array at {path}")
        arrays[key] = torch.from_file(
            str(path), shared=True, size=size, dtype=getattr(torch, dtype)
        ).reshape(assets.TOTAL_ROWS, *shape)
    return arrays


def _boot_paths():
    for path in (
        SOLVER,
        UPSTREAM / "RVT/rvt",
        UPSTREAM / "RVT/rvt/libs/point-renderer",
    ):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def prepare(root, gpu, batch_size):
    import torch
    from .native_training_inputs import build_frozen

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one CUDA device for native TRAIN encoding")
    assets.verify_weights()
    torch.set_num_threads(1)
    torch.manual_seed(20260922)
    torch.cuda.manual_seed_all(20260922)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    if str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix(
        "gpu-"
    ) != gpu.lower().removeprefix("gpu-"):
        raise ValueError("Selected preparation GPU differs from CUDA device")
    from spatial_memory import runtime

    cfg = runtime.config("spatial")
    model_config = assets.model_config()
    with _locked(root):
        metadata, extra_row = official_rows(cfg["tasks"])
        signature = dict(
            metadata=assets.json_digest(metadata),
            rvt2=assets.RVT2_SHA,
            clip=assets.CLIP_SHA,
            encoding_batch_size=batch_size,
            encoding_grouping="original_source_order_before_exclusion",
        )
        binding = root / "preparation.json"
        if binding.exists() and assets.read(binding) != signature:
            raise ValueError(
                "Preparation settings differ from the existing partial cache"
            )
        assets.write(binding, signature)
        frontend, renderer, capture_global, capture_local = build_frozen(
            model_config, device
        )
        arrays = _encoding_arrays(root, torch)
        reader = native.RawReader(assets.dataset_root(), model_config)
        extra_file = root / "history_only.pt"
        if not extra_file.exists():
            _save_raw(extra_file, reader.read(extra_row, assets.EXCLUDED_INDEX))
        records = [None] * assets.TOTAL_ROWS
        source_count = assets.N_BASE + 1
        physical_metadata = dict(metadata, base_count=source_count)
        source_rows = list(metadata["rows"])
        source_rows.insert(assets.EXCLUDED_INDEX, extra_row)
        for start in range(0, source_count, batch_size):
            end = min(start + batch_size, source_count)
            journal = root / "journal" / f"{start:05d}.json"
            if journal.is_file():
                for row in assets.read(journal):
                    records[row["row"]] = row
                continue
            items = []
            for source_index in range(start, end):
                row = source_rows[source_index]
                if source_index == assets.EXCLUDED_INDEX:
                    path = extra_file
                else:
                    physical = source_index - (source_index > assets.EXCLUDED_INDEX)
                    path = root / "raw" / f"{physical:05d}.pt"
                    if not path.exists():
                        _save_raw(path, reader.read(row, source_index))
                raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if raw["metadata"] != row or raw["physical_index"] != source_index:
                    raise ValueError(f"Partial raw cache UID differs at {source_index}")
                items.append(raw)
            committed = []
            pivots = None
            for variant in (-1, 0, 1, 2, 3):
                augmented = (
                    items
                    if variant == -1
                    else [
                        native.transformed_record(
                            base, pivot, variant, physical_metadata
                        )
                        for base, pivot in zip(items, pivots)
                    ]
                )
                values, coverage = native.encode_batch(
                    augmented,
                    frontend,
                    renderer,
                    capture_global,
                    capture_local,
                    device,
                    verify_prefix=variant == -1 and start == 0,
                )
                if variant == -1:
                    pivots = values["centers"].tolist()
                for index, (item, support) in enumerate(zip(augmented, coverage)):
                    old = item["metadata"]["physical_index"]
                    if old == assets.EXCLUDED_INDEX:
                        continue
                    physical = old - (old > assets.EXCLUDED_INDEX)
                    row = native.output_record(
                        dict(item, physical_index=physical), variant, assets.N_BASE
                    )
                    address = row["row"]
                    for key, value in values.items():
                        arrays[key][address].copy_(value[index])
                    row.update(
                        coverage=support,
                        source_physical_index=old,
                        source_row=(variant + 1) * source_count + old,
                        language_eot_index=item["language"]["eot_index"],
                        native_pivot=pivots[index],
                    )
                    if not support["global_inside"]:
                        raise ValueError(
                            f"Native GLOBAL expert target outside the preserved chart at {address}"
                        )
                    if variant >= 0:
                        row.update(
                            {
                                key: item[key]
                                for key in (
                                    "transform",
                                    "inverse_target_p_error",
                                    "inverse_target_R_error",
                                )
                            }
                        )
                    records[address] = row
                    committed.append(row)
            for key in arrays:
                with (root / "tensors" / f"{key}.bin").open("rb") as stream:
                    os.fsync(stream.fileno())
            assets.write(journal, committed)
            if start % (batch_size * 32) == 0 or end == source_count:
                retained = end - (end > assets.EXCLUDED_INDEX)
                print(
                    f"Encoded {retained}/{assets.N_BASE} canonical rows and their four rigid variants",
                    flush=True,
                )
        if any(row is None for row in records):
            raise ValueError("Missing native encoded rows after preparation")
        del arrays
        storage = {
            key: _spec(
                root,
                root / "tensors" / f"{key}.bin",
                dtype=dtype,
                shape=[assets.TOTAL_ROWS, *shape],
            )
            for key, (dtype, shape) in native.TENSOR_LAYOUT.items()
        }
        raw_sources = [
            _spec(
                root,
                root / "raw" / f"{i:05d}.pt",
                physical_index=i,
                source_physical_index=row["physical_index"],
                sample_id=row["sample_id"],
            )
            for i, row in enumerate(metadata["rows"])
        ]
        packet = dict(
            n_base=assets.N_BASE,
            total_rows=assets.TOTAL_ROWS,
            records=records,
            scene_bounds=native.SCENE_BOUNDS,
            frame_scale=4.0,
            decoder_boxes=[[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]],
            base_checkpoint_sha256=assets.RVT2_SHA,
            tensor_storage=storage,
        )
        return _publish(
            root,
            packet,
            metadata,
            raw_sources,
            _spec(root, extra_file, sample_id=assets.EXCLUDED_UID),
            dict(
                kind="regenerated_official_rlbench_train",
                encoding_batch_size=batch_size,
                encoding_grouping="original_source_order_before_exclusion",
            ),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=assets.bundle_root())
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "check", help="Validate a prepared bundle and official weight paths"
    )
    check.add_argument("--hash-payloads", action="store_true")
    reuse = sub.add_parser(
        "import-cache",
        help="Publish a relative bundle from existing native TRAIN assets",
    )
    reuse.add_argument(
        "cache", type=Path, help="Native global packet directory or its parent"
    )
    reuse.add_argument(
        "--history-only",
        type=Path,
        help="Existing excluded observation; otherwise rebuild from official raw data",
    )
    generate = sub.add_parser(
        "prepare", help="Regenerate from the official RLBench TRAIN100 episodes"
    )
    generate.add_argument("--gpu", help="CUDA device index or UUID")
    generate.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    root = args.output.expanduser().resolve()
    _boot_paths()
    if args.command == "check":
        assets.verify_weights(text=False)
        bundle = assets.prepared_bundle(root)
        if args.hash_payloads:
            specs = [
                *bundle["packet"]["tensor_storage"].values(),
                *bundle["raw_manifest"]["rows"],
                bundle["manifest"]["history_only"],
            ]
            for spec in specs:
                assets.verify_file(
                    assets.path_in(root, spec["path"]),
                    spec["sha256"],
                    "Prepared TRAIN payload",
                )
        result = bundle["manifest"]
    elif args.command == "import-cache":
        result = import_cache(root, args.cache, args.history_only)
    else:
        from runtime_environment import machine

        if not 1 <= args.batch_size <= 192:
            parser.error("--batch-size requires a value from 1 to 192")
        selected = machine.selected_gpus(args.gpu)
        if len(selected) != 1:
            parser.error("Select one CUDA device with --gpu")
        uuid = next(iter(selected.values()))
        os.environ.update(machine.driver_environment(os.environ))
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        result = prepare(root, uuid, args.batch_size)
    print(json.dumps(dict(path=str(root), **result), ensure_ascii=False, indent=2))
