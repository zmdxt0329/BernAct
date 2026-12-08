"""Native RLBench observation, fixed rigid augmentation and RVT-2 encoding recipes."""

import copy
import hashlib
import math


INPUT_KEYS = ("global_images", "points", "colors", "proprio", "language_features")
SCENE_BOUNDS = [-0.3, -0.5, 0.6, 0.7, 0.5, 1.6]
FIXED_TABLE = (
    (10.0, 5.0, 5.0),
    (-10.0, -5.0, -5.0),
    (25.0, 5.0, -5.0),
    (-25.0, -5.0, 5.0),
)


def variant_uid(uid, variant):
    if not isinstance(uid, str) or not uid or "::fixed_rigid_v" in uid:
        raise ValueError("Base UID must have no variant suffix")
    if type(variant) is not int or variant not in (-1, 0, 1, 2, 3):
        raise ValueError("variant must be -1 or 0..3")
    return uid if variant == -1 else uid + "::fixed_rigid_v" + str(variant)


def row_address(n, physical_index, variant):
    if (
        type(n) is not int
        or n < 1
        or type(physical_index) is not int
        or not 0 <= physical_index < n
    ):
        raise ValueError("Invalid canonical row address")
    variant_uid("check", variant)
    return physical_index if variant == -1 else n + variant * n + physical_index


def transform_spec(variant, pivot, scene_bounds=SCENE_BOUNDS):
    variant_uid("check", variant)
    if variant == -1:
        raise ValueError("Base row needs no transform")
    if len(scene_bounds) != 6 or len(pivot) != 3:
        raise ValueError("Expected bounds6 and pivot3")
    widths = [float(scene_bounds[i + 3]) - float(scene_bounds[i]) for i in range(3)]
    if min(widths) <= 0 or not all(math.isfinite(x) for x in [*widths, *pivot]):
        raise ValueError("Invalid bounds/pivot")
    yaw, tx, ty = FIXED_TABLE[variant]
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    scale = 2 / max(widths)
    return dict(
        name="fixed_table_v" + str(variant),
        variant_id=variant,
        yaw_deg=yaw,
        translation_mm=[tx, ty, 0.0],
        A=[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        translation=[tx * 0.001 * scale, ty * 0.001 * scale, 0.0],
        pivot=list(map(float, pivot)),
        normalization_scale_per_m=scale,
    )


def inverse_spec(spec):
    out = copy.deepcopy(spec)
    A = spec["A"]
    t = spec["translation"]
    out["A"] = [list(x) for x in zip(*A)]
    out["translation"] = [-sum(A[j][i] * t[j] for j in range(3)) for i in range(3)]
    return out


TENSOR_LAYOUT = {
    "proprio": ("float32", (13,)),
    "big_features": ("float16", (3, 128, 16, 16)),
    "hand_features": ("float16", (3, 128, 16, 16)),
    "centers": ("float32", (3,)),
    "global_features": ("float16", (3, 128, 16, 16)),
    "global_tokens": ("float16", (845, 512)),
    "local_tokens": ("float16", (845, 512)),
    "language_eot": ("float32", (512,)),
    "target_p": ("float64", (3,)),
    "target_R": ("float64", (3, 3)),
    "target_g": ("int64", ()),
    "target_uv": ("float32", (3, 2)),
}


def output_record(base, variant, n):
    source = base["metadata"]
    uid = source["sample_id"]
    index = base["physical_index"]
    return dict(
        row=row_address(n, index, variant),
        physical_index=index,
        variant=variant,
        sample_id=variant_uid(uid, variant),
        canonical_uid=uid,
        base_sample_id=uid,
        source_sample_id=uid,
        split="train" if variant == -1 else "train_aug",
        source_split="train",
        task=source["task"],
        task_index=source["task_index"],
        stage_index=source["policy_timestep"],
        episode_uid=source["episode_uid"],
        current_frame=source["frame_index"],
        frame_index=source["frame_index"],
        target_frame=source["target_frame"],
        decision_step=source["policy_timestep"],
        decision_horizon=source["episode_length"],
        language=source["language"],
        language_key=hashlib.sha256(source["language"].encode()).hexdigest(),
        ignore_collisions=source["target"]["ignore_collisions"],
        label_source=source["label_source"],
        source_metadata=source,
    )


def select_document(document, tasks):
    """Select every augmentation-start-zero expert transition, variable stages.

    Canonical frame/target/label rules are the original contract's rules. Only
    its three-task allowlist and constant per-task keypoint count are removed.
    """
    task = document.get("task")
    if (
        document.get("format") != "official_peract_rlbench18_samples_v1"
        or document.get("split") != "train"
        or task not in tasks
    ):
        raise ValueError("Only original official TRAIN task manifests are accepted")
    episodes = {e["episode_uid"]: e for e in document["episodes"]}
    if len(episodes) != len(document["episodes"]):
        raise ValueError("Duplicate episode UID")
    for episode in episodes.values():
        frames = episode["keypoint_frames"]
        if (
            episode.get("task", task) != task
            or episode.get("split", "train") != "train"
            or not frames
            or any(type(x) is not int or x < 1 for x in frames)
            or any(a >= b for a, b in zip(frames, frames[1:]))
            or len(frames) > 25
        ):
            raise ValueError("Invalid ordered episode keypoints/horizon25")
    rows = []
    seen = set()
    for row in document["samples"]:
        if row["augmentation_start_frame"] != 0:
            continue
        if row["episode_uid"] not in episodes:
            raise ValueError("Unknown sample episode UID")
        episode = episodes[row["episode_uid"]]
        frames = episode["keypoint_frames"]
        step = row["policy_timestep"]
        if type(step) is not int or not 0 <= step < len(frames):
            raise ValueError("Invalid decision ordinal")
        key = (episode["episode_uid"], step)
        if key in seen:
            raise ValueError("Duplicate canonical transition")
        seen.add(key)
        expected = 0 if step == 0 else frames[step - 1]
        label = row["label_source"]
        if not (
            row["split"] == "train"
            and row["task"] == task
            and row["episode_dir"] == episode["episode_dir"]
            and row["frame_index"] == expected
            and row["target_frame"] == frames[step]
            and row["episode_length"] == 25
            and row["sample_weight"] == 1
            and label["pose_and_gripper_frame"] == frames[step]
            and label["ignore_collisions_frame"] == frames[step] - 1
            and row["target"]["gripper_open"] in (0, 1)
            and row["target"]["ignore_collisions"] in (0, 1)
        ):
            raise ValueError(
                "Canonical expert chain/label provenance mismatch: " + row["sample_id"]
            )
        variant_uid(row["sample_id"], -1)
        rows.append(copy.deepcopy(row))
    expected = {
        (e["episode_uid"], step)
        for e in episodes.values()
        for step in range(len(e["keypoint_frames"]))
    }
    if seen != expected:
        raise ValueError("Missing expert chain transitions")
    return rows


def transform_points(value, condition):
    import torch

    A = torch.as_tensor(condition["A"], device=value.device, dtype=torch.float64)
    pivot = torch.as_tensor(
        condition["pivot"], device=value.device, dtype=torch.float64
    )
    t = torch.as_tensor(
        condition["translation"], device=value.device, dtype=torch.float64
    )
    return ((value.double() - pivot) @ A.T + pivot + t).to(dtype=value.dtype)


def transform_inputs(original_inputs, condition):
    """Only observation data; deliberately omit stale global_images from return.

    Rotations are world column0 then column1, NOT interleaved/row-packed.
    Caller must freshly render global_images and recompute predicted coarse center.
    """
    import torch

    if set(original_inputs) != set(INPUT_KEYS):
        raise ValueError("Only the five original observation inputs permitted")
    state = original_inputs["proprio"]
    out = state.clone()
    if state.shape != (13,):
        raise ValueError("Expected original13state")
    A = torch.as_tensor(condition["A"], device=state.device, dtype=torch.float64)
    out[:3] = transform_points(state[:3], condition)
    columns = A @ torch.stack((state[3:6], state[6:9]), dim=1).double()
    out[3:6] = columns[:, 0].to(state)
    out[6:9] = columns[:, 1].to(state)
    return dict(
        points=transform_points(original_inputs["points"], condition),
        colors=original_inputs["colors"],
        proprio=out,
        language_features=original_inputs["language_features"],
    )


def transform_targets(targets, condition):
    """Evaluation reference only; never passed into transform_inputs or rendering."""
    import torch

    A = torch.as_tensor(condition["A"], device=targets["R"].device, dtype=torch.float64)
    return dict(
        p=transform_points(targets["p"], condition),
        R=(A @ targets["R"].double()).to(targets["R"]),
        g=targets["g"].clone(),
    )


def transformed_record(base, pivot, variant, metadata):
    """ROOT calls after obtaining original c0. No original rendered images survive."""
    import torch

    if base["variant"] != -1:
        raise ValueError("Only original canonical input may generate fixed variants")
    if "language_features" not in base["inputs"]:
        raise ValueError("Encode real CLIP tokens before rigid transformation")
    condition = transform_spec(variant, pivot, metadata["scene_bounds"])
    inputs = transform_inputs(dict(global_images=None, **base["inputs"]), condition)
    targets = transform_targets(base["targets"], condition)
    inverse = transform_targets(targets, inverse_spec(condition))
    p_error = float((inverse["p"] - base["targets"]["p"]).abs().max())
    r_error = float((inverse["R"] - base["targets"]["R"]).abs().max())
    if p_error > 1e-6 or r_error > 1e-6:
        raise ValueError("Rigid target inverse roundtrip failed")
    if not torch.equal(inputs["proprio"][9:13], base["inputs"]["proprio"][9:13]):
        raise ValueError("Rigid transform changed non-pose state")
    if not torch.equal(targets["g"], base["targets"]["g"]):
        raise ValueError("Rigid transform changed gripper target")
    return dict(
        format=base["format"],
        physical_index=base["physical_index"],
        variant=variant,
        canonical_uid=variant_uid(base["sample_id"], variant),
        sample_id=base["sample_id"],
        flat_index=row_address(metadata["base_count"], base["physical_index"], variant),
        metadata=base["metadata"],
        inputs=inputs,
        targets=targets,
        language=base["language"],
        transform=condition,
        inverse_target_p_error=p_error,
        inverse_target_R_error=r_error,
        raw_source_assets_verified=base["raw_source_assets_verified"],
    )


def encode_batch(
    records,
    frontend,
    renderer,
    global_capture,
    local_capture,
    device,
    *,
    verify_prefix=False,
):
    """Inputs only until captures complete; GT only used for labels and coverage afterward."""
    import torch

    points = [r["inputs"]["points"].to(device) for r in records]
    colors = [r["inputs"]["colors"].to(device) for r in records]
    proprio = torch.stack([r["inputs"]["proprio"] for r in records]).to(device)
    language = torch.stack([r["inputs"]["language_features"] for r in records]).to(
        device
    )
    images = torch.stack(
        [renderer.render_global(pc, rgb) for pc, rgb in zip(points, colors)]
    ).to(dtype=torch.float16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        global_tokens, global_features = global_capture(
            frontend.global_encoder, images, language, proprio
        )
        logits = frontend.heatmap_head(global_features)
        maps = logits.flatten(2).softmax(-1).reshape_as(logits)
        centers = renderer.heatmap_to_center(maps)
        big_images = renderer.render_large(points, colors, centers)
        local_tokens, big_features = local_capture(
            frontend.local_encoder, big_images, language, proprio
        )
        hand_images = renderer.render_large(points, colors, proprio[:, :3])
        hand_features = frontend.local_encoder(
            hand_images, language_features=language, proprio=proprio
        )
        if verify_prefix:
            for encoder, prefix, final in [
                (frontend.global_encoder, global_tokens, global_features),
                (frontend.local_encoder, local_tokens, big_features),
            ]:
                replay = prefix
                for block in encoder.layers[6:]:
                    replay = encoder._block(replay, block)
                replay = (
                    encoder.fc_aft_attn(replay[:, 77:])
                    .reshape(len(records), 3, 16, 16, 128)
                    .permute(0, 1, 4, 2, 3)
                    .contiguous()
                )
                if not torch.equal(replay, final):
                    raise RuntimeError(
                        "Actual captured native prefix suffix replay differs"
                    )
    target_p = torch.stack([r["targets"]["p"] for r in records])
    target_R = torch.stack([r["targets"]["R"] for r in records])
    target_g = torch.stack([r["targets"]["g"] for r in records])
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        uv = (
            renderer._get_backend()
            .get_pt_loc_on_img(
                target_p[:, None].to(device=device, dtype=torch.float32), fix_cam=True
            )[:, 0]
            .detach()
            .cpu()
        )
    # Coverage is recorded, never silently drops or projects expert labels.
    local_p = (target_p - centers.detach().cpu().double()) * 4.0
    coverage = [
        dict(
            global_inside=bool((p.abs() <= 1).all()),
            field_inside=bool((l.abs() <= 1).all()),
            p_global=p.tolist(),
            p_field=l.tolist(),
        )
        for p, l in zip(target_p, local_p)
    ]
    eot = torch.stack(
        [r["inputs"]["language_features"][r["language"]["eot_index"]] for r in records]
    )
    return dict(
        proprio=proprio.detach().cpu().float(),
        centers=centers.detach().cpu().float(),
        global_tokens=global_tokens.detach().cpu().half(),
        local_tokens=local_tokens.detach().cpu().half(),
        global_features=global_features.detach().cpu().half(),
        big_features=big_features.detach().cpu().half(),
        hand_features=hand_features.detach().cpu().half(),
        language_eot=eot.float(),
        target_p=target_p.double(),
        target_R=target_R.double(),
        target_g=target_g.long(),
        target_uv=uv.float(),
    ), coverage


class RawReader:
    """Build current-frame inputs from bound RGB-D and low-dimensional metadata."""

    def __init__(self, dataset, config):
        from pose_field import language, rlbench_data

        self.dataset = dataset
        self.config = config
        self.reader = rlbench_data.RLBenchObservationReader(SCENE_BOUNDS, dataset)
        self.language = language.FrozenCLIPTextEncoder(
            config["data"]["text_encoder"]["checkpoint"]
        )
        self.seen_files = set()
        self.text = {}

    def read(self, row, compact_index):
        import torch
        from bernact_paths import file_digest
        from pose_field import pose_data, rendering, state

        folder = self.dataset / row["episode_dir"]
        for name, digest in (row["metadata_sha256"] | row["image_sha256"]).items():
            path = folder / name
            if path not in self.seen_files:
                if file_digest(path) != digest:
                    raise ValueError(f"RLBench payload digest differs for {path}")
                self.seen_files.add(path)
        raw = self.reader.read(row)
        points, colors = rendering.rgbd_to_point_cloud(raw["cameras"])
        bounds = torch.as_tensor(raw["scene_bounds"], dtype=torch.float32).reshape(2, 3)
        keep = ((points >= bounds[0]) & (points <= bounds[1])).all(-1)
        points = (points[keep] - bounds.mean(0)) * (2 / (bounds[1] - bounds[0]).max())
        proprio = state.build_proprio(
            **raw["robot_state"], scene_bounds=raw["scene_bounds"]
        )
        targets = pose_data.target_from_record(
            row, self.config["domain"], raw["scene_bounds"], include_root=False
        )
        instruction = row["language"]
        if instruction not in self.text:
            features = self.language(instruction)
            tokenizer = self.language._tokenizer
            ids = [
                tokenizer.encoder["<|startoftext|>"],
                *tokenizer.encode(instruction),
                tokenizer.encoder["<|endoftext|>"],
            ]
            tokens = torch.zeros(77, dtype=torch.long)
            tokens[: len(ids)] = torch.tensor(ids)
            self.text[instruction] = (
                dict(
                    text=instruction,
                    features_encoded=True,
                    token_ids=tokens,
                    eot_index=int(tokens.argmax()),
                    encoder_signature=self.language.signature,
                ),
                features,
            )
        language_record, features = self.text[instruction]
        return dict(
            format="basic_chain_raw_current_v1",
            physical_index=compact_index,
            variant=-1,
            canonical_uid=row["sample_id"],
            sample_id=row["sample_id"],
            metadata=row,
            inputs=dict(
                points=points.contiguous(),
                colors=colors[keep].contiguous(),
                proprio=proprio,
                language_features=features,
            ),
            targets=targets,
            language=language_record,
            raw_source_assets_verified=True,
        )


def keypoints(demo):
    """The pinned PerAct heuristic and adjacent-final-keypoint rule."""
    import numpy as np

    previous = demo[0].gripper_open
    stopped_buffer = 0
    result = []
    for index, obs in enumerate(demo):
        stable_gripper = index < len(demo) - 2 and (
            obs.gripper_open
            == demo[index + 1].gripper_open
            == demo[index - 1].gripper_open
            and demo[index - 2].gripper_open == demo[index - 1].gripper_open
        )
        stopped = (
            stopped_buffer <= 0
            and np.allclose(obs.joint_velocities, 0, atol=0.1)
            and index != len(demo) - 2
            and stable_gripper
        )
        stopped_buffer = 4 if stopped else stopped_buffer - 1
        if index != 0 and (
            obs.gripper_open != previous or index == len(demo) - 1 or stopped
        ):
            result.append(index)
        previous = obs.gripper_open
    if len(result) > 1 and result[-1] - 1 == result[-2]:
        result.pop(-2)
    return result


def raw_train_directory(root):
    return next(
        (path for path in (root / "raw/train", root / "train", root) if path.is_dir()),
        root,
    )


def raw_task_rows(root, task):
    """Recreate canonical decision-chain records directly from official raw TRAIN100."""
    from bernact_paths import file_digest
    from pose_field.rlbench_data import (
        CAMERAS,
        _read_low_dim_episode,
        _RLBenchUnpickler,
    )

    folder = raw_train_directory(root) / task / "all_variations/episodes"
    for episode in range(100):
        episode_id = f"episode{episode}"
        path = folder / episode_id
        relative = path.relative_to(root).as_posix()
        episode_uid = f"train/{task}/{episode_id}"
        files = (
            "low_dim_obs.pkl",
            "variation_number.pkl",
            "variation_descriptions.pkl",
        )
        metadata = {name: file_digest(path / name) for name in files}
        demo = _read_low_dim_episode(path / "low_dim_obs.pkl")
        with (path / "variation_number.pkl").open("rb") as stream:
            variation = int(_RLBenchUnpickler(stream).load())
        with (path / "variation_descriptions.pkl").open("rb") as stream:
            descriptions = _RLBenchUnpickler(stream).load()
        landmarks = keypoints(demo)
        if not landmarks or len(landmarks) > 25 or not descriptions:
            raise ValueError(f"Invalid canonical expert demonstration at {path}")
        for step, target_frame in enumerate(landmarks):
            frame = 0 if step == 0 else landmarks[step - 1]
            expert = demo[target_frame]
            pose = expert.gripper_pose.tolist()
            labels = dict(
                pose_and_gripper_frame=target_frame,
                ignore_collisions_frame=target_frame - 1,
                low_dim_obs_sha256=metadata["low_dim_obs.pkl"],
            )
            images = {
                f"{camera}_{kind}/{frame}.png": file_digest(
                    path / f"{camera}_{kind}/{frame}.png"
                )
                for camera in CAMERAS
                for kind in ("rgb", "depth")
            }
            yield dict(
                sample_id=f"{episode_uid}/aug0/decision{step}/frame{frame}/target{target_frame}",
                observation_id=f"{episode_uid}/frame{frame}/decision{step}",
                episode_uid=episode_uid,
                episode_id=episode_id,
                task=task,
                split="train",
                episode_dir=relative,
                variation_number=variation,
                language=descriptions[0],
                language_descriptions=descriptions,
                augmentation_start_frame=0,
                frame_index=frame,
                target_frame=target_frame,
                policy_timestep=step,
                episode_length=25,
                image_sha256=images,
                metadata_sha256=metadata,
                target=dict(
                    position_world_m=pose[:3],
                    quaternion_xyzw_raw=pose[3:],
                    gripper_open=int(expert.gripper_open),
                    ignore_collisions=int(demo[target_frame - 1].ignore_collisions),
                ),
                label_source=labels,
                sample_weight=1,
            )
