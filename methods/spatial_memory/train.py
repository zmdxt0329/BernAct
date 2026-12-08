"""Train the BernAct position, field, Axis, collision, and memory modules together."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from spatial_memory import runtime


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--gpu-uuid")
    p.add_argument("--physical-gpu", type=int)
    p.add_argument("--kind", choices=tuple(runtime.KINDS), required=True)
    p.add_argument("--run-id", default="train")
    p.add_argument("--probe-updates", type=int, default=0)
    p.add_argument("--capture-gradients", action="store_true")
    return p.parse_args(argv)


def validate_args(args):
    if not args.run_id or Path(args.run_id).name != args.run_id:
        raise ValueError("Simple unique run-id required")
    if args.probe_updates < 0 or args.probe_updates > 3:
        raise ValueError("Probe updates must be 0..3")
    if args.capture_gradients and not args.probe_updates:
        raise ValueError("Gradient capture is probe-only")


def run(args):
    validate_args(args)
    if not args.gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        raise ValueError(
            "ROOT-assigned --gpu-uuid must match CUDA_VISIBLE_DEVICES exactly"
        )
    c, components, native, live = runtime.bind(
        args.kind, args.gpu_uuid, args.run_id, args.physical_gpu
    )
    cfg = c.config("c1")
    budget = c.plan(cfg)
    output = c.run_dir("c1")
    if output.exists():
        raise FileExistsError("Preserve existing run: " + str(output))
    output.mkdir(parents=True)
    os.environ.update(c.setup(cfg))
    sys.dont_write_bytecode = True
    inputs = None
    history = None
    step = 0
    started = time.perf_counter()
    c.write(
        output / "status.json",
        dict(
            status="initializing",
            budget=budget,
            completed_updates=0,
            total_updates=18720,
            **c.timestamp(),
        ),
    )
    try:
        from spatial_memory import checkpoint, training
        from joint_training import batch_policy as policy, collision_training as core
        import numpy as np
        import torch

        sources = runtime.source_manifest()
        c.write(output / "source_manifest.json", sources)
        c.write(output / "training_inputs.json", c._spatial_input_receipt)
        estimate = checkpoint.disk_estimate(runtime.TRAINABLE_ELEMENTS)
        needed = (
            estimate["estimated_bytes"]
            if not args.probe_updates
            else estimate["estimated_bytes"] // 34 * 2
        )
        checkpoint_root = runtime.checkpoint_dir(args.kind, args.run_id)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(checkpoint_root).free
        if shutil.disk_usage(output).free < 8 * 2**30:
            raise OSError("Insufficient SSD hot-cache headroom")
        if not args.probe_updates:
            needed *= 2
        c.write(
            output / "disk_admission.json",
            dict(estimate, required_bytes_this_run=needed, free_bytes=free),
        )
        if free < needed:
            raise OSError("Insufficient checkpoint disk headroom")
        if torch.cuda.device_count() != 1:
            raise ValueError("Exactly one ROOT-leased CUDA device required")
        device = torch.device("cuda", 0)
        actual = (
            str(torch.cuda.get_device_properties(device).uuid)
            .lower()
            .removeprefix("gpu-")
        )
        if actual != args.gpu_uuid.lower().removeprefix("gpu-"):
            raise ValueError("Physical GPU UUID differs")
        torch.cuda.set_device(device)
        torch.set_num_threads(1)
        torch.cuda.reset_peak_memory_stats(device)
        inputs = live.LiveInputs(cfg, device)
        from spatial_memory.native_training_inputs import load_collision_features

        features, targets, collision_statistics, feature_identity = (
            load_collision_features(core, inputs)
        )
        c.write(output / "collision_inputs_identity.json", feature_identity)
        c.write(
            output / "collision_statistics.json",
            dict(
                rows=collision_statistics["rows"],
                split="train",
                mean=collision_statistics["mean"].tolist(),
                std=collision_statistics["std"].tolist(),
                sha256=core.statistics_sha(collision_statistics),
            ),
        )
        branches, optimizer, model_config = components.build_components(
            cfg, inputs.templates(), inputs.statistics, device
        )
        initial = {name: b.digest(b.named) for name, b in branches.items()}
        frozen = {name: b.digest(native._frozen(b)) for name, b in branches.items()}
        native_options = [
            {k: v for k, v in g.items() if k != "params"}
            for g in optimizer.param_groups
        ]
        if len(native_options) != 12:
            raise ValueError("Original twelve optimizer groups required")
        head = core.make_head(cfg["collision_head_seed"]).to(device).train()
        collision = core.CollisionBranch(head, branches["field"].digest)
        core.add_head_group(optimizer, head)
        branches["collision"] = collision
        if native_options != [
            {k: v for k, v in g.items() if k != "params"}
            for g in optimizer.param_groups[:12]
        ]:
            raise ValueError("Native optimizer options changed")
        actors = {name: b.named for name, b in branches.items()}
        covered = [id(p) for g in optimizer.param_groups for p in g["params"]]
        if (
            len(optimizer.param_groups) != 13
            or len(covered) != len(set(covered))
            or set(covered) != {id(p) for a in actors.values() for p in a.values()}
            or sum(p.numel() for a in actors.values() for p in a.values()) != 84050233
        ):
            raise ValueError("Unified five actor optimizer ownership/count differs")
        head_initial = collision.digest(collision.named)
        memory, bridge, history, actors, weighted, hooks = training.initialize(
            cfg,
            inputs,
            branches,
            optimizer,
            initial,
            frozen,
            collision,
            output,
            verify_first_cache=bool(args.probe_updates),
        )
        native_actors = {n: b.named for n, b in branches.items()}
        memory_parameter_steps = dict.fromkeys(actors["memory"], 0)
        memory_initial = collision.digest(actors["memory"])
        c.write(output / "history_identity.json", history.identity)
        extra_metadata = training.metadata_extra(cfg, model_config, history)
        c.write(output / "model_configuration.json", model_config)
        binding = dict(
            variant=cfg["variant"],
            memory_kind=cfg["memory_kind"],
            history_identity_sha256=runtime.json_sha(history.identity),
            track_manifest_sha256=history.identity.get("track_manifest_sha256"),
            memory_shape_contract=cfg["memory"]["shape_contract"],
            memory_contract=cfg["memory"],
            memory_contract_sha256=runtime.json_sha(cfg["memory"]),
            config_sha256=core.json_sha(cfg),
            source_sha256=sources["sha256"],
            row_order_sha256=inputs.source_identity["uid_order_sha256"],
            records_sha256=inputs.source_identity["records_sha256"],
            sample_weights="all_one",
            statistics_sha256=c.sha(inputs.run / "statistics.json"),
            collision_feature_identity_sha256=core.json_sha(feature_identity),
            collision_statistics_sha256=core.statistics_sha(collision_statistics),
        )
        if cfg["variant"] == "field_c1":
            binding["field_c1_contract_sha256"] = runtime.json_sha(
                extra_metadata["field_c1_contract"]
            )
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed(cfg["seed"])
        counts = Counter()
        eligible_counts = {name: Counter() for name in actors}
        component_updates = dict.fromkeys(actors, 0)
        exposures = dict.fromkeys(actors, 0)
        completed_epoch = 0
        proofs = {}
        training_seconds = 0.0
        last_epoch = 0
        epoch_counts = Counter()
        disjoint_proof = None

        c.write(
            output / "initial.json",
            dict(
                config=cfg,
                budget=budget,
                binding=binding,
                initial_trainable_sha256=initial,
                head_fresh_sha256=head_initial,
                frozen_sha256=frozen,
                native_initial_receipts={
                    n: b.extra for n, b in branches.items() if n != "collision"
                },
                collision_input_identity=feature_identity,
                feature_contract=core.FEATURE_CONTRACT,
                head_tensors=len(collision.named),
                head_elements=sum(p.numel() for p in collision.named.values()),
                trainable_elements=runtime.TRAINABLE_ELEMENTS,
                optimizer_group_count=14,
                memory_initial_sha256=memory_initial,
                memory_hooks=hooks,
                memory_contract=cfg["memory"],
                optimizer_groups=[
                    {k: v for k, v in g.items() if k != "params"}
                    for g in optimizer.param_groups
                ],
                probe_updates=args.probe_updates,
                **c.timestamp(),
            ),
        )
        checkpoint_path = None
        for epoch, rows in policy.training_batches(cfg):
            if epoch != last_epoch:
                if runtime.source_manifest()["sources"] != sources["sources"]:
                    raise ValueError("Source identity changed mid-run")
                last_epoch = epoch
                epoch_counts = Counter()
            tick = time.perf_counter()
            scale = policy.lr_scale(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = group["_schedule_peak"] * scale
            optimizer.zero_grad(set_to_none=True)
            denoms = dict.fromkeys(native_actors, 0.0)
            numerators = dict.fromkeys(native_actors, 0.0)
            valid = {name: [] for name in native_actors}
            seen = []
            for micro_index, micro_rows in enumerate(
                native.microbatches(rows, cfg["microbatch_size"])
            ):
                c.write(
                    output / "status.json",
                    dict(
                        status="running",
                        epoch=epoch,
                        completed_updates=step,
                        microbatch=micro_index + 1,
                        logical_rows=len(rows),
                        total_updates=budget["total_updates"],
                        seconds=time.perf_counter() - started,
                        **c.timestamp(),
                    ),
                )
                result = core.forward_joint(
                    components,
                    branches,
                    weighted,
                    micro_rows,
                    epoch,
                    features,
                    targets,
                    collision_statistics,
                )
                native._finite(
                    torch,
                    list(result["losses"].items())
                    + [("summed_numerator", result["backward_loss"])],
                    "native_forward",
                )
                if args.probe_updates and disjoint_proof is None:
                    ce_numerator = result["losses"]["collision"] * len(micro_rows)
                    disjoint_proof = core.ce_disjoint_proof(
                        ce_numerator,
                        {n: a for n, a in actors.items() if n != "collision"},
                        head,
                    )
                    c.write(
                        output / "collision_disjoint_gradient_proof.json",
                        disjoint_proof,
                    )
                with components.backend_precision(torch, "field"):
                    result["backward_loss"].backward()
                for name, b in branches.items():
                    if name not in proofs and b.last_valid_count:
                        if name == "collision":
                            proofs[name] = core.head_gradient_gate(b)
                        else:
                            native._finite(
                                torch,
                                ((key, p.grad) for key, p in b.named.items()),
                                name + "_first_gradient",
                            )
                            proofs[name] = native._json_value(
                                native._first_native_gradient(b, torch)
                            )
                    denominator = result["weighted_denominators"][name]
                    if denominator != result["effective_batch_sizes"][name]:
                        raise ValueError("Unit-weight native denominator differs")
                    denoms[name] += denominator
                    numerators[name] += (
                        float(result["losses"][name].detach()) * denominator
                    )
                    valid[name].extend(result["eligible_row_ids"][name])
                seen.extend(micro_rows)
                del result
                for b in branches.values():
                    b.release_batch()
            if seen != rows or valid["collision"] != rows:
                raise ValueError("Logical collision/all-row order differs")
            for name, b in branches.items():
                b.last_logical_count = len(rows)
                b.last_valid_count = len(valid[name])
                b.last_valid_rows = valid[name]
            core.normalize({n: a.values() for n, a in native_actors.items()}, denoms)
            memory_receipt, memory_gate = training.finish_memory_update(
                bridge, actors, valid, rows, denoms, memory_parameter_steps
            )
            gradient_receipt = native.gradient_gate(branches, torch)
            gradient_receipt["collision"] = core.head_gradient_gate(collision)
            gradient_receipt["memory"] = memory_gate
            if "memory" not in proofs and memory_gate["active"]:
                proofs["memory"] = memory_gate
            if args.capture_gradients and step == 0:
                native._save_torch(
                    torch,
                    output / "first_gradients.pt",
                    {
                        n: {
                            k: p.grad.detach().cpu() if p.grad is not None else None
                            for k, p in a.items()
                        }
                        for n, a in actors.items()
                    },
                )
            optimizer.step()
            step += 1
            counts.update(rows)
            epoch_counts.update(rows)
            for name in actors:
                component_updates[name] += int(bool(valid[name]))
                exposures[name] += len(valid[name])
                eligible_counts[name].update(valid[name])
            native._finite(
                torch,
                (
                    (name + "." + k, p)
                    for name, a in actors.items()
                    for k, p in a.items()
                ),
                "parameter_after_step",
            )
            native._finite(
                torch, native._optimizer_tensors(optimizer, torch), "Adam_after_step"
            )
            adam = native._adam_receipt(branches, optimizer, component_updates)
            adam["memory"] = training.memory_adam_receipt(
                actors["memory"], optimizer, memory_parameter_steps
            )
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - tick
            training_seconds += seconds
            losses = {
                name: numerators[name] / denoms[name] if denoms[name] else 0.0
                for name in native_actors
            }
            record = dict(
                epoch=epoch,
                completed_updates=step,
                total_updates=budget["total_updates"],
                row_ids=rows,
                eligible_row_ids=valid,
                denominators=denoms,
                valid_counts={n: len(v) for n, v in valid.items()},
                native_losses=losses,
                total_loss=sum(losses.values()),
                learning_rates=[g["lr"] for g in optimizer.param_groups],
                seconds=seconds,
                training_seconds=training_seconds,
                native_forward_counts={
                    n: b._native_forward_count for n, b in branches.items()
                },
                component_updates=component_updates.copy(),
                effective_exposures=exposures.copy(),
                gradient_receipt=gradient_receipt,
                adam_receipt=adam,
                memory_context=memory_receipt,
                history=history.report(),
                memory=native._memory(torch, device),
                binding=binding,
            )
            c.append(output / "updates.jsonl", record)
            c.write(
                output / "status.json",
                dict(
                    status="running",
                    epoch=epoch,
                    completed_updates=step,
                    total_updates=budget["total_updates"],
                    native_losses=losses,
                    total_loss=sum(losses.values()),
                    seconds=seconds,
                    training_seconds=training_seconds,
                    memory=native._memory(torch, device),
                    **c.timestamp(),
                ),
            )
            is_complete = step % budget["updates_per_epoch"] == 0
            if is_complete:
                if epoch_counts != Counter({r: 1 for r in range(cfg["total_rows"])}):
                    raise ValueError("Epoch lost or repeated rows")
                completed_epoch = epoch
                c.append(
                    output / "epoch_coverage.jsonl",
                    dict(
                        epoch=epoch,
                        rows=cfg["total_rows"],
                        each_row=1,
                        completed_updates=step,
                    ),
                )
            probe_finished = bool(args.probe_updates and step >= args.probe_updates)
            if (is_complete and policy.retain_epoch(epoch)) or probe_finished:
                for name, b in branches.items():
                    if (
                        name != "collision"
                        and b.digest(native._frozen(b)) != frozen[name]
                    ):
                        raise ValueError("Frozen model changed: " + name)
                progress = dict(
                    completed_updates=step,
                    completed_epoch=completed_epoch,
                    row_counts=dict(counts),
                    component_updates=component_updates.copy(),
                    effective_exposures=exposures.copy(),
                    eligible_counts={n: dict(v) for n, v in eligible_counts.items()},
                    sampler_seed=cfg["seed"],
                    sampler="python_random_seed_plus_epoch_full_shuffle",
                    first_active_proofs=proofs,
                    native_forward_counts={
                        n: b._native_forward_count for n, b in branches.items()
                    },
                    training_seconds=training_seconds,
                    scheduler=dict(
                        completed_updates=step,
                        scheduler_epochs=100,
                        total_updates=31200,
                    ),
                    next_epoch=completed_epoch + 1,
                    epoch_complete=is_complete,
                    memory_parameter_steps=memory_parameter_steps.copy(),
                    input_runtime_state=dict(
                        frontend_initialized=inputs._frontend is not None,
                        renderer_initialized=inputs._renderer is not None,
                    ),
                )
                metadata = dict(
                    **extra_metadata,
                    mode="c1",
                    config=cfg,
                    train_stats=inputs.statistics,
                    model_configuration=model_config,
                    sources=sources,
                    initial_sha256=initial,
                    head_fresh_sha256=head_initial,
                    frozen_sha256=frozen,
                    feature_contract=core.FEATURE_CONTRACT,
                    collision_statistics=collision_statistics,
                    collision_input_identity=feature_identity,
                    global_exposures=sum(counts.values()),
                    probe=bool(args.probe_updates),
                    budget=budget,
                )
                checkpoint_path = checkpoint.save_snapshot(
                    checkpoint_root, actors, optimizer, progress, binding, metadata
                )
                c.append(
                    output / "checkpoint_io.jsonl",
                    dict(
                        path=str(checkpoint_path),
                        epoch=completed_epoch,
                        completed_updates=step,
                        checkpoint_manifest_sha256=checkpoint.sha(
                            checkpoint_path / "manifest.json"
                        ),
                        actual_bytes=sum(
                            json.loads((checkpoint_path / "manifest.json").read_text())[
                                "bytes"
                            ].values()
                        ),
                    ),
                )
            print(
                json.dumps(
                    dict(epoch=epoch, update=step, seconds=seconds, losses=losses)
                ),
                flush=True,
            )
            if probe_finished:
                break
        if not args.probe_updates:
            native.validate_counts(counts, step, sum(counts.values()), cfg)
        complete = dict(
            status="probe_complete" if args.probe_updates else "complete",
            completed_updates=step,
            completed_epoch=completed_epoch,
            total_updates=budget["total_updates"],
            global_exposures=sum(counts.values()),
            component_updates=component_updates,
            effective_exposures=exposures,
            training_seconds=training_seconds,
            seconds=time.perf_counter() - started,
            binding=binding,
            checkpoint=str(checkpoint_path),
            checkpoint_manifest_sha256=checkpoint.sha(
                checkpoint_path / "manifest.json"
            ),
            final_trainable_sha256={n: collision.digest(a) for n, a in actors.items()},
            frozen_sha256=frozen,
            history=history.report(),
            memory_parameter_steps=memory_parameter_steps,
            first_active_proofs=proofs,
            adam_receipt=adam,
            collision_disjoint_proof=disjoint_proof,
            first_gradients_sha256=checkpoint.sha(output / "first_gradients.pt")
            if args.capture_gradients
            else None,
            memory=native._memory(torch, device),
            **c.timestamp(),
        )
        c.write(output / "complete.json", complete)
        c.write(output / "status.json", complete)
    except BaseException as error:
        import traceback

        failure = dict(
            status="failed",
            completed_updates=step,
            total_updates=budget["total_updates"],
            error=str(error),
            traceback=traceback.format_exc(),
            seconds=time.perf_counter() - started,
            **c.timestamp(),
        )
        c.write(output / "failure.json", failure)
        c.write(output / "status.json", failure)
        raise
    finally:
        if history is not None:
            history.close()
        if inputs is not None:
            inputs.close()


def main():
    args = parse_args()
    validate_args(args)
    if args.inspect:
        print(json.dumps(runtime.inspect(args.kind), indent=2))
        return
    run(args)


if __name__ == "__main__":
    main()
