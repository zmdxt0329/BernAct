"""Prepare and launch a BernAct native evaluation campaign."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def smoke(S, controller, task):
    import audit

    if task not in S.full_tasks():
        raise ValueError(f"Expected an official RLBench TEST task, got {task!r}")
    S.verify_test_data([task], 1)
    gpu, uuid = next(iter(S.RUNTIME.selected_gpus().items()))
    S.RUNTIME.require_idle(gpu, uuid, S.RUNTIME.minimum_gpu_bytes())
    name = f"diagnostic-{task}-{time.time_ns()}"
    folder = S.ROOT / "runtime/native" / name
    source = folder / "sources.json"
    digest = S.freeze_sources(source)
    plan = controller.make_plan(name, source, digest)
    job = next(job for job in controller.jobs(plan) if job["task"] == task)
    job.update(physical_gpu=gpu, gpu_uuid=uuid)
    job_file = folder / "job.json"
    S.write(job_file, job, exclusive=True)
    output = Path(job["output"])
    env = S.RUNTIME.worker_environment(gpu, uuid, output)
    env.update(
        BERNACT_GPU_MAP=json.dumps({gpu: uuid}),
        BERNACT_CHECKPOINT=str(S.SNAPSHOT),
        BERNACT_PYTHON=str(S.PYTHON),
    )
    command = [
        str(S.PYTHON),
        "-B",
        str(S.ROOT / "worker.py"),
        "--job-file",
        str(job_file),
        "--diagnostic",
    ]
    log_path = output / "worker.log"
    print(f"Native smoke output {output}", flush=True)
    with log_path.open("x") as log:
        completed = subprocess.run(
            command, cwd=S.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if completed.returncode:
        raise RuntimeError(
            f"Native smoke worker exited {completed.returncode}. See {log_path}"
        )
    readiness = S.read(output / "runtime_ready.json")
    if (
        readiness.get("all_six_adopted") is not True
        or readiness.get("first_prediction_complete") is not True
    ):
        raise RuntimeError(
            f"Native smoke worker did not complete checkpoint adoption: {output}"
        )
    proof = audit.audit_output(job, episode_count=1)
    if (
        not proof["complete"]
        or proof["verified_episodes"] != 1
        or proof["verified_videos"] != 1
    ):
        raise RuntimeError(f"Expected one complete TEST episode and video: {output}")
    print(
        json.dumps(
            dict(
                output=str(output),
                task=task,
                physical_gpu=gpu,
                gpu_uuid=uuid,
                completed_episodes=1,
                native_successes=proof["native_successes"],
                verified_videos=1,
            )
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-file")
    mode.add_argument("--prepare", metavar="CAMPAIGN")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run one native TEST episode in the foreground",
    )
    parser.add_argument(
        "--task", help="Official RLBench task for --smoke (default close_jar)"
    )
    parser.add_argument(
        "--devices", help="Comma-separated physical GPU indices or full NVIDIA UUIDs"
    )
    parser.add_argument(
        "--checkpoint", help="Directory containing the matched BernAct snapshot"
    )
    parser.add_argument(
        "--rlbench-root", help="Directory containing the RLBench TEST dataset"
    )
    parser.add_argument("--coppeliasim-root", help="CoppeliaSim installation directory")
    parser.add_argument(
        "--max-workers-per-gpu", type=int, choices=range(1, 6), default=1
    )
    args = parser.parse_args(argv)
    for value, name in (
        (args.devices, "BERNACT_DEVICES"),
        (args.checkpoint, "BERNACT_CHECKPOINT"),
        (args.rlbench_root, "BERNACT_RLBENCH_ROOT"),
        (args.coppeliasim_root, "BERNACT_COPPELIASIM_ROOT"),
    ):
        if value is not None:
            os.environ[name] = value
    os.environ["BERNACT_PORTABLE"] = "1"
    import support as S
    import controller

    if args.task and not args.smoke:
        parser.error("--task requires --smoke")
    if args.smoke:
        return smoke(S, controller, args.task or "close_jar")

    if args.prepare:
        name = args.prepare
        if Path(name).name != name or name in (".", "..") or (S.RUNS / name).exists():
            parser.error("Prepare requires a fresh campaign name")
        if not (S.SNAPSHOT / "manifest.json").is_file():
            parser.error(
                f"Missing checkpoint manifest: {S.SNAPSHOT / 'manifest.json'}. Set BERNACT_CHECKPOINT."
            )
        folder = S.ROOT / "runtime/native" / name
        folder.mkdir(parents=True, exist_ok=False)
        source = folder / "sources.json"
        try:
            digest = S.freeze_sources(source)
            plan_path = folder / "plan.json"
            plan = controller.make_plan(
                name, source, digest, devices=os.environ.get("BERNACT_DEVICES")
            )
            if os.environ.get("BERNACT_RLBENCH_ROOT"):
                plan["rlbench_root"] = str(S.RUNTIME.rlbench_split("test"))
            if os.environ.get("BERNACT_COPPELIASIM_ROOT") or os.environ.get(
                "COPPELIASIM_ROOT"
            ):
                plan["coppeliasim_root"] = str(S.RUNTIME.coppeliasim_root())
            S.write(plan_path, plan, exclusive=True)
        except BaseException:
            source.unlink(missing_ok=True)
            folder.rmdir()
            raise
        print(plan_path)
        return

    candidate = Path(args.plan_file).expanduser()
    plan_path = (
        candidate if candidate.is_file() else S.artifact_path(args.plan_file)
    ).resolve()
    plan = S.read(plan_path)
    if "BERNACT_CHECKPOINT" not in os.environ:
        S.SNAPSHOT = S.artifact_path(plan["snapshot"]).resolve()
    os.environ["BERNACT_CHECKPOINT"] = str(S.SNAPSHOT)
    for key, path in (
        ("BERNACT_RLBENCH_ROOT", plan.get("rlbench_root")),
        ("BERNACT_COPPELIASIM_ROOT", plan.get("coppeliasim_root")),
    ):
        value = os.environ.get(key) or path
        if value:
            os.environ[key] = str(Path(value).expanduser().resolve())
    controller.validate_plan(plan)
    if (
        plan["campaign_id"].startswith("diagnostic-")
        or plan_path.parent != S.ROOT / "runtime/native" / plan["campaign_id"]
    ):
        raise ValueError("Owned frozen plan file required")
    S.verify_sources(
        plan["evaluation_source_manifest"], plan["evaluation_source_manifest_sha256"]
    )
    receipt = plan_path.with_name("controller_launch.json")
    if receipt.exists() or S.artifact_path(plan["campaign_root"]).exists():
        raise FileExistsError(
            "Preserve prior launch/campaign; never replay a launched test"
        )
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    S.verify_test_data(S.full_tasks(), S.EPISODES_PER_TASK)
    S.RUNTIME.coppeliasim_root()
    gpus = S.RUNTIME.selected_gpus(
        os.environ.get("BERNACT_DEVICES", plan.get("devices"))
    )
    free_by_gpu = {
        str(gpu): S.RUNTIME.require_idle(gpu, uuid, S.RUNTIME.minimum_gpu_bytes())
        for gpu, uuid in gpus.items()
    }
    env.update(
        BERNACT_GPU_MAP=json.dumps(gpus),
        MEMORY_EVAL_GPU=str(next(iter(gpus))),
        BERNACT_PYTHON=str(S.PYTHON),
    )
    log_path = plan_path.with_name("controller.log")
    command = [
        str(S.PYTHON),
        "-B",
        str(S.ROOT / "controller.py"),
        "--plan-file",
        str(plan_path),
        "--max-workers-per-gpu",
        str(args.max_workers_per_gpu),
    ]
    with log_path.open("x") as stream:
        process = subprocess.Popen(
            command,
            cwd=S.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    info = S.LIFE.process_info(process.pid)
    if info is None or info["session"] != process.pid or info["pgid"] != process.pid:
        process.terminate()
        process.wait()
        raise RuntimeError("Detached owner session identity unavailable")
    record = dict(
        campaign_id=plan["campaign_id"],
        pid=process.pid,
        birth_ticks=info["birth_ticks"],
        command=command,
        log=str(log_path),
        gpus={str(g): u for g, u in gpus.items()},
        observed_free_bytes=free_by_gpu,
        launched_at=time.time(),
        initial_max_workers=args.max_workers_per_gpu,
        snapshot_manifest_sha256=plan["expected_manifest_sha256"],
    )
    S.write(receipt, record, exclusive=True)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
