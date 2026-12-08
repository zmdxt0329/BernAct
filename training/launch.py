"""Launch BernAct training on one assigned physical GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

METHODS = Path(__file__).resolve().parents[1] / "methods"
sys.path.insert(0, str(METHODS))

from runtime_environment import driver_runtime, machine
from spatial_memory import runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=tuple(runtime.KINDS), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--devices",
        "--gpu",
        help="Physical NVIDIA GPU index or UUID (uses the first selected GPU)",
    )
    parser.add_argument(
        "--rlbench-root", help="Directory containing the RLBench dataset"
    )
    parser.add_argument(
        "--train-assets",
        help="Directory containing the prepared training input manifest",
    )
    parser.add_argument("--probe-updates", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args(argv)
    os.environ["BERNACT_PORTABLE"] = "1"
    for value, key in (
        (args.rlbench_root, "BERNACT_RLBENCH_ROOT"),
        (args.train_assets, "BERNACT_TRAIN_ASSETS"),
    ):
        if value:
            os.environ[key] = str(Path(value).expanduser().resolve())
    gpu, uuid = next(iter(machine.selected_gpus(args.devices).items()))
    cfg = runtime.config(args.kind, physical_gpu=gpu, gpu_uuid=uuid)
    runtime.plan(cfg)
    output = runtime.run_dir(args.kind, args.run_id)
    if output.exists():
        raise FileExistsError("Preserve an existing training/probe run: " + str(output))
    env = machine.driver_environment(os.environ)
    free = machine.require_idle(gpu, uuid, machine.minimum_gpu_bytes())
    python = machine.python()
    python_paths = filter(None, env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys((str(METHODS), *python_paths)))
    env.update(
        CUDA_VISIBLE_DEVICES=uuid,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF=env.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
    )
    command = [
        str(python),
        "-B",
        "-m",
        "spatial_memory.train",
        "--kind",
        args.kind,
        "--run-id",
        args.run_id,
        "--gpu-uuid",
        uuid,
        "--physical-gpu",
        str(gpu),
    ]
    if args.probe_updates:
        command += ["--probe-updates", str(args.probe_updates)]
    logs = output.parent / "launch_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / (output.name + ".log")
    with log.open("x") as stream:
        process = subprocess.Popen(
            command,
            cwd=runtime.ROOT.parent,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    record = dict(
        kind=args.kind,
        physical_gpu=gpu,
        gpu_uuid=uuid,
        pid=process.pid,
        birth_ticks=driver_runtime.process_stat(process.pid)["birth_ticks"],
        run_path=str(output),
        log=str(log),
        command=command,
        probe_updates=args.probe_updates,
        observed_free_bytes=free,
        launched_at=time.time(),
    )
    receipt = logs / (output.name + ".json")
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    if args.wait:
        code = process.wait()
        record.update(exit_code=code, waited=True, ended_at=time.time())
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(dict(kind=args.kind, exit_code=code, waited=True)), flush=True)
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
