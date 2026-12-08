"""Read and count committed episodes across the evaluation workers."""

from functools import lru_cache
from pathlib import Path

import support as S


@lru_cache(maxsize=18)
def _task_index(task):
    return S.partition_tasks(task).index(task)


def expected_episode(job, episode):
    task, repeat, epoch, variant = (
        job["task"],
        job["repeat"],
        job["epoch"],
        job["variant"],
    )
    return dict(
        mode="c1",
        epoch=epoch,
        repeat=repeat,
        task=task,
        source_split="test",
        evaluation_variant=variant,
        snapshot_manifest_sha256=job["expected_manifest_sha256"],
        horizon=job["horizon"],
        task_index=_task_index(task),
        episode_number=episode,
        episode_uid=f"{variant}/E{epoch:03d}/r{repeat + 1}/test/{task}/episode{episode}",
    )


def finished_jsonl(path):
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return []
    rows = []
    for line in data.splitlines(keepends=True):
        if line.endswith(b"\n"):
            row = S.LIFE.decode_json(line)
            if type(row) is not dict:
                raise ValueError(f"Expected an episode object in {path}")
            rows.append(row)
    return rows


def aggregate(job_rows, *, episode_count=S.EPISODES_PER_TASK):
    """Count verified episode identities without grouping workers by GPU."""
    if type(episode_count) is not int or not 1 <= episode_count <= S.EPISODES_PER_TASK:
        raise ValueError("Invalid evaluation episode count")
    tasks = set(S.full_tasks())
    selection = None
    shards = set()
    completed = successes = 0
    for job, rows in job_rows:
        current = tuple(
            job[name]
            for name in (
                "campaign_id",
                "expected_manifest_sha256",
                "evaluation_source_manifest_sha256",
            )
        )
        if selection is None:
            selection = current
        if current != selection:
            raise ValueError("Mixed evaluation campaign, checkpoint, or sources")
        gpu = job["physical_gpu"]
        if (
            job["variant"] != "field_c1_spatial"
            or type(job["epoch"]) is not int
            or job["epoch"] != 45
            or type(gpu) is not int
            or gpu < 0
            or not job["gpu_uuid"]
            or (S.GPUS and S.GPUS.get(gpu) != job["gpu_uuid"])
        ):
            raise ValueError("Unauthorized evaluation worker")
        task, repeat = job["task"], job["repeat"]
        shard = (task, repeat)
        if (
            task not in tasks
            or type(repeat) is not int
            or repeat not in range(S.REPEAT_COUNT)
            or shard in shards
        ):
            raise ValueError("Invalid or duplicate evaluation shard")
        shards.add(shard)
        episodes = set()
        for row in rows:
            episode = row.get("episode_number")
            if (
                type(episode) is not int
                or episode not in range(episode_count)
                or episode in episodes
            ):
                raise ValueError("Invalid or duplicate episode number")
            expected = expected_episode(job, episode)
            if any(
                type(row.get(key)) is not type(value) or row[key] != value
                for key, value in expected.items()
            ):
                raise ValueError("Evaluation episode identity differs from the job")
            success = row.get("success")
            if (
                type(success) is not bool
                or row.get("attempted") is not True
                or row.get("infrastructure_error") is not None
                or row.get("outcome") != ("success" if success else "failure")
            ):
                raise ValueError("Expected a completed evaluation episode")
            episodes.add(episode)
            successes += success
        completed += len(episodes)
    return dict(
        completed=completed, successes=successes, failures=completed - successes
    )
