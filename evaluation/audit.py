"""Validate each completed E45 shard before counting its outcomes."""

import protocol
import support as S


def audit_output(job, *, episode_count=S.EPISODES_PER_TASK):
    output = S.artifact_path(job["output"]).resolve()
    summary = S.read(output / "summary.json")
    results = protocol.finished_jsonl(output / "episodes.jsonl")
    counts = protocol.aggregate([(job, results)], episode_count=episode_count)
    if (
        summary.get("complete") is not True
        or summary.get("infrastructure_error") is not None
        or counts["completed"] != episode_count
        or summary.get("successes") != counts["successes"]
    ):
        raise ValueError(f"Incomplete or inconsistent evaluation results in {output}")

    video = S.video_module().audit_episode_videos(
        results,
        protocol.finished_jsonl(output / "video_events.jsonl"),
        output / "videos",
    )
    if not video["complete"] or video["verified_videos"] != episode_count:
        raise ValueError(
            f"Incomplete evaluation recordings in {output}: {video['errors']}"
        )
    return dict(
        complete=True,
        verified_episodes=counts["completed"],
        verified_videos=video["verified_videos"],
        native_successes=counts["successes"],
    )
