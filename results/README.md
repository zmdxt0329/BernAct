# RLBench evaluation

The BernAct epoch 45 checkpoint succeeded in **1,190 of 1,350 rollouts (88.1%)** on the RLBench test split used by PerAct. Each round runs the same 25 saved test cases for each of the 18 tasks, with a limit of 25 transitions per rollout. Each task contributes 75 rollouts, so the mean of the 18 task success rates equals the overall success rate.

| Round | Successes | Rollouts | Success rate |
| --- | ---: | ---: | ---: |
| 1 | 400 | 450 | 88.9% |
| 2 | 399 | 450 | 88.7% |
| 3 | 391 | 450 | 86.9% |
| **Overall** | **1,190** | **1,350** | **88.1%** |


## Result files

- [Per-task counts and rates](per_task.csv) give success counts for each round and totals across the three rounds.
- [Episode outcomes](episodes.csv) give the RLBench task, round (1–3), saved episode index (0–24), recorded outcome, termination reason, and transition count for every rollout.
- [Evaluation summary](summary.json) records the protocol, round results, overall result, and failure counts.
- [Captured rollouts](../demos/README.md) link selected videos to their episode outcomes.
