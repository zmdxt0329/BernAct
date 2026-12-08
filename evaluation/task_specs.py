"""Official RLBench task identities and the recorded task-index ordering."""

import json

from bernact_paths import TRAIN_CODE


_FIRST_TASK_GROUP = (
    "place_cups",
    "slide_block_to_color_target",
    "place_shape_in_shape_sorter",
    "insert_onto_square_peg",
    "stack_blocks",
    "put_groceries_in_cupboard",
)


def official_tasks():
    source = TRAIN_CODE / "configs/spatial.json"
    tasks = json.loads(source.read_text())["tasks"]
    if (
        type(tasks) is not list
        or len(tasks) != 18
        or any(type(task) is not str or not task for task in tasks)
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError("Expected exactly 18 distinct official TEST tasks")
    return tasks


def partition_tasks(task):
    tasks = official_tasks()
    if task not in tasks:
        raise ValueError("Task outside the official TEST tasks: " + task)
    if task in _FIRST_TASK_GROUP:
        return list(_FIRST_TASK_GROUP)
    return [name for name in tasks if name not in _FIRST_TASK_GROUP]
