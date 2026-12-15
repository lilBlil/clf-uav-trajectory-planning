"""Load disjoint city task splits, share map resources and cycle training tasks."""

from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from .env import Environment, World
from .urban import structured_random_buildings


def task_splits(config, *, test_only=False):
    source = config.experiment["task_suite"]
    data = json.loads((config.source.parent / source).read_text(encoding="utf-8"))
    layouts = data.get("map_layouts", {})
    scenes = {name: {**structured_random_buildings(config["scene"], layout), "layout_id": name}
              for name, layout in layouts.items()}
    map_splits = {}
    seen = set()
    splits = []
    for name in ("train", "validation", "test"):
        if test_only and name != "test":
            splits.append([])
            continue
        cases = []
        for row in data[name]:
            task_id = row["id"]
            if task_id in seen or not task_id.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"Invalid or repeated task ID: {task_id}")
            tasks = row["uavs"]
            if sorted(item["uav_id"] for item in tasks) != [item["uav_id"] for item in config.tasks]:
                raise ValueError(f"Task {task_id} must use the configured UAV IDs")
            scene = config["scene"]
            if layouts:
                map_name = row.get("map")
                if map_name not in scenes:
                    raise ValueError(f"Task {task_id} requires a known map")
                if map_splits.setdefault(map_name, name) != name:
                    raise ValueError(f"Map {map_name} is shared across task splits")
                scene = scenes[map_name]
            scene = {**scene, "tasks": tasks}
            cases.append((task_id, replace(config, parameters={**config.parameters, "scene": scene})))
            seen.add(task_id)
        if not cases:
            raise ValueError(f"The {name} split requires at least one task")
        splits.append(cases)
    figure_task = data["representative_test_id"]
    if figure_task not in dict(splits[2]):
        raise ValueError("The representative task must belong to the evaluated split")
    return (*splits, figure_task)


class TaskWorlds:
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.worlds = {}
        self.build_seconds = {}

    def get(self, case):
        key = case["scene"].get("layout_id")
        if key not in self.worlds:
            started = perf_counter()
            self.worlds[key] = World.build(case, self.cache_dir)
            self.build_seconds[key or "baseline"] = perf_counter() - started
        return self.worlds[key]


class TrainingTasks:
    def __init__(self, cases, worlds, seed, *, candidate_fingerprint, environment_class=Environment):
        self.environments = [(name, environment_class(config, worlds.get(config), candidate_fingerprint=candidate_fingerprint))
                             for name, config in cases]
        self.rng = np.random.default_rng(seed)
        self.order = iter(())
        self.counts = {name: 0 for name, _ in cases}

    def reset(self):
        index = next(self.order, None)
        if index is None:
            self.order = iter(self.rng.permutation(len(self.environments)))
            index = next(self.order)
        name, self.current = self.environments[index]
        self.counts[name] += 1
        return self.current.reset()

    def step(self, actions):
        return self.current.step(actions)

    def snapshot(self):
        return self.current.snapshot()

    def simulate(self, *args, **kwargs):
        return self.current.simulate(*args, **kwargs)

    def critic_features(self, state):
        return self.current.critic_features(state)

    def counterfactual_outcomes(self, state, candidates):
        return self.current.counterfactual_outcomes(state, candidates)
