"""检查连续运动与最小机间距，将候选联合动作映射为安全动作。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyResult:
    actions: np.ndarray
    destinations: np.ndarray
    intervention: np.ndarray
    min_separation_m: float


class Safety:
    def __init__(self, config, geometry):
        self.geometry = geometry
        self.threshold = config["motion"]["min_separation_m"] + geometry.tolerance
        self.zero_relative_displacement = config["numerics"]["zero_relative_displacement_sq_m2"]
        self.left, self.right = np.triu_indices(len(config.tasks), k=1)

    def _distances(self, start, end, pairs=slice(None)):
        left, right = self.left[pairs], self.right[pairs]
        return self.segment_clearance(start[..., left, :], end[..., left, :],
                                      start[..., right, :], end[..., right, :])

    def segment_clearance(self, first_start, first_end, second_start, second_end):
        """Minimum simultaneous separation over a pair of straight movement segments."""
        offset = first_start - second_start
        difference = (first_end - second_end) - offset
        squared_speed = np.sum(difference * difference, axis=-1)
        fraction = np.zeros_like(squared_speed)
        np.divide(-np.sum(offset * difference, axis=-1), squared_speed, out=fraction,
                  where=squared_speed > self.zero_relative_displacement)
        closest = offset + np.clip(fraction, 0, 1)[..., None] * difference
        return np.linalg.norm(closest, axis=-1)

    def trajectory_safe(self, voxels):
        positions = self.geometry.positions[voxels]
        return not np.any(self._distances(positions[:-1], positions[1:]) < self.threshold)

    def apply(self, voxels, actions):
        starts = self.geometry.positions[voxels]
        destinations = self.geometry.adjacent[voxels, actions]
        if np.any(destinations < 0):
            raise ValueError("Safety received a move outside the single-UAV feasible graph")
        endpoints = self.geometry.positions[destinations]
        distances = self._distances(starts, endpoints)
        if np.any(distances < self.threshold):
            executed = np.zeros_like(actions)
            destinations = voxels.copy()
            endpoints = starts.copy()
            if np.any(self._distances(starts, starts) < self.threshold):
                raise ValueError("Initial UAV separation violates the hover safety condition")
            for agent, action in enumerate(actions):
                if action == 0:
                    continue
                destination = self.geometry.adjacent[voxels[agent], action]
                endpoints[agent] = self.geometry.positions[destination]
                involved = (self.left == agent) | (self.right == agent)
                if np.any(self._distances(starts, endpoints, involved) < self.threshold):
                    endpoints[agent] = starts[agent]
                    continue
                destinations[agent] = destination
                executed[agent] = action
            distances = self._distances(starts, endpoints)
        else:
            executed = actions.copy()
        return SafetyResult(executed, destinations, actions != executed, float(distances.min(initial=np.inf)))

    def apply_batch(self, voxels, actions):
        """Check alternative joint actions from a common starting configuration."""
        starts = self.geometry.positions[voxels]
        destinations = self.geometry.adjacent[voxels, actions]
        if np.any(destinations < 0):
            raise ValueError("Safety received a move outside the single-UAV feasible graph")
        distances = self._distances(starts, self.geometry.positions[destinations]).min(axis=-1, initial=np.inf)
        untouched = np.zeros(len(voxels), dtype=bool)
        return [self.apply(voxels, alternative) if distance < self.threshold else
                SafetyResult(alternative, destination, untouched, float(distance))
                for alternative, destination, distance in zip(actions, destinations, distances, strict=True)]
